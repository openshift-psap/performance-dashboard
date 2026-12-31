"""Unified data-access layer for dashboard datasets (PostgreSQL, S3, and local CSV).

Centralizes PostgreSQL and S3 authentication, lightweight version-token cache
invalidation, and DataFrame loading across all dashboard views so backend
transitions stay isolated to this module.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, cast

import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)

# Check backend version metadata (Postgres row/ingestion state or S3 ETag) at
# most once every 3 minutes. Full datasets are only reloaded when metadata changes.
DEFAULT_REFRESH_TTL_SECONDS = 180
MAX_CACHED_DATASETS = 16
DEFAULT_POSTGRES_CONNECT_TIMEOUT = 5
DEFAULT_POSTGRES_STATEMENT_TIMEOUT_MS = 30_000
DEFAULT_POSTGRES_LOCK_TIMEOUT_MS = 5_000

_POSTGRES_INTERNAL_COLUMNS = frozenset(
    {"id", "row_hash", "ingested_at", "extra_metadata"}
)

_GUIDELLM_DB_TO_CSV: dict[str, str] = {
    "prompt_toks": "prompt toks",
    "output_toks": "output toks",
    "tp": "TP",
    "dp": "DP",
    "ep": "EP",
    "measured_concurrency": "measured concurrency",
    "intended_concurrency": "intended concurrency",
    "measured_rps": "measured rps",
    "output_tok_per_sec": "output_tok/sec",
    "total_tok_per_sec": "total_tok/sec",
}

DATASET_CONFIGS: dict[str, dict[str, Any]] = {
    "rhaiis": {
        "s3_key_env": "S3_KEY",
        "default_s3_key": "consolidated_dashboard.csv",
        "default_local_path": "consolidated_dashboard.csv",
        "postgres_table": "rhaiis_benchmarks",
        "db_to_csv_columns": _GUIDELLM_DB_TO_CSV,
    },
    "llmd": {
        "s3_key_env": "S3_KEY_LLMD",
        "default_s3_key": "llmd-dashboard.csv",
        "default_local_path": "llmd-dashboard.csv",
        "postgres_table": "llmd_benchmarks",
        "db_to_csv_columns": _GUIDELLM_DB_TO_CSV,
    },
    "cpu": {
        "s3_key_env": "S3_KEY_CPU",
        "default_s3_key": "cpu_dashboard.csv",
        "default_local_path": "cpu_dashboard.csv",
        "postgres_table": "cpu_benchmarks",
        "db_to_csv_columns": _GUIDELLM_DB_TO_CSV,
    },
    "omni": {
        "s3_key_env": "S3_KEY_OMNI",
        "default_s3_key": "consolidated_dashboard_omni.csv",
        "default_local_path": "datasets/omni/consolidated_dashboard_omni.csv",
        "postgres_table": "omni_benchmarks",
        "db_to_csv_columns": {},
    },
}


def _env_is_truthy(name: str) -> bool:
    """Return whether an environment variable is set to a truthy flag."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def _parse_positive_int_env(
    env_name: str,
    default: int,
    explicit: int | None = None,
) -> int:
    """Parse a positive integer setting from an explicit arg or env var."""
    if explicit is not None:
        return int(explicit)
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default
    return int(raw)


def resolve_postgres_config(
    *,
    dsn: str | None = None,
    host: str | None = None,
    port: str | int | None = None,
    dbname: str | None = None,
    user: str | None = None,
    password: str | None = None,
    sslmode: str | None = None,
    connect_timeout: int | None = None,
    statement_timeout_ms: int | None = None,
    lock_timeout_ms: int | None = None,
) -> dict[str, Any] | None:
    """Resolve PostgreSQL connection parameters from explicit args or env vars.

    Supports ``DATA_BACKEND`` as a global override:
    - ``s3``, ``csv``, or ``local`` disables PostgreSQL even if credentials exist.
    - ``postgres``, ``postgresql``, ``auto``, or unset enables PostgreSQL when
      ``POSTGRES_URL``/``DATABASE_URL`` or ``POSTGRES_HOST`` is configured.

    Returns:
        Connection dict suitable for ``psycopg.connect`` plus a safe
        ``display_target`` string (without credentials), or ``None`` when
        PostgreSQL is disabled or unconfigured.
    """
    backend = os.environ.get("DATA_BACKEND", "").strip().lower()
    if backend in ("s3", "csv", "local") and dsn is None and host is None:
        return None

    resolved_dsn = (
        dsn
        if dsn is not None
        else (os.environ.get("POSTGRES_URL") or os.environ.get("DATABASE_URL") or "")
    ).strip()
    if resolved_dsn:
        timeout = _parse_positive_int_env(
            "POSTGRES_CONNECT_TIMEOUT",
            DEFAULT_POSTGRES_CONNECT_TIMEOUT,
            connect_timeout,
        )
        stmt_timeout = _parse_positive_int_env(
            "POSTGRES_STATEMENT_TIMEOUT_MS",
            DEFAULT_POSTGRES_STATEMENT_TIMEOUT_MS,
            statement_timeout_ms,
        )
        lock_timeout = _parse_positive_int_env(
            "POSTGRES_LOCK_TIMEOUT_MS",
            DEFAULT_POSTGRES_LOCK_TIMEOUT_MS,
            lock_timeout_ms,
        )
        dsn_digest = hashlib.sha256(resolved_dsn.encode("utf-8")).hexdigest()[:12]
        return {
            "conninfo": resolved_dsn,
            "connect_timeout": timeout,
            "statement_timeout_ms": stmt_timeout,
            "lock_timeout_ms": lock_timeout,
            "display_target": f"postgresql://<url:{dsn_digest}>",
        }

    resolved_host = (
        host if host is not None else os.environ.get("POSTGRES_HOST", "")
    ).strip()
    if not resolved_host:
        return None

    resolved_port = str(
        port if port is not None else os.environ.get("POSTGRES_PORT", "5432")
    ).strip()
    resolved_db = (
        dbname if dbname is not None else os.environ.get("POSTGRES_DB", "")
    ).strip()
    resolved_user = (
        user if user is not None else os.environ.get("POSTGRES_USER", "")
    ).strip()
    resolved_password = (
        password if password is not None else os.environ.get("POSTGRES_PASSWORD", "")
    )
    resolved_sslmode = (
        sslmode if sslmode is not None else os.environ.get("POSTGRES_SSLMODE", "")
    ).strip()

    if not resolved_db or not resolved_user:
        return None

    timeout = _parse_positive_int_env(
        "POSTGRES_CONNECT_TIMEOUT",
        DEFAULT_POSTGRES_CONNECT_TIMEOUT,
        connect_timeout,
    )
    stmt_timeout = _parse_positive_int_env(
        "POSTGRES_STATEMENT_TIMEOUT_MS",
        DEFAULT_POSTGRES_STATEMENT_TIMEOUT_MS,
        statement_timeout_ms,
    )
    lock_timeout = _parse_positive_int_env(
        "POSTGRES_LOCK_TIMEOUT_MS",
        DEFAULT_POSTGRES_LOCK_TIMEOUT_MS,
        lock_timeout_ms,
    )

    cfg: dict[str, Any] = {
        "host": resolved_host,
        "port": int(resolved_port) if resolved_port.isdigit() else resolved_port,
        "dbname": resolved_db,
        "user": resolved_user,
        "password": resolved_password,
        "connect_timeout": timeout,
        "statement_timeout_ms": stmt_timeout,
        "lock_timeout_ms": lock_timeout,
        "display_target": f"postgresql://{resolved_host}:{resolved_port}/{resolved_db}",
    }
    if resolved_sslmode:
        cfg["sslmode"] = resolved_sslmode
    return cfg


def is_postgres_enabled() -> bool:
    """Return whether PostgreSQL is currently enabled and configured."""
    return resolve_postgres_config() is not None


def get_data_source(bucket: str | None = None) -> str:
    """Return the active primary data source ('PostgreSQL', 'S3', or 'local')."""
    if bucket is None and is_postgres_enabled():
        return "PostgreSQL"
    effective_bucket = bucket if bucket is not None else os.environ.get("S3_BUCKET")
    return "S3" if effective_bucket else "local"


def resolve_dataset_config(
    dataset: str,
    file_path: str | None = None,
    *,
    bucket: str | None = None,
    key: str | None = None,
    region: str | None = None,
) -> tuple[str | None, str, str, str]:
    """Resolve S3 bucket, S3 key, AWS region, and local CSV fallback path.

    Args:
        dataset: Logical dataset name ('rhaiis', 'llmd', 'cpu', 'omni').
        file_path: Optional local CSV path override.
        bucket: Optional S3 bucket override; defaults to ``S3_BUCKET`` env var.
        key: Optional S3 key override; defaults to the dataset's env var.
        region: Optional AWS region override; defaults to ``S3_REGION`` env var.

    Returns:
        Tuple of ``(bucket, s3_key, region, local_path)``.
    """
    if dataset not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset: {dataset!r}")

    cfg = DATASET_CONFIGS[dataset]
    resolved_bucket = bucket if bucket is not None else os.environ.get("S3_BUCKET")
    if resolved_bucket == "":
        resolved_bucket = None
    resolved_key = (
        key
        if key is not None
        else os.environ.get(cfg["s3_key_env"], cfg["default_s3_key"])
    )
    resolved_region = (
        region if region is not None else os.environ.get("S3_REGION", "us-east-1")
    )
    resolved_local = file_path or cfg["default_local_path"]
    return resolved_bucket, resolved_key, resolved_region, resolved_local


def normalize_int_string_series(series: pd.Series) -> pd.Series:
    """Normalize numeric-like values (e.g., 512.0, '512') to integer strings or ''.

    Vectorized replacement for row-by-row ``str(int(float(v)))`` loops.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    result = pd.Series("", index=series.index, dtype="object")
    valid = numeric.notna()
    if valid.any():
        result.loc[valid] = numeric.loc[valid].astype("int64").astype(str)
    return result


def _open_postgres_connection(pg_config: dict[str, Any]) -> Any:
    """Open a short-lived PostgreSQL connection with query/lock deadlines."""
    try:
        import psycopg
    except ImportError:
        raise ImportError(
            "psycopg is required for PostgreSQL access. "
            "Install with: pip install 'psycopg[binary]'"
        )

    stmt_ms = int(
        pg_config.get("statement_timeout_ms", DEFAULT_POSTGRES_STATEMENT_TIMEOUT_MS)
    )
    lock_ms = int(pg_config.get("lock_timeout_ms", DEFAULT_POSTGRES_LOCK_TIMEOUT_MS))
    common_kwargs: dict[str, Any] = {
        "connect_timeout": pg_config.get(
            "connect_timeout", DEFAULT_POSTGRES_CONNECT_TIMEOUT
        ),
        "options": f"-c statement_timeout={stmt_ms} -c lock_timeout={lock_ms}",
        "keepalives": 1,
        "keepalives_idle": 15,
        "keepalives_interval": 5,
        "keepalives_count": 3,
    }

    if "conninfo" in pg_config:
        return psycopg.connect(pg_config["conninfo"], **common_kwargs)

    excluded = {
        "display_target",
        "conninfo",
        "connect_timeout",
        "statement_timeout_ms",
        "lock_timeout_ms",
    }
    kwargs = {k: v for k, v in pg_config.items() if k not in excluded}
    kwargs.update(common_kwargs)
    return psycopg.connect(**kwargs)


def _format_postgres_dataframe(dataset: str, df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a PostgreSQL query result to match the dashboard CSV contract."""
    if df.empty:
        return df

    # Unpack any forward-compatible JSONB extra_metadata columns before dropping internals
    if "extra_metadata" in df.columns:
        extra_series = df["extra_metadata"]
        non_empty_extras = [
            item for item in extra_series if isinstance(item, dict) and item
        ]
        if non_empty_extras:
            extra_keys = sorted({k for item in non_empty_extras for k in item})
            for key in extra_keys:
                if key not in df.columns:
                    df[key] = [
                        item.get(key) if isinstance(item, dict) else None
                        for item in extra_series
                    ]

    drop_cols = [c for c in df.columns if c in _POSTGRES_INTERNAL_COLUMNS]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    # Restore JSONB env_vars dicts back to JSON strings expected by dashboard.py
    if "env_vars" in df.columns:
        df["env_vars"] = df["env_vars"].map(
            lambda v: json.dumps(v, sort_keys=True, separators=(",", ":"))
            if isinstance(v, (dict, list))
            else v
        )

    # Restore TIMESTAMPTZ values to ISO-8601 UTC strings matching Omni CSV format
    if "timestamp_utc" in df.columns:
        df["timestamp_utc"] = df["timestamp_utc"].map(
            lambda v: None
            if pd.isna(v)
            else (
                v.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                if isinstance(v, datetime)
                else v
            )
        )

    rename_map: dict[str, str] = DATASET_CONFIGS[dataset]["db_to_csv_columns"]
    if rename_map:
        applicable = {k: v for k, v in rename_map.items() if k in df.columns}
        if applicable:
            df = df.rename(columns=applicable)

    return df


def query_postgres_version_metadata(
    dataset: str,
    pg_config: dict[str, Any],
) -> tuple[int, int, str, int]:
    """Fetch lightweight dataset state from PostgreSQL for cache invalidation.

    Returns:
        Tuple of ``(row_count, max_id, max_ingested_at_iso, max_log_id)``.
    """
    from psycopg import sql as psql

    table = DATASET_CONFIGS[dataset]["postgres_table"]
    query = psql.SQL(
        "SELECT "
        "(SELECT count(*) FROM {tbl}), "
        "(SELECT coalesce(max(id), 0) FROM {tbl}), "
        "(SELECT max(ingested_at) FROM {tbl}), "
        "(SELECT coalesce(max(id), 0) FROM dataset_ingestion_log "
        "WHERE dataset = %s AND status = 'success')"
    ).format(tbl=psql.Identifier(table))

    with _open_postgres_connection(pg_config) as conn:
        with conn.cursor() as cur:
            cur.execute(query, (dataset,))
            row = cur.fetchone()

    if not row:
        return (0, 0, "", 0)

    row_count = int(row[0] or 0)
    max_id = int(row[1] or 0)
    max_ts = row[2].isoformat() if hasattr(row[2], "isoformat") else str(row[2] or "")
    max_log_id = int(row[3] or 0)
    return (row_count, max_id, max_ts, max_log_id)


def read_dataset_from_postgres(
    dataset: str,
    pg_config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Read an entire dataset table from PostgreSQL into a dashboard DataFrame."""
    from psycopg import sql as psql

    if dataset not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset: {dataset!r}")

    cfg = pg_config or resolve_postgres_config()
    if cfg is None:
        raise RuntimeError("PostgreSQL is not configured")

    table = DATASET_CONFIGS[dataset]["postgres_table"]
    query = psql.SQL("SELECT * FROM {tbl} ORDER BY id ASC").format(
        tbl=psql.Identifier(table)
    )

    with _open_postgres_connection(cfg) as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            columns = [desc.name for desc in (cur.description or [])]
            rows = cur.fetchall()

    df = pd.DataFrame(rows, columns=columns)
    return _format_postgres_dataframe(dataset, df)


@st.cache_data(
    ttl=DEFAULT_REFRESH_TTL_SECONDS,
    max_entries=MAX_CACHED_DATASETS,
    show_spinner=False,
)
def _get_postgres_version_token(
    dataset: str,
    display_target: str,
) -> str | None:
    """Return a cache key derived from PostgreSQL table/log metadata (checked per TTL).

    Returns ``None`` if PostgreSQL is unreachable or if the target table has
    zero rows so callers can transparently fall back to S3/local CSV.
    """
    pg_config = resolve_postgres_config()
    if pg_config is None:
        return None
    try:
        row_count, max_id, max_ts, max_log_id = query_postgres_version_metadata(
            dataset, pg_config
        )
        if row_count == 0:
            logger.info(
                "PostgreSQL table for dataset '%s' at %s is empty; "
                "falling back to S3/local source",
                dataset,
                display_target,
            )
            return None
        table = DATASET_CONFIGS[dataset]["postgres_table"]
        return f"pg:{display_target}/{table}:{row_count}:{max_id}:{max_ts}:{max_log_id}"
    except Exception as exc:
        logger.warning(
            "PostgreSQL metadata check failed for dataset '%s' at %s (%s); "
            "will fall back to S3/local source",
            dataset,
            display_target,
            exc,
        )
        return None


def _create_s3_client_and_head(
    region: str = "us-east-1",
    *,
    bucket: str | None = None,
    key: str | None = None,
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
    aws_session_token: str | None = None,
    anonymous: bool | None = None,
    fetch_head: bool = False,
) -> tuple[Any, dict[str, Any] | None]:
    """Create an S3 client with credential fallback and optionally head an object."""
    try:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config
    except ImportError:
        raise ImportError(
            "boto3 is required for S3 access. Install with: pip install boto3"
        )

    use_anonymous = _env_is_truthy("S3_ANONYMOUS") if anonymous is None else anonymous
    explicit_creds = aws_access_key_id is not None or aws_secret_access_key is not None
    access_key = (
        aws_access_key_id if explicit_creds else os.environ.get("AWS_ACCESS_KEY_ID")
    )
    secret_key = (
        aws_secret_access_key
        if explicit_creds
        else os.environ.get("AWS_SECRET_ACCESS_KEY")
    )
    session_token = (
        aws_session_token
        if aws_session_token is not None
        else (None if explicit_creds else os.environ.get("AWS_SESSION_TOKEN"))
    )

    if use_anonymous:
        client = boto3.client(
            "s3",
            region_name=region,
            config=Config(signature_version=UNSIGNED),
        )
        head = (
            cast(dict[str, Any], client.head_object(Bucket=bucket, Key=key))
            if (fetch_head and bucket and key)
            else None
        )
        return client, head

    if access_key and secret_key:
        client_kwargs: dict[str, Any] = {
            "region_name": region,
            "aws_access_key_id": access_key,
            "aws_secret_access_key": secret_key,
        }
        if session_token:
            client_kwargs["aws_session_token"] = session_token
        client = boto3.client("s3", **client_kwargs)
        head = (
            cast(dict[str, Any], client.head_object(Bucket=bucket, Key=key))
            if (fetch_head and bucket and key)
            else None
        )
        return client, head

    if bucket and key:
        try:
            client = boto3.client("s3", region_name=region)
            head = cast(dict[str, Any], client.head_object(Bucket=bucket, Key=key))
            return client, head
        except Exception as err:
            logger.debug(
                "Default S3 credentials could not access s3://%s/%s (%s); "
                "retrying with unsigned access",
                bucket,
                key,
                err,
            )
            client = boto3.client(
                "s3",
                region_name=region,
                config=Config(signature_version=UNSIGNED),
            )
            head = (
                cast(dict[str, Any], client.head_object(Bucket=bucket, Key=key))
                if fetch_head
                else None
            )
            return client, head

    return boto3.client("s3", region_name=region), None


def get_s3_client(
    region: str = "us-east-1",
    *,
    bucket: str | None = None,
    key: str | None = None,
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
    aws_session_token: str | None = None,
    anonymous: bool | None = None,
) -> Any:
    """Return a configured boto3 S3 client using explicit, IAM, or anonymous auth."""
    client, _ = _create_s3_client_and_head(
        region=region,
        bucket=bucket,
        key=key,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        aws_session_token=aws_session_token,
        anonymous=anonymous,
        fetch_head=False,
    )
    return client


def head_s3_object(
    bucket: str,
    key: str,
    region: str = "us-east-1",
    *,
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
    aws_session_token: str | None = None,
) -> dict[str, Any]:
    """Fetch S3 object metadata via ``head_object``."""
    _, head = _create_s3_client_and_head(
        region=region,
        bucket=bucket,
        key=key,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        aws_session_token=aws_session_token,
        fetch_head=True,
    )
    return head or {}


def read_s3_object(
    bucket: str,
    key: str,
    region: str = "us-east-1",
    *,
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
    aws_session_token: str | None = None,
) -> bytes:
    """Read raw bytes for an S3 object using explicit, IAM, or anonymous auth."""
    client = get_s3_client(
        region=region,
        bucket=bucket,
        key=key,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        aws_session_token=aws_session_token,
    )
    response = client.get_object(Bucket=bucket, Key=key)
    return cast(bytes, response["Body"].read())


def read_csv_from_s3(
    bucket: str,
    key: str,
    region: str = "us-east-1",
    *,
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
    aws_session_token: str | None = None,
) -> pd.DataFrame:
    """Read a CSV object from S3 into a DataFrame."""
    try:
        raw_bytes = read_s3_object(
            bucket,
            key,
            region,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            aws_session_token=aws_session_token,
        )
        return pd.read_csv(io.BytesIO(raw_bytes), low_memory=False)
    except ImportError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Failed to read from S3 bucket '{bucket}', key '{key}': {exc}"
        ) from exc


@st.cache_data(
    ttl=DEFAULT_REFRESH_TTL_SECONDS,
    max_entries=MAX_CACHED_DATASETS,
    show_spinner=False,
)
def _get_s3_version_token(
    bucket: str,
    key: str,
    region: str,
) -> str | None:
    """Return a cache key derived from S3 object metadata (checked every TTL)."""
    try:
        metadata = head_s3_object(bucket, key, region)
        etag = str(metadata.get("ETag", "")).strip('"')
        last_modified = metadata.get("LastModified")
        lm_str = (
            last_modified.isoformat()
            if last_modified is not None and hasattr(last_modified, "isoformat")
            else str(last_modified or "")
        )
        size = metadata.get("ContentLength", "")
        return f"s3:{bucket}/{key}:{etag}:{lm_str}:{size}"
    except Exception as exc:
        logger.warning(
            "S3 metadata check failed for s3://%s/%s (%s); will fall back to local file",
            bucket,
            key,
            exc,
        )
        return None


def get_local_version_token(file_path: str) -> str:
    """Return a version token for a local file based on path, mtime, and size."""
    abs_path = os.path.abspath(file_path)
    stat = os.stat(abs_path)
    return f"local:{abs_path}:{stat.st_mtime_ns}:{stat.st_size}"


def get_dataset_version_token(
    dataset: str,
    file_path: str | None = None,
    *,
    bucket: str | None = None,
    key: str | None = None,
    region: str | None = None,
) -> tuple[str, str, str]:
    """Resolve the active backend source and version token for a dataset.

    Checks backends in priority order:
    1. PostgreSQL (when configured and table is non-empty)
    2. S3 (when ``S3_BUCKET`` is configured)
    3. Local CSV fallback

    Returns:
        Tuple of ``(source_kind, version_token, resolved_location)``.
    """
    resolved_bucket, resolved_key, resolved_region, resolved_local = (
        resolve_dataset_config(
            dataset,
            file_path,
            bucket=bucket,
            key=key,
            region=region,
        )
    )
    if bucket is None:
        pg_config = resolve_postgres_config()
        if pg_config is not None:
            pg_token = _get_postgres_version_token(
                dataset,
                pg_config["display_target"],
            )
            if pg_token is not None:
                table = DATASET_CONFIGS[dataset]["postgres_table"]
                return (
                    "postgres",
                    pg_token,
                    f"{pg_config['display_target']}/{table}",
                )

    if resolved_bucket:
        s3_token = _get_s3_version_token(
            resolved_bucket,
            resolved_key,
            resolved_region,
        )
        if s3_token is not None:
            return ("s3", s3_token, f"s3://{resolved_bucket}/{resolved_key}")

    local_token = get_local_version_token(resolved_local)
    return ("local", local_token, os.path.abspath(resolved_local))


@st.cache_data(max_entries=MAX_CACHED_DATASETS, show_spinner=False)
def _load_raw_dataset_cached(
    source_kind: str,
    dataset: str,
    bucket: str | None,
    key: str,
    region: str,
    local_path: str,
    version_token: str,
) -> pd.DataFrame:
    """Load and cache a raw DataFrame keyed by its backend version token."""
    if source_kind == "postgres":
        df = read_dataset_from_postgres(dataset)
        if df.empty:
            raise RuntimeError(
                f"PostgreSQL returned empty dataset for {dataset!r}; "
                "falling back to S3/local source"
            )
        logger.info("Loaded dataset '%s' from PostgreSQL (%s)", dataset, version_token)
        return df
    if source_kind == "s3" and bucket:
        df = read_csv_from_s3(bucket, key, region)
        logger.info("Loaded CSV from s3://%s/%s (%s)", bucket, key, version_token)
        return df
    logger.info("Loading CSV from local file: %s", local_path)
    return pd.read_csv(local_path, low_memory=False)


def _load_s3_or_local_dataset(
    dataset: str,
    resolved_bucket: str | None,
    resolved_key: str,
    resolved_region: str,
    resolved_local: str,
    s3_token: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Load from S3 when available, falling back to local CSV on any failure."""
    if resolved_bucket:
        effective_s3_token = (
            s3_token
            if s3_token is not None
            else _get_s3_version_token(resolved_bucket, resolved_key, resolved_region)
        )
        if effective_s3_token is not None:
            try:
                df = _load_raw_dataset_cached(
                    "s3",
                    dataset,
                    resolved_bucket,
                    resolved_key,
                    resolved_region,
                    resolved_local,
                    effective_s3_token,
                )
                return df, effective_s3_token
            except Exception as s3_error:
                logger.warning(
                    "S3 load failed for s3://%s/%s (%s); falling back to local file %s",
                    resolved_bucket,
                    resolved_key,
                    s3_error,
                    resolved_local,
                )

    local_token = get_local_version_token(resolved_local)
    df = _load_raw_dataset_cached(
        "local",
        dataset,
        None,
        resolved_key,
        resolved_region,
        resolved_local,
        local_token,
    )
    return df, local_token


def load_raw_dataset(
    dataset: str,
    file_path: str | None = None,
    *,
    bucket: str | None = None,
    key: str | None = None,
    region: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Load a raw dataset DataFrame using version-token-aware caching.

    Uses PostgreSQL when enabled and available, automatically falling back to
    S3 and then the local CSV file if PostgreSQL is unreachable or empty.

    Args:
        dataset: Logical dataset name ('rhaiis', 'llmd', 'cpu', 'omni').
        file_path: Local CSV path (used directly or as fallback).
        bucket: Optional S3 bucket override.
        key: Optional S3 key override.
        region: Optional AWS region override.

    Returns:
        Tuple of ``(raw_dataframe, version_token)``.
    """
    resolved_bucket, resolved_key, resolved_region, resolved_local = (
        resolve_dataset_config(
            dataset,
            file_path,
            bucket=bucket,
            key=key,
            region=region,
        )
    )
    source_kind, version_token, _ = get_dataset_version_token(
        dataset,
        resolved_local,
        bucket=bucket,
        key=resolved_key,
        region=resolved_region,
    )
    if source_kind == "postgres":
        try:
            df = _load_raw_dataset_cached(
                "postgres",
                dataset,
                None,
                resolved_key,
                resolved_region,
                resolved_local,
                version_token,
            )
            return df, version_token
        except Exception as pg_error:
            logger.warning(
                "PostgreSQL load failed for dataset '%s' (%s); "
                "falling back to S3/local source",
                dataset,
                pg_error,
            )
            return _load_s3_or_local_dataset(
                dataset,
                resolved_bucket,
                resolved_key,
                resolved_region,
                resolved_local,
            )

    if source_kind == "s3" and resolved_bucket:
        return _load_s3_or_local_dataset(
            dataset,
            resolved_bucket,
            resolved_key,
            resolved_region,
            resolved_local,
            s3_token=version_token,
        )

    df = _load_raw_dataset_cached(
        "local",
        dataset,
        None,
        resolved_key,
        resolved_region,
        resolved_local,
        version_token,
    )
    return df, version_token


def clear_data_caches() -> None:
    """Clear cached backend metadata tokens and raw dataset DataFrames."""
    _get_postgres_version_token.clear()
    _get_s3_version_token.clear()
    _load_raw_dataset_cached.clear()
