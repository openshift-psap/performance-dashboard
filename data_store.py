"""Unified data-access layer for dashboard CSV datasets (S3 and local).

Centralizes S3 authentication, ETag/mtime-based cache invalidation, and
DataFrame loading across all dashboard views so future backend swaps
(e.g., Parquet or PostgreSQL) stay isolated to this module.
"""

from __future__ import annotations

import io
import logging
import os
from typing import Any, cast

import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)

# Check S3 metadata (ETag via head_object) at most once every 3 minutes.
# The full CSV is only downloaded and re-parsed when the ETag changes.
DEFAULT_REFRESH_TTL_SECONDS = 180
MAX_CACHED_DATASETS = 16

DATASET_CONFIGS: dict[str, dict[str, str]] = {
    "rhaiis": {
        "s3_key_env": "S3_KEY",
        "default_s3_key": "consolidated_dashboard.csv",
        "default_local_path": "consolidated_dashboard.csv",
    },
    "llmd": {
        "s3_key_env": "S3_KEY_LLMD",
        "default_s3_key": "llmd-dashboard.csv",
        "default_local_path": "llmd-dashboard.csv",
    },
    "cpu": {
        "s3_key_env": "S3_KEY_CPU",
        "default_s3_key": "cpu_dashboard.csv",
        "default_local_path": "cpu_dashboard.csv",
    },
    "omni": {
        "s3_key_env": "S3_KEY_OMNI",
        "default_s3_key": "consolidated_dashboard_omni.csv",
        "default_local_path": "datasets/omni/consolidated_dashboard_omni.csv",
    },
}


def _env_is_truthy(name: str) -> bool:
    """Return whether an environment variable is set to a truthy flag."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def get_data_source(bucket: str | None = None) -> str:
    """Return 'S3' when an S3 bucket is configured, otherwise 'local'."""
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

    For S3 datasets, checks object metadata (ETag/LastModified/size) at most
    once per ``DEFAULT_REFRESH_TTL_SECONDS``. If S3 metadata lookup fails,
    falls back to the local CSV file.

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
    bucket: str | None,
    key: str,
    region: str,
    local_path: str,
    version_token: str,
) -> pd.DataFrame:
    """Load and cache a raw DataFrame keyed by its backend version token."""
    if source_kind == "s3" and bucket:
        df = read_csv_from_s3(bucket, key, region)
        logger.info("Loaded CSV from s3://%s/%s (%s)", bucket, key, version_token)
        return df
    logger.info("Loading CSV from local file: %s", local_path)
    return pd.read_csv(local_path, low_memory=False)


def load_raw_dataset(
    dataset: str,
    file_path: str | None = None,
    *,
    bucket: str | None = None,
    key: str | None = None,
    region: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Load a raw dataset DataFrame using ETag/mtime-aware caching.

    Args:
        dataset: Logical dataset name ('rhaiis', 'llmd', 'cpu', 'omni').
        file_path: Local CSV path (used directly or as fallback when S3 fails).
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
        bucket=resolved_bucket,
        key=resolved_key,
        region=resolved_region,
    )
    if source_kind == "s3" and resolved_bucket:
        try:
            df = _load_raw_dataset_cached(
                "s3",
                resolved_bucket,
                resolved_key,
                resolved_region,
                resolved_local,
                version_token,
            )
            return df, version_token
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
                None,
                resolved_key,
                resolved_region,
                resolved_local,
                local_token,
            )
            return df, local_token

    df = _load_raw_dataset_cached(
        "local",
        None,
        resolved_key,
        resolved_region,
        resolved_local,
        version_token,
    )
    return df, version_token


def clear_data_caches() -> None:
    """Clear cached S3 metadata tokens and raw dataset DataFrames."""
    _get_s3_version_token.clear()
    _load_raw_dataset_cached.clear()
