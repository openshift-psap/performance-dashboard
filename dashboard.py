"""Staging Performance Dashboard.

A comprehensive dashboard for analyzing and comparing LLM inference performance
across different models, versions, and hardware configurations.
"""

import base64
import contextlib
import hashlib
import html
import io
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as _stc
from plotly.subplots import make_subplots

from dashboard_observability import add_observability_links, build_compare_filtered_rows
from dashboard_styles import (
    apply_theme_css,
    get_app_css,
    initialize_session_state,
    initialize_streamlit_config,
)
from dashboard_taxonomy import (
    DEFAULT_LABEL,
    MARKER_SYMBOLS,
    add_trace_metadata,
    decode_query_mapping,
    decode_version_label_pairs,
    deterministic_color_map,
    display_label,
    display_version_label,
    encode_query_mapping,
    is_valid_hex_color,
    latest_run_rows,
    normalize_taxonomy_columns,
    parse_accelerator_values,
    parse_filter_values,
    parse_version_filter_values,
    resolve_version_label_pairs,
    run_identity,
    split_legacy_version,
    sync_selected_option,
    sync_selected_options,
    taxonomy_query_params,
    uses_legacy_methodology,
    version_label_pair_mask,
)

# ── Regression threshold policy ─────────────────────────────────
# P50/central metrics: throughput and the E2E latency median.
P50_THRESHOLD_PCT = 5.0

# P95 latency metrics: TTFT P95 and ITL P95.
P95_THRESHOLD_PCT = 10.0
TTFT_P95_DELAY_FLOOR_MS = 1000.0  # Provisional TTFT cutoff.
TTFT_MIN_QUALIFYING_LEVELS = 2
TTFT_COLOR_CRITERIA = (
    "**TTFT** is green when both geometric means decrease and red when both increase. "
    f"The absolute geometric mean deltas must exceed {P50_THRESHOLD_PCT:.0f}% "
    f"for P50 and {P95_THRESHOLD_PCT:.0f}% for P95. "
    f"P50 must change in that direction by more than {P50_THRESHOLD_PCT:.0f}% "
    f"at {TTFT_MIN_QUALIFYING_LEVELS} or more matched concurrency levels. "
    f"P95 must change in that direction by more than both {P95_THRESHOLD_PCT:.0f}% "
    f"and {TTFT_P95_DELAY_FLOOR_MS / 1000:.1f} s at each of "
    f"{TTFT_MIN_QUALIFYING_LEVELS} or more matched concurrency levels. "
    "Qualifying levels are counted independently for P50 and P95."
)

P95_COLUMNS = frozenset({"ttft_p95", "itl_p95"})

# Legacy alias for the P50/central-metric dead-zone used by throughput labels.
NEUTRAL_THRESHOLD_PCT = P50_THRESHOLD_PCT


def pct_threshold_for_column(column):
    """Return the percentage dead-zone for a metric column."""
    return P95_THRESHOLD_PCT if column in P95_COLUMNS else P50_THRESHOLD_PCT


def is_similar_change(pct_diff, column):
    """True when the percentage change is inside the column's dead-zone."""
    return abs(pct_diff) <= pct_threshold_for_column(column)


def p50_regressed(p50_pct):
    """True when the P50 change is outside the P50 dead-zone."""
    return p50_pct is not None and p50_pct > P50_THRESHOLD_PCT


def _sync_performance_plot_query_params(
    x_axis_label, y_axis_label, max_concurrency, colors, shapes
):
    """Persist performance-plot controls without replacing other URL filters."""
    st.query_params["section"] = "performance_plots"
    st.query_params["pp_x"] = x_axis_label
    st.query_params["pp_y"] = y_axis_label
    if max_concurrency is None:
        if "pp_conc" in st.query_params:
            del st.query_params["pp_conc"]
    else:
        st.query_params["pp_conc"] = str(max_concurrency)

    if colors:
        st.query_params["pp_colors"] = encode_query_mapping(colors)
    elif "pp_colors" in st.query_params:
        del st.query_params["pp_colors"]
    if shapes:
        st.query_params["pp_shapes"] = encode_query_mapping(shapes)
    elif "pp_shapes" in st.query_params:
        del st.query_params["pp_shapes"]


def _render_methodology_note(versions):
    if any(uses_legacy_methodology(version) for version in versions):
        st.markdown(
            "**Methodology note:** This selection includes runs using the previous warmup and rampup methodology. "
            "vLLM v0.26.0+ and RHAIIS 3.6+ use the updated benchmarking methodology."
        )


# Set global Plotly template: white background with white hover labels
_light_hover = go.layout.Template(
    layout=go.Layout(
        hoverlabel={
            "bgcolor": "white",
            "font_color": "#262730",
            "bordercolor": "#d1d5db",
        },
    ),
)
pio.templates["plotly_white_light"] = pio.templates["plotly_white"]
pio.templates["plotly_white_light"].layout.update(_light_hover.layout)
pio.templates.default = "plotly_white_light"

MLPERF_DASHBOARD_URL = "https://mlperf-dashboard-final-50577619532.us-west1.run.app"

# Import LLM-D dashboard
try:
    from llmd_dashboard import render_llmd_dashboard

    LLMD_AVAILABLE = True
except ImportError:
    LLMD_AVAILABLE = False
    print("Warning: llmd_dashboard module not found. LLM-D view will be disabled.")

# Import vLLM CPU dashboard
try:
    from cpu_dashboard import render_cpu_dashboard

    CPU_AVAILABLE = True
except ImportError:
    CPU_AVAILABLE = False
    print("Warning: cpu_dashboard module not found. vLLM CPU view will be disabled.")

# Import Omni dashboard
try:
    from omni_dashboard import render_omni_dashboard

    OMNI_AVAILABLE = True
except ImportError:
    OMNI_AVAILABLE = False
    print("Warning: omni_dashboard module not found. Omni view will be disabled.")

# Configure logging to stdout for container logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# S3 Configuration from environment variables
S3_BUCKET = os.environ.get("S3_BUCKET")
S3_KEY = os.environ.get("S3_KEY", "consolidated_dashboard.csv")
S3_KEY_LLMD = os.environ.get("S3_KEY_LLMD", "llmd-dashboard.csv")
S3_KEY_CPU = os.environ.get("S3_KEY_CPU", "cpu_dashboard.csv")
S3_KEY_OMNI = os.environ.get("S3_KEY_OMNI", "consolidated_dashboard_omni.csv")
S3_REGION = os.environ.get("S3_REGION", "us-east-1")
AWS_ACCESS_KEY_ID = os.environ.get("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.environ.get("AWS_SECRET_ACCESS_KEY")
S3_LOGS_BUCKET = os.environ.get("S3_LOGS_BUCKET", "psap-model-furnace")
S3_LOGS_PREFIX = os.environ.get("S3_LOGS_PREFIX", "logs/")
MLFLOW_BASE_URL = os.environ.get("MLFLOW_BASE_URL", "")
MLFLOW_WORKSPACE = os.environ.get("MLFLOW_WORKSPACE", "forge-rhaiis")
DEFAULT_DASHBOARD_VIEW = os.environ.get("DEFAULT_DASHBOARD_VIEW", "RHAIIS Dashboard")


# ── Overview version configuration (single source of truth) ──────
OVERVIEW_CURRENT = "RHAIIS-3.6-fast2"
OVERVIEW_PREVIOUS = "RHAIIS-3.6-fast1"
OVERVIEW_UPSTREAM = "vLLM-0.28.0"
OVERVIEW_ADDITIONAL: list[str] = []
OVERVIEW_PARITY_ACCELERATORS = ("H200", "B200", "MI355X")

# Ordered list of back-to-back release pairs for the Overview dropdown.
# Most recent pair first. `upstream` / `additional` can be None / [] when
# vLLM parity data isn't available for that release.
OVERVIEW_RELEASE_PAIRS = [
    # ── RHAIIS 3.6 release pairs ────────────────────────────────────
    {
        "current": "RHAIIS-3.6-GA",
        "previous": "RHAIIS-3.6-fast2",
        "upstream": "vLLM-0.31.0",
        "additional": [],
    },
    # ── RHAIIS 3.5 release pairs ────────────────────────────────────
    {
        "current": "RHAIIS-3.6-fast2",
        "previous": "RHAIIS-3.6-fast1",
        "upstream": "vLLM-0.28.0",
        "additional": [],
    },
    {
        "current": "RHAIIS-3.6-fast1",
        "previous": "vLLM-0.24.0",
        "upstream": "vLLM-0.26.0",
        "additional": [],
    },
    {
        "current": "RHAIIS-3.5-GA",
        "previous": "RHAIIS-3.4-GA",
        "upstream": "vLLM-0.24.0",
        "additional": [],
    },
    {
        "current": "RHAIIS-3.5-GA",
        "previous": "RHAIIS-3.5-EA2",
        "upstream": "vLLM-0.24.0",
        "additional": [],
    },
    {
        "current": "RHAIIS-3.5-EA2",
        "previous": "RHAIIS-3.5-EA1",
        "upstream": "vLLM-0.21.0",
        "additional": [],
    },
    {
        "current": "RHAIIS-3.5-EA2",
        "previous": "RHAIIS-3.4-GA",
        "upstream": "vLLM-0.21.0",
        "additional": [],
    },
    {
        "current": "RHAIIS-3.5-EA1",
        "previous": "RHAIIS-3.4-GA",
        "upstream": "vLLM-0.19.1",
        "additional": [],
    },
    # ── RHAIIS 3.4 release pairs ────────────────────────────────────
    {
        "current": "RHAIIS-3.4-GA",
        "previous": "RHAIIS-3.3",
        "upstream": "vLLM-0.18.0",
        "additional": ["vLLM-0.17.1"],
    },
    {
        "current": "RHAIIS-3.4-GA",
        "previous": "RHAIIS-3.4-EA2",
        "upstream": "vLLM-0.18.0",
        "additional": ["vLLM-0.17.1"],
    },
    {
        "current": "RHAIIS-3.4-EA2",
        "previous": "RHAIIS-3.4-EA1",
        "upstream": "vLLM-0.16.0",
        "additional": ["vLLM-0.17.1"],
    },
    {
        "current": "RHAIIS-3.4-EA1",
        "previous": "RHAIIS-3.3",
        "upstream": "vLLM-0.14.1",
        "additional": ["vLLM-0.17.1"],
    },
    # ── RHAIIS 3.3 and earlier ──────────────────────────────────────
    {
        "current": "RHAIIS-3.3",
        "previous": "RHAIIS-3.2.5",
        "upstream": "vLLM-0.13.0",
        "additional": [],
    },
    # ── Upstream vLLM-vs-vLLM release pairs ──────────────────────────
    {
        "current": "vLLM-0.33.0",
        "previous": "vLLM-0.31.0",
        "upstream": None,
        "additional": [],
    },
    {
        "current": "vLLM-0.31.0",
        "previous": "vLLM-0.28.0",
        "upstream": None,
        "additional": [],
    },
    {
        "current": "vLLM-0.28.0",
        "previous": "vLLM-0.26.0",
        "upstream": None,
        "additional": [],
    },
    {
        "current": "vLLM-0.26.0",
        "previous": "vLLM-0.24.0",
        "upstream": None,
        "additional": [],
    },
    {
        "current": "vLLM-0.24.0",
        "previous": "vLLM-0.18.0",
        "upstream": None,
        "additional": [],
    },
    {
        "current": "vLLM-0.22.0",
        "previous": "vLLM-0.21.0",
        "upstream": None,
        "additional": [],
    },
    {
        "current": "vLLM-0.21.0",
        "previous": "vLLM-0.19.1",
        "upstream": None,
        "additional": [],
    },
    {
        "current": "vLLM-0.19.1",
        "previous": "vLLM-0.18.0",
        "upstream": None,
        "additional": [],
    },
    {
        "current": "vLLM-0.20.0",
        "previous": "vLLM-0.19.0",
        "upstream": None,
        "additional": [],
    },
    {
        "current": "vLLM-0.19.0",
        "previous": "vLLM-0.18.0",
        "upstream": None,
        "additional": [],
    },
    {
        "current": "vLLM-0.18.0",
        "previous": "vLLM-0.16.0",
        "upstream": None,
        "additional": [],
    },
    {
        "current": "vLLM-0.16.0",
        "previous": "vLLM-0.14.1",
        "upstream": None,
        "additional": [],
    },
]

ACCELERATOR_DISPLAY_NAMES = {
    "H200": "NVIDIA H200",
    "MI300X": "AMD MI300X",
    "MI355X": "AMD MI355X",
    "B200": "NVIDIA B200",
    "B300": "NVIDIA B300",
    "TPU": "Google TPU",
    "Spyre": "IBM Spyre",
}


def _accel_display(name):
    """Return the full display name for an accelerator, or the raw name if unmapped."""
    return ACCELERATOR_DISPLAY_NAMES.get(name, name)


def _available_overview_versions(versions):
    """Return the vLLM and RHAIIS versions available for Overview comparisons."""
    return sorted(
        {
            str(version)
            for version in versions
            if str(version).startswith(("vLLM-", "RHAIIS-"))
        }
    )


def _source_version_series(df):
    """Return each row's original version before suffixes were split into labels."""
    versions = df["version"].astype("string").str.strip()
    if "legacy_version" not in df.columns:
        return versions

    original_versions = df["legacy_version"].astype("string").str.strip()
    return original_versions.where(original_versions.fillna("").ne(""), versions)


def _overview_version_mask(df, versions):
    """Match only rows whose original version exactly matches a selection."""
    exact_versions = {
        str(version).strip()
        for version in versions
        if version is not None and not pd.isna(version)
    }
    return _source_version_series(df).isin(exact_versions)


def _overview_rows_for_versions(df, versions):
    """Return Overview rows matching the selected source version strings exactly."""
    return df.loc[_overview_version_mask(df, versions)].copy()


def _default_overview_pair(available_versions):
    """Return the first configured pair with exact data for both versions."""
    available_versions = set(available_versions)
    return next(
        (
            pair
            for pair in OVERVIEW_RELEASE_PAIRS
            if pair["current"] in available_versions
            and pair["previous"] in available_versions
        ),
        None,
    )


def read_s3_object(bucket: str, key: str, region: str = "us-east-1") -> bytes:
    """Read an S3 object using configured, IAM, or anonymous access."""
    try:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config

        if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY:
            s3_client = boto3.client(
                "s3",
                region_name=region,
                aws_access_key_id=AWS_ACCESS_KEY_ID,
                aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
            )
        else:
            try:
                s3_client = boto3.client("s3", region_name=region)
                s3_client.head_object(Bucket=bucket, Key=key)
            except Exception:
                s3_client = boto3.client(
                    "s3",
                    region_name=region,
                    config=Config(signature_version=UNSIGNED),
                )

        response = s3_client.get_object(Bucket=bucket, Key=key)
        return cast(bytes, response["Body"].read())
    except ImportError:
        raise ImportError(
            "boto3 is required for S3 access. Install with: pip install boto3"
        )


def read_csv_from_s3(bucket: str, key: str, region: str = "us-east-1") -> pd.DataFrame:
    """Read a CSV file from S3 bucket.

    Args:
        bucket: S3 bucket name.
        key: S3 object key (path to file in bucket).
        region: AWS region name.

    Returns:
        DataFrame with the CSV data.

    Raises:
        Exception: If unable to read from S3.
    """
    try:
        return pd.read_csv(io.BytesIO(read_s3_object(bucket, key, region)))
    except Exception as e:
        raise Exception(
            f"Failed to read from S3 bucket '{bucket}', key '{key}': {str(e)}"
        )


@st.cache_data(ttl=300)
def fetch_log_from_s3(uuid_str: str) -> tuple:
    """Fetch a log file from S3 for the given UUID.

    Returns:
        (True, log_content) on success, (False, error_message) on failure.
    """
    key = f"{S3_LOGS_PREFIX}{uuid_str}.log"
    try:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config

        if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY:
            s3_client = boto3.client(
                "s3",
                region_name=S3_REGION,
                aws_access_key_id=AWS_ACCESS_KEY_ID,
                aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
            )
        else:
            try:
                s3_client = boto3.client("s3", region_name=S3_REGION)
                s3_client.head_object(Bucket=S3_LOGS_BUCKET, Key=key)
            except Exception:
                s3_client = boto3.client(
                    "s3",
                    region_name=S3_REGION,
                    config=Config(signature_version=UNSIGNED),
                )

        response = s3_client.get_object(Bucket=S3_LOGS_BUCKET, Key=key)
        return (True, response["Body"].read().decode("utf-8"))

    except ImportError:
        return (False, "boto3 is required for S3 access.")
    except Exception as e:
        err = str(e)
        if any(k in err for k in ("NoSuchKey", "404", "Not Found", "AccessDenied")):
            return (False, f"Log not available for UUID: {uuid_str}")
        return (False, f"Failed to fetch log: {err}")


def get_csv_source() -> str:
    """Determine the CSV data source (S3 or local).

    Returns:
        'S3' if S3_BUCKET is configured, otherwise 'local'.
    """
    return "S3" if S3_BUCKET else "local"


def get_logo_base64():
    """Load and encode the Red Hat logo as base64.

    Returns:
        Base64 encoded string of the logo image, or None if file not found.
    """
    logo_path = Path(__file__).parent / "assets" / "RedHat-logo.png"
    try:
        with open(logo_path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except FileNotFoundError:
        return None


@st.cache_data(ttl=300)  # Cache for 5 minutes max
def load_data(file_path, cache_key=None):
    """Load and preprocess performance data from CSV file or S3.

    If S3_BUCKET environment variable is set, data is loaded from S3.
    Otherwise, falls back to local file system.

    Args:
        file_path: Path to the CSV file to load (used as fallback or S3 key).
        cache_key: Optional cache key for cache invalidation.

    Returns:
        DataFrame with loaded and processed data, or None if error occurs.
    """
    try:
        # Try S3 first if configured
        if S3_BUCKET:
            try:
                df = read_csv_from_s3(S3_BUCKET, S3_KEY, S3_REGION)
                logger.info(
                    f"Successfully loaded data from S3: s3://{S3_BUCKET}/{S3_KEY}"
                )
            except Exception as s3_error:
                logger.warning(
                    f"S3 load failed ({s3_error}), falling back to local file"
                )
                df = pd.read_csv(file_path)
        else:
            logger.info(f"Loading data from local file: {file_path}")
            df = pd.read_csv(file_path)

        df["run"] = df["run"].str.strip()
        df["accelerator"] = df["accelerator"].str.strip()
        df["model"] = df["model"].str.strip()
        df["version"] = df["version"].str.strip()
        df["TP"] = pd.to_numeric(df["TP"], errors="coerce")
        df = normalize_taxonomy_columns(df)

        # Filter out rows with missing critical fields - these indicate data quality issues
        initial_row_count = len(df)
        df = df.dropna(subset=["accelerator", "model", "version"])
        dropped_rows = initial_row_count - len(df)
        if dropped_rows > 0:
            logger.warning(
                f"Dropped {dropped_rows} rows with missing accelerator/model/version"
            )

        return df
    except FileNotFoundError:
        st.error(
            f"Error: The data file was not found at '{file_path}'. Please make sure the file exists."
        )
        return None
    except Exception as e:
        st.error(f"Error loading data from '{file_path}': {str(e)}")
        return None


def geometric_mean(values):
    """Geometric mean of positive values. Accepts a list or pandas Series."""
    if hasattr(values, "values"):
        positive = values[values > 0].values
    else:
        positive = [v for v in values if v > 0]
    if len(positive) == 0:
        return None
    return float(np.exp(np.mean(np.log(positive))))


def _compare_ttft(current, previous, concurrencies):
    """Compare TTFT with equal weight per matched concurrency level."""
    columns = ["ttft_median", "ttft_p95"]
    concurrency = "intended concurrency"

    def per_level(frame):
        values = frame.reindex(columns=[concurrency, *columns])
        values = values.loc[values[concurrency].isin(concurrencies)].copy()
        latency = values[columns].apply(pd.to_numeric, errors="coerce")
        values[columns] = latency.where(np.isfinite(latency) & latency.gt(0))
        return values.groupby(concurrency, observed=True)[columns].median()

    current_levels = per_level(current)
    previous_levels = per_level(previous)

    def change_pct(pairs):
        # Round away floating point noise at the exact percentage boundaries.
        log_ratios = np.log(pairs["current"]) - np.log(pairs["previous"])
        return round(float(np.expm1(log_ratios.mean()) * 100), 10)

    def compare(column, threshold_pct, floor_ms=0):
        pairs = pd.concat(
            [
                previous_levels[column].rename("previous"),
                current_levels[column].rename("current"),
            ],
            axis=1,
            join="inner",
        ).dropna()
        pct = change_pct(pairs) if not pairs.empty else None
        direction = 0
        if pct is not None and abs(pct) > threshold_pct:
            direction = 1 if pct > 0 else -1

        delay = pairs["current"] - pairs["previous"]
        relative_cutoff = pairs["previous"] * threshold_pct
        return {
            "pairs": pairs,
            "pct": pct,
            "before": geometric_mean(pairs["previous"]),
            "after": geometric_mean(pairs["current"]),
            "direction": direction,
            "slower_levels": int(
                ((delay > floor_ms) & (delay * 100 > relative_cutoff)).sum()
            ),
            "faster_levels": int(
                ((delay < -floor_ms) & (delay * 100 < -relative_cutoff)).sum()
            ),
        }

    p50 = compare("ttft_median", P50_THRESHOLD_PCT)
    p95 = compare("ttft_p95", P95_THRESHOLD_PCT, TTFT_P95_DELAY_FLOOR_MS)
    p50_direction = p50["direction"]
    p95_direction = p95["direction"]

    status = "similar"
    review_reasons = []
    if p50_direction or p95_direction:
        status = "review"
        if p50_direction == p95_direction:
            change = "a slowdown" if p95_direction > 0 else "an improvement"
            key = "slower_levels" if p95_direction > 0 else "faster_levels"
            for label, metric, cutoff in (
                ("P50", p50, f"{P50_THRESHOLD_PCT:.0f}%"),
                (
                    "P95",
                    p95,
                    f"both {P95_THRESHOLD_PCT:.0f}% and "
                    f"{TTFT_P95_DELAY_FLOOR_MS / 1000:.1f} s",
                ),
            ):
                if metric[key] < TTFT_MIN_QUALIFYING_LEVELS:
                    review_reasons.append(
                        f"{label} changed {metric['pct']:+.1f}% overall. Only "
                        f"{metric[key]} of {len(metric['pairs'])} matched concurrency "
                        f"levels showed {change} of more than {cutoff} "
                        f"(minimum {TTFT_MIN_QUALIFYING_LEVELS})."
                    )
            if not review_reasons:
                status = "regression" if p95_direction > 0 else "improvement"
        elif p50_direction and p95_direction:
            review_reasons.append(
                f"The P50 ({p50['pct']:+.1f}%) and P95 ({p95['pct']:+.1f}%) "
                "geometric means moved in opposite directions."
            )
        else:
            if p50_direction:
                changed, other, other_pct, cutoff = (
                    "P50",
                    "P95",
                    p95["pct"],
                    P95_THRESHOLD_PCT,
                )
            else:
                changed, other, other_pct, cutoff = (
                    "P95",
                    "P50",
                    p50["pct"],
                    P50_THRESHOLD_PCT,
                )
            changed_cutoff = P50_THRESHOLD_PCT if p50_direction else P95_THRESHOLD_PCT
            review_reasons.append(
                f"{changed} crossed its geometric mean threshold of {changed_cutoff:.0f}%."
            )
            if other_pct is None:
                review_reasons.append(f"{other} has no matched values.")
            else:
                review_reasons.append(
                    f"{other} stayed within ±{cutoff:.0f}% ({other_pct:+.1f}%)."
                )

    details = []
    for label, metric in (("P95", p95), ("P50", p50)):
        before, after = metric["before"], metric["after"]
        if before is None or after is None:
            details.append(f"{label} unavailable")
        else:
            count = len(metric["pairs"])
            details.append(
                f"{label} {before / 1000:.2f} → {after / 1000:.2f} s "
                f"({metric['pct']:+.1f}%, {(after - before) / 1000:+.2f} s) · "
                f"{metric['faster_levels']}/{count} faster, "
                f"{metric['slower_levels']}/{count} slower beyond thresholds"
            )

    if p95_direction:
        direction_label = "slower" if p95_direction > 0 else "faster"
        if p50_direction == p95_direction:
            details.append(f"P50 also {direction_label}")
        elif p50_direction:
            p50_label = "slower" if p50_direction > 0 else "faster"
            details.append(f"P50 {p50_label} while P95 {direction_label}")
        elif p50["pct"] is not None:
            details.append("P95 only in the geometric mean")

        p95_pairs = p95["pairs"]
        if len(p95_pairs) == 1:
            details.append("Only one matched P95 level")
        else:
            ratios = p95_pairs["current"] / p95_pairs["previous"]
            most_influential = (p95_direction * ratios).idxmax()
            without_it = change_pct(p95_pairs.drop(index=most_influential))
            if p95_direction * without_it <= P95_THRESHOLD_PCT:
                details.append(
                    f"P95 flag depends on C={most_influential:g} "
                    f"(without it {without_it:+.1f}%)"
                )
        delta_in_direction = p95_direction * (
            p95_pairs["current"] - p95_pairs["previous"]
        )
        if (delta_in_direction <= TTFT_P95_DELAY_FLOOR_MS).all():
            details.append(
                f"No P95 level is more than "
                f"{TTFT_P95_DELAY_FLOOR_MS / 1000:.1f} s {direction_label}"
            )
    elif p50_direction:
        details.append("P50 slower" if p50_direction > 0 else "P50 faster")

    return {
        "TTFT P50": p50,
        "TTFT P95": p95,
        "status": status,
        "review_reason": " ".join(review_reasons),
        "detail": " · ".join(details),
    }


def _format_ttft_p95_summary(ttft, version):
    """Display the P95 delta with the combined P50/P95 status."""
    pct = ttft["TTFT P95"]["pct"]
    status = ttft["status"]
    symbols = {"regression": "🔴", "improvement": "🟢", "review": "🟡", "similar": "🟡"}
    if pct is None:
        return "🟡 N/A · Review" if status == "review" else "N/A"
    sign = "+" if pct > 0 else ""
    suffix = " · Review" if status == "review" else ""
    return f"{symbols[status]} {version} ({sign}{pct:.1f}%){suffix}"


def compare_two_datasets(data_a, data_b, metric_config, user_conc_set):
    """Compare two DataFrames (versions or models) on a metric. Returns (pct_diff, a_is_better, a_peak_conc, b_peak_conc, is_similar)."""
    column = metric_config["column"]
    aggregation = metric_config["aggregation"]
    higher_is_better = metric_config["higher_is_better"]

    a_conc = set(data_a["intended concurrency"].dropna().unique())
    b_conc = set(data_b["intended concurrency"].dropna().unique())
    common = a_conc.intersection(b_conc)

    if aggregation == "geom_mean":
        common = common.intersection(user_conc_set)

    if not common:
        return None, None, None, None, None

    a_common = data_a[data_a["intended concurrency"].isin(common)]
    b_common = data_b[data_b["intended concurrency"].isin(common)]

    a_vals = a_common[column].dropna().tolist()
    b_vals = b_common[column].dropna().tolist()

    if not a_vals or not b_vals:
        return None, None, None, None, None

    if aggregation == "peak":
        if higher_is_better:
            a_val, b_val = max(a_vals), max(b_vals)
            a_peak_conc = int(
                a_common.loc[a_common[column].idxmax(), "intended concurrency"]
            )
            b_peak_conc = int(
                b_common.loc[b_common[column].idxmax(), "intended concurrency"]
            )
        else:
            a_val, b_val = min(a_vals), min(b_vals)
            a_peak_conc = int(
                a_common.loc[a_common[column].idxmin(), "intended concurrency"]
            )
            b_peak_conc = int(
                b_common.loc[b_common[column].idxmin(), "intended concurrency"]
            )
    else:
        a_val = geometric_mean(a_vals)
        b_val = geometric_mean(b_vals)
        a_peak_conc = None
        b_peak_conc = None

    if a_val is None or b_val is None or b_val == 0:
        return None, None, None, None, None

    pct_diff = ((a_val - b_val) / b_val) * 100
    a_better = pct_diff > 0 if higher_is_better else pct_diff < 0

    return (
        pct_diff,
        a_better,
        a_peak_conc,
        b_peak_conc,
        is_similar_change(pct_diff, column),
    )


def _resolve_baseline_df(h200_df, baseline, fallback_version, profile_full):
    """Build a baseline DataFrame using the preferred (fallback) version per model.

    For each model, rows from ``fallback_version`` are used when available;
    otherwise rows from ``baseline`` are used.  When the preferred version has
    NaN TP for a model that has a known TP in the base version, the base TP is
    carried over so downstream (model, TP) matching still works.
    """
    preferred = h200_df[
        (h200_df["version"] == fallback_version) & (h200_df["profile"] == profile_full)
    ].copy()
    base = h200_df[
        (h200_df["version"] == baseline) & (h200_df["profile"] == profile_full)
    ]
    if preferred.empty:
        return base.copy()
    if base.empty:
        return preferred.copy()

    base_tp_map = (
        base.dropna(subset=["TP"])
        .drop_duplicates(subset=["model"])
        .set_index("model")["TP"]
        .to_dict()
    )
    nan_tp_mask = preferred["TP"].isna()
    if nan_tp_mask.any():
        preferred.loc[nan_tp_mask, "TP"] = preferred.loc[nan_tp_mask, "model"].map(
            base_tp_map
        )

    preferred_models = set(preferred["model"].unique())
    fallback_rows = base[~base["model"].isin(preferred_models)]
    return pd.concat([preferred, fallback_rows], ignore_index=True)


PROFILE_DETAILS = {
    "1000/1000": {
        "name": "Balanced Profile",
        "prompt_tokens": "1000",
        "output_tokens": "1000",
        "description": "Equal-length prompts and responses.",
    },
    "512/2048": {
        "name": "Heterogeneous",
        "prompt_tokens": "512 (stdev=128, min=1, max=1024)",
        "output_tokens": "2048 (stdev=512, min=1, max=4096)",
        "description": "Variable-length requests with longer responses on average.",
    },
    "8000/1000": {
        "name": "Prefill-Heavy",
        "prompt_tokens": "8000",
        "output_tokens": "1000",
        "samples": "50",
        "description": "Long prompts with moderate-length responses.",
    },
    "100000/1000": {
        "name": "Long Context Prefill-Heavy",
        "prompt_tokens": "100000",
        "output_tokens": "1000",
        "samples": "10",
        "description": "Very long prompts with moderate-length responses.",
    },
    "8000/800": {
        "name": "Heavy Heterogeneous",
        "prompt_tokens": "8000 (stdev=8500, min=50, max=30000)",
        "output_tokens": "800 (stdev=1500, min=20, max=8000)",
        "description": (
            "Simulates realistic chat patterns with large prompts and smaller "
            "outputs. Samples 450 seconds of traffic."
        ),
    },
    "128/128": {
        "name": "Multi-turn Profile",
        "prompt_tokens": "128",
        "output_tokens": "128",
        "turns": "5",
        "prefix_tokens": "512",
        "prefix_count": "10,000",
        "description": "Multi-turn conversation benchmark with 5 turns and 512-token prefix.",
        "aliases": ["Multi-turn"],
    },
}

PROFILE_PAIRS_BY_LABEL = {
    "Profile A: Balanced (1k/1k)": "1000/1000",
    "Profile B: Variable Workload (512/2k)": "512/2048",
    "Profile C: Large Prompt (2k/128)": "2048/128",
    "Profile D: Prefill Heavy (8k/1k)": "8000/1000",
    "Profile E: Long Context (100k/1k)": "100000/1000",
    "Profile F: Heavy Heterogeneous (8k/800)": "8000/800",
}
HIDDEN_MAIN_FILTER_PAIRS = {"2048/128"}


def assign_profile_vectorized(df):
    """Assigns human-readable profile names based on token counts (vectorized)."""
    prompt = df["prompt toks"]
    output = df["output toks"]
    conditions = [
        (prompt == 1000) & (output == 1000),
        (prompt == 512) & (output == 2048),
        (prompt == 2048) & (output == 128),
        (prompt == 8000) & (output == 1000),
        (prompt == 100000) & (output == 1000),
        (prompt == 8000) & (output == 800),
    ]
    choices = [
        "Profile A: Balanced (1k/1k)",
        "Profile B: Variable Workload (512/2k)",
        "Profile C: Large Prompt (2k/128)",
        "Profile D: Prefill Heavy (8k/1k)",
        "Profile E: Long Context (100k/1k)",
        "Profile F: Heavy Heterogeneous (8k/800)",
    ]
    return np.select(conditions, choices, default="Custom ISL/OSL")


def clean_profile_name(profile_name):
    """Extract only the token counts in parentheses from profile names."""
    if profile_name and "(" in profile_name and ")" in profile_name:
        start_idx = profile_name.find("(")
        end_idx = profile_name.find(")", start_idx)
        if start_idx != -1 and end_idx != -1:
            return profile_name[start_idx : end_idx + 1]
    return profile_name


def format_custom_isl_osl(pair):
    """Human-readable label for a custom ISL/OSL pair."""
    if pair == "0/0":
        return "Real Dataset (0/0)"
    return pair


def _profile_option_label(profile):
    """Show the ISL/OSL pair while preserving the stored profile value."""
    return PROFILE_PAIRS_BY_LABEL.get(profile, profile)


def _multiturn_pair_label(pair):
    """Avoid calling a multi-turn 1000/1000 run a balanced single-turn run."""
    return f"{pair} — Multi-turn reference" if pair == "128/128" else pair


def _render_profile_guide():
    st.markdown(
        "**ISL** is input sequence length (prompt tokens). **OSL** is output "
        "sequence length (generated tokens). These are reference workload definitions."
    )
    st.markdown("stdev = standard deviation; min/max = token-count bounds.")
    for pair, details in PROFILE_DETAILS.items():
        st.markdown(f"**{pair} — {details['name']}**")
        st.markdown(
            f"ISL: {details['prompt_tokens']} · OSL: {details['output_tokens']}"
        )
        extras = []
        if "samples" in details:
            extras.append(f"{details['samples']} samples")
        if "turns" in details:
            extras.append(f"{details['turns']} turns")
        if "prefix_tokens" in details:
            extras.append(f"Prefix tokens: {details['prefix_tokens']}")
        if "prefix_count" in details:
            extras.append(f"Prefix count: {details['prefix_count']}")
        if extras:
            st.markdown(" · ".join(extras))
        if "description" in details:
            st.markdown(details["description"])
    st.markdown(
        "Multi-turn runs can use other ISL/OSL pairs, turn counts, and prefix "
        "settings. Check the run filters for exact values. Custom pairs show their "
        "input/output token counts; 0/0 denotes a real dataset."
    )


def _render_profile_guide_popover():
    with st.popover("ℹ️ Profile guide"):
        _render_profile_guide()


def _display_profile(profile, custom_isl_osl=""):
    """Return the display string for a profile, using the custom ISL/OSL pair when applicable."""
    if custom_isl_osl:
        return format_custom_isl_osl(custom_isl_osl)
    return clean_profile_name(profile)


def create_kpi_card(title, value, subtitle="", format_func=None):
    """Create a styled KPI card."""
    formatted_value = format_func(value) if format_func else str(value)

    card_html = f"""
    <div class="kpi-card">
        <div class="kpi-title">{title}</div>
        <div class="kpi-value">{formatted_value}</div>
        <div class="kpi-subtitle">{subtitle}</div>
    </div>
    """
    return card_html


def keep_expander_open(expander_key):
    """Helper function to keep an expander open after widget interaction."""
    st.session_state[expander_key] = True


@st.cache_data(ttl=600)
def load_rhaiis_dataset(dataset_name):
    """Load a pre-generated CSV summary for a RHAIIS benchmark dataset.

    Args:
        dataset_name: Friendly name of the dataset (e.g., 'DeepSeek-R1')

    Returns:
        DataFrame with at least 'input_length' column (and optionally
        'output_length'), or None if not available.
    """
    dataset_map = {
        "DeepSeek-R1": "datasets/summaries/deepseek-r1.csv",
        "GPT-OSS Perf Eval": "datasets/summaries/gpt-oss.csv",
        "ShareGPT Vicuna": "datasets/summaries/sharegpt-vicuna.csv",
        "SWE-Bench Lite": "datasets/summaries/swebench-lite.csv",
    }

    if dataset_name not in dataset_map:
        return None

    csv_path = dataset_map[dataset_name]

    if not os.path.exists(csv_path):
        return None

    try:
        data = pd.read_csv(csv_path)
        if "input_length" not in data.columns:
            st.error(
                f"Dataset CSV must contain an 'input_length' column. Found: {list(data.columns)}"
            )
            return None
        return data
    except Exception as e:
        st.error(f"Error loading dataset summary: {e}")
        return None


def create_rhaiis_dataset_histograms(data):
    """Create histograms for input and output token lengths.

    Args:
        data: DataFrame containing at least 'input_length' column,
              and optionally 'output_length'.

    Returns:
        Tuple of (input histogram figure, output histogram figure or None)
    """
    if data is None or data.empty:
        return None, None

    input_col = None
    output_col = None

    for col in data.columns:
        col_lower = col.lower()
        if "input" in col_lower and (
            "length" in col_lower or "len" in col_lower or "token" in col_lower
        ):
            input_col = col
        elif "output" in col_lower and (
            "length" in col_lower or "len" in col_lower or "token" in col_lower
        ):
            output_col = col

    if input_col is None:
        st.warning(
            f"Could not find input length column. Available columns: {list(data.columns)}"
        )
        return None, None

    # --- Input token histogram ---
    input_data = data[input_col].dropna()
    input_mean = input_data.mean()
    input_median = input_data.median()
    input_min = input_data.min()
    input_max = input_data.max()

    fig_input = go.Figure()
    fig_input.add_trace(
        go.Histogram(
            x=input_data,
            nbinsx=50,
            marker_color="#1f77b4",
            marker_line={"color": "#0d3d5c", "width": 1},
            name="Input Tokens",
        )
    )
    fig_input.add_vline(
        x=input_mean,
        line_dash="dash",
        line_color="black",
        annotation_text=f"Mean: {input_mean:.2f}",
        annotation_position="top left",
    )
    fig_input.add_vline(
        x=input_median,
        line_dash="dot",
        line_color="red",
        annotation_text=f"Median: {input_median:.2f}",
        annotation_position="top",
    )
    fig_input.add_vline(
        x=input_max,
        line_dash="dashdot",
        line_color="green",
        annotation_text=f"Max: {int(input_max)}",
        annotation_position="top right",
    )
    fig_input.update_layout(
        title=(
            f"Histogram of Input Token Length<br>"
            f"<sub>Mean: {input_mean:.2f}, Median: {input_median:.2f}, "
            f"Min: {int(input_min)}, Max: {int(input_max)}</sub>"
        ),
        xaxis_title="Input Token Length",
        yaxis_title="Frequency",
        showlegend=False,
        height=400,
    )

    # --- Output token histogram (if available) ---
    fig_output = None
    if output_col is not None:
        output_data = data[output_col].dropna()
        if not output_data.empty:
            output_mean = output_data.mean()
            output_median = output_data.median()
            output_min = output_data.min()
            output_max = output_data.max()

            fig_output = go.Figure()
            fig_output.add_trace(
                go.Histogram(
                    x=output_data,
                    nbinsx=50,
                    marker_color="#8B4513",
                    marker_line={"color": "#5c2a0a", "width": 1},
                    name="Output Tokens",
                )
            )
            fig_output.add_vline(
                x=output_mean,
                line_dash="dash",
                line_color="black",
                annotation_text=f"Mean: {output_mean:.2f}",
                annotation_position="top left",
            )
            fig_output.add_vline(
                x=output_median,
                line_dash="dot",
                line_color="red",
                annotation_text=f"Median: {output_median:.2f}",
                annotation_position="top",
            )
            fig_output.add_vline(
                x=output_max,
                line_dash="dashdot",
                line_color="green",
                annotation_text=f"Max: {int(output_max)}",
                annotation_position="top right",
            )
            fig_output.update_layout(
                title=(
                    f"Histogram of Output Token Length<br>"
                    f"<sub>Mean: {output_mean:.2f}, Median: {output_median:.2f}, "
                    f"Min: {int(output_min)}, Max: {int(output_max)}</sub>"
                ),
                xaxis_title="Output Token Length",
                yaxis_title="Frequency",
                showlegend=False,
                height=400,
            )

    return fig_input, fig_output


def _short_model_name(full_name):
    """Extract a short display name from a full model path."""
    name = full_name.split("/")[-1] if "/" in full_name else full_name
    for suffix in ["-Instruct", "-instruct", "-dynamic"]:
        name = name.replace(suffix, "")
    return name


_FAMILY_PATTERNS = [
    ("Llama", ["llama"]),
    ("Granite", ["granite"]),
    ("Mixtral", ["mixtral"]),
    ("Mistral", ["mistral", "ministral"]),
    ("Falcon", ["falcon"]),
    ("Qwen", ["qwen"]),
    ("DeepSeek", ["deepseek"]),
    ("Nemotron", ["nemotron"]),
    ("BART", ["bart"]),
    ("Gemma", ["gemma"]),
    ("GLM", ["glm"]),
]


def _model_family(model_name):
    """Map a full model name to its model family."""
    lower = model_name.lower()
    for family, keywords in _FAMILY_PATTERNS:
        if any(kw in lower for kw in keywords):
            return family
    if "/" in model_name:
        return model_name.split("/")[0]
    return model_name


def _compute_overview_data(
    df,
    current=None,
    previous=None,
    upstream=OVERVIEW_UPSTREAM,
    additional=None,
    parity_current=None,
):
    """Compute overview metrics for a given release pair."""
    CURRENT = current or OVERVIEW_CURRENT
    PREVIOUS = previous or OVERVIEW_PREVIOUS
    VLLM = upstream
    if additional is None:
        additional = OVERVIEW_ADDITIONAL

    metrics_cfg = {
        "Throughput": {
            "column": "output_tok/sec",
            "aggregation": "geom_mean",
            "higher_is_better": True,
        },
        "TTFT P95": {
            "column": "ttft_p95",
            "aggregation": "geom_mean",
            "higher_is_better": False,
        },
        "ITL P95": {
            "column": "itl_p95",
            "aggregation": "geom_mean",
            "higher_is_better": False,
        },
        "E2E Latency": {
            "column": "request_latency_median",
            "aggregation": "geom_mean",
            "higher_is_better": False,
        },
    }

    itl_p50_cfg = {
        "column": "itl_median",
        "aggregation": "geom_mean",
        "higher_is_better": False,
    }
    total_tput_cfg = {
        "column": "total_tok/sec",
        "aggregation": "geom_mean",
        "higher_is_better": True,
    }

    df_curr = _overview_rows_for_versions(df, [CURRENT])
    df_prev = _overview_rows_for_versions(df, [PREVIOUS])
    df_parity = _overview_rows_for_versions(df, [parity_current or CURRENT])
    df_vllm = _overview_rows_for_versions(df, [VLLM]) if VLLM else df.iloc[0:0].copy()

    def _combos(d):
        return set(
            zip(
                d["model"],
                d["TP"],
                d["accelerator"],
                d["profile"],
                d["custom_isl_osl"],
                d["dataset"],
                d["spec_decoding"],
                d["prefix_caching"],
                d["turns"],
            )
        )

    common_combos = sorted(_combos(df_curr) & _combos(df_prev))

    # Per-combo metric deltas (current vs previous)
    combo_results = []
    for model, tp, accel, profile, cisl_osl, dset, sdec, pcache, turns in common_combos:
        mask_c = (
            (df_curr["model"] == model)
            & (df_curr["TP"] == tp)
            & (df_curr["accelerator"] == accel)
            & (df_curr["profile"] == profile)
            & (df_curr["custom_isl_osl"] == cisl_osl)
            & (df_curr["dataset"] == dset)
            & (df_curr["spec_decoding"] == sdec)
            & (df_curr["prefix_caching"] == pcache)
            & (df_curr["turns"] == turns)
        )
        mask_p = (
            (df_prev["model"] == model)
            & (df_prev["TP"] == tp)
            & (df_prev["accelerator"] == accel)
            & (df_prev["profile"] == profile)
            & (df_prev["custom_isl_osl"] == cisl_osl)
            & (df_prev["dataset"] == dset)
            & (df_prev["spec_decoding"] == sdec)
            & (df_prev["prefix_caching"] == pcache)
            & (df_prev["turns"] == turns)
        )
        cd, pd_ = df_curr[mask_c], df_prev[mask_p]
        all_conc = set(cd["intended concurrency"].dropna().unique()) | set(
            pd_["intended concurrency"].dropna().unique()
        )
        conc_for_geomean = {c for c in all_conc if c > 1}
        row = {
            "model": model,
            "short_name": _short_model_name(model),
            "tp": tp,
            "accelerator": accel,
            "profile": profile,
            "custom_isl_osl": cisl_osl,
            "dataset": dset,
            "spec_decoding": sdec,
            "prefix_caching": pcache,
            "turns": turns,
        }
        for mname, mc in metrics_cfg.items():
            pct, better, _, _, similar = compare_two_datasets(
                cd, pd_, mc, conc_for_geomean
            )
            row[f"{mname}_pct"] = pct
            row[f"{mname}_better"] = better
            row[f"{mname}_similar"] = similar
        row["ITL P50_pct"] = compare_two_datasets(
            cd, pd_, itl_p50_cfg, conc_for_geomean
        )[0]
        ttft = _compare_ttft(cd, pd_, conc_for_geomean)
        row["ttft_heatmap"] = {
            "pct": ttft["TTFT P95"]["pct"],
            "status": ttft["status"],
            "detail": ttft["detail"],
        }
        total_pct, total_better, _, _, total_similar = compare_two_datasets(
            cd, pd_, total_tput_cfg, conc_for_geomean
        )
        row["Total Throughput_pct"] = total_pct
        row["Total Throughput_better"] = total_better
        row["Total Throughput_similar"] = total_similar
        combo_results.append(row)

    # --- Aggregate KPIs ---
    tput_pcts = [
        r["Throughput_pct"] for r in combo_results if r["Throughput_pct"] is not None
    ]
    best_gain = max(tput_pcts) if tput_pcts else 0.0

    # Normalise so positive = good, negative = bad for every metric
    all_normalised = []
    for r in combo_results:
        for mname, mc in metrics_cfg.items():
            pct = r.get(f"{mname}_pct")
            if pct is not None and not r.get(f"{mname}_similar"):
                all_normalised.append(pct if mc["higher_is_better"] else -pct)
    worst_regression = min(all_normalised) if all_normalised else 0.0

    total_cmp = sum(1 for r in combo_results if r.get("Throughput_pct") is not None)
    losses = sum(
        1
        for r in combo_results
        if r.get("Throughput_pct") is not None
        and not r.get("Throughput_better")
        and not r.get("Throughput_similar")
    )
    win_rate = ((total_cmp - losses) / total_cmp * 100) if total_cmp > 0 else 100.0

    models_tested = df_curr["model"].nunique()
    models_list = sorted(df_curr["model"].unique())
    accels_covered = df_curr["accelerator"].nunique()
    accels_list = sorted(df_curr["accelerator"].unique())
    health = (
        "Healthy" if win_rate >= 90 else ("Warning" if win_rate >= 70 else "Regression")
    )

    # Identify which combo produced the best gain / worst regression
    best_gain_combo = None
    for r in combo_results:
        if r.get("Throughput_pct") == best_gain and best_gain > 0:
            best_gain_combo = r
            break

    worst_reg_combo = None
    worst_reg_metric = None
    for r in combo_results:
        for mname, mc in metrics_cfg.items():
            pct = r.get(f"{mname}_pct")
            if pct is not None and not r.get(f"{mname}_similar"):
                norm = pct if mc["higher_is_better"] else -pct
                if abs(norm - worst_regression) < 0.01:
                    worst_reg_combo = r
                    worst_reg_metric = mname

    # Win/loss/neutral breakdown per combo (±NEUTRAL_THRESHOLD_PCT dead-zone)
    win_combos = [
        r
        for r in combo_results
        if r.get("Throughput_better") is True and not r.get("Throughput_similar")
    ]
    loss_combos = [
        r
        for r in combo_results
        if r.get("Throughput_pct") is not None
        and not r.get("Throughput_better")
        and not r.get("Throughput_similar")
    ]
    neutral_combos = [
        r
        for r in combo_results
        if r.get("Throughput_pct") is not None and r.get("Throughput_similar")
    ]

    # --- Per-accelerator rollup ---
    accel_rollup = {}
    for accel in sorted({r["accelerator"] for r in combo_results}):
        ar = [r for r in combo_results if r["accelerator"] == accel]
        tv = [r["Throughput_pct"] for r in ar if r["Throughput_pct"] is not None]
        avg_tput = float(np.mean(tv)) if tv else 0.0
        at = sum(1 for r in ar if r.get("Throughput_pct") is not None)
        al = sum(
            1
            for r in ar
            if r.get("Throughput_pct") is not None
            and not r.get("Throughput_better")
            and not r.get("Throughput_similar")
        )
        awr = ((at - al) / at * 100) if at > 0 else 100.0

        worst_m, worst_v, worst_raw = None, 0.0, 0.0
        for r in ar:
            for mname, mc in metrics_cfg.items():
                pct = r.get(f"{mname}_pct")
                if pct is not None and not r.get(f"{mname}_similar"):
                    norm = pct if mc["higher_is_better"] else -pct
                    if norm < worst_v:
                        worst_v, worst_m, worst_raw = norm, mname, pct

        ah = "Healthy" if awr >= 90 else ("Warning" if awr >= 70 else "Regression")
        accel_rollup[accel] = {
            "n_models": len({r["model"] for r in ar}),
            "avg_tput_pct": avg_tput,
            "win_rate": awr,
            "health": ah,
            "worst_metric": worst_m,
            "worst_val": worst_v,
            "worst_raw_pct": worst_raw,
            "results": ar,
        }

    # --- Per-model-family rollup ---
    family_buckets = {}
    for r in combo_results:
        fam = _model_family(r["model"])
        family_buckets.setdefault(fam, []).append(r)

    family_rollup = {}
    for fam, results in sorted(family_buckets.items()):
        tv = [r["Throughput_pct"] for r in results if r["Throughput_pct"] is not None]
        avg_tput = float(np.mean(tv)) if tv else 0.0
        ft = sum(1 for r in results if r.get("Throughput_pct") is not None)
        fl = sum(
            1
            for r in results
            if r.get("Throughput_pct") is not None
            and not r.get("Throughput_better")
            and not r.get("Throughput_similar")
        )
        fwr = ((ft - fl) / ft * 100) if ft > 0 else 100.0

        worst_m, worst_v, worst_raw = None, 0.0, 0.0
        for r in results:
            for mname, mc in metrics_cfg.items():
                pct = r.get(f"{mname}_pct")
                if pct is not None and not r.get(f"{mname}_similar"):
                    norm = pct if mc["higher_is_better"] else -pct
                    if norm < worst_v:
                        worst_v, worst_m, worst_raw = norm, mname, pct

        fh = "Healthy" if fwr >= 90 else ("Warning" if fwr >= 70 else "Regression")
        family_rollup[fam] = {
            "n_models": len({r["model"] for r in results}),
            "avg_tput_pct": avg_tput,
            "win_rate": fwr,
            "health": fh,
            "worst_metric": worst_m,
            "worst_val": worst_v,
            "worst_raw_pct": worst_raw,
            "results": results,
        }

    # --- vLLM comparison on supported accelerators with matching data ---
    common_vllm = sorted(_combos(df_parity) & _combos(df_vllm))
    vllm_results = []
    tput_cfg = metrics_cfg["Throughput"]
    ttft_cfg = metrics_cfg["TTFT P95"]
    itl_cfg = metrics_cfg["ITL P95"]
    for model, tp, accel, profile, cisl_osl, dset, sdec, pcache, turns in common_vllm:
        if accel not in OVERVIEW_PARITY_ACCELERATORS:
            continue
        mask_c = (
            (df_parity["model"] == model)
            & (df_parity["TP"] == tp)
            & (df_parity["accelerator"] == accel)
            & (df_parity["profile"] == profile)
            & (df_parity["custom_isl_osl"] == cisl_osl)
            & (df_parity["dataset"] == dset)
            & (df_parity["spec_decoding"] == sdec)
            & (df_parity["prefix_caching"] == pcache)
            & (df_parity["turns"] == turns)
        )
        mask_v = (
            (df_vllm["model"] == model)
            & (df_vllm["TP"] == tp)
            & (df_vllm["accelerator"] == accel)
            & (df_vllm["profile"] == profile)
            & (df_vllm["custom_isl_osl"] == cisl_osl)
            & (df_vllm["dataset"] == dset)
            & (df_vllm["spec_decoding"] == sdec)
            & (df_vllm["prefix_caching"] == pcache)
            & (df_vllm["turns"] == turns)
        )
        cd, vd = df_parity[mask_c], df_vllm[mask_v]
        all_conc = set(cd["intended concurrency"].dropna().unique()) | set(
            vd["intended concurrency"].dropna().unique()
        )
        conc_for_geomean = {c for c in all_conc if c > 1}
        pct, better, _, _, similar = compare_two_datasets(
            cd, vd, tput_cfg, conc_for_geomean
        )
        ttft_pct, ttft_better, _, _, ttft_similar = compare_two_datasets(
            cd, vd, ttft_cfg, conc_for_geomean
        )
        itl_pct, itl_better, _, _, itl_similar = compare_two_datasets(
            cd, vd, itl_cfg, conc_for_geomean
        )
        profile_label = (
            format_custom_isl_osl(cisl_osl) if cisl_osl else clean_profile_name(profile)
        )
        vllm_results.append(
            {
                "model": model,
                "short_name": _short_model_name(model),
                "profile": profile_label,
                "tp": tp,
                "pct": pct,
                "better": better,
                "similar": similar,
                "ttft_pct": ttft_pct,
                "ttft_better": ttft_better,
                "ttft_similar": ttft_similar,
                "itl_pct": itl_pct,
                "itl_better": itl_better,
                "itl_similar": itl_similar,
                "accelerator": accel,
                "profile_raw": profile,
                "custom_isl_osl": cisl_osl,
                "dataset": dset,
                "spec_decoding": sdec,
                "prefix_caching": pcache,
                "turns": turns,
            }
        )

    vllm_with_data = [r for r in vllm_results if r.get("pct") is not None]
    vllm_ttft_data = [r for r in vllm_results if r.get("ttft_pct") is not None]
    vllm_itl_data = [r for r in vllm_results if r.get("itl_pct") is not None]

    # --- New in this release (current + additional + upstream vs previous) ---
    release_versions = [CURRENT] + additional + ([VLLM] if VLLM else [])
    df_release = _overview_rows_for_versions(df, release_versions)
    new_model_names = sorted(
        set(df_release["model"].unique()) - set(df_prev["model"].unique())
    )
    new_models = []
    for m in new_model_names:
        rows = df_release[df_release["model"] == m]
        configs = sorted(
            {
                (
                    r["version"],
                    r["accelerator"],
                    r["profile"],
                    r.get("custom_isl_osl", ""),
                    r.get("dataset", ""),
                    r.get("spec_decoding", ""),
                    r.get("prefix_caching", ""),
                    r.get("turns", 1),
                )
                for _, r in rows.iterrows()
            }
        )
        new_models.append({"model": m, "configs": configs})
    new_accels = sorted(
        set(df_release["accelerator"].unique()) - set(df_prev["accelerator"].unique())
    )

    return {
        "best_gain": best_gain,
        "best_gain_combo": best_gain_combo,
        "worst_regression": worst_regression,
        "worst_reg_combo": worst_reg_combo,
        "worst_reg_metric": worst_reg_metric,
        "win_rate": win_rate,
        "win_combos": win_combos,
        "loss_combos": loss_combos,
        "neutral_combos": neutral_combos,
        "total_cmp": total_cmp,
        "models_tested": models_tested,
        "models_list": models_list,
        "accels_covered": accels_covered,
        "accels_list": accels_list,
        "health": health,
        "accel_rollup": accel_rollup,
        "family_rollup": family_rollup,
        "combo_results": combo_results,
        "vllm_results": vllm_with_data,
        "vllm_ttft_data": vllm_ttft_data,
        "vllm_itl_data": vllm_itl_data,
        "new_models": new_models,
        "new_accels": new_accels,
    }


def _hm_cell(
    pct,
    higher_is_better,
    similar=None,
    marker=False,
    tooltip=None,
    review=False,
):
    """Return styled heatmap cell HTML for a % delta."""
    if pct is None:
        label = "N/A"
        cls = "hm-similar" if review else "hm-neutral"
    else:
        norm = pct if higher_is_better else -pct
        sign = "+" if pct > 0 else ""
        label = f"{sign}{pct:.1f} %"
        if similar is None:
            similar = abs(norm) <= NEUTRAL_THRESHOLD_PCT
        if review or similar:
            cls = "hm-similar"
        elif norm > NEUTRAL_THRESHOLD_PCT:
            cls = "hm-improve-strong"
        elif norm < -NEUTRAL_THRESHOLD_PCT:
            cls = "hm-regress-strong"
        else:
            cls = "hm-similar"
    if review:
        label += (
            '<span style="display:block;font-size:0.72rem;font-weight:700">'
            "Review</span>"
        )
    if marker and pct is not None:
        label += (
            '<span class="hm-p50-flag" '
            'style="color:#dc2626;font-weight:700;margin-left:0.2rem">⚠</span>'
        )
    tooltip_attr = f' data-tooltip="{html.escape(tooltip)}"' if tooltip else ""
    return f'<span class="hm-cell {cls}"{tooltip_attr}>{label}</span>'


def _health_dots_html(health):
    """Return traffic-light dot HTML for a health status string."""
    if health == "Healthy":
        dots = '<span class="health-dot dot-grey"></span><span class="health-dot dot-grey"></span><span class="health-dot dot-green"></span>'
    elif health == "Warning":
        dots = '<span class="health-dot dot-grey"></span><span class="health-dot dot-amber"></span><span class="health-dot dot-grey"></span>'
    else:
        dots = '<span class="health-dot dot-red"></span><span class="health-dot dot-grey"></span><span class="health-dot dot-grey"></span>'
    return f'<span class="health-dots">{dots}</span>'


CA_CONFIGURATIONS = [
    {
        "label": "vLLM-0.21.0",
        "description": (
            "Performance comparison of **vLLM-0.21.0** "
            "against **sglang-0.5.11** and **TRT-LLM** (1.3.0rc13, "
            "gpt-oss-dev) on **NVIDIA H200**."
        ),
        "groups": [
            {
                "title": "vLLM vs SGLang",
                "description": (
                    "How **vLLM-0.21.0** compares to **sglang-0.5.11** "
                    "on **NVIDIA H200**."
                ),
                "baselines": ["vLLM-0.21.0"],
                "baseline_fallback": {
                    "vLLM-0.21.0": "vLLM-0.21.0-optimized",
                },
                "competitors": ["sglang-0.5.11"],
            },
            {
                "title": "vLLM vs TRT-LLM",
                "description": (
                    "How **vLLM-0.21.0** compares to **TRT-LLM** variants "
                    "on **NVIDIA H200**."
                ),
                "baselines": ["vLLM-0.21.0"],
                "baseline_fallback": {
                    "vLLM-0.21.0": "vLLM-0.21.0-optimized",
                },
                "competitors": ["TRT-LLM-1.3.0rc13", "TRT-LLM-gpt-oss-dev"],
            },
            {
                "title": "vLLM vs SGLang vs TRT-LLM (Common Models)",
                "description": (
                    "Three-way comparison of **vLLM-0.21.0** vs "
                    "**sglang-0.5.11** vs **TRT-LLM** on models "
                    "common to all three frameworks on **NVIDIA H200**. "
                    "TRT-LLM uses 1.3.0rc13 for most models and "
                    "gpt-oss-dev for gpt-oss-120b."
                ),
                "baselines": ["vLLM-0.21.0"],
                "baseline_fallback": {
                    "vLLM-0.21.0": "vLLM-0.21.0-optimized",
                },
                "competitors": ["sglang-0.5.11", "TRT-LLM"],
                "competitor_versions": {
                    "TRT-LLM": ["TRT-LLM-1.3.0rc13", "TRT-LLM-gpt-oss-dev"],
                },
                "three_way": True,
            },
        ],
    },
    {
        "label": "RHAIIS-3.4-EA2",
        "description": (
            "Performance comparison of **RHAIIS-3.4-EA2** "
            "against **sglang** and **TRT-LLM** (1.3.0rc9 - latest image, "
            "gpt-oss-dev - optimized image for gpt-oss) on **NVIDIA H200**."
        ),
        "groups": [
            {
                "title": "RHAIIS vs SGLang",
                "description": (
                    "How **RHAIIS-3.4-EA2** compares to **sglang** on **NVIDIA H200**."
                ),
                "baselines": ["RHAIIS-3.4-EA2"],
                "competitors": ["sglang-0.5.9"],
            },
            {
                "title": "RHAIIS vs TRT-LLM",
                "description": (
                    "How **RHAIIS-3.4-EA2** and **vLLM-0.17.1** compare to "
                    "**TRT-LLM** variants on **NVIDIA H200**."
                ),
                "baselines": ["RHAIIS-3.4-EA2", "vLLM-0.17.1"],
                "competitors": ["TRT-LLM-1.3.0rc9", "TRT-LLM-gpt-oss-dev"],
            },
        ],
    },
    {
        "label": "RHAIIS-3.3",
        "description": (
            "Performance comparison of **RHAIIS-3.3** and optimized competitive configurations "
            "against **sglang** and **TRT-LLM** on **NVIDIA H200**."
        ),
        "groups": [
            {
                "title": "RHAIIS vs SGLang",
                "description": (
                    "How **RHAIIS-3.3** (default and competitive configs) compares to "
                    "**sglang** on **NVIDIA H200**."
                ),
                "baselines": [
                    "RHAIIS-3.3",
                    "vLLM-0.13.0-competitive",
                    "RHAIIS-3.3-competitive",
                ],
                "competitors": ["sglang-0.5.8"],
            },
            {
                "title": "RHAIIS vs TRT-LLM",
                "description": (
                    "How **RHAIIS-3.3** (default and competitive configs) compares to "
                    "**TRT-LLM** variants on **NVIDIA H200**."
                ),
                "baselines": [
                    "RHAIIS-3.3",
                    "vLLM-0.13.0-competitive",
                    "RHAIIS-3.3-competitive",
                ],
                "competitors": ["TRT-LLM-1.0.0rc5", "TRT-LLM-1.2.0rc2"],
            },
        ],
    },
]


def _render_ca_scorecard(score_placeholder, group_scores):
    """Render the competitive analysis scorecard showing win/loss/similar counts.

    Cards are clickable (``<details>``): clicking reveals a per-model
    breakdown of wins, losses, and similar results.
    """
    if not group_scores:
        return
    with score_placeholder:
        cols = st.columns(len(group_scores))
        for col, (bl, comp_dict) in zip(cols, group_scores.items()):
            all_w = sum(v[0] for v in comp_dict.values())
            all_l = sum(v[1] for v in comp_dict.values())
            all_s = sum(v[2] for v in comp_dict.values())
            all_decisive = all_w + all_l
            overall_wr = (all_w / all_decisive * 100) if all_decisive > 0 else None
            hue = "green" if all_l == 0 else ("yellow" if all_w > all_l else "red")

            competitor_rows = ""
            for comp, score_entry in comp_dict.items():
                cw, cl, cs = score_entry[0], score_entry[1], score_entry[2]
                model_details = score_entry[3] if len(score_entry) > 3 else []
                c_decisive = cw + cl
                cwr = (cw / c_decisive * 100) if c_decisive > 0 else None
                if cwr is None:
                    wr_cls = "val-amber"
                    wr_text = "—"
                else:
                    wr_cls = (
                        "val-green"
                        if cwr >= 60
                        else ("val-amber" if cwr >= 40 else "val-red")
                    )
                    wr_text = f"{cwr:.0f}%"

                models_by_name = {}
                for md in model_details:
                    name = md["model"]
                    if name not in models_by_name:
                        models_by_name[name] = {}
                    models_by_name[name][md["profile"]] = md["verdict"]

                profile_order = ["1k/1k", "8k/1k"]
                detail_lines = ""
                for name, prof_verdicts in sorted(models_by_name.items()):
                    profile_cells = ""
                    for p in profile_order:
                        v = prof_verdicts.get(p)
                        if v is None:
                            profile_cells += (
                                "<td style='padding:2px 8px;text-align:center;'>—</td>"
                            )
                        else:
                            icon = {"win": "🟢", "loss": "🔴", "similar": "🟡"}[v]
                            profile_cells += (
                                f"<td style='padding:2px 8px;text-align:center;'>"
                                f"{icon}</td>"
                            )
                    detail_lines += (
                        f"<tr>"
                        f"<td style='padding:2px 6px;'>{name}</td>"
                        f"{profile_cells}"
                        f"</tr>"
                    )

                detail_table = ""
                if detail_lines:
                    header_cells = "".join(
                        f"<th style='padding:2px 8px;text-align:center;'>{p}</th>"
                        for p in profile_order
                    )
                    detail_table = (
                        f"<div style='margin-top:0.5rem;font-size:0.85rem;'>"
                        f"<table style='width:100%;border-collapse:collapse;'>"
                        f"<tr style='border-bottom:1px solid rgba(0,0,0,0.15);'>"
                        f"<th style='padding:2px 6px;text-align:left;'>Model</th>"
                        f"{header_cells}"
                        f"</tr>"
                        f"{detail_lines}</table></div>"
                    )

                competitor_rows += f"""<div class="vllm-stat-row" style="margin-top:0.5rem;">
<div class="vllm-stat" style="flex:2;"><div class="vllm-stat-label" style="font-size:1rem;">vs {comp}</div></div>
<div class="vllm-stat"><div class="vllm-stat-label">Win Rate</div><div class="vllm-stat-value {wr_cls}">{wr_text}</div></div>
<div class="vllm-stat"><div class="vllm-stat-label">Wins</div><div class="vllm-stat-value val-green">{cw}</div></div>
<div class="vllm-stat"><div class="vllm-stat-label">Losses</div><div class="vllm-stat-value val-red">{cl}</div></div>
<div class="vllm-stat"><div class="vllm-stat-label">Similar</div><div class="vllm-stat-value val-amber">{cs}</div></div>
</div>{detail_table}"""

            wr_cls = (
                "val-amber"
                if overall_wr is None
                else ("val-green" if overall_wr >= 60 else "val-red")
            )
            wr_text = "—" if overall_wr is None else f"{overall_wr:.0f}%"

            with col:
                st.markdown(
                    f"""<div class="vllm-scorecard vllm-hue-{hue}">
<details><summary style="cursor:pointer;list-style:none;">
<div class="vllm-scorecard-title">{bl} vs {" / ".join(comp_dict.keys())}
<span style="float:right;font-size:0.8rem;opacity:0.6;">▼ click for details</span>
</div>
<div class="vllm-stat-row">
<div class="vllm-stat">
<div class="vllm-stat-label">Overall Win Rate</div>
<div class="vllm-stat-value {wr_cls}">{wr_text}</div>
</div>
<div class="vllm-stat">
<div class="vllm-stat-label">Model Wins</div>
<div class="vllm-stat-value val-green">{all_w}</div>
</div>
<div class="vllm-stat">
<div class="vllm-stat-label">Model Losses</div>
<div class="vllm-stat-value val-red">{all_l}</div>
</div>
<div class="vllm-stat">
<div class="vllm-stat-label">Similar</div>
<div class="vllm-stat-value val-amber">{all_s}</div>
</div>
</div>
</summary>
<hr style="margin:0.6rem 0;border:none;border-top:1px solid rgba(0,0,0,0.1);">
{competitor_rows}
<div style="margin-top:0.6rem;font-size:0.8rem;opacity:0.7;">🟢 {bl} wins majority of metrics &nbsp;|&nbsp; 🔴 {bl} loses majority of metrics &nbsp;|&nbsp; 🟡 Similar (tied or within threshold)</div>
</details>
</div>""",
                    unsafe_allow_html=True,
                )


def _render_three_way_comparison(
    h200_df,
    group,
    baseline_fallback,
    profiles,
    metrics_config,
    column_config,
    score_placeholder,
    group_scores,
):
    """Render a side-by-side table comparing baseline against all competitors at once.

    Only models common to every version (baseline + all competitors) are shown.
    """
    baseline = group["baselines"][0]
    competitors = group["competitors"]
    fallback_ver = baseline_fallback.get(baseline)
    competitor_versions = group.get("competitor_versions", {})

    profile_tabs_data = {}

    for profile_full, profile_short in profiles:
        if fallback_ver:
            df_base = _resolve_baseline_df(
                h200_df, baseline, fallback_ver, profile_full
            )
        else:
            df_base = h200_df[
                (h200_df["version"] == baseline) & (h200_df["profile"] == profile_full)
            ].copy()

        comp_dfs = {}
        for comp in competitors:
            versions_list = competitor_versions.get(comp)
            if versions_list:
                parts = [
                    h200_df[
                        (h200_df["version"] == v) & (h200_df["profile"] == profile_full)
                    ]
                    for v in versions_list
                ]
                merged = pd.concat(parts, ignore_index=True)
                seen_models = set()
                deduped_parts = []
                for v in versions_list:
                    part = merged[merged["version"] == v]
                    new_rows = part[~part["model"].isin(seen_models)]
                    deduped_parts.append(new_rows)
                    seen_models.update(new_rows["model"].unique())
                comp_dfs[comp] = pd.concat(deduped_parts, ignore_index=True)
            else:
                comp_dfs[comp] = h200_df[
                    (h200_df["version"] == comp) & (h200_df["profile"] == profile_full)
                ].copy()

        if df_base.empty or any(cdf.empty for cdf in comp_dfs.values()):
            continue

        base_mt = set(zip(df_base["model"].tolist(), df_base["TP"].tolist()))
        common_mt = base_mt
        for cdf in comp_dfs.values():
            cmt = set(zip(cdf["model"].tolist(), cdf["TP"].tolist()))
            common_mt = common_mt.intersection(cmt)
        common_mt = sorted(common_mt)

        if not common_mt:
            continue

        all_common_conc: set = set()
        for model, tp in common_mt:
            conc_sets = [
                set(
                    df_base[(df_base["model"] == model) & (df_base["TP"] == tp)][
                        "intended concurrency"
                    ]
                    .dropna()
                    .unique()
                )
            ]
            for cdf in comp_dfs.values():
                conc_sets.append(
                    set(
                        cdf[(cdf["model"] == model) & (cdf["TP"] == tp)][
                            "intended concurrency"
                        ]
                        .dropna()
                        .unique()
                    )
                )
            intersection = conc_sets[0]
            for cs in conc_sets[1:]:
                intersection = intersection.intersection(cs)
            all_common_conc.update(intersection)

        conc_set = {c for c in all_common_conc if c > 1}

        all_versions = [baseline] + list(competitors)

        summary_data = []
        for model, tp in common_mt:
            model_short = model.split("/")[-1] if "/" in model else model
            tp_str = f"(TP={int(tp)})" if pd.notna(tp) else ""
            row = {"Model": f"{model_short} {tp_str}"}

            base_data = df_base[(df_base["model"] == model) & (df_base["TP"] == tp)]

            for metric_name, mcfg in metrics_config.items():
                col = mcfg["column"]
                higher_is_better = mcfg["higher_is_better"]

                version_vals = {}
                for ver in all_versions:
                    if ver == baseline:
                        ver_data = base_data
                    else:
                        ver_data = comp_dfs[ver][
                            (comp_dfs[ver]["model"] == model)
                            & (comp_dfs[ver]["TP"] == tp)
                        ]
                    common_conc = set(
                        ver_data["intended concurrency"].dropna().unique()
                    ).intersection(conc_set)
                    vals = (
                        ver_data[ver_data["intended concurrency"].isin(common_conc)][
                            col
                        ]
                        .dropna()
                        .tolist()
                    )
                    if vals:
                        version_vals[ver] = geometric_mean(vals)

                if len(version_vals) < len(all_versions):
                    row[metric_name] = "N/A"
                    continue

                if higher_is_better:
                    best_ver = max(version_vals, key=version_vals.get)
                else:
                    best_ver = min(version_vals, key=version_vals.get)

                best_val = version_vals[best_ver]
                margins = []
                for other in all_versions:
                    if other == best_ver:
                        continue
                    other_val = version_vals[other]
                    if other_val == 0:
                        continue
                    pct = abs((best_val - other_val) / other_val) * 100
                    other_short = other.split("-")[0] if "-" in other else other
                    margins.append(f"+{pct:.1f}% vs {other_short}")

                color = "🟢" if best_ver == baseline else "🔴"

                margin_str = ", ".join(margins)
                row[metric_name] = f"{color} {best_ver} ({margin_str})"

            summary_data.append(row)

        if summary_data:
            conc_list = sorted(int(c) for c in conc_set)
            profile_tabs_data[profile_short] = (
                summary_data,
                conc_list,
                profile_full,
            )

    if not profile_tabs_data:
        st.info("No overlapping data found for this three-way comparison group.")
        return

    three_way_col_config = {"Model": st.column_config.TextColumn("Model")}
    for metric_name in metrics_config:
        three_way_col_config[metric_name] = st.column_config.TextColumn(metric_name)

    pair_key = f"{baseline}_vs_{'_vs_'.join(competitors)}".replace(" ", "_")

    summary_metrics = set(metrics_config.keys())
    per_profile_verdicts = []
    for prof_label, (prof_data, _conc, _pf) in profile_tabs_data.items():
        model_wins, model_losses, model_similar = 0, 0, 0
        for row in prof_data:
            mw, ml = 0, 0
            for m in summary_metrics:
                cell = row.get(m, "")
                if cell.startswith("🟢"):
                    mw += 1
                elif cell.startswith("🔴"):
                    ml += 1
            if mw > ml:
                model_wins += 1
                verdict = "win"
            elif ml > mw:
                model_losses += 1
                verdict = "loss"
            else:
                model_similar += 1
                verdict = "similar"
            if baseline not in group_scores:
                group_scores[baseline] = {}
            score_key = " & ".join(competitors)
            if score_key not in group_scores[baseline]:
                group_scores[baseline][score_key] = [0, 0, 0, []]
            group_scores[baseline][score_key][3].append(
                {
                    "model": row["Model"],
                    "profile": prof_label,
                    "verdict": verdict,
                    "wins": mw,
                    "losses": ml,
                    "similar": len(summary_metrics) - mw - ml,
                }
            )
        total = model_wins + model_losses + model_similar
        if total == 0:
            icon = "🟡"
        elif model_wins > model_losses:
            icon = "🟢"
        elif model_losses > model_wins:
            icon = "🔴"
        else:
            icon = "🟡"
        per_profile_verdicts.append(
            f"{icon} {prof_label}: {model_wins} wins, {model_losses} losses, {model_similar} similar"
        )
        group_scores[baseline][score_key][0] += model_wins
        group_scores[baseline][score_key][1] += model_losses
        group_scores[baseline][score_key][2] += model_similar

    verdict_str = " | ".join(per_profile_verdicts)
    all_models = set()
    for _pl, (pdata, _c, _pf) in profile_tabs_data.items():
        for row in pdata:
            all_models.add(row["Model"])
    models_str = ", ".join(sorted(all_models))
    expander_label = (
        f"{baseline} vs {' vs '.join(competitors)}  —  {verdict_str}  \n"
        f"Models: {models_str}"
    )

    with st.expander(expander_label, expanded=False):
        tab_labels = list(profile_tabs_data.keys())
        tabs = st.tabs(tab_labels)
        for tab, label in zip(tabs, tab_labels):
            with tab:
                summary_data, conc_list, prof_full = profile_tabs_data[label]
                tab_subtitle = ""
                if label == "Real Dataset (0/0)":
                    ds = st.session_state.get("selected_dataset_filter", "")
                    sd = st.session_state.get("selected_spec_decoding_filter", [])
                    pc = st.session_state.get("selected_prefix_caching_filter", [])
                    if ds:
                        tab_subtitle += f" | Dataset: {ds}"
                    if sd:
                        sd_str = (
                            ", ".join(v if v else "None" for v in sd)
                            if isinstance(sd, list)
                            else sd
                        )
                        tab_subtitle += f" | Spec Decoding: {sd_str}"
                    if pc:
                        pc_str = ", ".join(pc) if isinstance(pc, list) else pc
                        tab_subtitle += f" | Prefix Caching: {pc_str}"
                    turns_f = st.session_state.get("selected_turns_filter", [])
                    if turns_f and any(t > 1 for t in turns_f):
                        tab_subtitle += (
                            f" | Turns: {', '.join(str(t) for t in turns_f)}"
                        )
                st.markdown(f"**NVIDIA H200 GPU, ISL/OSL: {label}{tab_subtitle}**")
                st.caption(
                    f"ℹ️ Geometric mean metrics use concurrency levels: "
                    f"{', '.join(str(c) for c in conc_list)} "
                    f"(C=1 excluded — not representative of production workloads)."
                )
                summary_df = pd.DataFrame(summary_data)
                df_key = f"ca_3w_{pair_key}_{label}"
                tbl_height = 38 + len(summary_df) * 35 + 2
                st.dataframe(
                    summary_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config=three_way_col_config,
                    key=df_key,
                    height=tbl_height,
                )
                st.markdown(
                    f"**Legend:** "
                    f"🟢 {baseline} is the best performer | "
                    f"🔴 A competitor outperforms {baseline}"
                )


@st.fragment
def render_competitive_analysis_section(df):
    """Render the Competitive Analysis page.

    Pre-computed comparison tables showing RHAIIS/vLLM performance
    against sglang and TRT-LLM on NVIDIA H200.
    """
    header_col, _spacer, dropdown_col = st.columns([4, 4, 2])
    with header_col:
        st.header("Competitive Analysis")
    with dropdown_col:
        st.markdown("<div style='height: 1.1rem'></div>", unsafe_allow_html=True)
        if len(CA_CONFIGURATIONS) > 1:
            ca_labels = [
                f"{cfg['label']} (Latest)" if i == 0 else f"{cfg['label']} (Previous)"
                for i, cfg in enumerate(CA_CONFIGURATIONS)
            ]
        else:
            ca_labels = [cfg["label"] for cfg in CA_CONFIGURATIONS]
        selected_ca_label = st.selectbox(
            "Select competitive analysis",
            ca_labels,
            index=0,
            key="ca_config_selector",
            label_visibility="collapsed",
        )
    selected_ca = CA_CONFIGURATIONS[ca_labels.index(selected_ca_label)]
    COMPARISON_GROUPS = selected_ca["groups"]
    comparison_versions = set()
    for group in COMPARISON_GROUPS:
        comparison_versions.update(group.get("baselines", []))
        comparison_versions.update(group.get("baseline_fallback", {}).values())
        competitor_versions = group.get("competitor_versions", {})
        for competitor in group.get("competitors", []):
            comparison_versions.update(
                competitor_versions.get(competitor, [competitor])
            )
    _render_methodology_note(
        df.loc[df["version"].isin(comparison_versions), "version"].unique()
    )

    st.markdown(selected_ca["description"])
    st.caption(
        "Each comparison below shows a per-model summary: "
        "a model is a **Win** if it has more metric wins than losses (baseline moves beyond the metric threshold), "
        "a **Loss** if it has more metric losses than wins (baseline moves beyond the metric threshold), "
        "and **Similar** otherwise. "
        "Metrics evaluated: Output Throughput, Total Throughput, End-to-End Latency, TTFT P95, and ITL P95 geometric means. "
        f"Thresholds: P50 metrics ±{P50_THRESHOLD_PCT:.0f}%, P95 metrics ±{P95_THRESHOLD_PCT:.0f}%."
    )

    st.markdown(
        """<style>
        .st-key-ca_section .stTabs [data-baseweb="tab-list"] button {
            font-size: 1.3rem;
            padding: 0.8rem 1.5rem;
            font-weight: 600;
            min-height: 50px;
            transition: all 0.3s ease;
        }
        .st-key-ca_section .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
            font-size: 1.4rem;
            animation: none;
        }
        .st-key-ca_section .stTabs [data-baseweb="tab-list"] button[aria-selected="false"] {
            animation: ca-tab-pulse 1.8s ease-in-out infinite;
            cursor: pointer;
            background-color: rgba(59, 89, 152, 0.15);
            border: 1.5px solid rgba(59, 89, 152, 0.35);
            border-radius: 8px;
        }
        .st-key-ca_section .stTabs [data-baseweb="tab-list"] button[aria-selected="false"]:hover {
            animation: none;
            transform: translateY(-3px) scale(1.03);
            box-shadow: 0 6px 18px rgba(59, 89, 152, 0.4);
            background-color: rgba(59, 89, 152, 0.25);
            border-color: rgba(59, 89, 152, 0.5);
        }
        @keyframes ca-tab-pulse {
            0%, 100% {
                box-shadow: 0 0 0 0 rgba(59, 89, 152, 0.05);
                transform: translateY(0);
            }
            50% {
                box-shadow: 0 2px 14px 0 rgba(59, 89, 152, 0.45);
                transform: translateY(-2px);
            }
        }
        .st-key-ca_section [data-testid="stExpander"] {
            animation: ca-expander-glow 2.5s ease-in-out infinite !important;
            transition: all 0.3s ease !important;
            border-radius: 8px !important;
            border: 1.5px solid rgba(59, 89, 152, 0.2) !important;
        }
        .st-key-ca_section [data-testid="stExpander"]:hover {
            animation: none !important;
            transform: translateY(-2px) !important;
            box-shadow: 0 4px 14px rgba(59, 89, 152, 0.3) !important;
            border-color: rgba(59, 89, 152, 0.5) !important;
            background-color: rgba(59, 89, 152, 0.03) !important;
        }
        .st-key-ca_section [data-testid="stExpander"]:has(details[open]) {
            animation: none !important;
            box-shadow: none !important;
            transform: none !important;
            border-color: rgba(0, 0, 0, 0.1) !important;
            background-color: transparent !important;
        }
        @keyframes ca-expander-glow {
            0%, 100% { box-shadow: 0 0 0 0 rgba(59, 89, 152, 0); }
            50% { box-shadow: 0 0 8px 1px rgba(59, 89, 152, 0.2); }
        }
        </style>""",
        unsafe_allow_html=True,
    )

    ACCELERATOR = "H200"
    PROFILES = [
        ("Profile A: Balanced (1k/1k)", "1k/1k"),
        ("Profile D: Prefill Heavy (8k/1k)", "8k/1k"),
    ]

    metrics_config = {
        "Output Throughput (Geometric Mean)": {
            "column": "output_tok/sec",
            "aggregation": "geom_mean",
            "higher_is_better": True,
            "show_concurrency": False,
        },
        "Total Throughput (Geometric Mean)": {
            "column": "total_tok/sec",
            "aggregation": "geom_mean",
            "higher_is_better": True,
            "show_concurrency": False,
        },
        "End-to-End Latency (Geometric Mean)": {
            "column": "request_latency_median",
            "aggregation": "geom_mean",
            "higher_is_better": False,
            "show_concurrency": False,
        },
        "TTFT P95 (Geometric Mean)": {
            "column": "ttft_p95",
            "aggregation": "geom_mean",
            "higher_is_better": False,
            "show_concurrency": False,
        },
        "ITL P95 (Geometric Mean)": {
            "column": "itl_p95",
            "aggregation": "geom_mean",
            "higher_is_better": False,
            "show_concurrency": False,
        },
    }

    column_config = {
        "Model": st.column_config.TextColumn(
            "Model",
            help="Model name with tensor parallelism (TP) configuration",
        ),
        "Output Throughput (Geometric Mean)": st.column_config.TextColumn(
            "Output Throughput (Geometric Mean)",
            help="Geometric mean of output tok/sec across all common concurrency levels",
        ),
        "Total Throughput (Geometric Mean)": st.column_config.TextColumn(
            "Total Throughput (Geometric Mean)",
            help="Geometric mean of total (input + output) tok/sec across all common concurrency levels",
        ),
        "End-to-End Latency (Geometric Mean)": st.column_config.TextColumn(
            "End-to-End Latency (Geometric Mean)",
            help="Geometric mean of request latency median across all common concurrency levels",
        ),
        "TTFT P95 (Geometric Mean)": st.column_config.TextColumn(
            "TTFT P95 (Geometric Mean)",
            help="Geometric mean of Time-to-First-Token (P95) across all common concurrency levels",
        ),
        "ITL P95 (Geometric Mean)": st.column_config.TextColumn(
            "ITL P95 (Geometric Mean)",
            help="Geometric mean of Inter-Token Latency (P95) across all common concurrency levels",
        ),
    }

    h200_df = df[df["accelerator"] == ACCELERATOR]
    if h200_df.empty:
        st.warning("⚠️ No NVIDIA H200 data available.")
        return

    _palette_baseline = [
        "#EF553B",
        "#FF7F0E",
        "#D62728",
        "#E377C2",
        "#FF6692",
        "#FFA15A",
        "#FECB52",
        "#F0027F",
        "#BF5B17",
        "#E6550D",
        "#FD8D3C",
        "#FDAE6B",
        "#FC4E2A",
        "#FB6A4A",
        "#CB181D",
        "#EF3B2C",
    ]
    _palette_competitor = [
        "#636EFA",
        "#1F77B4",
        "#00CC96",
        "#19D3F3",
        "#AB63FA",
        "#17BECF",
        "#2CA02C",
        "#7F7F7F",
        "#386CB0",
        "#3690C0",
        "#74C476",
        "#9E9AC8",
        "#6A51A3",
        "#807DBA",
        "#0570B0",
        "#4292C6",
    ]

    @st.dialog("Competitive Analysis — Metric Details", width="large")
    def _show_ca_metric_dialog(
        metric_name,
        baseline,
        competitor,
        profile_full,
        profile_short,
        baseline_fallback_ver=None,
    ):
        mcfg = metrics_config[metric_name]
        col_name = mcfg["column"]

        display_title = metric_name.replace(" (Geometric Mean)", "").replace(
            " (Peak)", ""
        )
        st.markdown(f"#### {display_title} vs Concurrency")
        dialog_subtitle = ""
        if profile_short == "Real Dataset (0/0)":
            ds = st.session_state.get("selected_dataset_filter", "")
            sd = st.session_state.get("selected_spec_decoding_filter", [])
            pc = st.session_state.get("selected_prefix_caching_filter", [])
            if ds:
                dialog_subtitle += f" &nbsp;|&nbsp; Dataset: **{ds}**"
            if sd:
                sd_str = (
                    ", ".join(v if v else "None" for v in sd)
                    if isinstance(sd, list)
                    else sd
                )
                dialog_subtitle += f" &nbsp;|&nbsp; Spec Decoding: **{sd_str}**"
            if pc:
                pc_str = ", ".join(pc) if isinstance(pc, list) else pc
                dialog_subtitle += f" &nbsp;|&nbsp; Prefix Caching: **{pc_str}**"
            turns_f = st.session_state.get("selected_turns_filter", [])
            if turns_f and any(t > 1 for t in turns_f):
                dialog_subtitle += (
                    f" &nbsp;|&nbsp; Turns: **{', '.join(str(t) for t in turns_f)}**"
                )
        st.markdown(
            f"**{baseline}** vs **{competitor}** &nbsp;|&nbsp; "
            f"**{ACCELERATOR}** &nbsp;|&nbsp; ISL/OSL: **{profile_short}**"
            f"{dialog_subtitle}"
        )

        if baseline_fallback_ver:
            df_base = _resolve_baseline_df(
                h200_df, baseline, baseline_fallback_ver, profile_full
            )
        else:
            df_base = h200_df[
                (h200_df["version"] == baseline) & (h200_df["profile"] == profile_full)
            ]
        df_comp = h200_df[
            (h200_df["version"] == competitor) & (h200_df["profile"] == profile_full)
        ]

        base_mt = set(zip(df_base["model"].tolist(), df_base["TP"].tolist()))
        comp_mt = set(zip(df_comp["model"].tolist(), df_comp["TP"].tolist()))
        common_mt = sorted(base_mt.intersection(comp_mt))

        if not common_mt:
            st.warning("No common models found.")
            return

        per_model = []
        for m, tp in common_mt:
            m_short = m.split("/")[-1] if "/" in m else m
            tp_s = f" (TP={int(tp)})" if pd.notna(tp) else ""
            lbl = f"{m_short}{tp_s}"

            d1 = df_base[(df_base["model"] == m) & (df_base["TP"] == tp)]
            d2 = df_comp[(df_comp["model"] == m) & (df_comp["TP"] == tp)]

            actual_base_ver = baseline
            if baseline_fallback_ver and "version" in d1.columns:
                src_versions = d1["version"].unique()
                if len(src_versions) == 1:
                    actual_base_ver = src_versions[0]

            c1 = set(d1["intended concurrency"].dropna().unique())
            c2 = set(d2["intended concurrency"].dropna().unique())
            cc = c1.intersection(c2)
            if not cc:
                continue

            cc_sorted = sorted(cc)
            v1_by_c, v2_by_c = [], []
            for c in cc_sorted:
                r1 = d1[d1["intended concurrency"] == c][col_name].values
                r2 = d2[d2["intended concurrency"] == c][col_name].values
                v1_by_c.append(float(r1[0]) if len(r1) > 0 else None)
                v2_by_c.append(float(r2[0]) if len(r2) > 0 else None)

            if not any(v is not None for v in v1_by_c) and not any(
                v is not None for v in v2_by_c
            ):
                continue

            per_model.append(
                {
                    "label": lbl,
                    "conc": cc_sorted,
                    "v1": v1_by_c,
                    "v2": v2_by_c,
                    "base_ver": actual_base_ver,
                }
            )

        if not per_model:
            st.warning("No data available for this metric.")
            return

        if col_name == "ttft_p95":
            for md in per_model:
                md["v1"] = [v / 1000 if v is not None else None for v in md["v1"]]
                md["v2"] = [v / 1000 if v is not None else None for v in md["v2"]]

        fig = go.Figure()
        for idx, md in enumerate(per_model):
            c_bl = _palette_baseline[idx % len(_palette_baseline)]
            c_cp = _palette_competitor[idx % len(_palette_competitor)]
            x_vals = [int(c) for c in md["conc"]]
            bv = md.get("base_ver", baseline)

            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=md["v1"],
                    mode="lines+markers",
                    name=f"{md['label']} ({bv})",
                    line={"color": c_bl, "width": 2.5},
                    marker={"size": 8},
                    legendgroup=md["label"],
                    hovertemplate=(
                        f"<b>{md['label']}</b> — {bv}<br>"
                        "Concurrency: %{x}<br>"
                        "Value: %{y:,.2f}<extra></extra>"
                    ),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=md["v2"],
                    mode="lines+markers",
                    name=f"{md['label']} ({competitor})",
                    line={"color": c_cp, "width": 2.5},
                    marker={"size": 8},
                    legendgroup=md["label"],
                    hovertemplate=(
                        f"<b>{md['label']}</b> — {competitor}<br>"
                        "Concurrency: %{x}<br>"
                        "Value: %{y:,.2f}<extra></extra>"
                    ),
                )
            )

        if "tok/sec" in col_name:
            y_title = "Tokens / sec"
        elif "latency" in col_name.lower() or col_name == "ttft_p95":
            y_title = "Seconds"
        else:
            y_title = "Milliseconds"

        fig.update_layout(
            height=600,
            xaxis_title="Concurrency",
            yaxis_title=y_title,
            margin={"t": 30, "b": 60},
            hovermode="x unified",
            legend={
                "orientation": "v",
                "yanchor": "top",
                "y": 1,
                "xanchor": "left",
                "x": 1.02,
                "font": {"size": 11},
                "itemclick": "toggle",
                "itemdoubleclick": "toggleothers",
            },
            xaxis={
                "type": "category",
                "categoryorder": "array",
                "categoryarray": sorted(
                    {int(c) for md in per_model for c in md["conc"]}
                ),
            },
        )
        dlg_key = f"ca_dlg_{metric_name}_{baseline}_{competitor}_{profile_short}"
        st.plotly_chart(fig, use_container_width=True, key=dlg_key, theme=None)

        base_label = baseline
        if baseline_fallback_ver:
            base_label = f"{baseline} / {baseline_fallback_ver}"
        st.caption(
            "💡 **Tip:** Click a legend entry to toggle it. "
            "Double-click to isolate a single trace. "
            f"Warm colors (reds/oranges) = **{base_label}**, "
            f"cool colors (blues/greens) = **{competitor}**."
        )

    ca_container = st.container(key="ca_section")
    with ca_container:
        for group in COMPARISON_GROUPS:
            st.subheader(group["title"])
            st.markdown(group["description"])

            group_has_data = False
            group_scores = {}
            score_placeholder = st.container()

            baseline_fallback = group.get("baseline_fallback", {})
            is_three_way = group.get("three_way", False)

            if is_three_way:
                _render_three_way_comparison(
                    h200_df,
                    group,
                    baseline_fallback,
                    PROFILES,
                    metrics_config,
                    column_config,
                    score_placeholder,
                    group_scores,
                )
                group_has_data = True
                _render_ca_scorecard(score_placeholder, group_scores)
                st.markdown("---")
                continue

            for baseline in group["baselines"]:
                for competitor in group["competitors"]:
                    profile_tabs_data = {}

                    for profile_full, profile_short in PROFILES:
                        fallback_ver = baseline_fallback.get(baseline)
                        if fallback_ver:
                            df_base = _resolve_baseline_df(
                                h200_df, baseline, fallback_ver, profile_full
                            )
                        else:
                            df_base = h200_df[
                                (h200_df["version"] == baseline)
                                & (h200_df["profile"] == profile_full)
                            ].copy()
                        df_comp = h200_df[
                            (h200_df["version"] == competitor)
                            & (h200_df["profile"] == profile_full)
                        ].copy()

                        if df_base.empty or df_comp.empty:
                            continue

                        base_model_tp = set(
                            zip(df_base["model"].tolist(), df_base["TP"].tolist())
                        )
                        comp_model_tp = set(
                            zip(df_comp["model"].tolist(), df_comp["TP"].tolist())
                        )
                        common_model_tp = sorted(
                            base_model_tp.intersection(comp_model_tp)
                        )

                        if not common_model_tp:
                            continue

                        all_common_conc: set = set()
                        for model, tp in common_model_tp:
                            base_conc = set(
                                df_base[
                                    (df_base["model"] == model) & (df_base["TP"] == tp)
                                ]["intended concurrency"]
                                .dropna()
                                .unique()
                            )
                            comp_conc = set(
                                df_comp[
                                    (df_comp["model"] == model) & (df_comp["TP"] == tp)
                                ]["intended concurrency"]
                                .dropna()
                                .unique()
                            )
                            all_common_conc.update(base_conc.intersection(comp_conc))

                        conc_set = {c for c in all_common_conc if c > 1}

                        summary_data = []
                        for model, tp in common_model_tp:
                            model_short_name = (
                                model.split("/")[-1] if "/" in model else model
                            )
                            tp_str = f"(TP={int(tp)})" if pd.notna(tp) else ""
                            row = {"Model": f"{model_short_name} {tp_str}"}

                            base_data = df_base[
                                (df_base["model"] == model) & (df_base["TP"] == tp)
                            ]
                            comp_data = df_comp[
                                (df_comp["model"] == model) & (df_comp["TP"] == tp)
                            ]

                            for metric_name, mcfg in metrics_config.items():
                                pct_diff, base_better, b_peak, c_peak, is_similar = (
                                    compare_two_datasets(
                                        base_data, comp_data, mcfg, conc_set
                                    )
                                )
                                if pct_diff is None:
                                    row[metric_name] = "N/A"
                                else:
                                    sign = "+" if pct_diff > 0 else ""
                                    if mcfg["show_concurrency"] and b_peak is not None:
                                        cell = (
                                            f"{baseline} ({sign}{pct_diff:.1f}%) "
                                            f"peak@{b_peak} vs {c_peak}"
                                        )
                                    else:
                                        cell = f"{baseline} ({sign}{pct_diff:.1f}%)"
                                    if is_similar:
                                        color = "🟡"
                                    elif base_better:
                                        color = "🟢"
                                    else:
                                        color = "🔴"
                                    row[metric_name] = f"{color} {cell}"

                            summary_data.append(row)

                        if summary_data:
                            conc_list = sorted(int(c) for c in conc_set)
                            profile_tabs_data[profile_short] = (
                                summary_data,
                                conc_list,
                                profile_full,
                            )

                    if not profile_tabs_data:
                        continue

                    group_has_data = True
                    pair_key = f"{baseline}_vs_{competitor}".replace(" ", "_")

                    summary_metrics = {
                        "Output Throughput (Geometric Mean)",
                        "Total Throughput (Geometric Mean)",
                        "End-to-End Latency (Geometric Mean)",
                        "TTFT P95 (Geometric Mean)",
                        "ITL P95 (Geometric Mean)",
                    }

                    per_profile_verdicts = []
                    for prof_label, (
                        prof_data,
                        _conc,
                        _pf,
                    ) in profile_tabs_data.items():
                        model_wins, model_losses, model_similar = 0, 0, 0
                        for row in prof_data:
                            mw, ml, ms = 0, 0, 0
                            for m in summary_metrics:
                                cell = row.get(m, "")
                                if cell.startswith("🟢"):
                                    mw += 1
                                elif cell.startswith("🔴"):
                                    ml += 1
                                elif cell.startswith("🟡"):
                                    ms += 1
                            if mw > ml:
                                model_wins += 1
                                verdict = "win"
                            elif ml > mw:
                                model_losses += 1
                                verdict = "loss"
                            else:
                                model_similar += 1
                                verdict = "similar"
                            if baseline not in group_scores:
                                group_scores[baseline] = {}
                            if competitor not in group_scores[baseline]:
                                group_scores[baseline][competitor] = [
                                    0,
                                    0,
                                    0,
                                    [],
                                ]
                            group_scores[baseline][competitor][3].append(
                                {
                                    "model": row["Model"],
                                    "profile": prof_label,
                                    "verdict": verdict,
                                    "wins": mw,
                                    "losses": ml,
                                    "similar": ms,
                                }
                            )
                        total = model_wins + model_losses + model_similar
                        if total == 0:
                            icon = "🟡"
                        elif model_wins > model_losses:
                            icon = "🟢"
                        elif model_losses > model_wins:
                            icon = "🔴"
                        else:
                            icon = "🟡"
                        per_profile_verdicts.append(
                            f"{icon} {prof_label}: {model_wins} wins, {model_losses} losses, {model_similar} similar"
                        )
                        group_scores[baseline][competitor][0] += model_wins
                        group_scores[baseline][competitor][1] += model_losses
                        group_scores[baseline][competitor][2] += model_similar

                    verdict_str = " | ".join(per_profile_verdicts)

                    all_models = set()
                    for _pl, (pdata, _c, _pf) in profile_tabs_data.items():
                        for row in pdata:
                            all_models.add(row["Model"])
                    models_str = ", ".join(sorted(all_models))
                    expander_label = (
                        f"{baseline} vs {competitor}  —  {verdict_str}  \n"
                        f"Models: {models_str}"
                    )

                    with st.expander(expander_label, expanded=False):
                        tab_labels = list(profile_tabs_data.keys())
                        tabs = st.tabs(tab_labels)
                        for tab, label in zip(tabs, tab_labels):
                            with tab:
                                summary_data, conc_list, prof_full = profile_tabs_data[
                                    label
                                ]
                                tab_subtitle = ""
                                if label == "Real Dataset (0/0)":
                                    ds = st.session_state.get(
                                        "selected_dataset_filter", ""
                                    )
                                    sd = st.session_state.get(
                                        "selected_spec_decoding_filter", []
                                    )
                                    pc = st.session_state.get(
                                        "selected_prefix_caching_filter", []
                                    )
                                    if ds:
                                        tab_subtitle += f" | Dataset: {ds}"
                                    if sd:
                                        sd_str = (
                                            ", ".join(v if v else "None" for v in sd)
                                            if isinstance(sd, list)
                                            else sd
                                        )
                                        tab_subtitle += f" | Spec Decoding: {sd_str}"
                                    if pc:
                                        pc_str = (
                                            ", ".join(pc)
                                            if isinstance(pc, list)
                                            else pc
                                        )
                                        tab_subtitle += f" | Prefix Caching: {pc_str}"
                                    turns_f = st.session_state.get(
                                        "selected_turns_filter", []
                                    )
                                    if turns_f and any(t > 1 for t in turns_f):
                                        tab_subtitle += f" | Turns: {', '.join(str(t) for t in turns_f)}"
                                st.markdown(
                                    f"**NVIDIA H200 GPU, ISL/OSL: {label}{tab_subtitle}**"
                                )
                                st.caption(
                                    f"ℹ️ Geometric mean metrics use concurrency levels: "
                                    f"{', '.join(str(c) for c in conc_list)} "
                                    f"(C=1 excluded — not representative of production workloads). "
                                    f"Peak throughput uses all common concurrency levels."
                                )

                                st.markdown(
                                    "**📊 Click a metric to open a detailed comparison graph:**"
                                )
                                btn_metrics = list(metrics_config.keys())
                                btn_cols = st.columns(len(btn_metrics))
                                for btn_i, m_name in enumerate(btn_metrics):
                                    with btn_cols[btn_i]:
                                        short = m_name.replace(" (Geometric Mean)", "")
                                        btn_key = f"ca_btn_{pair_key}_{label}_{btn_i}"
                                        if st.button(
                                            f"📊 {short}",
                                            key=btn_key,
                                            use_container_width=True,
                                            type="primary",
                                        ):
                                            _show_ca_metric_dialog(
                                                m_name,
                                                baseline,
                                                competitor,
                                                prof_full,
                                                label,
                                                baseline_fallback_ver=baseline_fallback.get(
                                                    baseline
                                                ),
                                            )

                                summary_df = pd.DataFrame(summary_data)
                                df_key = f"ca_{pair_key}_{label}"
                                tbl_height = 38 + len(summary_df) * 35 + 2
                                st.dataframe(
                                    summary_df,
                                    use_container_width=True,
                                    hide_index=True,
                                    column_config=column_config,
                                    key=df_key,
                                    height=tbl_height,
                                )
                                st.markdown(
                                    f"**Legend:** "
                                    f"🟢 {baseline} performs better than {competitor} | "
                                    f"🔴 {baseline} performs worse than {competitor} | "
                                    f"🟡 Similar Performance (within threshold: P50 ±{P50_THRESHOLD_PCT:.0f}%, P95 ±{P95_THRESHOLD_PCT:.0f}%)"
                                )

            _render_ca_scorecard(score_placeholder, group_scores)

            if not group_has_data:
                st.info("No overlapping data found for this comparison group.")

            st.markdown("---")


@st.fragment
def render_overview_section(df):
    """Render the Overview page — executive summary of the latest release."""
    available_versions = _available_overview_versions(
        _source_version_series(df).dropna().unique()
    )
    if len(available_versions) < 2:
        st.header("Overview")
        st.warning("Need at least two vLLM or RHAIIS versions to compare.")
        return

    version_1_key = "overview_baseline_version"
    version_2_key = "overview_compare_version"
    default_pair = _default_overview_pair(available_versions)
    default_version_1, default_version_2 = (
        (default_pair["current"], default_pair["previous"])
        if default_pair
        else available_versions[:2]
    )

    pair_labels = [
        f"{pair['current']} vs {pair['previous']}" for pair in OVERVIEW_RELEASE_PAIRS
    ]
    custom_label = "Custom"
    comparison_options = [*pair_labels, custom_label]
    pair_key = "overview_release_pair"
    legacy_custom_pair = (
        st.session_state.get(version_1_key) in available_versions
        and st.session_state.get(version_2_key) in available_versions
        and st.session_state.get(version_1_key) != st.session_state.get(version_2_key)
    )
    if st.session_state.get(pair_key) not in comparison_options:
        st.session_state[pair_key] = (
            custom_label
            if legacy_custom_pair
            else (
                f"{default_pair['current']} vs {default_pair['previous']}"
                if default_pair
                else custom_label
            )
        )

    header_col, _spacer, dropdown_col = st.columns([2, 4.8, 3.2])
    with header_col:
        st.header("Overview")
    with dropdown_col:
        st.markdown("<div style='height: 1.1rem'></div>", unsafe_allow_html=True)
        selected_comparison = st.selectbox(
            "Select release comparison",
            comparison_options,
            key=pair_key,
            label_visibility="collapsed",
        )

    if selected_comparison == custom_label:
        if st.session_state.get(version_1_key) not in available_versions:
            st.session_state[version_1_key] = default_version_1
        selected_1 = st.session_state[version_1_key]
        version_2_options = [
            version for version in available_versions if version != selected_1
        ]
        if st.session_state.get(version_2_key) not in version_2_options:
            st.session_state[version_2_key] = (
                default_version_2
                if default_version_2 in version_2_options
                else version_2_options[0]
            )

        def _swap_overview_versions():
            version_1 = st.session_state.get(version_1_key)
            version_2 = st.session_state.get(version_2_key)
            if version_1 and version_2:
                st.session_state[version_1_key] = version_2
                st.session_state[version_2_key] = version_1

        _version_spacer, version_1_col, swap_col, version_2_col = st.columns(
            [1.7, 1.2, 0.12, 1.2], gap="small", vertical_alignment="bottom"
        )
        with version_1_col:
            selected_version_1 = st.selectbox(
                "Version 1",
                options=available_versions,
                key=version_1_key,
            )
        with swap_col:
            st.button(
                "⇄",
                key="overview_custom_swap_versions",
                help="Swap versions",
                on_click=_swap_overview_versions,
                width="content",
            )
        with version_2_col:
            selected_version_2 = st.selectbox(
                "Version 2",
                options=version_2_options,
                key=version_2_key,
            )

        with contextlib.suppress(Exception):
            st.query_params.update(
                {
                    "ov_pair": custom_label,
                    "ov_baseline": selected_version_1,
                    "ov_compare": selected_version_2,
                }
            )

        version_1_is_vllm = selected_version_1.startswith("vLLM-")
        version_2_is_vllm = selected_version_2.startswith("vLLM-")
        is_vllm_pair = version_1_is_vllm and version_2_is_vllm
        is_cross_family_pair = version_1_is_vllm != version_2_is_vllm
        ov_current, ov_previous = selected_version_1, selected_version_2
        ov_parity_current = ov_current
        if is_cross_family_pair and version_1_is_vllm:
            ov_parity_current = selected_version_2

        release_info = next(
            (
                pair
                for pair in OVERVIEW_RELEASE_PAIRS
                if pair["current"] == ov_parity_current
            ),
            {},
        )
        ov_additional = (
            release_info.get("additional", []) if not version_1_is_vllm else []
        )
        if is_cross_family_pair:
            ov_upstream = (
                selected_version_1 if version_1_is_vllm else selected_version_2
            )
        elif is_vllm_pair:
            ov_upstream = None
        else:
            ov_upstream = release_info.get("upstream")
    else:
        selected_pair = OVERVIEW_RELEASE_PAIRS[pair_labels.index(selected_comparison)]
        ov_current = selected_pair["current"]
        ov_previous = selected_pair["previous"]
        ov_upstream = selected_pair.get("upstream")
        ov_additional = selected_pair.get("additional", [])
        ov_parity_current = ov_current
        is_vllm_pair = ov_current.startswith("vLLM-") and ov_previous.startswith(
            "vLLM-"
        )

        with contextlib.suppress(Exception):
            st.query_params.update({"ov_pair": selected_comparison})

    overview_versions = [ov_current, ov_previous, ov_upstream, *ov_additional]
    missing_exact_versions = [
        version
        for version in (ov_current, ov_previous)
        if not _overview_version_mask(df, [version]).any()
    ]
    if missing_exact_versions:
        st.info(
            "No data matches the exact selected version(s): "
            f"{', '.join(missing_exact_versions)}. Overview excludes version variants."
        )
        return

    overview_methodology_rows = _overview_rows_for_versions(df, overview_versions)
    _render_methodology_note(overview_methodology_rows["version"].unique())

    st.markdown(
        f"Executive summary comparing **{ov_current}** against **{ov_previous}**."
    )

    data = _compute_overview_data(
        df,
        current=ov_current,
        previous=ov_previous,
        upstream=ov_upstream,
        additional=ov_additional,
        parity_current=ov_parity_current,
    )
    if data["total_cmp"] == 0:
        st.info(
            "No matching benchmark configurations with comparable throughput were "
            f"found for {ov_current} vs {ov_previous}."
        )
        return

    # ── Row 1: Top-level KPI cards ──────────────────────────────────
    c1, c2, c3 = st.columns(3)

    # Best Throughput Gain
    with c1:
        color_cls = "val-green" if data["best_gain"] > 0 else "val-red"
        bg = data.get("best_gain_combo")
        bg_detail = ""
        if bg:
            bg_detail = (
                f"<b>{bg['short_name']}</b> on {_accel_display(bg['accelerator'])} "
                f"(TP{bg['tp']}, {_display_profile(bg['profile'], bg.get('custom_isl_osl', ''))})"
            )
        st.markdown(
            f"""<div class="overview-card"><details><summary>
<div class="overview-card-title">Best Throughput Gain</div>
<div class="overview-card-value {color_cls}">
<span class="icon">↑</span> +{data["best_gain"]:.1f} %
</div>
</summary>
<div class="overview-card-detail">
Largest throughput improvement (geometric mean of
<code>output_tok/sec</code>) across {data["total_cmp"]} compared
combinations.<br><br>
<b>Where:</b> {bg_detail}
</div></details></div>""",
            unsafe_allow_html=True,
        )

    # Worst Regression
    with c2:
        wr_val = data["worst_regression"]
        wr_cls = "val-red" if wr_val < 0 else "val-green"
        wr_icon = "⊖" if wr_val < 0 else "✓"
        wc = data.get("worst_reg_combo")
        wm = data.get("worst_reg_metric", "")
        wr_detail = ""
        if wc:
            wr_detail = (
                f"<b>{wc['short_name']}</b> on {_accel_display(wc['accelerator'])} "
                f"(TP{wc['tp']}, {_display_profile(wc['profile'], wc.get('custom_isl_osl', ''))})"
                f" — metric: <b>{wm}</b>"
            )
        st.markdown(
            f"""<div class="overview-card"><details><summary>
<div class="overview-card-title">Worst Regression</div>
<div class="overview-card-value {wr_cls}">
<span class="icon">{wr_icon}</span> {wr_val:+.1f} %
</div>
</summary>
<div class="overview-card-detail">
Single largest degradation across Throughput, E2E Latency, P95 TTFT, or
P95 ITL (normalised: negative = regression).<br><br>
<b>Where:</b> {wr_detail}
</div></details></div>""",
            unsafe_allow_html=True,
        )

    # Win Rate
    with c3:
        n_wins = len(data["win_combos"])
        n_losses = len(data["loss_combos"])
        n_neutral = len(data["neutral_combos"])
        loss_lines = ""
        for r in data["loss_combos"]:
            pct = r.get("Throughput_pct")
            loss_lines += (
                f"• {r['short_name']} on {_accel_display(r['accelerator'])} "
                f"(TP{r['tp']}, {_display_profile(r['profile'], r.get('custom_isl_osl', ''))}): "
                f"<span class='val-red'>{pct:+.1f} %</span><br>"
            )
        st.markdown(
            f"""<div class="overview-card"><details><summary>
<div class="overview-card-title">Release Win Rate (Throughput)</div>
<div class="overview-card-value val-blue">
<span class="icon">🏆</span> {data["win_rate"]:.0f} %
</div>
</summary>
<div class="overview-card-detail">
{n_wins} wins / {n_losses} losses / {n_neutral} neutral out of {data["total_cmp"]}
compared combinations (geometric mean throughput).<br>
Changes within ±{NEUTRAL_THRESHOLD_PCT:.0f} % are neutral.<br><br>
{"<b>Losses:</b><br>" + loss_lines if loss_lines else "<b>No losses.</b>"}
</div></details></div>""",
            unsafe_allow_html=True,
        )

    # ── Row 2: Coverage + Health ─────────────────────────────────────
    c4, c5, c6 = st.columns(3)

    # Models Tested
    with c4:
        model_items = "".join(
            f"• {_short_model_name(m)}<br>" for m in data["models_list"]
        )
        st.markdown(
            f"""<div class="overview-card"><details><summary>
                <div class="overview-card-title">Models Tested</div>
                <div class="overview-card-value">
                    <span class="icon">🔬</span> {data["models_tested"]}
                </div>
            </summary>
            <div class="overview-card-detail">
                {model_items}
            </div></details></div>""",
            unsafe_allow_html=True,
        )

    # Accelerators Covered
    with c5:
        accel_items = "".join(f"• {_accel_display(a)}<br>" for a in data["accels_list"])
        st.markdown(
            f"""<div class="overview-card"><details><summary>
                <div class="overview-card-title">Accelerators Covered</div>
                <div class="overview-card-value">
                    <span class="icon">▦</span> {data["accels_covered"]}
                </div>
            </summary>
            <div class="overview-card-detail">
                {accel_items}
            </div></details></div>""",
            unsafe_allow_html=True,
        )

    # Release Health Score
    with c6:
        h = data["health"]
        h_cls = {
            "Healthy": "val-green",
            "Warning": "val-amber",
            "Regression": "val-red",
        }[h]
        dots = _health_dots_html(h)
        n_losses = len(data["loss_combos"])
        st.markdown(
            f"""<div class="overview-card"><details><summary>
<div class="overview-card-title">Release Health Score</div>
<div class="overview-card-value {h_cls}">
{h} {dots}
</div>
</summary>
<div class="overview-card-detail">
Non-regression rate: {data["win_rate"]:.0f} %
= ({data["total_cmp"]} − {n_losses} losses) / {data["total_cmp"]} total.<br>
Changes within ±{NEUTRAL_THRESHOLD_PCT:.0f} % are not counted as losses.<br><br>
• <b>Healthy</b> — ≥ 90 %<br>
• <b>Warning</b> — ≥ 70 %<br>
• <b>Regression</b> — &lt; 70 %
</div></details></div>""",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── vLLM Parity Scorecard ───────────────────────────────────────
    if is_vllm_pair:
        pass
    elif not ov_upstream:
        st.markdown("### Upstream vLLM Parity")
        st.info(f"No upstream vLLM reference is configured for {ov_parity_current}.")
        st.markdown("---")
    else:
        st.markdown("### Upstream vLLM Parity")
        _vllm_ver = ov_upstream.replace("vLLM-", "v")
        _parity_accelerator_names = ", ".join(
            _accel_display(accelerator) for accelerator in OVERVIEW_PARITY_ACCELERATORS
        )
        st.caption(
            f"Comparing {ov_parity_current} against {ov_upstream}. The goal is matching or exceeding "
            f"the selected vLLM baseline. Comparisons are shown separately for {_parity_accelerator_names} "
            "when matching benchmark configurations are available. "
            f'"At parity" means within ±{P50_THRESHOLD_PCT:.0f} % for throughput and ±{P95_THRESHOLD_PCT:.0f} % for TTFT/ITL P95.'
        )
        available_vllm_accels = [
            accelerator
            for accelerator in OVERVIEW_PARITY_ACCELERATORS
            if any(r["accelerator"] == accelerator for r in data["vllm_results"])
        ]
        unavailable_vllm_accels = [
            accelerator
            for accelerator in OVERVIEW_PARITY_ACCELERATORS
            if accelerator not in available_vllm_accels
        ]
        if not available_vllm_accels:
            st.info(
                "No matching RHAIIS and upstream vLLM runs were found for this release pair "
                f"on {_parity_accelerator_names}."
            )
        elif unavailable_vllm_accels:
            missing_accel_names = ", ".join(
                _accel_display(accelerator) for accelerator in unavailable_vllm_accels
            )
            st.caption(
                "No matching configurations are available for "
                f"{missing_accel_names} in this release pair."
            )

        def _vllm_indicator(pct, better, similar):
            if better and not similar:
                return "🟢"
            return "🟡" if similar else "🔴"

        def _vllm_metric_cell(pct, better, similar):
            if pct is None:
                return '<td style="text-align:right;opacity:0.4">—</td>'
            icon = _vllm_indicator(pct, better, similar)
            return f'<td style="text-align:right">{icon} {pct:+.1f} %</td>'

        _vllm_dialog_metrics = {
            "Output Throughput": {
                "column": "output_tok/sec",
                "aggregation": "geom_mean",
                "higher_is_better": True,
            },
            "Total Throughput": {
                "column": "total_tok/sec",
                "aggregation": "geom_mean",
                "higher_is_better": True,
            },
            "End-to-End Latency": {
                "column": "request_latency_median",
                "aggregation": "geom_mean",
                "higher_is_better": False,
            },
            "TTFT P95": {
                "column": "ttft_p95",
                "aggregation": "geom_mean",
                "higher_is_better": False,
            },
            "ITL P95": {
                "column": "itl_p95",
                "aggregation": "geom_mean",
                "higher_is_better": False,
            },
        }

        @st.dialog("vLLM Parity — Metric Details", width="large")
        def _show_vllm_compare_dialog(r):
            short_name = r["short_name"]
            profile_display = r["profile"]

            mask_common = (
                (df["model"] == r["model"])
                & (df["TP"] == r["tp"])
                & (df["accelerator"] == r["accelerator"])
                & (df["profile"] == r["profile_raw"])
                & (df["custom_isl_osl"] == r["custom_isl_osl"])
                & (df["dataset"] == r["dataset"])
                & (df["spec_decoding"] == r["spec_decoding"])
                & (df["prefix_caching"] == r["prefix_caching"])
            )
            df_v1 = df[mask_common & _overview_version_mask(df, [ov_parity_current])]
            df_v2 = df[mask_common & _overview_version_mask(df, [ov_upstream])]

            if df_v1.empty or df_v2.empty:
                st.warning("No data available for this comparison.")
                return

            v1_conc = set(df_v1["intended concurrency"].dropna().unique())
            v2_conc = set(df_v2["intended concurrency"].dropna().unique())
            common_conc = sorted(v1_conc & v2_conc)
            if not common_conc:
                st.warning("No common concurrency levels found between versions.")
                return

            conc_for_geomean = {c for c in common_conc if c > 1}

            summary_rows = []
            for mname, mcfg in _vllm_dialog_metrics.items():
                pct, better, _, _, similar = compare_two_datasets(
                    df_v1,
                    df_v2,
                    mcfg,
                    conc_for_geomean,
                )
                if pct is not None:
                    sign = "+" if pct > 0 else ""
                    status = "🟡" if similar else ("🟢" if better else "🔴")
                    cell_text = f"{status} {ov_parity_current} ({sign}{pct:.1f}%)"
                else:
                    cell_text = "N/A"
                summary_rows.append(
                    {
                        "Metric": mname,
                        f"{ov_parity_current} vs {ov_upstream}": cell_text,
                    }
                )

            st.markdown(
                f"**Comparing:** {ov_parity_current} vs {ov_upstream} &nbsp;|&nbsp; "
                f"**{_accel_display(r['accelerator'])}** &nbsp;|&nbsp; ISL/OSL: **{profile_display}**"
            )
            st.dataframe(
                pd.DataFrame(summary_rows),
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Metric": st.column_config.TextColumn("Metric"),
                    f"{ov_parity_current} vs {ov_upstream}": st.column_config.TextColumn(
                        f"{ov_parity_current} vs {ov_upstream}",
                    ),
                },
            )

            st.markdown(
                "**📊 View detailed graphs** — click any metric to compare across concurrency levels:"
            )
            btn_cols = st.columns(len(_vllm_dialog_metrics))
            for i, mname in enumerate(_vllm_dialog_metrics):
                with btn_cols[i]:
                    if st.button(
                        f"📊 {mname}",
                        key=f"vllm_dlg_btn_{i}",
                        use_container_width=True,
                        type="primary",
                    ):
                        st.session_state._vllm_dlg_selected_metric = mname

            selected_metric = st.session_state.get("_vllm_dlg_selected_metric")
            if selected_metric and selected_metric in _vllm_dialog_metrics:
                mcfg = _vllm_dialog_metrics[selected_metric]
                col_name = mcfg["column"]

                st.markdown(f"#### {selected_metric} vs Concurrency")
                st.markdown(
                    f"**{ov_parity_current}** vs **{ov_upstream}** &nbsp;|&nbsp; "
                    f"**{_accel_display(r['accelerator'])}** &nbsp;|&nbsp; ISL/OSL: **{profile_display}**"
                )

                v1_vals, v2_vals = [], []
                for c in common_conc:
                    g1 = df_v1[df_v1["intended concurrency"] == c][col_name]
                    g2 = df_v2[df_v2["intended concurrency"] == c][col_name]
                    v1_vals.append(float(g1.mean()) if len(g1) > 0 else None)
                    v2_vals.append(float(g2.mean()) if len(g2) > 0 else None)

                if col_name == "ttft_p95":
                    v1_vals = [v / 1000 if v is not None else None for v in v1_vals]
                    v2_vals = [v / 1000 if v is not None else None for v in v2_vals]

                x_vals = [int(c) for c in common_conc]
                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=x_vals,
                        y=v1_vals,
                        mode="lines+markers",
                        name=f"{short_name} ({ov_parity_current})",
                        line={"color": "#EF553B", "width": 2.5},
                        marker={"size": 8},
                        hovertemplate=(
                            f"<b>{short_name}</b> — {ov_parity_current}<br>"
                            "Concurrency: %{x}<br>"
                            "Value: %{y:,.2f}<extra></extra>"
                        ),
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=x_vals,
                        y=v2_vals,
                        mode="lines+markers",
                        name=f"{short_name} ({ov_upstream})",
                        line={"color": "#636EFA", "width": 2.5},
                        marker={"size": 8},
                        hovertemplate=(
                            f"<b>{short_name}</b> — {ov_upstream}<br>"
                            "Concurrency: %{x}<br>"
                            "Value: %{y:,.2f}<extra></extra>"
                        ),
                    )
                )

                if "tok/sec" in col_name:
                    y_title = "Tokens / sec"
                elif "latency" in col_name.lower() or col_name == "ttft_p95":
                    y_title = "Seconds"
                else:
                    y_title = "Milliseconds"

                fig.update_layout(
                    height=600,
                    xaxis_title="Concurrency",
                    yaxis_title=y_title,
                    margin={"t": 30, "b": 60},
                    hovermode="x unified",
                    legend={
                        "orientation": "v",
                        "yanchor": "top",
                        "y": 1,
                        "xanchor": "left",
                        "x": 1.02,
                        "font": {"size": 11},
                        "itemclick": "toggle",
                        "itemdoubleclick": "toggleothers",
                    },
                    xaxis={
                        "type": "category",
                        "categoryorder": "array",
                        "categoryarray": x_vals,
                    },
                )
                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key=f"vllm_dlg_{selected_metric}",
                    theme=None,
                )

                st.caption(
                    "💡 **Tip:** Click a legend entry to toggle it. "
                    "Double-click to isolate a single trace. "
                    f"Warm colors (reds/oranges) = **{ov_parity_current}**, "
                    f"cool colors (blues/greens) = **{ov_upstream}**."
                )
                conc_str = ", ".join(str(int(c)) for c in sorted(conc_for_geomean))
                st.caption(
                    f"ℹ️ Graph shows all common concurrency levels. "
                    f"Geometric mean uses: {conc_str}."
                )

        for parity_accel in available_vllm_accels:
            accelerator_results = [
                r for r in data["vllm_results"] if r["accelerator"] == parity_accel
            ]
            accelerator_wins = sum(
                1 for r in accelerator_results if r["better"] and not r["similar"]
            )
            accelerator_ties = sum(1 for r in accelerator_results if r["similar"])
            accelerator_losses = sum(
                1 for r in accelerator_results if not r["better"] and not r["similar"]
            )
            total_compared = len(accelerator_results)
            parity_pct = (accelerator_wins + accelerator_ties) / total_compared * 100
            parity_cls = (
                "val-green"
                if parity_pct >= 80
                else ("val-amber" if parity_pct >= 60 else "val-red")
            )
            hue = (
                "green"
                if accelerator_losses == 0
                else ("yellow" if accelerator_losses <= accelerator_wins else "red")
            )
            accelerator_tput_avg = float(
                np.mean([r["pct"] for r in accelerator_results])
            )
            accelerator_ttft_data = [
                r for r in data["vllm_ttft_data"] if r["accelerator"] == parity_accel
            ]
            accelerator_itl_data = [
                r for r in data["vllm_itl_data"] if r["accelerator"] == parity_accel
            ]
            accelerator_ttft_avg = (
                float(np.mean([r["ttft_pct"] for r in accelerator_ttft_data]))
                if accelerator_ttft_data
                else 0.0
            )
            accelerator_itl_avg = (
                float(np.mean([r["itl_pct"] for r in accelerator_itl_data]))
                if accelerator_itl_data
                else 0.0
            )
            vllm_avg_cls = "val-green" if accelerator_tput_avg >= 0 else "val-red"
            vllm_ttft_avg_cls = "val-green" if accelerator_ttft_avg <= 0 else "val-red"
            vllm_itl_avg_cls = "val-green" if accelerator_itl_avg <= 0 else "val-red"
            accelerator_n_models = len({r["model"] for r in accelerator_results})
            accelerator_n_profiles = len({r["profile"] for r in accelerator_results})
            sorted_vllm = sorted(
                accelerator_results,
                key=lambda x: x["pct"] or 0,
                reverse=True,
            )

            vllm_table_rows = ""
            behind_rows = []
            for idx, r in enumerate(sorted_vllm):
                is_behind = not r.get("better") and not r.get("similar")
                vllm_table_rows += (
                    f"<tr>"
                    f'<td style="text-align:left"><b>{r["short_name"]}</b></td>'
                    f'<td style="text-align:center">{r["tp"]}</td>'
                    f'<td style="text-align:left">{r["profile"]}</td>'
                    f"{_vllm_metric_cell(r['pct'], r.get('better'), r.get('similar'))}"
                    f"{_vllm_metric_cell(r.get('ttft_pct'), r.get('ttft_better'), r.get('ttft_similar'))}"
                    f"{_vllm_metric_cell(r.get('itl_pct'), r.get('itl_better'), r.get('itl_similar'))}"
                    f"</tr>"
                )
                if is_behind:
                    behind_rows.append((idx, r))

            with st.container():
                st.markdown(
                    f'<div class="vllm-merge-marker vllm-merge-{hue}"></div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"""<div class="vllm-scorecard vllm-hue-{hue}">
<div class="vllm-scorecard-title">{ov_parity_current} vs vLLM {_vllm_ver} ({_accel_display(parity_accel)})</div>
<div class="vllm-stat-row">
<div class="vllm-stat">
<div class="vllm-stat-label">At or Above Parity</div>
<div class="vllm-stat-value {parity_cls}">{parity_pct:.0f} %</div>
</div>
<div class="vllm-stat">
<div class="vllm-stat-label">Avg Throughput Δ</div>
<div class="vllm-stat-value {vllm_avg_cls}">{accelerator_tput_avg:+.1f} %</div>
</div>
<div class="vllm-stat">
<div class="vllm-stat-label">Avg TTFT P95 Δ</div>
<div class="vllm-stat-value {vllm_ttft_avg_cls}">{accelerator_ttft_avg:+.1f} %</div>
</div>
<div class="vllm-stat">
<div class="vllm-stat-label">Avg ITL P95 Δ</div>
<div class="vllm-stat-value {vllm_itl_avg_cls}">{accelerator_itl_avg:+.1f} %</div>
</div>
<div class="vllm-stat">
<div class="vllm-stat-label">Ahead</div>
<div class="vllm-stat-value val-green">{accelerator_wins}</div>
</div>
<div class="vllm-stat">
<div class="vllm-stat-label">At Parity</div>
<div class="vllm-stat-value val-amber">{accelerator_ties}</div>
</div>
<div class="vllm-stat">
<div class="vllm-stat-label">Behind</div>
<div class="vllm-stat-value val-red">{accelerator_losses}</div>
</div>
                <div class="vllm-stat">
                    <div class="vllm-stat-label">Models Compared</div>
                    <div class="vllm-stat-value">{accelerator_n_models}</div>
                </div>
                <div class="vllm-stat">
                    <div class="vllm-stat-label">Workload Profiles</div>
                    <div class="vllm-stat-value">{accelerator_n_profiles}</div>
                </div>
            </div>
        </div>""",
                    unsafe_allow_html=True,
                )

                with st.expander(
                    f"Per-model breakdown and comparisons "
                    f"(throughput ±{P50_THRESHOLD_PCT:.0f} %, "
                    f"TTFT/ITL P95 ±{P95_THRESHOLD_PCT:.0f} %)",
                    expanded=False,
                ):
                    st.markdown(
                        f"""<div class="overview-card-detail">
Per-model delta (geometric mean, {_accel_display(parity_accel)}):
<table class="vllm-parity-table">
<thead><tr>
    <th style="text-align:left">Model</th>
    <th style="text-align:center">TP</th>
    <th style="text-align:left">Profile</th>
    <th style="text-align:right">Throughput Δ (±{P50_THRESHOLD_PCT:.0f} %)</th>
    <th style="text-align:right">TTFT P95 Δ (±{P95_THRESHOLD_PCT:.0f} %)</th>
    <th style="text-align:right">ITL P95 Δ (±{P95_THRESHOLD_PCT:.0f} %)</th>
</tr></thead>
<tbody>{vllm_table_rows}</tbody>
</table>
<br>
🟢 Ahead (beyond threshold) · 🟡 At Parity (throughput ±{P50_THRESHOLD_PCT:.0f} %, TTFT/ITL P95 ±{P95_THRESHOLD_PCT:.0f} %) · 🔴 Behind (beyond threshold)<br>
<i>For latency metrics (TTFT/ITL), lower is better — a negative Δ means RHAIIS is faster.</i>
</div>""",
                        unsafe_allow_html=True,
                    )

                    if behind_rows:
                        st.caption(
                            f"Compare {_accel_display(parity_accel)} models behind parity:"
                        )
                        cols = st.columns(len(behind_rows) + max(len(behind_rows), 2))
                        accelerator_key = parity_accel.lower().replace(" ", "_")
                        for i, (idx, r) in enumerate(behind_rows):
                            with cols[i]:
                                if st.button(
                                    f"📊 {r['short_name']}",
                                    key=f"vllm_cmp_{accelerator_key}_{idx}",
                                    help=f"{r['short_name']} (TP{r['tp']}) {r['profile']}",
                                ):
                                    _show_vllm_compare_dialog(r)

        st.markdown("---")

    # ── Release Health by Model Family ──────────────────────────────
    st.markdown("### Release Health by Model Family")
    st.caption(
        f"Per-family rollup comparing **{ov_current}** against **{ov_previous}**. "
        "**Avg Tput** is the mean throughput change across all combinations "
        "(model x accelerator x profile). "
        "**Win Rate** is the percentage of combinations where throughput improved. "
        "Click any family card to drill down into per-combo details."
    )

    _METRIC_SHORT = {"TTFT P95": "TTFT", "ITL P95": "ITL", "Throughput": "Tput"}
    families = list(data["family_rollup"].items())
    for row_start in range(0, len(families), 3):
        row = families[row_start : row_start + 3]
        cols = st.columns(3)
        for idx, (family, info) in enumerate(row):
            with cols[idx]:
                status_cls = {
                    "Healthy": "status-healthy",
                    "Warning": "status-warning",
                    "Regression": "status-regression",
                }[info["health"]]
                badge_cls = {
                    "Healthy": "badge-healthy",
                    "Warning": "badge-warning",
                    "Regression": "badge-regression",
                }[info["health"]]
                dots = _health_dots_html(info["health"])

                worst_label = _METRIC_SHORT.get(
                    info["worst_metric"], info["worst_metric"] or ""
                )
                worst_line = (
                    (
                        f'<div class="family-card-stat">'
                        f"Worst: <b>{worst_label}</b> {info['worst_raw_pct']:+.1f} %"
                        f"</div>"
                    )
                    if info["worst_metric"]
                    else ""
                )

                wr_cls = (
                    "val-green"
                    if info["win_rate"] >= 90
                    else ("val-red" if info["win_rate"] < 70 else "")
                )
                tput_cls = "val-green" if info["avg_tput_pct"] >= 0 else "val-red"

                fam_accels = sorted(
                    {_accel_display(r["accelerator"]) for r in info["results"]}
                )
                fam_profiles = sorted(
                    {
                        _display_profile(r["profile"], r.get("custom_isl_osl", ""))
                        for r in info["results"]
                    }
                )
                n_combos = len(info["results"])

                detail_lines = ""
                for r in sorted(
                    info["results"], key=lambda x: (x["short_name"], x["accelerator"])
                ):
                    pct = r.get("Throughput_pct")
                    if pct is None:
                        continue
                    icon = (
                        "🟡"
                        if r.get("Throughput_similar")
                        else ("🟢" if pct > 0 else "🔴")
                    )
                    prof = _display_profile(r["profile"], r.get("custom_isl_osl", ""))
                    detail_lines += (
                        f"• {icon} <b>{r['short_name']}</b> "
                        f"TP{r['tp']} · {_accel_display(r['accelerator'])} · {prof}: "
                        f"{pct:+.1f} %<br>"
                    )

                st.markdown(
                    f"""<div class="overview-family-card {status_cls}"><details><summary>
<div class="family-card-header">
<span class="family-card-name">{family}</span>
<span>{dots} <span class="family-card-badge {badge_cls}">{info["health"]}</span></span>
</div>
<div class="family-card-stat">{info["n_models"]} model{"s" if info["n_models"] != 1 else ""} &nbsp;&nbsp; Avg Tput: <b class="{tput_cls}">{info["avg_tput_pct"]:+.1f} %</b></div>
{worst_line}
<div class="family-card-stat">Competitive Win Rate: <b class="{wr_cls}">{info["win_rate"]:.0f} %</b></div>
</summary>
<div class="overview-card-detail">
<b>Coverage:</b> {", ".join(fam_accels)} &mdash; {n_combos} combo{"s" if n_combos != 1 else ""} across {", ".join(fam_profiles)}<br><br>
<b>Per-combo throughput delta (geometric mean):</b><br><br>
{detail_lines}
</div></details></div>""",
                    unsafe_allow_html=True,
                )

    st.caption(
        "**Worst** shows the single largest regression across Throughput, TTFT, and ITL "
        "(the specific metric varies by family). "
        f"Changes within ±{NEUTRAL_THRESHOLD_PCT:.0f} % are excluded from win/loss (neutral). "
        "**Status** is derived from win rate: "
        "Healthy ≥ 90 %, Warning ≥ 70 %, Regression < 70 %."
    )

    st.markdown("---")

    # ── Per-Accelerator Health Cards ────────────────────────────────
    st.markdown("### Performance by Accelerator")
    st.caption(
        f"Per-accelerator rollup comparing **{ov_current}** against **{ov_previous}**. "
        "**Avg Tput** is the mean throughput change across all combinations "
        "(model x accelerator x profile). "
        "**Win Rate** is the percentage of combinations where throughput improved. "
        "Click any accelerator card to drill down into per-combo details."
    )
    accel_cols = st.columns(len(data["accel_rollup"]) or 1)
    for idx, (accel, info) in enumerate(data["accel_rollup"].items()):
        with accel_cols[idx]:
            status_cls = {
                "Healthy": "status-healthy",
                "Warning": "status-warning",
                "Regression": "status-regression",
            }[info["health"]]
            badge_cls = {
                "Healthy": "badge-healthy",
                "Warning": "badge-warning",
                "Regression": "badge-regression",
            }[info["health"]]
            dots = _health_dots_html(info["health"])

            worst_label = _METRIC_SHORT.get(
                info["worst_metric"], info["worst_metric"] or ""
            )
            worst_line = (
                (
                    f'<div class="family-card-stat">'
                    f"Worst: <b>{worst_label}</b> {info['worst_raw_pct']:+.1f} %"
                    f"</div>"
                )
                if info["worst_metric"]
                else ""
            )

            wr_cls = (
                "val-green"
                if info["win_rate"] >= 90
                else ("val-red" if info["win_rate"] < 70 else "")
            )
            tput_cls = "val-green" if info["avg_tput_pct"] >= 0 else "val-red"

            accel_families = sorted(
                {_model_family(r["model"]) for r in info["results"]}
            )
            accel_profiles = sorted(
                {
                    _display_profile(r["profile"], r.get("custom_isl_osl", ""))
                    for r in info["results"]
                }
            )
            n_combos = len(info["results"])

            detail_lines = ""
            for r in sorted(
                info["results"], key=lambda x: (x["short_name"], x["profile"])
            ):
                pct = r.get("Throughput_pct")
                if pct is None:
                    continue
                icon = (
                    "🟡" if r.get("Throughput_similar") else ("🟢" if pct > 0 else "🔴")
                )
                prof = _display_profile(r["profile"], r.get("custom_isl_osl", ""))
                detail_lines += (
                    f"• {icon} <b>{r['short_name']}</b> "
                    f"TP{r['tp']} · {prof}: "
                    f"{pct:+.1f} %<br>"
                )

            st.markdown(
                f"""<div class="overview-family-card {status_cls}"><details><summary>
<div class="family-card-header">
<span class="family-card-name">{_accel_display(accel)}</span>
<span>{dots} <span class="family-card-badge {badge_cls}">{info["health"]}</span></span>
</div>
<div class="family-card-stat">{info["n_models"]} model{"s" if info["n_models"] != 1 else ""} &nbsp;&nbsp; Avg Tput: <b class="{tput_cls}">{info["avg_tput_pct"]:+.1f} %</b></div>
{worst_line}
<div class="family-card-stat">Competitive Win Rate: <b class="{wr_cls}">{info["win_rate"]:.0f} %</b></div>
</summary>
<div class="overview-card-detail">
<b>Coverage:</b> {", ".join(accel_families)} &mdash; {n_combos} combo{"s" if n_combos != 1 else ""} across {", ".join(accel_profiles)}<br><br>
<b>Per-combo throughput delta (geometric mean):</b><br><br>
{detail_lines}
</div></details></div>""",
                unsafe_allow_html=True,
            )
    st.caption(
        "**Worst** shows the single largest regression across Throughput, TTFT, and ITL "
        "(the specific metric varies by accelerator). "
        f"Changes within ±{NEUTRAL_THRESHOLD_PCT:.0f} % are excluded from win/loss (neutral). "
        "**Status** is derived from win rate: "
        "Healthy ≥ 90 %, Warning ≥ 70 %, Regression < 70 %."
    )

    st.markdown("---")

    # ── Regression Heatmap ──────────────────────────────────────────
    st.markdown(
        '<div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap">'
        '<div><h3 style="margin:0">Regression Heatmap</h3></div>'
        '<div style="font-size:0.8rem;color:#6b7280">'
        '<span class="hm-cell hm-improve-strong" style="font-size:0.75rem">■ Improvement</span> &nbsp; '
        '<span class="hm-cell hm-similar" style="font-size:0.75rem">■ Similar (within threshold)</span> &nbsp; '
        '<span class="hm-cell hm-similar" style="font-size:0.75rem">■ TTFT Review</span> &nbsp; '
        '<span class="hm-cell hm-regress-strong" style="font-size:0.75rem">■ Regression</span> &nbsp; '
        '<span style="font-size:0.75rem;color:#dc2626;font-weight:700">⚠</span> '
        '<span style="font-size:0.75rem">= ITL P50 regressed &gt;5 %</span>'
        "</div></div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"% delta: **{ov_current}** vs. **{ov_previous}** "
        "(geometric mean across concurrency levels). "
        f"P50 metrics: ±{P50_THRESHOLD_PCT:.0f} % · P95 metrics: ±{P95_THRESHOLD_PCT:.0f} %."
    )

    st.caption(TTFT_COLOR_CRITERIA)

    heatmap_cols = [
        ("Throughput", True, "Mean Output Throughput (tok/s)"),
        ("Total Throughput", True, "Total Throughput (tok/s)"),
        ("E2E Latency", False, "Median E2E Latency (s)"),
        ("TTFT P95", False, "TTFT P95 Δ (%)"),
        ("ITL P95", False, "P95 ITL (ms)"),
    ]

    _hm_dialog_metrics = {
        "Output Throughput": {
            "column": "output_tok/sec",
            "aggregation": "geom_mean",
            "higher_is_better": True,
        },
        "Total Throughput": {
            "column": "total_tok/sec",
            "aggregation": "geom_mean",
            "higher_is_better": True,
        },
        "End-to-End Latency (P50)": {
            "column": "request_latency_median",
            "aggregation": "geom_mean",
            "higher_is_better": False,
        },
        "TTFT P50": {
            "column": "ttft_median",
            "aggregation": "geom_mean",
            "higher_is_better": False,
        },
        "TTFT P95": {
            "column": "ttft_p95",
            "aggregation": "geom_mean",
            "higher_is_better": False,
        },
        "ITL P50": {
            "column": "itl_median",
            "aggregation": "geom_mean",
            "higher_is_better": False,
        },
        "ITL P95": {
            "column": "itl_p95",
            "aggregation": "geom_mean",
            "higher_is_better": False,
        },
    }

    @st.dialog("Version Comparison — Metric Details", width="large")
    def _show_hm_compare_dialog(
        model, tp, accel, profile, cisl_osl, dset, sdec, pcache, turns=1
    ):
        short_name = _short_model_name(model)
        profile_display = _display_profile(profile, cisl_osl)

        mask_common = (
            (df["model"] == model)
            & (df["TP"] == tp)
            & (df["accelerator"] == accel)
            & (df["profile"] == profile)
            & (df["custom_isl_osl"] == cisl_osl)
            & (df["dataset"] == dset)
            & (df["spec_decoding"] == sdec)
            & (df["prefix_caching"] == pcache)
            & (df["turns"] == turns)
        )
        df_v1 = df[mask_common & _overview_version_mask(df, [ov_current])]
        df_v2 = df[mask_common & _overview_version_mask(df, [ov_previous])]

        if df_v1.empty or df_v2.empty:
            st.warning("No data available for this comparison.")
            return

        v1_conc = set(df_v1["intended concurrency"].dropna().unique())
        v2_conc = set(df_v2["intended concurrency"].dropna().unique())
        common_conc = sorted(v1_conc & v2_conc)
        if not common_conc:
            st.warning("No common concurrency levels found between versions.")
            return

        conc_for_geomean = {c for c in common_conc if c > 1}

        ttft = _compare_ttft(df_v1, df_v2, conc_for_geomean)

        summary_rows = []
        for mname, mcfg in _hm_dialog_metrics.items():
            if mname == "TTFT P95":
                cell_text = _format_ttft_p95_summary(ttft, ov_current)
            else:
                if mname == "TTFT P50":
                    metric = ttft["TTFT P50"]
                    pct = metric["pct"]
                    is_improvement = ttft["status"] == "improvement"
                    status = "🟢" if is_improvement else "🟡"
                    suffix = (
                        " · Review"
                        if metric["direction"] and not is_improvement
                        else ""
                    )
                else:
                    pct, better, _, _, similar = compare_two_datasets(
                        df_v1, df_v2, mcfg, conc_for_geomean
                    )
                    status = "🟡" if similar else ("🟢" if better else "🔴")
                    suffix = ""
                if pct is not None:
                    sign = "+" if pct > 0 else ""
                    cell_text = f"{status} {ov_current} ({sign}{pct:.1f}%){suffix}"
                else:
                    cell_text = f"N/A{suffix}"
            summary_rows.append(
                {"Metric": mname, f"{ov_current} vs {ov_previous}": cell_text}
            )

        st.markdown(f"#### {short_name} (TP{tp}) {profile_display}")
        st.markdown(
            f"**Comparing:** {ov_current} vs {ov_previous} &nbsp;|&nbsp; "
            f"**{_accel_display(accel)}**"
        )
        st.dataframe(
            pd.DataFrame(summary_rows),
            hide_index=True,
            use_container_width=True,
            column_config={
                "Metric": st.column_config.TextColumn("Metric"),
                f"{ov_current} vs {ov_previous}": st.column_config.TextColumn(
                    f"{ov_current} vs {ov_previous}",
                ),
            },
        )

        st.caption(ttft["detail"])

        # Metric buttons + per-metric line charts (same pattern as compare versions)
        st.markdown(
            "**📊 View detailed graphs** — click any metric to compare across concurrency levels:"
        )
        metric_names = list(_hm_dialog_metrics)
        for row_start in range(0, len(metric_names), 4):
            btn_cols = st.columns(4)
            for i, mname in enumerate(metric_names[row_start : row_start + 4]):
                with btn_cols[i]:
                    if st.button(
                        f"📊 {mname}",
                        key=f"hm_dlg_btn_{row_start + i}",
                        use_container_width=True,
                        type="primary",
                    ):
                        st.session_state._hm_dlg_selected_metric = mname

        selected_metric = st.session_state.get("_hm_dlg_selected_metric")
        if selected_metric and selected_metric in _hm_dialog_metrics:
            mcfg = _hm_dialog_metrics[selected_metric]
            col_name = mcfg["column"]

            display_title = selected_metric
            st.markdown(f"#### {display_title} vs Concurrency")
            st.markdown(
                f"**{ov_current}** vs **{ov_previous}** &nbsp;|&nbsp; "
                f"**{_accel_display(accel)}** &nbsp;|&nbsp; ISL/OSL: **{profile_display}**"
            )

            is_ttft = selected_metric in ("TTFT P50", "TTFT P95")
            if is_ttft:
                pairs = ttft[selected_metric]["pairs"]
                if pairs.empty:
                    st.info("No matched TTFT readings at concurrency levels above 1.")
                    return
                x_vals = [int(c) for c in pairs.index]
                v1_vals = (pairs["current"] / 1000).tolist()
                v2_vals = (pairs["previous"] / 1000).tolist()
            else:
                x_vals = [int(c) for c in common_conc]
                v1_vals, v2_vals = [], []
                for c in common_conc:
                    g1 = df_v1[df_v1["intended concurrency"] == c][col_name]
                    g2 = df_v2[df_v2["intended concurrency"] == c][col_name]
                    v1_vals.append(float(g1.mean()) if len(g1) > 0 else None)
                    v2_vals.append(float(g2.mean()) if len(g2) > 0 else None)

            value_hover = "Value: %{y:,.2f}" + (" s" if is_ttft else "")
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=v1_vals,
                    mode="lines+markers",
                    name=f"{short_name} ({ov_current})",
                    line={"color": "#EF553B", "width": 2.5},
                    marker={"size": 8},
                    hovertemplate=(
                        f"<b>{short_name}</b> — {ov_current}<br>"
                        "Concurrency: %{x}<br>"
                        f"{value_hover}<extra></extra>"
                    ),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=v2_vals,
                    mode="lines+markers",
                    name=f"{short_name} ({ov_previous})",
                    line={"color": "#636EFA", "width": 2.5},
                    marker={"size": 8},
                    hovertemplate=(
                        f"<b>{short_name}</b> — {ov_previous}<br>"
                        "Concurrency: %{x}<br>"
                        f"{value_hover}<extra></extra>"
                    ),
                )
            )

            if "tok/sec" in col_name:
                y_title = "Tokens / sec"
            elif "latency" in col_name.lower() or col_name in (
                "ttft_median",
                "ttft_p95",
            ):
                y_title = "Seconds"
            else:
                y_title = "Milliseconds"

            fig.update_layout(
                height=600,
                xaxis_title="Concurrency",
                yaxis_title=y_title,
                margin={"t": 30, "b": 60},
                hovermode="x unified",
                legend={
                    "orientation": "v",
                    "yanchor": "top",
                    "y": 1,
                    "xanchor": "left",
                    "x": 1.02,
                    "font": {"size": 11},
                    "itemclick": "toggle",
                    "itemdoubleclick": "toggleothers",
                },
                xaxis={
                    "type": "category",
                    "categoryorder": "array",
                    "categoryarray": x_vals,
                },
            )
            st.plotly_chart(
                fig,
                use_container_width=True,
                key=f"hm_dlg_{selected_metric}",
                theme=None,
            )

            st.caption(
                "💡 **Tip:** Click a legend entry to toggle it. "
                "Double-click to isolate a single trace. "
                f"Warm colors (reds/oranges) = **{ov_current}**, "
                f"cool colors (blues/greens) = **{ov_previous}**."
            )
            if is_ttft:
                conc_str = ", ".join(str(c) for c in x_vals)
                st.caption(
                    "TTFT is shown in seconds. The chart and geometric mean use "
                    f"the same matched concurrency levels: {conc_str}."
                )
            else:
                conc_str = ", ".join(str(int(c)) for c in sorted(conc_for_geomean))
                st.caption(
                    f"ℹ️ Graph shows all common concurrency levels. "
                    f"Geometric mean uses: {conc_str}."
                )

    # ── Sort controls ───────────────────────────────────────────────
    _hm_sort_labels = ["Model", "Profile"] + [
        f"{mname} Δ" for mname, _, _ in heatmap_cols
    ]
    st.caption(
        "Each accelerator can be sorted independently. "
        "**Best first** = highest throughput / lowest latency; "
        "for metric sorts, rows without comparison data go last. "
        "Dark rules mark model boundaries in **Model** sort and "
        "profile boundaries in **Profile** sort."
    )

    def _hm_sorted_results(results, label, direction):
        rows = list(results)
        if label == "Model":
            rows.sort(
                key=lambda r: (
                    r["short_name"].lower(),
                    r["tp"],
                    _display_profile(r["profile"], r.get("custom_isl_osl", "")).lower(),
                ),
                reverse=(direction == "Z → A"),
            )
            return rows
        if label == "Profile":
            rows.sort(
                key=lambda r: (
                    _display_profile(r["profile"], r.get("custom_isl_osl", "")).lower(),
                    r["short_name"].lower(),
                    r["tp"],
                ),
                reverse=(direction == "Z → A"),
            )
            return rows
        mname = label.removesuffix(" Δ")
        higher_is_better = next(h for m, h, _ in heatmap_cols if m == mname)

        def metric_pct(row):
            if mname == "TTFT P95":
                return row["ttft_heatmap"]["pct"]
            return row.get(f"{mname}_pct")

        present = [r for r in rows if metric_pct(r) is not None]
        missing = [r for r in rows if metric_pct(r) is None]
        present.sort(
            key=lambda r: (
                r["short_name"].lower(),
                r["tp"],
                _display_profile(r["profile"], r.get("custom_isl_osl", "")).lower(),
            )
        )
        reverse = (direction == "Best first") == higher_is_better
        present.sort(key=metric_pct, reverse=reverse)
        return present + missing

    # Column widths: Model | Profile | metric columns | compare button
    _hm_n_metrics = len(heatmap_cols)
    _hm_widths = [2.8, 1.8] + [1.4] * _hm_n_metrics + [0.5]

    _accel_colors = {
        "H200": "#22c55e",
        "MI300X": "#f97316",
        "B200": "#3b82f6",
        "B300": "#8b5cf6",
        "TPU": "#ef4444",
        "Spyre": "#ec4899",
    }
    _accel_default_color = "#6b7280"

    for accel, info in data["accel_rollup"].items():
        _accel_clr = _accel_colors.get(accel, _accel_default_color)
        st.markdown(
            f'<div style="border-left:4px solid {_accel_clr};padding:0.4rem 0.8rem;'
            f"margin:1rem 0 0.5rem 0;background:linear-gradient(90deg,{_accel_clr}11,transparent);"
            f'border-radius:0 6px 6px 0;font-weight:700;font-size:1rem;color:#1a1f36">'
            f"{_accel_display(accel)}</div>",
            unsafe_allow_html=True,
        )
        _hm_toolbar = st.columns([2.2, 3.3, 4.5])
        with _hm_toolbar[0]:
            _hm_sort_label = st.selectbox(
                "Sort rows by",
                _hm_sort_labels,
                index=0,
                key=f"hm_sort_label_{accel}",
            )
        _hm_is_text_sort = _hm_sort_label in ("Model", "Profile")
        _hm_dir_options = (
            ["A → Z", "Z → A"] if _hm_is_text_sort else ["Best first", "Worst first"]
        )
        _hm_dir_key = "text" if _hm_is_text_sort else _hm_sort_label
        with _hm_toolbar[1]:
            _hm_sort_dir = st.radio(
                "Direction",
                _hm_dir_options,
                index=0,
                horizontal=True,
                key=f"hm_sort_dir_{accel}_{_hm_dir_key}",
            )
        seen = {}
        for r in _hm_sorted_results(info["results"], _hm_sort_label, _hm_sort_dir):
            key = (
                r["model"],
                r["tp"],
                r["profile"],
                r.get("custom_isl_osl", ""),
                r.get("dataset", ""),
                r.get("spec_decoding", ""),
                r.get("prefix_caching", ""),
                r.get("turns", 1),
            )
            if key not in seen:
                seen[key] = r

        # Header row
        _hdr_base = (
            "font-weight:600;color:#6b7280;font-size:0.88rem;"
            "border-bottom:2px solid #e5e7eb;"
            "display:flex;align-items:flex-end;min-height:2.8rem;padding-bottom:0.4rem"
        )
        hdr = st.columns(_hm_widths)
        hdr[0].markdown(
            f'<div style="{_hdr_base}">Model</div>',
            unsafe_allow_html=True,
        )
        hdr[1].markdown(
            f'<div style="{_hdr_base}">Profile</div>',
            unsafe_allow_html=True,
        )
        for j, (_, _, label) in enumerate(heatmap_cols):
            hdr[j + 2].markdown(
                f'<div style="{_hdr_base};justify-content:center;text-align:center">{label}</div>',
                unsafe_allow_html=True,
            )
        hdr[-1].markdown(
            f'<div style="{_hdr_base}">&nbsp;</div>',
            unsafe_allow_html=True,
        )

        # Data rows
        _n_rows = len(seen)
        _prev_model_name = None
        _prev_profile = None
        for i, (
            (_model_key, tp, profile, cisl_osl, _dset, _sdec, _pc, _turns),
            r,
        ) in enumerate(seen.items()):
            sname = r["short_name"]
            profile_short = _display_profile(profile, cisl_osl)
            _new_group = (_hm_sort_label == "Model" and sname != _prev_model_name) or (
                _hm_sort_label == "Profile" and profile_short != _prev_profile
            )
            _divider = "2px solid #111827" if _new_group else "1px solid #e5e7eb"
            if i > 0:
                st.markdown(
                    f'<hr style="margin:0;border:none;border-top:{_divider}">',
                    unsafe_allow_html=True,
                )
            _prev_model_name = sname
            _prev_profile = profile_short
            row_cols = st.columns(_hm_widths)
            row_cols[0].markdown(
                f'<div style="font-weight:600;color:#1a1f36;font-size:0.88rem;'
                f'padding:0.45rem 0">'
                f"{sname} (TP{tp})</div>",
                unsafe_allow_html=True,
            )
            row_cols[1].markdown(
                f'<div style="color:#4b5563;font-size:0.85rem;padding:0.45rem 0">'
                f"{profile_short}</div>",
                unsafe_allow_html=True,
            )
            for j, (mname, hib, _) in enumerate(heatmap_cols):
                if mname == "TTFT P95":
                    ttft = r["ttft_heatmap"]
                    cell = _hm_cell(
                        ttft["pct"],
                        hib,
                        ttft["status"] == "similar",
                        tooltip=ttft["detail"],
                        review=ttft["status"] == "review",
                    )
                else:
                    pct = r.get(f"{mname}_pct")
                    p50_pct = r.get("ITL P50_pct") if mname == "ITL P95" else None
                    tooltip = None
                    if pct is not None and p50_pct is not None:
                        tooltip = f"ITL P95: {pct:+.1f}% · ITL P50: {p50_pct:+.1f}%"
                    cell = _hm_cell(
                        pct,
                        hib,
                        r.get(f"{mname}_similar"),
                        marker=p50_regressed(p50_pct),
                        tooltip=tooltip,
                    )
                row_cols[j + 2].markdown(
                    f'<div style="text-align:center">{cell}</div>',
                    unsafe_allow_html=True,
                )
            with row_cols[-1]:
                if st.button(
                    "📊",
                    key=f"hm_cmp_{accel}_{i}",
                    help=f"Compare {sname} (TP{tp}) {profile_short}",
                ):
                    _show_hm_compare_dialog(
                        r["model"],
                        tp,
                        accel,
                        profile,
                        cisl_osl,
                        _dset,
                        _sdec,
                        _pc,
                        _turns,
                    )

    st.markdown("---")

    # ── New in This Release ─────────────────────────────────────────
    if is_vllm_pair:
        return
    st.markdown("### New in This Release")
    items = ""
    for entry in data["new_models"]:
        name = _short_model_name(entry["model"])
        config_parts = [
            f"{ver} · {_accel_display(accel)} · {_display_profile(prof, cisl)}"
            for ver, accel, prof, cisl, _dset, _sdec, _pc, _turns in entry["configs"]
        ]
        config_str = (
            f' <span style="opacity:0.7">({", ".join(config_parts)})</span>'
            if config_parts
            else ""
        )
        items += f'<div class="new-release-item">• {name}{config_str}</div>'
    for a in data["new_accels"]:
        items += f'<div class="new-release-item">• Accelerator: <b>{_accel_display(a)}</b></div>'
    if not items:
        items = '<div class="new-release-item">No new models or accelerators.</div>'
    st.markdown(
        f"""<div class="new-release-callout">
            <div class="new-release-callout-title">Added since {ov_previous}</div>
            {items}
        </div>""",
        unsafe_allow_html=True,
    )


@st.fragment
def render_dataset_representation_section(selected_profile, use_expander=True):
    """Render the Dataset Representation section (visible only for Custom ISL/OSL).

    Shows token length distribution histograms for real benchmark datasets
    when the user has selected a 'Custom' ISL/OSL profile.

    Args:
        selected_profile: The currently selected ISL/OSL profile string.
        use_expander: Whether to wrap content in a collapsible expander.
    """
    if selected_profile != "Custom ISL/OSL":
        return

    if use_expander:
        ctx = st.expander("📈 Dataset Representation", expanded=False)
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        if not use_expander:
            st.subheader("📈 Dataset Representation")
        st.markdown(
            "View token length distribution statistics for the evaluation dataset "
            "used with custom ISL/OSL configurations. These histograms show the "
            "distribution of input (prompt) and output (completion) token lengths "
            "in the dataset."
        )

        available_datasets = [
            "DeepSeek-R1",
            "GPT-OSS Perf Eval",
            "ShareGPT Vicuna",
            "SWE-Bench Lite",
        ]
        selected_dataset = st.selectbox(
            "Select Dataset",
            available_datasets,
            key="rhaiis_dataset_selector",
        )

        if selected_dataset:
            with st.spinner(f"Loading dataset: {selected_dataset}..."):
                dataset = load_rhaiis_dataset(selected_dataset)

            if dataset is None:
                st.info(
                    f"Dataset not available for **{selected_dataset}**.\n\n"
                    "Please ensure the summary CSV files have been generated. "
                    "Run `python datasets/generate_summaries.py` from the project root."
                )
            else:
                has_output = "output_length" in dataset.columns
                sample_info = f"{len(dataset):,} samples"
                if has_output:
                    sample_info += " (input + output token lengths)"
                else:
                    sample_info += " (input token lengths only)"
                st.success(f"Loaded {sample_info} from the {selected_dataset} dataset")

                if selected_dataset == "ShareGPT Vicuna":
                    st.info(
                        "Note: Statistical outliers have been removed from this dataset "
                        "using the IQR method (values beyond Q3 + 1.5 x IQR) to improve "
                        "histogram readability."
                    )

                if not has_output:
                    st.info(
                        "Output token lengths are not available for this dataset. "
                        "Only input token length distribution is shown."
                    )

                fig_input, fig_output = create_rhaiis_dataset_histograms(dataset)

                if fig_input:
                    if fig_output:
                        col1, col2 = st.columns(2)
                        with col1:
                            st.plotly_chart(
                                fig_input, use_container_width=True, theme=None
                            )
                        with col2:
                            st.plotly_chart(
                                fig_output, use_container_width=True, theme=None
                            )
                    else:
                        st.plotly_chart(fig_input, use_container_width=True, theme=None)

                    # Detailed statistics expander
                    with st.expander("Detailed Statistics", expanded=False):
                        input_col = None
                        output_col = None
                        for col in dataset.columns:
                            col_lower = col.lower()
                            if "input" in col_lower and (
                                "length" in col_lower
                                or "len" in col_lower
                                or "token" in col_lower
                            ):
                                input_col = col
                            elif "output" in col_lower and (
                                "length" in col_lower
                                or "len" in col_lower
                                or "token" in col_lower
                            ):
                                output_col = col

                        if input_col and output_col:
                            input_stats = dataset[input_col].describe()
                            output_stats = dataset[output_col].describe()
                            col1, col2 = st.columns(2)
                            with col1:
                                st.markdown("**Input Token Statistics:**")
                                st.dataframe(
                                    input_stats.to_frame(name="Input Tokens"),
                                    use_container_width=True,
                                )
                            with col2:
                                st.markdown("**Output Token Statistics:**")
                                st.dataframe(
                                    output_stats.to_frame(name="Output Tokens"),
                                    use_container_width=True,
                                )
                        elif input_col:
                            input_stats = dataset[input_col].describe()
                            st.markdown("**Input Token Statistics:**")
                            st.dataframe(
                                input_stats.to_frame(name="Input Tokens"),
                                use_container_width=True,
                            )
                else:
                    st.error("Could not generate histograms from the dataset.")


def _bulleted_hover_lines(lines):
    """Indent and bullet individual values in Plotly hover labels."""
    return "<br>".join(
        f"\u00a0\u00a0• {html.escape(line)}" for line in lines if line.strip()
    )


def _performance_plot_chart_key(plot_df, trace_column, x_column, y_column):
    """Reset point selections when the plotted data or axes change."""
    chart_columns = plot_df[[trace_column, x_column, y_column]].astype(str)
    row_hashes = pd.util.hash_pandas_object(chart_columns, index=False)
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"{x_column}|{y_column}".encode())
    digest.update(row_hashes.values.tobytes())
    return f"performance_plots_chart_{digest.hexdigest()[:12]}"


def _add_performance_plot_hint(fig):
    """Show the plot interaction hint above the chart's data area."""
    fig.add_annotation(
        text="💡 Click a line or point to reveal the detailed table below",
        xref="paper",
        yref="paper",
        x=1,
        y=1,
        xanchor="right",
        yanchor="bottom",
        showarrow=False,
        align="right",
        bgcolor="rgba(239, 246, 255, 0.96)",
        bordercolor="#93C5FD",
        borderwidth=1,
        borderpad=6,
        font={"size": 12, "color": "#1E3A5F"},
    )


def _merge_performance_plot_line_selection(selected_curves, points, trace_count):
    """Add clicked or area-selected lines to the current comparison."""
    new_curves = {
        point["curve_number"]
        for point in points
        if isinstance(point.get("curve_number"), int)
        and 0 <= point["curve_number"] < trace_count
    }
    return sorted(set(selected_curves) | new_curves)


def _render_performance_plot_data(
    plot_df,
    fig,
    trace_column,
    x_column,
    y_column,
    selection_key,
    label_formatter=None,
):
    """Show the source rows for selected plot lines, using their actual colors."""
    st.subheader("📄 Filtered Data for Plot Lines")
    st.caption(
        "Click points or select an area on the plot to add lines to the comparison. "
        "You can also choose lines below; the table shows all plotted rows for each line."
    )
    selected_curves = st.multiselect(
        "Plot lines to compare",
        options=range(len(fig.data)),
        format_func=lambda curve_number: (
            f"{curve_number + 1}. {fig.data[curve_number].name}"
        ),
        key=selection_key,
    )
    selected_curves = sorted(selected_curves)

    def _clear_comparison():
        st.session_state[selection_key] = []
        reset_key = f"{selection_key}_reset"
        st.session_state[reset_key] = st.session_state.get(reset_key, 0) + 1

    st.button(
        "Clear comparison",
        key=f"{selection_key}_clear",
        on_click=_clear_comparison,
    )
    if not selected_curves:
        return

    def _hex_color(value):
        if isinstance(value, str) and len(value) == 7 and value.startswith("#"):
            try:
                int(value[1:], 16)
                return value.upper()
            except ValueError:
                pass
        if isinstance(value, str) and value.startswith("rgb(") and value.endswith(")"):
            try:
                rgb = [int(part.strip()) for part in value[4:-1].split(",")]
                if len(rgb) == 3 and all(0 <= component <= 255 for component in rgb):
                    return "#{:02X}{:02X}{:02X}".format(*rgb)
            except ValueError:
                pass
        return "#636EFA"

    trace_info = {}
    for curve_number in selected_curves:
        trace = fig.data[curve_number]
        trace_key = trace.meta if isinstance(trace.meta, str) else trace.name
        line_color = trace.line.color
        if line_color is None:
            line_color = trace.marker.color
        trace_info[trace_key] = {
            "order": curve_number,
            "color": _hex_color(line_color),
            "dash": trace.line.dash or "solid",
            "name": trace.name,
        }

    selected_rows = plot_df[plot_df[trace_column].isin(trace_info)].copy()
    valid_axes = (
        pd.to_numeric(selected_rows[x_column], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .notna()
        & pd.to_numeric(selected_rows[y_column], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .notna()
    )
    selected_rows = selected_rows[valid_axes].copy()
    if selected_rows.empty:
        st.info("The selected line has no plottable rows for these axes.")
        return
    selected_rows["_plot_order"] = selected_rows[trace_column].map(
        lambda key: trace_info[key]["order"]
    )
    selected_rows = selected_rows.sort_values(
        ["_plot_order", x_column], kind="stable"
    ).reset_index(drop=True)
    row_colors = (
        selected_rows[trace_column].map(lambda key: trace_info[key]["color"]).tolist()
    )
    line_labels = selected_rows[trace_column].map(
        lambda key: "•••" if "dot" in trace_info[key]["dash"] else "━━"
    )

    display_rows = selected_rows.drop(
        columns=[
            "_plot_order",
            "model_short",
            "run_identifier",
            "trace_label",
            "legend_label",
            "line_style",
            "line_opacity",
            "marker_symbol",
            "runtime_config_key",
            "runtime_variant_count",
            "run_rank",
            "display_label",
            "runtime_args_preview",
            "env_vars_preview",
            "_plot_label",
            "custom_isl_osl",
            "multiturn_isl_osl",
        ],
        errors="ignore",
    )
    if label_formatter is not None and "label" in display_rows:
        display_rows["label"] = display_rows["label"].map(label_formatter)
    display_rows = add_observability_links(
        display_rows, MLFLOW_BASE_URL, MLFLOW_WORKSPACE
    )
    display_rows = display_rows.drop(
        columns=["mlflow_run_id", "mlflow_experiment_id"], errors="ignore"
    )
    integer_columns = (
        "prompt toks",
        "output toks",
        "TP",
        "DP",
        "intended concurrency",
        "successful_requests",
        "errored_requests",
        "turns",
        "prefix_tokens",
        "prefix_count",
        "turn_index",
        "guidellm_start_time_ms",
        "guidellm_end_time_ms",
    )
    integer_display_columns = []
    for column in integer_columns:
        if column not in display_rows:
            continue
        source = display_rows[column]
        numeric = pd.to_numeric(source, errors="coerce")
        populated = source.notna() & source.astype(str).str.strip().ne("")
        non_null = numeric.dropna()
        if (
            numeric[populated].notna().all()
            and np.isfinite(non_null.to_numpy(dtype=float)).all()
            and non_null.mod(1).eq(0).all()
        ):
            try:
                display_rows[column] = numeric.astype("Int64")
            except (TypeError, ValueError, OverflowError):
                continue
            integer_display_columns.append(column)
    if "guidellm_start_time_ms" in display_rows:
        from datetime import datetime

        def _run_date(timestamp):
            try:
                return datetime.fromtimestamp(float(timestamp) / 1000).strftime(
                    "%Y-%m-%d"
                )
            except (TypeError, ValueError, OverflowError, OSError):
                return None

        display_rows["Run Date"] = display_rows["guidellm_start_time_ms"].map(_run_date)
    display_rows.insert(0, "Row #", range(1, len(display_rows) + 1))
    display_rows.insert(0, "Plot line", line_labels.to_list())

    columns = display_rows.columns.tolist()
    if "label" in columns and "version" in columns:
        columns.remove("label")
        columns.insert(columns.index("version") + 1, "label")
    details_after_tp = [
        column
        for column in ("uuid", "grafana_metrics_link", "mlflow_link")
        if column in columns
    ]
    for column in details_after_tp:
        columns.remove(column)
    details_index = columns.index("TP") + 1 if "TP" in columns else len(columns)
    columns[details_index:details_index] = details_after_tp
    if "Run Date" in columns:
        columns.remove("Run Date")
        columns.append("Run Date")
    display_rows = display_rows[columns]

    def _shade_row(row):
        color = row_colors[row.name]
        rgb = [int(color[index : index + 2], 16) for index in (1, 3, 5)]
        background = f"background-color: rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, 0.10)"
        return [background] * len(row)

    def _style_line(row):
        color = row_colors[row.name]
        red, green, blue = (int(color[index : index + 2], 16) for index in (1, 3, 5))
        foreground = (
            "#111827" if 0.299 * red + 0.587 * green + 0.114 * blue > 150 else "#FFFFFF"
        )
        return [f"background-color: {color}; color: {foreground}; font-weight: 700"]

    column_config = {
        "Plot line": st.column_config.TextColumn(
            "Plot line",
            help="Matches the color and line style in the chart",
            pinned=True,
        ),
        "Row #": st.column_config.NumberColumn("Row #", format="%d", pinned=True),
        "run": st.column_config.TextColumn("run", pinned=True),
        "version": st.column_config.TextColumn("version", pinned=True),
        "intended concurrency": st.column_config.NumberColumn(
            "Concurrency", width=110, pinned=True
        ),
        "grafana_metrics_link": st.column_config.LinkColumn(
            "Grafana Metrics", display_text="View Metrics 📊"
        ),
        "mlflow_link": st.column_config.LinkColumn(
            "MLflow", display_text="View Run 🧪"
        ),
    }
    if "label" in display_rows:
        column_config["label"] = st.column_config.TextColumn("label", pinned=True)
    for column in integer_display_columns:
        column_config[column] = st.column_config.NumberColumn(
            "Concurrency" if column == "intended concurrency" else column,
            format="%d",
            width=110 if column == "intended concurrency" else None,
            pinned=column == "intended concurrency",
        )

    legend_lines = []
    for info in trace_info.values():
        marker = "•••" if "dot" in info["dash"] else "━━"
        legend_lines.append(
            f'<span style="color: {info["color"]}; font-weight: 700">{marker}</span> '
            + html.escape(str(info["name"]))
        )
    st.caption(
        f"Showing {len(display_rows)} rows from {len(trace_info)} selected line(s)."
    )
    st.markdown("<br>".join(legend_lines), unsafe_allow_html=True)
    styled_rows = display_rows.style.apply(_shade_row, axis=1).apply(
        _style_line, axis=1, subset=["Plot line"]
    )
    st.dataframe(
        styled_rows,
        width="stretch",
        hide_index=True,
        column_config=column_config,
        row_height=38,
    )


@st.fragment
def render_performance_plots_section(filtered_df, per_turn_df=None, use_expander=True):
    """📊 Performance Plots Section - Complete functionality from original."""
    if use_expander:
        if "performance_plots_expanded" not in st.session_state:
            st.session_state.performance_plots_expanded = False
        ctx = st.expander(
            "📊 Performance Plots", expanded=st.session_state.performance_plots_expanded
        )
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        if not use_expander:
            st.subheader("📊 Performance Plots")
        st.markdown(
            "💡 **Tip:** Click on the full screen view (⛶) of any graph to get a detailed view."
        )

        filtered_df = filtered_df.copy()
        if "label" not in filtered_df.columns:
            filtered_df["label"] = DEFAULT_LABEL
        for _column in ("profile", "uuid", "runtime_args"):
            if _column not in filtered_df.columns:
                filtered_df[_column] = ""
        for _column in (
            "spec_decoding",
            "prefix_caching",
            "prefix_tokens",
            "prefix_count",
        ):
            if _column not in filtered_df.columns:
                filtered_df[_column] = ""
        if "turns" not in filtered_df.columns:
            filtered_df["turns"] = 1

        filtered_df["model_short"] = filtered_df["model"].apply(
            lambda x: x.split("/")[-1] if pd.notna(x) else "Unknown"
        )
        filtered_df["run_identifier"] = (
            filtered_df["accelerator"]
            + " | "
            + filtered_df["model"]
            + " | "
            + filtered_df["profile"]
            + " | "
            + filtered_df["version"]
            + " | "
            + filtered_df["label"]
            + " | TP="
            + filtered_df["TP"].apply(lambda x: str(int(x)) if pd.notna(x) else "N/A")
        )
        _has_dp_data = "DP" in filtered_df.columns and filtered_df["DP"].notna().any()
        if _has_dp_data:
            dp_suffix = filtered_df["DP"].apply(
                lambda x: f" | DP={int(x)}" if pd.notna(x) else ""
            )
            filtered_df["run_identifier"] += dp_suffix

        _legend_options = {
            "include_accelerator": True,
            "include_model": True,
            "include_profile": False,
            "include_label": True,
            "include_tp": True,
            "include_dp": _has_dp_data,
        }
        filtered_df = add_trace_metadata(filtered_df, legend_options=_legend_options)
        _sort_cols = ["model_short", "accelerator", "version", "label", "TP"]
        if _has_dp_data:
            _sort_cols.append("DP")
        _sort_cols.append("trace_label")
        filtered_df_sorted = filtered_df.sort_values(_sort_cols).copy()

        # Build per-turn plot df with run_identifier (same suffixes as filtered_df)
        per_turn_plot_df = pd.DataFrame()
        if per_turn_df is not None and not per_turn_df.empty:
            per_turn_plot_df = per_turn_df.copy()
            for _column, _default in (
                ("profile", ""),
                ("label", DEFAULT_LABEL),
                ("uuid", ""),
                ("runtime_args", ""),
            ):
                if _column not in per_turn_plot_df.columns:
                    per_turn_plot_df[_column] = _default
            per_turn_plot_df["run_identifier"] = (
                per_turn_plot_df["accelerator"].fillna("?")
                + " | "
                + per_turn_plot_df["model"].fillna("?")
                + " | "
                + per_turn_plot_df["profile"].fillna("?")
                + " | "
                + per_turn_plot_df["version"].fillna("?")
                + " | "
                + per_turn_plot_df["label"].fillna(DEFAULT_LABEL).astype(str)
                + " | TP="
                + per_turn_plot_df["TP"].apply(
                    lambda x: str(int(x)) if pd.notna(x) else "N/A"
                )
            )
            if _has_dp_data and "DP" in per_turn_plot_df.columns:
                per_turn_plot_df["run_identifier"] += per_turn_plot_df["DP"].apply(
                    lambda x: f" | DP={int(x)}" if pd.notna(x) else ""
                )

        col1, col2, col3 = st.columns(3)
        with col1:
            x_axis_options = {
                "Concurrency": "intended concurrency",
                "Throughput (Output Tok/s)": "output_tok/sec",
            }
            if not per_turn_plot_df.empty:
                x_axis_options["Turn (Multi-turn)"] = "turn_index"
            x_axis_label = st.selectbox(
                "Select X-Axis",
                options=list(x_axis_options.keys()),
                key="perf_plots_x_axis",
                on_change=keep_expander_open,
                args=("performance_plots_expanded",),
            )
            x_axis = x_axis_options[x_axis_label]

        with col2:
            y_axis_options = {
                "Throughput (Output tokens/second generated)": "output_tok/sec",
                "Efficiency (Output tokens/sec per TP unit)": "efficiency_ratio",
                "Inter-Token Latency P95 (Time between tokens)": "itl_p95",
                "Inter-Token Latency Median (Time between tokens)": "itl_median",
                "Time to First Token P95 (Response start delay)": "ttft_p95_s",
                "Time to First Token Median (Response start delay)": "ttft_median_s",
                "Request Latency Median (Total request processing time)": "request_latency_median",
                "Request Latency Max (Maximum request processing time)": "request_latency_max",
                "Time Per Output Token P95 (Token generation time)": "tpot_p95",
                "Time Per Output Token Median (Token generation time)": "tpot_median",
                "Total Throughput (Total tokens/second processed)": "total_tok/sec",
                "Request Count (Successful completions)": "successful_requests",
                "Error Rate (% Failed requests)": "error_rate",
            }
            y_axis_label = st.selectbox(
                "Select Y-Axis",
                options=list(y_axis_options.keys()),
                key="perf_plots_y_axis",
                on_change=keep_expander_open,
                args=("performance_plots_expanded",),
            )
            y_axis = y_axis_options[y_axis_label]

        max_conc = None
        if x_axis != "intended concurrency":
            st.session_state.pop("perf_plots_max_concurrency", None)
        with col3:
            if x_axis == "intended concurrency":
                concurrency_values = sorted(
                    int(x)
                    for x in filtered_df_sorted["intended concurrency"]
                    .dropna()
                    .unique()
                    .tolist()
                )
                if concurrency_values:
                    if (
                        "perf_plots_max_concurrency" in st.session_state
                        and st.session_state["perf_plots_max_concurrency"]
                        not in concurrency_values
                    ):
                        del st.session_state["perf_plots_max_concurrency"]
                    max_conc = st.selectbox(
                        "Show concurrency up to",
                        options=concurrency_values,
                        index=len(concurrency_values) - 1,
                        key="perf_plots_max_concurrency",
                        on_change=keep_expander_open,
                        args=("performance_plots_expanded",),
                    )
                    filtered_df_sorted = filtered_df_sorted[
                        filtered_df_sorted["intended concurrency"] <= max_conc
                    ]
            elif x_axis == "turn_index" and not per_turn_plot_df.empty:
                concurrency_values = sorted(
                    int(x)
                    for x in per_turn_plot_df["intended concurrency"]
                    .dropna()
                    .unique()
                    .tolist()
                )
                if concurrency_values:
                    _turn_conc_key = "perf_plots_turn_concurrency"
                    if _turn_conc_key not in st.session_state:
                        st.session_state[_turn_conc_key] = [max(concurrency_values)]
                    else:
                        # Filter stored list to only still-valid values; reset to max if all stale
                        _valid = [
                            c
                            for c in (st.session_state[_turn_conc_key] or [])
                            if c in concurrency_values
                        ]
                        st.session_state[_turn_conc_key] = _valid or [
                            max(concurrency_values)
                        ]
                    selected_concs = st.multiselect(
                        "Concurrency",
                        options=concurrency_values,
                        key=_turn_conc_key,
                        on_change=keep_expander_open,
                        args=("performance_plots_expanded",),
                    )
                    st.caption(
                        "💡 Select multiple concurrency levels to compare turn curves side by side."
                    )
                    if selected_concs:
                        per_turn_plot_df = per_turn_plot_df[
                            per_turn_plot_df["intended concurrency"].isin(
                                selected_concs
                            )
                        ]

        # Evaluate once so all branches below stay consistent
        _is_turn_view = x_axis == "turn_index" and not per_turn_plot_df.empty

        # Add units to y-axis label for certain metrics
        y_axis_display_label = y_axis_label
        if y_axis in ("ttft_p95_s", "ttft_median_s"):
            y_axis_display_label = f"{y_axis_label} (s)"
        elif y_axis in ("itl_p95", "itl_median", "tpot_p95", "tpot_median"):
            y_axis_display_label = f"{y_axis_label} (ms)"
        elif y_axis == "request_latency_median" or y_axis == "request_latency_max":
            y_axis_display_label = f"{y_axis_label} (s)"

        # Build ISL/OSL subtitle from the active data source.
        _subtitle_src = per_turn_plot_df if _is_turn_view else filtered_df_sorted
        _isl_osl_values = []
        _isl_osl_subtitle = ""
        if (
            "prompt toks" in _subtitle_src.columns
            and "output toks" in _subtitle_src.columns
        ):
            isl_osl_pairs = (
                _subtitle_src[["prompt toks", "output toks"]].dropna().drop_duplicates()
            )
            if not isl_osl_pairs.empty:
                pair_labels = []
                for _, r in isl_osl_pairs.iterrows():
                    isl, osl = int(r["prompt toks"]), int(r["output toks"])
                    if isl == 0 and osl == 0:
                        if "dataset" in _subtitle_src.columns:
                            ds_names = (
                                _subtitle_src.loc[
                                    (_subtitle_src["prompt toks"] == 0)
                                    & (_subtitle_src["output toks"] == 0),
                                    "dataset",
                                ]
                                .dropna()
                                .unique()
                                .tolist()
                            )
                            pair_labels.extend(ds_names)
                    else:
                        pair_labels.append(f"{isl}/{osl}")
                if pair_labels:
                    _isl_osl_values = sorted(set(pair_labels))

        filtered_df_sorted["display_label"] = filtered_df_sorted["label"].map(
            display_label
        )
        _has_env_vars = (
            "env_vars" in filtered_df_sorted.columns
            and filtered_df_sorted["env_vars"]
            .fillna("")
            .astype(str)
            .str.strip()
            .ne("")
            .any()
        )
        _plot_custom_data = [
            "accelerator",
            "model",
            "version",
            "uuid",
            "display_label",
            "runtime_args_preview",
        ]
        if _has_env_vars:
            _plot_custom_data.append("env_vars_preview")
        if "runtime_args" not in filtered_df_sorted.columns:
            filtered_df_sorted["runtime_args"] = ""

        def _runtime_args_preview(value):
            """Show engine arguments first and omit low-value logging flags."""
            if value is None or (isinstance(value, float) and pd.isna(value)):
                return "None configured"
            raw_value = str(value).strip()
            if not raw_value:
                return "None configured"
            if ";" in raw_value:
                arguments = [part.strip() for part in raw_value.split(";")]
            else:
                arguments = [
                    part.strip() for part in raw_value.replace(" --", ";--").split(";")
                ]
            arguments = [argument for argument in arguments if argument]

            def _arg_key(argument):
                key = argument.strip().lstrip("-")
                key = key.split(":", 1)[0].split("=", 1)[0]
                return key.split()[0].lower().replace("_", "-")

            ordered_keys = (
                ("tensor-parallel-size", "tp-size", "tp"),
                ("data-parallel-size", "dp-size", "dp"),
                ("pipeline-parallel-size", "pp-size", "pp"),
                ("max-num-batched-tokens", "max-num-tokens", "max-num-tokens"),
                ("max-num-seqs", "max-num-seq", "max-batch-size"),
                ("max-model-len", "max-seq-len", "context-length"),
                ("gpu-memory-utilization", "memory-gb"),
                (
                    "quantization",
                    "quantization-config",
                    "quantization-config.moe.activation",
                ),
                ("moe-backend", "attention-backend"),
                ("dtype", "kv-cache-dtype"),
                ("enable-prefix-caching", "no-enable-prefix-caching"),
                ("enable-chunked-prefill", "chunked-prefill-size"),
                ("speculative-model", "speculative-algorithm", "speculative-num-steps"),
            )
            priority = {
                alias: index
                for index, aliases in enumerate(ordered_keys)
                for alias in aliases
            }
            omitted = {
                "trust-remote-code",
                "uvicorn-log-level",
                "no-enable-log-requests",
                "disable-log-requests",
                "enable-log-requests",
            }
            important = []
            remaining = []
            for argument in arguments:
                key = _arg_key(argument)
                if key in omitted:
                    continue
                if key in priority:
                    important.append((priority[key], argument))
                else:
                    remaining.append(argument)
            ordered_arguments = [
                argument for _, argument in sorted(important)
            ] + remaining
            preview = _bulleted_hover_lines(ordered_arguments)
            if not preview:
                return "None configured"
            return preview if len(preview) <= 800 else preview[:797] + "..."

        def _env_vars_preview(value):
            """Format JSON environment variables as safe, readable hover text."""
            if value is None:
                return "None configured"
            if not isinstance(value, (dict, list)) and pd.isna(value):
                return "None configured"
            if isinstance(value, str):
                raw_value = value.strip()
                if not raw_value:
                    return "None configured"
                try:
                    parsed_value = json.loads(raw_value)
                except (json.JSONDecodeError, TypeError):
                    return _bulleted_hover_lines([raw_value])
            else:
                parsed_value = value

            if isinstance(parsed_value, dict):
                lines = []
                for key, env_value in parsed_value.items():
                    value_text = (
                        env_value
                        if isinstance(env_value, str)
                        else json.dumps(env_value, ensure_ascii=False)
                    )
                    lines.append(f"{key}: {value_text}")
                preview = _bulleted_hover_lines(lines)
            elif isinstance(parsed_value, list):
                preview = _bulleted_hover_lines(
                    [
                        item
                        if isinstance(item, str)
                        else json.dumps(item, ensure_ascii=False)
                        for item in parsed_value
                    ]
                )
            else:
                preview = _bulleted_hover_lines(
                    [json.dumps(parsed_value, ensure_ascii=False)]
                )
            if not preview:
                return "None configured"
            return preview if len(preview) <= 800 else preview[:797] + "..."

        filtered_df_sorted["runtime_args_preview"] = filtered_df_sorted[
            "runtime_args"
        ].map(_runtime_args_preview)
        if _has_env_vars:
            filtered_df_sorted["env_vars_preview"] = filtered_df_sorted["env_vars"].map(
                _env_vars_preview
            )

        plot_df = filtered_df_sorted
        if _is_turn_view:
            per_turn_plot_df["display_label"] = per_turn_plot_df["label"].map(
                display_label
            )
            per_turn_plot_df["runtime_args_preview"] = per_turn_plot_df[
                "runtime_args"
            ].map(_runtime_args_preview)
            if _has_env_vars:
                env_vars = per_turn_plot_df.get(
                    "env_vars", pd.Series("", index=per_turn_plot_df.index)
                )
                per_turn_plot_df["env_vars_preview"] = env_vars.map(_env_vars_preview)
            per_turn_plot_df["run_identifier"] += " | C=" + per_turn_plot_df[
                "intended concurrency"
            ].apply(lambda value: str(int(value)) if pd.notna(value) else "?")
            plot_df = add_trace_metadata(
                per_turn_plot_df, legend_options=_legend_options
            )
            plot_df["legend_label"] += " | conc=" + plot_df[
                "intended concurrency"
            ].apply(lambda value: str(int(value)) if pd.notna(value) else "?")

        def _filter_values(column, *, skip_default=False):
            values = []
            for value in filtered_df_sorted[column].dropna().unique():
                if skip_default and str(value) == DEFAULT_LABEL:
                    continue
                if (
                    isinstance(value, (float, np.floating))
                    and float(value).is_integer()
                ):
                    values.append(str(int(value)))
                else:
                    values.append(str(value))
            return ", ".join(sorted(values))

        _title_filter_parts = []
        _accelerator_value = _filter_values("accelerator")
        if _accelerator_value:
            _title_filter_parts.append(f"Accelerator: {_accelerator_value}")
        if _isl_osl_values:
            _title_filter_parts.append(f"ISL/OSL: {', '.join(_isl_osl_values)}")

        _plot_title = f"<b>{y_axis_display_label} vs {x_axis_label}</b>"
        if _title_filter_parts:
            _title_filter_text = "  ·  ".join(_title_filter_parts)
            if len(_title_filter_text) > 180:
                _title_filter_lines = []
                _title_filter_line = ""
                for _part in _title_filter_parts:
                    _candidate = (
                        f"{_title_filter_line}  ·  {_part}"
                        if _title_filter_line
                        else _part
                    )
                    if _title_filter_line and len(_candidate) > 120:
                        _title_filter_lines.append(_title_filter_line)
                        _title_filter_line = _part
                    else:
                        _title_filter_line = _candidate
                if _title_filter_line:
                    _title_filter_lines.append(_title_filter_line)
                _title_filter_text = "<br>".join(
                    html.escape(line).replace("  ·  ", "&nbsp;&nbsp;·&nbsp;&nbsp;")
                    for line in _title_filter_lines
                )
            else:
                _title_filter_text = html.escape(_title_filter_text).replace(
                    "  ·  ", "&nbsp;&nbsp;·&nbsp;&nbsp;"
                )
            _plot_title += (
                "<br><span style='font-size:14px;line-height:1.5'>"
                + _title_filter_text
                + "</span>"
            )

        plot_x = "turn_index" if _is_turn_view else x_axis
        plot_x_label = "Turn" if _is_turn_view else x_axis_label
        if x_axis == "turn_index" and per_turn_plot_df.empty:
            st.info("No per-turn data available for the current filter selection.")
            plot_df = filtered_df_sorted.iloc[0:0].copy()
            fig = None
        else:
            if _is_turn_view:
                plot_df = (
                    plot_df.dropna(subset=[y_axis])
                    if y_axis in plot_df.columns
                    else plot_df.iloc[0:0].copy()
                )
            if plot_df.empty:
                st.info(f"No data available for '{y_axis_label}' with these filters.")
                fig = None
            else:
                fig = px.line(
                    plot_df.sort_values(by=plot_x),
                    x=plot_x,
                    y=y_axis,
                    color="trace_label",
                    custom_data=_plot_custom_data,
                    markers=True,
                    title=_plot_title,
                    labels={
                        plot_x: plot_x_label,
                        y_axis: y_axis_display_label,
                        "trace_label": "Run",
                    },
                    template="plotly_white_light",
                    category_orders={
                        "trace_label": plot_df["trace_label"].unique().tolist()
                    },
                )
                if _is_turn_view:
                    fig.update_xaxes(
                        tickmode="array",
                        tickvals=sorted(plot_df["turn_index"].dropna().unique()),
                    )

        default_color_map = deterministic_color_map(plot_df["run_identifier"])
        default_shape_map = (
            plot_df.drop_duplicates("trace_label")
            .set_index("trace_label")["marker_symbol"]
            .to_dict()
        )
        customizable_series = sorted(
            plot_df.loc[plot_df["line_style"].eq("dot"), "run_identifier"].unique()
        )
        customizable_traces = sorted(
            plot_df.loc[plot_df["line_style"].eq("dot"), "trace_label"].unique()
        )
        duplicate_run_labels = {
            key: plot_df.loc[plot_df["trace_label"] == key, "legend_label"].iloc[0]
            for key in customizable_traces
        }
        saved_colors = {
            key: value
            for key, value in st.session_state.get(
                "performance_custom_colors", {}
            ).items()
            if is_valid_hex_color(value)
        }
        custom_colors = saved_colors.copy()
        for _trace_key in customizable_traces:
            _series_key = plot_df.loc[
                plot_df["trace_label"] == _trace_key,
                "run_identifier",
            ].iloc[0]
            if _series_key not in custom_colors and _trace_key in saved_colors:
                custom_colors[_series_key] = saved_colors[_trace_key]
        custom_shapes = {
            key: value
            for key, value in st.session_state.get(
                "performance_custom_shapes", {}
            ).items()
            if value in MARKER_SYMBOLS
        }
        st.session_state["performance_custom_colors"] = custom_colors
        st.session_state["performance_custom_shapes"] = custom_shapes
        shape_labels = {
            "circle": "Circle",
            "triangle-up": "Triangle",
            "square": "Square",
            "diamond": "Diamond",
            "x": "X",
            "triangle-down": "Triangle down",
            "star": "Star",
            "hexagon": "Hexagon",
        }
        shape_map = default_shape_map.copy()
        for _series_key in customizable_series:
            _color_key = (
                "performance_color_"
                + hashlib.sha1(_series_key.encode(), usedforsecurity=False).hexdigest()[
                    :12
                ]
            )
            _selected_color = st.session_state.get(_color_key)
            if _selected_color:
                default_color = default_color_map[_series_key]
                if _selected_color == default_color:
                    custom_colors.pop(_series_key, None)
                else:
                    custom_colors[_series_key] = _selected_color
        for _trace_key in customizable_traces:
            _default_shape = default_shape_map[_trace_key]
            _shape_key = (
                "performance_shape_"
                + hashlib.sha1(_trace_key.encode(), usedforsecurity=False).hexdigest()[
                    :12
                ]
            )
            _selected_shape = st.session_state.get(_shape_key)
            if _selected_shape in MARKER_SYMBOLS:
                if _selected_shape == _default_shape:
                    custom_shapes.pop(_trace_key, None)
                else:
                    custom_shapes[_trace_key] = _selected_shape
        shape_map.update(
            {
                key: value
                for key, value in custom_shapes.items()
                if key in default_shape_map
            }
        )
        _sync_performance_plot_query_params(
            x_axis_label,
            y_axis_label,
            max_conc,
            custom_colors,
            custom_shapes,
        )
        if fig is not None:
            for trace in fig.data:
                trace_key = trace.name
                trace.meta = trace_key
                trace_rows = plot_df[plot_df["trace_label"] == trace_key]
                if trace_rows.empty:
                    continue
                first_row = trace_rows.iloc[0]
                trace_color = (
                    custom_colors.get(first_row["run_identifier"])
                    if first_row["line_style"] == "dot"
                    else None
                ) or default_color_map[first_row["run_identifier"]]
                trace.line.color = trace_color
                trace.line.dash = first_row["line_style"]
                trace.line.width = 2
                trace.marker.size = 10
                trace.marker.symbol = shape_map.get(
                    trace_key, first_row["marker_symbol"]
                )
                trace.marker.color = trace_color
                trace.marker.line = {"width": 1, "color": "white"}
                trace.opacity = float(first_row["line_opacity"])
                trace.legendgroup = first_row["run_identifier"]
                trace.name = first_row["legend_label"]
                hovertemplate = (
                    f"{plot_x_label}: %{{x}}<br>"
                    f"{y_axis_display_label}: %{{y}}<br>"
                    "Accelerator: %{customdata[0]}<br>"
                    "Model: %{customdata[1]}<br>"
                    "Version: %{customdata[2]}<br>"
                    "Label: %{customdata[4]}<br>"
                    "UUID: %{customdata[3]}<br>"
                    "Runtime Args:<br>%{customdata[5]}"
                )
                if _has_env_vars:
                    hovertemplate += "<br>Environment Variables:<br>%{customdata[6]}"
                trace.hovertemplate = hovertemplate + "<extra></extra>"

        _legend_parts = "Accelerator | Model | Version | TP"
        if _has_dp_data:
            _legend_parts += " | DP"
        if (plot_df["turns"] > 1).any():
            _legend_parts += " | Turns/PrefixTokens/PrefixCount"
        if _is_turn_view:
            _legend_parts += " | Concurrency"
        if fig is not None:
            fig.update_layout(
                hovermode="closest",
                legend_title_text=f"Run Details ({_legend_parts})",
                legend={
                    "font": {"size": 14},
                    "itemwidth": 42,
                    "groupclick": "toggleitem",
                },
                title={
                    "font": {"size": 18},
                    "x": 0.02,
                    "xanchor": "left",
                    "y": 0.94,
                    "yanchor": "top",
                },
                height=560,
                margin={"l": 80, "r": 250, "t": 130, "b": 60},
            )
            base_chart_key = _performance_plot_chart_key(
                plot_df, "trace_label", plot_x, y_axis
            )
            selection_key = f"{base_chart_key}_compare_lines"
            if not st.session_state.get(selection_key):
                _add_performance_plot_hint(fig)
            reset_count = st.session_state.get(f"{selection_key}_reset", 0)
            chart_key = f"{base_chart_key}_{reset_count}"

            def _on_plot_selection():
                st.session_state[selection_key] = (
                    _merge_performance_plot_line_selection(
                        st.session_state.get(selection_key, []),
                        st.session_state[chart_key]["selection"]["points"],
                        len(fig.data),
                    )
                )

            st.plotly_chart(
                fig,
                use_container_width=True,
                theme=None,
                key=chart_key,
                on_select=_on_plot_selection,
                selection_mode=("points", "box", "lasso"),
            )
        st.caption(
            "Dotted runs with the same color have identical runtime args and differ only by UUID. Different shapes indicate different runtime args. Hover a point for its label, UUID, and important runtime args."
        )
        if fig is not None:
            _render_performance_plot_data(
                plot_df,
                fig,
                "trace_label",
                plot_x,
                y_axis,
                selection_key,
                label_formatter=display_label,
            )

        with st.expander("🎨 Customize", expanded=False, width=725):
            if not customizable_traces:
                st.caption(
                    "Color and shape customization is available for repeated runs only."
                )
            else:
                series_labels = {
                    key: plot_df.loc[
                        plot_df["run_identifier"] == key,
                        "legend_label",
                    ]
                    .iloc[0]
                    .split(" | run ", 1)[0]
                    for key in customizable_series
                }
                st.session_state["performance_appearance_series"] = (
                    sync_selected_option(
                        st.session_state.get("performance_appearance_series"),
                        customizable_series,
                    )
                )
                selected_series = st.selectbox(
                    "Repeated configuration",
                    customizable_series,
                    format_func=lambda key: series_labels[key],
                    key="performance_appearance_series",
                    help="Select the repeated version/label configuration whose dotted runs share a color.",
                )
                color_key = (
                    "performance_color_"
                    + hashlib.sha1(
                        selected_series.encode(), usedforsecurity=False
                    ).hexdigest()[:12]
                )
                default_color = default_color_map[selected_series]
                if color_key not in st.session_state:
                    st.session_state[color_key] = custom_colors.get(
                        selected_series, default_color
                    )
                selected_color = st.color_picker("Color", key=color_key)
                if selected_color == default_color:
                    custom_colors.pop(selected_series, None)
                else:
                    custom_colors[selected_series] = selected_color

                trace_labels = {
                    key: duplicate_run_labels[key] for key in customizable_traces
                }
                st.session_state["performance_appearance_run"] = sync_selected_option(
                    st.session_state.get("performance_appearance_run"),
                    customizable_traces,
                )
                selected_trace = st.selectbox(
                    "Repeated run",
                    customizable_traces,
                    format_func=lambda key: trace_labels[key],
                    key="performance_appearance_run",
                    help="Select the individual dotted run whose marker shape you want to change.",
                )

                shape_key = (
                    "performance_shape_"
                    + hashlib.sha1(
                        selected_trace.encode(), usedforsecurity=False
                    ).hexdigest()[:12]
                )
                default_shape = default_shape_map.get(selected_trace, "circle")
                if (
                    shape_key not in st.session_state
                    or st.session_state[shape_key] not in MARKER_SYMBOLS
                ):
                    st.session_state[shape_key] = custom_shapes.get(
                        selected_trace, default_shape
                    )
                selected_shape = st.selectbox(
                    "Point shape",
                    MARKER_SYMBOLS,
                    format_func=lambda symbol: shape_labels[symbol],
                    key=shape_key,
                )
                if selected_shape == default_shape:
                    custom_shapes.pop(selected_trace, None)
                else:
                    custom_shapes[selected_trace] = selected_shape
                _selected_trace_row = plot_df[
                    plot_df["trace_label"] == selected_trace
                ].iloc[0]
                _selected_trace_args = _selected_trace_row.get(
                    "runtime_args_preview", ""
                )
                st.markdown(
                    "**Selected repeated run**  "
                    + html.escape(str(_selected_trace_row["legend_label"]))
                    + "<br>**UUID:** "
                    + html.escape(str(_selected_trace_row["uuid"]))
                    + (
                        "<br>**Runtime args:**<br>" + _selected_trace_args
                        if _selected_trace_args
                        else ""
                    ),
                    unsafe_allow_html=True,
                )
                _sync_performance_plot_query_params(
                    x_axis_label,
                    y_axis_label,
                    max_conc,
                    custom_colors,
                    custom_shapes,
                )

        # Push all perf-plots URL params directly — fragment reruns don't trigger
        # the parent encode_filters_to_url / from_dict, so widgets changed inside
        # the fragment would otherwise leave the URL stale.
        # Suppress only Streamlit API errors (e.g. no session context outside a run);
        # let TypeError/AttributeError from bad values surface for debugging.
        try:
            st.query_params["pp_x"] = x_axis_label
            st.query_params["pp_y"] = y_axis_label
            if x_axis == "intended concurrency":
                conc_val = st.session_state.get("perf_plots_max_concurrency")
                if conc_val is not None:
                    st.query_params["pp_conc"] = str(int(conc_val))
            elif x_axis == "turn_index":
                turn_conc = st.session_state.get("perf_plots_turn_concurrency")
                if turn_conc:
                    st.query_params["pp_turn_conc"] = ",".join(
                        str(int(c)) for c in turn_conc
                    )
        except Exception:  # noqa: BLE001  # nosec B110
            pass  # Outside Streamlit session context — no-op


def _latest_pareto_points(results):
    """Select one benchmark sweep per Pareto trace and one point per concurrency."""
    if not results:
        return results

    points = pd.DataFrame(results)
    points["run_start"] = pd.to_numeric(points["run_start"], errors="coerce")
    points["run_id"] = (
        points["run_id"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .fillna(points["run_start"].astype("string"))
        .fillna("")
    )

    legend_columns = ["model", "version", "hw", "parallelism_label", "isl_osl"]
    selected = []
    for _, trace in points.groupby(legend_columns, sort=False, dropna=False):
        if trace["run_id"].nunique() == 1 and trace["conc"].is_unique:
            selected.extend(trace.index)
            continue

        runs = trace.groupby("run_id", sort=False)
        # Some imports assign a separate ID to each concurrency measurement.
        # Keep those curves intact by selecting the latest point at each level.
        if runs["conc"].nunique().gt(1).any():
            run_starts = runs["run_start"].min()
            latest_run = run_starts.sort_values(ascending=False, kind="stable").index[0]
            trace = runs.get_group(latest_run)

        latest_points = trace.sort_values("run_start", ascending=False, kind="stable")
        selected.extend(latest_points.drop_duplicates("conc").index)

    return (
        points.loc[sorted(selected)]
        .drop(columns=["run_id", "run_start"])
        .to_dict("records")
    )


def load_pareto_data(csv_file_path, preloaded_df=None):
    """Load benchmark results from CSV file or S3 for Pareto analysis.

    If a preloaded DataFrame is provided, uses it directly (avoiding a
    duplicate S3/disk read).  Otherwise, falls back to S3 or local file.

    Args:
        csv_file_path: Path to the CSV file to load (used as fallback).
        preloaded_df: Optional pre-loaded DataFrame to reuse.

    Returns:
        List of result dictionaries for the latest Pareto curves.
    """
    try:
        if preloaded_df is not None:
            df = preloaded_df.copy()
        elif S3_BUCKET:
            try:
                df = read_csv_from_s3(S3_BUCKET, S3_KEY, S3_REGION)
                logger.info(f"Pareto data loaded from S3: s3://{S3_BUCKET}/{S3_KEY}")
            except Exception as s3_error:
                logger.warning(
                    f"S3 load failed ({s3_error}), falling back to local file"
                )
                df = pd.read_csv(csv_file_path)
        else:
            df = pd.read_csv(csv_file_path)

        if "version" in df:
            df["version"] = _source_version_series(df).fillna("")

        for col in ("accelerator", "model"):
            if col in df and pd.api.types.is_string_dtype(df[col].dtype):
                df[col] = df[col].str.strip()

        results = []

        for _, row in df.iterrows():
            # Map accelerator to hardware label
            hw = row.get("accelerator", "")
            hw = hw.upper() if pd.notna(hw) else ""

            # Calculate throughput per GPU using total GPU count (TP * DP)
            raw_tp = row.get("TP", 1)
            tp = int(raw_tp) if pd.notna(raw_tp) else 0

            raw_dp = row.get("DP", 1)
            dp = int(raw_dp) if pd.notna(raw_dp) else 1

            total_gpus = max(tp, 1) * max(dp, 1)

            total_throughput = row.get("total_tok/sec", 0)
            tput_per_gpu = total_throughput / total_gpus if total_gpus > 0 else 0

            output_throughput = row.get("output_tok/sec", 0)
            output_tput_per_gpu = (
                output_throughput / total_gpus if total_gpus > 0 else 0
            )

            input_throughput = total_throughput - output_throughput
            input_tput_per_gpu = input_throughput / total_gpus if total_gpus > 0 else 0

            # Calculate interactivity from tpot_median (tokens per output token)
            # tpot is in milliseconds, interactivity is tok/s/user
            tpot_median = row.get("tpot_median", None)
            median_intvty = 0
            if pd.notna(tpot_median) and tpot_median > 0:
                # Convert ms to seconds and take reciprocal: 1000 / tpot_ms = tok/s/user
                median_intvty = 1000.0 / tpot_median

            version = str(row.get("version", ""))
            str(row.get("model", ""))

            # Get TTFT (Time to First Token) - convert ms to seconds
            ttft_p95 = row.get("ttft_p95", 0)
            ttft_p95_s = ttft_p95 / 1000.0 if pd.notna(ttft_p95) else 0

            # Get ISL (Input Sequence Length) and OSL (Output Sequence Length)
            prompt_toks = row.get("prompt toks", 0)
            output_toks = row.get("output toks", 0)
            isl_osl = (
                f"{int(prompt_toks)}/{int(output_toks)}"
                if pd.notna(prompt_toks) and pd.notna(output_toks)
                else "Unknown"
            )

            # Build a label that reflects the parallelism config
            if tp == 0 and dp > 1:
                parallelism_label = f"DP={dp}"
            elif dp > 1 and tp > 0:
                parallelism_label = f"TP={tp},DP={dp}"
            else:
                parallelism_label = f"TP={max(tp, 1)}"

            result = {
                "hw": hw,
                "tp": max(tp, 1),
                "dp": dp,
                "total_gpus": total_gpus,
                "parallelism_label": parallelism_label,
                "conc": row.get("intended concurrency", 0),
                "model": row.get("model", "Unknown"),
                "version": version,
                "tput_per_gpu": tput_per_gpu,
                "output_tput_per_gpu": output_tput_per_gpu,
                "input_tput_per_gpu": input_tput_per_gpu,
                "median_e2el": row.get("request_latency_median", 0),
                "median_intvty": median_intvty,
                "output_tok_per_sec": row.get("output_tok/sec", 0),
                "ttft_p95_s": ttft_p95_s,
                "isl": int(prompt_toks) if pd.notna(prompt_toks) else 0,
                "osl": int(output_toks) if pd.notna(output_toks) else 0,
                "isl_osl": isl_osl,
                "run_id": row.get("uuid"),
                "run_start": row.get("guidellm_start_time_ms"),
            }

            results.append(result)

        return _latest_pareto_points(results)

    except FileNotFoundError:
        st.error(f"CSV file not found: {csv_file_path}")
        return []
    except Exception as e:
        st.error(f"Error loading CSV data: {str(e)}")
        return []


@st.fragment
def render_pareto_plots_section(preloaded_df=None, use_expander=True):
    """🔄 Pareto Tradeoff Analysis Section - Interactive plots showing performance vs latency tradeoffs."""
    if use_expander:
        if "pareto_expanded" not in st.session_state:
            st.session_state.pareto_expanded = False
        ctx = st.expander(
            "🔄 Pareto Tradeoff Analysis", expanded=st.session_state.pareto_expanded
        )
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        if not use_expander:
            st.subheader("🔄 Pareto Tradeoff Analysis")
        # Load data (reuses preloaded_df when available to avoid duplicate S3 fetch)
        results = load_pareto_data(
            "consolidated_dashboard.csv", preloaded_df=preloaded_df
        )

        if not results:
            st.warning(
                "⚠️ No results found in 'consolidated_dashboard.csv'. "
                "Please ensure the CSV file exists and contains valid data."
            )
            return

        # Model and Version filters
        st.markdown(
            """
            These Pareto curves help you understand the **performance vs. latency tradeoff** across different hardware
            and tensor parallelism configurations. Use them to identify optimal concurrency levels, compare accelerator
            efficiency, and find the best configuration for your workload requirements.
            """
        )
        filter_col1, filter_col2, filter_col3, filter_col4, filter_col5 = st.columns(5)

        with filter_col1:
            unique_models = sorted({r.get("model", "Unknown") for r in results})

            default_model = "openai/gpt-oss-120b"
            default_models = (
                [default_model] if default_model in unique_models else unique_models[:1]
            )

            selected_models = st.multiselect(
                "Select Model(s)",
                options=unique_models,
                default=default_models,
                key="pareto_model_select",
                on_change=keep_expander_open,
                args=("pareto_expanded",),
            )

        if not selected_models:
            st.warning("Please select at least one model")
            return
        results = [r for r in results if r.get("model", "Unknown") in selected_models]
        if not results:
            st.warning("No results found for selected models")
            return

        with filter_col2:
            # Get unique versions from filtered results
            unique_versions = sorted({r.get("version", "Unknown") for r in results})

            # Set default versions - prefer these if available
            preferred_versions = [OVERVIEW_CURRENT]
            default_versions = [v for v in preferred_versions if v in unique_versions]
            if not default_versions and unique_versions:
                default_versions = [unique_versions[0]]

            selected_versions = st.multiselect(
                "Select Version(s)",
                options=unique_versions,
                default=default_versions,
                key="pareto_version_select",
                on_change=keep_expander_open,
                args=("pareto_expanded",),
            )

        # Filter by selected versions
        if not selected_versions:
            st.warning("Please select at least one version")
            return
        results = [
            r for r in results if r.get("version", "Unknown") in selected_versions
        ]
        if not results:
            st.warning("No results found for selected versions")
            return
        _render_methodology_note(r.get("version") for r in results)

        with filter_col3:
            # Get unique ISL/OSL combinations from filtered results
            unique_isl_osl = sorted({r.get("isl_osl", "Unknown") for r in results})

            # Set default ISL/OSL
            default_isl_osl = "1000/1000"
            if default_isl_osl not in unique_isl_osl and unique_isl_osl:
                default_isl_osl = unique_isl_osl[0]

            default_idx = (
                unique_isl_osl.index(default_isl_osl)
                if default_isl_osl in unique_isl_osl
                else 0
            )

            selected_isl_osl = st.selectbox(
                "Select ISL/OSL",
                options=unique_isl_osl,
                index=default_idx,
                format_func=_profile_option_label,
                key="pareto_isl_osl_select",
                help="ISL = Input Sequence Length (prompt tokens), OSL = Output Sequence Length (output tokens)",
                on_change=keep_expander_open,
                args=("pareto_expanded",),
            )
            _render_profile_guide_popover()

        # Filter by selected ISL/OSL
        results = [
            r for r in results if r.get("isl_osl", "Unknown") == selected_isl_osl
        ]
        if not results:
            st.warning(f"No results found for ISL/OSL: '{selected_isl_osl}'")
            return

        with filter_col4:
            # Get unique accelerators from filtered results
            unique_hw = sorted({r.get("hw", "unknown").upper() for r in results})
            selected_hw = st.selectbox(
                "Select Accelerator",
                options=["All Accelerators"] + unique_hw,
                key="pareto_hw_select",
                on_change=keep_expander_open,
                args=("pareto_expanded",),
            )

        with filter_col5:
            # Throughput metric selector
            throughput_options = {
                "Total Tokens/sec/GPU": "tput_per_gpu",
                "Output Tokens/sec/GPU": "output_tput_per_gpu",
                "Input Tokens/sec/GPU": "input_tput_per_gpu",
            }
            selected_throughput_label = st.selectbox(
                "Throughput Metric",
                options=list(throughput_options.keys()),
                key="pareto_throughput_metric",
                on_change=keep_expander_open,
                args=("pareto_expanded",),
                help="Total = prompt + output tokens, Output = output tokens only, Input = prompt tokens only",
            )
            selected_throughput_key = throughput_options[selected_throughput_label]

        # Filter by selected hardware
        if selected_hw != "All Accelerators":
            results = [r for r in results if r.get("hw", "").upper() == selected_hw]
            if not results:
                st.warning(f"No results found for accelerator: '{selected_hw}'")
                return

        # Get unique accelerators, parallelism configs, and versions
        unique_hw = sorted({r.get("hw", "unknown") for r in results})
        unique_par_labels = sorted(
            {r.get("parallelism_label", "TP=1") for r in results}
        )
        unique_versions_in_results = sorted(
            {r.get("version", "Unknown") for r in results}
        )

        # Create a comprehensive color palette
        color_palette = [
            "#E6194B",
            "#3CB44B",
            "#4363D8",
            "#F58231",
            "#911EB4",
            "#42D4F4",
            "#F032E6",
            "#FFE119",
            "#469990",
            "#9A6324",
            "#800000",
            "#000075",
            "#BFEF45",
            "#FF1493",
            "#7B68EE",
            "#2E8B57",
            "#DAA520",
            "#00FF7F",
            "#4B0082",
            "#20B2AA",
        ]

        unique_models_in_results = sorted({r.get("model", "Unknown") for r in results})

        # Create unique color mapping for each model+version+accelerator+parallelism combination
        trace_color_map = {}
        color_idx = 0
        for model in unique_models_in_results:
            for version in sorted(unique_versions_in_results):
                for hw in sorted(unique_hw):
                    for par_label in sorted(unique_par_labels):
                        trace_key = f"{model}_{version}_{hw.lower()}_{par_label}"
                        trace_color_map[trace_key] = color_palette[
                            color_idx % len(color_palette)
                        ]
                        color_idx += 1

        # Create tabs for different plot types with larger buttons
        st.markdown(
            """
            <style>
            div[data-testid="stTabs"] button[data-baseweb="tab"] {
                font-size: 1.2rem;
                padding: 12px 24px;
                font-weight: 600;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        tab1, tab2 = st.tabs(
            ["📊 Throughput vs. End-to-End Latency", "📈 Throughput vs. Interactivity"]
        )

        with tab1:
            st.markdown("### Token Throughput per GPU vs. End-to-end Latency")
            st.markdown(
                """
            💡 **Tip:** Click on the full screen view (⛶) of any graph to get a detailed view.
            """
            )

            # Use all filtered results (no precision filter)
            filtered_results = results

            if not filtered_results:
                st.warning("No results found")
            else:
                # Create the plot
                import plotly.graph_objects as go

                fig = go.Figure()

                for model in unique_models_in_results:
                    model_short = _short_model_name(model)
                    for version in sorted(unique_versions_in_results):
                        for hw in sorted(unique_hw):
                            for par_label in sorted(unique_par_labels):
                                trace_results = [
                                    r
                                    for r in filtered_results
                                    if r.get("model", "Unknown") == model
                                    and r.get("version", "Unknown") == version
                                    and r.get("hw", "unknown").lower() == hw.lower()
                                    and r.get("parallelism_label", "TP=1") == par_label
                                ]

                                if trace_results:
                                    trace_sorted = sorted(
                                        trace_results,
                                        key=lambda x: x.get("conc", 0),
                                    )

                                    xs = [r.get("median_e2el", 0) for r in trace_sorted]
                                    ys = [
                                        r.get(selected_throughput_key, 0)
                                        for r in trace_sorted
                                    ]
                                    concs = [r.get("conc", "N/A") for r in trace_sorted]

                                    trace_key = (
                                        f"{model}_{version}_{hw.lower()}_{par_label}"
                                    )
                                    color = trace_color_map.get(trace_key, "#999999")

                                    metric_hover_labels = {
                                        "tput_per_gpu": "Total Throughput",
                                        "output_tput_per_gpu": "Output Throughput",
                                        "input_tput_per_gpu": "Input Throughput",
                                    }
                                    metric_hover_label = metric_hover_labels.get(
                                        selected_throughput_key, "Throughput"
                                    )

                                    hover_text = [
                                        f"Model: {model_short}<br>"
                                        f"Version: {version}<br>"
                                        f"Accelerator: {hw.upper()}<br>"
                                        f"Config: {par_label}<br>"
                                        f"Concurrent Requests: {conc} Users<br>"
                                        f"Latency: {x:.2f}s<br>"
                                        f"{metric_hover_label}: {y:.2f} tok/s/gpu"
                                        for conc, x, y in zip(concs, xs, ys)
                                    ]

                                    multi_model = len(unique_models_in_results) > 1
                                    trace_name = (
                                        f"{model_short} | {version} | {hw.upper()} ({par_label})"
                                        if multi_model
                                        else f"{version} | {hw.upper()} ({par_label})"
                                    )

                                    fig.add_trace(
                                        go.Scatter(
                                            x=xs,
                                            y=ys,
                                            mode="markers+lines+text",
                                            name=trace_name,
                                            marker={
                                                "size": 10,
                                                "color": color,
                                                "line": {"width": 1, "color": "white"},
                                            },
                                            line={"color": color, "width": 2},
                                            text=[str(c) for c in concs],
                                            textposition="top center",
                                            textfont={"size": 9},
                                            hovertext=hover_text,
                                            hoverinfo="text",
                                        )
                                    )

                metric_titles = {
                    "tput_per_gpu": (
                        "Throughput = Total Tokens/s (prompt + output)",
                        "Total Token Throughput per GPU (tok/s/gpu)",
                    ),
                    "output_tput_per_gpu": (
                        "Throughput = Output Tokens/s only",
                        "Output Token Throughput per GPU (tok/s/gpu)",
                    ),
                    "input_tput_per_gpu": (
                        "Throughput = Input Tokens/s (prompt only)",
                        "Input Token Throughput per GPU (tok/s/gpu)",
                    ),
                }
                tput_note, y_axis_label = metric_titles[selected_throughput_key]
                models_label = ", ".join(
                    _short_model_name(m) for m in unique_models_in_results
                )
                plot_title = (
                    f"{models_label} | ISL/OSL: {selected_isl_osl}"
                    f"<br><sup>{tput_note}</sup>"
                )

                fig.update_layout(
                    title=plot_title,
                    xaxis_title="End-to-end Latency (s)",
                    yaxis_title=y_axis_label,
                    template="plotly_white_light",
                    hovermode="closest",
                    showlegend=True,
                    legend={
                        "title": "Model | Version | Accelerator (Config)"
                        if len(unique_models_in_results) > 1
                        else "Version | Accelerator (Config)",
                        "font": {"size": 12},
                    },
                    height=600,
                )
                fig.add_annotation(
                    text="Numbers on points = number of concurrent requests",
                    xref="paper",
                    yref="paper",
                    x=0.0,
                    y=1.05,
                    showarrow=False,
                    font={"size": 11, "color": "gray"},
                    xanchor="left",
                )

                st.plotly_chart(fig, use_container_width=True, theme=None)

        with tab2:
            st.markdown("### Token Throughput per GPU vs. Interactivity")
            st.markdown(
                """
            💡 **Tip:** Click on the full screen view (⛶) of any graph to get a detailed view.
            """
            )

            # Use all filtered results (no precision filter)
            filtered_results = results

            if not filtered_results:
                st.warning("No results found")
            else:
                # Create the plot
                import plotly.graph_objects as go

                fig = go.Figure()

                for model in unique_models_in_results:
                    model_short = _short_model_name(model)
                    for version in sorted(unique_versions_in_results):
                        for hw in sorted(unique_hw):
                            for par_label in sorted(unique_par_labels):
                                trace_results = [
                                    r
                                    for r in filtered_results
                                    if r.get("model", "Unknown") == model
                                    and r.get("version", "Unknown") == version
                                    and r.get("hw", "unknown").lower() == hw.lower()
                                    and r.get("parallelism_label", "TP=1") == par_label
                                ]

                                if trace_results:
                                    trace_sorted = sorted(
                                        trace_results,
                                        key=lambda x: x.get("conc", 0),
                                    )

                                    xs = [
                                        r.get("median_intvty", 0) for r in trace_sorted
                                    ]
                                    ys = [
                                        r.get(selected_throughput_key, 0)
                                        for r in trace_sorted
                                    ]
                                    concs = [r.get("conc", "N/A") for r in trace_sorted]

                                    trace_key = (
                                        f"{model}_{version}_{hw.lower()}_{par_label}"
                                    )
                                    color = trace_color_map.get(trace_key, "#999999")

                                    metric_hover_labels = {
                                        "tput_per_gpu": "Total Throughput",
                                        "output_tput_per_gpu": "Output Throughput",
                                        "input_tput_per_gpu": "Input Throughput",
                                    }
                                    metric_hover_label = metric_hover_labels.get(
                                        selected_throughput_key, "Throughput"
                                    )

                                    hover_text = [
                                        f"Model: {model_short}<br>"
                                        f"Version: {version}<br>"
                                        f"Accelerator: {hw.upper()}<br>"
                                        f"Config: {par_label}<br>"
                                        f"Concurrent Requests: {conc} Users<br>"
                                        f"Interactivity: {x:.2f} tok/s/user<br>"
                                        f"{metric_hover_label}: {y:.2f} tok/s/gpu"
                                        for conc, x, y in zip(concs, xs, ys)
                                    ]

                                    multi_model = len(unique_models_in_results) > 1
                                    trace_name = (
                                        f"{model_short} | {version} | {hw.upper()} ({par_label})"
                                        if multi_model
                                        else f"{version} | {hw.upper()} ({par_label})"
                                    )

                                    fig.add_trace(
                                        go.Scatter(
                                            x=xs,
                                            y=ys,
                                            mode="markers+lines+text",
                                            name=trace_name,
                                            marker={
                                                "size": 10,
                                                "color": color,
                                                "line": {"width": 1, "color": "white"},
                                            },
                                            line={"color": color, "width": 2},
                                            text=[str(c) for c in concs],
                                            textposition="top center",
                                            textfont={"size": 9},
                                            hovertext=hover_text,
                                            hoverinfo="text",
                                        )
                                    )

                metric_titles = {
                    "tput_per_gpu": (
                        "Throughput = Total Tokens/s (prompt + output)",
                        "Total Token Throughput per GPU (tok/s/gpu)",
                    ),
                    "output_tput_per_gpu": (
                        "Throughput = Output Tokens/s only",
                        "Output Token Throughput per GPU (tok/s/gpu)",
                    ),
                    "input_tput_per_gpu": (
                        "Throughput = Input Tokens/s (prompt only)",
                        "Input Token Throughput per GPU (tok/s/gpu)",
                    ),
                }
                tput_note, y_axis_label = metric_titles[selected_throughput_key]
                models_label = ", ".join(
                    _short_model_name(m) for m in unique_models_in_results
                )
                plot_title = (
                    f"{models_label} | ISL/OSL: {selected_isl_osl}"
                    f"<br><sup>{tput_note}</sup>"
                )

                fig.update_layout(
                    title=plot_title,
                    xaxis_title="Interactivity (tok/s/user)",
                    yaxis_title=y_axis_label,
                    template="plotly_white_light",
                    hovermode="closest",
                    showlegend=True,
                    legend={
                        "title": "Model | Version | Accelerator (Config)"
                        if len(unique_models_in_results) > 1
                        else "Version | Accelerator (Config)",
                        "font": {"size": 12},
                    },
                    height=600,
                )
                fig.add_annotation(
                    text="Numbers on points = number of concurrent requests",
                    xref="paper",
                    yref="paper",
                    x=0.0,
                    y=1.05,
                    showarrow=False,
                    font={"size": 11, "color": "gray"},
                    xanchor="left",
                )

                st.plotly_chart(fig, use_container_width=True, theme=None)

        # Summary statistics
        with st.expander("📋 Summary Statistics"):
            df_results = pd.DataFrame(results)

            if not df_results.empty:
                # Display key columns
                display_cols = [
                    "hw",
                    "model",
                    "version",
                    "isl",
                    "osl",
                    "parallelism_label",
                    "conc",
                    "tput_per_gpu",
                    "output_tput_per_gpu",
                    "input_tput_per_gpu",
                    "median_e2el",
                    "median_intvty",
                ]
                available_cols = [
                    col for col in display_cols if col in df_results.columns
                ]

                # Format numeric columns for better readability
                df_display = df_results[available_cols].copy()
                if "tput_per_gpu" in df_display.columns:
                    df_display["tput_per_gpu"] = df_display["tput_per_gpu"].round(2)
                if "output_tput_per_gpu" in df_display.columns:
                    df_display["output_tput_per_gpu"] = df_display[
                        "output_tput_per_gpu"
                    ].round(2)
                if "input_tput_per_gpu" in df_display.columns:
                    df_display["input_tput_per_gpu"] = df_display[
                        "input_tput_per_gpu"
                    ].round(2)
                if "median_e2el" in df_display.columns:
                    df_display["median_e2el"] = df_display["median_e2el"].round(3)
                if "median_intvty" in df_display.columns:
                    df_display["median_intvty"] = df_display["median_intvty"].round(2)

                # Rename columns for better readability
                df_display = df_display.rename(
                    columns={
                        "hw": "Accelerator",
                        "isl": "ISL",
                        "osl": "OSL",
                        "parallelism_label": "Config",
                        "conc": "Concurrency",
                    }
                )

                sort_col = selected_throughput_key

                st.dataframe(
                    df_display.sort_values(by=sort_col, ascending=False).reset_index(
                        drop=True
                    ),
                    use_container_width=True,
                    column_config={
                        "Accelerator": st.column_config.TextColumn(
                            "Accelerator", help="Hardware/Accelerator type"
                        ),
                        "model": st.column_config.TextColumn(
                            "model", help="Model name"
                        ),
                        "version": st.column_config.TextColumn(
                            "version", help="Software version"
                        ),
                        "ISL": st.column_config.NumberColumn(
                            "ISL", help="Input Sequence Length (prompt tokens)"
                        ),
                        "OSL": st.column_config.NumberColumn(
                            "OSL", help="Output Sequence Length (output tokens)"
                        ),
                        "Config": st.column_config.TextColumn(
                            "Config",
                            help="Parallelism configuration (TP/DP)",
                        ),
                        "Concurrency": st.column_config.NumberColumn(
                            "Concurrency", help="Number of concurrent requests"
                        ),
                        "tput_per_gpu": st.column_config.NumberColumn(
                            "tput_per_gpu",
                            help="Total Throughput per GPU: Total tokens/second (prompt + output) divided by TP size. Higher is better.",
                        ),
                        "output_tput_per_gpu": st.column_config.NumberColumn(
                            "output_tput_per_gpu",
                            help="Output Throughput per GPU: Output tokens/second divided by TP size. Higher is better.",
                        ),
                        "input_tput_per_gpu": st.column_config.NumberColumn(
                            "input_tput_per_gpu",
                            help="Input Throughput per GPU: Input (prompt) tokens/second divided by TP size. Derived as total - output. Higher is better.",
                        ),
                        "median_e2el": st.column_config.NumberColumn(
                            "median_e2el",
                            help="Median End-to-End Latency: Time from request start to completion. From CSV column 'request_latency_median'. Lower is better.",
                        ),
                        "median_intvty": st.column_config.NumberColumn(
                            "median_intvty",
                            help="Median Interactivity: Output tokens per second per user. Calculated as (1000 ÷ tpot_median). Higher means faster token generation.",
                        ),
                    },
                )

        # Sync Pareto filters to URL (runs inside @st.fragment).
        # Fragment reruns do not reach the main() URL sync, so the browser
        # URL would otherwise stay frozen at the last full-page values.
        _pareto_url_params = {}
        _pareto_keys = {
            "par_model": "pareto_model_select",
            "par_versions": "pareto_version_select",
            "par_profile": "pareto_isl_osl_select",
            "par_hw": "pareto_hw_select",
            "par_tput": "pareto_throughput_metric",
        }
        for url_key, ss_key in _pareto_keys.items():
            val = st.session_state.get(ss_key)
            if val is not None:
                if isinstance(val, list):
                    _pareto_url_params[url_key] = ",".join(map(str, val))
                else:
                    _pareto_url_params[url_key] = str(val)
        with contextlib.suppress(Exception):
            st.query_params.update(_pareto_url_params)


@st.fragment
def render_performance_trends_section(df: pd.DataFrame, use_expander=True) -> None:
    """📈 Performance Trends Section - Show performance evolution across releases.

    Uses geometric mean across all concurrency levels to provide a robust
    aggregate metric for each version/configuration combination.
    This section uses the full (unfiltered) DataFrame so it has its own
    independent inference server and version filters.

    Args:
        df: The full (unfiltered) DataFrame containing all benchmark data.
        use_expander: Whether to wrap content in a collapsible expander.
    """
    import re

    if use_expander:
        if "performance_trends_expanded" not in st.session_state:
            st.session_state.performance_trends_expanded = False
        ctx = st.expander(
            "📈 Performance Trends Across Releases",
            expanded=st.session_state.performance_trends_expanded,
        )
    else:
        ctx = contextlib.nullcontext()  # type: ignore[assignment]
    with ctx:
        if not use_expander:
            st.subheader("📈 Performance Trends Across Releases")
        st.markdown(
            "**Track how performance metrics have evolved across different releases** for your selected models and configurations."
        )
        st.info(
            "📊 **Note**: Values shown are **geometric means** across **common concurrency levels** shared by all selected versions, "
            "ensuring fair apples-to-apples comparison even when different versions were benchmarked at different concurrency ranges. "
        )

        if df.empty:
            st.warning("No data available.")
            return

        # Extract version prefix (e.g., RHAIIS, vLLM, sglang) for grouping
        def get_version_prefix(version: str) -> str:
            if version.startswith("RHAIIS"):
                return "RHAIIS"
            elif version.startswith("vLLM"):
                return "vLLM"
            elif version.startswith("sglang"):
                return "sglang"
            elif version.startswith("TRT-LLM"):
                return "TRT-LLM"
            elif version.startswith("NIM"):
                return "NIM"
            else:
                return "Other"

        full_df = df.copy()
        full_df["version_prefix"] = full_df["version"].apply(get_version_prefix)

        # Version sorting function for proper chronological ordering
        def version_sort_key(version: str) -> tuple:
            """Sort versions chronologically (e.g., RHAIIS-3.1 < RHAIIS-3.2 < RHAIIS-3.2.1)."""
            # Extract numeric parts from version string
            parts = re.findall(r"(\d+)", version)
            # Pad with zeros for consistent sorting
            return tuple(int(p) for p in parts) if parts else (0,)

        def is_clean_version(version: str) -> bool:
            """Check if version has no postfix suffix.

            Clean versions: RHAIIS-3.2.3, vLLM-0.10.0, sglang-0.5.5, TRT-LLM-1.0.0rc5
            Postfix versions: RHAIIS-3.2.3-async, vLLM-0.11.0-gm3, sglang-0.5.5-rerun
            """
            return bool(
                re.match(
                    r"^[A-Za-z]+(?:-[A-Za-z]+)*-(\d+(?:\.\d+)*(?:rc\d+)?(?:-EA\d+)?)$",
                    version,
                )
            )

        # Filter controls - Row 1: Inference Server, Accelerator, Model
        # Accelerator comes before Model so that changing models does NOT
        # reset the accelerator selection.
        filter_col1, filter_col2, filter_col3 = st.columns(3)

        with filter_col1:
            # Select inference server family - default to RHAIIS
            version_prefixes = sorted(full_df["version_prefix"].unique().tolist())
            # Ensure RHAIIS is first if available
            if "RHAIIS" in version_prefixes:
                version_prefixes.remove("RHAIIS")
                version_prefixes = ["RHAIIS"] + version_prefixes

            prefix_key = "trends_version_prefix"
            if prefix_key not in st.session_state and version_prefixes:
                st.session_state[prefix_key] = version_prefixes[0]

            selected_prefix = st.selectbox(
                "Select Inference Server",
                options=version_prefixes,
                key=prefix_key,
                on_change=keep_expander_open,
                args=("performance_trends_expanded",),
            )

        # Filter to selected inference server family
        prefix_df = full_df[full_df["version_prefix"] == selected_prefix].copy()

        with filter_col2:
            # Select accelerator (scoped by inference server only, NOT by model)
            accelerators = sorted(prefix_df["accelerator"].unique().tolist())
            if not accelerators:
                st.warning(f"No accelerators found for {selected_prefix}.")
                return

            # Default to H200 if available
            accel_key = "trends_accelerator"
            if (
                accel_key not in st.session_state
                or st.session_state.get(accel_key) not in accelerators
            ):
                st.session_state[accel_key] = (
                    "H200" if "H200" in accelerators else accelerators[0]
                )

            selected_accelerator = st.selectbox(
                "Select Accelerator",
                options=accelerators,
                key=accel_key,
                on_change=keep_expander_open,
                args=("performance_trends_expanded",),
            )

        accel_df = prefix_df[prefix_df["accelerator"] == selected_accelerator].copy()

        with filter_col3:
            # Select model (scoped by inference server + accelerator)
            models = sorted(accel_df["model"].unique().tolist())
            if not models:
                st.warning(
                    f"No models found for {selected_prefix} on {selected_accelerator}."
                )
                return

            # Default to Llama-3.3-70B-Instruct-FP8-dynamic if available,
            # with fallback to the non-FP8 variant
            preferred_models = [
                "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic",
                "meta-llama/Llama-3.3-70B-Instruct",
                "openai/gpt-oss-120b",
            ]
            model_key = "trends_model"

            def _best_default_model(model_list: list[str]) -> str:
                for pm in preferred_models:
                    if pm in model_list:
                        return pm
                return model_list[0]

            if (
                model_key not in st.session_state
                or st.session_state.get(model_key) not in models
            ):
                st.session_state[model_key] = _best_default_model(models)

            selected_model = st.selectbox(
                "Select Model",
                options=models,
                format_func=lambda x: x.split("/")[-1] if "/" in x else x,
                key=model_key,
                on_change=keep_expander_open,
                args=("performance_trends_expanded",),
            )

        model_df = accel_df[accel_df["model"] == selected_model].copy()

        # Filter controls - Row 2: Profile, Versions
        filter_col4, filter_col5 = st.columns(2)

        with filter_col4:
            # Select ISL/OSL profile (scoped by model + accelerator)
            profiles = sorted(model_df["profile"].unique().tolist())
            if not profiles:
                st.warning("No profiles found for this configuration.")
                return

            # Default to "Profile A: Balanced (1k/1k)" if available
            default_profile = "Profile A: Balanced (1k/1k)"
            profile_key = "trends_profile"
            if (
                profile_key not in st.session_state
                or st.session_state.get(profile_key) not in profiles
            ):
                st.session_state[profile_key] = (
                    default_profile if default_profile in profiles else profiles[0]
                )

            selected_profile = st.selectbox(
                "Select ISL/OSL Profile",
                options=profiles,
                format_func=_profile_option_label,
                key=profile_key,
                on_change=keep_expander_open,
                args=("performance_trends_expanded",),
            )
            _render_profile_guide_popover()

        profile_df = model_df[model_df["profile"] == selected_profile].copy()

        with filter_col5:
            # Show versions that exist for the selected model + accelerator + profile
            all_versions_for_config = sorted(
                profile_df["version"].unique().tolist(), key=version_sort_key
            )
            if not all_versions_for_config:
                st.warning("No versions found for this configuration.")
                return

            # Default to only clean versions (no postfix like -async, -sanity, -gm3)
            # Also exclude RHAIIS-3.1 by default (significantly slower baseline
            # that skews the visual comparison; users can still select it manually)
            default_versions = [
                v
                for v in all_versions_for_config
                if is_clean_version(v) and v != "RHAIIS-3.1"
            ]
            # Fall back to all if no clean versions exist
            if not default_versions:
                default_versions = all_versions_for_config

            selected_versions = st.multiselect(
                "Select Version(s)",
                options=all_versions_for_config,
                default=default_versions,
                key="trends_versions_multi",
                on_change=keep_expander_open,
                args=("performance_trends_expanded",),
            )

            if not selected_versions:
                st.warning("Please select at least one version.")
                return

        # Filter to selected versions
        version_df = profile_df[profile_df["version"].isin(selected_versions)].copy()
        _render_methodology_note(version_df["version"].unique())

        # Filter controls - Row 3: TP sizes, Metric
        filter_col6, filter_col7 = st.columns(2)

        with filter_col6:
            # Multi-select TP sizes - default to all
            tp_sizes = sorted(version_df["TP"].unique().tolist())
            if not tp_sizes:
                st.warning("No TP configurations found.")
                return

            selected_tps = st.multiselect(
                "Select TP Size(s)",
                options=tp_sizes,
                default=tp_sizes,  # Select all by default
                key="trends_tp_multi",
                on_change=keep_expander_open,
                args=("performance_trends_expanded",),
            )

            if not selected_tps:
                st.warning("Please select at least one TP size.")
                return

        with filter_col7:
            # Select metric to visualize
            metric_options = {
                "Throughput (Output tok/sec)": "output_tok/sec",
                "TTFT P95 (ms)": "ttft_p95",
                "ITL P95 (ms)": "itl_p95",
                "Request Latency Median (s)": "request_latency_median",
                "Total Throughput (tok/sec)": "total_tok/sec",
            }
            selected_metric_label = st.selectbox(
                "Select Metric",
                options=list(metric_options.keys()),
                key="trends_metric",
                on_change=keep_expander_open,
                args=("performance_trends_expanded",),
            )
            selected_metric = metric_options[selected_metric_label]

        # Filter to selected TP sizes
        trends_df = version_df[version_df["TP"].isin(selected_tps)].copy()

        if trends_df.empty:
            st.warning("No data found for the selected configuration.")
            return

        # --- Find common concurrency levels across all versions for each TP ---
        # This ensures fair apples-to-apples comparison (e.g., if v3.1 ran up to
        # concurrency 500 but v3.2+ ran up to 650, we only compare on the shared set)
        common_conc_per_tp = {}
        excluded_conc_per_tp = {}
        for tp in selected_tps:
            tp_subset = trends_df[trends_df["TP"] == tp]
            versions_in_tp = tp_subset["version"].unique()
            if len(versions_in_tp) == 0:
                continue
            # Get concurrency levels for each version
            conc_sets = []
            for v in versions_in_tp:
                conc_for_v = set(
                    tp_subset[tp_subset["version"] == v][
                        "intended concurrency"
                    ].unique()
                )
                conc_sets.append(conc_for_v)
            # Intersection = concurrency levels present in ALL versions
            common = conc_sets[0]
            all_conc = conc_sets[0].copy()
            for s in conc_sets[1:]:
                common = common & s
                all_conc = all_conc | s
            # Exclude concurrency=1 — single-request throughput is not
            # representative of production workloads and disproportionately
            # skews the geometric mean (especially for older releases).
            common = {c for c in common if c > 1}
            common_conc_per_tp[tp] = sorted(common)
            excluded_conc_per_tp[tp] = sorted(all_conc - common)

        # Filter trends_df to only common concurrency levels
        filtered_rows = []
        for tp in selected_tps:
            if tp in common_conc_per_tp and common_conc_per_tp[tp]:
                mask = (trends_df["TP"] == tp) & (
                    trends_df["intended concurrency"].isin(common_conc_per_tp[tp])
                )
                filtered_rows.append(trends_df[mask])
        if not filtered_rows:
            st.warning("No common concurrency levels found across selected versions.")
            return
        trends_df_common = pd.concat(filtered_rows, ignore_index=True)

        # Show info about common concurrency filtering
        conc_info_parts = []
        for tp in sorted(selected_tps):
            if tp in common_conc_per_tp:
                common_str = ", ".join(str(c) for c in common_conc_per_tp[tp])
                conc_info_parts.append(
                    f"**TP={tp}**: {len(common_conc_per_tp[tp])} common levels ({common_str})"
                )
                if excluded_conc_per_tp.get(tp):
                    excluded_str = ", ".join(str(c) for c in excluded_conc_per_tp[tp])
                    conc_info_parts[-1] += f" — excluded: {excluded_str}"
        if conc_info_parts:
            st.info(
                "**Fair comparison mode**: Geometric means are computed only over concurrency levels "
                "common to **all** selected versions (excluding concurrency=1, which is not representative "
                "of production workloads), ensuring apples-to-apples comparison.\n\n"
                + "\n\n".join(conc_info_parts)
            )

        # Calculate geometric mean for each version + TP combination across common concurrency levels
        def calc_geometric_mean(series: pd.Series) -> float:
            val = geometric_mean(series)
            return val if val is not None else 0.0

        # Group by version and TP, calculate geometric mean across COMMON concurrency levels
        agg_df = (
            trends_df_common.groupby(["version", "TP"], as_index=False)
            .agg(
                {
                    "output_tok/sec": calc_geometric_mean,
                    "ttft_p95": calc_geometric_mean,
                    "itl_p95": calc_geometric_mean,
                    "request_latency_median": calc_geometric_mean,
                    "total_tok/sec": calc_geometric_mean,
                    "successful_requests": "sum",
                    "errored_requests": "sum",
                    "intended concurrency": lambda x: sorted(
                        x.unique()
                    ),  # Track concurrency levels used
                }
            )
            .rename(columns={"intended concurrency": "concurrency_levels"})
        )

        # Also compute peak throughput (max output_tok/sec across ALL concurrency levels, not just common)
        peak_df = (
            trends_df.groupby(["version", "TP"], as_index=False)
            .agg({"output_tok/sec": "max"})
            .rename(columns={"output_tok/sec": "peak_output_tok_sec"})
        )
        agg_df = agg_df.merge(peak_df, on=["version", "TP"], how="left")

        # Get available versions and sort them chronologically
        available_versions = agg_df["version"].unique().tolist()
        available_versions = sorted(available_versions, key=version_sort_key)

        if len(available_versions) < 2:
            st.info(
                f"Only {len(available_versions)} version(s) available for this configuration. "
                "Need at least 2 versions to show trends."
            )
            if len(available_versions) == 1:
                st.write(f"Available version: **{available_versions[0]}**")
            return

        # Create ordered categorical for proper x-axis ordering
        agg_df["version"] = pd.Categorical(
            agg_df["version"], categories=available_versions, ordered=True
        )
        agg_df = agg_df.sort_values(["version", "TP"])

        # Create TP label for legend
        agg_df["TP_label"] = "TP=" + agg_df["TP"].astype(str)

        # Display configuration summary
        model_short = (
            selected_model.split("/")[-1] if "/" in selected_model else selected_model
        )
        tp_display = ", ".join([f"TP={tp}" for tp in sorted(selected_tps)])
        # Get short profile name for display
        profile_short = clean_profile_name(selected_profile)
        trends_subtitle = ""
        if (
            selected_profile == "Custom ISL/OSL"
            and st.session_state.get("selected_custom_isl_osl") == "0/0"
        ):
            ds = st.session_state.get("selected_dataset_filter", "")
            sd = st.session_state.get("selected_spec_decoding_filter", [])
            pc = st.session_state.get("selected_prefix_caching_filter", [])
            if ds:
                trends_subtitle += f" | **Dataset:** {ds}"
            if sd:
                sd_str = (
                    ", ".join(v if v else "None" for v in sd)
                    if isinstance(sd, list)
                    else sd
                )
                trends_subtitle += f" | **Spec Decoding:** {sd_str}"
            if pc:
                pc_str = ", ".join(pc) if isinstance(pc, list) else pc
                trends_subtitle += f" | **Prefix Caching:** {pc_str}"
        st.markdown(f"### 📊 {selected_prefix} Performance Trends (Geometric Mean)")
        st.markdown(
            f"**Model:** {model_short} | **Accelerator:** {selected_accelerator} | "
            f"**Profile:** {profile_short} | **{tp_display}**"
            f"{trends_subtitle}"
        )

        # Create the trend visualization with multiple TP lines
        is_latency_metric = selected_metric in [
            "ttft_p95",
            "itl_p95",
            "request_latency_median",
        ]

        # Generate colors for different TP sizes
        tp_colors = dict(
            zip(
                sorted(selected_tps),
                [
                    "#2ecc71",
                    "#3498db",
                    "#9b59b6",
                    "#e74c3c",
                    "#f39c12",
                    "#1abc9c",
                    "#e67e22",
                    "#34495e",
                ],
            )
        )

        fig = go.Figure()

        for tp in sorted(selected_tps):
            tp_data = agg_df[agg_df["TP"] == tp].copy()
            if tp_data.empty:
                continue

            fig.add_trace(
                go.Scatter(
                    x=tp_data["version"].astype(str),
                    y=tp_data[selected_metric],
                    mode="lines+markers",
                    name=f"TP={tp}",
                    line={"color": tp_colors.get(tp, "#333"), "width": 3},
                    marker={"size": 10, "line": {"width": 2, "color": "white"}},
                    hovertemplate=(
                        f"<b>TP={tp}</b><br>"
                        + "Version: %{x}<br>"
                        + f"{selected_metric_label}: %{{y:.2f}}<br>"
                        + "<extra></extra>"
                    ),
                )
            )

        # Explicitly set x-axis category order to our chronologically sorted versions
        sorted_version_strings = [str(v) for v in available_versions]

        fig.update_layout(
            title=f"{selected_metric_label} Across {selected_prefix} Releases (Geometric Mean — Common Concurrency Levels)",
            xaxis_title="Release Version",
            yaxis_title=f"{selected_metric_label} (Geometric Mean)",
            template="plotly_white_light",
            height=500,
            hovermode="x unified",
            xaxis={
                "categoryorder": "array",
                "categoryarray": sorted_version_strings,
            },
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "right",
                "x": 1,
            },
        )

        st.plotly_chart(
            fig, use_container_width=True, key="trends_main_chart", theme=None
        )

        # Show summary table for each TP
        st.markdown("### 📋 Version-by-Version Comparison")

        for tp in sorted(selected_tps):
            tp_data = agg_df[agg_df["TP"] == tp].sort_values("version")
            if tp_data.empty:
                continue

            st.markdown(f"#### TP = {tp}")

            # Calculate changes between versions
            summary_data = []

            # Find the best value across all versions for this TP
            if is_latency_metric:
                best_value = tp_data[selected_metric].min()
                best_version = tp_data.loc[tp_data[selected_metric].idxmin(), "version"]
            else:
                best_value = tp_data[selected_metric].max()
                best_version = tp_data.loc[tp_data[selected_metric].idxmax(), "version"]

            for idx, (_, row) in enumerate(tp_data.iterrows()):
                version = row["version"]
                value = row[selected_metric]
                concurrency_count = (
                    len(row["concurrency_levels"])
                    if isinstance(row["concurrency_levels"], list)
                    else 1
                )

                entry = {
                    "Version": str(version),
                    f"{selected_metric_label} (Geom Mean)": f"{value:.2f}",
                    "Concurrency Levels": concurrency_count,
                }

                # Change vs previous version
                if idx > 0:
                    prev_value = tp_data[selected_metric].iloc[idx - 1]
                    if prev_value > 0:
                        change = ((value - prev_value) / prev_value) * 100
                        if is_latency_metric:
                            icon = "🟢" if change < 0 else "🔴" if change > 0 else "🟡"
                        else:
                            icon = "🟢" if change > 0 else "🔴" if change < 0 else "🟡"
                        entry["Change vs Previous Version"] = f"{icon} {change:+.1f}%"
                    else:
                        entry["Change vs Previous Version"] = "N/A"
                else:
                    entry["Change vs Previous Version"] = "—"

                # Change vs best version
                if best_value > 0 and version != best_version:
                    best_change = ((value - best_value) / best_value) * 100
                    if is_latency_metric:
                        icon = (
                            "🟢"
                            if best_change < 0
                            else "🔴"
                            if best_change > 0
                            else "🟡"
                        )
                    else:
                        icon = (
                            "🟢"
                            if best_change > 0
                            else "🔴"
                            if best_change < 0
                            else "🟡"
                        )
                    entry[f"Change vs Best ({best_version})"] = (
                        f"{icon} {best_change:+.1f}%"
                    )
                elif version == best_version:
                    entry[f"Change vs Best ({best_version})"] = "⭐ Best"
                else:
                    entry[f"Change vs Best ({best_version})"] = "—"

                summary_data.append(entry)

            summary_df = pd.DataFrame(summary_data)
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

        # Additional multi-metric view
        with st.expander("📊 Multi-Metric Comparison", expanded=False):
            st.markdown(
                f"Compare multiple metrics side by side across versions for "
                f"**{model_short}** on **{selected_accelerator}** — Profile: **{profile_short}**"
            )
            st.caption(
                "**[Geo Mean]** = Geometric mean across common concurrency levels (excluding C=1). "
                "**[Max]** = Maximum value across all concurrency levels (not a geometric mean)."
            )

            for tp in sorted(selected_tps):
                tp_data = agg_df[agg_df["TP"] == tp].sort_values("version")
                if tp_data.empty or len(tp_data) < 2:
                    continue

                st.markdown(f"**TP = {tp}**")

                # Define all metrics for the 2x3 grid: (column_name, display_title, color, higher_is_better)
                all_multi_metrics = [
                    (
                        "output_tok/sec",
                        "Output Throughput (tok/s) [Geo Mean]",
                        "#27ae60",
                        True,
                    ),
                    (
                        "total_tok/sec",
                        "Total Throughput (tok/s) [Geo Mean]",
                        "#2ecc71",
                        True,
                    ),
                    (
                        "peak_output_tok_sec",
                        "Peak Output Throughput (tok/s) [Max]",
                        "#1abc9c",
                        True,
                    ),
                    ("ttft_p95", "TTFT P95 (ms) [Geo Mean]", "#e74c3c", False),
                    ("itl_p95", "ITL P95 (ms) [Geo Mean]", "#c0392b", False),
                    (
                        "request_latency_median",
                        "Request Latency Median (s) [Geo Mean]",
                        "#e67e22",
                        False,
                    ),
                ]

                available_multi = [
                    (col, title, color, hib)
                    for col, title, color, hib in all_multi_metrics
                    if col in tp_data.columns and tp_data[col].notna().any()
                ]

                if available_multi:
                    n_metrics = len(available_multi)
                    n_cols = min(n_metrics, 3)
                    n_rows = (n_metrics + n_cols - 1) // n_cols

                    fig_multi = make_subplots(
                        rows=n_rows,
                        cols=n_cols,
                        subplot_titles=[title for _, title, _, _ in available_multi],
                        vertical_spacing=0.15,
                        horizontal_spacing=0.08,
                    )

                    for idx, (col, title, color, _higher_is_better) in enumerate(
                        available_multi
                    ):
                        row = idx // n_cols + 1
                        col_num = idx % n_cols + 1

                        fig_multi.add_trace(
                            go.Scatter(
                                x=tp_data["version"].astype(str),
                                y=tp_data[col],
                                mode="lines+markers",
                                name=title,
                                line={"color": color, "width": 2},
                                marker={"size": 8},
                            ),
                            row=row,
                            col=col_num,
                        )

                    fig_multi.update_layout(
                        height=300 * n_rows,
                        showlegend=False,
                        template="plotly_white_light",
                    )
                    # Set x-axis category order for each subplot
                    for i in range(n_metrics):
                        axis_key = "xaxis" if i == 0 else f"xaxis{i + 1}"
                        fig_multi.update_layout(
                            **{
                                axis_key: {
                                    "categoryorder": "array",
                                    "categoryarray": sorted_version_strings,
                                }
                            }
                        )

                    st.plotly_chart(
                        fig_multi,
                        use_container_width=True,
                        key=f"trends_multi_metric_tp_{tp}",
                        theme=None,
                    )

        # Show raw data
        with st.expander("📄 Raw Data (Geometric Mean Values)", expanded=False):
            st.caption(
                "Values below are **geometric means** across **common concurrency levels** "
                "(shared by all selected versions, excluding concurrency=1) for each version and TP combination. "
                "**Peak Output Throughput** is the maximum output_tok/sec across all concurrency levels (not a geometric mean)."
            )
            display_cols = [
                "version",
                "TP",
                "output_tok/sec",
                "total_tok/sec",
                "peak_output_tok_sec",
                "ttft_p95",
                "itl_p95",
                "request_latency_median",
                "successful_requests",
                "errored_requests",
            ]
            display_cols = [c for c in display_cols if c in agg_df.columns]
            st.dataframe(
                agg_df[display_cols].sort_values(["version", "TP"]).round(2),
                use_container_width=True,
                hide_index=True,
            )


@st.fragment
def render_compare_versions_summary_section(df, use_expander=True):
    """⚖️ Compare Versions Section - Generate a summary table comparing two versions across multiple metrics."""
    key_prefix = "compare_summary"
    expanded_key = "compare_versions_summary_expanded"
    if use_expander:
        if expanded_key not in st.session_state:
            st.session_state[expanded_key] = False
        ctx = st.expander(
            "⚖️ Compare Versions",
            expanded=st.session_state[expanded_key],
        )
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        if not use_expander:
            st.subheader("⚖️ Compare Versions")
        st.markdown(
            "💡 **Generate a comprehensive summary table comparing performance between two versions across all models and metrics.**"
        )

        # Get available versions, accelerators, and profiles from full data
        available_versions = sorted(df["version"].unique().tolist())
        available_accelerators = sorted(df["accelerator"].unique().tolist())
        available_profiles = sorted(df["profile"].unique().tolist())

        if len(available_versions) < 2:
            st.warning(
                "⚠️ Need at least 2 versions in the data to compare. Please check your data."
            )
            return

        # Filters row
        col1, swap_col, col2, col3, col4 = st.columns([4, 0.4, 4, 4, 4], gap="small")

        # Set default versions
        version_1_options = available_versions
        default_v1 = OVERVIEW_CURRENT
        default_v2 = OVERVIEW_PREVIOUS
        version_1_key = f"{key_prefix}_v1"
        version_2_key = f"{key_prefix}_v2"
        version_1_label_key = f"{key_prefix}_v1_label"
        version_2_label_key = f"{key_prefix}_v2_label"
        aic_mode_key = "compare_aic_mode"

        def _compare_label_options(version):
            if "label" not in df.columns:
                return [DEFAULT_LABEL]
            labels = sorted(
                df.loc[df["version"] == version, "label"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )
            if DEFAULT_LABEL in labels:
                labels.remove(DEFAULT_LABEL)
                labels.insert(0, DEFAULT_LABEL)
            return labels or [DEFAULT_LABEL]

        def _sync_compare_label(key, version):
            options = _compare_label_options(version)
            current = st.session_state.get(key)
            if current not in options:
                st.session_state[key] = options[0]
            return options

        # Find index for default version 1
        v1_default_index = 0
        if default_v1 in version_1_options:
            v1_default_index = version_1_options.index(default_v1)

        with col1:
            version_1 = st.selectbox(
                "Select Version 1 (Baseline)",
                options=version_1_options,
                index=v1_default_index,
                key=version_1_key,
                on_change=keep_expander_open,
                args=(expanded_key,),
            )
            label_1_options = _sync_compare_label(version_1_label_key, version_1)
            compare_label_1 = st.selectbox(
                "Select Label 1 (Baseline)",
                options=label_1_options,
                format_func=display_label,
                key=version_1_label_key,
                on_change=keep_expander_open,
                args=(expanded_key,),
            )
            aic_mode = st.toggle(
                "AIC Mode",
                key=aic_mode_key,
                help="Enable for AIC comparisons. Swaps metrics to those available in AIC data (e.g. TTFT/TPOT Median instead of P95, removes Total Throughput & ITL P95).",
                on_change=keep_expander_open,
                args=(expanded_key,),
            )

        def _swap_versions():
            v1 = st.session_state.get(version_1_key)
            v2 = st.session_state.get(version_2_key)
            v1_label = st.session_state.get(version_1_label_key)
            v2_label = st.session_state.get(version_2_label_key)
            if v1 and v2:
                st.session_state[version_1_key] = v2
                st.session_state[version_2_key] = v1
                st.session_state[version_1_label_key] = v2_label
                st.session_state[version_2_label_key] = v1_label

        with swap_col:
            st.markdown("<div style='height: 1.65rem'></div>", unsafe_allow_html=True)
            st.button(
                "⇄",
                key="compare_swap_versions",
                help="Swap versions",
                on_click=_swap_versions,
            )

        with col2:
            # Allow the same release on both sides so users can compare labels.
            version_2_options = available_versions
            # Find index for default version 2
            v2_default_index = 0
            if default_v2 in version_2_options:
                v2_default_index = version_2_options.index(default_v2)

            version_2 = (
                st.selectbox(
                    "Select Version 2 (Comparison)",
                    options=version_2_options,
                    index=v2_default_index if version_2_options else None,
                    key=version_2_key,
                    on_change=keep_expander_open,
                    args=(expanded_key,),
                )
                if version_2_options
                else None
            )
            compare_label_2 = DEFAULT_LABEL
            if version_2:
                label_2_options = _sync_compare_label(version_2_label_key, version_2)
                compare_label_2 = st.selectbox(
                    "Select Label 2 (Comparison)",
                    options=label_2_options,
                    format_func=display_label,
                    key=version_2_label_key,
                    on_change=keep_expander_open,
                    args=(expanded_key,),
                )

        version_1_rows = df[df["version"] == version_1]
        version_2_rows = df[df["version"] == version_2]
        if "label" in df.columns:
            version_1_rows = version_1_rows[version_1_rows["label"] == compare_label_1]
            version_2_rows = version_2_rows[version_2_rows["label"] == compare_label_2]
        common_accelerators = set(
            version_1_rows["accelerator"].dropna().unique()
        ) & set(version_2_rows["accelerator"].dropna().unique())
        available_accelerators = sorted(common_accelerators)
        if not available_accelerators:
            st.info("No accelerators have data for both selected versions and labels.")
            return

        with col3:
            # Default to H200 when it has data for both selected versions.
            accel_default_index = 0
            if "H200" in available_accelerators:
                accel_default_index = available_accelerators.index("H200")
            accelerator_key = f"{key_prefix}_accelerator"
            if st.session_state.get(accelerator_key) not in available_accelerators:
                st.session_state[accelerator_key] = available_accelerators[
                    accel_default_index
                ]

            selected_accelerator = st.selectbox(
                "Select GPU",
                options=available_accelerators,
                index=accel_default_index,
                key=accelerator_key,
                on_change=keep_expander_open,
                args=(expanded_key,),
            )

        version_1_accelerator_rows = version_1_rows[
            version_1_rows["accelerator"] == selected_accelerator
        ]
        version_2_accelerator_rows = version_2_rows[
            version_2_rows["accelerator"] == selected_accelerator
        ]
        common_profiles = set(
            version_1_accelerator_rows["profile"].dropna().unique()
        ) & set(version_2_accelerator_rows["profile"].dropna().unique())
        available_profiles = sorted(common_profiles)
        if not available_profiles:
            st.info(
                "No ISL/OSL profiles have data for both selected versions and labels "
                f"on {selected_accelerator}."
            )
            return

        with col4:
            default_profile = "Profile A: Balanced (1k/1k)"
            profile_key = f"{key_prefix}_profile"
            profile_default_index = (
                available_profiles.index(default_profile)
                if default_profile in available_profiles
                else 0
            )
            if st.session_state.get(profile_key) not in available_profiles:
                st.session_state[profile_key] = available_profiles[
                    profile_default_index
                ]

            selected_profile = st.selectbox(
                "Select ISL/OSL Profile",
                options=available_profiles,
                index=profile_default_index,
                format_func=_profile_option_label,
                key=profile_key,
                on_change=keep_expander_open,
                args=(expanded_key,),
            )
            _render_profile_guide_popover()

        # Secondary custom ISL/OSL pair filter
        selected_custom_pair = None
        compare_dataset_filter = None
        compare_spec_decoding_filter = None
        compare_prefix_caching_filter = None
        compare_turns_filter = None
        compare_mt_isl_osl = None
        compare_mt_turns = None
        compare_mt_prefix_tokens = None
        compare_mt_prefix_count = None
        if selected_profile == "Multi-turn":
            mt_v1 = version_1_rows[
                (version_1_rows["profile"] == "Multi-turn")
                & (version_1_rows["accelerator"] == selected_accelerator)
            ]
            mt_v2 = version_2_rows[
                (version_2_rows["profile"] == "Multi-turn")
                & (version_2_rows["accelerator"] == selected_accelerator)
            ]
            mt_pairs = sorted(
                set(mt_v1["multiturn_isl_osl"].dropna().unique())
                & set(mt_v2["multiturn_isl_osl"].dropna().unique())
            )
            mt_pairs = [pair for pair in mt_pairs if pair]
            if mt_pairs:
                mt_default_index = (
                    mt_pairs.index("128/128") if "128/128" in mt_pairs else 0
                )
                mt_pair_key = f"{key_prefix}_mt_isl_osl"
                if st.session_state.get(mt_pair_key) not in mt_pairs:
                    st.session_state[mt_pair_key] = mt_pairs[mt_default_index]
                compare_mt_isl_osl = st.selectbox(
                    "Select ISL/OSL",
                    options=mt_pairs,
                    index=mt_default_index,
                    format_func=_multiturn_pair_label,
                    key=mt_pair_key,
                    on_change=keep_expander_open,
                    args=(expanded_key,),
                )
                mt_v1_scoped = mt_v1[mt_v1["multiturn_isl_osl"] == compare_mt_isl_osl]
                mt_v2_scoped = mt_v2[mt_v2["multiturn_isl_osl"] == compare_mt_isl_osl]
                mt_scope = json.dumps(
                    [
                        version_1,
                        compare_label_1,
                        version_2,
                        compare_label_2,
                        selected_accelerator,
                        compare_mt_isl_osl,
                    ],
                    separators=(",", ":"),
                )
                cmp_mt_turns_opts = sorted(
                    set(mt_v1_scoped["turns"].unique())
                    & set(mt_v2_scoped["turns"].unique())
                )
                if cmp_mt_turns_opts:
                    mt_turns_key = f"{key_prefix}_mt_turns_{mt_scope}"
                    compare_mt_turns = st.multiselect(
                        "Turns",
                        cmp_mt_turns_opts,
                        default=[5] if 5 in cmp_mt_turns_opts else cmp_mt_turns_opts,
                        key=mt_turns_key,
                        on_change=keep_expander_open,
                        args=(expanded_key,),
                    )
                pt_scoped = pd.concat([mt_v1_scoped, mt_v2_scoped], ignore_index=True)
                if cmp_mt_turns_opts and compare_mt_turns is not None:
                    pt_scoped = pt_scoped[pt_scoped["turns"].isin(compare_mt_turns)]
                elif not cmp_mt_turns_opts:
                    pt_scoped = pt_scoped.iloc[0:0]
                cmp_pt_opts = sorted(
                    set(
                        pt_scoped.loc[
                            pt_scoped["version"] == version_1, "prefix_tokens"
                        ]
                        .dropna()
                        .unique()
                    )
                    & set(
                        pt_scoped.loc[
                            pt_scoped["version"] == version_2, "prefix_tokens"
                        ]
                        .dropna()
                        .unique()
                    )
                )
                cmp_pt_opts = [value for value in cmp_pt_opts if value]
                if cmp_pt_opts:
                    mt_prefix_scope = json.dumps(
                        [mt_scope, compare_mt_turns], default=int, separators=(",", ":")
                    )
                    mt_prefix_tokens_key = (
                        f"{key_prefix}_mt_prefix_tokens_{mt_prefix_scope}"
                    )
                    compare_mt_prefix_tokens = st.multiselect(
                        "Prefix Tokens",
                        cmp_pt_opts,
                        default=cmp_pt_opts,
                        key=mt_prefix_tokens_key,
                        on_change=keep_expander_open,
                        args=(expanded_key,),
                    )
                pc_scoped = pt_scoped
                if compare_mt_prefix_tokens is not None:
                    pc_scoped = pc_scoped[
                        pc_scoped["prefix_tokens"].isin(compare_mt_prefix_tokens)
                    ]
                elif not cmp_pt_opts:
                    pc_scoped = pc_scoped.iloc[0:0]
                cmp_pc_opts = sorted(
                    set(
                        pc_scoped.loc[pc_scoped["version"] == version_1, "prefix_count"]
                        .dropna()
                        .unique()
                    )
                    & set(
                        pc_scoped.loc[pc_scoped["version"] == version_2, "prefix_count"]
                        .dropna()
                        .unique()
                    )
                )
                cmp_pc_opts = [value for value in cmp_pc_opts if value]
                if cmp_pc_opts:
                    mt_prefix_count_scope = json.dumps(
                        [mt_prefix_scope, compare_mt_prefix_tokens],
                        default=int,
                        separators=(",", ":"),
                    )
                    mt_prefix_count_key = (
                        f"{key_prefix}_mt_prefix_count_{mt_prefix_count_scope}"
                    )
                    compare_mt_prefix_count = st.multiselect(
                        "Prefix Count",
                        cmp_pc_opts,
                        default=cmp_pc_opts,
                        key=mt_prefix_count_key,
                        on_change=keep_expander_open,
                        args=(expanded_key,),
                    )
        if selected_profile == "Custom ISL/OSL" and "custom_isl_osl" in df.columns:
            custom_temp = df[
                (df["profile"] == "Custom ISL/OSL")
                & (df["accelerator"].isin(available_accelerators))
            ]
            custom_pairs = sorted(custom_temp["custom_isl_osl"].unique().tolist())
            custom_pairs = [p for p in custom_pairs if p]
            if custom_pairs:
                selected_custom_pair = st.selectbox(
                    "Select Custom ISL/OSL Pair",
                    options=custom_pairs,
                    format_func=format_custom_isl_osl,
                    key=f"{key_prefix}_custom_isl_osl",
                    on_change=keep_expander_open,
                    args=(expanded_key,),
                )

                if selected_custom_pair == "0/0":
                    real_temp = custom_temp[custom_temp["custom_isl_osl"] == "0/0"]
                    cmp_datasets = sorted(d for d in real_temp["dataset"].unique() if d)
                    if cmp_datasets:
                        compare_dataset_filter = st.selectbox(
                            "Select Dataset",
                            cmp_datasets,
                            key=f"{key_prefix}_dataset",
                            on_change=keep_expander_open,
                            args=(expanded_key,),
                        )
                        spec_temp = real_temp[
                            real_temp["dataset"] == compare_dataset_filter
                        ]
                        cmp_spec_options = sorted(
                            spec_temp["spec_decoding"].unique().tolist()
                        )
                        if len(cmp_spec_options) > 1 or (
                            len(cmp_spec_options) == 1 and cmp_spec_options[0] != ""
                        ):
                            compare_spec_decoding_filter = st.multiselect(
                                "Speculative Decoding",
                                cmp_spec_options,
                                default=cmp_spec_options,
                                format_func=lambda x: x if x else "None (Baseline)",
                                key=f"{key_prefix}_spec_decoding",
                                on_change=keep_expander_open,
                                args=(expanded_key,),
                            )

                        # Prefix caching filter — scoped to dataset + spec_decoding
                        cmp_pc_temp = real_temp[
                            real_temp["dataset"] == compare_dataset_filter
                        ]
                        if compare_spec_decoding_filter:
                            cmp_pc_temp = cmp_pc_temp[
                                cmp_pc_temp["spec_decoding"].isin(
                                    compare_spec_decoding_filter
                                )
                            ]
                        cmp_pc_options = sorted(
                            p for p in cmp_pc_temp["prefix_caching"].unique() if p
                        )
                        if len(cmp_pc_options) > 1:
                            compare_prefix_caching_filter = st.multiselect(
                                "Prefix Caching",
                                cmp_pc_options,
                                default=cmp_pc_options,
                                key=f"{key_prefix}_prefix_caching",
                                on_change=keep_expander_open,
                                args=(expanded_key,),
                            )

                        # Turns filter — scoped to dataset + spec_decoding + prefix_caching
                        cmp_turns_temp = real_temp[
                            real_temp["dataset"] == compare_dataset_filter
                        ]
                        if compare_spec_decoding_filter:
                            cmp_turns_temp = cmp_turns_temp[
                                cmp_turns_temp["spec_decoding"].isin(
                                    compare_spec_decoding_filter
                                )
                            ]
                        if compare_prefix_caching_filter:
                            cmp_turns_temp = cmp_turns_temp[
                                cmp_turns_temp["prefix_caching"].isin(
                                    compare_prefix_caching_filter
                                )
                            ]
                        cmp_turns_options = sorted(
                            cmp_turns_temp["turns"].unique().tolist()
                        )
                        if len(cmp_turns_options) > 1:
                            compare_turns_filter = st.multiselect(
                                "Turns",
                                cmp_turns_options,
                                default=cmp_turns_options,
                                format_func=lambda x: str(x),
                                key=f"{key_prefix}_turns",
                                on_change=keep_expander_open,
                                args=(expanded_key,),
                            )

        if not version_2:
            st.warning("⚠️ Please select a second version to compare.")
            return
        _render_methodology_note([version_1, version_2])

        def _compare_display_name(version, label):
            label_text = display_label(label)
            return version if label_text == "—" else f"{version} — {label_text}"

        version_1_display = _compare_display_name(version_1, compare_label_1)
        version_2_display = _compare_display_name(version_2, compare_label_2)

        # Filter data for each version based on selected accelerator and profile
        base_mask_v1 = (
            (df["version"] == version_1)
            & (df["label"] == compare_label_1)
            & (df["accelerator"] == selected_accelerator)
            & (df["profile"] == selected_profile)
        )
        base_mask_v2 = (
            (df["version"] == version_2)
            & (df["label"] == compare_label_2)
            & (df["accelerator"] == selected_accelerator)
            & (df["profile"] == selected_profile)
        )
        if selected_custom_pair:
            base_mask_v1 = base_mask_v1 & (df["custom_isl_osl"] == selected_custom_pair)
            base_mask_v2 = base_mask_v2 & (df["custom_isl_osl"] == selected_custom_pair)
        if compare_dataset_filter is not None:
            base_mask_v1 = base_mask_v1 & (df["dataset"] == compare_dataset_filter)
            base_mask_v2 = base_mask_v2 & (df["dataset"] == compare_dataset_filter)
        if compare_spec_decoding_filter:
            base_mask_v1 = base_mask_v1 & df["spec_decoding"].isin(
                compare_spec_decoding_filter
            )
            base_mask_v2 = base_mask_v2 & df["spec_decoding"].isin(
                compare_spec_decoding_filter
            )
        if compare_prefix_caching_filter:
            base_mask_v1 = base_mask_v1 & df["prefix_caching"].isin(
                compare_prefix_caching_filter
            )
            base_mask_v2 = base_mask_v2 & df["prefix_caching"].isin(
                compare_prefix_caching_filter
            )
        if compare_turns_filter:
            base_mask_v1 = base_mask_v1 & df["turns"].isin(compare_turns_filter)
            base_mask_v2 = base_mask_v2 & df["turns"].isin(compare_turns_filter)
        if compare_mt_isl_osl:
            base_mask_v1 = base_mask_v1 & (
                df["multiturn_isl_osl"] == compare_mt_isl_osl
            )
            base_mask_v2 = base_mask_v2 & (
                df["multiturn_isl_osl"] == compare_mt_isl_osl
            )
        if compare_mt_turns is not None:
            base_mask_v1 = base_mask_v1 & df["turns"].isin(compare_mt_turns)
            base_mask_v2 = base_mask_v2 & df["turns"].isin(compare_mt_turns)
        if compare_mt_prefix_tokens is not None:
            base_mask_v1 = base_mask_v1 & df["prefix_tokens"].isin(
                compare_mt_prefix_tokens
            )
            base_mask_v2 = base_mask_v2 & df["prefix_tokens"].isin(
                compare_mt_prefix_tokens
            )
        if compare_mt_prefix_count is not None:
            base_mask_v1 = base_mask_v1 & df["prefix_count"].isin(
                compare_mt_prefix_count
            )
            base_mask_v2 = base_mask_v2 & df["prefix_count"].isin(
                compare_mt_prefix_count
            )
        df_v1 = df[base_mask_v1].copy()
        df_v2 = df[base_mask_v2].copy()

        if df_v1.empty or df_v2.empty:
            st.warning(
                "⚠️ No data available for the selected combination. "
                "Try different accelerator or profile settings."
            )
            return

        _has_dp = "DP" in df_v1.columns
        _is_multiturn = selected_profile == "Multi-turn"

        def _get_version_configs(df, model):
            """Return sorted list of config tuples for a model.

            For Multi-turn: (ptype, pval, turns, prefix_tokens, prefix_count)
            Otherwise: (ptype, pval)
            """
            model_data = df[df["model"] == model]
            base_configs = set()
            if _has_dp and model_data["DP"].notna().any():
                for dp_val in model_data["DP"].dropna().unique():
                    base_configs.add(("DP", int(dp_val)))
            tp_data = model_data if not _has_dp else model_data[model_data["DP"].isna()]
            if not tp_data.empty and tp_data["TP"].notna().any():
                for tp_val in tp_data["TP"].dropna().unique():
                    base_configs.add(("TP", int(tp_val)))
            if not base_configs:
                base_configs = {("N/A", 0)}

            if not _is_multiturn:
                return sorted(base_configs)

            # Expand each parallelism config by turns/prefix variants
            configs = set()
            for base in base_configs:
                ptype, pval = base
                if ptype == "DP" and _has_dp:
                    subset = model_data[model_data["DP"] == pval]
                elif ptype == "TP":
                    mask = model_data["TP"] == pval
                    if _has_dp:
                        mask = mask & model_data["DP"].isna()
                    subset = model_data[mask]
                else:
                    subset = model_data
                for _, row in (
                    subset[["turns", "prefix_tokens", "prefix_count"]]
                    .drop_duplicates()
                    .iterrows()
                ):
                    configs.add(
                        (
                            ptype,
                            pval,
                            row["turns"],
                            row["prefix_tokens"],
                            row["prefix_count"],
                        )
                    )
            return sorted(configs)

        def _slice_by_config(df, model, config, latest_only=True):
            """Return one model/config slice, selecting its latest run by default."""
            model_data = df[df["model"] == model]
            ptype, pval = config[0], config[1]
            if ptype == "DP" and _has_dp:
                mask = model_data["DP"] == pval
            elif ptype == "TP":
                mask = model_data["TP"] == pval
                if _has_dp:
                    mask = mask & model_data["DP"].isna()
            else:
                mask = pd.Series(True, index=model_data.index)
            if _is_multiturn and len(config) == 5:
                _, _, turns, pt, pc = config
                mask = mask & (model_data["turns"] == turns)
                mask = mask & (model_data["prefix_tokens"] == pt)
                mask = mask & (model_data["prefix_count"] == pc)
            # Keep this local: compare_two_datasets is shared by other dashboard sections.
            rows = model_data[mask]
            return latest_run_rows(rows) if latest_only else rows

        def _config_label(config):
            ptype, pval = config[0], config[1]
            label = f"{ptype}={pval}" if ptype != "N/A" else "N/A"
            if _is_multiturn and len(config) == 5:
                _, _, turns, pt, pc = config
                parts = [f"{turns}T"]
                if pt:
                    parts.append(f"{pt}pt")
                if pc:
                    parts.append(f"{pc}pc")
                label += " " + "/".join(parts)
            return label

        # Build comparison pairs: exact parallelism matches first, then
        # cross-parallelism pairs for models that differ (e.g. TP vs DP).
        common_models = sorted(
            set(df_v1["model"].unique()) & set(df_v2["model"].unique())
        )

        if not common_models:
            st.warning(
                f"⚠️ No common models found between {version_1_display} and {version_2_display} "
                f"for {selected_accelerator} with profile {selected_profile}."
            )
            return

        comparison_pairs = []  # (model, v1_config, v2_config)
        for model in common_models:
            v1_cfgs = _get_version_configs(df_v1, model)
            v2_cfgs = _get_version_configs(df_v2, model)
            common_cfgs = sorted(set(v1_cfgs) & set(v2_cfgs))
            for cfg in common_cfgs:
                comparison_pairs.append((model, cfg, cfg))
            v1_rem = [c for c in v1_cfgs if c not in set(common_cfgs)]
            v2_rem = [c for c in v2_cfgs if c not in set(common_cfgs)]
            for v1_cfg, v2_cfg in zip(v1_rem, v2_rem):
                comparison_pairs.append((model, v1_cfg, v2_cfg))

        if not comparison_pairs:
            st.warning(
                f"⚠️ No comparable model configurations found between "
                f"{version_1_display} and {version_2_display} for {selected_accelerator} "
                f"with profile {selected_profile}."
            )
            return

        # Alert user about cross-parallelism comparisons
        cross_pairs = [
            (m, v1_cfg, v2_cfg)
            for m, v1_cfg, v2_cfg in comparison_pairs
            if v1_cfg != v2_cfg
        ]
        if cross_pairs:
            lines = []
            for m, v1_cfg, v2_cfg in cross_pairs:
                m_short = m.split("/")[-1] if "/" in m else m
                lines.append(
                    f"- **{m_short}**: {version_1_display} uses {_config_label(v1_cfg)}, "
                    f"{version_2_display} uses {_config_label(v2_cfg)}"
                )
            st.warning(
                "⚠️ **Cross-parallelism comparison** — the following models use "
                "different parallelism strategies across versions. Metrics are still "
                "comparable but hardware utilization differs.\n\n" + "\n".join(lines)
            )

        # Collect the union of all common concurrency levels across pairs
        all_common_concurrencies: set = set()
        for model, v1_cfg, v2_cfg in comparison_pairs:
            v1_conc = set(
                _slice_by_config(df_v1, model, v1_cfg)["intended concurrency"]
                .dropna()
                .unique()
            )
            v2_conc = set(
                _slice_by_config(df_v2, model, v2_cfg)["intended concurrency"]
                .dropna()
                .unique()
            )
            all_common_concurrencies.update(v1_conc.intersection(v2_conc))

        all_common_concurrencies_sorted = sorted(
            int(c) for c in all_common_concurrencies
        )

        if all_common_concurrencies_sorted:
            # Key includes filter selections so the widget resets when filters change
            conc_key = (
                f"{key_prefix}_conc_{version_1}_{compare_label_1}_{version_2}_"
                f"{compare_label_2}_{selected_accelerator}_{selected_profile}"
            )
            default_concurrencies = [
                c for c in all_common_concurrencies_sorted if c > 1
            ]
            selected_concurrencies = st.multiselect(
                "Select Concurrency Level(s) for Geometric Mean",
                options=all_common_concurrencies_sorted,
                default=default_concurrencies or all_common_concurrencies_sorted,
                key=conc_key,
                on_change=keep_expander_open,
                args=(expanded_key,),
                help=(
                    "Choose which concurrency levels to include in geometric mean calculations. "
                    "Only concurrency levels common to both versions are shown. "
                    "Concurrency 1 is excluded by default when other common levels "
                    "are available."
                ),
            )
            if not selected_concurrencies:
                st.warning("⚠️ Please select at least one concurrency level.")
                return
            selected_conc_set = set(selected_concurrencies)
            st.caption(
                f"ℹ️ Geometric mean metrics use concurrency levels: "
                f"{', '.join(str(c) for c in sorted(selected_concurrencies))} "
                "(C=1 excluded by default when other common levels are available). "
                "Filtered data includes all common concurrency levels."
            )
        else:
            selected_conc_set = set()

        # Extract ISL/OSL from profile for display
        profile_short = selected_profile
        if selected_custom_pair:
            profile_short = format_custom_isl_osl(selected_custom_pair)
        elif "(" in selected_profile and ")" in selected_profile:
            profile_short = selected_profile.split("(")[-1].replace(")", "")

        # Append dataset / spec-decoding / prefix-caching context for real-dataset runs
        real_dataset_subtitle = ""
        if compare_dataset_filter:
            real_dataset_subtitle += (
                f" &nbsp;|&nbsp; Dataset: **{compare_dataset_filter}**"
            )
        if compare_spec_decoding_filter:
            sd_str = (
                ", ".join(v if v else "None" for v in compare_spec_decoding_filter)
                if isinstance(compare_spec_decoding_filter, list)
                else compare_spec_decoding_filter
            )
            real_dataset_subtitle += f" &nbsp;|&nbsp; Spec Decoding: **{sd_str}**"
        if compare_prefix_caching_filter:
            pc_str = (
                ", ".join(compare_prefix_caching_filter)
                if isinstance(compare_prefix_caching_filter, list)
                else compare_prefix_caching_filter
            )
            real_dataset_subtitle += f" &nbsp;|&nbsp; Prefix Caching: **{pc_str}**"

        ttft_metric_name = "TTFT P95 (Geometric Mean)"
        ttft_percentile_key = "compare_versions_ttft_percentile"

        # Display title with GPU and ISL/OSL info + "How are these calculated?" popover
        title_col, popover_col = st.columns([5, 1])
        with title_col:
            st.markdown(
                f"### {selected_accelerator} GPU, ISL/OSL: {profile_short}{real_dataset_subtitle}"
            )
        with popover_col:
            with st.popover("ℹ️ How are these calculated?"):
                st.markdown(f"""
                **Mean Change Calculation:**
                - Calculated by taking the percentage change at each common concurrency level, then taking the arithmetic mean (average) of all those changes
                - Shows the average performance difference across all concurrency levels
                - Can be affected by outliers (extreme values)
                - Formula: `mean([(v1 - v2) / v2 x 100 for each concurrency level])`

                **Median Change Calculation:**
                - Calculated by taking the percentage change at each common concurrency level, then taking the median of all those changes
                - Shows the typical performance difference across all concurrency levels
                - More robust to outliers than mean - better represents typical performance
                - Formula: `median([(v1 - v2) / v2 x 100 for each concurrency level])`

                **Geometric Mean Change Calculation:**

                *Step 1: Convert % changes to Growth Factors*
                - A **growth factor** is a multiplier that represents the ratio between V1 and V2
                - Formula: `growth_factor = 1 + (% change / 100)`
                - Examples:
                  - +10% → `1 + (10/100)` = **1.10** → means V1 is 110% of V2 (10% larger)
                  - -20% → `1 + (-20/100)` = **0.80** → means V1 is 80% of V2 (20% smaller)
                  - 0% → `1 + (0/100)` = **1.00** → means V1 equals V2 (no change)

                *Step 2: Compute Geometric Mean of Growth Factors*
                - Multiply all growth factors together, then take the nth root
                - Formula: `geom_mean_factor = (∏ growth_factors)^(1/n)`
                - Example: For [1.10, 0.90], geom_mean = (1.10 x 0.90)^0.5 = 0.99^0.5 ≈ 0.995

                *Step 3: Convert back to % change*
                - Formula: `geom_mean_% = (geom_mean_factor - 1) x 100`
                - Example: 1.10 - 1 = 0.10 → 0.10 x 100 = +10%
                - Example: 0.95 - 1 = -0.05 → -0.05 x 100 = -5%
                - **Why subtract 1?** Because a growth factor of 1.00 means "no change" (0%). The "1" represents the original value, so we subtract it to isolate just the change portion.

                *Why use Geometric Mean?*
                - Arithmetic mean of +100% and -50% = +25% ❌ (misleading!)
                - Geometric mean: (2.0 x 0.5)^0.5 - 1 = 1.0 - 1 = 0% ✅ (correct: doubling then halving = no net change)
                - Better for ratios/percentages because it respects multiplicative relationships

                **How to Interpret the Percentage Values:**

                The percentage shows how much higher or lower V1's values are compared to V2:
                - **+X%** means V1's metric value is X% **higher** than V2's
                - **-X%** means V1's metric value is X% **lower** than V2's

                | Metric Type | +X% means | -X% means |
                |-------------|-----------|-----------|
                | **Throughput** | V1 is X% faster ✅ | V1 is X% slower ❌ |
                | **Latency (TTFT/ITL)** | V1 is X% slower ❌ | V1 is X% faster ✅ |

                *Example*: If TTFT shows +10%, it means V1's time-to-first-token is 10% higher (slower) than V2's.

                **Status Markers:**
                Green means Version 1 is better, red means it is worse, and yellow means the change is within the metric's similarity threshold. In the standard comparison, TTFT P95 uses the joint P50/P95 rules below.
                Thresholds: P50 metrics ±{P50_THRESHOLD_PCT:.0f}%; P95 metrics ±{P95_THRESHOLD_PCT:.0f}%.

                **Note**: Each accelerator-TP combination is compared independently across all common concurrency levels.
                    """)
                if not aic_mode:
                    st.caption(TTFT_COLOR_CRITERIA)
        st.markdown(f"**Comparing:** {version_1_display} vs {version_2_display}")
        st.caption(
            "Each version/model/configuration uses rows from its latest run "
            "(newest GuideLLM start time; CSV order is the fallback when timestamps are "
            "missing). Rows without a run ID or timestamp cannot be separated."
        )

        # Define metrics to compare (AIC mode hides metrics unavailable in AIC data)
        metrics_config = {
            "Output Throughput (Geometric Mean)": {
                "column": "output_tok/sec",
                "aggregation": "geom_mean",
                "higher_is_better": True,
                "show_concurrency": False,
            },
        }
        metrics_config["Total Throughput (Geometric Mean)"] = {
            "column": "total_tok/sec",
            "aggregation": "geom_mean",
            "higher_is_better": True,
            "show_concurrency": False,
        }
        metrics_config["End-to-End Latency (Geometric Mean)"] = {
            "column": "request_latency_median",
            "aggregation": "geom_mean",
            "higher_is_better": False,
            "show_concurrency": False,
        }
        if aic_mode:
            del metrics_config["Total Throughput (Geometric Mean)"]
            metrics_config["TTFT Median (Geometric Mean)"] = {
                "column": "ttft_median",
                "aggregation": "geom_mean",
                "higher_is_better": False,
                "show_concurrency": False,
            }
            metrics_config["TPOT Median (Geometric Mean)"] = {
                "column": "tpot_median",
                "aggregation": "geom_mean",
                "higher_is_better": False,
                "show_concurrency": False,
            }
        else:
            metrics_config["TTFT P95 (Geometric Mean)"] = {
                "column": "ttft_p95",
                "aggregation": "geom_mean",
                "higher_is_better": False,
                "show_concurrency": False,
            }
            metrics_config["ITL P95 (Geometric Mean)"] = {
                "column": "itl_p95",
                "aggregation": "geom_mean",
                "higher_is_better": False,
                "show_concurrency": False,
            }

        get_comparison_result = compare_two_datasets

        # Report historical runs separately; only rows from the latest run enter calculations.
        run_warnings = []
        dup_warnings = []
        _seen_dup_checks = set()
        for model, v1_cfg, v2_cfg in comparison_pairs:
            for df_check, ver_name, cfg in [
                (df_v1, version_1_display, v1_cfg),
                (df_v2, version_2_display, v2_cfg),
            ]:
                dup_key = (ver_name, model, cfg)
                if dup_key in _seen_dup_checks:
                    continue
                _seen_dup_checks.add(dup_key)
                all_rows = _slice_by_config(df_check, model, cfg, latest_only=False)
                subset = latest_run_rows(all_rows)
                run_ids = run_identity(all_rows)
                latest_run_ids = set(run_identity(subset).tolist())
                start_times = (
                    pd.to_numeric(all_rows["guidellm_start_time_ms"], errors="coerce")
                    if "guidellm_start_time_ms" in all_rows.columns
                    else pd.Series(float("nan"), index=all_rows.index)
                )
                run_stats = (
                    pd.DataFrame(
                        {
                            "run_id": run_ids.to_numpy(),
                            "start_time": start_times.to_numpy(),
                            "position": range(len(all_rows)),
                        }
                    )
                    .groupby("run_id", sort=False)
                    .agg(start_time=("start_time", "max"), position=("position", "max"))
                )
                if len(run_stats) > 1:
                    if run_stats["start_time"].isna().any():
                        run_stats = run_stats.sort_values("position", kind="stable")
                    else:
                        run_stats = run_stats.sort_values(
                            ["start_time", "position"], kind="stable"
                        )
                    m_short = model.split("/")[-1] if "/" in model else model
                    run_details = []
                    for run_id, run in run_stats.iterrows():
                        if pd.notna(run["start_time"]):
                            started = pd.to_datetime(
                                int(run["start_time"]), unit="ms", utc=True
                            ).strftime("%Y-%m-%d %H:%M:%S UTC")
                        else:
                            started = "start time unavailable"
                        run_label = (
                            "run ID unavailable"
                            if str(run_id).startswith("legacy:")
                            else f"run `{run_id}`"
                        )
                        status = "used" if run_id in latest_run_ids else "excluded"
                        run_details.append(f"{started} ({run_label}; {status})")
                    run_warnings.append(
                        f"**{ver_name}** — {m_short} ({_config_label(cfg)}): "
                        + "; ".join(run_details)
                    )

                conc_counts = subset["intended concurrency"].value_counts()
                dups = conc_counts[conc_counts > 1]
                if not dups.empty:
                    m_short = model.split("/")[-1] if "/" in model else model
                    conc_list = ", ".join(str(int(c)) for c in sorted(dups.index))
                    dup_warnings.append(
                        f"**{ver_name}** — {m_short} ({_config_label(cfg)}): "
                        f"duplicate rows at concurrency {conc_list}"
                    )
        if run_warnings:
            st.warning(
                "⚠️ **Multiple runs found** — Compare Versions uses only the latest "
                "matching run; older runs are excluded from the metrics. Run start "
                "times are shown in UTC.\n\n"
                + "\n".join(f"- {warning}" for warning in run_warnings)
            )
        if dup_warnings:
            st.warning(
                "⚠️ **Duplicate rows within the selected latest run detected** — "
                "geometric mean results may be skewed.\n\n"
                + "\n".join(f"- {w}" for w in dup_warnings)
            )

        # Build summary table data
        summary_data = []
        ttft_results = {}

        for model, v1_cfg, v2_cfg in comparison_pairs:
            model_short = model.split("/")[-1] if "/" in model else model

            v1_model_data = _slice_by_config(df_v1, model, v1_cfg)
            v2_model_data = _slice_by_config(df_v2, model, v2_cfg)

            v1_label = _config_label(v1_cfg)
            v2_label = _config_label(v2_cfg)
            if v1_label == v2_label:
                parallelism_str = f"({v1_label})"
            else:
                parallelism_str = f"({v1_label} → {v2_label})"

            row_data = {"Model": f"{model_short} {parallelism_str}"}

            for metric_name, metric_config in metrics_config.items():
                if metric_name == ttft_metric_name:
                    ttft = _compare_ttft(
                        v1_model_data, v2_model_data, selected_conc_set
                    )
                    ttft_results[(model, v1_cfg, v2_cfg)] = ttft
                    row_data[metric_name] = _format_ttft_p95_summary(
                        ttft, version_1_display
                    )
                    continue

                pct_diff, v1_better, v1_peak, v2_peak, is_similar = (
                    get_comparison_result(
                        v1_model_data, v2_model_data, metric_config, selected_conc_set
                    )
                )

                if pct_diff is None:
                    row_data[metric_name] = "N/A"
                else:
                    sign = "+" if pct_diff > 0 else ""
                    if metric_config["show_concurrency"] and v1_peak is not None:
                        cell_text = (
                            f"{version_1_display} ({sign}{pct_diff:.1f}%) "
                            f"peak@{v1_peak} vs {v2_peak}"
                        )
                    else:
                        cell_text = f"{version_1_display} ({sign}{pct_diff:.1f}%)"

                    if is_similar:
                        color = "🟡"
                    elif v1_better:
                        color = "🟢"
                    else:
                        color = "🔴"

                    row_data[metric_name] = f"{color} {cell_text}"

            summary_data.append(row_data)

        if summary_data:
            summary_df = pd.DataFrame(summary_data)

            # --- Metric comparison dialog (popup) ---
            @st.dialog("Version Comparison — Metric Details", width="large")
            def _show_metric_dialog(metric_name):
                """Render a popup with interactive line graphs."""
                mcfg = metrics_config[metric_name]
                col = mcfg["column"]
                agg = mcfg["aggregation"]
                _ = mcfg["higher_is_better"]

                ttft_view = None
                if metric_name == ttft_metric_name:
                    percentile = st.radio(
                        "TTFT percentile",
                        ("P95", "P50"),
                        horizontal=True,
                        key=ttft_percentile_key,
                    )
                    ttft_view = f"TTFT {percentile}"
                display_title = ttft_view or metric_name.replace(
                    " (Geometric Mean)", ""
                ).replace(" (Peak)", "")
                st.markdown(f"#### {display_title} vs Concurrency")
                st.markdown(
                    f"**{version_1_display}** vs **{version_2_display}** &nbsp;|&nbsp; "
                    f"**{selected_accelerator}** &nbsp;|&nbsp; ISL/OSL: **{profile_short}**"
                    f"{real_dataset_subtitle}"
                )

                # Paired color palettes: warm tones for v1, cool tones for v2
                _palette_v1 = [
                    "#EF553B",
                    "#FF7F0E",
                    "#D62728",
                    "#E377C2",
                    "#FF6692",
                    "#FFA15A",
                    "#FECB52",
                    "#F0027F",
                    "#BF5B17",
                    "#E6550D",
                    "#FD8D3C",
                    "#FDAE6B",
                    "#FC4E2A",
                    "#FB6A4A",
                    "#CB181D",
                    "#EF3B2C",
                ]
                _palette_v2 = [
                    "#636EFA",
                    "#1F77B4",
                    "#00CC96",
                    "#19D3F3",
                    "#AB63FA",
                    "#17BECF",
                    "#2CA02C",
                    "#7F7F7F",
                    "#386CB0",
                    "#3690C0",
                    "#74C476",
                    "#9E9AC8",
                    "#6A51A3",
                    "#807DBA",
                    "#0570B0",
                    "#4292C6",
                ]

                # Collect per-concurrency data for all comparison pairs
                per_model = []
                ttft_reviews = []
                for m, v1_cfg, v2_cfg in comparison_pairs:
                    m_short = m.split("/")[-1] if "/" in m else m
                    l1 = _config_label(v1_cfg)
                    l2 = _config_label(v2_cfg)
                    if l1 == l2:
                        lbl = f"{m_short} ({l1})"
                    else:
                        lbl = f"{m_short} ({l1} → {l2})"

                    if ttft_view is not None:
                        ttft = ttft_results[(m, v1_cfg, v2_cfg)]
                        if ttft["status"] == "review":
                            ttft_reviews.append((lbl, ttft["review_reason"]))
                        pairs = ttft[ttft_view]["pairs"]
                        if not pairs.empty:
                            per_model.append(
                                {
                                    "label": lbl,
                                    "conc": pairs.index.tolist(),
                                    "v1": pairs["current"].tolist(),
                                    "v2": pairs["previous"].tolist(),
                                }
                            )
                        continue

                    d1 = _slice_by_config(df_v1, m, v1_cfg)
                    d2 = _slice_by_config(df_v2, m, v2_cfg)
                    c1 = set(d1["intended concurrency"].dropna().unique())
                    c2 = set(d2["intended concurrency"].dropna().unique())
                    cc = c1.intersection(c2)
                    if not cc:
                        continue

                    d1c = d1[d1["intended concurrency"].isin(cc)]
                    d2c = d2[d2["intended concurrency"].isin(cc)]

                    cc_sorted = sorted(cc)
                    v1_by_c, v2_by_c = [], []
                    for c in cc_sorted:
                        r1 = d1c[d1c["intended concurrency"] == c][col].values
                        r2 = d2c[d2c["intended concurrency"] == c][col].values
                        v1_by_c.append(float(r1[0]) if len(r1) > 0 else None)
                        v2_by_c.append(float(r2[0]) if len(r2) > 0 else None)

                    if not any(v is not None for v in v1_by_c) and not any(
                        v is not None for v in v2_by_c
                    ):
                        continue

                    per_model.append(
                        {
                            "label": lbl,
                            "conc": cc_sorted,
                            "v1": v1_by_c,
                            "v2": v2_by_c,
                        }
                    )

                if ttft_view is not None:
                    st.caption(TTFT_COLOR_CRITERIA)
                    concurrency_note = (
                        "Concurrency 1 is selected and counts when both versions have valid data."
                        if 1 in selected_conc_set
                        else "Concurrency 1 is excluded from this comparison."
                    )
                    st.caption(
                        "Matched concurrency levels are selected levels with valid TTFT "
                        "values for both versions at that percentile. "
                        f"{concurrency_note}"
                    )

                # Reserve space for the graph above the review reasons.
                chart = st.container() if ttft_view is not None else st
                if ttft_reviews:
                    st.markdown("**Why these comparisons are marked Review**")
                    st.markdown(
                        "\n".join(
                            f"- **{label}** · {reason}"
                            for label, reason in ttft_reviews
                        )
                    )

                if not per_model:
                    chart.warning("No data available for this metric.")
                    return

                # Convert TTFT from ms → seconds
                if col in ("ttft_p95", "ttft_median"):
                    for md in per_model:
                        md["v1"] = [
                            v / 1000 if v is not None else None for v in md["v1"]
                        ]
                        md["v2"] = [
                            v / 1000 if v is not None else None for v in md["v2"]
                        ]

                # Build a single interactive line chart with all models
                fig = go.Figure()
                for idx, md in enumerate(per_model):
                    c_v1 = _palette_v1[idx % len(_palette_v1)]
                    c_v2 = _palette_v2[idx % len(_palette_v2)]
                    x_vals = [int(c) for c in md["conc"]]

                    # Version 1 — solid line, warm color
                    fig.add_trace(
                        go.Scatter(
                            x=x_vals,
                            y=md["v1"],
                            mode="lines+markers",
                            name=f"{md['label']} ({version_1_display})",
                            line={"color": c_v1, "width": 2.5},
                            marker={"size": 8},
                            legendgroup=md["label"],
                            hovertemplate=(
                                f"<b>{md['label']}</b> — {version_1_display}<br>"
                                "Concurrency: %{x}<br>"
                                "Value: %{y:,.2f}<extra></extra>"
                            ),
                        )
                    )
                    # Version 2 — solid line, cool color
                    fig.add_trace(
                        go.Scatter(
                            x=x_vals,
                            y=md["v2"],
                            mode="lines+markers",
                            name=f"{md['label']} ({version_2_display})",
                            line={"color": c_v2, "width": 2.5},
                            marker={"size": 8},
                            legendgroup=md["label"],
                            hovertemplate=(
                                f"<b>{md['label']}</b> — {version_2_display}<br>"
                                "Concurrency: %{x}<br>"
                                "Value: %{y:,.2f}<extra></extra>"
                            ),
                        )
                    )

                # Y-axis unit
                if "tok/sec" in col:
                    y_title = "Tokens / sec"
                elif "latency" in col.lower() or col == "ttft_p95":
                    y_title = "Seconds"
                else:
                    y_title = "Milliseconds"

                fig.update_layout(
                    height=600,
                    xaxis_title="Concurrency",
                    yaxis_title=y_title,
                    margin={"t": 30, "b": 60},
                    hovermode="x unified",
                    legend={
                        "orientation": "v",
                        "yanchor": "top",
                        "y": 1,
                        "xanchor": "left",
                        "x": 1.02,
                        "font": {"size": 11},
                        "itemclick": "toggle",
                        "itemdoubleclick": "toggleothers",
                    },
                    xaxis={
                        "type": "category",
                        "categoryorder": "array",
                        "categoryarray": sorted(
                            {int(c) for md in per_model for c in md["conc"]}
                        ),
                    },
                )
                chart.plotly_chart(
                    fig,
                    use_container_width=True,
                    key=f"dlg_line_{metric_name}",
                    theme=None,
                )

                st.caption(
                    "💡 **Tip:** Click a legend entry to toggle it. "
                    "Double-click to isolate a single trace. "
                    f"Warm colors (reds/oranges) = **{version_1_display}**, "
                    f"cool colors (blues/greens) = **{version_2_display}**."
                )

                if ttft_view is not None:
                    st.caption(
                        f"The chart plots the matched {ttft_view} concurrency levels "
                        "and values used in its geometric mean."
                    )
                elif agg == "geom_mean":
                    conc_str = ", ".join(str(int(c)) for c in sorted(selected_conc_set))
                    st.caption(
                        f"ℹ️ Graph shows all common concurrency levels. "
                        f"Geometric mean uses: {conc_str}."
                    )
                else:
                    st.caption(
                        "ℹ️ Showing data across all common concurrency "
                        "levels between the two versions."
                    )

            # --- Metric comparison buttons ---
            st.markdown(
                "**📊 View detailed graphs** — click any metric to compare across concurrency levels:"
            )
            btn_metrics = list(metrics_config)
            btn_cols = st.columns(len(btn_metrics))
            for i, m_name in enumerate(btn_metrics):
                with btn_cols[i]:
                    short = (
                        "TTFT"
                        if m_name == ttft_metric_name
                        else m_name.replace(" (Geometric Mean)", "")
                    )
                    if st.button(
                        f"📊 {short}",
                        key=f"{key_prefix}_metric_btn_{i}",
                        use_container_width=True,
                        type="primary",
                    ):
                        st.session_state[expanded_key] = True
                        if m_name == ttft_metric_name:
                            st.session_state.pop(ttft_percentile_key, None)
                        _show_metric_dialog(m_name)

            st.markdown("")

            # Add hover tip note above table, aligned right
            st.markdown(
                "<div style='text-align: right;'>"
                "<span style='font-size: 0.85em; color: gray;'>"
                "💡 <b>Tip:</b> Hover over column headers to see detailed descriptions."
                "</span></div>",
                unsafe_allow_html=True,
            )

            # Define column config with help tooltips
            column_config = {
                "Model": st.column_config.TextColumn(
                    "Model",
                    help="Model name with parallelism configuration (TP or DP). When versions use different parallelism, shown as V1 → V2.",
                ),
                "Output Throughput (Geometric Mean)": st.column_config.TextColumn(
                    "Output Throughput (Geometric Mean)",
                    help="Geometric mean of output tok/sec across selected concurrency levels",
                ),
                "Total Throughput (Geometric Mean)": st.column_config.TextColumn(
                    "Total Throughput (Geometric Mean)",
                    help="Geometric mean of total (input + output) tok/sec across selected concurrency levels",
                ),
                "End-to-End Latency (Geometric Mean)": st.column_config.TextColumn(
                    "End-to-End Latency (Geometric Mean)",
                    help="Geometric mean of request latency median across selected concurrency levels",
                ),
                "TTFT P95 (Geometric Mean)": st.column_config.TextColumn(
                    "TTFT P95 (Geometric Mean)",
                    help="TTFT P95 geometric mean delta across selected matched levels. The color uses both P50 and P95. Open the TTFT dialog for the criteria and review reasons.",
                ),
                "ITL P95 (Geometric Mean)": st.column_config.TextColumn(
                    "ITL P95 (Geometric Mean)",
                    help="Geometric mean of Inter-Token Latency (P95) across all concurrency levels",
                ),
                "TTFT Median (Geometric Mean)": st.column_config.TextColumn(
                    "TTFT Median (Geometric Mean)",
                    help="Geometric mean of Time-to-First-Token (Median) across selected concurrency levels (AIC mode)",
                ),
                "TPOT Median (Geometric Mean)": st.column_config.TextColumn(
                    "TPOT Median (Geometric Mean)",
                    help="Geometric mean of Time-per-Output-Token (Median) across selected concurrency levels (AIC mode)",
                ),
            }

            # Display the table with column tooltips
            st.dataframe(
                summary_df,
                use_container_width=True,
                hide_index=True,
                column_config=column_config,
            )

            csv_data = summary_df.to_csv(index=False).encode("utf-8")
            _raw = f"compare_{version_1_display}_vs_{version_2_display}_{selected_accelerator}_{profile_short}"
            safe_name = (
                _raw.replace("/", "-")
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
            )
            st.download_button(
                label="📥 Download Table as CSV",
                data=csv_data,
                file_name=f"{safe_name}.csv",
                mime="text/csv",
                key="compare_versions_csv_download",
            )

            # Legend
            st.markdown("---")
            st.markdown(
                f"**Legend:** "
                f"🟢 {version_1_display} performs better than {version_2_display} | "
                f"🔴 {version_1_display} performs worse than {version_2_display} | "
                f"🟡 Similar Performance (within threshold: P50 ±{P50_THRESHOLD_PCT:.0f}%, P95 ±{P95_THRESHOLD_PCT:.0f}%)"
            )

            if ttft_results:
                st.caption(
                    "For TTFT, 🟡 Review marks a change that falls short of the combined "
                    "P50/P95 criteria. Open the TTFT dialog for details."
                )

            # Show only source rows represented by the model/config pairs in the
            # comparison table, using the same latest-run slices as its metrics.
            filtered_data_concurrencies = selected_conc_set | (
                {1} if 1 in all_common_concurrencies_sorted else set()
            )
            filtered_data = build_compare_filtered_rows(
                df_v1,
                df_v2,
                comparison_pairs,
                _slice_by_config,
                filtered_data_concurrencies,
                label_1=compare_label_1,
                label_2=compare_label_2,
            )
            filtered_data = add_observability_links(
                filtered_data, MLFLOW_BASE_URL, MLFLOW_WORKSPACE
            )

            for internal_column in ("mlflow_run_id", "mlflow_experiment_id"):
                if internal_column in filtered_data.columns:
                    filtered_data = filtered_data.drop(columns=[internal_column])

            sort_columns = [
                column
                for column in (
                    "model",
                    "version",
                    "label",
                    "intended concurrency",
                )
                if column in filtered_data.columns
            ]
            if sort_columns:
                filtered_data = filtered_data.sort_values(sort_columns).reset_index(
                    drop=True
                )

            display_columns = filtered_data.columns.tolist()
            if "label" in display_columns and "version" in display_columns:
                display_columns.remove("label")
                display_columns.insert(display_columns.index("version") + 1, "label")
            if "grafana_metrics_link" in display_columns:
                display_columns.remove("grafana_metrics_link")
                insert_after = "TP" if "TP" in display_columns else "label"
                insert_index = (
                    display_columns.index(insert_after) + 1
                    if insert_after in display_columns
                    else len(display_columns)
                )
                display_columns.insert(insert_index, "grafana_metrics_link")
            if "mlflow_link" in display_columns:
                display_columns.remove("mlflow_link")
                grafana_index = (
                    display_columns.index("grafana_metrics_link") + 1
                    if "grafana_metrics_link" in display_columns
                    else len(display_columns)
                )
                display_columns.insert(grafana_index, "mlflow_link")
            filtered_data = filtered_data[display_columns]

            filtered_data_column_config = {
                "run": st.column_config.TextColumn(
                    "run",
                    help="Unique identifier combining accelerator, model, and TP configuration",
                    pinned=True,
                ),
                "version": st.column_config.TextColumn(
                    "version",
                    help="Inference server version for this benchmark run",
                    pinned=True,
                ),
                "label": st.column_config.TextColumn(
                    "Label",
                    help="Selected benchmark label for this release.",
                    pinned=True,
                ),
                "intended concurrency": st.column_config.NumberColumn(
                    "intended concurrency",
                    help="Target concurrency level for this benchmark run",
                    pinned=True,
                ),
                "grafana_metrics_link": st.column_config.LinkColumn(
                    "Grafana Metrics",
                    help="Open the Grafana dashboard for this benchmark run.",
                    display_text="View Metrics 📊",
                ),
                "mlflow_link": st.column_config.LinkColumn(
                    "MLflow",
                    help="Open the MLflow artifacts for this benchmark run.",
                    display_text="View Run 🧪",
                ),
            }

            st.markdown("---")
            st.markdown("### 📋 Filtered Data")
            st.caption(
                f"{len(filtered_data):,} rows match the selected Compare Versions filters."
            )
            if 1 in filtered_data_concurrencies and 1 not in selected_conc_set:
                st.caption(
                    "Concurrency 1 rows are included in this table when available; "
                    "they are excluded from the geometric mean unless selected."
                )
            st.dataframe(
                filtered_data,
                use_container_width=True,
                hide_index=True,
                column_config=filtered_data_column_config,
                row_height=38,
            )
            st.download_button(
                label="📥 Download Filtered Data as CSV",
                data=filtered_data.to_csv(index=False).encode("utf-8"),
                file_name="compare_versions_filtered_data.csv",
                mime="text/csv",
                key="compare_versions_filtered_data_csv_download",
            )
        else:
            st.info("No comparison data available for the selected filters.")

        # Sync Compare Versions filters to URL (runs inside @st.fragment)
        _cv_url_params = {}
        _cv_keys = {
            "cv_v1": version_1_key,
            "cv_v1_label": version_1_label_key,
            "cv_v2": version_2_key,
            "cv_v2_label": version_2_label_key,
            "cv_gpu": accelerator_key,
            "cv_profile": profile_key,
        }
        for url_key, ss_key in _cv_keys.items():
            val = st.session_state.get(ss_key)
            if val is not None:
                _cv_url_params[url_key] = str(val)
        cv_v1 = st.session_state.get(version_1_key)
        cv_v1_label = st.session_state.get(version_1_label_key)
        cv_v2 = st.session_state.get(version_2_key)
        cv_v2_label = st.session_state.get(version_2_label_key)
        cv_gpu = st.session_state.get(accelerator_key)
        cv_prof = st.session_state.get(profile_key)
        if all([cv_v1, cv_v1_label, cv_v2, cv_v2_label, cv_gpu, cv_prof]):
            conc_key = (
                f"{key_prefix}_conc_{cv_v1}_{cv_v1_label}_{cv_v2}_"
                f"{cv_v2_label}_{cv_gpu}_{cv_prof}"
            )
            conc_val = st.session_state.get(conc_key)
            if conc_val is not None and isinstance(conc_val, list):
                _cv_url_params["cv_conc"] = ",".join(map(str, conc_val))
        with contextlib.suppress(Exception):
            st.query_params.update(_cv_url_params)


@st.fragment
def render_compare_configurations_section(
    filtered_df, selected_profile, use_expander=True
):
    """⚖️ Compare Configurations Section - Compare two configurations across multiple metrics (Custom ISL/OSL only)."""
    if selected_profile != "Custom ISL/OSL":
        return

    if use_expander:
        if "compare_configs_expanded" not in st.session_state:
            st.session_state.compare_configs_expanded = False
        ctx = st.expander(
            "⚖️ Compare Configurations",
            expanded=st.session_state.compare_configs_expanded,
        )
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        if not use_expander:
            st.subheader("⚖️ Compare Configurations")
        st.markdown(
            "💡 **Compare performance between two configurations across all versions and metrics.**"
        )

        _cfg_cols = ["model", "dataset", "spec_decoding", "prefix_caching", "turns"]
        _cfg_df = (
            filtered_df[_cfg_cols]
            .fillna("")
            .drop_duplicates()
            .sort_values(_cfg_cols)
            .reset_index(drop=True)
        )

        def _cfg_label(row):
            short = row["model"].split("/")[-1] if "/" in row["model"] else row["model"]
            parts = [short]
            if row["dataset"]:
                parts.append(row["dataset"])
            if row["spec_decoding"]:
                parts.append(f"SD={row['spec_decoding']}")
            if row["prefix_caching"]:
                parts.append(f"PC={row['prefix_caching']}")
            if row["turns"] > 1:
                parts.append(f"{row['turns']}T")
            return " | ".join(parts)

        _cfg_df["_label"] = _cfg_df.apply(_cfg_label, axis=1)
        config_labels = _cfg_df["_label"].tolist()
        label_to_tuple = {
            row["_label"]: (
                row["model"],
                row["dataset"],
                row["spec_decoding"],
                row["prefix_caching"],
                row["turns"],
            )
            for _, row in _cfg_df.iterrows()
        }

        if len(config_labels) < 2:
            st.warning(
                "⚠️ Need at least 2 configurations in the filtered data to compare. "
                "Please adjust your filters."
            )
            return

        col1, col2 = st.columns(2)

        with col1:
            config_1 = st.selectbox(
                "Select Config 1 (Baseline)",
                options=config_labels,
                index=0,
                key="compare_configs_c1",
                on_change=keep_expander_open,
                args=("compare_configs_expanded",),
            )

        with col2:
            config_2_options = [c for c in config_labels if c != config_1]
            config_2 = (
                st.selectbox(
                    "Select Config 2 (Comparison)",
                    options=config_2_options,
                    index=0 if config_2_options else None,
                    key="compare_configs_c2",
                    on_change=keep_expander_open,
                    args=("compare_configs_expanded",),
                )
                if config_2_options
                else None
            )

        if not config_2:
            st.warning("⚠️ Please select a second configuration to compare.")
            return

        def _filter_by_config(src_df, cfg_tuple):
            model, dataset, spec_dec, pref_cache, turns = cfg_tuple
            mask = src_df["model"] == model
            mask &= src_df["dataset"].fillna("") == dataset
            mask &= src_df["spec_decoding"].fillna("") == spec_dec
            mask &= src_df["prefix_caching"].fillna("") == pref_cache
            mask &= src_df["turns"] == turns
            return src_df[mask].copy()

        cfg1_tuple = label_to_tuple[config_1]
        cfg2_tuple = label_to_tuple[config_2]
        df_m1 = _filter_by_config(filtered_df, cfg1_tuple)
        df_m2 = _filter_by_config(filtered_df, cfg2_tuple)

        if df_m1.empty or df_m2.empty:
            st.warning(
                "⚠️ No data available for one of the selected configurations with the current filters."
            )
            return

        # Find common version+TP combinations between both models
        m1_version_tp = set(zip(df_m1["version"].tolist(), df_m1["TP"].tolist()))
        m2_version_tp = set(zip(df_m2["version"].tolist(), df_m2["TP"].tolist()))
        common_version_tp = sorted(m1_version_tp.intersection(m2_version_tp))

        if not common_version_tp:
            st.warning(
                "⚠️ No common version+TP combinations found between the two models "
                "with the current filters."
            )
            return

        # Collect the union of all common concurrency levels across version+TP combos
        all_common_concurrencies: set = set()
        for version, tp in common_version_tp:
            m1_conc = set(
                df_m1[(df_m1["version"] == version) & (df_m1["TP"] == tp)][
                    "intended concurrency"
                ]
                .dropna()
                .unique()
            )
            m2_conc = set(
                df_m2[(df_m2["version"] == version) & (df_m2["TP"] == tp)][
                    "intended concurrency"
                ]
                .dropna()
                .unique()
            )
            all_common_concurrencies.update(m1_conc.intersection(m2_conc))

        all_common_concurrencies_sorted = sorted(
            int(c) for c in all_common_concurrencies
        )

        if all_common_concurrencies_sorted:
            conc_key = f"compare_configs_conc_{config_1}_{config_2}"
            default_concurrencies = [
                c for c in all_common_concurrencies_sorted if c > 1
            ]
            selected_concurrencies = st.multiselect(
                "Select Concurrency Level(s) for Geometric Mean",
                options=all_common_concurrencies_sorted,
                default=default_concurrencies or all_common_concurrencies_sorted,
                key=conc_key,
                on_change=keep_expander_open,
                args=("compare_configs_expanded",),
                help=(
                    "Choose which concurrency levels to include in geometric mean calculations. "
                    "Only concurrency levels common to both models are shown. "
                    "Concurrency 1 is excluded by default when other common levels are available. "
                    "Peak throughput always uses all available concurrency levels."
                ),
            )
            if not selected_concurrencies:
                st.warning("⚠️ Please select at least one concurrency level.")
                return
            selected_conc_set = set(selected_concurrencies)
            st.caption(
                f"ℹ️ Geometric mean metrics use concurrency levels: "
                f"{', '.join(str(c) for c in sorted(selected_concurrencies))} "
                f"(C=1 excluded by default when other common levels are available). "
                f"Peak throughput uses all common concurrency levels."
            )
        else:
            selected_conc_set = set()

        def _diff_label(cfg_tuple, other_tuple):
            """Build a short label highlighting what differs from the other config."""
            model, dataset, spec_dec, pref_cache = cfg_tuple
            o_model, o_dataset, o_spec_dec, o_pref_cache = other_tuple
            short = model.split("/")[-1] if "/" in model else model
            parts = [short] if model != o_model else []
            if dataset and dataset != o_dataset:
                parts.append(dataset)
            if spec_dec and spec_dec != o_spec_dec:
                parts.append(f"SD={spec_dec}")
            if pref_cache and pref_cache != o_pref_cache:
                parts.append(f"PC={pref_cache}")
            if not parts:
                parts = [short]
            return " | ".join(parts)

        config_1_short = _diff_label(cfg1_tuple, cfg2_tuple)
        config_2_short = _diff_label(cfg2_tuple, cfg1_tuple)

        title_col, popover_col = st.columns([5, 1])
        with title_col:
            st.markdown(f"### Comparing: {config_1_short} vs {config_2_short}")
        with popover_col:
            with st.popover("ℹ️ How are these calculated?"):
                st.markdown(f"""
                **Geometric Mean Change Calculation:**

                *Step 1: Convert % changes to Growth Factors*
                - Formula: `growth_factor = 1 + (% change / 100)`

                *Step 2: Compute Geometric Mean of Growth Factors*
                - Multiply all growth factors together, then take the nth root

                *Step 3: Convert back to % change*
                - Formula: `geom_mean_% = (geom_mean_factor - 1) x 100`

                *Why use Geometric Mean?*
                - Arithmetic mean of +100% and -50% = +25% (misleading!)
                - Geometric mean: (2.0 x 0.5)^0.5 - 1 = 0% (correct)
                - Better for ratios/percentages because it respects multiplicative relationships

                **Peak Change Calculation:**
                - **For Throughput**: `((Model 1 Max - Model 2 Max) / Model 2 Max) x 100`
                - **For Latency**: Compares latency values at the concurrency where max throughput occurs

                **How to Interpret:**
                - **+X%** means Model 1's metric value is X% **higher** than Model 2's
                - **-X%** means Model 1's metric value is X% **lower** than Model 2's

                | Metric Type | +X% means | -X% means |
                |-------------|-----------|-----------|
                | **Throughput** | M1 is X% faster | M1 is X% slower |
                | **Latency** | M1 is X% slower | M1 is X% faster |

                **Status:** 🟢 Better (beyond threshold) | 🟡 Similar (within threshold: P50 ±{P50_THRESHOLD_PCT:.0f}%, P95 ±{P95_THRESHOLD_PCT:.0f}%) | 🔴 Worse (beyond threshold)
                    """)

        st.markdown(f"**Comparing:** {config_1_short} vs {config_2_short}")

        metrics_config = {
            "Peak Output Throughput": {
                "column": "output_tok/sec",
                "aggregation": "peak",
                "higher_is_better": True,
                "show_concurrency": True,
            },
            "Output Throughput (Geometric Mean)": {
                "column": "output_tok/sec",
                "aggregation": "geom_mean",
                "higher_is_better": True,
                "show_concurrency": False,
            },
            "Total Throughput (Geometric Mean)": {
                "column": "total_tok/sec",
                "aggregation": "geom_mean",
                "higher_is_better": True,
                "show_concurrency": False,
            },
            "End-to-End Latency (Geometric Mean)": {
                "column": "request_latency_median",
                "aggregation": "geom_mean",
                "higher_is_better": False,
                "show_concurrency": False,
            },
            "TTFT P95 (Geometric Mean)": {
                "column": "ttft_p95",
                "aggregation": "geom_mean",
                "higher_is_better": False,
                "show_concurrency": False,
            },
            "ITL P95 (Geometric Mean)": {
                "column": "itl_p95",
                "aggregation": "geom_mean",
                "higher_is_better": False,
                "show_concurrency": False,
            },
        }

        get_comparison_result = compare_two_datasets

        # Check for duplicate rows (same model/version/TP/concurrency)
        dup_warnings = []
        for _label, df_check, name in [
            ("Model 1", df_m1, config_1_short),
            ("Model 2", df_m2, config_2_short),
        ]:
            for version, tp in common_version_tp:
                subset = df_check[
                    (df_check["version"] == version) & (df_check["TP"] == tp)
                ]
                conc_counts = subset["intended concurrency"].value_counts()
                dups = conc_counts[conc_counts > 1]
                if not dups.empty:
                    tp_s = f"TP={int(tp)}" if pd.notna(tp) else ""
                    conc_list = ", ".join(str(int(c)) for c in sorted(dups.index))
                    dup_warnings.append(
                        f"**{name}** ({version} {tp_s}): duplicate rows at "
                        f"concurrency {conc_list}"
                    )
        if dup_warnings:
            st.warning(
                "⚠️ **Duplicate data rows detected** — geometric mean results may be "
                "skewed. Consider removing duplicates from the CSV.\n\n"
                + "\n".join(f"- {w}" for w in dup_warnings)
            )

        # Build summary table data
        summary_data = []

        for version, tp in common_version_tp:
            v_m1_data = df_m1[(df_m1["version"] == version) & (df_m1["TP"] == tp)]
            v_m2_data = df_m2[(df_m2["version"] == version) & (df_m2["TP"] == tp)]

            tp_str = f"(TP={int(tp)})" if pd.notna(tp) else ""
            row_data = {"Version": f"{version} {tp_str}"}

            for metric_name, metric_config in metrics_config.items():
                pct_diff, m1_better, m1_peak, m2_peak, is_similar = (
                    get_comparison_result(
                        v_m1_data, v_m2_data, metric_config, selected_conc_set
                    )
                )

                if pct_diff is None:
                    row_data[metric_name] = "N/A"
                else:
                    sign = "+" if pct_diff > 0 else ""
                    if metric_config["show_concurrency"] and m1_peak is not None:
                        cell_text = (
                            f"{config_1_short} ({sign}{pct_diff:.1f}%) "
                            f"peak@{m1_peak} vs {m2_peak}"
                        )
                    else:
                        cell_text = f"{config_1_short} ({sign}{pct_diff:.1f}%)"

                    if is_similar:
                        color = "🟡"
                    elif m1_better:
                        color = "🟢"
                    else:
                        color = "🔴"

                    row_data[metric_name] = f"{color} {cell_text}"

            summary_data.append(row_data)

        if summary_data:
            summary_df = pd.DataFrame(summary_data)

            # --- Metric comparison dialog (popup) ---
            @st.dialog("Configuration Comparison — Metric Details", width="large")
            def _show_config_metric_dialog(metric_name):
                """Render a popup with interactive line graphs."""
                mcfg = metrics_config[metric_name]
                col = mcfg["column"]
                agg = mcfg["aggregation"]

                display_title = metric_name.replace(" (Geometric Mean)", "").replace(
                    " (Peak)", ""
                )
                st.markdown(f"#### {display_title} vs Concurrency")
                st.markdown(f"**{config_1_short}** vs **{config_2_short}**")

                _palette_m1 = [
                    "#EF553B",
                    "#FF7F0E",
                    "#D62728",
                    "#E377C2",
                    "#FF6692",
                    "#FFA15A",
                    "#FECB52",
                    "#F0027F",
                    "#BF5B17",
                    "#E6550D",
                    "#FD8D3C",
                    "#FDAE6B",
                    "#FC4E2A",
                    "#FB6A4A",
                    "#CB181D",
                    "#EF3B2C",
                ]
                _palette_m2 = [
                    "#636EFA",
                    "#1F77B4",
                    "#00CC96",
                    "#19D3F3",
                    "#AB63FA",
                    "#17BECF",
                    "#2CA02C",
                    "#7F7F7F",
                    "#386CB0",
                    "#3690C0",
                    "#74C476",
                    "#9E9AC8",
                    "#6A51A3",
                    "#807DBA",
                    "#0570B0",
                    "#4292C6",
                ]

                per_version = []
                for v, tp in common_version_tp:
                    tp_s = f" (TP={int(tp)})" if pd.notna(tp) else ""
                    lbl = f"{v}{tp_s}"

                    d1 = df_m1[(df_m1["version"] == v) & (df_m1["TP"] == tp)]
                    d2 = df_m2[(df_m2["version"] == v) & (df_m2["TP"] == tp)]

                    c1 = set(d1["intended concurrency"].dropna().unique())
                    c2 = set(d2["intended concurrency"].dropna().unique())
                    cc = c1.intersection(c2)
                    if not cc:
                        continue

                    d1c = d1[d1["intended concurrency"].isin(cc)]
                    d2c = d2[d2["intended concurrency"].isin(cc)]

                    cc_sorted = sorted(cc)
                    m1_by_c, m2_by_c = [], []
                    for c in cc_sorted:
                        r1 = d1c[d1c["intended concurrency"] == c][col].values
                        r2 = d2c[d2c["intended concurrency"] == c][col].values
                        m1_by_c.append(float(r1[0]) if len(r1) > 0 else None)
                        m2_by_c.append(float(r2[0]) if len(r2) > 0 else None)

                    if not any(v is not None for v in m1_by_c) and not any(
                        v is not None for v in m2_by_c
                    ):
                        continue

                    per_version.append(
                        {
                            "label": lbl,
                            "conc": cc_sorted,
                            "m1": m1_by_c,
                            "m2": m2_by_c,
                        }
                    )

                if not per_version:
                    st.warning("No data available for this metric.")
                    return

                # Convert TTFT P95 from ms → seconds
                if col == "ttft_p95":
                    for md in per_version:
                        md["m1"] = [
                            v / 1000 if v is not None else None for v in md["m1"]
                        ]
                        md["m2"] = [
                            v / 1000 if v is not None else None for v in md["m2"]
                        ]

                fig = go.Figure()
                for idx, md in enumerate(per_version):
                    c_m1 = _palette_m1[idx % len(_palette_m1)]
                    c_m2 = _palette_m2[idx % len(_palette_m2)]
                    x_vals = [int(c) for c in md["conc"]]

                    fig.add_trace(
                        go.Scatter(
                            x=x_vals,
                            y=md["m1"],
                            mode="lines+markers",
                            name=f"{md['label']} ({config_1_short})",
                            line={"color": c_m1, "width": 2.5},
                            marker={"size": 8},
                            legendgroup=md["label"],
                            hovertemplate=(
                                f"<b>{md['label']}</b> — {config_1_short}<br>"
                                "Concurrency: %{x}<br>"
                                "Value: %{y:,.2f}<extra></extra>"
                            ),
                        )
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=x_vals,
                            y=md["m2"],
                            mode="lines+markers",
                            name=f"{md['label']} ({config_2_short})",
                            line={"color": c_m2, "width": 2.5},
                            marker={"size": 8},
                            legendgroup=md["label"],
                            hovertemplate=(
                                f"<b>{md['label']}</b> — {config_2_short}<br>"
                                "Concurrency: %{x}<br>"
                                "Value: %{y:,.2f}<extra></extra>"
                            ),
                        )
                    )

                if "tok/sec" in col:
                    y_title = "Tokens / sec"
                elif "latency" in col.lower() or col == "ttft_p95":
                    y_title = "Seconds"
                else:
                    y_title = "Milliseconds"

                fig.update_layout(
                    height=600,
                    xaxis_title="Concurrency",
                    yaxis_title=y_title,
                    margin={"t": 30, "b": 60},
                    hovermode="x unified",
                    legend={
                        "orientation": "v",
                        "yanchor": "top",
                        "y": 1,
                        "xanchor": "left",
                        "x": 1.02,
                        "font": {"size": 11},
                        "itemclick": "toggle",
                        "itemdoubleclick": "toggleothers",
                    },
                    xaxis={
                        "type": "category",
                        "categoryorder": "array",
                        "categoryarray": sorted(
                            {int(c) for md in per_version for c in md["conc"]}
                        ),
                    },
                )
                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key=f"cmp_configs_dlg_line_{metric_name}",
                    theme=None,
                )

                st.caption(
                    "💡 **Tip:** Click a legend entry to toggle it. "
                    "Double-click to isolate a single trace. "
                    f"Warm colors (reds/oranges) = **{config_1_short}**, "
                    f"cool colors (blues/greens) = **{config_2_short}**."
                )

                if agg == "geom_mean":
                    conc_str = ", ".join(str(int(c)) for c in sorted(selected_conc_set))
                    st.caption(
                        f"ℹ️ Graph shows all common concurrency levels. "
                        f"Geometric mean uses: {conc_str}."
                    )
                else:
                    st.caption(
                        "ℹ️ Showing data across all common concurrency "
                        "levels between the two models."
                    )

            # --- Metric comparison buttons ---
            st.markdown(
                "**📊 Click a metric below to open a detailed comparison popup:**"
            )
            btn_metrics = [m for m in metrics_config if m != "Peak Output Throughput"]
            btn_cols = st.columns(len(btn_metrics))
            for i, m_name in enumerate(btn_metrics):
                with btn_cols[i]:
                    short = m_name.replace(" (Geometric Mean)", "").replace(
                        "Throughput", "Throughput"
                    )
                    if st.button(
                        f"📊 {short}",
                        key=f"cmp_configs_btn_{i}",
                        use_container_width=True,
                    ):
                        st.session_state.compare_configs_expanded = True
                        _show_config_metric_dialog(m_name)

            st.markdown("")

            st.markdown(
                "<div style='text-align: right;'>"
                "<span style='font-size: 0.85em; color: gray;'>"
                "💡 <b>Tip:</b> Hover over column headers to see detailed descriptions."
                "</span></div>",
                unsafe_allow_html=True,
            )

            column_config = {
                "Version": st.column_config.TextColumn(
                    "Version",
                    help="Version with tensor parallelism (TP) configuration",
                ),
                "Peak Output Throughput": st.column_config.TextColumn(
                    "Peak Output Throughput",
                    help="Maximum output tokens/sec achieved. Shows peak concurrency for M1 vs M2 (e.g. peak@200 vs 100).",
                ),
                "Output Throughput (Geometric Mean)": st.column_config.TextColumn(
                    "Output Throughput (Geometric Mean)",
                    help="Geometric mean of output tok/sec across selected concurrency levels",
                ),
                "Total Throughput (Geometric Mean)": st.column_config.TextColumn(
                    "Total Throughput (Geometric Mean)",
                    help="Geometric mean of total (input + output) tok/sec across selected concurrency levels",
                ),
                "End-to-End Latency (Geometric Mean)": st.column_config.TextColumn(
                    "End-to-End Latency (Geometric Mean)",
                    help="Geometric mean of request latency median across selected concurrency levels",
                ),
                "TTFT P95 (Geometric Mean)": st.column_config.TextColumn(
                    "TTFT P95 (Geometric Mean)",
                    help="Geometric mean of Time-to-First-Token (P95) across selected concurrency levels",
                ),
                "ITL P95 (Geometric Mean)": st.column_config.TextColumn(
                    "ITL P95 (Geometric Mean)",
                    help="Geometric mean of Inter-Token Latency (P95) across selected concurrency levels",
                ),
            }

            st.dataframe(
                summary_df,
                use_container_width=True,
                hide_index=True,
                column_config=column_config,
            )

            st.markdown("---")
            st.markdown(
                f"**Legend:** "
                f"🟢 {config_1_short} performs better than {config_2_short} | "
                f"🔴 {config_1_short} performs worse than {config_2_short} | "
                f"🟡 Similar Performance (within threshold: P50 ±{P50_THRESHOLD_PCT:.0f}%, P95 ±{P95_THRESHOLD_PCT:.0f}%)"
            )

            # Detailed version+TP comparison sections
            st.markdown("---")
            st.markdown("### 📋 Detailed Version Comparisons")
            st.markdown("*Click on a version to see detailed metrics comparison*")

            for idx, (version, tp) in enumerate(common_version_tp, 1):
                v_m1_data = df_m1[(df_m1["version"] == version) & (df_m1["TP"] == tp)]
                v_m2_data = df_m2[(df_m2["version"] == version) & (df_m2["TP"] == tp)]

                tp_val = int(tp) if pd.notna(tp) else "N/A"

                m1_concurrencies = set(
                    v_m1_data["intended concurrency"].dropna().unique()
                )
                m2_concurrencies = set(
                    v_m2_data["intended concurrency"].dropna().unique()
                )
                common_conc = m1_concurrencies.intersection(m2_concurrencies)

                if not common_conc:
                    continue

                m1_common = v_m1_data[
                    v_m1_data["intended concurrency"].isin(common_conc)
                ]
                m2_common = v_m2_data[
                    v_m2_data["intended concurrency"].isin(common_conc)
                ]

                m1_peak_idx = m1_common["output_tok/sec"].idxmax()
                m2_peak_idx = m2_common["output_tok/sec"].idxmax()

                m1_peak_throughput = m1_common.loc[m1_peak_idx, "output_tok/sec"]
                m2_peak_throughput = m2_common.loc[m2_peak_idx, "output_tok/sec"]
                m1_peak_conc = int(m1_common.loc[m1_peak_idx, "intended concurrency"])
                m2_peak_conc = int(m2_common.loc[m2_peak_idx, "intended concurrency"])

                m1_total_throughput = m1_common.loc[m1_peak_idx, "total_tok/sec"]
                m2_total_throughput = m2_common.loc[m2_peak_idx, "total_tok/sec"]

                m1_e2e_latency = m1_common.loc[m1_peak_idx, "request_latency_median"]
                m2_e2e_latency = m2_common.loc[m2_peak_idx, "request_latency_median"]

                m1_ttft = m1_common.loc[m1_peak_idx, "ttft_p95"]
                m2_ttft = m2_common.loc[m2_peak_idx, "ttft_p95"]

                m1_itl = m1_common.loc[m1_peak_idx, "itl_p95"]
                m2_itl = m2_common.loc[m2_peak_idx, "itl_p95"]

                def format_value(val, unit="", decimals=0, round_up=False):
                    """Format a numeric value with optional unit."""
                    if pd.isna(val):
                        return "N/A"
                    if round_up:
                        import math

                        if decimals == 0:
                            return f"~{int(math.ceil(val)):,}{unit}"
                        else:
                            factor = 10**decimals
                            rounded_val = math.ceil(val * factor) / factor
                            return f"~{rounded_val:,.{decimals}f}{unit}"
                    if decimals == 0:
                        return f"~{int(val):,}{unit}"
                    return f"~{val:,.{decimals}f}{unit}"

                def get_winner_text(
                    m1_val, m2_val, higher_is_better, metric_name, column
                ):
                    """Generate winner text for a metric."""
                    if pd.isna(m1_val) or pd.isna(m2_val) or m2_val == 0:
                        return "N/A"

                    pct_diff = ((m1_val - m2_val) / m2_val) * 100
                    threshold = pct_threshold_for_column(column)

                    if higher_is_better:
                        if pct_diff > threshold:
                            return f"{config_1_short} has +{abs(pct_diff):.1f}% higher {metric_name}"
                        elif pct_diff < -threshold:
                            return f"{config_2_short} has +{abs(pct_diff):.1f}% higher {metric_name}"
                        else:
                            return f"Similar (~{abs(pct_diff):.1f}% difference)"
                    else:
                        if pct_diff < -threshold:
                            return f"{config_1_short} has {abs(pct_diff):.1f}% lower {metric_name}"
                        elif pct_diff > threshold:
                            return f"{config_2_short} has {abs(pct_diff):.1f}% lower {metric_name}"
                        else:
                            return f"Similar (~{abs(pct_diff):.1f}% difference)"

                with st.expander(f"{idx}. {version} (TP={tp_val})"):
                    detail_rows = [
                        {
                            "Metric": "Peak Output Throughput (output tok/s)",
                            config_1_short: f"{format_value(m1_peak_throughput)} tok/s at {m1_peak_conc} concurrent users",
                            config_2_short: f"{format_value(m2_peak_throughput)} tok/s at {m2_peak_conc} concurrent users",
                            "Difference/Winner": get_winner_text(
                                m1_peak_throughput,
                                m2_peak_throughput,
                                True,
                                "peak output throughput",
                                "output_tok/sec",
                            ),
                        },
                        {
                            "Metric": "Total Throughput (input + output tok/s)",
                            config_1_short: f"{format_value(m1_total_throughput)} tok/s at {m1_peak_conc} concurrent users",
                            config_2_short: f"{format_value(m2_total_throughput)} tok/s at {m2_peak_conc} concurrent users",
                            "Difference/Winner": get_winner_text(
                                m1_total_throughput,
                                m2_total_throughput,
                                True,
                                "total throughput",
                                "total_tok/sec",
                            ),
                        },
                        {
                            "Metric": "Median E2E Latency at Peak Throughput",
                            config_1_short: f"{format_value(m1_e2e_latency, 's', 0, round_up=True)}",
                            config_2_short: f"{format_value(m2_e2e_latency, 's', 0, round_up=True)}",
                            "Difference/Winner": get_winner_text(
                                m1_e2e_latency,
                                m2_e2e_latency,
                                False,
                                "E2E latency",
                                "request_latency_median",
                            ),
                        },
                        {
                            "Metric": "TTFT P95 at Peak Throughput",
                            config_1_short: f"{format_value(m1_ttft / 1000, 's', 2, round_up=True)}"
                            if pd.notna(m1_ttft)
                            else "N/A",
                            config_2_short: f"{format_value(m2_ttft / 1000, 's', 2, round_up=True)}"
                            if pd.notna(m2_ttft)
                            else "N/A",
                            "Difference/Winner": get_winner_text(
                                m1_ttft, m2_ttft, False, "P95 TTFT", "ttft_p95"
                            ),
                        },
                        {
                            "Metric": "ITL P95 at Peak Throughput",
                            config_1_short: f"{format_value(m1_itl, 'ms', 0, round_up=True)}",
                            config_2_short: f"{format_value(m2_itl, 'ms', 0, round_up=True)}",
                            "Difference/Winner": get_winner_text(
                                m1_itl, m2_itl, False, "P95 ITL", "itl_p95"
                            ),
                        },
                    ]

                    detail_df = pd.DataFrame(detail_rows)
                    st.dataframe(
                        detail_df,
                        use_container_width=True,
                        hide_index=True,
                    )
        else:
            st.info("No comparison data available for the selected filters.")


@st.fragment
def render_model_performance_comparison_section(
    filtered_df, accelerator_color_map, use_expander=True
):
    """🏆 Model Performance Comparison Section - Complete functionality with SLO analysis from original."""
    if use_expander:
        if "model_comparison_expanded" not in st.session_state:
            st.session_state.model_comparison_expanded = False
        ctx = st.expander(
            "🏆 Model Performance Comparison",
            expanded=st.session_state.model_comparison_expanded,
        )
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        # Get available concurrency levels from the data
        available_concurrencies = sorted(
            int(x)
            for x in filtered_df["intended concurrency"].dropna().unique().tolist()
        )

        if not available_concurrencies:
            if not use_expander:
                st.subheader("🏆 Model Performance Comparison")
            st.warning("⚠️ No concurrency data available in the selected filters.")
            return

        # Header row with concurrency dropdown inline
        header_col, spacer, dropdown_col = st.columns([3, 2, 1.5])
        with header_col:
            if not use_expander:
                st.subheader("🏆 Model Performance Comparison")
        with dropdown_col:
            if (
                "model_comparison_concurrency" in st.session_state
                and st.session_state["model_comparison_concurrency"]
                not in available_concurrencies
            ):
                del st.session_state["model_comparison_concurrency"]
            selected_concurrency = st.selectbox(
                "Concurrency",
                options=available_concurrencies,
                index=(
                    available_concurrencies.index(100)
                    if 100 in available_concurrencies
                    else 0
                ),
                key="model_comparison_concurrency",
                on_change=keep_expander_open,
                args=("model_comparison_expanded",),
            )
        st.caption(
            "💡 Click on the full screen view (⛶) of any graph to get a detailed view. "
            f"Comparing at **Concurrency Level {selected_concurrency}** for fair comparison. "
            "Use the dropdown above to select a different concurrency level."
        )

        def get_performance_at_fixed_concurrency(group, target_concurrency):
            """Get performance metrics at a fixed concurrency level for fair comparison."""
            # Filter to only the target concurrency level
            concurrency_filtered = group[
                group["intended concurrency"] == target_concurrency
            ]

            if concurrency_filtered.empty:
                return pd.Series(
                    {
                        "output_tok/sec": np.nan,
                        "throughput_version": "No Data",
                        "throughput_tp": np.nan,
                        "ttft_p95": np.nan,
                        "ttft_version": "No Data",
                        "ttft_tp": np.nan,
                        "itl_p95": np.nan,
                        "itl_version": "No Data",
                        "itl_tp": np.nan,
                        "efficiency_ratio": np.nan,
                        "efficiency_version": "No Data",
                        "efficiency_tp": np.nan,
                        "error_rate": np.nan,
                        "concurrency_level": target_concurrency,
                    }
                )

            # Find best performance at the target concurrency level
            max_throughput_idx = concurrency_filtered["output_tok/sec"].idxmax()
            max_throughput_row = concurrency_filtered.loc[max_throughput_idx]

            min_ttft_idx = concurrency_filtered["ttft_p95"].idxmin()
            min_ttft_row = concurrency_filtered.loc[min_ttft_idx]

            min_itl_idx = concurrency_filtered["itl_p95"].idxmin()
            min_itl_row = concurrency_filtered.loc[min_itl_idx]

            max_efficiency_idx = concurrency_filtered["efficiency_ratio"].idxmax()
            max_efficiency_row = concurrency_filtered.loc[max_efficiency_idx]

            return pd.Series(
                {
                    "output_tok/sec": max_throughput_row["output_tok/sec"],
                    "throughput_version": max_throughput_row["version"],
                    "throughput_tp": max_throughput_row["TP"],
                    "ttft_p95": min_ttft_row["ttft_p95"],
                    "ttft_version": min_ttft_row["version"],
                    "ttft_tp": min_ttft_row["TP"],
                    "itl_p95": min_itl_row["itl_p95"],
                    "itl_version": min_itl_row["version"],
                    "itl_tp": min_itl_row["TP"],
                    "efficiency_ratio": max_efficiency_row["efficiency_ratio"],
                    "efficiency_version": max_efficiency_row["version"],
                    "efficiency_tp": max_efficiency_row["TP"],
                    "error_rate": concurrency_filtered["error_rate"].mean(),
                    "concurrency_level": target_concurrency,
                }
            )

        def get_optimal_concurrency_performance(
            group,
            itl_threshold=50,
            ttft_threshold=2000,
            percentile_suffix="p95",
            debug_info=None,
        ):
            """Find the best concurrency level that meets PSAP latency SLOs and return performance at that level."""
            itl_col = f"itl_{percentile_suffix}"
            ttft_col = f"ttft_{percentile_suffix}"

            # Filter data that meets latency constraints
            if itl_col in group.columns and ttft_col in group.columns:
                itl_compliant = group[group[itl_col] <= itl_threshold]
                ttft_compliant = group[group[ttft_col] <= ttft_threshold]
                slo_compliant = group[
                    (group[itl_col] <= itl_threshold)
                    & (group[ttft_col] <= ttft_threshold)
                ]

                if debug_info is not None:
                    model_name = group["model"].iloc[0] if len(group) > 0 else "Unknown"
                    accelerator_name = (
                        group["accelerator"].iloc[0] if len(group) > 0 else "Unknown"
                    )
                    debug_info.append(
                        {
                            "model": model_name,
                            "accelerator": accelerator_name,
                            "total_configs": len(group),
                            "itl_compliant_configs": len(itl_compliant),
                            "ttft_compliant_configs": len(ttft_compliant),
                            "both_compliant_configs": len(slo_compliant),
                            f"min_{itl_col}": (
                                group[itl_col].min() if len(group) > 0 else np.nan
                            ),
                            f"min_{ttft_col}": (
                                group[ttft_col].min() if len(group) > 0 else np.nan
                            ),
                        }
                    )
            else:
                return pd.Series(
                    {
                        "output_tok/sec": np.nan,
                        "throughput_version": f"No {percentile_suffix} data available",
                        "throughput_tp": np.nan,
                        "ttft_p95": np.nan,
                        "ttft_version": f"No {percentile_suffix} data available",
                        "ttft_tp": np.nan,
                        "itl_p95": np.nan,
                        "itl_version": f"No {percentile_suffix} data available",
                        "itl_tp": np.nan,
                        "efficiency_ratio": np.nan,
                        "efficiency_version": f"No {percentile_suffix} data available",
                        "efficiency_tp": np.nan,
                        "error_rate": np.nan,
                        "optimal_concurrency": np.nan,
                    }
                )

            if slo_compliant.empty:
                return pd.Series(
                    {
                        "output_tok/sec": np.nan,
                        "throughput_version": "No SLO-compliant data",
                        "throughput_tp": np.nan,
                        "ttft_p95": np.nan,
                        "ttft_version": "No SLO-compliant data",
                        "ttft_tp": np.nan,
                        "itl_p95": np.nan,
                        "itl_version": "No SLO-compliant data",
                        "itl_tp": np.nan,
                        "efficiency_ratio": np.nan,
                        "efficiency_version": "No SLO-compliant data",
                        "efficiency_tp": np.nan,
                        "error_rate": np.nan,
                        "optimal_concurrency": np.nan,
                    }
                )

            # Among SLO-compliant data, find the configuration with highest throughput
            max_throughput_idx = slo_compliant["output_tok/sec"].idxmax()
            best_row = slo_compliant.loc[max_throughput_idx]
            optimal_concurrency = best_row["intended concurrency"]

            # Get all data at this optimal concurrency level for comprehensive metrics
            optimal_concurrency_data = group[
                group["intended concurrency"] == optimal_concurrency
            ]

            # Find best metrics at this concurrency level
            if not optimal_concurrency_data.empty:
                max_throughput_idx = optimal_concurrency_data["output_tok/sec"].idxmax()
                max_throughput_row = optimal_concurrency_data.loc[max_throughput_idx]
                min_ttft_idx = optimal_concurrency_data["ttft_p95"].idxmin()
                min_ttft_row = (
                    optimal_concurrency_data.loc[min_ttft_idx]
                    if pd.notna(min_ttft_idx)
                    else max_throughput_row
                )
                min_itl_idx = optimal_concurrency_data["itl_p95"].idxmin()
                min_itl_row = (
                    optimal_concurrency_data.loc[min_itl_idx]
                    if pd.notna(min_itl_idx)
                    else max_throughput_row
                )
                max_efficiency_idx = optimal_concurrency_data[
                    "efficiency_ratio"
                ].idxmax()
                max_efficiency_row = (
                    optimal_concurrency_data.loc[max_efficiency_idx]
                    if pd.notna(max_efficiency_idx)
                    else max_throughput_row
                )
            else:
                # Fallback to using the best_row if optimal_concurrency_data is empty
                max_throughput_row = best_row
                min_ttft_row = best_row
                min_itl_row = best_row
                max_efficiency_row = best_row

            ttft_percentile = (
                best_row[ttft_col]
                if ttft_col in best_row.index and pd.notna(best_row[ttft_col])
                else np.nan
            )
            itl_percentile = (
                best_row[itl_col]
                if itl_col in best_row.index and pd.notna(best_row[itl_col])
                else np.nan
            )

            throughput_value = (
                max_throughput_row["output_tok/sec"]
                if "output_tok/sec" in max_throughput_row.index
                else np.nan
            )
            tp_value = (
                max_throughput_row["TP"] if "TP" in max_throughput_row.index else np.nan
            )
            version_value = (
                max_throughput_row["version"]
                if "version" in max_throughput_row.index
                else "Unknown"
            )

            return pd.Series(
                {
                    "output_tok/sec": throughput_value,
                    "throughput_version": version_value,
                    "throughput_tp": tp_value,
                    "ttft_p95": (
                        min_ttft_row["ttft_p95"]
                        if "ttft_p95" in min_ttft_row.index
                        else np.nan
                    ),
                    "ttft_version": (
                        min_ttft_row["version"]
                        if "version" in min_ttft_row.index
                        else version_value
                    ),
                    "ttft_tp": (
                        min_ttft_row["TP"] if "TP" in min_ttft_row.index else tp_value
                    ),
                    f"ttft_{percentile_suffix}": ttft_percentile,
                    "itl_p95": (
                        min_itl_row["itl_p95"]
                        if "itl_p95" in min_itl_row.index
                        else np.nan
                    ),
                    "itl_version": (
                        min_itl_row["version"]
                        if "version" in min_itl_row.index
                        else version_value
                    ),
                    "itl_tp": (
                        min_itl_row["TP"] if "TP" in min_itl_row.index else tp_value
                    ),
                    f"itl_{percentile_suffix}": itl_percentile,
                    "efficiency_ratio": (
                        max_efficiency_row["efficiency_ratio"]
                        if "efficiency_ratio" in max_efficiency_row.index
                        else np.nan
                    ),
                    "efficiency_version": (
                        max_efficiency_row["version"]
                        if "version" in max_efficiency_row.index
                        else version_value
                    ),
                    "efficiency_tp": (
                        max_efficiency_row["TP"]
                        if "TP" in max_efficiency_row.index
                        else tp_value
                    ),
                    "error_rate": (
                        optimal_concurrency_data["error_rate"].mean()
                        if not optimal_concurrency_data.empty
                        else np.nan
                    ),
                    "optimal_concurrency": optimal_concurrency,
                }
            )

        model_comparison = (
            filtered_df.groupby(["model", "accelerator"])
            .apply(
                lambda group: get_performance_at_fixed_concurrency(
                    group, selected_concurrency
                )
            )
            .reset_index()
        )

        # Convert TTFT from ms to seconds
        if "ttft_p95" in model_comparison.columns:
            model_comparison["ttft_p95_s"] = model_comparison["ttft_p95"] / 1000

        model_comparison["model_short"] = model_comparison["model"].apply(
            lambda x: x.split("/")[-1] if pd.notna(x) else "Unknown"
        )
        model_comparison["accelerator"] = model_comparison["accelerator"].fillna(
            "Unknown"
        )
        model_comparison["model_accelerator"] = (
            model_comparison["model_short"]
            + " ("
            + model_comparison["accelerator"]
            + ")"
        )

        model_comparison["model_accelerator_version"] = (
            model_comparison["model_short"]
            + " ("
            + model_comparison["accelerator"]
            + ")"
            + " ["
            + model_comparison["throughput_version"]
            + "]"
        )

        if not model_comparison.empty:
            required_cols = [
                "output_tok/sec",
                "ttft_p95_s",
                "itl_p95",
                "efficiency_ratio",
            ]
            existing_cols = [
                col for col in required_cols if col in model_comparison.columns
            ]
            if existing_cols:
                model_comparison = model_comparison.dropna(subset=existing_cols)

        if not model_comparison.empty:
            # Count how many models have actual data (not all NaN)
            models_with_data = model_comparison[
                model_comparison["output_tok/sec"].notna()
            ]
            if len(models_with_data) > 0:
                st.info(
                    f"📊 **Fair Comparison**: All metrics shown are at **Concurrency Level {selected_concurrency}** for apples-to-apples comparison across models and accelerators. "
                    f"When multiple versions are available, the **best performance** across the selected version filters is displayed."
                )
            else:
                st.warning(
                    f"⚠️ No data available at concurrency level {selected_concurrency} for the selected filters. Try a different concurrency level."
                )

        model_comparison = model_comparison.drop_duplicates(
            subset=["model_accelerator"]
        )

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            # Peak Throughput comparison at fixed concurrency
            fig_throughput = px.bar(
                model_comparison.sort_values("output_tok/sec", ascending=True),
                x="output_tok/sec",
                y="model_accelerator_version",
                color="accelerator",
                color_discrete_map=accelerator_color_map,
                orientation="h",
                title=f"Peak Throughput by Model & Accelerator (at Concurrency {selected_concurrency})<br><sub>Higher is Better ↑</sub>",
                labels={
                    "output_tok/sec": "Peak Output Tokens/sec",
                    "model_accelerator_version": "Model (Accelerator) [Version]",
                },
                template="plotly_white_light",
                hover_data={"throughput_version": True},
            )
            fig_throughput.update_layout(height=400, showlegend=True)
            st.plotly_chart(fig_throughput, use_container_width=True, theme=None)

        with chart_col2:
            # Best TTFT Latency comparison at fixed concurrency
            fig_latency = px.bar(
                model_comparison.sort_values("ttft_p95_s", ascending=False),
                x="ttft_p95_s",
                y="model_accelerator",
                color="accelerator",
                color_discrete_map=accelerator_color_map,
                orientation="h",
                title=f"Best TTFT P95 Latency by Model & Accelerator (at Concurrency {selected_concurrency})<br><sub>Lower is Better ↓</sub>",
                labels={
                    "ttft_p95_s": "Best TTFT P95 (s)",
                    "model_accelerator": "Model (Accelerator)",
                },
                template="plotly_white_light",
                hover_data={"ttft_version": True},
            )
            fig_latency.update_layout(height=400, showlegend=True)
            st.plotly_chart(fig_latency, use_container_width=True, theme=None)

        chart_col3, chart_col4 = st.columns(2)

        with chart_col3:
            # Peak Efficiency comparison at fixed concurrency
            fig_efficiency = px.bar(
                model_comparison.sort_values("efficiency_ratio", ascending=True),
                x="efficiency_ratio",
                y="model_accelerator",
                color="accelerator",
                color_discrete_map=accelerator_color_map,
                orientation="h",
                title=f"Peak Efficiency Ratio by Model & Accelerator (at Concurrency {selected_concurrency})<br><sub>Higher is Better ↑</sub>",
                labels={
                    "efficiency_ratio": "Peak Efficiency (Tokens/sec per TP)",
                    "model_accelerator": "Model (Accelerator)",
                },
                template="plotly_white_light",
                hover_data={"efficiency_version": True},
            )
            fig_efficiency.update_layout(height=400, showlegend=True)
            st.plotly_chart(fig_efficiency, use_container_width=True, theme=None)

        with chart_col4:
            # Best Inter-token latency comparison at fixed concurrency
            fig_itl = px.bar(
                model_comparison.sort_values("itl_p95", ascending=False),
                x="itl_p95",
                y="model_accelerator",
                color="accelerator",
                color_discrete_map=accelerator_color_map,
                orientation="h",
                title=f"Best Inter-Token Latency P95 by Model & Accelerator (at Concurrency {selected_concurrency})<br><sub>Lower is Better ↓</sub>",
                labels={
                    "itl_p95": "Best Inter-Token Latency P95 (ms)",
                    "model_accelerator": "Model (Accelerator)",
                },
                template="plotly_white_light",
                hover_data={"itl_version": True},
            )
            fig_itl.update_layout(height=400, showlegend=True)
            st.plotly_chart(fig_itl, use_container_width=True, theme=None)


@st.fragment
def render_cost_analysis_section(filtered_df, accelerator_color_map, use_expander=True):
    """💰 Cost Analysis Section - Complete functionality with cloud pricing calculations from original."""
    if use_expander:
        ctx = st.expander("💰 Cost Analysis - Cost per Million Tokens", expanded=False)
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        if not use_expander:
            st.subheader("💰 Cost Analysis - Cost per Million Tokens")
        col1, col2 = st.columns([4, 1])
        with col1:
            st.markdown(
                "💡 **Cost Methodology**: Based on PSAP AI Costs Dashboard methodology - throughput performance "
                "at optimal concurrency. Converts actual throughput numbers (under a latency constraint) "
                "for a model + GPU combination into time to generate one million tokens, then into USD per "
                "million tokens. The time-to-cost conversion uses hourly on-demand cloud-instance pricing, "
                "which provides a convenient comparison point to API-provider costs (also quoted per million "
                "tokens). **For GPU sizing guidance and an alternative cost model that estimates the number of "
                "GPUs needed to meet throughput / SLO requirements and converts to on-prem vs. cloud costs, "
                "see [GPU Infer](https://nb-qbits.github.io/gpuinfer/).**"
            )
        with col2, st.popover("ℹ️ Formulas"):
            st.markdown(
                """
                **Cost Calculation Formulas:**

                📊 **Time to Million Tokens (TTMT)**
                ```
                TTMT = 1,000,000 tokens ÷ Effective Throughput (tokens/sec)
                ```
                - B200/H200/MI300X: Uses adjusted throughput
                - TPU: Uses raw throughput

                💰 **Cost per Million Tokens (CPMT)**
                ```
                CPMT = (Instance Cost/hour x TTMT) ÷ 3600 seconds/hour
                ```

                **Where:**
                - **Instance Cost/hour**: Cloud provider pricing
                  - B200/H200/MI300X: Pay for full 8-GPU instance regardless of TP
                  - TPU: Per-core pricing, multiplied by TP count
                - **Throughput**:
                  - B200/H200/MI300X: Adjusted throughput (Raw Throughput x 8 GPUs / TP)
                  - TPU: Raw throughput (you pay per core used)
                - **Optimal Concurrency**: Best concurrency meeting PSAP SLOs
                """
            )

        st.info(
            "💡 **Tip**: For the most accurate cost calculations, use the **(512/2k)** ISL/OSL filter, "
            "as it provides more data points and better represents typical workload patterns."
        )

        with st.expander(
            "💰 Cloud Instance Pricing (as of April 5th, 2026)", expanded=False
        ):
            price_col1, price_col2, price_col3, price_col4 = st.columns(4)

            with price_col1:
                st.markdown(
                    """
                <div style="
                    background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);
                    color: white;
                    padding: 10px;
                    border-radius: 8px;
                    text-align: center;
                    margin-bottom: 5px;
                ">
                    <h5 style="margin: 0; color: white; font-size: 18px;">🟢 B200 (NVIDIA)</h5>
                    <div style="font-size: 20px; font-weight: bold; margin: 5px 0;">$74.88/hour</div>
                    <div style="font-size: 15px; opacity: 0.9;">Instance: AWS p6-b200.48xlarge</div>
                    <div style="font-size: 15px; opacity: 0.8;">Configuration: 8xNVIDIA-B200</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            with price_col2:
                st.markdown(
                    """
                <div style="
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 10px;
                    border-radius: 8px;
                    text-align: center;
                    margin-bottom: 5px;
                ">
                    <h5 style="margin: 0; color: white; font-size: 18px;">🔷 H200 (NVIDIA)</h5>
                    <div style="font-size: 20px; font-weight: bold; margin: 5px 0;">$41.62/hour</div>
                    <div style="font-size: 15px; opacity: 0.9;">Instance: AWS p5en.48xlarge</div>
                    <div style="font-size: 15px; opacity: 0.8;">Configuration: 8xNVIDIA-H200-144GB</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            with price_col3:
                st.markdown(
                    """
                <div style="
                    background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                    color: white;
                    padding: 10px;
                    border-radius: 8px;
                    text-align: center;
                    margin-bottom: 5px;
                ">
                    <h5 style="margin: 0; color: white; font-size: 18px;">🔶 MI300X (AMD)</h5>
                    <div style="font-size: 20px; font-weight: bold; margin: 5px 0;">$48.00/hour</div>
                    <div style="font-size: 15px; opacity: 0.9;">Instance: Azure ND96isr MI300X v5</div>
                    <div style="font-size: 15px; opacity: 0.8;">Configuration: 8xAMD-MI300X-192GB</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            with price_col4:
                st.markdown(
                    """
                <div style="
                    background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
                    color: white;
                    padding: 10px;
                    border-radius: 8px;
                    text-align: center;
                    margin-bottom: 5px;
                ">
                    <h5 style="margin: 0; color: white; font-size: 18px;">🔵 TPU Trillium (GCP)</h5>
                    <div style="font-size: 20px; font-weight: bold; margin: 5px 0;">$2.70/hour</div>
                    <div style="font-size: 15px; opacity: 0.9;">TPU Trillium</div>
                    <div style="font-size: 15px; opacity: 0.8;">Per core pricing</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            st.markdown("")
            st.info(
                "💡 **Pricing Note**: Costs shown are on-demand rates and may vary with reserved instances, spot pricing, or volume discounts."
            )

        st.subheader("🎯 Latency Constraints (PSAP Standard)")

        # Percentile selection
        percentile_choice = st.selectbox(
            "Latency Percentile",
            options=["P95", "P99", "P50 (Median)"],
            index=0,
            help="Choose which percentile to use for latency constraints",
        )

        percentile_map = {
            "P95": {"suffix": "p95", "itl_default": 65.0, "ttft_default": 4.0},
            "P99": {"suffix": "p99", "itl_default": 65.0, "ttft_default": 4.0},
            "P50 (Median)": {
                "suffix": "median",
                "itl_default": 65.0,
                "ttft_default": 4.0,
            },
        }

        percentile_info = percentile_map[percentile_choice]
        percentile_label = percentile_choice.split(" ")[0]

        latency_col1, latency_col2, latency_col3 = st.columns(3)

        with latency_col1:
            itl_threshold = st.number_input(
                f"Max ITL {percentile_label} (ms)",
                min_value=10.0,
                value=percentile_info["itl_default"],
                step=5.0,
                help=f"Inter-Token Latency {percentile_label} threshold",
            )

        with latency_col2:
            ttft_threshold_s = st.number_input(
                f"Max TTFT {percentile_label} (s)",
                min_value=0.5,
                value=percentile_info["ttft_default"],
                step=0.1,
                help=f"Time To First Token {percentile_label} threshold",
            )
            ttft_threshold = ttft_threshold_s * 1000

        with latency_col3:
            max_concurrency = st.number_input(
                "Max Concurrency",
                min_value=1,
                value=300,
                step=50,
                help="Only consider concurrency levels up to this value for cost calculations",
            )

        st.markdown("")

        accelerator_pricing = {
            "B200": {
                "instance_cost_per_hour": 74.88,
                "total_gpus": 8,
                "description": "B200 - AWS p6-b200.48xlarge ($74.88/hour)",
                "instance_details": "AWS p6-b200.48xlarge - ondemand (8xNVIDIA-B200)",
            },
            "H200": {
                "instance_cost_per_hour": 41.62,
                "total_gpus": 8,
                "description": "H200 - AWS p5en.48xlarge ($41.62/hour)",
                "instance_details": "AWS p5en.48xlarge - ondemand (8xNVIDIA-H200-144GB)",
            },
            "MI300X": {
                "instance_cost_per_hour": 48.00,
                "total_gpus": 8,
                "description": "MI300X - Azure ND96isr MI300X v5 ($48.00/hour)",
                "instance_details": "Azure ND96isr MI300X v5 - ondemand (8xAMD-MI300X-192GB)",
            },
            "TPU": {
                "instance_cost_per_hour": 2.70,
                "total_gpus": 1,
                "description": "TPU - Trillium ($2.70/core/hour)",
                "instance_details": "TPU Trillium",
            },
        }

        def calculate_cost_metrics(
            throughput_tokens_per_sec,
            instance_cost_per_hour,
            tp_count,
            model_name,
            accelerator_type,
        ):
            """Calculate cost metrics based on inference costs only - uses full instance cost."""
            if pd.isna(throughput_tokens_per_sec) or throughput_tokens_per_sec <= 0:
                return {
                    "ttmt_seconds": np.nan,
                    "ttmt_minutes": np.nan,
                    "cpmt_inference": np.nan,
                    "cpmt_total": np.nan,
                    "total_instance_cost_per_hour": np.nan,
                }

            # TTMT: Time to Million Tokens (seconds)
            million_tokens = 1_000_000
            ttmt_seconds = million_tokens / throughput_tokens_per_sec
            ttmt_minutes = ttmt_seconds / 60

            # Calculate instance cost based on accelerator type
            if accelerator_type == "TPU":
                # TPU pricing is per core, so multiply by TP count
                total_instance_cost_per_hour = instance_cost_per_hour * tp_count
            else:
                # B200, H200, and MI300X: You pay for the full instance regardless of TP used
                total_instance_cost_per_hour = instance_cost_per_hour

            # Base inference cost
            seconds_per_hour = 3_600
            cpmt_inference = (
                ttmt_seconds * total_instance_cost_per_hour / seconds_per_hour
            )

            cpmt_total = cpmt_inference

            return {
                "ttmt_seconds": ttmt_seconds,
                "ttmt_minutes": ttmt_minutes,
                "cpmt_inference": cpmt_inference,
                "cpmt_total": cpmt_total,
                "total_instance_cost_per_hour": total_instance_cost_per_hour,
            }

        def get_optimal_concurrency_performance(
            group,
            itl_threshold=50,
            ttft_threshold=2000,
            percentile_suffix="p95",
            debug_info=None,
            max_concurrency=300,
        ):
            """Find the best concurrency level that meets PSAP latency SLOs and return performance at that level."""
            if "intended concurrency" in group.columns:
                group = group[group["intended concurrency"] <= max_concurrency]
            if group.empty:
                return pd.Series(
                    {
                        "output_tok/sec": np.nan,
                        "throughput_version": f"No data ≤ {max_concurrency} concurrency",
                        "throughput_tp": np.nan,
                        "ttft_p95": np.nan,
                        "ttft_version": f"No data ≤ {max_concurrency} concurrency",
                        "ttft_tp": np.nan,
                        "itl_p95": np.nan,
                        "itl_version": f"No data ≤ {max_concurrency} concurrency",
                        "itl_tp": np.nan,
                        "efficiency_ratio": np.nan,
                        "efficiency_version": f"No data ≤ {max_concurrency} concurrency",
                        "efficiency_tp": np.nan,
                        "error_rate": np.nan,
                        "optimal_concurrency": np.nan,
                    }
                )

            itl_col = f"itl_{percentile_suffix}"
            ttft_col = f"ttft_{percentile_suffix}"

            # Filter data that meets latency constraints
            if itl_col in group.columns and ttft_col in group.columns:
                # Check individual constraints for debugging
                itl_compliant = group[group[itl_col] <= itl_threshold]
                ttft_compliant = group[group[ttft_col] <= ttft_threshold]
                slo_compliant = group[
                    (group[itl_col] <= itl_threshold)
                    & (group[ttft_col] <= ttft_threshold)
                ]

                if debug_info is not None:
                    model_name = group["model"].iloc[0] if len(group) > 0 else "Unknown"
                    accelerator_name = (
                        group["accelerator"].iloc[0] if len(group) > 0 else "Unknown"
                    )
                    debug_info.append(
                        {
                            "model": model_name,
                            "accelerator": accelerator_name,
                            "total_configs": len(group),
                            "itl_compliant_configs": len(itl_compliant),
                            "ttft_compliant_configs": len(ttft_compliant),
                            "both_compliant_configs": len(slo_compliant),
                            f"min_{itl_col}": (
                                group[itl_col].min() if len(group) > 0 else np.nan
                            ),
                            f"min_{ttft_col}": (
                                group[ttft_col].min() if len(group) > 0 else np.nan
                            ),
                        }
                    )
            else:
                return pd.Series(
                    {
                        "output_tok/sec": np.nan,
                        "throughput_version": f"No {percentile_suffix} data available",
                        "throughput_tp": np.nan,
                        "ttft_p95": np.nan,
                        "ttft_version": f"No {percentile_suffix} data available",
                        "ttft_tp": np.nan,
                        "itl_p95": np.nan,
                        "itl_version": f"No {percentile_suffix} data available",
                        "itl_tp": np.nan,
                        "efficiency_ratio": np.nan,
                        "efficiency_version": f"No {percentile_suffix} data available",
                        "efficiency_tp": np.nan,
                        "error_rate": np.nan,
                        "optimal_concurrency": np.nan,
                    }
                )

            if slo_compliant.empty:
                return pd.Series(
                    {
                        "output_tok/sec": np.nan,
                        "throughput_version": "No SLO-compliant data",
                        "throughput_tp": np.nan,
                        "ttft_p95": np.nan,
                        "ttft_version": "No SLO-compliant data",
                        "ttft_tp": np.nan,
                        "itl_p95": np.nan,
                        "itl_version": "No SLO-compliant data",
                        "itl_tp": np.nan,
                        "efficiency_ratio": np.nan,
                        "efficiency_version": "No SLO-compliant data",
                        "efficiency_tp": np.nan,
                        "error_rate": np.nan,
                        "optimal_concurrency": np.nan,
                    }
                )

            # Among SLO-compliant data, find the configuration with highest throughput
            max_throughput_idx = slo_compliant["output_tok/sec"].idxmax()
            best_row = slo_compliant.loc[max_throughput_idx]
            optimal_concurrency = best_row["intended concurrency"]

            optimal_concurrency_data = group[
                group["intended concurrency"] == optimal_concurrency
            ]

            # Find best metrics at this concurrency level
            if not optimal_concurrency_data.empty:
                max_throughput_idx = optimal_concurrency_data["output_tok/sec"].idxmax()
                max_throughput_row = optimal_concurrency_data.loc[max_throughput_idx]
                min_ttft_idx = optimal_concurrency_data["ttft_p95"].idxmin()
                min_ttft_row = (
                    optimal_concurrency_data.loc[min_ttft_idx]
                    if pd.notna(min_ttft_idx)
                    else max_throughput_row
                )
                min_itl_idx = optimal_concurrency_data["itl_p95"].idxmin()
                min_itl_row = (
                    optimal_concurrency_data.loc[min_itl_idx]
                    if pd.notna(min_itl_idx)
                    else max_throughput_row
                )
                max_efficiency_idx = optimal_concurrency_data[
                    "efficiency_ratio"
                ].idxmax()
                max_efficiency_row = (
                    optimal_concurrency_data.loc[max_efficiency_idx]
                    if pd.notna(max_efficiency_idx)
                    else max_throughput_row
                )
            else:
                # Fallback to using the best_row if optimal_concurrency_data is empty
                max_throughput_row = best_row
                min_ttft_row = best_row
                min_itl_row = best_row
                max_efficiency_row = best_row

            ttft_percentile = (
                best_row[ttft_col]
                if ttft_col in best_row.index and pd.notna(best_row[ttft_col])
                else np.nan
            )
            itl_percentile = (
                best_row[itl_col]
                if itl_col in best_row.index and pd.notna(best_row[itl_col])
                else np.nan
            )

            throughput_value = (
                max_throughput_row["output_tok/sec"]
                if "output_tok/sec" in max_throughput_row.index
                else np.nan
            )
            tp_value = (
                max_throughput_row["TP"] if "TP" in max_throughput_row.index else np.nan
            )
            version_value = (
                max_throughput_row["version"]
                if "version" in max_throughput_row.index
                else "Unknown"
            )

            return pd.Series(
                {
                    "output_tok/sec": throughput_value,
                    "throughput_version": version_value,
                    "throughput_tp": tp_value,
                    "ttft_p95": (
                        min_ttft_row["ttft_p95"]
                        if "ttft_p95" in min_ttft_row.index
                        else np.nan
                    ),
                    "ttft_version": (
                        min_ttft_row["version"]
                        if "version" in min_ttft_row.index
                        else version_value
                    ),
                    "ttft_tp": (
                        min_ttft_row["TP"] if "TP" in min_ttft_row.index else tp_value
                    ),
                    f"ttft_{percentile_suffix}": ttft_percentile,
                    "itl_p95": (
                        min_itl_row["itl_p95"]
                        if "itl_p95" in min_itl_row.index
                        else np.nan
                    ),
                    "itl_version": (
                        min_itl_row["version"]
                        if "version" in min_itl_row.index
                        else version_value
                    ),
                    "itl_tp": (
                        min_itl_row["TP"] if "TP" in min_itl_row.index else tp_value
                    ),
                    f"itl_{percentile_suffix}": itl_percentile,
                    "efficiency_ratio": (
                        max_efficiency_row["efficiency_ratio"]
                        if "efficiency_ratio" in max_efficiency_row.index
                        else np.nan
                    ),
                    "efficiency_version": (
                        max_efficiency_row["version"]
                        if "version" in max_efficiency_row.index
                        else version_value
                    ),
                    "efficiency_tp": (
                        max_efficiency_row["TP"]
                        if "TP" in max_efficiency_row.index
                        else tp_value
                    ),
                    "error_rate": (
                        optimal_concurrency_data["error_rate"].mean()
                        if not optimal_concurrency_data.empty
                        else np.nan
                    ),
                    "optimal_concurrency": optimal_concurrency,
                }
            )

        st.info(
            f"🎯 **Optimal Concurrency Analysis**: Finding best concurrency levels that meet PSAP SLOs (ITL {percentile_label} ≤ {itl_threshold}ms, TTFT {percentile_label} ≤ {ttft_threshold_s}s)"
        )

        debug_info = []

        # FIRST PASS: Identify which model/accelerator/TP (or DP) combinations have SLO-compliant configurations
        slo_analysis_data = []
        _group_cols = ["model", "accelerator", "TP"]
        _has_dp_col = "DP" in filtered_df.columns
        if _has_dp_col:
            _group_cols.append("DP")
        model_accelerator_tp_groups = filtered_df.groupby(_group_cols, dropna=False)

        for group_key, group in model_accelerator_tp_groups:
            if _has_dp_col:
                model, accelerator, tp, dp = group_key
            else:
                model, accelerator, tp = group_key
                dp = np.nan

            result_series = get_optimal_concurrency_performance(
                group,
                itl_threshold,
                ttft_threshold,
                percentile_info["suffix"],
                debug_info,
                max_concurrency=max_concurrency,
            )

            result_dict = result_series.to_dict()
            result_dict["model"] = model
            result_dict["accelerator"] = accelerator
            result_dict["TP"] = tp
            result_dict["DP"] = dp

            slo_analysis_data.append(result_dict)

        slo_analysis = pd.DataFrame(slo_analysis_data)

        # Convert TTFT from ms to seconds
        if "ttft_p95" in slo_analysis.columns:
            slo_analysis["ttft_p95_s"] = slo_analysis["ttft_p95"] / 1000

        if "optimal_concurrency" in slo_analysis.columns:
            slo_compliant_models = slo_analysis[
                slo_analysis["optimal_concurrency"].notna()
            ].copy()
        else:
            slo_compliant_models = pd.DataFrame()  # Empty DataFrame as fallback

        # Now apply the cost calculation ONLY to SLO-compliant models
        cost_model_comparison = slo_compliant_models.copy()

        if "model" in cost_model_comparison.columns:
            cost_model_comparison["model_short"] = cost_model_comparison["model"].apply(
                lambda x: x.split("/")[-1] if pd.notna(x) else "Unknown"
            )

        if slo_compliant_models.empty:
            st.error(
                "❌ **No SLO-compliant models found** - Cannot proceed with cost analysis"
            )
            return

        if not cost_model_comparison.empty:
            required_cols_for_cost = ["output_tok/sec"]
            if "optimal_concurrency" in cost_model_comparison.columns:
                required_cols_for_cost.append("optimal_concurrency")
            existing_cols = [
                col
                for col in required_cols_for_cost
                if col in cost_model_comparison.columns
            ]
            if existing_cols:
                cost_model_comparison = cost_model_comparison.dropna(
                    subset=existing_cols
                )

        if not cost_model_comparison.empty:
            cost_analysis_data = []

            for _, row in cost_model_comparison.iterrows():
                accelerator = row["accelerator"]
                model_name = row.get("model_short", "Unknown")

                if accelerator in accelerator_pricing:
                    pricing_info = accelerator_pricing[accelerator]
                    tp_count = row.get("throughput_tp", np.nan)
                    dp_count = row.get("DP", np.nan)
                    is_dp_run = pd.notna(dp_count) and pd.isna(tp_count)

                    raw_throughput = row.get("output_tok/sec", 0)
                    total_gpus = pricing_info.get("total_gpus", 1)

                    if is_dp_run:
                        # DP run: use raw throughput, scale instance cost by DP count
                        throughput_for_calc = raw_throughput
                        adjusted_throughput = raw_throughput
                        parallelism_count = int(dp_count)
                    elif accelerator == "TPU":
                        throughput_for_calc = raw_throughput
                        adjusted_throughput = raw_throughput
                        parallelism_count = int(tp_count) if pd.notna(tp_count) else 1
                    else:
                        safe_tp = int(tp_count) if pd.notna(tp_count) else 1
                        adjusted_throughput = (
                            raw_throughput * (total_gpus / safe_tp)
                            if safe_tp > 0
                            else 0
                        )
                        throughput_for_calc = adjusted_throughput
                        parallelism_count = safe_tp

                    cost_metrics = calculate_cost_metrics(
                        throughput_for_calc,
                        pricing_info["instance_cost_per_hour"],
                        parallelism_count,
                        model_name,
                        accelerator,
                    )

                    if "optimal_concurrency" in row.index and pd.notna(
                        row.get("optimal_concurrency")
                    ):
                        concurrency_used = row["optimal_concurrency"]
                    else:
                        concurrency_used = 100

                    ttft_percentile_value = row.get(
                        f"ttft_{percentile_info['suffix']}", np.nan
                    )
                    itl_percentile_value = row.get(
                        f"itl_{percentile_info['suffix']}", np.nan
                    )

                    cost_analysis_data.append(
                        {
                            "model": model_name,
                            "accelerator": accelerator,
                            "accelerator_desc": pricing_info["description"],
                            "version": row.get("throughput_version", "Unknown"),
                            "tp": tp_count,
                            "dp": dp_count,
                            "throughput": raw_throughput,
                            "adjusted_throughput": adjusted_throughput,
                            "concurrency_used": concurrency_used,
                            f"ttft_{percentile_info['suffix']}": ttft_percentile_value,
                            f"itl_{percentile_info['suffix']}": itl_percentile_value,
                            "ttmt_minutes": cost_metrics["ttmt_minutes"],
                            "cpmt_inference": cost_metrics["cpmt_inference"],
                            "cpmt_total": cost_metrics["cpmt_total"],
                            "instance_cost_per_hour": pricing_info[
                                "instance_cost_per_hour"
                            ],
                            "total_instance_cost_per_hour": cost_metrics[
                                "total_instance_cost_per_hour"
                            ],
                        }
                    )

            if cost_analysis_data:
                cost_df = pd.DataFrame(cost_analysis_data)
                cost_df = cost_df.dropna(subset=["cpmt_total"])

                if not cost_df.empty:

                    def _parallelism_label(row):
                        if pd.notna(row.get("dp")) and pd.isna(row.get("tp")):
                            return f"DP={int(row['dp'])}"
                        elif pd.notna(row.get("tp")):
                            return f"TP={int(row['tp'])}"
                        return "N/A"

                    cost_df["parallelism"] = cost_df.apply(_parallelism_label, axis=1)
                    cost_df["model_tp_label"] = cost_df.apply(
                        lambda row: f"{row['model']} ({row['parallelism']})", axis=1
                    )

                    cost_col1, cost_col2 = st.columns(2)

                    # Sort models so the cheapest/fastest appears at the top
                    time_order = (
                        cost_df.groupby("model_tp_label")["ttmt_minutes"]
                        .min()
                        .sort_values(ascending=False)
                        .index.tolist()
                    )
                    cost_order = (
                        cost_df.groupby("model_tp_label")["cpmt_total"]
                        .min()
                        .sort_values(ascending=False)
                        .index.tolist()
                    )

                    with cost_col1:
                        # Time to Million Tokens chart
                        fig_time = px.bar(
                            cost_df.sort_values("ttmt_minutes", ascending=True),
                            x="ttmt_minutes",
                            y="model_tp_label",
                            color="accelerator",
                            color_discrete_map=accelerator_color_map,
                            orientation="h",
                            title="Time to Million Tokens (minutes) - Lower is Better",
                            labels={
                                "ttmt_minutes": "Time to Million Tokens (minutes)",
                                "model_tp_label": "Model (Parallelism)",
                            },
                            template="plotly_white_light",
                            hover_data={
                                "version": True,
                                "throughput": ":.1f",
                                "parallelism": True,
                                "cpmt_total": ":.3f",
                            },
                        )
                        fig_time.update_layout(
                            height=400,
                            showlegend=True,
                            barmode="group",
                            yaxis={
                                "categoryorder": "array",
                                "categoryarray": time_order,
                            },
                        )
                        st.plotly_chart(fig_time, use_container_width=True, theme=None)
                        st.caption(
                            "📊 Multiple accelerator types used for results, see 'Formulas' for calculation details. Click legend items to show/hide accelerator types."
                        )

                    with cost_col2:
                        # Cost per Million Tokens chart
                        fig_cost = px.bar(
                            cost_df.sort_values("cpmt_total", ascending=True),
                            x="cpmt_total",
                            y="model_tp_label",
                            color="accelerator",
                            color_discrete_map=accelerator_color_map,
                            orientation="h",
                            title="Cost per Million Tokens (USD) - Lower is Better",
                            labels={
                                "cpmt_total": "Cost per Million Tokens (USD)",
                                "model_tp_label": "Model (Parallelism)",
                            },
                            template="plotly_white_light",
                            hover_data={
                                "version": True,
                                "throughput": ":.1f",
                                "parallelism": True,
                                "ttmt_minutes": ":.1f",
                            },
                        )
                        fig_cost.update_layout(
                            height=400,
                            showlegend=True,
                            barmode="group",
                            yaxis={
                                "categoryorder": "array",
                                "categoryarray": cost_order,
                            },
                        )
                        st.plotly_chart(fig_cost, use_container_width=True, theme=None)

                    # Cost efficiency ranking table
                    st.info(
                        "💡 **Tip**: Hover over column headers in the table below to see detailed descriptions of each field."
                    )
                    ranking_col1, ranking_col2 = st.columns([3, 2])
                    with ranking_col1:
                        st.subheader(
                            "📊 Cost Efficiency Ranking (at Optimal Concurrency meeting PSAP SLOs)"
                        )
                    with ranking_col2:
                        help_col1, help_col2 = st.columns(2)
                        with help_col1:
                            with st.popover("ℹ️ Column Help"):
                                st.markdown(
                                    f"""
                                **Column Explanations:**

                                 **Rank**: Sorted by lowest cost (best value)

                                 **Model**: AI model name

                                 **Accelerator**: Hardware and cloud instance details

                                 **Version**: Inference server version used

                                 **Parallelism**: TP (Tensor Parallelism) or DP (Data Parallelism) and size

                                 **Concurrency**: Optimal concurrent requests

                                 **Throughput**: Output tokens generated per second

                                 **Adjusted Throughput**:
                                 - TP runs on B200/H200/MI300X: Raw Throughput x (8 GPUs / TP)
                                 - DP runs: Raw throughput (each replica is independent)
                                 - TPU: Raw throughput (pay per core used)

                                 **TTFT {percentile_label} (s)**: Time to First Token ({percentile_choice.lower()}) in seconds

                                 **ITL {percentile_label} (ms)**: Inter-Token Latency ({percentile_choice.lower()}) in milliseconds

                                 **Instance Cost**: Full cloud instance hourly cost

                                ⏱ **Time to 1M Tokens**: Minutes to generate 1 million tokens

                                 **Total Cost per 1M Tokens**: Final cost comparison metric
                                """
                                )
                        with help_col2:
                            with st.popover("ℹ️ Formulas"):
                                st.markdown(
                                    """
                                **Cost Calculation Formulas:**

                                📊 **Time to Million Tokens (TTMT)**
                                ```
                                TTMT = 1,000,000 tokens ÷ Effective Throughput (tokens/sec)
                                ```
                                - B200/H200/MI300X: Uses adjusted throughput
                                - TPU: Uses raw throughput

                                💰 **Cost per Million Tokens (CPMT)**
                                ```
                                CPMT = (Instance Cost/hour x TTMT) ÷ 3600 seconds/hour
                                ```

                                **Where:**
                                - **Instance Cost/hour**: Cloud provider pricing
                                  - B200/H200/MI300X: Pay for full 8-GPU instance regardless of TP
                                  - TPU: Per-core pricing, multiplied by TP count
                                - **Throughput**:
                                  - B200/H200/MI300X: Adjusted throughput (Raw Throughput x 8 GPUs / TP)
                                  - TPU: Raw throughput (you pay per core used)
                                - **Optimal Concurrency**: Best concurrency meeting PSAP SLOs
                                """
                                )

                    cost_display_df = cost_df.copy()
                    cost_display_df = cost_display_df.sort_values(
                        "cpmt_total", ascending=True
                    )
                    cost_display_df.reset_index(drop=True, inplace=True)
                    cost_display_df.insert(
                        0, "Rank", range(1, len(cost_display_df) + 1)
                    )

                    cost_display_df["Model"] = cost_display_df["model"]
                    cost_display_df["Accelerator"] = cost_display_df["accelerator_desc"]
                    cost_display_df["Version"] = cost_display_df["version"]
                    cost_display_df["Parallelism"] = cost_display_df["parallelism"]
                    cost_display_df["Concurrency"] = cost_display_df[
                        "concurrency_used"
                    ].apply(
                        lambda x: f"{int(x)}" if pd.notna(x) and x != "N/A" else "N/A"
                    )
                    cost_display_df["Throughput (tok/s)"] = cost_display_df[
                        "throughput"
                    ].round(1)
                    cost_display_df["Adjusted Throughput (tok/s)"] = cost_display_df[
                        "adjusted_throughput"
                    ].round(1)

                    ttft_col_name = f"TTFT {percentile_label} (s)"
                    itl_col_name = f"ITL {percentile_label} (ms)"
                    ttft_data_col = f"ttft_{percentile_info['suffix']}"
                    itl_data_col = f"itl_{percentile_info['suffix']}"

                    cost_display_df[ttft_col_name] = cost_display_df[
                        ttft_data_col
                    ].apply(lambda x: f"{x / 1000:.2f}" if pd.notna(x) else "N/A")
                    cost_display_df[itl_col_name] = cost_display_df[itl_data_col].apply(
                        lambda x: f"{x:.1f}" if pd.notna(x) else "N/A"
                    )
                    cost_display_df["Instance Cost ($/hour)"] = cost_display_df[
                        "total_instance_cost_per_hour"
                    ].round(1)
                    cost_display_df["Time to 1M Tokens (min)"] = cost_display_df[
                        "ttmt_minutes"
                    ].round(1)
                    cost_display_df["Total Cost per 1M Tokens ($)"] = cost_display_df[
                        "cpmt_total"
                    ].round(3)

                    display_cols = [
                        "Rank",
                        "Model",
                        "Accelerator",
                        "Version",
                        "Parallelism",
                        "Concurrency",
                        "Throughput (tok/s)",
                        "Adjusted Throughput (tok/s)",
                        ttft_col_name,
                        itl_col_name,
                        "Instance Cost ($/hour)",
                        "Time to 1M Tokens (min)",
                        "Total Cost per 1M Tokens ($)",
                    ]

                    # Define column configurations with help text
                    cost_column_config = {
                        "Rank": st.column_config.NumberColumn(
                            "Rank",
                            help="Cost efficiency ranking - lower rank means better value (sorted by lowest cost per 1M tokens)",
                        ),
                        "Model": st.column_config.TextColumn(
                            "Model", help="AI model name being benchmarked"
                        ),
                        "Accelerator": st.column_config.TextColumn(
                            "Accelerator",
                            help="Hardware accelerator type and cloud instance details (e.g., B200, H200, MI300X, TPU)",
                        ),
                        "Version": st.column_config.TextColumn(
                            "Version",
                            help="Inference server version used (e.g., RHAIIS-3.2.1, vLLM-0.10.0)",
                        ),
                        "Parallelism": st.column_config.TextColumn(
                            "Parallelism",
                            help="Parallelism strategy: TP (Tensor Parallelism) or DP (Data Parallelism) and size",
                        ),
                        "Concurrency": st.column_config.TextColumn(
                            "Concurrency",
                            help="Optimal concurrency level - number of parallel requests that achieves best throughput while meeting PSAP latency SLOs",
                        ),
                        "Throughput (tok/s)": st.column_config.NumberColumn(
                            "Throughput (tok/s)",
                            help="Raw output tokens per second generated at optimal concurrency (higher is better)",
                            format="%.1f",
                        ),
                        "Adjusted Throughput (tok/s)": st.column_config.NumberColumn(
                            "Adjusted Throughput (tok/s)",
                            help="Effective throughput for cost calculations: B200/H200/MI300X = Raw x (8 GPUs / TP) since you pay for full instance; TPU = Raw throughput since you pay per core used",
                            format="%.1f",
                        ),
                        ttft_col_name: st.column_config.TextColumn(
                            ttft_col_name,
                            help=f"Time to First Token {percentile_label} - latency until first token is generated at optimal concurrency (lower is better). PSAP SLO: ≤ {ttft_threshold_s}s",
                        ),
                        itl_col_name: st.column_config.TextColumn(
                            itl_col_name,
                            help=f"Inter-Token Latency {percentile_label} - time between consecutive tokens at optimal concurrency (lower is better). PSAP SLO: ≤ {itl_threshold}ms",
                        ),
                        "Instance Cost ($/hour)": st.column_config.NumberColumn(
                            "Instance Cost ($/hour)",
                            help="Cloud instance hourly cost: B200/H200/MI300X pay for full 8-GPU instance regardless of TP; TPU pays per core used (TP x per-core cost)",
                            format="%.1f",
                        ),
                        "Time to 1M Tokens (min)": st.column_config.NumberColumn(
                            "Time to 1M Tokens (min)",
                            help="Time required to generate 1 million tokens = 1,000,000 ÷ Adjusted Throughput ÷ 60 (lower is faster)",
                            format="%.1f",
                        ),
                        "Total Cost per 1M Tokens ($)": st.column_config.NumberColumn(
                            "Total Cost per 1M Tokens ($)",
                            help="Final cost efficiency metric = (Instance Cost/hour x Time to 1M Tokens in hours). Lower is more cost-efficient ⭐",
                            format="%.3f",
                        ),
                    }

                    st.dataframe(
                        cost_display_df[display_cols],
                        use_container_width=True,
                        hide_index=True,
                        column_config=cost_column_config,
                    )

                    st.info(
                        f"💡 **Performance Details**: **Concurrency** shows the optimal concurrency level where each model achieves best throughput while meeting PSAP SLOs. **TTFT {percentile_label}** and **ITL {percentile_label}** show the actual latency values achieved at this optimal concurrency, confirming SLO compliance (ITL {percentile_label} ≤ {itl_threshold}ms, TTFT {percentile_label} ≤ {ttft_threshold_s}s)."
                    )

                    st.subheader("💡 Cost Insights")

                    insight_col1, insight_col2, insight_col3 = st.columns(3)

                    with insight_col1:
                        most_cost_efficient = cost_df.loc[
                            cost_df["cpmt_total"].idxmin()
                        ]
                        st.markdown(
                            create_kpi_card(
                                "🏆 Most Cost Efficient",
                                most_cost_efficient["cpmt_total"],
                                f"{most_cost_efficient['model']} ({most_cost_efficient['accelerator']})",
                                lambda x: f"${x:.3f}/1M tokens",
                            ),
                            unsafe_allow_html=True,
                        )

                    with insight_col2:
                        fastest_generation = cost_df.loc[
                            cost_df["ttmt_minutes"].idxmin()
                        ]
                        st.markdown(
                            create_kpi_card(
                                "⚡ Fastest Generation",
                                fastest_generation["ttmt_minutes"],
                                f"{fastest_generation['model']} ({fastest_generation['accelerator']})",
                                lambda x: f"{x:.1f} min/1M tokens",
                            ),
                            unsafe_allow_html=True,
                        )

                    with insight_col3:
                        overall_max_cost_row = cost_df.loc[
                            cost_df["cpmt_total"].idxmax()
                        ]
                        overall_min_cost_row = cost_df.loc[
                            cost_df["cpmt_total"].idxmin()
                        ]
                        overall_range = (
                            overall_max_cost_row["cpmt_total"]
                            - overall_min_cost_row["cpmt_total"]
                        )

                        range_subtitle = (
                            f"Max: {overall_max_cost_row['model']} ({overall_max_cost_row['parallelism']}) | "
                            f"Min: {overall_min_cost_row['model']} ({overall_min_cost_row['parallelism']})"
                        )

                        card_col1, card_col2 = st.columns([4, 1])

                        with card_col1:
                            st.markdown(
                                create_kpi_card(
                                    "💸 Cost Range",
                                    overall_range,
                                    range_subtitle,
                                    lambda x: f"${x:.3f} spread",
                                ),
                                unsafe_allow_html=True,
                            )

                        with card_col2:
                            with st.popover("📊"):
                                st.markdown("**Cost Range by Accelerator:**")
                                accelerators = ["B200", "H200", "MI300X", "TPU"]
                                for acc in accelerators:
                                    acc_data = cost_df[
                                        cost_df["accelerator"].str.contains(
                                            acc, case=False, na=False
                                        )
                                    ]
                                    if not acc_data.empty:
                                        max_cost_row = acc_data.loc[
                                            acc_data["cpmt_total"].idxmax()
                                        ]
                                        min_cost_row = acc_data.loc[
                                            acc_data["cpmt_total"].idxmin()
                                        ]
                                        cost_range = (
                                            max_cost_row["cpmt_total"]
                                            - min_cost_row["cpmt_total"]
                                        )

                                        st.markdown(
                                            f"""
                                        **{acc}: ${cost_range:.3f} range**

                                        🔴 **Max:** ${max_cost_row["cpmt_total"]:.3f}
                                        *{max_cost_row["model"]}* ({max_cost_row["parallelism"]}, v{max_cost_row["version"]})

                                        🟢 **Min:** ${min_cost_row["cpmt_total"]:.3f}
                                        *{min_cost_row["model"]}* ({min_cost_row["parallelism"]}, v{min_cost_row["version"]})
                                        """
                                        )
                                        if acc != "TPU":
                                            st.markdown("---")

                        st.caption(
                            "📊 Click button above for cost breakdown by accelerator type"
                        )

                else:
                    st.warning(
                        "⚠️ No valid cost data available for the current selections."
                    )
            else:
                st.warning(
                    "⚠️ No accelerator pricing data available for the current selections."
                )
        else:
            st.warning("⚠️ No performance data available for cost calculations.")


@st.fragment
def render_energy_carbon_methodology_section(full_df, use_expander=True):
    """🌱 Energy Computation  Section for GPU Services.

    Args:
        full_df: Full DataFrame with all benchmark data (filters are applied independently in this section)
        use_expander: Whether to wrap content in a collapsible expander.
    """
    # GPU power mapping (kW) - average inference power (fallback values)
    # Note: Actual measured values are in GPU_POWER_DATA below for RHAIIS 3.2.5
    GPU_POWER_MAP = {
        "H200": 0.475,
        "MI300X": 0.525,
    }

    # Default power for unknown accelerators
    DEFAULT_GPU_POWER = 0.400

    # Detailed GPU power consumption data from Thanos/Grafana Prometheus queries
    # Structure: accelerator -> version -> profile -> model -> power_watts (or dict with TP-specific values)
    # Power values are in Watts (W), convert to kW when using
    GPU_POWER_DATA = {
        "H200": {
            "RHAIIS-3.2.5": {
                # Profile A: Balanced (1k/1k) and Profile B: Variable Workload (512/2k)
                "Profile A: Balanced (1k/1k)": {
                    "deepseek-ai/DeepSeek-R1-0528": 652.18,
                    "Qwen/Qwen3-235B-A22B-Instruct-2507": 531.01,
                    "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic": 547.76,
                    "RedHatAI/Llama-4-Maverick-17B-128E-Instruct-FP8": 394.5,
                    "RedHatAI/Qwen3-235B-A22B-FP8-dynamic": 410.34,
                    "meta-llama/Llama-3.3-70B-Instruct": 603.45,
                    "meta-llama/Llama-4-Maverick-17B-128E-Instruct": 450.49,
                    "openai/gpt-oss-120b": {4: 429.65, 1: 603.58},  # TP-specific values
                },
                "Profile B: Variable Workload (512/2k)": {
                    "deepseek-ai/DeepSeek-R1-0528": 652.18,
                    "Qwen/Qwen3-235B-A22B-Instruct-2507": 531.01,
                    "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic": 547.76,
                    "RedHatAI/Llama-4-Maverick-17B-128E-Instruct-FP8": 394.5,
                    "RedHatAI/Qwen3-235B-A22B-FP8-dynamic": 410.34,
                    "meta-llama/Llama-3.3-70B-Instruct": 603.45,
                    "meta-llama/Llama-4-Maverick-17B-128E-Instruct": 450.49,
                    "openai/gpt-oss-120b": {4: 429.65, 1: 603.58},  # TP-specific values
                },
                # Profile D: Prefill Heavy (8k/1k)
                "Profile D: Prefill Heavy (8k/1k)": {
                    "deepseek-ai/DeepSeek-R1-0528": 652.18,
                    "Qwen/Qwen3-235B-A22B-Instruct-2507": 555.96,
                    "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic": 629.71,
                    "RedHatAI/Llama-4-Maverick-17B-128E-Instruct-FP8": 450.49,
                    "RedHatAI/Qwen3-235B-A22B-FP8-dynamic": 410.34,
                    "meta-llama/Llama-3.3-70B-Instruct": 603.45,
                    "meta-llama/Llama-4-Maverick-17B-128E-Instruct": 450.49,
                    "openai/gpt-oss-120b": {4: 429.65, 1: 603.58},
                },
            },
            "RHAIIS-3.4-EA1": {
                "Profile A: Balanced (1k/1k)": {
                    "RedHatAI/Ministral-3-14B-Instruct-2512": 642.55,
                    "meta-llama/Llama-3.3-70B-Instruct": 625.25,
                    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8": 597.07,
                    "openai/gpt-oss-120b": {1: 585.11, 4: 452.03},
                    "Qwen/Qwen3-VL-30B-A3B-Instruct": 566.60,
                    "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic": 537.06,
                    "deepseek-ai/DeepSeek-R1-0528": 522.54,
                    "deepseek-ai/DeepSeek-V3.2": 516.12,
                },
                "Profile B: Variable Workload (512/2k)": {
                    "RedHatAI/Ministral-3-14B-Instruct-2512": 627.10,
                    "meta-llama/Llama-3.3-70B-Instruct": 613.62,
                    "openai/gpt-oss-120b": {1: 579.11, 4: 473.30},
                    "Qwen/Qwen3-VL-30B-A3B-Instruct": 568.59,
                    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8": 550.64,
                    "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic": 514.09,
                    "deepseek-ai/DeepSeek-R1-0528": 500.59,
                    "deepseek-ai/DeepSeek-V3.2": 493.59,
                },
                "Profile D: Prefill Heavy (8k/1k)": {
                    "RedHatAI/Ministral-3-14B-Instruct-2512": 653.54,
                    "meta-llama/Llama-3.3-70B-Instruct": 646.65,
                    "Qwen/Qwen3-VL-30B-A3B-Instruct": 610.70,
                    "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic": 606.43,
                    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8": 601.07,
                    "openai/gpt-oss-120b": {1: 579.11, 4: 538.76},
                    "deepseek-ai/DeepSeek-R1-0528": 564.89,
                    "deepseek-ai/DeepSeek-V3.2": 551.83,
                },
            },
            "RHAIIS-3.3": {
                "Profile A: Balanced (1k/1k)": {
                    "RedHatAI/Ministral-3-14B-Instruct-2512": 630.2,
                    "meta-llama/Llama-3.3-70B-Instruct": 624.1,
                    "openai/gpt-oss-120b": {1: 605.1, 4: 431.5},
                    "Qwen/Qwen3-VL-30B-A3B-Instruct": 572.4,
                    "deepseek-ai/DeepSeek-R1-0528": 549.1,
                    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8": 548.5,
                    "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic": 542.8,
                },
                "Profile B: Variable Workload (512/2k)": {
                    "RedHatAI/Ministral-3-14B-Instruct-2512": 630.2,
                    "meta-llama/Llama-3.3-70B-Instruct": 624.1,
                    "openai/gpt-oss-120b": {1: 605.1, 4: 431.5},
                    "Qwen/Qwen3-VL-30B-A3B-Instruct": 572.4,
                    "deepseek-ai/DeepSeek-R1-0528": 549.1,
                    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8": 548.5,
                    "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic": 542.8,
                },
                "Profile D: Prefill Heavy (8k/1k)": {
                    "meta-llama/Llama-3.3-70B-Instruct": 655.2,
                    "RedHatAI/Ministral-3-14B-Instruct-2512": 652.7,
                    "openai/gpt-oss-120b": {1: 624.9, 4: 531.9},
                    "Qwen/Qwen3-VL-30B-A3B-Instruct": 618.9,
                    "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic": 617.5,
                    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8": 601.6,
                    "deepseek-ai/DeepSeek-R1-0528": 577.7,
                },
            },
            "RHAIIS-3.4-GA": {
                "Profile A: Balanced (1k/1k)": {
                    "meta-llama/Llama-3.3-70B-Instruct": 636.5,
                    "RedHatAI/Ministral-3-14B-Instruct-2512": 624.5,
                    "mistralai/Mistral-Medium-3.5-128B": {4: 622.3, 8: 515.8},
                    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8": 600.5,
                    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8": 585.6,
                    "openai/gpt-oss-120b": {1: 566.1, 4: 417.2},
                    "Qwen/Qwen3-VL-30B-A3B-Instruct": 560.7,
                    "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic": 556.4,
                    "deepseek-ai/DeepSeek-R1-0528": 535.9,
                    "deepseek-ai/DeepSeek-V3.2": 530.3,
                },
                "Profile B: Variable Workload (512/2k)": {
                    "meta-llama/Llama-3.3-70B-Instruct": 636.5,
                    "RedHatAI/Ministral-3-14B-Instruct-2512": 624.5,
                    "mistralai/Mistral-Medium-3.5-128B": {4: 622.3, 8: 515.8},
                    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8": 600.5,
                    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8": 585.6,
                    "openai/gpt-oss-120b": {1: 566.1, 4: 417.2},
                    "Qwen/Qwen3-VL-30B-A3B-Instruct": 560.7,
                    "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic": 556.4,
                    "deepseek-ai/DeepSeek-R1-0528": 535.9,
                    "deepseek-ai/DeepSeek-V3.2": 530.3,
                },
                "Profile D: Prefill Heavy (8k/1k)": {
                    "RedHatAI/Ministral-3-14B-Instruct-2512": 653.0,
                    "meta-llama/Llama-3.3-70B-Instruct": 634.5,
                    "mistralai/Mistral-Medium-3.5-128B": {4: 622.3, 8: 515.8},
                    "Qwen/Qwen3-VL-30B-A3B-Instruct": 603.3,
                    "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic": 586.8,
                    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8": 586.5,
                    "openai/gpt-oss-120b": {1: 582.9, 4: 470.5},
                    "nvidia/Llama-3.3-70B-Instruct-FP8": 580.9,
                    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8": 569.5,
                    "deepseek-ai/DeepSeek-R1-0528": 560.0,
                    "deepseek-ai/DeepSeek-V3.2": 544.7,
                },
            },
        },
        "MI300X": {
            "RHAIIS-3.2.5": {
                # Profile A: Balanced (1k/1k) and Profile B: Variable Workload (512/2k)
                "Profile A: Balanced (1k/1k)": {
                    "Qwen/Qwen3-235B-A22B-Instruct-2507": 339.41,
                    "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic": 431.71,
                    "RedHatAI/Llama-4-Maverick-17B-128E-Instruct-FP8": 339.11,
                    "RedHatAI/Qwen3-235B-A22B-FP8-dynamic": 375.16,
                    "deepseek-ai/DeepSeek-R1-0528": 393.71,
                    "meta-llama/Llama-3.3-70B-Instruct": 162.9,
                    "meta-llama/Llama-4-Maverick-17B-128E-Instruct": 355.97,
                },
                "Profile B: Variable Workload (512/2k)": {
                    "Qwen/Qwen3-235B-A22B-Instruct-2507": 339.41,
                    "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic": 431.71,
                    "RedHatAI/Llama-4-Maverick-17B-128E-Instruct-FP8": 339.11,
                    "RedHatAI/Qwen3-235B-A22B-FP8-dynamic": 375.16,
                    "deepseek-ai/DeepSeek-R1-0528": 393.71,
                    "meta-llama/Llama-3.3-70B-Instruct": 162.9,
                    "meta-llama/Llama-4-Maverick-17B-128E-Instruct": 355.97,
                },
                # Profile D: Prefill Heavy (8k/1k)
                "Profile D: Prefill Heavy (8k/1k)": {
                    "Qwen/Qwen3-235B-A22B-Instruct-2507": 404.65,
                    "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic": 437.76,
                    "RedHatAI/Llama-4-Maverick-17B-128E-Instruct-FP8": 375.08,
                    "RedHatAI/Qwen3-235B-A22B-FP8-dynamic": 390.74,
                    "deepseek-ai/DeepSeek-R1-0528": 399.13,
                    "meta-llama/Llama-3.3-70B-Instruct": 435.14,
                    "meta-llama/Llama-4-Maverick-17B-128E-Instruct": 390.4,
                },
            },
        },
    }

    def get_gpu_power(accelerator, model, version, profile, tp):
        """Look up GPU power consumption from measured data.

        Returns power in kW. Falls back to GPU_POWER_MAP if no specific data available.

        Args:
            accelerator: GPU type (H200, MI300X, etc.)
            model: Full model name (e.g., "meta-llama/Llama-3.3-70B-Instruct")
            version: RHAIIS version (e.g., "RHAIIS-3.2.5", "RHAIIS-3.2.5-sanity", etc.)
            profile: Profile name (e.g., "Profile A: Balanced (1k/1k)")
            tp: Tensor parallelism value

        Returns:
            Power consumption in kW
        """
        # Normalize version string - map variants like "RHAIIS-3.2.5-sanity" to "RHAIIS-3.2.5"
        # Check each known version key and pick the first that matches as a substring
        normalized_version = version
        for known_ver in sorted(
            GPU_POWER_DATA.get(accelerator, {}).keys(), key=len, reverse=True
        ):
            if known_ver in str(version):
                normalized_version = known_ver
                break

        # Try to find specific power data
        if accelerator in GPU_POWER_DATA:
            acc_data = GPU_POWER_DATA[accelerator]
            if normalized_version in acc_data:
                version_data = acc_data[normalized_version]
                if profile in version_data:
                    profile_data = version_data[profile]
                    if model in profile_data:
                        power_value = profile_data[model]
                        # Handle TP-specific values (dict) vs single values
                        if isinstance(power_value, dict):
                            # Look up by TP value, default to TP=4 if not found
                            power_watts = power_value.get(
                                tp, power_value.get(4, list(power_value.values())[0])
                            )
                        else:
                            power_watts = power_value
                        # Convert Watts to kW
                        return power_watts / 1000.0

        # Fallback to generic GPU_POWER_MAP
        return GPU_POWER_MAP.get(accelerator, DEFAULT_GPU_POWER)

    # Initialize session state for expander
    if "energy_expanded" not in st.session_state:
        st.session_state.energy_expanded = False

    def keep_energy_expander_open():
        """Keep the energy expander open when filters change."""
        st.session_state.energy_expanded = True

    if use_expander:
        ctx = st.expander(
            "🌱 Energy Computation", expanded=st.session_state.energy_expanded
        )
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        if not use_expander:
            st.subheader("🌱 Energy Computation")
        st.markdown(
            """
            <p style="font-size: 1.3rem;">
            This section computes energy consumption and carbon footprint for GPU-based inference
            performance benchmarking runs using measured GPU power from Grafana metrics.
            </p>
            """,
            unsafe_allow_html=True,
        )

        # All reference buttons on one line
        btn_col1, btn_col2, btn_col3, btn_col4 = st.columns([1, 1, 1, 1])

        with btn_col1:
            with st.popover("📐 Formulas & Variables"):
                st.markdown(
                    """
                    **Variables:**
                    | Variable | Description |
                    |----------|-------------|
                    | `n` | Number of GPUs to run model (TP) |
                    | `NR` | Number of replicas |
                    | `PI` | Avg Power per GPU (kW) |
                    | `TH` | Runtime (hours) |

                    ---

                    **Formulas:**

                    Avg Power to run model:
                    ```
                    P_model = PI x n
                    ```

                    GPU Energy (kWh):
                    ```
                    P_GPU = (PI x n x NR) x TH
                    ```

                    Total Energy:
                    ```
                    P_TOTAL = P_GPU + P_CPU + P_STORAGE
                    ```
                    """
                )

        with btn_col2:
            with st.popover("📋 Example"):
                st.markdown(
                    """
                    **Scenario:** granite-13b-instruct-v2 on L40S

                    | Parameter | Symbol | Value |
                    |-----------|--------|-------|
                    | Power per GPU | PI | 0.275 kW |
                    | GPU Count | n | 2 |
                    | Replicas | NR | 2 |
                    | Runtime | TH | 3 hours |

                    ---

                    **Step 1:** Average Power
                    ```
                    P_model = PI x n
                          = 0.275 x 2
                          = 0.550 kW
                    ```

                    **Step 2:** GPU Energy
                    ```
                    P_GPU = P_model x NR x TH
                          = 0.550 x 2 x 3
                          = 3.3 kWh
                    ```
                    """
                )

        with btn_col3:
            with st.popover("⚡ GPU Power Reference"):
                st.markdown(
                    """
                    **How Power Values Are Calculated:**

                    For **RHAIIS 3.2.5** on H200 and MI300X, power values
                    are **measured** from Grafana metrics:
                    - **H200**: DCGM exporter (`DCGM_FI_DEV_POWER_USAGE`)
                    - **MI300X**: ROCm-SMI (`gpu_power_usage`)

                    Values are averaged per GPU across benchmark runs
                    for each model and ISL/OSL profile combination.

                    ---

                    **Reference TDP Values:**

                    | Accelerator | TDP (kW) |
                    |-------------|----------|
                    | H200 | 0.700 |
                    | MI300X | 0.750 |

                    *Actual inference power varies by model and workload,
                    typically 55-85% of TDP.*
                    """
                )

        # Calculate energy for filtered data
        st.markdown("---")
        st.markdown("#### ⚡ Energy Calculation")

        # Determine which versions have measured GPU power data and their supported accelerators
        supported_versions = set()
        version_accelerators = {}
        for accel, acc_data in GPU_POWER_DATA.items():
            for ver in acc_data:
                supported_versions.add(ver)
                version_accelerators.setdefault(ver, []).append(accel)
        supported_versions = sorted(supported_versions, reverse=True)

        st.info(
            "💡 **Note:** Energy computation uses measured GPU power from Grafana metrics "
            f"(DCGM/ROCm-SMI). Measured data available for: **{', '.join(supported_versions)}**."
        )

        # Flag to track if we should show energy calculations
        show_energy_calculations = True
        energy_filtered_df = None

        if full_df is not None and not full_df.empty:
            if "version" in full_df.columns and "accelerator" in full_df.columns:
                # Filter to versions that have measured power data
                energy_base_df = full_df[full_df["version"].isin(supported_versions)]

                if energy_base_df.empty:
                    st.warning(
                        f"⚠️ No data available for versions with measured power data ({', '.join(supported_versions)})."
                    )
                    show_energy_calculations = False
                else:
                    # Create independent filters for this section
                    st.markdown("##### Select Filters for Energy Calculation")

                    (
                        energy_filter_col1,
                        energy_filter_col2,
                        energy_filter_col3,
                        energy_filter_col4,
                    ) = st.columns(4)

                    # Filter 1: Version
                    with energy_filter_col1:
                        available_versions = sorted(
                            energy_base_df["version"].unique().tolist(), reverse=True
                        )
                        selected_energy_version = st.selectbox(
                            "RHAIIS Version",
                            available_versions,
                            index=0,
                            key="energy_version_filter",
                            help="Select the RHAIIS version for energy calculation",
                            on_change=keep_energy_expander_open,
                        )

                    # Filter by version and its supported accelerators
                    allowed_accels = version_accelerators.get(
                        selected_energy_version, []
                    )
                    version_filtered_df = energy_base_df[
                        (energy_base_df["version"] == selected_energy_version)
                        & (energy_base_df["accelerator"].isin(allowed_accels))
                    ]

                    # Filter 2: Accelerator
                    with energy_filter_col2:
                        available_accelerators = sorted(
                            version_filtered_df["accelerator"].unique().tolist()
                        )
                        selected_energy_accelerators = st.multiselect(
                            "Accelerator(s)",
                            available_accelerators,
                            default=available_accelerators,
                            key="energy_accelerator_filter",
                            help="Select accelerators for energy calculation",
                            on_change=keep_energy_expander_open,
                        )

                    # Filter accelerator first for dependent filters
                    if selected_energy_accelerators:
                        acc_filtered_df = version_filtered_df[
                            version_filtered_df["accelerator"].isin(
                                selected_energy_accelerators
                            )
                        ]
                    else:
                        acc_filtered_df = version_filtered_df

                    # Filter 3: Profile (ISL/OSL) - single select
                    with energy_filter_col3:
                        if "profile" in acc_filtered_df.columns:
                            available_profiles = sorted(
                                acc_filtered_df["profile"].unique().tolist()
                            )
                            # Default to profiles that have measured power data
                            measured_profiles = [
                                "Profile A: Balanced (1k/1k)",
                                "Profile B: Variable Workload (512/2k)",
                                "Profile D: Prefill Heavy (8k/1k)",
                            ]
                            # Find first measured profile available, else use first available
                            default_profile_idx = 0
                            for i, p in enumerate(available_profiles):
                                if p in measured_profiles:
                                    default_profile_idx = i
                                    break

                            selected_energy_profile = st.selectbox(
                                "ISL/OSL Profile",
                                available_profiles,
                                index=default_profile_idx,
                                format_func=_profile_option_label,
                                key="energy_profile_filter",
                                help="Select ISL/OSL profile for energy calculation",
                                on_change=keep_energy_expander_open,
                            )
                            _render_profile_guide_popover()
                        else:
                            selected_energy_profile = None

                    # Filter by profile for model list
                    if selected_energy_profile:
                        profile_filtered_df = acc_filtered_df[
                            acc_filtered_df["profile"] == selected_energy_profile
                        ]
                    else:
                        profile_filtered_df = acc_filtered_df

                    # Filter 4: Model
                    with energy_filter_col4:
                        available_models = sorted(
                            profile_filtered_df["model"].unique().tolist()
                        )
                        # Show short model names in selection
                        model_display = {
                            m: m.split("/")[-1] if "/" in m else m
                            for m in available_models
                        }

                        selected_energy_models = st.multiselect(
                            "Model(s)",
                            available_models,
                            default=available_models,
                            format_func=lambda x: model_display.get(x, x),
                            key="energy_model_filter",
                            help="Select models for energy calculation",
                            on_change=keep_energy_expander_open,
                        )

                    # Apply all filters
                    energy_filtered_df = version_filtered_df.copy()

                    if selected_energy_accelerators:
                        energy_filtered_df = energy_filtered_df[
                            energy_filtered_df["accelerator"].isin(
                                selected_energy_accelerators
                            )
                        ]

                    if selected_energy_profile:
                        energy_filtered_df = energy_filtered_df[
                            energy_filtered_df["profile"] == selected_energy_profile
                        ]

                    if selected_energy_models:
                        energy_filtered_df = energy_filtered_df[
                            energy_filtered_df["model"].isin(selected_energy_models)
                        ]

                    if energy_filtered_df.empty:
                        st.warning("⚠️ No data matches the selected filters.")
                        show_energy_calculations = False
                    else:
                        _render_methodology_note(energy_filtered_df["version"].unique())

                    st.markdown("---")
            else:
                st.warning(
                    "⚠️ Required columns (version, accelerator) not available in the data."
                )
                show_energy_calculations = False
        else:
            st.warning("⚠️ No data available.")
            show_energy_calculations = False

        def _build_energy_rows(source_df, measured_only=False):
            """Compute energy rows from a benchmark DataFrame."""
            rows = []
            if "intended concurrency" in source_df.columns:
                conc_col = "intended concurrency"
            elif "measured concurrency" in source_df.columns:
                conc_col = "measured concurrency"
            else:
                conc_col = None

            for (model, accelerator, tp, profile, version), group in source_df.groupby(
                ["model", "accelerator", "TP", "profile", "version"]
            ):
                if conc_col:
                    num_concurrencies = group[conc_col].nunique()
                else:
                    num_concurrencies = len(group)
                seconds_per_conc = 450 if "3.4" in str(version) else 600
                runtime_seconds = num_concurrencies * seconds_per_conc
                runtime_minutes = runtime_seconds / 60
                runtime_hours = runtime_seconds / 3600
                gpu_count = int(tp)
                replicas = 1

                gpu_power = get_gpu_power(accelerator, model, version, profile, int(tp))
                avg_power = gpu_power * gpu_count
                gpu_energy = avg_power * replicas * runtime_hours

                avg_output_throughput = 0
                total_tokens = 0
                energy_per_1m_tokens = None

                if "output_tok/sec" in group.columns:
                    tput_group = group
                    if conc_col:
                        if profile in ("Profile D: Prefill Heavy (8k/1k)",):
                            tput_group = group[group[conc_col] <= 100]
                        else:
                            tput_group = group[group[conc_col] <= 300]
                    if tput_group.empty:
                        tput_group = group
                    avg_output_throughput = tput_group["output_tok/sec"].mean()
                    if pd.notna(avg_output_throughput) and avg_output_throughput > 0:
                        total_tokens = avg_output_throughput * runtime_seconds
                        if total_tokens > 0:
                            energy_per_1m_tokens = (gpu_energy * 1e9) / total_tokens

                normalized_version = version
                for known_ver in sorted(
                    GPU_POWER_DATA.get(accelerator, {}).keys(), key=len, reverse=True
                ):
                    if known_ver in str(version):
                        normalized_version = known_ver
                        break
                using_measured = (
                    accelerator in GPU_POWER_DATA
                    and normalized_version in GPU_POWER_DATA.get(accelerator, {})
                    and profile
                    in GPU_POWER_DATA.get(accelerator, {}).get(normalized_version, {})
                    and model
                    in GPU_POWER_DATA.get(accelerator, {})
                    .get(normalized_version, {})
                    .get(profile, {})
                )

                if measured_only and not using_measured:
                    continue

                rows.append(
                    {
                        "Model": model,
                        "Version": version,
                        "ISL/OSL": clean_profile_name(profile),
                        "Accelerator": _accel_display(accelerator),
                        "TP (GPUs Used)": gpu_count,
                        "No of Nodes": replicas,
                        "Concurrencies": num_concurrencies,
                        "Benchmark Duration (min)": runtime_minutes,
                        "Benchmark Duration (hrs)": round(runtime_hours, 2),
                        "Avg Throughput (tok/s)": round(avg_output_throughput, 1)
                        if avg_output_throughput > 0
                        else "N/A",
                        "Total Tokens Generated": f"{int(total_tokens):,}"
                        if total_tokens > 0
                        else "N/A",
                        "Power per GPU (kW)": gpu_power,
                        "Total Power Draw (kW)": round(avg_power, 3),
                        "Total Energy Used (kWh)": round(gpu_energy, 3),
                        "Energy/1M Tokens (Wh)": round(energy_per_1m_tokens, 2)
                        if energy_per_1m_tokens
                        else "N/A",
                        "Data Source": "📊 Measured"
                        if using_measured
                        else "📈 Estimated",
                    }
                )
            return rows

        if (
            show_energy_calculations
            and energy_filtered_df is not None
            and not energy_filtered_df.empty
        ):
            energy_data = _build_energy_rows(energy_filtered_df)

            if energy_data:
                energy_df = pd.DataFrame(energy_data)

                # Sort by energy consumption descending
                energy_df = energy_df.sort_values(
                    "Total Energy Used (kWh)", ascending=False
                )

                # Get highest and lowest energy configs
                max_energy = energy_df["Total Energy Used (kWh)"].max()
                min_energy = energy_df["Total Energy Used (kWh)"].min()
                max_config = energy_df.loc[
                    energy_df["Total Energy Used (kWh)"].idxmax()
                ]
                min_config = energy_df.loc[
                    energy_df["Total Energy Used (kWh)"].idxmin()
                ]

                # Get most efficient config (lowest energy per 1M tokens)
                # Filter out N/A values for energy efficiency comparison
                efficiency_df = energy_df[
                    energy_df["Energy/1M Tokens (Wh)"] != "N/A"
                ].copy()
                best_efficiency_config = None
                best_efficiency_value = None
                if not efficiency_df.empty:
                    efficiency_df["efficiency_numeric"] = pd.to_numeric(
                        efficiency_df["Energy/1M Tokens (Wh)"], errors="coerce"
                    )
                    valid_efficiency = efficiency_df.dropna(
                        subset=["efficiency_numeric"]
                    )
                    if not valid_efficiency.empty:
                        best_efficiency_config = valid_efficiency.loc[
                            valid_efficiency["efficiency_numeric"].idxmin()
                        ]
                        best_efficiency_value = best_efficiency_config[
                            "efficiency_numeric"
                        ]

                # Display meaningful metrics
                metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
                with metric_col1:
                    st.metric(
                        "⬆️ Highest Energy",
                        f"{max_energy:.3f} kWh",
                        help=f"{max_config['Model']} on {max_config['Accelerator']} (TP={max_config['TP (GPUs Used)']})",
                    )
                    st.caption(
                        f"{max_config['Model'][:20]}... | {max_config['Accelerator']}"
                        if len(max_config["Model"]) > 20
                        else f"{max_config['Model']} | {max_config['Accelerator']}"
                    )
                with metric_col2:
                    st.metric(
                        "⬇️ Lowest Energy",
                        f"{min_energy:.3f} kWh",
                        help=f"{min_config['Model']} on {min_config['Accelerator']} (TP={min_config['TP (GPUs Used)']})",
                    )
                    st.caption(
                        f"{min_config['Model'][:20]}... | {min_config['Accelerator']}"
                        if len(min_config["Model"]) > 20
                        else f"{min_config['Model']} | {min_config['Accelerator']}"
                    )
                with metric_col3:
                    energy_range = max_energy - min_energy
                    st.metric(
                        "📊 Energy Range",
                        f"{energy_range:.3f} kWh",
                        help="Difference between highest and lowest energy configurations",
                    )
                    st.caption(f"{len(energy_df)} configurations")

                with metric_col4:
                    if (
                        best_efficiency_config is not None
                        and best_efficiency_value is not None
                    ):
                        st.metric(
                            "⚡ Best Efficiency",
                            f"{best_efficiency_value:.1f} Wh/1M tok",
                            help=f"Most energy-efficient: {best_efficiency_config['Model']} on {best_efficiency_config['Accelerator']} (TP={best_efficiency_config['TP (GPUs Used)']})",
                        )
                        st.caption(
                            f"{best_efficiency_config['Model'][:15]}... | {best_efficiency_config['Accelerator']}"
                            if len(best_efficiency_config["Model"]) > 15
                            else f"{best_efficiency_config['Model']} | {best_efficiency_config['Accelerator']}"
                        )
                    else:
                        st.metric(
                            "⚡ Best Efficiency",
                            "N/A",
                            help="Throughput data not available to calculate efficiency",
                        )

                st.markdown("##### Detailed Breakdown")
                st.caption(
                    "💡 **Tip:** Hover over column headers to see detailed explanations of each metric."
                )

                # Configure column display
                column_config = {
                    "Model": st.column_config.TextColumn(
                        "Model",
                        width="large",
                        help="The LLM model being benchmarked (e.g., meta-llama/Llama-3.3-70B-Instruct, deepseek-ai/DeepSeek-R1-0528).",
                    ),
                    "Version": st.column_config.TextColumn(
                        "Version",
                        width="small",
                        help="RHAIIS release version used for this benchmark run.",
                    ),
                    "ISL/OSL": st.column_config.TextColumn(
                        "ISL/OSL",
                        width="small",
                        help="Input Sequence Length / Output Sequence Length profile used for the benchmark (e.g., 1k/1k, 512/2k, 8k/1k).",
                    ),
                    "Accelerator": st.column_config.TextColumn(
                        "Accelerator",
                        width="small",
                        help="GPU hardware used for inference. H200 = NVIDIA H200 (700W TDP), MI300X = AMD MI300X (750W TDP).",
                    ),
                    "TP (GPUs Used)": st.column_config.NumberColumn(
                        "TP (GPUs Used)",
                        help="Tensor Parallelism - the number of GPUs the model is distributed across. Higher TP allows larger models but increases power consumption proportionally.",
                        format="%d",
                    ),
                    "No of Nodes": st.column_config.NumberColumn(
                        "No of Nodes",
                        help="Number of server nodes running the model. For RHAIIS single-node deployments, this is always 1.",
                    ),
                    "Concurrencies": st.column_config.NumberColumn(
                        "Concurrencies",
                        help="Number of different concurrent user load levels tested (e.g., 1, 50, 100, 200, 300, 400, 500, 650 users). Each level runs for ~7.5 min (3.4+) or ~10 min (older).",
                    ),
                    "Benchmark Duration (min)": st.column_config.NumberColumn(
                        "Benchmark Duration (min)",
                        help="Total benchmark duration in minutes. Calculated as: Number of Concurrencies x duration per level (7.5 or 10 min).",
                        format="%d",
                    ),
                    "Benchmark Duration (hrs)": st.column_config.NumberColumn(
                        "Benchmark Duration (hrs)",
                        help="Total benchmark duration converted to hours. Used for energy calculations (kWh = kW x hours).",
                        format="%.2f",
                    ),
                    "Avg Throughput (tok/s)": st.column_config.TextColumn(
                        "Avg Throughput (tok/s)",
                        help="Average output token generation rate across all concurrency levels. Measures how fast the model produces tokens during inference.",
                    ),
                    "Total Tokens Generated": st.column_config.TextColumn(
                        "Total Tokens Generated",
                        help="Estimated total output tokens generated during the benchmark. Formula: Avg Throughput (tok/s) x Runtime (seconds). Used for efficiency calculations.",
                    ),
                    "Power per GPU (kW)": st.column_config.NumberColumn(
                        "Power per GPU (kW)",
                        help="Average power consumption per GPU in kilowatts during inference. Measured from Grafana metrics (DCGM for H200, ROCm-SMI for MI300X).",
                        format="%.3f",
                    ),
                    "Total Power Draw (kW)": st.column_config.NumberColumn(
                        "Total Power Draw (kW)",
                        help="Total average power for all GPUs running the model. Formula: Power per GPU x TP (number of GPUs).",
                        format="%.3f",
                    ),
                    "Total Energy Used (kWh)": st.column_config.NumberColumn(
                        "Total Energy Used (kWh)",
                        help="Total GPU energy consumed during the benchmark in kilowatt-hours. Formula: Total Power Draw (kW) x No of Nodes x Benchmark Duration (hrs). Does not include CPU or storage energy.",
                        format="%.3f",
                    ),
                    "Energy/1M Tokens (Wh)": st.column_config.TextColumn(
                        "Energy/1M Tokens (Wh)",
                        help="Energy efficiency metric in Watt-hours per 1 million tokens. Formula: (Total Energy Used in kWh x 1e9) ÷ Total Tokens. LOWER values = MORE efficient. Best metric for comparing energy efficiency across different models and hardware at production scale.",
                    ),
                    "Data Source": st.column_config.TextColumn(
                        "Data Source",
                        help="📊 Measured = Power values from actual Grafana/Prometheus metrics during benchmarks. 📈 Estimated = Using typical inference power values (fallback when measured data unavailable).",
                        width="small",
                    ),
                }

                st.dataframe(
                    energy_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config=column_config,
                )

                SHOW_ENERGY_DOWNLOAD_BUTTONS = (
                    False  # flip to True to show download buttons
                )
                if SHOW_ENERGY_DOWNLOAD_BUTTONS:
                    dl_col1, dl_col2, dl_col3 = st.columns([1, 1, 1])
                    with dl_col1:
                        csv_data = energy_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="📥 Download Table as CSV",
                            data=csv_data,
                            file_name="energy_computation.csv",
                            mime="text/csv",
                            key="energy_csv_download",
                        )
                    with dl_col2:
                        all_profiles_base = version_filtered_df.copy()
                        if selected_energy_accelerators:
                            all_profiles_base = all_profiles_base[
                                all_profiles_base["accelerator"].isin(
                                    selected_energy_accelerators
                                )
                            ]
                        if selected_energy_models:
                            all_profiles_base = all_profiles_base[
                                all_profiles_base["model"].isin(selected_energy_models)
                            ]
                        all_profiles_rows = _build_energy_rows(
                            all_profiles_base, measured_only=True
                        )
                        if all_profiles_rows:
                            all_profiles_df = pd.DataFrame(
                                all_profiles_rows
                            ).sort_values(
                                ["ISL/OSL", "Total Energy Used (kWh)"],
                                ascending=[True, False],
                            )
                            all_csv = all_profiles_df.to_csv(index=False).encode(
                                "utf-8"
                            )
                            st.download_button(
                                label="📥 Download All Profiles as CSV",
                                data=all_csv,
                                file_name="energy_computation_all_profiles.csv",
                                mime="text/csv",
                                key="energy_all_profiles_csv_download",
                            )
                    with dl_col3:
                        all_versions_rows = _build_energy_rows(
                            energy_base_df, measured_only=True
                        )
                        if all_versions_rows:
                            all_versions_df = pd.DataFrame(
                                all_versions_rows
                            ).sort_values(
                                ["Version", "ISL/OSL", "Total Energy Used (kWh)"],
                                ascending=[False, True, False],
                            )
                            all_ver_csv = all_versions_df.to_csv(index=False).encode(
                                "utf-8"
                            )
                            st.download_button(
                                label="📥 Download All Versions as CSV",
                                data=all_ver_csv,
                                file_name="energy_computation_all_versions.csv",
                                mime="text/csv",
                                key="energy_all_versions_csv_download",
                            )

                st.caption(
                    "💡 **Note:** Benchmark Duration calculated as # of Concurrencies x duration per level "
                    "(7.5 min for 3.4 releases, 10 min for previous releases). "
                    "Power per GPU values are from Grafana metrics (DCGM/ROCm-SMI). "
                    "**Energy/1M Tokens** is a normalized efficiency metric for comparing across hardware at production scale."
                )

                # Additional Energy Components below the table
                with st.popover("📝 Additional Energy Components"):
                    st.markdown(
                        """
                        **CPU Energy:**
                        Both deployment types should account for
                        CPU utilization of the server running the GPU.
                        Computed separately and added to total.

                        **Storage Energy:**
                        For dedicated deployments, include model
                        storage energy (e.g., IBM COS).
                        """
                    )
            else:
                st.info(
                    "No data available for energy calculation with current filter selections."
                )


@st.fragment
def render_runtime_configs_section(filtered_df, use_expander=True):
    """⚙️ Runtime Server Configs Section - Complete functionality from original."""
    if use_expander:
        if "runtime_configs_expanded" not in st.session_state:
            st.session_state.runtime_configs_expanded = False
        ctx = st.expander(
            "⚙️ Runtime Server Configs Used",
            expanded=st.session_state.runtime_configs_expanded,
        )
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        if not use_expander:
            st.subheader("⚙️ Runtime Server Configs Used")
        if "runtime_args" in filtered_df.columns:
            st.markdown(
                "**Runtime arguments and environment variables for your current filter selections:**"
            )
            st.info(
                "📊 **Column Legend**: Shows the server runtime arguments and configured environment variables for each Model + Accelerator + Version + Label + TP combination that matches your current filters."
            )

            if "label" not in filtered_df.columns:
                filtered_df = filtered_df.copy()
                filtered_df["label"] = DEFAULT_LABEL
            has_environment_variables = (
                "env_vars" in filtered_df.columns
                and filtered_df["env_vars"]
                .fillna("")
                .astype(str)
                .str.strip()
                .ne("")
                .any()
            )
            config_keys = ["model", "accelerator", "version", "label", "TP"]
            if has_environment_variables:
                config_keys.append("env_vars")
            unique_configs = filtered_df.drop_duplicates(subset=config_keys)

            if not unique_configs.empty:
                config_columns = [
                    "model",
                    "accelerator",
                    "version",
                    "label",
                    "TP",
                    "runtime_args",
                ]
                if has_environment_variables:
                    config_columns.append("env_vars")
                display_runtime_df = unique_configs[config_columns].copy()
                if has_environment_variables:
                    display_runtime_df["env_vars"] = (
                        display_runtime_df["env_vars"].fillna("").astype(str)
                    )
                display_runtime_df["label"] = display_runtime_df["label"].map(
                    display_label
                )
                display_runtime_df = display_runtime_df.rename(
                    columns={
                        "model": "Model",
                        "accelerator": "Accelerator",
                        "version": "Version",
                        "label": "Label",
                        "TP": "TP",
                        "runtime_args": "Runtime Arguments",
                        "env_vars": "Environment Variables",
                    }
                )

                # Sort by Version, then Model, then Accelerator
                display_runtime_df = display_runtime_df.sort_values(
                    ["Version", "Model", "Accelerator"]
                )
                display_runtime_df.reset_index(drop=True, inplace=True)
                display_runtime_df.insert(
                    0, "Config #", range(1, len(display_runtime_df) + 1)
                )

                summary_col1, summary_col2, summary_col3 = st.columns(3)
                with summary_col1:
                    st.metric("Total Configurations", len(display_runtime_df))
                with summary_col2:
                    unique_servers = display_runtime_df["Version"].nunique()
                    st.metric("Unique Inference Server versions", unique_servers)
                with summary_col3:
                    unique_models = display_runtime_df["Model"].nunique()
                    st.metric("Unique Models", unique_models)

                df = display_runtime_df.copy()

                row_height = 35
                header_height = 40
                padding = 20
                dynamic_height = min(
                    max(len(df) * row_height + header_height + padding, 150), 600
                )

                table_columns = [
                    "Config #",
                    "Model",
                    "Accelerator",
                    "Version",
                    "Label",
                    "TP",
                    "Runtime Arguments",
                ]
                table_column_config = {
                    "Config #": st.column_config.NumberColumn(
                        "Config No", width=80, pinned=True
                    ),
                    "Model": st.column_config.TextColumn(
                        "Model", width=380, pinned=True
                    ),
                    "Accelerator": st.column_config.TextColumn(
                        "Accelerator", width=80, pinned=True
                    ),
                    "Version": st.column_config.TextColumn(
                        "Version", width=120, pinned=True
                    ),
                    "Label": st.column_config.TextColumn("Label", width=180),
                    "TP": st.column_config.NumberColumn("TP", width=60),
                    "Runtime Arguments": st.column_config.TextColumn(
                        "Runtime Args", width=1800
                    ),
                }
                if has_environment_variables:
                    table_columns.append("Environment Variables")
                    table_column_config["Environment Variables"] = (
                        st.column_config.TextColumn("Environment Variables", width=900)
                    )

                st.dataframe(
                    df[table_columns],
                    use_container_width=True,
                    hide_index=True,
                    height=dynamic_height,
                    column_config=table_column_config,
                )

                options = [
                    (
                        i,
                        f"Config {r['Config #']} – {r['Model']} / {r['Accelerator']} / {r['Version']} / {r['Label']} / TP{r['TP']}",
                    )
                    for i, r in df.iterrows()
                ]
                idx = st.selectbox(
                    "Show full runtime configuration for:",
                    options,
                    format_func=lambda x: x[1],
                    key="runtime_config_selector",
                    on_change=keep_expander_open,
                    args=("runtime_configs_expanded",),
                )[0]

                args = df.loc[idx, "Runtime Arguments"]
                st.markdown("**Runtime Arguments**")
                st.code(args, language="bash")
                if has_environment_variables:
                    env_vars = df.loc[idx, "Environment Variables"]
                    st.markdown("**Environment Variables**")
                    if env_vars:
                        st.code(env_vars, language="json")
                    else:
                        st.caption("No environment variables configured for this run.")

            else:
                st.warning(
                    "No runtime configurations found for the current filter selections."
                )
        else:
            st.error(
                "Runtime arguments column not found in the data. Please ensure the CSV file contains a 'runtime_args' column."
            )


@st.fragment
def render_view_logs_section(filtered_df, use_expander=True):
    """📋 View Logs Section - Fetch and display logs from S3 for selected runs."""
    if use_expander:
        if "view_logs_expanded" not in st.session_state:
            st.session_state.view_logs_expanded = False
        ctx = st.expander(
            "📋 View Logs",
            expanded=st.session_state.view_logs_expanded,
        )
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        if not use_expander:
            st.subheader("📋 View Logs")

        if "uuid" not in filtered_df.columns:
            st.info("No UUID column available in the data.")
            return

        logs_df = (
            filtered_df.dropna(subset=["uuid"]).drop_duplicates(subset=["uuid"]).copy()
        )
        if logs_df.empty:
            st.info("No UUIDs available for the current filter selection.")
            return
        if "label" not in logs_df.columns:
            logs_df["label"] = DEFAULT_LABEL

        labels = (
            logs_df["model"].fillna("?")
            + " | "
            + logs_df["accelerator"].fillna("?")
            + " | "
            + logs_df["version"].fillna("?")
            + " | label="
            + logs_df["label"].map(display_label)
            + " | "
            + logs_df["uuid"].astype(str)
        )
        options = list(zip(logs_df["uuid"], labels))

        selected = st.selectbox(
            "Select a run to view its log:",
            options,
            format_func=lambda x: x[1],
            key="view_logs_selector",
            on_change=keep_expander_open,
            args=("view_logs_expanded",),
        )

        if selected:
            uuid_str = selected[0]

            st.markdown(
                """
                <style>
                    div[data-testid="stMainBlockContainer"] .view-logs-btn button {
                        padding: 0.65rem 1.5rem;
                        font-size: 1.05rem;
                        font-weight: 600;
                        border-radius: 8px;
                        letter-spacing: 0.02em;
                        transition: all 0.2s ease;
                        box-shadow: 0 2px 6px rgba(0,0,0,0.10);
                        background-color: #cc0000 !important;
                        color: white !important;
                        border: none !important;
                    }
                    div[data-testid="stMainBlockContainer"] .view-logs-btn button:hover {
                        transform: translateY(-1px);
                        box-shadow: 0 4px 12px rgba(0,0,0,0.18);
                        background-color: #a30000 !important;
                    }
                    div[data-testid="stMainBlockContainer"] .view-logs-btn button:active {
                        background-color: #8c0000 !important;
                        transform: translateY(0);
                    }
                </style>
                """,
                unsafe_allow_html=True,
            )

            col_fetch, col_spacer = st.columns([1, 2])
            with col_fetch:
                st.markdown('<div class="view-logs-btn">', unsafe_allow_html=True)
                if st.button(
                    "🔍  Fetch Log",
                    key="fetch_log_btn",
                    type="primary",
                    use_container_width=True,
                ):
                    st.session_state._fetched_log_uuid = uuid_str
                    st.session_state._fetched_log_result = fetch_log_from_s3(uuid_str)
                    st.session_state._show_full_log = False
                st.markdown("</div>", unsafe_allow_html=True)

            cached = st.session_state.get("_fetched_log_result")
            if cached and st.session_state.get("_fetched_log_uuid") == uuid_str:
                success, content = cached
                if success:
                    startup_marker = "Application startup complete."
                    marker_pos = content.find(startup_marker)
                    has_startup = marker_pos != -1

                    if has_startup and not st.session_state.get("_show_full_log"):
                        truncated = content[: marker_pos + len(startup_marker)]
                        st.success(f"Log loaded for UUID: `{uuid_str}` (startup only)")
                        st.text_area(
                            "Log output (startup)",
                            value=truncated,
                            height=300,
                            disabled=True,
                            key="view_logs_content",
                        )
                        col_full, col_dl = st.columns(2)
                        with col_full:
                            st.markdown(
                                '<div class="view-logs-btn">', unsafe_allow_html=True
                            )
                            if st.button(
                                "📄  Show Full Log",
                                key="show_full_log_btn",
                                use_container_width=True,
                            ):
                                st.session_state._show_full_log = True
                                st.rerun(scope="fragment")
                            st.markdown("</div>", unsafe_allow_html=True)
                        with col_dl:
                            st.markdown(
                                '<div class="view-logs-btn">', unsafe_allow_html=True
                            )
                            st.download_button(
                                "⬇️  Download Full Log",
                                data=content,
                                file_name=f"{uuid_str}.log",
                                mime="text/plain",
                                key="download_log_btn",
                                use_container_width=True,
                            )
                            st.markdown("</div>", unsafe_allow_html=True)
                    else:
                        st.success(f"Log loaded for UUID: `{uuid_str}`")
                        st.text_area(
                            "Log output",
                            value=content,
                            height=500,
                            disabled=True,
                            key="view_logs_content_full",
                        )
                        st.markdown(
                            '<div class="view-logs-btn">', unsafe_allow_html=True
                        )
                        st.download_button(
                            "⬇️  Download Full Log",
                            data=content,
                            file_name=f"{uuid_str}.log",
                            mime="text/plain",
                            key="download_log_full_btn",
                            use_container_width=True,
                        )
                        st.markdown("</div>", unsafe_allow_html=True)
                else:
                    st.warning(content)


@st.fragment
def render_filtered_data_section(filtered_df, per_turn_df=None, use_expander=True):
    """📄 Filtered Data Display Section - View only, no download functionality."""
    if use_expander:
        ctx = st.expander("📄 Filtered Data from the above filters", expanded=False)
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        if not use_expander:
            st.subheader("📄 Filtered Data")

        _has_per_turn = per_turn_df is not None and not per_turn_df.empty
        if _has_per_turn:
            _show_per_turn = st.toggle(
                "🔄 Show per-turn rows",
                value=False,
                key="filtered_data_show_per_turn",
                help="Switch between aggregate rows (one per concurrency level) and per-turn breakdown rows",
            )
        else:
            _show_per_turn = False

        st.info(
            "💡 **Tips**: Hover over column headers to see detailed descriptions of each field. "
            "Select a row to view its server log."
            + (
                " Per-turn rows (turn_index 0, 1, 2…) are shown below each aggregate row."
                if _show_per_turn and _has_per_turn
                else ""
            )
        )
        display_filtered_df = filtered_df.copy()
        if _show_per_turn and _has_per_turn:
            display_filtered_df = (
                pd.concat([filtered_df, per_turn_df], ignore_index=True)
                .sort_values(
                    ["model", "intended concurrency", "turn_index"],
                    key=lambda s: pd.to_numeric(s, errors="coerce").fillna(
                        -1 if s.name == "turn_index" else s.rank(method="dense")
                    ),
                )
                .reset_index(drop=True)
            )
        else:
            display_filtered_df = filtered_df.copy().reset_index(drop=True)
            if "turn_index" in display_filtered_df.columns:
                display_filtered_df = display_filtered_df.drop(columns=["turn_index"])
        if "label" in display_filtered_df.columns:
            display_filtered_df["label"] = display_filtered_df["label"].map(
                display_label
            )
        display_filtered_df.reset_index(drop=True, inplace=True)
        display_filtered_df.insert(0, "Row #", range(1, len(display_filtered_df) + 1))

        # Add Run Date column from guidellm_start_time_ms (epoch milliseconds)
        def convert_epoch_to_date(row):
            """Convert epoch milliseconds to date string."""
            start_time = row.get("guidellm_start_time_ms")
            if pd.notna(start_time) and start_time != "":
                try:
                    # Convert milliseconds to seconds and create datetime
                    from datetime import datetime

                    timestamp_sec = int(start_time) / 1000
                    dt = datetime.fromtimestamp(timestamp_sec)
                    return dt.strftime("%Y-%m-%d")
                except (ValueError, TypeError, OSError):
                    return None
            return None

        display_filtered_df["Run Date"] = display_filtered_df.apply(
            convert_epoch_to_date, axis=1
        )

        # Use the shared link builder also used by Compare Versions.
        display_filtered_df = add_observability_links(
            display_filtered_df, MLFLOW_BASE_URL, MLFLOW_WORKSPACE
        )

        display_filtered_df["view_logs_link"] = False

        # Drop internal columns not useful for display
        for _drop_col in (
            "custom_isl_osl",
            "multiturn_isl_osl",
            "mlflow_run_id",
            "mlflow_experiment_id",
        ):
            if _drop_col in display_filtered_df.columns:
                display_filtered_df = display_filtered_df.drop(columns=[_drop_col])

        # Reorder columns to place grafana_metrics_link after TP, mlflow_link after that, view_logs_link after that, and Run Date at the end
        cols = display_filtered_df.columns.tolist()
        if "grafana_metrics_link" in cols and "TP" in cols:
            cols.remove("grafana_metrics_link")
            tp_idx = cols.index("TP")
            cols.insert(tp_idx + 1, "grafana_metrics_link")
        if "mlflow_link" in cols and "grafana_metrics_link" in cols:
            cols.remove("mlflow_link")
            gml_idx = cols.index("grafana_metrics_link")
            cols.insert(gml_idx + 1, "mlflow_link")
        if "view_logs_link" in cols and "mlflow_link" in cols:
            cols.remove("view_logs_link")
            ml_idx = cols.index("mlflow_link")
            cols.insert(ml_idx + 1, "view_logs_link")
        taxonomy_columns = ["version", "label"]
        for _column in taxonomy_columns:
            if _column in cols:
                cols.remove(_column)
        taxonomy_index = cols.index("accelerator") + 1 if "accelerator" in cols else 0
        for _column in taxonomy_columns:
            if _column in display_filtered_df.columns:
                cols.insert(taxonomy_index, _column)
                taxonomy_index += 1
        if "request_type" in cols:
            cols.remove("request_type")
            cols.append("request_type")
        if "Run Date" in cols:
            cols.remove("Run Date")
            cols.append("Run Date")
            display_filtered_df = display_filtered_df[cols]

        # Define column configurations with help text
        column_config = {
            "Row #": st.column_config.NumberColumn(
                "Row #",
                help="Sequential row number for this filtered dataset",
                pinned=True,
            ),
            "run": st.column_config.TextColumn(
                "run",
                help="Unique identifier combining accelerator, model, and TP configuration",
                pinned=True,
            ),
            "accelerator": st.column_config.TextColumn(
                "accelerator",
                help="Hardware accelerator type (e.g., H200, MI300X, TPU)",
            ),
            "model": st.column_config.TextColumn(
                "model", help="Full path/name of the LLM model being benchmarked"
            ),
            "version": st.column_config.TextColumn(
                "version",
                help="Inference server version (e.g., RHAIIS-3.2.1, vLLM-0.10.0)",
                pinned=True,
            ),
            "label": st.column_config.TextColumn(
                "label",
                help="User-provided benchmark label for this configuration",
                pinned=True,
            ),
            "legacy_version": st.column_config.TextColumn(
                "legacy version",
                help="Original composite version value preserved for compatibility",
            ),
            "request_type": st.column_config.TextColumn(
                "request type",
                help="GuideLLM API endpoint type (e.g., chat_completions, completions)",
            ),
            "prompt toks": st.column_config.NumberColumn(
                "prompt toks",
                help="Target number of prompt tokens used in the benchmark",
            ),
            "output toks": st.column_config.NumberColumn(
                "output toks",
                help="Target number of output tokens to generate in the benchmark",
            ),
            "TP": st.column_config.NumberColumn(
                "TP",
                help="Tensor Parallelism size - number of GPUs used to split the model across",
            ),
            "measured concurrency": st.column_config.NumberColumn(
                "measured concurrency",
                help="Actual concurrency level achieved during the benchmark run",
                format="%.2f",
            ),
            "intended concurrency": st.column_config.NumberColumn(
                "intended concurrency",
                help="Target concurrency level - number of parallel requests sent to the server",
                pinned=True,
            ),
            "measured rps": st.column_config.NumberColumn(
                "measured rps",
                help="Measured requests per second - actual request throughput achieved",
                format="%.4f",
            ),
            "output_tok/sec": st.column_config.NumberColumn(
                "output_tok/sec",
                help="Output tokens per second - key throughput metric (higher is better)",
                format="%.2f",
            ),
            "total_tok/sec": st.column_config.NumberColumn(
                "total_tok/sec",
                help="Total tokens per second (prompt + output tokens combined)",
                format="%.2f",
            ),
            "prompt_token_count_mean": st.column_config.NumberColumn(
                "prompt_token_count_mean",
                help="Average number of prompt tokens across all requests",
                format="%.1f",
            ),
            "prompt_token_count_p99": st.column_config.NumberColumn(
                "prompt_token_count_p99",
                help="99th percentile of prompt token counts",
                format="%.1f",
            ),
            "output_token_count_mean": st.column_config.NumberColumn(
                "output_token_count_mean",
                help="Average number of output tokens generated across all requests",
                format="%.1f",
            ),
            "output_token_count_p99": st.column_config.NumberColumn(
                "output_token_count_p99",
                help="99th percentile of output token counts",
                format="%.1f",
            ),
            "ttft_median": st.column_config.NumberColumn(
                "ttft_median",
                help="Time to First Token median - time until first token is generated (ms, lower is better)",
                format="%.2f",
            ),
            "ttft_p95_s": st.column_config.NumberColumn(
                "ttft_p95_s",
                help="Time to First Token 95th percentile - key latency SLO metric (s, lower is better)",
                format="%.3f",
            ),
            "ttft_p1": st.column_config.NumberColumn(
                "ttft_p1",
                help="Time to First Token 1st percentile - best-case TTFT (ms)",
                format="%.2f",
            ),
            "ttft_p999": st.column_config.NumberColumn(
                "ttft_p999",
                help="Time to First Token 99.9th percentile - worst-case TTFT (ms)",
                format="%.2f",
            ),
            "ttft_mean": st.column_config.NumberColumn(
                "ttft_mean",
                help="Time to First Token average across all requests (ms)",
                format="%.2f",
            ),
            "ttft_p99": st.column_config.NumberColumn(
                "ttft_p99",
                help="Time to First Token 99th percentile (ms, lower is better)",
                format="%.2f",
            ),
            "tpot_median": st.column_config.NumberColumn(
                "tpot_median",
                help="Time Per Output Token median - time to generate each token (ms)",
                format="%.2f",
            ),
            "tpot_p95": st.column_config.NumberColumn(
                "tpot_p95",
                help="Time Per Output Token 95th percentile (ms, lower is better)",
                format="%.2f",
            ),
            "tpot_p99": st.column_config.NumberColumn(
                "tpot_p99",
                help="Time Per Output Token 99th percentile (ms)",
                format="%.2f",
            ),
            "tpot_p999": st.column_config.NumberColumn(
                "tpot_p999",
                help="Time Per Output Token 99.9th percentile (ms)",
                format="%.2f",
            ),
            "tpot_p1": st.column_config.NumberColumn(
                "tpot_p1",
                help="Time Per Output Token 1st percentile - best-case TPOT (ms)",
                format="%.2f",
            ),
            "itl_median": st.column_config.NumberColumn(
                "itl_median",
                help="Inter-Token Latency median - time between consecutive tokens (ms)",
                format="%.2f",
            ),
            "itl_p95": st.column_config.NumberColumn(
                "itl_p95",
                help="Inter-Token Latency 95th percentile - key latency SLO metric (ms, lower is better)",
                format="%.2f",
            ),
            "itl_p999": st.column_config.NumberColumn(
                "itl_p999",
                help="Inter-Token Latency 99.9th percentile - worst-case ITL (ms)",
                format="%.2f",
            ),
            "itl_p1": st.column_config.NumberColumn(
                "itl_p1",
                help="Inter-Token Latency 1st percentile - best-case ITL (ms)",
                format="%.2f",
            ),
            "itl_mean": st.column_config.NumberColumn(
                "itl_mean",
                help="Inter-Token Latency average across all requests (ms)",
                format="%.2f",
            ),
            "itl_p99": st.column_config.NumberColumn(
                "itl_p99",
                help="Inter-Token Latency 99th percentile (ms, lower is better)",
                format="%.2f",
            ),
            "request_latency_median": st.column_config.NumberColumn(
                "request_latency_median",
                help="Total request latency median - end-to-end time per request (seconds)",
                format="%.2f",
            ),
            "request_latency_min": st.column_config.NumberColumn(
                "request_latency_min",
                help="Minimum total request latency observed (seconds)",
                format="%.2f",
            ),
            "request_latency_max": st.column_config.NumberColumn(
                "request_latency_max",
                help="Maximum total request latency observed (seconds)",
                format="%.2f",
            ),
            "successful_requests": st.column_config.NumberColumn(
                "successful_requests",
                help="Number of requests that completed successfully",
            ),
            "errored_requests": st.column_config.NumberColumn(
                "errored_requests",
                help="Number of requests that failed or returned errors",
            ),
            "uuid": st.column_config.TextColumn(
                "uuid", help="Unique identifier for this specific benchmark run"
            ),
            "runtime_args": st.column_config.TextColumn(
                "runtime_args",
                help="Complete runtime arguments and configuration used for this benchmark",
            ),
            "profile": st.column_config.TextColumn(
                "profile",
                help="Workload profile category based on prompt/output token sizes",
            ),
            "error_rate": st.column_config.NumberColumn(
                "error_rate",
                help="Error rate percentage - (errored_requests / total_requests) x 100 (lower is better)",
                format="%.2f",
            ),
            "efficiency_ratio": st.column_config.NumberColumn(
                "efficiency_ratio",
                help="Efficiency ratio - output tokens per second per TP unit (output_tok/sec ÷ TP), measures GPU utilization efficiency (higher is better)",
                format="%.2f",
            ),
            "grafana_metrics_link": st.column_config.LinkColumn(
                "Grafana Metrics",
                help="Link to Grafana dashboard showing detailed metrics for this benchmark run (available only for runs with timestamp data)",
                display_text="View Metrics 📊",
            ),
            "mlflow_link": st.column_config.LinkColumn(
                "MLflow",
                help="Link to MLflow run artifacts for this benchmark (available only for runs with MLflow tracking data)",
                display_text="View Run 🧪",
            ),
            "view_logs_link": st.column_config.CheckboxColumn(
                "View Logs 📋",
                help="Check to view the server log for this run",
            ),
            "Run Date": st.column_config.TextColumn(
                "Run Date",
                help="Date when the benchmark run was executed (from guidellm_start_time)",
            ),
        }

        @st.dialog("Server Log", width="large")
        def _show_log_dialog(uuid_str, run_label):
            st.markdown(f"**Run:** {run_label}")
            st.markdown(f"**UUID:** `{uuid_str}`")
            with st.spinner("Fetching log..."):
                success, content = fetch_log_from_s3(uuid_str)
            if success:
                st.text_area("Log", value=content, height=500, disabled=True)
            else:
                st.warning(content)

        editable_cols = ["view_logs_link"]
        disabled_cols = [
            c for c in display_filtered_df.columns if c not in editable_cols
        ]

        edited_df = st.data_editor(
            display_filtered_df,
            use_container_width=True,
            hide_index=True,
            column_config=column_config,
            disabled=disabled_cols,
            key="filtered_data_table",
            row_height=38,
        )

        csv_data = display_filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Filtered Data as CSV",
            data=csv_data,
            file_name="filtered_data.csv",
            mime="text/csv",
            key="filtered_data_csv_download",
        )

        checked = edited_df[edited_df["view_logs_link"]]
        if not checked.empty:
            row = checked.iloc[0]
            uuid_val = row.get("uuid")
            if pd.notna(uuid_val) and uuid_val != "":
                st.session_state._dialog_show_full = False
                run_label = (
                    f"{row.get('model', '?')} | {row.get('accelerator', '?')} | "
                    f"{row.get('version', '?')} | label={display_label(row.get('label'))}"
                )
                _show_log_dialog(str(uuid_val), run_label)
            else:
                st.info("No log available for the selected row (missing UUID).")


def _render_mlperf_handoff(show_notice=False):
    """Open the MLCommons dashboard and show the donation notice beside the link."""
    with st.container(key="mlperf_handoff"):
        st.link_button(
            "MLPerf Dashboard",
            MLPERF_DASHBOARD_URL,
            type="tertiary",
            icon=":material/open_in_new:",
            width="stretch",
        )
        hidden = "" if show_notice else " hidden"
        st.html(
            f'<p class="mlperf-handoff-notice" style="font-size:0.85rem" role="status"{hidden}>'
            "The PSAP team at Red Hat donated the MLPerf Dashboard to MLCommons, "
            "which now updates and maintains it.</p>"
        )
        _stc.html(
            """
<script>
(function() {
    const doc = parent.document;
    doc.removeEventListener("click", doc._showMlperfHandoff);
    doc._showMlperfHandoff = (event) => {
        const link = event.target.closest(".st-key-mlperf_handoff a");
        if (link) {
            link.closest(".st-key-mlperf_handoff")
                .querySelector(".mlperf-handoff-notice").hidden = false;
        }
    };
    doc.addEventListener("click", doc._showMlperfHandoff);
})();
</script>
""",
            height=0,
        )


def render_sidebar_header():
    """Render the sidebar header with logo, title, and view selector."""
    with st.sidebar:
        logo_base64 = get_logo_base64()
        if logo_base64:
            st.markdown(
                f'<div class="sidebar-logo">'
                f'<img src="data:image/png;base64,{logo_base64}">'
                f'<span class="sidebar-title">Performance Dashboard</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown("**Performance Dashboard**")

        show_mlperf_notice = st.query_params.get("view") == "MLPerf Dashboard"
        view_options = ["RHAIIS Dashboard"]
        if LLMD_AVAILABLE:
            view_options.append("LLM-D Dashboard")
        if CPU_AVAILABLE:
            view_options.append("vLLM CPU Dashboard")
        if OMNI_AVAILABLE:
            view_options.append("Omni Dashboard")

        view_navigation = st.container(key="dashboard_view_navigation")
        if len(view_options) > 1:
            # Pre-populate the widget key so we never need the `index`
            # param (which can conflict with the key and eat the first click).
            if "dashboard_view_selector" not in st.session_state:
                current_view = st.session_state.get(
                    "selected_view", DEFAULT_DASHBOARD_VIEW
                )
                st.session_state.dashboard_view_selector = (
                    current_view if current_view in view_options else view_options[0]
                )

            selected_view = view_navigation.radio(
                "Select View:",
                options=view_options,
                key="dashboard_view_selector",
                horizontal=False,
                label_visibility="collapsed",
            )
        else:
            selected_view = view_options[0]

        st.session_state.selected_view = selected_view
        if st.query_params.get("view") != selected_view:
            st.query_params["view"] = selected_view

        with view_navigation:
            _render_mlperf_handoff(show_notice=show_mlperf_notice)
        st.markdown("---")


def render_confidentiality_notice():
    """Render the confidentiality notice."""
    selected_view = st.session_state.get("selected_view", "RHAIIS Dashboard")
    gpu_infer_text = ""
    if selected_view != "vLLM CPU Dashboard":
        gpu_infer_text = (
            "<b>For GPU sizing guidance and cost analysis, see "
            '<a href="https://configiq.dev/" target="_blank" '
            'style="color:#92400e;text-decoration:underline;">ConfigIQ</a>.</b>'
        )
    st.markdown(
        '<div style="background-color: rgba(245,158,11,0.08); border-left: 3px solid #f59e0b; '
        "padding: 6px 12px; border-radius: 8px; font-size: 0.82rem; line-height: 1.5; "
        'color: #78716c;">'
        '<b style="color: #92400e;">Performance Data Disclaimer</b> — '
        "Red Hat Confidential. Disclosure requires signed NDA. "
        "External publication needs PSAP Inference Team approval "
        '(<span style="color:#92400e;">@psap-inference</span> on #forum-psap). '
        f"{gpu_infer_text}"
        "</div>",
        unsafe_allow_html=True,
    )


initialize_streamlit_config()
initialize_session_state()

# Sync view from URL on the very first load (page refresh / shared link).
# On subsequent reruns the radio widget key is the source of truth, so we
# must not overwrite it here — that would undo the user's click.
if "view" in st.query_params and "dashboard_view_selector" not in st.session_state:
    view_from_url = st.query_params["view"]
    if view_from_url in [
        "RHAIIS Dashboard",
        "LLM-D Dashboard",
        "vLLM CPU Dashboard",
        "Omni Dashboard",
    ]:
        st.session_state.selected_view = view_from_url
        st.session_state.dashboard_view_selector = view_from_url
        st.session_state._initial_url_view = view_from_url

st.markdown(get_app_css(), unsafe_allow_html=True)
apply_theme_css()

render_sidebar_header()

# Top title bar in main content area
logo_b64 = get_logo_base64()
_logo_tag = (
    f'<div class="dashboard-title-logo"><img src="data:image/png;base64,{logo_b64}" alt="Red Hat logo"></div>'
    if logo_b64
    else ""
)
st.markdown(
    f'<div class="dashboard-titlebar">'
    f"{_logo_tag}"
    f'<span class="dashboard-title-text">Staging Performance Dashboard</span>'
    f"</div>",
    unsafe_allow_html=True,
)
render_confidentiality_notice()

# Get selected view from session state (set in render_header_with_theme_toggle)
selected_view = st.session_state.get("selected_view", "RHAIIS Dashboard")

# Reset expander states when switching between views
previous_view = st.session_state.get("previous_view", None)
if previous_view != selected_view and previous_view is not None:
    # Reset all expander states when view changes
    st.session_state.performance_plots_expanded = False
    st.session_state.pareto_expanded = False
    st.session_state.compare_versions_summary_expanded = False
    st.session_state.compare_configs_expanded = False
    st.session_state.model_comparison_expanded = False
    st.session_state.runtime_configs_expanded = False
    st.session_state.energy_expanded = False

# Update previous view
st.session_state.previous_view = selected_view

# If LLM-D view is selected, render LLM-D dashboard and exit
if LLMD_AVAILABLE and selected_view == "LLM-D Dashboard":
    render_llmd_dashboard("llmd-dashboard.csv")
    st.stop()  # Stop execution here, don't load RHAIIS data

# If vLLM CPU view is selected, render CPU dashboard and exit
if CPU_AVAILABLE and selected_view == "vLLM CPU Dashboard":
    render_cpu_dashboard("cpu_dashboard.csv")
    st.stop()  # Stop execution here, don't load RHAIIS data

# If Omni view is selected, render Omni dashboard and exit
if OMNI_AVAILABLE and selected_view == "Omni Dashboard":
    render_omni_dashboard("datasets/omni/consolidated_dashboard_omni.csv")
    st.stop()  # Stop execution here, don't load RHAIIS data

# Otherwise, continue with RHAIIS dashboard
DATA_FILE = "consolidated_dashboard.csv"

cache_key = str(int(time.time() // 300))  # Updates every 5 minutes
df = load_data(DATA_FILE, cache_key=cache_key)


def main():
    """Main application function that orchestrates all components."""
    global df

    if df is None:
        st.warning("⚠️ Data was None, attempting to reload...")
        df = load_data(DATA_FILE, cache_key=cache_key)
        if df is None:
            st.info(
                "Add consolidated_dashboard.csv to the repository root or configure "
                "S3_BUCKET/S3_KEY, then reload the dashboard."
            )
            return

    if df is not None:
        SECTION_TO_SLUG = {
            "🏠 Overview": "overview",
            "📊 Performance Plots": "performance_plots",
            "📈 Dataset Representation": "dataset_representation",
            "🔄 Pareto Tradeoff Analysis": "pareto",
            "🏆 Model Performance Comparison": "model_comparison",
            "⚖️ Compare Versions": "compare_versions",
            "⚖️ Compare Configurations": "compare_configs",
            "📈 Performance Trends": "performance_trends",
            "💰 Cost Analysis": "cost_analysis",
            "🌱 Energy Computation": "energy_carbon",
            "⚙️ Runtime Server Configs": "runtime_configs",
            "📋 View Logs": "view_logs",
            "📄 Filtered Data": "filtered_data",
            "🔍 Competitive Analysis": "competitive_analysis",
        }
        SLUG_TO_SECTION = {v: k for k, v in SECTION_TO_SLUG.items()}

        SECTION_FILTER_KEYS = {
            "overview": {
                "ov_pair": "overview_release_pair",
                "ov_baseline": "overview_baseline_version",
                "ov_compare": "overview_compare_version",
            },
            "performance_plots": {
                "pp_x": "perf_plots_x_axis",
                "pp_y": "perf_plots_y_axis",
                "pp_conc": "perf_plots_max_concurrency",
                "pp_turn_conc": "perf_plots_turn_concurrency",
            },
            "pareto": {
                "par_model": "pareto_model_select",
                "par_versions": "pareto_version_select",
                "par_profile": "pareto_isl_osl_select",
                "par_hw": "pareto_hw_select",
                "par_tput": "pareto_throughput_metric",
            },
            "model_comparison": {
                "mc_conc": "model_comparison_concurrency",
            },
            "compare_versions": {
                "cv_v1": "compare_summary_v1",
                "cv_v1_label": "compare_summary_v1_label",
                "cv_v2": "compare_summary_v2",
                "cv_v2_label": "compare_summary_v2_label",
                "cv_gpu": "compare_summary_accelerator",
                "cv_profile": "compare_summary_profile",
            },
            "compare_configs": {
                "cm_c1": "compare_configs_c1",
                "cm_c2": "compare_configs_c2",
            },
            "performance_trends": {
                "tr_server": "trends_version_prefix",
                "tr_accel": "trends_accelerator",
                "tr_model": "trends_model",
                "tr_profile": "trends_profile",
                "tr_versions": "trends_versions_multi",
                "tr_tp": "trends_tp_multi",
                "tr_metric": "trends_metric",
            },
            "energy_carbon": {
                "ec_ver": "energy_version_filter",
                "ec_accel": "energy_accelerator_filter",
                "ec_profile": "energy_profile_filter",
                "ec_models": "energy_model_filter",
            },
        }

        def encode_filters_to_url(
            accelerators,
            models,
            versions,
            profile,
            tp_sizes,
            labels=None,
            uuids=None,
        ):
            """Encode filter and active-section state to URL parameters."""
            url_params = {}

            if accelerators:
                url_params["accelerators"] = ",".join(accelerators)
            if models:
                url_params["models"] = ",".join(models)
            if versions:
                url_params["versions"] = ",".join(versions)
            url_params.update(taxonomy_query_params(labels, uuids))
            if profile:
                url_params["profile"] = profile
            if tp_sizes:
                url_params["tp_sizes"] = ",".join(map(str, tp_sizes))

            # Also push active section's widget state so the bare URL bar is shareable
            active_slug = SECTION_TO_SLUG.get(
                st.session_state.get("active_section", ""), ""
            )
            if active_slug:
                url_params["section"] = active_slug
                for url_key, ss_key in SECTION_FILTER_KEYS.get(active_slug, {}).items():
                    val = st.session_state.get(ss_key)
                    if val is not None:
                        url_params[url_key] = (
                            ",".join(map(str, val))
                            if isinstance(val, list)
                            else str(val)
                        )

            st.query_params.update(url_params)

        def build_share_url():
            """Build a full shareable URL including section and section-specific filters."""
            import urllib.parse

            base_params = {}
            for k in st.query_params:
                base_params[k] = st.query_params[k]

            active = st.session_state.get("active_section")
            if active and active in SECTION_TO_SLUG:
                slug = SECTION_TO_SLUG[active]
                base_params["section"] = slug

                # Remove stale section params from other sections
                all_section_url_keys = set()
                for section_keys in SECTION_FILTER_KEYS.values():
                    all_section_url_keys.update(section_keys.keys())
                for stale_key in list(all_section_url_keys):
                    base_params.pop(stale_key, None)

                if slug in SECTION_FILTER_KEYS:
                    for url_key, ss_key in SECTION_FILTER_KEYS[slug].items():
                        val = st.session_state.get(ss_key)
                        if val is not None:
                            if isinstance(val, list):
                                base_params[url_key] = ",".join(map(str, val))
                            else:
                                base_params[url_key] = str(val)

                # Compare Versions: also encode the dynamic concurrency key
                if slug == "compare_versions":
                    cv_v1 = st.session_state.get("compare_summary_v1")
                    cv_v1_label = st.session_state.get("compare_summary_v1_label")
                    cv_v2 = st.session_state.get("compare_summary_v2")
                    cv_v2_label = st.session_state.get("compare_summary_v2_label")
                    cv_gpu = st.session_state.get("compare_summary_accelerator")
                    cv_prof = st.session_state.get("compare_summary_profile")
                    if all([cv_v1, cv_v1_label, cv_v2, cv_v2_label, cv_gpu, cv_prof]):
                        conc_key = (
                            f"compare_summary_conc_{cv_v1}_{cv_v1_label}_{cv_v2}_"
                            f"{cv_v2_label}_{cv_gpu}_{cv_prof}"
                        )
                        conc_val = st.session_state.get(conc_key)
                        if conc_val is not None and isinstance(conc_val, list):
                            base_params["cv_conc"] = ",".join(map(str, conc_val))

            return "?" + urllib.parse.urlencode(
                base_params, quote_via=urllib.parse.quote
            )

        def decode_filters_from_url():
            """Decode filter state from URL parameters."""
            query_params = st.query_params

            all_accelerators = sorted(df["accelerator"].unique().tolist())
            all_models = sorted(df["model"].unique().tolist())
            all_versions = sorted(df["version"].unique().tolist())
            all_labels = sorted(df["label"].unique().tolist())
            all_version_label_pairs = set(
                df[["version", "label"]]
                .drop_duplicates()
                .astype(str)
                .itertuples(index=False, name=None)
            )
            all_uuids = sorted(u for u in df["uuid"].unique().tolist() if u)
            all_profiles = sorted(df["profile"].dropna().astype(str).unique().tolist())
            all_tp_sizes = sorted(df["TP"].dropna().unique().tolist())

            url_accelerators = []
            url_models = []
            url_versions = []
            url_version_label_pairs = resolve_version_label_pairs(
                decode_version_label_pairs(query_params.get("version_labels")),
                all_version_label_pairs,
            )
            url_labels = []
            url_uuids = []
            url_profile = None
            url_tp_sizes = []

            if "accelerators" in query_params:
                url_accelerators = parse_accelerator_values(
                    query_params["accelerators"],
                    all_accelerators,
                    ACCELERATOR_DISPLAY_NAMES,
                )

            if "models" in query_params:
                url_models = [
                    model.strip()
                    for model in query_params["models"].split(",")
                    if model.strip() in all_models
                ]

            if "labels" in query_params:
                url_labels = parse_filter_values(query_params["labels"], all_labels)

            if "versions" in query_params:
                url_versions, inferred_version_label_pairs = (
                    parse_version_filter_values(
                        query_params["versions"],
                        all_versions,
                        all_version_label_pairs,
                        include_default_for_exact=not bool(
                            url_labels or url_version_label_pairs
                        ),
                    )
                )
                if not url_version_label_pairs:
                    url_version_label_pairs = inferred_version_label_pairs

            if "uuids" in query_params:
                url_uuids = parse_filter_values(query_params["uuids"], all_uuids)

            if "profile" in query_params:
                profile_from_url = query_params["profile"].strip()
                if profile_from_url == "Custom":
                    profile_from_url = "Custom ISL/OSL"
                if profile_from_url in all_profiles:
                    url_profile = profile_from_url

            if "tp_sizes" in query_params:
                try:
                    parsed = []
                    for tp in query_params["tp_sizes"].split(","):
                        val = float(tp.strip())
                        int_val = int(val)
                        if int_val in all_tp_sizes:
                            parsed.append(int_val)
                        elif val in all_tp_sizes:
                            parsed.append(val)
                    url_tp_sizes = parsed
                except:
                    url_tp_sizes = []

            url_custom_isl_osl = None
            if "custom_isl_osl" in query_params:
                url_custom_isl_osl = query_params["custom_isl_osl"].strip()

            url_dataset = None
            if "dataset" in query_params:
                url_dataset = query_params["dataset"].strip()

            url_spec_decoding = None
            if "spec_decoding" in query_params:
                url_spec_decoding = [
                    v.strip() for v in query_params["spec_decoding"].split(",")
                ]

            url_prefix_caching = None
            if "prefix_caching" in query_params:
                url_prefix_caching = [
                    v.strip() for v in query_params["prefix_caching"].split(",")
                ]

            url_multiturn_isl_osl = None
            if "multiturn_isl_osl" in query_params:
                url_multiturn_isl_osl = query_params["multiturn_isl_osl"].strip()

            url_mt_turns = None
            if "mt_turns" in query_params:
                try:
                    url_mt_turns = [
                        float(t.strip())
                        for t in query_params["mt_turns"].split(",")
                        if t.strip()
                    ]
                except (ValueError, OverflowError):
                    url_mt_turns = None

            url_mt_prefix_tokens = None
            if "mt_prefix_tokens" in query_params:
                url_mt_prefix_tokens = [
                    v.strip()
                    for v in query_params["mt_prefix_tokens"].split(",")
                    if v.strip()
                ] or None

            url_mt_prefix_count = None
            if "mt_prefix_count" in query_params:
                url_mt_prefix_count = [
                    v.strip()
                    for v in query_params["mt_prefix_count"].split(",")
                    if v.strip()
                ] or None

            url_dp_sizes = []
            if "dp_sizes" in query_params:
                try:
                    url_dp_sizes = [
                        int(d.strip())
                        for d in query_params["dp_sizes"].split(",")
                        if d.strip().isdigit()
                    ]
                except Exception:
                    url_dp_sizes = []

            url_section = None
            url_section_filters = {}

            MULTISELECT_SESSION_KEYS = {
                "pareto_model_select",
                "pareto_version_select",
                "trends_versions_multi",
                "trends_tp_multi",
                "energy_accelerator_filter",
                "energy_model_filter",
                "perf_plots_turn_concurrency",
            }
            NUMERIC_LIST_SESSION_KEYS = {"trends_tp_multi"}
            INT_LIST_SESSION_KEYS = {"perf_plots_turn_concurrency"}
            INT_SESSION_KEYS = {
                "perf_plots_max_concurrency",
                "model_comparison_concurrency",
            }

            if "section" in query_params:
                slug = query_params["section"].strip()
                if slug in SLUG_TO_SECTION:
                    url_section = SLUG_TO_SECTION[slug]
                    if slug in SECTION_FILTER_KEYS:
                        for url_key, ss_key in SECTION_FILTER_KEYS[slug].items():
                            if url_key in query_params:
                                raw = query_params[url_key]
                                if ss_key in MULTISELECT_SESSION_KEYS:
                                    parts = [
                                        v.strip() for v in raw.split(",") if v.strip()
                                    ]
                                    if ss_key in NUMERIC_LIST_SESSION_KEYS:
                                        converted = []
                                        for v in parts:
                                            with contextlib.suppress(
                                                ValueError, OverflowError
                                            ):
                                                converted.append(float(v))
                                        parts = converted
                                    elif ss_key in INT_LIST_SESSION_KEYS:
                                        converted = []
                                        for v in parts:
                                            with contextlib.suppress(
                                                ValueError, OverflowError
                                            ):
                                                converted.append(int(v))
                                        parts = converted
                                    url_section_filters[ss_key] = parts
                                elif ss_key in INT_SESSION_KEYS:
                                    with contextlib.suppress(ValueError):
                                        url_section_filters[ss_key] = int(raw)
                                else:
                                    url_section_filters[ss_key] = raw

                    if slug == "compare_versions":
                        for version_key, label_key in (
                            ("compare_summary_v1", "compare_summary_v1_label"),
                            ("compare_summary_v2", "compare_summary_v2_label"),
                        ):
                            raw_version = url_section_filters.get(version_key)
                            if not raw_version:
                                continue
                            canonical_version, inferred_label = split_legacy_version(
                                raw_version
                            )
                            if canonical_version in all_versions:
                                url_section_filters[version_key] = canonical_version
                                url_section_filters.setdefault(
                                    label_key, inferred_label
                                )

            return (
                url_accelerators,
                url_models,
                url_versions,
                url_version_label_pairs,
                url_labels,
                url_uuids,
                url_profile,
                url_tp_sizes,
                url_section,
                url_section_filters,
                url_custom_isl_osl,
                url_dp_sizes,
                url_multiturn_isl_osl,
                url_mt_turns,
                url_mt_prefix_tokens,
                url_mt_prefix_count,
                url_dataset,
                url_spec_decoding,
                url_prefix_caching,
            )

    df["profile"] = assign_profile_vectorized(df)

    # Override profile for multiturn data (turns > 1)
    if "turns" in df.columns:
        df.loc[df["turns"].fillna(1).astype(int) > 1, "profile"] = "Multi-turn"

    df["custom_isl_osl"] = np.where(
        df["profile"] == "Custom ISL/OSL",
        df["prompt toks"].astype(int).astype(str)
        + "/"
        + df["output toks"].astype(int).astype(str),
        "",
    )

    df["multiturn_isl_osl"] = np.where(
        df["profile"] == "Multi-turn",
        df["prompt toks"].astype(int).astype(str)
        + "/"
        + df["output toks"].astype(int).astype(str),
        "",
    )

    if "dataset" not in df.columns:
        df["dataset"] = ""
    if "spec_decoding" not in df.columns:
        df["spec_decoding"] = ""
    df["dataset"] = df["dataset"].fillna("").astype(str)
    df["spec_decoding"] = df["spec_decoding"].fillna("").astype(str)
    if "prefix_caching" not in df.columns:
        df["prefix_caching"] = ""
    df["prefix_caching"] = df["prefix_caching"].fillna("").astype(str)
    df["prefix_caching"] = df["prefix_caching"].replace("", "no")

    # Shared normalizer for numeric-string columns (prefix_tokens, prefix_count)
    # used by both the per_turn_df and df preprocessing paths below.
    def _str_norm(v):
        return str(int(float(v))) if v != "" and str(v) not in ("", "nan") else ""

    if "turn_index" in df.columns:
        _ti = df["turn_index"].astype(str).str.strip()
        per_turn_df = df[df["turn_index"].notna() & (_ti != "") & (_ti != "nan")].copy()
        if not per_turn_df.empty:
            per_turn_df["turn_index"] = pd.to_numeric(
                per_turn_df["turn_index"], errors="coerce"
            )
            per_turn_df = per_turn_df[per_turn_df["turn_index"].notna()].copy()
            per_turn_df["turn_index"] = per_turn_df["turn_index"].astype(int)
            if (
                "errored_requests" in per_turn_df.columns
                and "successful_requests" in per_turn_df.columns
            ):
                per_turn_df["error_rate"] = (
                    per_turn_df["errored_requests"]
                    / (
                        per_turn_df["successful_requests"]
                        + per_turn_df["errored_requests"]
                    )
                    * 100
                ).fillna(0)
            else:
                per_turn_df["error_rate"] = np.nan
            if "output_tok/sec" in per_turn_df.columns and "TP" in per_turn_df.columns:
                per_turn_df["efficiency_ratio"] = (
                    per_turn_df["output_tok/sec"] / per_turn_df["TP"]
                ).replace([np.inf, -np.inf], np.nan)
            else:
                per_turn_df["efficiency_ratio"] = np.nan
            per_turn_df["ttft_p95_s"] = (
                per_turn_df["ttft_p95"] / 1000
                if "ttft_p95" in per_turn_df.columns
                else np.nan
            )
            per_turn_df["ttft_median_s"] = (
                per_turn_df["ttft_median"] / 1000
                if "ttft_median" in per_turn_df.columns
                else np.nan
            )
            # Mirror the same normalizations applied to df below so _apply_filters
            # types match the sidebar multiselect values (which are sourced from df).
            per_turn_df["turns"] = (
                per_turn_df.get("turns", pd.Series(1, index=per_turn_df.index))
                .fillna(1)
                .astype(int)
            )
            per_turn_df["prefix_tokens"] = (
                per_turn_df.get("prefix_tokens", pd.Series("", index=per_turn_df.index))
                .fillna("")
                .apply(_str_norm)
            )
            per_turn_df["prefix_count"] = (
                per_turn_df.get("prefix_count", pd.Series("", index=per_turn_df.index))
                .fillna("")
                .apply(_str_norm)
            )
            per_turn_df["spec_decoding"] = (
                per_turn_df.get("spec_decoding", pd.Series("", index=per_turn_df.index))
                .fillna("")
                .astype(str)
            )
            per_turn_df["prefix_caching"] = (
                per_turn_df.get(
                    "prefix_caching", pd.Series("", index=per_turn_df.index)
                )
                .fillna("")
                .astype(str)
                .replace("no", "")
            )
        df = df[df["turn_index"].isna() | (_ti == "") | (_ti == "nan")].copy()
    else:
        per_turn_df = pd.DataFrame()

    if "turns" not in df.columns:
        df["turns"] = 1
    df["turns"] = df["turns"].fillna(1).astype(int)

    if "prefix_tokens" not in df.columns:
        df["prefix_tokens"] = ""
    df["prefix_tokens"] = df["prefix_tokens"].fillna("").apply(_str_norm)

    if "prefix_count" not in df.columns:
        df["prefix_count"] = ""
    df["prefix_count"] = df["prefix_count"].fillna("").apply(_str_norm)

    if "request_type" not in df.columns:
        df["request_type"] = ""
    df["request_type"] = df["request_type"].fillna("").astype(str)

    df["error_rate"] = (
        df["errored_requests"]
        / (df["successful_requests"] + df["errored_requests"])
        * 100
    )
    df["error_rate"] = df["error_rate"].fillna(0)

    df["efficiency_ratio"] = df["output_tok/sec"] / df["TP"]

    # Convert TTFT from milliseconds to seconds for display
    if "ttft_p95" in df.columns:
        df["ttft_p95_s"] = df["ttft_p95"] / 1000
    else:
        df["ttft_p95_s"] = np.nan
    if "ttft_median" in df.columns:
        df["ttft_median_s"] = df["ttft_median"] / 1000
    else:
        df["ttft_median_s"] = np.nan

    if "url_filters_loaded" not in st.session_state:
        st.session_state.url_filters_loaded = True
        # Only decode URL filters on a fresh page load that targeted RHAIIS
        # (or had no view param, which defaults to RHAIIS). When switching
        # from another view, the URL has that view's params.
        _initial_view = st.session_state.get("_initial_url_view")
        if _initial_view is None or _initial_view == "RHAIIS Dashboard":
            (
                url_accelerators,
                url_models,
                url_versions,
                url_version_label_pairs,
                url_labels,
                url_uuids,
                url_profile,
                url_tp_sizes,
                url_section,
                url_section_filters,
                url_custom_isl_osl,
                url_dp_sizes,
                url_multiturn_isl_osl,
                url_mt_turns,
                url_mt_prefix_tokens,
                url_mt_prefix_count,
                url_dataset,
                url_spec_decoding,
                url_prefix_caching,
            ) = decode_filters_from_url()
            url_appearance_colors = {
                key: value
                for key, value in decode_query_mapping(
                    st.query_params.get("pp_colors")
                ).items()
                if is_valid_hex_color(value)
            }
            url_appearance_shapes = decode_query_mapping(
                st.query_params.get("pp_shapes"), MARKER_SYMBOLS
            )
        else:
            url_accelerators = []
            url_models = []
            url_versions = []
            url_labels = []
            url_uuids = []
            url_profile = None
            url_tp_sizes = []
            url_section = None
            url_section_filters = {}
            url_custom_isl_osl = None
            url_dp_sizes = []
            url_multiturn_isl_osl = None
            url_mt_turns = None
            url_mt_prefix_tokens = None
            url_mt_prefix_count = None
            url_dataset = None
            url_spec_decoding = None
            url_prefix_caching = None
            url_version_label_pairs = []
            url_appearance_colors = {}
            url_appearance_shapes = {}

        url_show_advanced = st.query_params.get("advanced") == "1"
        url_show_label_filter = (
            st.query_params.get("label_filter") == "1"
            or bool(url_labels)
            or bool(url_version_label_pairs)
        )
        url_select_all_models = st.query_params.get("all_models") == "1"

        if url_section:
            st.session_state.active_section = url_section
            st.session_state.selected_section = url_section
        if url_section_filters:
            for ss_key, val in url_section_filters.items():
                st.session_state[ss_key] = val

            # Compare Versions: reconstruct the dynamic concurrency key
            if url_section and SECTION_TO_SLUG.get(url_section) == "compare_versions":
                cv_v1 = url_section_filters.get("compare_summary_v1")
                cv_v1_label = url_section_filters.get("compare_summary_v1_label")
                cv_v2 = url_section_filters.get("compare_summary_v2")
                cv_v2_label = url_section_filters.get("compare_summary_v2_label")
                cv_gpu = url_section_filters.get("compare_summary_accelerator")
                cv_prof = url_section_filters.get("compare_summary_profile")
                raw_conc = st.query_params.get("cv_conc")
                if all(
                    [cv_v1, cv_v1_label, cv_v2, cv_v2_label, cv_gpu, cv_prof, raw_conc]
                ):
                    conc_key = (
                        f"compare_summary_conc_{cv_v1}_{cv_v1_label}_{cv_v2}_"
                        f"{cv_v2_label}_{cv_gpu}_{cv_prof}"
                    )
                    conc_vals = [
                        int(v.strip())
                        for v in raw_conc.split(",")
                        if v.strip().isdigit()
                    ]
                    if conc_vals:
                        st.session_state[conc_key] = conc_vals

        available_versions = sorted(df["version"].unique().tolist())
        available_models = sorted(df["model"].unique().tolist())
        available_profiles = sorted(df["profile"].unique().tolist())
        available_tp_sizes = sorted(df["TP"].dropna().unique().tolist())
        available_accels = sorted(df["accelerator"].unique().tolist())

        preferred_versions = [OVERVIEW_CURRENT, OVERVIEW_UPSTREAM]
        default_versions = [v for v in preferred_versions if v in available_versions]

        preferred_models = [
            "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic",
            "meta-llama/Llama-3.3-70B-Instruct",
            "openai/gpt-oss-120b",
        ]
        default_models = [m for m in preferred_models if m in available_models]

        _default_accel = [
            a
            for a in ["B200", "B300", "H200", "MI300X", "MI355X"]
            if a in available_accels
        ]
        default_profile = (
            "Profile A: Balanced (1k/1k)"
            if "Profile A: Balanced (1k/1k)" in available_profiles
            else (available_profiles[0] if available_profiles else None)
        )

        has_url_filters = any(
            [
                url_accelerators,
                url_models,
                url_versions,
                url_labels,
                url_uuids,
                url_version_label_pairs,
                url_profile,
                url_tp_sizes,
            ]
        )
        st.session_state.baseline_accelerators = (
            url_accelerators
            if (has_url_filters and url_accelerators)
            else _default_accel
        )
        st.session_state.baseline_models = (
            url_models if (has_url_filters and url_models) else default_models
        )
        st.session_state.baseline_versions = (
            url_versions if (has_url_filters and url_versions) else default_versions
        )
        st.session_state.baseline_labels = url_labels if has_url_filters else []
        st.session_state.baseline_version_label_pairs = (
            url_version_label_pairs if has_url_filters else []
        )
        st.session_state.baseline_uuids = url_uuids if has_url_filters else []
        st.session_state._persisted_uuids = list(url_uuids) if has_url_filters else []
        st.session_state.baseline_profile = (
            url_profile if (has_url_filters and url_profile) else default_profile
        )
        st.session_state.baseline_tp_sizes = (
            url_tp_sizes if (has_url_filters and url_tp_sizes) else available_tp_sizes
        )
        if url_show_advanced or url_dp_sizes or url_uuids:
            st.session_state.show_advanced_filters = True
        st.session_state.show_label_filter = url_show_label_filter
        if url_appearance_colors:
            st.session_state["performance_custom_colors"] = url_appearance_colors
        if url_appearance_shapes:
            st.session_state["performance_custom_shapes"] = url_appearance_shapes
        if url_select_all_models:
            st.session_state["_url_select_all_models"] = True
        if url_dp_sizes:
            st.session_state.baseline_dp_sizes = url_dp_sizes
        st.session_state.use_url_filters = has_url_filters
        if url_custom_isl_osl:
            st.session_state.selected_custom_isl_osl = url_custom_isl_osl
        if url_dataset:
            st.session_state.selected_dataset_filter = url_dataset
        if url_spec_decoding is not None:
            st.session_state.selected_spec_decoding_filter = url_spec_decoding
        if url_prefix_caching is not None:
            st.session_state.selected_prefix_caching_filter = url_prefix_caching
        if url_multiturn_isl_osl:
            st.session_state.selected_multiturn_isl_osl = url_multiturn_isl_osl
        if url_mt_turns is not None:
            st.session_state.baseline_mt_turns = url_mt_turns
        if url_mt_prefix_tokens is not None:
            st.session_state.baseline_mt_prefix_tokens = url_mt_prefix_tokens
        if url_mt_prefix_count is not None:
            st.session_state.baseline_mt_prefix_count = url_mt_prefix_count

    SECTIONS_WITHOUT_GLOBAL_FILTERS = {
        "🏠 Overview",
        "🔍 Competitive Analysis",
        "⚖️ Compare Versions",
        "📈 Performance Trends",
        "🔄 Pareto Tradeoff Analysis",
        "🌱 Energy Computation",
    }
    _active = st.session_state.get("active_section", "🏠 Overview")
    _show_global_filters = _active not in SECTIONS_WITHOUT_GLOBAL_FILTERS

    if "filters_initialized" not in st.session_state:
        st.session_state.filters_initialized = True
        st.session_state.filter_change_key = 0
        st.session_state.filters_were_cleared = False
    st.session_state.setdefault("show_label_filter", False)

    # Keep URL synchronization defined when the active section hides the
    # global filter controls.
    selected_custom_isl_osl = None
    selected_dataset_filter = None
    selected_spec_decoding_filter = None
    selected_prefix_caching_filter = None
    selected_multiturn_isl_osl = None
    selected_mt_turns = None
    selected_mt_prefix_tokens = None
    selected_mt_prefix_count = None
    _filter_change_key = st.session_state.get("filter_change_key", 0)
    _select_all_key = f"select_all_models_{_filter_change_key}"
    select_all_checked = st.session_state.get(
        _select_all_key,
        st.session_state.get("_url_select_all_models", False),
    )
    _dp_key = f"dp_filter_{_filter_change_key}"
    selected_dp = list(
        st.session_state.get(
            _dp_key,
            st.session_state.get("baseline_dp_sizes", []),
        )
        or []
    )

    if not _show_global_filters:
        selected_profile = st.session_state.get(
            "_persisted_profile",
            st.session_state.get("baseline_profile", "Profile A: Balanced (1k/1k)"),
        )
        selected_profiles = [selected_profile] if selected_profile else []
        selected_accelerators = st.session_state.get("_persisted_accelerators", [])
        selected_models = st.session_state.get("_persisted_models", [])
        selected_versions = st.session_state.get("_persisted_versions", [])
        selected_labels = st.session_state.get("_persisted_labels", [])
        selected_version_label_pairs = st.session_state.get(
            "_persisted_version_label_pairs", []
        )
        selected_uuids = st.session_state.get("_persisted_uuids", [])
        selected_tp = st.session_state.get("_persisted_tp", [])
        filtered_df = df.copy()

    if _show_global_filters:
        st.subheader("Filter Your Data")

        filter_col1, filter_col2, filter_col3, filter_col4, filter_col5 = st.columns(
            [1.5, 1.3, 1.5, 2.7, 1]
        )

        with filter_col1:
            # Accelerators filter - filtered by currently selected profile
            temp_df = df.copy()

            # Determine what the current/default profile is by checking session state
            current_profile = st.session_state.get(
                f"profile_filter_{st.session_state.filter_change_key}", None
            )
            if (
                current_profile
                and _profile_option_label(current_profile) in HIDDEN_MAIN_FILTER_PAIRS
            ):
                current_profile = None

            # If no profile selected yet, determine the default that will be selected
            if not current_profile:
                available_profiles_raw = sorted(df["profile"].unique().tolist())
                _sp = ("Multi-turn", "Custom ISL/OSL")
                available_profiles = (
                    [
                        p
                        for p in available_profiles_raw
                        if p not in _sp
                        and _profile_option_label(p) not in HIDDEN_MAIN_FILTER_PAIRS
                    ]
                    + (["Multi-turn"] if "Multi-turn" in available_profiles_raw else [])
                    + (
                        ["Custom ISL/OSL"]
                        if "Custom ISL/OSL" in available_profiles_raw
                        else []
                    )
                )

                # Default to Profile A (1k/1k) when clearing or as fallback
                default_profile = "Profile A: Balanced (1k/1k)"

                if st.session_state.get(
                    "clear_all_filters", False
                ) or st.session_state.get("filters_were_cleared", False):
                    current_profile = (
                        default_profile
                        if default_profile in available_profiles
                        else (available_profiles[0] if available_profiles else None)
                    )
                elif st.session_state.get("reset_to_defaults", False):
                    baseline_profile = st.session_state.get(
                        "baseline_profile", default_profile
                    )
                    current_profile = (
                        baseline_profile
                        if baseline_profile in available_profiles
                        else (
                            default_profile
                            if default_profile in available_profiles
                            else (available_profiles[0] if available_profiles else None)
                        )
                    )
                else:
                    baseline_profile = st.session_state.get(
                        "baseline_profile", default_profile
                    )
                    current_profile = (
                        baseline_profile
                        if baseline_profile in available_profiles
                        else (
                            default_profile
                            if default_profile in available_profiles
                            else (available_profiles[0] if available_profiles else None)
                        )
                    )

            # Filter accelerators by the current/default profile
            if current_profile:
                temp_df = temp_df[temp_df["profile"] == current_profile]

            accelerators = (
                sorted(temp_df["accelerator"].unique().tolist())
                if not temp_df.empty
                else []
            )

            default_accelerators = ["B200", "B300", "H200", "MI300X", "MI355X"]

            if st.session_state.get("clear_all_filters", False) or st.session_state.get(
                "filters_were_cleared", False
            ):
                acc_default = []
            elif st.session_state.get("reset_to_defaults", False):
                acc_default = [a for a in default_accelerators if a in accelerators]
            else:
                baseline_accelerators = st.session_state.get(
                    "baseline_accelerators",
                    [a for a in default_accelerators if a in accelerators],
                )
                acc_default = [a for a in baseline_accelerators if a in accelerators]

            # Get previously selected accelerators from session state
            prev_accel_key = f"accelerators_filter_{st.session_state.filter_change_key}"
            prev_selected = st.session_state.get(prev_accel_key, None)

            # Keep previously selected accelerators that are still available in current profile
            # Use 'is not None' to allow empty list selection
            if prev_selected is not None:
                preserved_selections = [a for a in prev_selected if a in accelerators]
            else:
                persisted = st.session_state.get("_persisted_accelerators", None)
                if persisted is not None:
                    preserved_selections = [a for a in persisted if a in accelerators]
                else:
                    preserved_selections = acc_default

            selected_accelerators = st.multiselect(
                "1️⃣ Select Accelerator(s)",
                accelerators,
                default=preserved_selections,
                key=prev_accel_key,
            )

        with filter_col2:
            # ISL/OSL Profile filter - filtered by selected accelerators
            temp_df = df.copy()
            if selected_accelerators:
                temp_df = temp_df[temp_df["accelerator"].isin(selected_accelerators)]

            profiles_raw = (
                sorted(temp_df["profile"].unique().tolist())
                if not temp_df.empty
                else []
            )
            # Sort so "Multi-turn" and "Custom ISL/OSL" always come last
            _special = ("Multi-turn", "Custom ISL/OSL")
            profiles = (
                [
                    p
                    for p in profiles_raw
                    if p not in _special
                    and _profile_option_label(p) not in HIDDEN_MAIN_FILTER_PAIRS
                ]
                + (["Multi-turn"] if "Multi-turn" in profiles_raw else [])
                + (["Custom ISL/OSL"] if "Custom ISL/OSL" in profiles_raw else [])
            )

            # Default to Profile A (1k/1k) when clearing or as fallback
            default_profile = "Profile A: Balanced (1k/1k)"

            if st.session_state.get("clear_all_filters", False) or st.session_state.get(
                "filters_were_cleared", False
            ):
                profiles_default = (
                    default_profile
                    if default_profile in profiles
                    else (profiles[0] if profiles else None)
                )
            elif st.session_state.get("reset_to_defaults", False):
                baseline_profile = st.session_state.get(
                    "baseline_profile", default_profile
                )
                profiles_default = (
                    baseline_profile
                    if baseline_profile in profiles
                    else (
                        default_profile
                        if default_profile in profiles
                        else (profiles[0] if profiles else None)
                    )
                )
            else:
                baseline_profile = st.session_state.get(
                    "baseline_profile", default_profile
                )
                profiles_default = (
                    baseline_profile
                    if baseline_profile in profiles
                    else (
                        default_profile
                        if default_profile in profiles
                        else (profiles[0] if profiles else None)
                    )
                )

            # Initialize session state for profile key BEFORE the widget renders.
            # This avoids the "double-click" issue caused by conflicting `index`
            # and session state values — when both are sent to the frontend,
            # a stale `index` (computed from baseline_profile which lags one
            # render behind) can override the user's selection.
            profile_key = f"profile_filter_{st.session_state.filter_change_key}"
            if profile_key not in st.session_state:
                persisted_profile = st.session_state.get("_persisted_profile", None)
                if persisted_profile and persisted_profile in profiles:
                    st.session_state[profile_key] = persisted_profile
                elif profiles_default and profiles_default in profiles:
                    st.session_state[profile_key] = profiles_default
                elif profiles:
                    st.session_state[profile_key] = (
                        default_profile if default_profile in profiles else profiles[0]
                    )
            elif st.session_state.get(profile_key) not in profiles and profiles:
                # Stored value is no longer in the options (e.g. accelerators
                # changed and the profile is no longer available) — reset
                st.session_state[profile_key] = (
                    profiles_default
                    if profiles_default and profiles_default in profiles
                    else (
                        default_profile if default_profile in profiles else profiles[0]
                    )
                )

            # Compute index from session state so the selectbox stays in sync
            # when the options list changes (Streamlit resets to index 0 otherwise).
            _desired_profile = st.session_state.get(
                profile_key, profiles[0] if profiles else None
            )
            _profile_idx = (
                profiles.index(_desired_profile) if _desired_profile in profiles else 0
            )

            selected_profile = (
                st.selectbox(
                    "2️⃣ Select Input/Output Sequence Length (ISL/OSL)",
                    profiles,
                    index=_profile_idx,
                    format_func=_profile_option_label,
                    key=profile_key,
                    help="ISL is prompt tokens; OSL is generated tokens. Open the guide below for workload details.",
                )
                if profiles
                else None
            )
            _render_profile_guide_popover()

            selected_profiles = (
                [selected_profile] if selected_profile is not None else []
            )
            entering_multiturn = (
                selected_profile == "Multi-turn"
                and st.session_state.get("baseline_profile") != "Multi-turn"
            )

            # Secondary filter: specific ISL/OSL pair when Custom is selected
            selected_custom_isl_osl = None
            if selected_profile == "Custom ISL/OSL":
                custom_temp = df.copy()
                if selected_accelerators:
                    custom_temp = custom_temp[
                        custom_temp["accelerator"].isin(selected_accelerators)
                    ]
                custom_temp = custom_temp[custom_temp["profile"] == "Custom ISL/OSL"]
                custom_pairs = sorted(custom_temp["custom_isl_osl"].unique().tolist())
                custom_pairs = [p for p in custom_pairs if p]
                if custom_pairs:
                    custom_key = (
                        f"custom_isl_osl_filter_{st.session_state.filter_change_key}"
                    )
                    if custom_key not in st.session_state:
                        url_custom = st.session_state.get("selected_custom_isl_osl")
                        st.session_state[custom_key] = (
                            url_custom
                            if url_custom and url_custom in custom_pairs
                            else custom_pairs[0]
                        )
                    elif st.session_state.get(custom_key) not in custom_pairs:
                        st.session_state[custom_key] = custom_pairs[0]
                    selected_custom_isl_osl = st.selectbox(
                        "Select Custom ISL/OSL Pair",
                        custom_pairs,
                        format_func=format_custom_isl_osl,
                        key=custom_key,
                    )
                    st.session_state.selected_custom_isl_osl = selected_custom_isl_osl

            # Cascading filters for real-dataset runs (0/0)
            selected_dataset_filter = None
            selected_spec_decoding_filter = None
            selected_prefix_caching_filter = None
            if (
                selected_profile == "Custom ISL/OSL"
                and selected_custom_isl_osl == "0/0"
            ):
                real_temp = custom_temp[custom_temp["custom_isl_osl"] == "0/0"]
                available_datasets = sorted(
                    d for d in real_temp["dataset"].unique() if d
                )
                if available_datasets:
                    dataset_key = f"dataset_filter_{st.session_state.filter_change_key}"
                    if (
                        dataset_key not in st.session_state
                        or st.session_state.get(dataset_key) not in available_datasets
                    ):
                        url_ds = st.session_state.get("selected_dataset_filter")
                        st.session_state[dataset_key] = (
                            url_ds
                            if url_ds and url_ds in available_datasets
                            else available_datasets[0]
                        )
                    selected_dataset_filter = st.selectbox(
                        "Select Dataset",
                        available_datasets,
                        key=dataset_key,
                    )
                    st.session_state.selected_dataset_filter = selected_dataset_filter

                    # Spec decoding filter — scoped to selected dataset
                    spec_temp = real_temp[
                        real_temp["dataset"] == selected_dataset_filter
                    ]
                    spec_options = sorted(spec_temp["spec_decoding"].unique().tolist())
                    if len(spec_options) > 1 or (
                        len(spec_options) == 1 and spec_options[0] != ""
                    ):
                        spec_key = (
                            f"spec_decoding_filter_{st.session_state.filter_change_key}"
                        )
                        if spec_key not in st.session_state:
                            url_sd = st.session_state.get(
                                "selected_spec_decoding_filter"
                            )
                            if url_sd is not None:
                                st.session_state[spec_key] = [
                                    v for v in url_sd if v in spec_options
                                ]
                        selected_spec_decoding_filter = st.multiselect(
                            "Speculative Decoding",
                            spec_options,
                            default=spec_options,
                            format_func=lambda x: x if x else "None (Baseline)",
                            key=spec_key,
                        )
                        st.session_state.selected_spec_decoding_filter = (
                            selected_spec_decoding_filter
                        )

                    # Prefix caching filter — scoped to selected dataset + spec_decoding
                    pc_temp = real_temp[real_temp["dataset"] == selected_dataset_filter]
                    if selected_spec_decoding_filter:
                        pc_temp = pc_temp[
                            pc_temp["spec_decoding"].isin(selected_spec_decoding_filter)
                        ]
                    pc_options = sorted(pc_temp["prefix_caching"].unique().tolist())
                    pc_options = [p for p in pc_options if p]
                    selected_prefix_caching_filter = None
                    if len(pc_options) > 1:
                        pc_key = f"prefix_caching_filter_{st.session_state.filter_change_key}"
                        if pc_key not in st.session_state:
                            url_pc = st.session_state.get(
                                "selected_prefix_caching_filter"
                            )
                            if url_pc is not None:
                                st.session_state[pc_key] = [
                                    v for v in url_pc if v in pc_options
                                ]
                        selected_prefix_caching_filter = st.multiselect(
                            "Prefix Caching",
                            pc_options,
                            default=pc_options,
                            key=pc_key,
                        )
                        st.session_state.selected_prefix_caching_filter = (
                            selected_prefix_caching_filter
                        )

            # ── Multi-turn cascading filters ──
            selected_multiturn_isl_osl = None
            selected_mt_turns = None
            selected_mt_prefix_tokens = None
            selected_mt_prefix_count = None

            if selected_profile == "Multi-turn":
                mt_temp = df.copy()
                if selected_accelerators:
                    mt_temp = mt_temp[
                        mt_temp["accelerator"].isin(selected_accelerators)
                    ]
                mt_temp = mt_temp[mt_temp["profile"] == "Multi-turn"]

                # ISL/OSL pair selector
                mt_pairs = sorted(mt_temp["multiturn_isl_osl"].unique().tolist())
                mt_pairs = [p for p in mt_pairs if p]
                if mt_pairs:
                    default_mt_pair = (
                        "128/128" if "128/128" in mt_pairs else mt_pairs[0]
                    )
                    mt_isl_key = (
                        f"mt_isl_osl_filter_{st.session_state.filter_change_key}"
                    )
                    if entering_multiturn:
                        st.session_state[mt_isl_key] = default_mt_pair
                    elif mt_isl_key not in st.session_state:
                        url_mt = st.session_state.get("selected_multiturn_isl_osl")
                        st.session_state[mt_isl_key] = (
                            url_mt if url_mt and url_mt in mt_pairs else default_mt_pair
                        )
                    elif st.session_state.get(mt_isl_key) not in mt_pairs:
                        st.session_state[mt_isl_key] = default_mt_pair
                    selected_multiturn_isl_osl = st.selectbox(
                        "Select ISL/OSL",
                        mt_pairs,
                        format_func=_multiturn_pair_label,
                        key=mt_isl_key,
                    )
                    st.session_state.selected_multiturn_isl_osl = (
                        selected_multiturn_isl_osl
                    )

                    # Turns filter — scoped to selected ISL/OSL
                    turns_temp = mt_temp[
                        mt_temp["multiturn_isl_osl"] == selected_multiturn_isl_osl
                    ]
                    turns_opts = sorted(turns_temp["turns"].unique().tolist())
                    if turns_opts:
                        mt_filter_scope = json.dumps(
                            [
                                st.session_state.filter_change_key,
                                selected_accelerators,
                                selected_multiturn_isl_osl,
                            ],
                            separators=(",", ":"),
                        )
                        turns_key = f"mt_turns_filter_{mt_filter_scope}"
                        default_turns = [5] if 5 in turns_opts else turns_opts
                        if entering_multiturn:
                            st.session_state[turns_key] = default_turns
                        elif turns_key not in st.session_state:
                            _url_mt_turns = st.session_state.pop(
                                "baseline_mt_turns", None
                            )
                            if _url_mt_turns is not None:
                                turns_default = [
                                    t for t in _url_mt_turns if t in turns_opts
                                ]
                            else:
                                turns_default = default_turns
                            st.session_state[turns_key] = turns_default or default_turns
                        elif not set(st.session_state[turns_key]).issubset(turns_opts):
                            valid_turns = [
                                turn
                                for turn in st.session_state[turns_key]
                                if turn in turns_opts
                            ]
                            st.session_state[turns_key] = valid_turns or default_turns
                        selected_mt_turns = st.multiselect(
                            "Turns",
                            turns_opts,
                            key=turns_key,
                        )

                    # Prefix tokens filter — scoped to ISL/OSL + turns
                    if selected_mt_turns:
                        pt_temp = turns_temp[
                            turns_temp["turns"].isin(selected_mt_turns)
                        ]
                        pt_opts = sorted(
                            v for v in pt_temp["prefix_tokens"].unique() if v
                        )
                        if pt_opts:
                            pt_scope = json.dumps(
                                [mt_filter_scope, selected_mt_turns],
                                default=int,
                                separators=(",", ":"),
                            )
                            pt_key = f"mt_prefix_tokens_filter_{pt_scope}"
                            if pt_key not in st.session_state:
                                _url_mt_pt = st.session_state.pop(
                                    "baseline_mt_prefix_tokens", None
                                )
                                if _url_mt_pt is not None:
                                    pt_default = [v for v in _url_mt_pt if v in pt_opts]
                                else:
                                    pt_default = pt_opts
                                st.session_state[pt_key] = pt_default or pt_opts
                            elif not set(st.session_state[pt_key]).issubset(pt_opts):
                                valid_prefix_tokens = [
                                    token
                                    for token in st.session_state[pt_key]
                                    if token in pt_opts
                                ]
                                st.session_state[pt_key] = (
                                    valid_prefix_tokens or pt_opts
                                )
                            selected_mt_prefix_tokens = st.multiselect(
                                "Prefix Tokens",
                                pt_opts,
                                key=pt_key,
                            )

                    # Prefix count filter — scoped to ISL/OSL + turns + prefix_tokens
                    if selected_mt_prefix_tokens:
                        pc_temp = pt_temp[
                            pt_temp["prefix_tokens"].isin(selected_mt_prefix_tokens)
                        ]
                        pc_opts = sorted(
                            v for v in pc_temp["prefix_count"].unique() if v
                        )
                        if pc_opts:
                            pc_scope = json.dumps(
                                [pt_scope, selected_mt_prefix_tokens],
                                default=int,
                                separators=(",", ":"),
                            )
                            pc_mt_key = f"mt_prefix_count_filter_{pc_scope}"
                            if pc_mt_key not in st.session_state:
                                _url_mt_pc = st.session_state.pop(
                                    "baseline_mt_prefix_count", None
                                )
                                if _url_mt_pc is not None:
                                    pc_default = [v for v in _url_mt_pc if v in pc_opts]
                                else:
                                    pc_default = pc_opts
                                st.session_state[pc_mt_key] = pc_default or pc_opts
                            elif not set(st.session_state[pc_mt_key]).issubset(pc_opts):
                                valid_prefix_counts = [
                                    count
                                    for count in st.session_state[pc_mt_key]
                                    if count in pc_opts
                                ]
                                st.session_state[pc_mt_key] = (
                                    valid_prefix_counts or pc_opts
                                )
                            selected_mt_prefix_count = st.multiselect(
                                "Prefix Count",
                                pc_opts,
                                key=pc_mt_key,
                            )

            # Update baseline_profile to remember user's current selection
            # This ensures the selected profile is retained when other filters change
            if selected_profile is not None:
                st.session_state.baseline_profile = selected_profile
                # Clear the "filters_were_cleared" flag so the new selection is preserved
                if st.session_state.get("filters_were_cleared", False):
                    st.session_state.filters_were_cleared = False

        with filter_col3:
            # Version -> optional label cascading filters.
            temp_df = df.copy()
            if selected_accelerators:
                temp_df = temp_df[temp_df["accelerator"].isin(selected_accelerators)]
            if selected_profiles:
                temp_df = temp_df[temp_df["profile"].isin(selected_profiles)]

            # Narrow the taxonomy options to the active workload filters.
            if selected_custom_isl_osl:
                temp_df = temp_df[temp_df["custom_isl_osl"] == selected_custom_isl_osl]
            if selected_dataset_filter is not None:
                temp_df = temp_df[temp_df["dataset"] == selected_dataset_filter]
            if selected_spec_decoding_filter:
                temp_df = temp_df[
                    temp_df["spec_decoding"].isin(selected_spec_decoding_filter)
                ]
            if selected_prefix_caching_filter:
                temp_df = temp_df[
                    temp_df["prefix_caching"].isin(selected_prefix_caching_filter)
                ]
            if selected_multiturn_isl_osl:
                temp_df = temp_df[
                    temp_df["multiturn_isl_osl"] == selected_multiturn_isl_osl
                ]
            if selected_mt_turns:
                temp_df = temp_df[temp_df["turns"].isin(selected_mt_turns)]
            if selected_mt_prefix_tokens:
                temp_df = temp_df[
                    temp_df["prefix_tokens"].isin(selected_mt_prefix_tokens)
                ]
            if selected_mt_prefix_count:
                temp_df = temp_df[
                    temp_df["prefix_count"].isin(selected_mt_prefix_count)
                ]

            version_temp = temp_df
            versions = (
                sorted(version_temp["version"].unique().tolist())
                if not version_temp.empty
                else []
            )
            versions_default = [
                version
                for version in st.session_state.get("baseline_versions", versions)
                if version in versions
            ]
            if st.session_state.get("clear_all_filters", False) or st.session_state.get(
                "filters_were_cleared", False
            ):
                versions_default = []
            prev_versions_key = f"versions_filter_{st.session_state.filter_change_key}"
            previous_versions = st.session_state.get(prev_versions_key)
            if previous_versions is not None:
                versions_default = [
                    version for version in previous_versions if version in versions
                ]
            st.session_state[prev_versions_key] = versions_default
            selected_versions = st.multiselect(
                "3️⃣ Select Version(s)",
                versions,
                key=prev_versions_key,
            )

            label_temp = version_temp[version_temp["version"].isin(selected_versions)]
            selected_version_label_pairs = []
            selected_labels = []
            if st.session_state.get("clear_all_filters", False):
                st.session_state.show_label_filter = False

            st.checkbox(
                "Filter by label (optional)",
                key="show_label_filter",
            )
            if st.session_state.show_label_filter:
                label_pairs = label_temp[["version", "label"]].drop_duplicates()
                if not label_pairs.empty:
                    version_order = {
                        version: index
                        for index, version in enumerate(selected_versions)
                    }
                    label_pairs["_version_order"] = label_pairs["version"].map(
                        version_order
                    )
                    label_pairs["_label_order"] = label_pairs["label"].map(
                        lambda label: display_label(label) != "—"
                    )
                    label_pairs = label_pairs.sort_values(
                        ["_label_order", "_version_order", "label"]
                    ).drop(columns=["_version_order", "_label_order"])
                pair_options = {}
                pair_values = {}
                for row in label_pairs.itertuples(index=False):
                    pair = (str(row.version), str(row.label))
                    pair_key = json.dumps(pair, separators=(",", ":"))
                    pair_options[pair_key] = display_version_label(
                        row.version, row.label
                    )
                    pair_values[pair_key] = pair

                label_key = (
                    f"version_labels_filter_{st.session_state.filter_change_key}"
                )
                baseline_pairs = st.session_state.get(
                    "baseline_version_label_pairs", []
                )
                baseline_labels = st.session_state.get("baseline_labels", [])
                unlabeled_default = [
                    key
                    for key, (_, label) in pair_values.items()
                    if display_label(label) == "—"
                ]
                if baseline_pairs:
                    label_default = [
                        key
                        for key, pair in pair_values.items()
                        if pair in baseline_pairs
                    ]
                elif baseline_labels:
                    label_default = [
                        key
                        for key, pair in pair_values.items()
                        if pair[1] in baseline_labels
                    ]
                else:
                    label_default = unlabeled_default
                previous_pairs = st.session_state.get(label_key)
                if previous_pairs is not None:
                    label_default = [
                        key for key in previous_pairs if key in pair_options
                    ]
                    if not label_default and not baseline_pairs and not baseline_labels:
                        label_default = unlabeled_default
                    else:
                        added_versions = set(selected_versions).difference(
                            st.session_state.get(
                                "_persisted_versions", selected_versions
                            )
                        )
                        label_default.extend(
                            key
                            for key in unlabeled_default
                            if pair_values[key][0] in added_versions
                            and key not in label_default
                        )
                st.session_state[label_key] = label_default
                selected_pair_keys = st.multiselect(
                    "Select Label(s) by Release",
                    list(pair_options),
                    format_func=lambda key: pair_options[key],
                    key=label_key,
                )
                selected_version_label_pairs = [
                    pair_values[key] for key in selected_pair_keys
                ]
                selected_labels = sorted(
                    {label for _, label in selected_version_label_pairs}
                )

            run_temp = (
                label_temp[
                    version_label_pair_mask(label_temp, selected_version_label_pairs)
                ]
                if selected_version_label_pairs
                else label_temp[label_temp["label"].eq(DEFAULT_LABEL)]
            )
            uuids = (
                sorted(run_temp.loc[run_temp["uuid"] != "", "uuid"].unique().tolist())
                if not run_temp.empty
                else []
            )
            st.session_state["_taxonomy_uuid_options"] = uuids
            selected_uuids = [
                uuid
                for uuid in st.session_state.get("_persisted_uuids", [])
                if uuid in uuids
            ]
            filter_help_location = st.empty()

        with filter_col4:
            # Models filter - filtered by selected taxonomy, accelerators, profile,
            # and real-dataset cascading filters when active
            temp_df = df.copy()
            if selected_accelerators:
                temp_df = temp_df[temp_df["accelerator"].isin(selected_accelerators)]
            if selected_versions:
                temp_df = temp_df[temp_df["version"].isin(selected_versions)]
            if selected_version_label_pairs:
                temp_df = temp_df[
                    version_label_pair_mask(temp_df, selected_version_label_pairs)
                ]
            else:
                temp_df = temp_df[temp_df["label"].eq(DEFAULT_LABEL)]
            if selected_uuids:
                temp_df = temp_df[temp_df["uuid"].isin(selected_uuids)]

            # Filter models by the currently selected profile
            if selected_profiles:
                temp_df = temp_df[temp_df["profile"].isin(selected_profiles)]

            # Narrow to the selected real-dataset filters
            if selected_custom_isl_osl:
                temp_df = temp_df[temp_df["custom_isl_osl"] == selected_custom_isl_osl]
            if selected_dataset_filter is not None:
                temp_df = temp_df[temp_df["dataset"] == selected_dataset_filter]
            if selected_spec_decoding_filter:
                temp_df = temp_df[
                    temp_df["spec_decoding"].isin(selected_spec_decoding_filter)
                ]
            if selected_prefix_caching_filter:
                temp_df = temp_df[
                    temp_df["prefix_caching"].isin(selected_prefix_caching_filter)
                ]
            # Narrow to multi-turn filters
            if selected_multiturn_isl_osl:
                temp_df = temp_df[
                    temp_df["multiturn_isl_osl"] == selected_multiturn_isl_osl
                ]
            if selected_mt_turns:
                temp_df = temp_df[temp_df["turns"].isin(selected_mt_turns)]
            if selected_mt_prefix_tokens:
                temp_df = temp_df[
                    temp_df["prefix_tokens"].isin(selected_mt_prefix_tokens)
                ]
            if selected_mt_prefix_count:
                temp_df = temp_df[
                    temp_df["prefix_count"].isin(selected_mt_prefix_count)
                ]

            models = (
                sorted(temp_df["model"].unique().tolist()) if not temp_df.empty else []
            )

            if st.session_state.get("clear_all_filters", False) or st.session_state.get(
                "filters_were_cleared", False
            ):
                models_default = []
            elif st.session_state.get("reset_to_defaults", False):
                baseline_models = st.session_state.get("baseline_models", models)
                models_default = [m for m in baseline_models if m in models]
            else:
                baseline_models = st.session_state.get("baseline_models", models)
                models_default = [m for m in baseline_models if m in models]

            # Check if "Select All Models" is checked (from previous render)
            select_all_key = f"select_all_models_{st.session_state.filter_change_key}"
            if select_all_key not in st.session_state and st.session_state.pop(
                "_url_select_all_models", False
            ):
                st.session_state[select_all_key] = True
            select_all_checked = st.session_state.get(select_all_key, False)

            # If "Select All" is checked, set default to all models
            models_to_select = models if select_all_checked else models_default

            # Get previously selected models from session state
            prev_models_key = f"models_filter_{st.session_state.filter_change_key}_all_{select_all_checked}"
            prev_selected = st.session_state.get(prev_models_key, None)

            # Keep previously selected models that are still available in current profile
            # Use 'is not None' to allow empty list selection
            if select_all_checked:
                preserved_selections = models
            elif prev_selected is not None:
                preserved_selections = [m for m in prev_selected if m in models]
            else:
                persisted = st.session_state.get("_persisted_models", None)
                if persisted is not None:
                    preserved_selections = [m for m in persisted if m in models]
                else:
                    preserved_selections = models_to_select

            if select_all_checked:
                # Streamlit ignores ``default`` when this widget key already
                # exists. Keep the checked select-all state aligned with new
                # models that appear after a data refresh.
                st.session_state[prev_models_key] = sync_selected_options(
                    st.session_state.get(prev_models_key), models, select_all=True
                )

            selected_models = st.multiselect(
                "5️⃣ Select Model(s)",
                models,
                default=preserved_selections,
                key=prev_models_key,
            )

            # Checkbox for selecting all models below the dropdown
            st.checkbox(
                "Select All Models",
                value=select_all_checked,
                key=select_all_key,
            )

        with filter_col5:
            # TP sizes filter - filtered by taxonomy, accelerators, versions, models, and profiles
            temp_df = df.copy()
            if selected_accelerators:
                temp_df = temp_df[temp_df["accelerator"].isin(selected_accelerators)]
            if selected_versions:
                temp_df = temp_df[temp_df["version"].isin(selected_versions)]
            if selected_version_label_pairs:
                temp_df = temp_df[
                    version_label_pair_mask(temp_df, selected_version_label_pairs)
                ]
            else:
                temp_df = temp_df[temp_df["label"].eq(DEFAULT_LABEL)]
            if selected_uuids:
                temp_df = temp_df[temp_df["uuid"].isin(selected_uuids)]
            if selected_profiles:
                temp_df = temp_df[temp_df["profile"].isin(selected_profiles)]
            if selected_models:
                temp_df = temp_df[temp_df["model"].isin(selected_models)]

            tp_sizes = (
                sorted(temp_df["TP"].dropna().unique().tolist())
                if not temp_df.empty
                else []
            )

            # Check if "Select All Models" is checked
            select_all_key = f"select_all_models_{st.session_state.filter_change_key}"
            select_all_checked = st.session_state.get(select_all_key, False)

            # Track previous model selection for detecting changes
            tracking_key = "previous_models_for_tp_tracking"
            prev_selected_models = st.session_state.get(tracking_key, None)

            # Track previous available TP sizes to detect filter-driven changes
            avail_tp_key = "previous_available_tp_sizes"
            prev_available_tp = st.session_state.get(avail_tp_key, None)

            # Get previous TP selection
            prev_tp_key = f"tp_filter_{st.session_state.filter_change_key}_all_{select_all_checked}"
            prev_selected_tp = st.session_state.get(prev_tp_key, None)

            # Check if models selection changed
            # On first load (prev is None), don't treat URL-provided models as a "change"
            # so we preserve the URL-based TP selection instead of selecting all.
            models_changed = (
                (prev_selected_models != selected_models)
                if prev_selected_models is not None
                else False
            )

            # Detect TP sizes that reappeared due to filter changes (e.g. adding back an accelerator)
            newly_available_tp = []
            if prev_available_tp is not None:
                newly_available_tp = [
                    tp for tp in tp_sizes if tp not in prev_available_tp
                ]

            if st.session_state.get("clear_all_filters", False) or st.session_state.get(
                "filters_were_cleared", False
            ):
                tp_default = []
            elif models_changed and selected_models:
                # Models changed and some are selected - auto-select all TP sizes for selected models
                tp_default = tp_sizes
            elif select_all_checked:
                # If "Select All Models" is checked, also select all TP sizes
                tp_default = tp_sizes
            elif prev_selected_tp is not None:
                # Models didn't change - preserve user's manual TP selections (filtered to available)
                # Also auto-select any TP sizes that reappeared from filter changes
                tp_default = [
                    tp for tp in prev_selected_tp if tp in tp_sizes
                ] + newly_available_tp
            elif st.session_state.get("_persisted_tp", None) is not None:
                tp_default = [
                    tp for tp in st.session_state["_persisted_tp"] if tp in tp_sizes
                ]
            elif st.session_state.get("reset_to_defaults", False):
                baseline_tp_sizes = st.session_state.get("baseline_tp_sizes", tp_sizes)
                tp_default = [tp for tp in baseline_tp_sizes if tp in tp_sizes]
            else:
                baseline_tp_sizes = st.session_state.get("baseline_tp_sizes", tp_sizes)
                tp_default = [tp for tp in baseline_tp_sizes if tp in tp_sizes]

            if select_all_checked or (models_changed and selected_models):
                # Keep the existing upstream auto-select behavior effective
                # when Streamlit has already stored this widget's value.
                st.session_state[prev_tp_key] = sync_selected_options(
                    st.session_state.get(prev_tp_key), tp_default, select_all=True
                )

            selected_tp = st.multiselect(
                "6️⃣ Select TP Size(s)",
                tp_sizes,
                default=tp_default,
                key=prev_tp_key,
            )

            if st.button(
                "⚙️ Advanced Filters",
                help="Show/hide optional UUID and DP filters",
                use_container_width=True,
            ):
                st.session_state.show_advanced_filters = not st.session_state.get(
                    "show_advanced_filters", False
                )
                st.rerun()
            # Update tracking variables with current selection
            st.session_state[tracking_key] = selected_models
            st.session_state[avail_tp_key] = tp_sizes

        if st.session_state.get("clear_all_filters", False):
            st.session_state.clear_all_filters = False
        if st.session_state.get("reset_to_defaults", False):
            st.session_state.reset_to_defaults = False

        # URL sync is now handled after section rendering (single atomic from_dict call)

        # --- Advanced Filters (UUID and DP) ---
        selected_uuids = list(selected_uuids)
        selected_dp = []
        _has_dp = "DP" in df.columns

        if st.session_state.get("show_advanced_filters", False):
            adv_col1, adv_col2 = st.columns([1, 1])
            fck = st.session_state.get("filter_change_key", 0)

            with adv_col1:
                uuid_options = st.session_state.get("_taxonomy_uuid_options", [])
                uuid_key = f"uuids_filter_{fck}"
                uuid_default = [
                    uuid
                    for uuid in st.session_state.get("_persisted_uuids", [])
                    if uuid in uuid_options
                ]
                st.session_state[uuid_key] = sync_selected_options(
                    st.session_state.get(uuid_key, uuid_default), uuid_options
                )
                selected_uuids = st.multiselect(
                    "7️⃣ Inspect Run ID / UUID(s)",
                    uuid_options,
                    default=uuid_default,
                    key=uuid_key,
                    help="Optional. Use this only to inspect specific executions; labels identify configurations.",
                )

            with adv_col2:
                dp_values = sorted(df["DP"].dropna().unique().tolist())
                dp_key = f"dp_filter_{fck}"
                if _has_dp and dp_values:
                    dp_default = st.session_state.get("baseline_dp_sizes", dp_values)
                    st.session_state[dp_key] = sync_selected_options(
                        st.session_state.get(dp_key, dp_default), dp_values
                    )
                    selected_dp = st.multiselect(
                        "8️⃣ Select DP Size(s)",
                        dp_values,
                        key=dp_key,
                    )
                else:
                    st.caption("No DP data available")

        with filter_help_location.popover("❓ Filters Help", use_container_width=True):
            st.markdown("### ✅ Run taxonomy")
            st.code(
                "Release version\n  └─ Optional label\n      └─ Run ID / UUID",
                language=None,
            )
            st.caption(
                "Selecting a release shows its unlabeled runs. Turn on the optional label filter to add labeled runs."
            )
            st.markdown("### Valid filter combinations")
            st.markdown("View the available combinations of filters:")

            # Exclude models that only appear under the Custom ISL/OSL profile.
            _fh_non_custom_models = set(
                df[df["profile"] != "Custom ISL/OSL"]["model"].unique()
            )
            _fh_df = df[df["model"].isin(_fh_non_custom_models)]

            tree_view = st.radio(
                "Group by:",
                options=["Model", "Version"],
                horizontal=True,
                key="filter_help_tree_view",
            )

            if tree_view == "Model":
                _fh_models = sorted(_fh_df["model"].unique())
                for _fh_model in _fh_models:
                    _fh_data = _fh_df[_fh_df["model"] == _fh_model]
                    with st.expander(f"🤖 {_fh_model}", expanded=False):
                        combo_dict = {}
                        for _, row in _fh_data.iterrows():
                            acc = row["accelerator"]
                            version = row["version"]
                            label = row["label"]
                            profile = row["profile"]
                            tp = row["TP"]
                            acc_dict = combo_dict.setdefault(acc, {})
                            version_dict = acc_dict.setdefault(version, {})
                            label_dict = version_dict.setdefault(label, {})
                            label_dict.setdefault(profile, [])
                            if tp not in label_dict[profile]:
                                label_dict[profile].append(tp)
                        tree_text = ""
                        for acc in sorted(combo_dict):
                            tree_text += f"🔧 {acc}\n"
                            for version in sorted(combo_dict[acc]):
                                tree_text += f"    📦 {version}\n"
                                for label in sorted(combo_dict[acc][version]):
                                    tree_text += f"        🏷️ {display_label(label)}\n"
                                    for profile in sorted(
                                        combo_dict[acc][version][label]
                                    ):
                                        tp_list = ", ".join(
                                            map(
                                                str,
                                                sorted(
                                                    combo_dict[acc][version][label][
                                                        profile
                                                    ]
                                                ),
                                            )
                                        )
                                        profile_display = clean_profile_name(profile)
                                        tree_text += f"            📋 {profile_display} → TP: {tp_list}\n"
                            tree_text += "\n"
                        st.code(tree_text, language=None)
            else:
                _fh_versions = sorted(_fh_df["version"].unique())
                for _fh_ver in _fh_versions:
                    _fh_vdata = _fh_df[_fh_df["version"] == _fh_ver]
                    with st.expander(f"📦 {_fh_ver}", expanded=False):
                        combo_dict = {}
                        for _, row in _fh_vdata.iterrows():
                            acc = row["accelerator"]
                            model = row["model"]
                            label = row["label"]
                            profile = row["profile"]
                            tp = row["TP"]
                            acc_dict = combo_dict.setdefault(acc, {})
                            model_dict = acc_dict.setdefault(model, {})
                            label_dict = model_dict.setdefault(label, {})
                            label_dict.setdefault(profile, [])
                            if tp not in label_dict[profile]:
                                label_dict[profile].append(tp)
                        tree_text = f"📦 {_fh_ver}\n"
                        for acc in sorted(combo_dict):
                            tree_text += f"    🔧 {acc}\n"
                            for model_full in sorted(combo_dict[acc]):
                                tree_text += f"        🤖 {model_full}\n"
                                for label in sorted(combo_dict[acc][model_full]):
                                    tree_text += (
                                        f"            🏷️ {display_label(label)}\n"
                                    )
                                    for profile in sorted(
                                        combo_dict[acc][model_full][label]
                                    ):
                                        tp_list = ", ".join(
                                            map(
                                                str,
                                                sorted(
                                                    combo_dict[acc][model_full][label][
                                                        profile
                                                    ]
                                                ),
                                            )
                                        )
                                        profile_display = clean_profile_name(profile)
                                        tree_text += f"                📋 {profile_display} → TP: {tp_list}\n"
                            tree_text += "\n"
                        st.code(tree_text, language=None)

        def _apply_filters(d):
            """Apply all sidebar filters to any DataFrame with the same schema."""
            _tp = d["TP"].isin(selected_tp) | d["TP"].isna()
            _dp = (
                (d["DP"].isin(selected_dp) | d["DP"].isna())
                if st.session_state.get("show_advanced_filters", False)
                and _has_dp
                and selected_dp
                else True
            )
            _custom = (
                (d["custom_isl_osl"] == selected_custom_isl_osl)
                if selected_profile == "Custom ISL/OSL" and selected_custom_isl_osl
                else True
            )
            _dataset = (
                (d["dataset"] == selected_dataset_filter)
                if selected_dataset_filter is not None
                else True
            )
            _sd = (
                d["spec_decoding"].isin(selected_spec_decoding_filter)
                if selected_spec_decoding_filter
                else True
            )
            _pc = (
                d["prefix_caching"].isin(selected_prefix_caching_filter)
                if selected_prefix_caching_filter
                else True
            )
            _mt_isl_osl = (
                (d["multiturn_isl_osl"] == selected_multiturn_isl_osl)
                if selected_profile == "Multi-turn" and selected_multiturn_isl_osl
                else True
            )
            _mt_turns = (
                d["turns"].isin(selected_mt_turns)
                if selected_mt_turns is not None
                else True
            )
            _mt_pt = (
                d["prefix_tokens"].isin(selected_mt_prefix_tokens)
                if selected_mt_prefix_tokens is not None
                else True
            )
            _mt_pc = (
                d["prefix_count"].isin(selected_mt_prefix_count)
                if selected_mt_prefix_count is not None
                else True
            )
            _label = (
                version_label_pair_mask(d, selected_version_label_pairs)
                if selected_version_label_pairs
                else d["label"].eq(DEFAULT_LABEL)
            )
            _uuid = d["uuid"].isin(selected_uuids) if selected_uuids else True
            return d[
                d["accelerator"].isin(selected_accelerators)
                & d["model"].isin(selected_models)
                & d["version"].isin(selected_versions)
                & _label
                & _uuid
                & (d["profile"].isin(selected_profiles) if selected_profiles else True)
                & _tp
                & _custom
                & _dataset
                & _sd
                & _pc
                & _mt_isl_osl
                & _mt_turns
                & _mt_pt
                & _mt_pc
                & _dp
            ].copy()

        filtered_df = _apply_filters(df)
        filtered_per_turn_df = (
            _apply_filters(per_turn_df) if not per_turn_df.empty else pd.DataFrame()
        )

        # Detect if filters have changed and close expanders
        current_filter_state = {
            "accelerators": tuple(sorted(selected_accelerators)),
            "models": tuple(sorted(selected_models)),
            "versions": tuple(sorted(selected_versions)),
            "version_label_pairs": tuple(sorted(selected_version_label_pairs)),
            "uuids": tuple(sorted(selected_uuids)),
            "profile": selected_profile,
            "tp": tuple(sorted(selected_tp)),
        }

        previous_filter_state = st.session_state.get("previous_filter_state", None)

        # If filters have changed (and not first run), close all expanders
        if (
            previous_filter_state is not None
            and previous_filter_state != current_filter_state
        ):
            st.session_state.performance_plots_expanded = False
            st.session_state.model_comparison_expanded = False
            st.session_state.compare_configs_expanded = False
            st.session_state.runtime_configs_expanded = False
            st.session_state.energy_expanded = False

        # Store current filter state for next comparison
        st.session_state.previous_filter_state = current_filter_state

        # Persist filter selections so they survive section switches
        st.session_state._persisted_profile = selected_profile
        st.session_state._persisted_accelerators = list(selected_accelerators)
        st.session_state._persisted_models = list(selected_models)
        st.session_state._persisted_versions = list(selected_versions)
        st.session_state._persisted_labels = list(selected_labels)
        st.session_state._persisted_version_label_pairs = list(
            selected_version_label_pairs
        )
        st.session_state._persisted_uuids = list(selected_uuids)
        st.session_state._persisted_tp = list(selected_tp)

    if not filtered_df.empty:
        accelerator_color_map = {
            "H200": "#1f77b4",
            "MI300X": "#ff7f0e",
            "TPU": "#2ca02c",
        }

        st.markdown(
            '<hr style="margin-top: 0; margin-bottom: 0.5rem; border: none; border-top: 1px solid rgba(151,166,195,0.2);">',
            unsafe_allow_html=True,
        )

        # Build dynamic section list based on selected profile
        section_list = [
            "🏠 Overview",
            "🔍 Competitive Analysis",
            "📊 Performance Plots",
        ]
        if selected_profile == "Custom ISL/OSL":
            section_list.append("📈 Dataset Representation")
        section_list.append("🔄 Pareto Tradeoff Analysis")
        if selected_profile != "Custom ISL/OSL":
            section_list.append("🏆 Model Performance Comparison")
        section_list.append("⚖️ Compare Versions")
        if selected_profile == "Custom ISL/OSL":
            section_list.append("⚖️ Compare Configurations")
        if selected_profile != "Custom ISL/OSL":
            section_list.append("📈 Performance Trends")
            section_list.append("💰 Cost Analysis")
        if selected_profile != "Custom ISL/OSL":
            section_list.append("🌱 Energy Computation")
        section_list.append("⚙️ Runtime Server Configs")
        section_list.append("📋 View Logs")
        section_list.append("📄 Filtered Data")

        SECTION_GROUPS = [
            (
                "Dashboard",
                [
                    "🏠 Overview",
                    "🔍 Competitive Analysis",
                ],
            ),
            (
                "Performance Analysis",
                [
                    "📊 Performance Plots",
                    "📈 Dataset Representation",
                    "⚖️ Compare Versions",
                    "⚖️ Compare Configurations",
                ],
            ),
            (
                "Insights",
                [
                    "📈 Performance Trends",
                    "💰 Cost Analysis",
                    "🏆 Model Performance Comparison",
                    "🌱 Energy Computation",
                ],
            ),
            (
                "Tools",
                [
                    "🔄 Pareto Tradeoff Analysis",
                    "⚙️ Runtime Server Configs",
                    "📋 View Logs",
                    "📄 Filtered Data",
                ],
            ),
        ]

        # Ensure selected section is valid for current profile
        current_section = st.session_state.get("active_section", section_list[0])
        if current_section not in section_list:
            current_section = section_list[0]
        st.session_state.active_section = current_section

        # Render grouped sidebar navigation
        with st.sidebar:
            for group_name, group_sections in SECTION_GROUPS:
                visible = [s for s in group_sections if s in section_list]
                if not visible:
                    continue
                st.markdown(
                    f'<p class="nav-group-header">{group_name}</p>',
                    unsafe_allow_html=True,
                )
                for section_name in visible:
                    is_active = section_name == current_section
                    btn_type = "primary" if is_active else "secondary"
                    if st.button(
                        section_name,
                        key=f"nav_{section_name}",
                        use_container_width=True,
                        type=btn_type,
                    ):
                        if section_name == "🏠 Overview":
                            available_overview_versions = _available_overview_versions(
                                _source_version_series(df).dropna().unique()
                            )
                            first_pair = _default_overview_pair(
                                available_overview_versions
                            )
                            st.session_state["overview_release_pair"] = (
                                f"{first_pair['current']} vs {first_pair['previous']}"
                                if first_pair
                                else "Custom"
                            )
                        st.session_state.active_section = section_name
                        st.rerun()

        def _render_selected_section(sel):
            """Render the currently selected section content."""
            if sel in {
                "📊 Performance Plots",
                "📈 Dataset Representation",
                "🏆 Model Performance Comparison",
                "⚖️ Compare Configurations",
                "💰 Cost Analysis",
                "⚙️ Runtime Server Configs",
                "📋 View Logs",
                "📄 Filtered Data",
            }:
                _render_methodology_note(filtered_df["version"].unique())

            if sel == "🏠 Overview":
                render_overview_section(df)
            elif sel == "🔍 Competitive Analysis":
                render_competitive_analysis_section(df)
            elif sel == "📊 Performance Plots":
                render_performance_plots_section(
                    filtered_df, filtered_per_turn_df, use_expander=False
                )
            elif sel == "📈 Dataset Representation":
                render_dataset_representation_section(
                    selected_profile, use_expander=False
                )
            elif sel == "🔄 Pareto Tradeoff Analysis":
                render_pareto_plots_section(preloaded_df=df, use_expander=False)
            elif sel == "🏆 Model Performance Comparison":
                render_model_performance_comparison_section(
                    filtered_df, accelerator_color_map, use_expander=False
                )
            elif sel == "⚖️ Compare Versions":
                render_compare_versions_summary_section(df, use_expander=False)
            elif sel == "⚖️ Compare Configurations":
                render_compare_configurations_section(
                    filtered_df, selected_profile, use_expander=False
                )
            elif sel == "📈 Performance Trends":
                render_performance_trends_section(df, use_expander=False)
            elif sel == "💰 Cost Analysis":
                render_cost_analysis_section(
                    filtered_df, accelerator_color_map, use_expander=False
                )
            elif sel == "🌱 Energy Computation":
                render_energy_carbon_methodology_section(df, use_expander=False)
            elif sel == "⚙️ Runtime Server Configs":
                render_runtime_configs_section(filtered_df, use_expander=False)
            elif sel == "📋 View Logs":
                render_view_logs_section(filtered_df, use_expander=False)
            elif sel == "📄 Filtered Data":
                render_filtered_data_section(
                    filtered_df, filtered_per_turn_df, use_expander=False
                )

        _render_selected_section(current_section)

        # Sync full URL state (main filters + section + section filters) in one atomic call
        with contextlib.suppress(Exception):
            desired_params = {}
            # Preserve the view param
            if "view" in st.query_params:
                desired_params["view"] = st.query_params["view"]
            # Main filters
            if selected_accelerators:
                desired_params["accelerators"] = ",".join(selected_accelerators)
            if selected_models:
                desired_params["models"] = ",".join(selected_models)
            if selected_versions:
                desired_params["versions"] = ",".join(selected_versions)
            if st.session_state.get("show_label_filter", False):
                desired_params["label_filter"] = "1"
            desired_params.update(
                taxonomy_query_params(
                    selected_labels,
                    selected_uuids,
                    selected_version_label_pairs,
                )
            )
            if selected_profile:
                desired_params["profile"] = selected_profile
            if selected_profile == "Custom ISL/OSL":
                custom_val = st.session_state.get("selected_custom_isl_osl")
                if custom_val:
                    desired_params["custom_isl_osl"] = custom_val
                if custom_val == "0/0":
                    ds_val = st.session_state.get("selected_dataset_filter")
                    if ds_val:
                        desired_params["dataset"] = ds_val
                    sd_val = st.session_state.get("selected_spec_decoding_filter")
                    if sd_val:
                        desired_params["spec_decoding"] = ",".join(sd_val)
                    pc_val = st.session_state.get("selected_prefix_caching_filter")
                    if pc_val:
                        desired_params["prefix_caching"] = ",".join(pc_val)
            if selected_profile == "Multi-turn":
                mt_val = st.session_state.get("selected_multiturn_isl_osl")
                if mt_val:
                    desired_params["multiturn_isl_osl"] = mt_val

                def _fmt(v):
                    return (
                        str(int(v)) if isinstance(v, float) and v == int(v) else str(v)
                    )

                if selected_mt_turns:
                    desired_params["mt_turns"] = ",".join(map(_fmt, selected_mt_turns))
                if selected_mt_prefix_tokens:
                    desired_params["mt_prefix_tokens"] = ",".join(
                        map(_fmt, selected_mt_prefix_tokens)
                    )
                if selected_mt_prefix_count:
                    desired_params["mt_prefix_count"] = ",".join(
                        map(_fmt, selected_mt_prefix_count)
                    )
            if selected_tp:
                desired_params["tp_sizes"] = ",".join(map(str, selected_tp))
            if st.session_state.get("show_advanced_filters", False):
                desired_params["advanced"] = "1"
                if selected_dp:
                    desired_params["dp_sizes"] = ",".join(map(str, selected_dp))
            if select_all_checked:
                desired_params["all_models"] = "1"
            custom_colors = st.session_state.get("performance_custom_colors", {})
            if custom_colors:
                desired_params["pp_colors"] = encode_query_mapping(custom_colors)
            custom_shapes = st.session_state.get("performance_custom_shapes", {})
            if custom_shapes:
                desired_params["pp_shapes"] = encode_query_mapping(custom_shapes)
            # Section + section-specific filters
            active = st.session_state.get("active_section")
            if active and active in SECTION_TO_SLUG:
                slug = SECTION_TO_SLUG[active]
                desired_params["section"] = slug
                if slug in SECTION_FILTER_KEYS:
                    for url_key, ss_key in SECTION_FILTER_KEYS[slug].items():
                        val = st.session_state.get(ss_key)
                        if val is not None:
                            if isinstance(val, list):
                                desired_params[url_key] = ",".join(map(str, val))
                            else:
                                desired_params[url_key] = str(val)
                # Compare Versions: also encode the dynamic concurrency key
                if slug == "compare_versions":
                    cv_v1 = st.session_state.get("compare_summary_v1")
                    cv_v1_label = st.session_state.get("compare_summary_v1_label")
                    cv_v2 = st.session_state.get("compare_summary_v2")
                    cv_v2_label = st.session_state.get("compare_summary_v2_label")
                    cv_gpu = st.session_state.get("compare_summary_accelerator")
                    cv_prof = st.session_state.get("compare_summary_profile")
                    if all([cv_v1, cv_v1_label, cv_v2, cv_v2_label, cv_gpu, cv_prof]):
                        conc_key = (
                            f"compare_summary_conc_{cv_v1}_{cv_v1_label}_{cv_v2}_"
                            f"{cv_v2_label}_{cv_gpu}_{cv_prof}"
                        )
                        conc_val = st.session_state.get(conc_key)
                        if conc_val is not None and isinstance(conc_val, list):
                            desired_params["cv_conc"] = ",".join(map(str, conc_val))
            st.query_params.from_dict(desired_params)

    else:
        if selected_models:
            available_data_info = []

            for model in selected_models:
                model_data = df[df["model"] == model]
                if not model_data.empty:
                    available_profiles = sorted(model_data["profile"].unique().tolist())
                    available_accelerators = sorted(
                        model_data["accelerator"].unique().tolist()
                    )
                    available_versions = sorted(model_data["version"].unique().tolist())
                    available_tp = sorted(model_data["TP"].unique().tolist())

                    model_short = model.split("/")[-1] if "/" in model else model

                    available_data_info.append(
                        {
                            "model": model_short,
                            "original_model_name": model,
                            "profiles": available_profiles,
                            "accelerators": available_accelerators,
                            "versions": available_versions,
                            "tp_sizes": available_tp,
                        }
                    )

            if available_data_info:
                with st.container():
                    st.markdown(
                        """
                        <div class='no-data-error-banner' style='padding: 5px; border-radius: 2px; margin: 5px 0; text-align: center; box-shadow: 0 6px 12px rgba(0,0,0,0.1);'>
                            <h2 style='margin: 0; font-size: 1.8em; font-weight: bold;'>
                                 No Data Matches Your Current Filter Settings
                            </h2>
                            <h3 style='margin: 5px 0 0 0; font-size: 1.2em; opacity: 0.8;'>
                                See available filter combinations for your selected model(s) below:
                            </h3>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    for info in available_data_info:
                        original_model_name = info["original_model_name"]
                        model_data = df[df["model"] == original_model_name]

                        with st.expander(
                            f"📊 {info['model']} - Available Filter Combinations"
                        ):
                            combo_dict = {}
                            for _, row in model_data.iterrows():
                                acc = row["accelerator"]
                                version = row["version"]
                                label = row["label"]
                                profile = row["profile"]
                                tp = row["TP"]

                                version_dict = combo_dict.setdefault(version, {})
                                label_dict = version_dict.setdefault(label, {})
                                acc_dict = label_dict.setdefault(acc, {})
                                acc_dict.setdefault(profile, [])

                                if tp not in acc_dict[profile]:
                                    acc_dict[profile].append(tp)

                            tree_text = ""
                            for version in sorted(combo_dict):
                                tree_text += f"📦 {version}\n"
                                for label in sorted(combo_dict[version]):
                                    tree_text += f"    🏷️ {display_label(label)}\n"
                                    for acc in sorted(combo_dict[version][label]):
                                        tree_text += f"        🔧 {acc}\n"
                                        for profile in sorted(
                                            combo_dict[version][label][acc]
                                        ):
                                            tp_list = ", ".join(
                                                map(
                                                    str,
                                                    sorted(
                                                        combo_dict[version][label][acc][
                                                            profile
                                                        ]
                                                    ),
                                                )
                                            )
                                            profile_display = clean_profile_name(
                                                profile
                                            )
                                            tree_text += f"            📋 {profile_display} → TP Sizes: {tp_list}\n"
                                tree_text += "\n"

                            st.code(tree_text, language=None)

            else:
                st.error(
                    "❌ **No data found for the selected model(s).** Please select a different model."
                )
        else:
            st.warning(
                "❌ **No data matches your current filter settings.** Please adjust the filters."
            )

    # Add floating Staging Performance Agent button (visible on all views)
    st.markdown(
        """
        <style>
        .floating-ai-button {
            position: fixed;
            bottom: 40px;
            right: 40px;
            z-index: 9999;
        }
        .floating-ai-button a {
            text-decoration: none;
            color: white !important;
        }
        .floating-ai-button button {
            padding: 14px 24px;
            background: linear-gradient(135deg, #ee0000 0%, #a00000 100%);
            color: white !important;
            font-weight: 600;
            font-size: 1rem;
            border: none;
            border-radius: 50px;
            cursor: pointer;
            box-shadow: 0 6px 20px rgba(238, 0, 0, 0.4);
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            gap: 8px;
            white-space: nowrap;
        }
        .floating-ai-button button:hover {
            transform: translateY(-3px) scale(1.02);
            box-shadow: 0 8px 25px rgba(238, 0, 0, 0.5);
        }
        .floating-ai-button button:active {
            transform: translateY(-1px) scale(0.98);
        }
        .floating-ai-button button span {
            color: white !important;
        }
        .ai-button-icon {
            font-size: 1.3rem;
            animation: pulse 2s infinite;
        }
        @keyframes pulse {
            0%, 100% { transform: scale(1); }
            50% { transform: scale(1.1); }
        }
        </style>
        <div class="floating-ai-button">
            <a href="https://aidash-agent-staging.apps.ocp4.intlab.redhat.com" target="_blank">
                <button title="Ask questions about performance metrics, compare models across versions, analyze cost efficiency, and get AI-powered insights in natural language">
                    <span class="ai-button-icon">🤖</span>
                    <span>Staging Performance Agent</span>
                </button>
            </a>
        </div>
        """,
        unsafe_allow_html=True,
    )


main()

# Click anywhere on main area to collapse sidebar + hamburger icon replacement
_active_section = st.session_state.get("active_section", "🏠 Overview")
_stc.html(
    f"""
<script>
(function() {{
    var doc = parent.document;

    // --- Scroll to top on section change ---
    var currentSection = "{_active_section}";
    if (doc._lastSection && doc._lastSection !== currentSection) {{
        var main = doc.querySelector('[data-testid="stMain"]');
        if (main) main.scrollTop = 0;
        var sc = doc.querySelector('.main');
        if (sc) sc.scrollTop = 0;
        parent.window.scrollTo(0, 0);
    }}
    doc._lastSection = currentSection;

    // --- Click-to-close sidebar ---
    // Re-attach on every Streamlit rerun: the old iframe (and its JS context
    // including the previous handler function) is destroyed on navigation,
    // so the handler must be recreated from the current iframe's context.
    var NO_COLLAPSE_SECTIONS = [
        "\U0001f3e0 Overview",
        "\U0001f50d Competitive Analysis",
        "\U0001f4c8 Performance Trends"
    ];
    var collapseEnabled = NO_COLLAPSE_SECTIONS.indexOf(currentSection) === -1;

    if (doc._sidebarClickClose) {{
        doc.removeEventListener('click', doc._sidebarClickClose);
    }}
    if (doc._clickCloseTimeout) {{
        clearTimeout(doc._clickCloseTimeout);
    }}

    doc._sidebarClickClose = function(e) {{
        if (!collapseEnabled) return;
        var sb = doc.querySelector('[data-testid="stSidebar"]');
        if (!sb || sb.getAttribute('aria-expanded') !== 'true') return;
        var main = doc.querySelector('[data-testid="stMain"]');
        if (!main || !main.contains(e.target)) return;
        setTimeout(function() {{
            var sb2 = doc.querySelector('[data-testid="stSidebar"]');
            if (!sb2 || sb2.getAttribute('aria-expanded') !== 'true') return;
            var closeBtn = sb2.querySelector('[data-testid="stSidebarHeader"] button')
                        || sb2.querySelector('button[kind="headerNoPadding"]')
                        || sb2.querySelector('button[kind="header"]');
            if (closeBtn) closeBtn.click();
        }}, 0);
    }};

    var clickDelay = doc._clickCloseInitialized ? 0 : 1500;
    doc._clickCloseInitialized = true;
    doc._clickCloseTimeout = setTimeout(function() {{
        doc.addEventListener('click', doc._sidebarClickClose);
    }}, clickDelay);

    // --- Hamburger icon replacement ---
    if (doc._hamburgerInterval) clearInterval(doc._hamburgerInterval);

    function scan() {{
        // Sidebar close button (when sidebar is open)
        var sb = doc.querySelector('[data-testid="stSidebar"]');
        if (sb) {{
            var hdr = sb.querySelector('[data-testid="stSidebarHeader"] button')
                   || sb.querySelector('button[kind="headerNoPadding"]')
                   || sb.querySelector('button[kind="header"]');
            if (hdr) {{
                hdr.classList.add('hamburger-btn');
                hdr.setAttribute('data-tooltip', 'Collapse sidebar');
            }}
        }}
        // Sidebar expand button (only when sidebar is collapsed)
        var sidebarOpen = sb && sb.getAttribute('aria-expanded') === 'true';
        if (!sidebarOpen) {{
            var header = doc.querySelector('[data-testid="stHeader"]');
            if (header) {{
                var firstBtn = header.querySelector('button');
                if (firstBtn) {{
                    firstBtn.classList.add('hamburger-btn');
                    firstBtn.setAttribute('data-tooltip', 'Expand sidebar');
                    if (!firstBtn.classList.contains('hamburger-pulse')) {{
                        firstBtn.classList.add('hamburger-pulse');
                    }}
                }}
            }}
        }}
        // Remove pulse when sidebar is open
        if (sidebarOpen && sb) {{
            var hdrBtn = sb.querySelector('[data-testid="stSidebarHeader"] button')
                      || sb.querySelector('button[kind="headerNoPadding"]')
                      || sb.querySelector('button[kind="header"]');
            if (hdrBtn) hdrBtn.classList.remove('hamburger-pulse');
        }}
    }}

    scan();
    doc._hamburgerInterval = setInterval(scan, 500);
}})();
</script>
""",
    height=0,
)
