# mypy: ignore-errors
"""vLLM-Omni Performance Dashboard Module.

Loads the consolidated Omni benchmark CSV (text, speech-out, and ASR) and
renders modality-aware performance and quality views. The module follows the
same S3/local-CSV loading pattern as ``llmd_dashboard.py`` and keeps the
RHAIIS sidebar navigation shell.
"""

import hashlib
import logging
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st

from dashboard_taxonomy import (
    MARKER_SYMBOLS,
    add_trace_metadata,
    deterministic_color_map,
)

if "plotly_white_light" not in pio.templates:
    pio.templates["plotly_white_light"] = pio.templates["plotly_white"]
pio.templates.default = "plotly_white_light"

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# S3 configuration (same env convention as the main dashboard)
S3_BUCKET = os.environ.get("S3_BUCKET")
S3_KEY_OMNI = os.environ.get("S3_KEY_OMNI", "consolidated_dashboard_omni.csv")
S3_REGION = os.environ.get("S3_REGION", "us-east-1")

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "")
MLFLOW_BASE_URL = os.environ.get("MLFLOW_BASE_URL", MLFLOW_TRACKING_URI)
MLFLOW_WORKSPACE = os.environ.get("MLFLOW_WORKSPACE", "")
OMNI_MLFLOW_WORKSPACE = os.environ.get("OMNI_MLFLOW_WORKSPACE", MLFLOW_WORKSPACE)
OMNI_MLFLOW_EXPERIMENT_ID = os.environ.get("OMNI_MLFLOW_EXPERIMENT_ID", "")
MLFLOW_LOG_ARTIFACT_PREFIX = os.environ.get("MLFLOW_LOG_ARTIFACT_PREFIX", "logs")
MAX_LOG_DISPLAY_CHARS = 2_000_000
OMNI_LOG_DIR = os.environ.get("OMNI_LOG_DIR", "datasets/omni/logs")
S3_LOGS_BUCKET = os.environ.get("S3_LOGS_BUCKET", "")
S3_LOGS_PREFIX = os.environ.get("S3_LOGS_PREFIX", "logs/")

GRAFANA_BASE_URL = os.environ.get("GRAFANA_BASE_URL", "")
OMNI_GRAFANA_DASHBOARD_UID = os.environ.get("OMNI_GRAFANA_DASHBOARD_UID", "")

NUMERIC_COLUMNS = [
    "concurrency",
    "measured_concurrency",
    "num_prompts",
    "num_utterances",
    "tp",
    "pp",
    "dp",
    "gpu_count",
    "request_throughput_rps",
    "output_token_throughput",
    "total_token_throughput",
    "audio_throughput_x",
    "audio_rtf_mean",
    "audio_rtf_median",
    "audio_rtf_p95",
    "audio_rtf_p99",
    "audio_ttfp_ms_mean",
    "audio_ttfp_ms_median",
    "audio_ttfp_ms_p95",
    "audio_ttfp_ms_p99",
    "audio_underrun_s_mean",
    "audio_underrun_s_median",
    "audio_underrun_s_p95",
    "audio_underrun_s_p99",
    "audio_continuity_ok_rate",
    "ttft_ms_mean",
    "ttft_ms_median",
    "ttft_ms_p95",
    "ttft_ms_p99",
    "tpot_ms_mean",
    "tpot_ms_median",
    "tpot_ms_p95",
    "tpot_ms_p99",
    "itl_ms_mean",
    "itl_ms_median",
    "itl_ms_p95",
    "itl_ms_p99",
    "e2el_ms_mean",
    "e2el_ms_median",
    "e2el_ms_p95",
    "e2el_ms_p99",
    "wer",
    "rtfx",
    "transcription_throughput_utterances_s",
    "audio_input_duration_s_total",
    "audio_output_duration_s_total",
]

LOAD_GENERATORS = {
    "guidellm",
    "vllm-omni-bench-serve",
    "vllm-bench-serve",
    "locust",
    "k6",
}

TASK_TYPE_LABELS = {
    "voice_clone": "TTS - Voice Clone",
    "default_voice": "TTS - Default Voice",
    "voice_design": "TTS - Voice Design",
    "asr_transcription": "ASR / STT - Transcription",
    "text_to_text": "Text - Text generation",
}

TASK_TYPE_ORDER = [
    "voice_clone",
    "default_voice",
    "voice_design",
    "asr_transcription",
    "text_to_text",
]

TASK_HELP = (
    "- **TTS - Voice Clone**: clone a reference voice from an audio sample.\n"
    "- **TTS - Default Voice**: synthesize with a preset or automatic voice.\n"
    "- **TTS - Voice Design**: synthesize from a voice description.\n"
    "- **ASR / STT - Transcription**: transcribe audio to text.\n"
    "- **Text - Text generation**: text-to-text generation."
)

DATASET_HELP = (
    "- **seed-tts**: reference audio + transcript; voice cloning (Base models).\n"
    "- **seed-tts-text**: text-only prompts; preset or automatic voice "
    "(CustomVoice, OmniVoice, Voxtral).\n"
    "- **seed-tts-design**: voice description + text; voice-design models.\n"
    "- **(unspecified)**: legacy rows that did not record a dataset."
)


def _task_label(value: str) -> str:
    return TASK_TYPE_LABELS.get(str(value), str(value))


def _omni_legend_label(row: pd.Series) -> str:
    tp = row.get("TP")
    if pd.notna(tp):
        tp_text = f"TP={int(tp) if float(tp).is_integer() else tp}"
    else:
        tp_text = "TP=N/A"
    recipe = str(row.get("recipe") or "default").strip()
    if recipe.lower() == "b8":
        recipe = "B8"
    return " | ".join(
        [
            str(row.get("model_short") or row.get("model") or "?"),
            str(row.get("runtime_version") or "?"),
            _task_label(row.get("task_type")),
            str(row.get("dataset") or "?"),
            recipe,
            tp_text,
        ]
    )


PLOT_CUSTOM_DATA = [
    "accelerator",
    "model_short",
    "runtime_version",
    "task_label",
    "dataset",
    "concurrency",
    "num_prompts",
    "deployment_uuid_hover",
    "runtime_args_hover",
    "response_format_label",
]

# Default Filtered Data view. The full row stays available via the CSV download
# and the "Show all columns" toggle.
OMNI_DISPLAY_COLUMNS = [
    "model",
    "runtime_version",
    "mlflow_link",
    "grafana_metrics_link",
    "recipe",
    "task_type",
    "dataset",
    "response_format",
    "concurrency",
    "num_prompts",
    "audio_ttfp_ms_p95",
    "audio_rtf_p95",
    "audio_underrun_s_p95",
    "audio_throughput_x",
    "e2el_ms_p95",
    "duration_s",
    "successful_requests",
    "errored_requests",
    "status",
]


def _display_frame(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [column for column in OMNI_DISPLAY_COLUMNS if column in frame.columns]
    return frame[columns] if columns else frame


def _mlflow_link(row: pd.Series):
    run_id = str(row.get("mlflow_run_id") or "").strip()
    if (
        not run_id
        or run_id.lower() in ("nan", "none")
        or not MLFLOW_BASE_URL
        or not OMNI_MLFLOW_EXPERIMENT_ID
    ):
        return ""
    return (
        f"{MLFLOW_BASE_URL}/#/experiments/{OMNI_MLFLOW_EXPERIMENT_ID}"
        f"/runs/{run_id}/artifacts?workspace={OMNI_MLFLOW_WORKSPACE}"
    )


def _grafana_metrics_link(row: pd.Series):
    if not GRAFANA_BASE_URL or not OMNI_GRAFANA_DASHBOARD_UID:
        return ""
    uuid = str(row.get("deployment_uuid") or "").strip()
    if not uuid or uuid.lower() in ("nan", "none"):
        return ""
    timestamp = pd.to_datetime(row.get("timestamp_utc"), errors="coerce", utc=True)
    duration = pd.to_numeric(row.get("duration_s"), errors="coerce")
    if pd.isna(timestamp) or pd.isna(duration):
        return ""
    start_ms = int(timestamp.timestamp() * 1000) - 600_000
    end_ms = start_ms + int(float(duration) * 1000) + 300_000
    return (
        f"{GRAFANA_BASE_URL}/d/{OMNI_GRAFANA_DASHBOARD_UID}/"
        f"{OMNI_GRAFANA_DASHBOARD_UID}"
        f"?orgId=1&from={start_ms}&to={end_ms}&timezone=browser"
        f"&var-deployment_uuid={uuid}&var-deployment_pod_name=$__all"
        f"&var-rate_interval=1m"
    )


def _blank_nan(frame: pd.DataFrame) -> pd.DataFrame:
    """Render missing numeric cells as blanks instead of 'None'."""
    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(
                lambda value: "" if pd.isna(value) else str(value)
            )
    return display


def _link_column_config(frame: pd.DataFrame):
    config = {}
    if "mlflow_link" in frame.columns:
        config["mlflow_link"] = st.column_config.LinkColumn(
            "MLflow", help="Open this run in MLflow", display_text="View Run 🧪"
        )
    if "grafana_metrics_link" in frame.columns:
        config["grafana_metrics_link"] = st.column_config.LinkColumn(
            "Grafana Metrics",
            help="Open this run in Grafana",
            display_text="View Metrics 📊",
        )
    return config or None


OMNI_METRICS = {
    "Request throughput (req/s)": "request_throughput_rps",
    "Audio throughput (audio-s/s)": "audio_throughput_x",
    "Output token throughput (tok/s)": "output_token_throughput",
    "Total token throughput (tok/s)": "total_token_throughput",
    "Audio RTF mean": "audio_rtf_mean",
    "Audio RTF P95": "audio_rtf_p95",
    "Audio TTFP mean (ms)": "audio_ttfp_ms_mean",
    "Audio TTFP P95 (ms)": "audio_ttfp_ms_p95",
    "Audio underrun mean (s)": "audio_underrun_s_mean",
    "Audio underrun P95 (s)": "audio_underrun_s_p95",
    "TTFT median (ms)": "ttft_ms_median",
    "TPOT median (ms)": "tpot_ms_median",
    "ITL median (ms)": "itl_ms_median",
    "End-to-end median (ms)": "e2el_ms_median",
    "WER": "wer",
    "RTFx": "rtfx",
    "Transcription throughput (utt/s)": "transcription_throughput_utterances_s",
    "Requests sent (N)": "num_prompts",
}


def _available_metrics(frame: pd.DataFrame) -> dict:
    return {
        label: column
        for label, column in OMNI_METRICS.items()
        if column in frame.columns and frame[column].notna().any()
    }


def _resolve_benchmark_mode(available_modes: set, preferred_streaming: bool) -> tuple:
    """Pick streaming/non-streaming from the modes present in the filtered data."""
    has_streaming = "streaming" in available_modes
    has_non_streaming = "non_streaming" in available_modes
    if has_streaming and not has_non_streaming:
        return "streaming", True
    if has_non_streaming and not has_streaming:
        return "non_streaming", False
    if has_streaming and has_non_streaming:
        if preferred_streaming:
            return "streaming", True
        return "non_streaming", False
    return "", bool(preferred_streaming)


COMPARE_STATISTICS = ["Mean", "Median", "P95", "P99"]

COMPARE_METRIC_FAMILIES = {
    "Request throughput": {
        "short": "Req/s",
        "direction": "higher",
        "column": "request_throughput_rps",
    },
    "Audio throughput": {
        "short": "Audio tput",
        "direction": "higher",
        "column": "audio_throughput_x",
    },
    "Output token throughput": {
        "short": "Out tok/s",
        "direction": "higher",
        "column": "output_token_throughput",
    },
    "Total token throughput": {
        "short": "Total tok/s",
        "direction": "higher",
        "column": "total_token_throughput",
    },
    "Audio RTF": {
        "short": "RTF",
        "direction": "lower",
        "columns": {
            "Mean": "audio_rtf_mean",
            "Median": "audio_rtf_median",
            "P95": "audio_rtf_p95",
            "P99": "audio_rtf_p99",
        },
    },
    "Audio TTFP": {
        "short": "TTFP",
        "direction": "lower",
        "columns": {
            "Mean": "audio_ttfp_ms_mean",
            "Median": "audio_ttfp_ms_median",
            "P95": "audio_ttfp_ms_p95",
            "P99": "audio_ttfp_ms_p99",
        },
    },
    "Audio underrun": {
        "short": "Underrun",
        "direction": "lower",
        "columns": {
            "Mean": "audio_underrun_s_mean",
            "Median": "audio_underrun_s_median",
            "P95": "audio_underrun_s_p95",
            "P99": "audio_underrun_s_p99",
        },
    },
    "TTFT": {
        "short": "TTFT",
        "direction": "lower",
        "columns": {
            "Mean": "ttft_ms_mean",
            "Median": "ttft_ms_median",
            "P95": "ttft_ms_p95",
            "P99": "ttft_ms_p99",
        },
    },
    "TPOT": {
        "short": "TPOT",
        "direction": "lower",
        "columns": {
            "Mean": "tpot_ms_mean",
            "Median": "tpot_ms_median",
            "P95": "tpot_ms_p95",
            "P99": "tpot_ms_p99",
        },
    },
    "ITL": {
        "short": "ITL",
        "direction": "lower",
        "columns": {
            "Mean": "itl_ms_mean",
            "Median": "itl_ms_median",
            "P95": "itl_ms_p95",
            "P99": "itl_ms_p99",
        },
    },
    "End-to-end latency": {
        "short": "E2EL",
        "direction": "lower",
        "columns": {
            "Mean": "e2el_ms_mean",
            "Median": "e2el_ms_median",
            "P95": "e2el_ms_p95",
            "P99": "e2el_ms_p99",
        },
    },
    "WER": {"short": "WER", "direction": "lower", "column": "wer"},
    "RTFx": {"short": "RTFx", "direction": "higher", "column": "rtfx"},
    "Transcription throughput": {
        "short": "STT utt/s",
        "direction": "higher",
        "column": "transcription_throughput_utterances_s",
    },
}

COMPARE_SUMMARY_FAMILIES = [
    "Request throughput",
    "Audio throughput",
    "Audio RTF",
    "Audio TTFP",
    "Audio underrun",
    "TTFT",
    "TPOT",
    "End-to-end latency",
    "WER",
    "RTFx",
    "Transcription throughput",
]

COMPARE_KEYS = [
    "model",
    "task_type",
    "dataset",
    "concurrency_label",
    "load_generator",
    "tp",
    "accelerator",
    "response_format",
    "recipe",
    "num_prompts",
    "benchmark_mode",
]
COMPARE_FLAT_THRESHOLD_PCT = 1.0

OMNI_NAV_GROUPS = [
    ("Dashboard", ["🏠 Overview"]),
    ("Performance Analysis", ["📊 Performance Plots", "⚖️ Compare Versions"]),
    ("Tools", ["📋 View Logs", "📄 Filtered Data"]),
]


def _s3_client(region: str):
    """Return an S3 client using the normal AWS credential chain."""
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    if os.environ.get("S3_ANONYMOUS", "").strip().lower() in ("1", "true", "yes"):
        return boto3.client(
            "s3", region_name=region, config=Config(signature_version=UNSIGNED)
        )
    return boto3.client("s3", region_name=region)


def _read_csv_from_s3(bucket: str, key: str, region: str = "us-east-1") -> pd.DataFrame:
    client = _s3_client(region)
    obj = client.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(obj["Body"], low_memory=False)


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip()
        df.loc[df[col].isin(["", "nan", "None", "NaN"]), col] = np.nan

    for col in NUMERIC_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "load_generator" not in df.columns:
        df["load_generator"] = np.nan
    if "benchmark_tool" not in df.columns:
        df["benchmark_tool"] = np.nan
    df["load_generator"] = df["load_generator"].fillna("").astype(str)
    tool = df["benchmark_tool"].fillna("").astype(str).str.lower()
    fallback = tool.where(tool.isin(LOAD_GENERATORS), "offline")
    df["load_generator"] = df["load_generator"].where(
        df["load_generator"] != "", fallback
    )

    for col in (
        "modality",
        "input_modality",
        "output_modality",
        "task_type",
        "model",
        "runtime_version",
        "accelerator",
    ):
        if col not in df.columns:
            df[col] = "unknown"
        df[col] = df[col].fillna("unknown")

    if "recipe" not in df.columns and "profile" in df.columns:
        df["recipe"] = df["profile"]
    for column, default in (
        ("recipe", "default"),
        ("experiment_phase", ""),
        ("runtime_args", ""),
        ("response_format", ""),
        ("image_tag", ""),
        ("tokenizer_override", "false"),
    ):
        if column not in df.columns:
            df[column] = default
        df[column] = df[column].fillna(default)

    if "dataset" not in df.columns:
        df["dataset"] = np.nan
    df["dataset_filter"] = df["dataset"].fillna("(unspecified)").astype(str).str.strip()
    df.loc[
        df["dataset_filter"].isin(["", "nan", "None", "unknown"]),
        "dataset_filter",
    ] = "(unspecified)"

    def _conc_label(value):
        if pd.isna(value):
            return "n/a"
        value = float(value)
        return str(int(value)) if value.is_integer() else str(value)

    df["concurrency_label"] = df["concurrency"].apply(_conc_label)
    df["series"] = (
        df["model"].astype(str)
        + " | "
        + df["runtime_version"].astype(str)
        + " | "
        + df["load_generator"].astype(str)
    )
    df["mlflow_link"] = df.apply(_mlflow_link, axis=1)
    df["grafana_metrics_link"] = df.apply(_grafana_metrics_link, axis=1)
    return df


@st.cache_data(ttl=300)
def load_omni_data(file_path: str) -> Optional[pd.DataFrame]:
    """Load the Omni CSV from S3 when configured, otherwise from file_path."""
    try:
        if S3_BUCKET:
            try:
                df = _read_csv_from_s3(S3_BUCKET, S3_KEY_OMNI, S3_REGION)
                logger.info("Loaded Omni data from s3://%s/%s", S3_BUCKET, S3_KEY_OMNI)
            except Exception as s3_error:
                logger.warning(
                    "S3 load failed (%s); falling back to %s", s3_error, file_path
                )
                df = pd.read_csv(file_path, low_memory=False)
        else:
            df = pd.read_csv(file_path, low_memory=False)
        return _normalise(df)
    except FileNotFoundError:
        st.error(f"Omni data file not found: {file_path}")
        return None
    except Exception as exc:
        st.error(f"Error loading Omni data from {file_path}: {exc}")
        return None


def _values(frame: pd.DataFrame, column: str) -> list:
    if column not in frame.columns:
        return []
    return sorted(
        value
        for value in frame[column].dropna().unique()
        if str(value).strip() not in ("", "unknown", "nan", "None")
    )


def _multiselect(
    label: str, options: list, key: str, param_key: Optional[str] = None
) -> list:
    if not options:
        return []
    if param_key:
        return _persistent_multiselect(label, options, key, param_key)
    return st.multiselect(label, options, default=options, key=key)


def _persistent_multiselect(
    label: str,
    options: list,
    key: str,
    param_key: Optional[str] = None,
    help_text: Optional[str] = None,
) -> list:
    if not options:
        return []
    if param_key:
        _seed_filter_state(key, options, param_key)
    elif key not in st.session_state:
        st.session_state[key] = options
    current = st.session_state.get(key, [])
    valid = [value for value in current if value in options]
    if current and not valid:
        valid = options
    st.session_state[key] = valid
    selected = st.multiselect(label, options, key=key, help=help_text)
    if param_key:
        _persist_filter(param_key, selected, options)
    return selected


def _select_all_models_multiselect(
    label: str, options: list, key: str, param_key: Optional[str] = None
) -> list:
    if not options:
        return []
    select_all_key = f"{key}_select_all"
    if param_key:
        _seed_filter_state(key, options, param_key)
    elif key not in st.session_state:
        st.session_state[key] = options
    current = st.session_state.get(key, [])
    valid = [model for model in current if model in options]
    if current and not valid:
        valid = options
    st.session_state[key] = valid
    if select_all_key not in st.session_state:
        st.session_state[select_all_key] = set(st.session_state[key]) == set(options)
    elif st.session_state.get(select_all_key):
        st.session_state[key] = options

    def _sync_select_all():
        st.session_state[select_all_key] = set(st.session_state.get(key, [])) == set(
            options
        )

    def _apply_select_all():
        if st.session_state.get(select_all_key):
            st.session_state[key] = options

    selected = st.multiselect(
        label,
        options,
        key=key,
        on_change=_sync_select_all,
    )
    if param_key:
        _persist_filter(param_key, selected, options)
    st.checkbox(
        "Select All Models",
        key=select_all_key,
        on_change=_apply_select_all,
    )
    return selected


def _selection_key(prefix: str, *groups) -> str:
    signature = "|".join(
        ",".join(str(value) for value in sorted(group)) for group in groups
    )
    return f"{prefix}_{signature}"


def _main_filters(df: pd.DataFrame) -> pd.DataFrame:
    """RHAIIS-style filter band in the main content."""
    st.subheader("Filter Your Data")
    st.caption(
        "Empty selections mean all. Changing an upstream filter resets "
        "downstream selections so the chart reflects the new scope."
    )

    filter_col1, filter_col2, filter_col3, filter_col4, filter_col5 = st.columns(
        [1.5, 1.8, 1.3, 2.7, 1]
    )

    with filter_col1:
        accelerators = _persistent_multiselect(
            "1️⃣ Select Accelerator(s)",
            _values(df, "accelerator"),
            "omni_accelerator",
            "omni_accels",
        )
    accelerator_sig = _selection_signature(accelerators)
    filtered = df
    if accelerators:
        filtered = filtered[filtered["accelerator"].isin(accelerators)]

    task_values = sorted(
        _values(filtered, "task_type"),
        key=lambda task: (
            TASK_TYPE_ORDER.index(task)
            if task in TASK_TYPE_ORDER
            else len(TASK_TYPE_ORDER),
            str(task),
        ),
    )
    task_options = [(task, _task_label(task)) for task in task_values]
    task_labels = [label for _, label in task_options]
    task_key = "omni_task"
    _cascade_reset(task_key, "omni_tasks", accelerator_sig)
    _seed_filter_state(task_key, task_labels, "omni_tasks")
    current_tasks = st.session_state.get(task_key, [])
    valid_tasks = [label for label in current_tasks if label in task_labels]
    if current_tasks and not valid_tasks:
        valid_tasks = task_labels
    st.session_state[task_key] = valid_tasks
    with filter_col2:
        selected_task_labels = st.multiselect(
            "2️⃣ Select Task(s)",
            task_labels,
            key=task_key,
            help=TASK_HELP,
        )
        _persist_filter("omni_tasks", selected_task_labels, task_labels)
        task_sig = _selection_signature(selected_task_labels)
        selected_tasks = [
            task for task, label in task_options if label in selected_task_labels
        ]
        if selected_tasks:
            filtered = filtered[filtered["task_type"].isin(selected_tasks)]

        dataset_options = _values(filtered, "dataset_filter")
        _cascade_reset(
            "omni_dataset",
            "omni_datasets",
            (accelerator_sig, task_sig),
        )
        datasets = _persistent_multiselect(
            "3️⃣ Select Dataset(s)",
            dataset_options,
            "omni_dataset",
            "omni_datasets",
            help_text=DATASET_HELP,
        )
        if datasets:
            filtered = filtered[filtered["dataset_filter"].isin(datasets)]
    dataset_sig = _selection_signature(datasets)

    with filter_col3:
        _cascade_reset(
            "omni_version",
            "omni_versions",
            (accelerator_sig, task_sig, dataset_sig),
        )
        versions = _persistent_multiselect(
            "4️⃣ Select Version(s)",
            _values(filtered, "runtime_version"),
            "omni_version",
            "omni_versions",
        )
        if versions:
            filtered = filtered[filtered["runtime_version"].isin(versions)]
    version_sig = _selection_signature(versions)

    with filter_col4:
        _cascade_reset(
            "omni_load_generator",
            "omni_loadgens",
            (accelerator_sig, task_sig, dataset_sig, version_sig),
        )
        generators = _persistent_multiselect(
            "5️⃣ Select Load Generator(s)",
            _values(filtered, "load_generator"),
            "omni_load_generator",
            "omni_loadgens",
        )
        if generators:
            filtered = filtered[filtered["load_generator"].isin(generators)]
        loadgen_sig = _selection_signature(generators)
        model_options = _values(filtered, "model")
        _cascade_reset(
            "omni_model",
            "omni_models",
            (accelerator_sig, task_sig, dataset_sig, version_sig, loadgen_sig),
        )
        models = _select_all_models_multiselect(
            "6️⃣ Select Model(s)",
            model_options,
            "omni_model",
            "omni_models",
        )
        if models:
            filtered = filtered[filtered["model"].isin(models)]
    model_sig = _selection_signature(models)

    with filter_col5:
        _cascade_reset(
            "omni_tp",
            "omni_tp_sizes",
            (
                accelerator_sig,
                task_sig,
                dataset_sig,
                version_sig,
                loadgen_sig,
                model_sig,
            ),
        )
        tps = _persistent_multiselect(
            "7️⃣ Select TP Size(s)",
            _values(filtered, "tp"),
            "omni_tp",
            "omni_tp_sizes",
        )
        if tps:
            filtered = filtered[filtered["tp"].isin(tps)]

    if filtered.empty:
        st.warning(
            "No rows match the current filters. Broaden a selection or clear a filter."
        )
    return filtered


def _query_first(key: str) -> Optional[str]:
    value = st.query_params.get(key)
    if isinstance(value, list):
        return value[0] if value else None
    return value


def _url_filter_values(param_key: str) -> Optional[list]:
    raw = _query_first(param_key)
    if not raw:
        return None
    return [value for value in str(raw).split(",") if value]


def _seed_filter_state(key: str, options: list, param_key: str) -> None:
    """Restore a widget selection from the URL on first render/refresh."""
    if key in st.session_state:
        return
    url_values = _url_filter_values(param_key)
    if url_values:
        valid = [value for value in url_values if value in options]
        st.session_state[key] = valid or options
    else:
        st.session_state[key] = options


def _selection_signature(values: list) -> tuple:
    return tuple(sorted(str(value) for value in values))


def _cascade_reset(key: str, param_key: str, upstream_signature: tuple) -> None:
    """Reset a child filter when an upstream selection changes.

    Empty selections still mean "all", so clearing a parent broadens the data.
    Resetting the children makes that broadening visible instead of leaving a
    stale child selection in place.
    """
    state_key = f"{key}__cascade"
    previous = st.session_state.get(state_key)
    if previous is None:
        st.session_state[state_key] = upstream_signature
        return
    if previous == upstream_signature:
        return
    st.session_state[state_key] = upstream_signature
    st.session_state.pop(key, None)
    st.session_state.pop(f"{key}_select_all", None)
    if param_key in st.query_params:
        del st.query_params[param_key]


def _persist_filter(param_key: str, values: list, options: list) -> None:
    """Mirror a selection into the URL; omit the param when everything is selected."""
    selected = [str(value) for value in values]
    option_values = [str(value) for value in options]
    if not selected or set(selected) == set(option_values):
        if param_key in st.query_params:
            del st.query_params[param_key]
        return
    if _url_filter_values(param_key) != selected:
        st.query_params[param_key] = ",".join(selected)


def _render_sidebar_nav() -> str:
    """Render the same grouped navigation shell used by RHAIIS."""
    valid_sections = [
        section for _, sections in OMNI_NAV_GROUPS for section in sections
    ]
    if "omni_active_section" not in st.session_state:
        requested = _query_first("section")
        st.session_state.omni_active_section = (
            requested if requested in valid_sections else "🏠 Overview"
        )
    with st.sidebar:
        for group_name, sections in OMNI_NAV_GROUPS:
            st.markdown(
                f'<p class="nav-group-header">{group_name}</p>', unsafe_allow_html=True
            )
            for section in sections:
                active = section == st.session_state.omni_active_section
                if st.button(
                    section,
                    key=f"omni_nav_{section}",
                    use_container_width=True,
                    type="primary" if active else "secondary",
                ):
                    st.session_state.omni_active_section = section
                    st.query_params["section"] = section
                    st.rerun()
    st.query_params["section"] = st.session_state.omni_active_section
    return st.session_state.omni_active_section


def _log_run_label(row: pd.Series) -> str:
    parts = [
        str(row.get("run_name") or row.get("deployment_uuid") or "run"),
        str(row.get("model") or ""),
        str(row.get("runtime_version") or ""),
    ]
    concurrency = str(row.get("concurrency_label") or "")
    if concurrency and concurrency not in ("nan", "n/a"):
        parts.append(f"c={concurrency}")
    return " | ".join(part for part in parts if part and part != "nan")


def _log_rank(path: str, concurrency: str) -> tuple:
    name = Path(path).name.lower()
    score = 0
    if "full" in name:
        score += 100
    elif "server" in name:
        score += 95
    elif "startup" in name:
        score += 80
    elif "saturation" in name or "bench" in name or re.search(r"_c\d+(?:\D|$)", name):
        score += 60
    if (
        concurrency not in ("", "nan", "n/a")
        and f"saturation_c{concurrency}.log" in name
    ):
        score += 10
    return (-score, name)


@st.cache_data(ttl=300, show_spinner=False)
def _list_mlflow_logs(run_id: str, prefix: str, tracking_uri: str) -> list:
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)

    def _walk(path: str):
        for item in client.list_artifacts(run_id, path):
            if item.is_dir:
                yield from _walk(item.path)
            elif item.path.endswith(".log"):
                yield item.path

    return list(_walk(prefix))


def _mlflow_log_candidates(row: pd.Series) -> tuple:
    run_id = str(row.get("mlflow_run_id") or "").strip()
    if not run_id or run_id.lower() == "nan":
        return [], []
    if not MLFLOW_TRACKING_URI:
        return [], [
            "MLflow is not configured; set MLFLOW_TRACKING_URI to load run artifacts."
        ]
    try:
        paths = _list_mlflow_logs(
            run_id, MLFLOW_LOG_ARTIFACT_PREFIX, MLFLOW_TRACKING_URI
        )
        if not paths and MLFLOW_LOG_ARTIFACT_PREFIX:
            paths = _list_mlflow_logs(run_id, "", MLFLOW_TRACKING_URI)
    except Exception as exc:
        return [], [f"MLflow: {exc}"]
    return [
        {
            "source": "mlflow",
            "identifier": run_id,
            "path": path,
        }
        for path in paths
    ], []


def _local_log_candidates(row: pd.Series) -> tuple:
    if not OMNI_LOG_DIR:
        return [], []
    root = Path(OMNI_LOG_DIR).expanduser()
    if not root.is_dir():
        return [], []
    tokens = []
    for key in ("run_name", "mlflow_run_id", "deployment_uuid"):
        value = str(row.get(key) or "").strip()
        if not value or value.lower() == "nan":
            continue
        tokens.append(value)
        if key == "mlflow_run_id" and len(value) >= 8:
            tokens.append(value[:8])
    tokens = sorted(set(tokens))
    if not tokens:
        return [], []

    def _matches(path: Path) -> bool:
        parts = path.parts
        name = path.name
        for token in tokens:
            if token in parts:
                return True
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])", name):
                return True
        return False

    try:
        matches = [path for path in root.rglob("*.log") if _matches(path)]
    except Exception as exc:
        return [], [f"Local logs: {exc}"]
    return [
        {
            "source": "local",
            "identifier": str(path),
            "path": str(path),
        }
        for path in matches
    ], []


def _s3_log_candidates(row: pd.Series) -> tuple:
    uuid = str(row.get("deployment_uuid") or "").strip()
    if not S3_LOGS_BUCKET or not uuid or uuid.lower() == "nan":
        return [], []
    key = f"{S3_LOGS_PREFIX}{uuid}.log"
    return [
        {
            "source": "s3",
            "identifier": uuid,
            "path": key,
        }
    ], []


def _log_candidates(row: pd.Series) -> tuple:
    candidates = []
    errors = []
    for finder in (_mlflow_log_candidates, _local_log_candidates, _s3_log_candidates):
        found, failure = finder(row)
        candidates.extend(found)
        errors.extend(failure)
    concurrency = str(row.get("concurrency_label") or "")
    candidates.sort(key=lambda item: _log_rank(item["path"], concurrency))
    return candidates, errors


def _fetch_log(
    source: str,
    identifier: str,
    path: str,
    tracking_uri: str = "",
    s3_bucket: str = "",
    s3_region: str = "us-east-1",
) -> str:
    if source == "mlflow":
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=tracking_uri)
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(client.download_artifacts(identifier, path, tmp))
            return local.read_text(encoding="utf-8", errors="replace")

    if source == "local":
        return Path(path).read_text(encoding="utf-8", errors="replace")

    if source == "s3":
        client = _s3_client(s3_region)
        response = client.get_object(Bucket=s3_bucket, Key=path)
        return response["Body"].read().decode("utf-8", errors="replace")

    raise ValueError(f"Unknown log source: {source}")


def _log_deployment_key(row: pd.Series) -> str:
    """Group concurrency children under one deployment/configuration."""
    uuid = str(row.get("deployment_uuid") or "").strip()
    if uuid and uuid.lower() not in ("nan", "none"):
        return "uuid:" + uuid
    return "config:" + "|".join(
        str(row.get(key) or "").strip()
        for key in ("model", "runtime_version", "recipe", "task_type", "dataset")
    )


def _log_deployment_label(row: pd.Series) -> str:
    model = str(row.get("model") or "?").split("/")[-1]
    parts = [
        model,
        str(row.get("runtime_version") or "").strip(),
        str(row.get("recipe") or "").strip(),
        _task_label(row.get("task_type")),
        str(row.get("dataset") or "").strip(),
    ]
    return " | ".join(part for part in parts if part and part not in ("nan", "unknown"))


def _prefer_log_candidates(
    candidates: list, preferred_names: list, fallback: bool = True
) -> list:
    """Prefer an exact artifact filename, then a delimited stem match."""
    for name in preferred_names:
        exact = [c for c in candidates if Path(c["path"]).name == name]
        if exact:
            return exact
    for name in preferred_names:
        stem = Path(name).stem
        pattern = re.compile(rf"(?:^|[_.-]){re.escape(stem)}(?:[_.-]|$)")
        loose = [c for c in candidates if pattern.search(Path(c["path"]).name)]
        if loose:
            return loose
    return candidates if fallback else []


def _group_has_mlflow(group: pd.DataFrame) -> bool:
    if "mlflow_run_id" not in group.columns:
        return False
    return group["mlflow_run_id"].fillna("").astype(str).str.strip().ne("").any()


def _group_is_matrix(group: pd.DataFrame) -> bool:
    if "experiment_phase" not in group.columns:
        return False
    return (
        group["experiment_phase"].fillna("").astype(str).str.strip().eq("matrix").any()
    )


def _view_logs(df: pd.DataFrame):
    st.subheader("📋 View Logs")

    if not MLFLOW_TRACKING_URI:
        st.caption(
            "MLflow is not configured; set MLFLOW_TRACKING_URI to load run artifacts."
        )

    if "run_name" not in df.columns:
        st.info("No run_name column is available in the data.")
        return

    logs_df = df.dropna(subset=["run_name"]).copy()
    if logs_df.empty:
        st.info("No runs with a run name are available in the current filters.")
        return

    logs_df["_concurrency"] = pd.to_numeric(logs_df["concurrency"], errors="coerce")
    logs_df["_deployment_key"] = logs_df.apply(_log_deployment_key, axis=1)

    grouped = []
    for key, group in logs_df.groupby("_deployment_key", sort=False):
        group = group.sort_values("_concurrency")
        grouped.append(
            {
                "key": key,
                "label": _log_deployment_label(group.iloc[0]),
                "group": group,
            }
        )
    label_counts = {}
    for item in grouped:
        label_counts[item["label"]] = label_counts.get(item["label"], 0) + 1
    for item in grouped:
        if label_counts[item["label"]] > 1:
            first = item["group"].iloc[0]
            uuid = str(first.get("deployment_uuid") or "").strip()
            suffix = (
                uuid[:8]
                if uuid and uuid.lower() not in ("nan", "none")
                else str(first.get("run_name") or "")[:24]
            )
            item["label"] = f"{item['label']} | {suffix}"
    grouped.sort(
        key=lambda item: (
            0
            if _group_has_mlflow(item["group"]) and _group_is_matrix(item["group"])
            else 1,
            0 if "qwen" in str(item["group"].iloc[0].get("model") or "").lower() else 1,
            item["label"],
        )
    )

    options = [item["key"] for item in grouped]
    labels = {item["key"]: item["label"] for item in grouped}
    if st.session_state.get("omni_log_deployment") not in options:
        st.session_state["omni_log_deployment"] = options[0]
    selected_key = st.selectbox(
        "Select a deployment:",
        options,
        format_func=lambda key: labels[key],
        key="omni_log_deployment",
        help="One entry per deployment/configuration. Server and bench logs are selected below.",
    )
    item = next(item for item in grouped if item["key"] == selected_key)
    group = item["group"]
    label = item["label"]

    concurrency_values = sorted(
        {
            int(value)
            for value in group["_concurrency"].dropna()
            if float(value).is_integer()
        }
    )
    source_options = ["Server log (vLLM)"] + [
        f"Bench log — c{value}" for value in concurrency_values
    ]
    if st.session_state.get("omni_log_source") not in source_options:
        st.session_state["omni_log_source"] = source_options[0]
    source = st.radio(
        "Log source:",
        source_options,
        horizontal=True,
        key="omni_log_source",
        help="The vLLM server log is per deployment; bench logs are per concurrency.",
    )

    errors = []
    candidates = []
    if source == "Server log (vLLM)":
        rows_to_try = []
        c1 = group[group["_concurrency"] == 1]
        if not c1.empty:
            rows_to_try.append(c1.iloc[0])
        for _, candidate_row in group.iterrows():
            if c1.empty or candidate_row["run_name"] != c1.iloc[0]["run_name"]:
                rows_to_try.append(candidate_row)
        for candidate_row in rows_to_try:
            row_candidates, row_errors = _log_candidates(candidate_row)
            matches = [
                candidate
                for candidate in row_candidates
                if Path(candidate["path"]).name == "server.log"
            ]
            if matches:
                candidates = matches
                errors = row_errors
                break
            if row_candidates and not candidates:
                candidates = row_candidates
                errors = row_errors
        candidates = _prefer_log_candidates(candidates, ["server.log"])
        if candidates and not any(
            Path(candidate["path"]).name == "server.log" for candidate in candidates
        ):
            st.caption(
                "Server log not found for this deployment; showing the available log instead."
            )
    else:
        concurrency_by_source = {
            f"Bench log — c{value}": value for value in concurrency_values
        }
        concurrency = concurrency_by_source[source]
        target_rows = group[group["_concurrency"] == concurrency]
        if target_rows.empty:
            st.warning(f"No run found for concurrency {concurrency}.")
            return
        row = target_rows.iloc[0]
        candidates, errors = _log_candidates(row)
        candidates = _prefer_log_candidates(
            candidates,
            [f"cell_c{concurrency}.log", f"saturation_c{concurrency}.log"],
            fallback=False,
        )
        if not candidates:
            st.warning(f"No bench log found for c{concurrency}.")
            return

    if not candidates:
        st.warning("Log not available for this deployment.")
        if errors:
            st.caption(errors[0])
        return

    result_key = f"{selected_key}|{source}"
    safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", result_key)[:100]
    if st.button("🔍 Fetch Log", type="primary", key=f"omni_fetch_log_{safe_key}"):
        result = {"run": result_key, "content": None, "error": None}
        for candidate in candidates:
            try:
                result["content"] = _fetch_log(
                    candidate["source"],
                    candidate["identifier"],
                    candidate["path"],
                    MLFLOW_TRACKING_URI,
                    S3_LOGS_BUCKET,
                    S3_REGION,
                )
                result["error"] = None
                break
            except Exception as exc:
                result["error"] = str(exc)
        st.session_state["omni_log_result"] = result

    cached = st.session_state.get("omni_log_result")
    if not cached or cached.get("run") != result_key:
        return

    if cached.get("error"):
        st.warning(f"Log not available for this deployment: {cached['error']}")
        return

    content = cached.get("content") or ""
    st.success(f"Log loaded for {label} — {source}")
    display_content = content
    if len(content) > MAX_LOG_DISPLAY_CHARS:
        display_content = content[-MAX_LOG_DISPLAY_CHARS:]
        st.caption(
            f"Showing the last {MAX_LOG_DISPLAY_CHARS // 1_000_000} MB of "
            f"{len(content) / 1_000_000:.1f} MB. Download the full log below."
        )
    st.text_area(
        "Log output",
        value=display_content,
        height=600,
        disabled=True,
        key=f"omni_log_full_{safe_key}",
    )
    st.download_button(
        "⬇️ Download Full Log",
        data=content,
        file_name=f"{safe_key}.log",
        mime="text/plain",
        key=f"omni_download_log_{safe_key}",
    )


def _overview(df: pd.DataFrame):
    rows, models = len(df), df["model"].nunique()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Benchmark rows", rows)
    col2.metric("Models", models)
    best_rps = df["request_throughput_rps"].max()
    col3.metric(
        "Best request throughput",
        f"{best_rps:.2f} req/s" if pd.notna(best_rps) else "n/a",
    )
    best_audio = df["audio_throughput_x"].max()
    col4.metric(
        "Best audio throughput", f"{best_audio:.2f}x" if pd.notna(best_audio) else "n/a"
    )
    st.subheader("Coverage")
    coverage = (
        df.groupby(["modality", "task_type", "load_generator"], dropna=False)
        .agg(rows=("model", "size"), models=("model", "nunique"))
        .reset_index()
        .sort_values(["modality", "task_type"])
    )
    st.dataframe(coverage, use_container_width=True, hide_index=True)


def _performance_plots(df: pd.DataFrame):
    st.subheader("📊 Performance Plots")
    st.markdown(
        "💡 **Tip:** Click on the full screen view (⛶) of the graph to get a detailed view."
    )

    mode_values = set()
    if "benchmark_mode" in df.columns:
        mode_values = {
            str(value).strip().lower()
            for value in df["benchmark_mode"].dropna().unique()
            if str(value).strip()
        }
    mode_key = "omni_perf_streaming"
    pref_key = "omni_perf_streaming_pref"
    if pref_key not in st.session_state:
        preferred_streaming = True
        streaming_param = _query_first("omni_streaming")
        if streaming_param in ("0", "false", "off"):
            preferred_streaming = False
        elif streaming_param in ("1", "true", "on"):
            preferred_streaming = True
        st.session_state[pref_key] = preferred_streaming
        st.session_state[mode_key] = preferred_streaming
    preferred_streaming = st.session_state.get(pref_key, True)
    selected_mode, toggle_default = _resolve_benchmark_mode(
        mode_values, preferred_streaming
    )
    st.session_state[mode_key] = (
        toggle_default if selected_mode else preferred_streaming
    )

    x_label = "Concurrency"
    x_axis = "concurrency"
    metrics = _available_metrics(df)
    if not metrics:
        st.warning("No metrics with data are available for the current filters.")
        return
    format_values = set()
    if "response_format" in df.columns:
        format_values = {
            str(value).strip().lower()
            for value in df["response_format"].dropna().unique()
            if str(value).strip()
        }
    format_options = ["all"] + [
        value
        for value in ("wav", "pcm", "mp3", "flac", "opus")
        if value in format_values
    ]
    format_key = "omni_perf_response_format"
    format_param = _query_first("omni_response_format")
    preferred_format = st.session_state.get(format_key, format_param or "all")
    if preferred_format not in format_options:
        preferred_format = "all" if "all" in format_options else format_options[0]
    col1, col2, col3, col4, col5 = st.columns([1.5, 0.9, 0.8, 1.0, 1.0])
    with col1:
        y_label = st.selectbox("Select Y-Axis", list(metrics), key="omni_perf_y_axis")

    def _remember_streaming_preference():
        if "streaming" in mode_values and "non_streaming" in mode_values:
            st.session_state[pref_key] = st.session_state.get(
                mode_key, preferred_streaming
            )

    with col3:
        streaming_on = st.toggle(
            "Streaming",
            key=mode_key,
            on_change=_remember_streaming_preference,
            help="Show streaming results (on) or non-streaming results (off).",
        )
    with col4:
        response_format = st.selectbox(
            "Response format",
            format_options,
            index=format_options.index(preferred_format),
            format_func=lambda value: "All" if value == "all" else value.upper(),
            key=format_key,
            help=(
                "WAV and PCM are only comparable at the same model/version, N, "
                "concurrency, streaming mode, and 24 kHz sample rate. WAV is PCM "
                "plus a header; format handling can add overhead."
            ),
        )
    with col5:
        include_legacy = st.toggle(
            "Include 3.5 legacy (N=100)",
            value=False,
            key="omni_perf_include_legacy",
            help="3.5 legacy runs used N=100; the 3.6 matrix uses N=1000.",
        )
    if response_format != "all":
        if _query_first("omni_response_format") != response_format:
            st.query_params["omni_response_format"] = response_format
    elif "omni_response_format" in st.query_params:
        del st.query_params["omni_response_format"]
    if "streaming" in mode_values and "non_streaming" in mode_values:
        desired_param = "1" if streaming_on else "0"
        if _query_first("omni_streaming") != desired_param:
            st.query_params["omni_streaming"] = desired_param
    elif "omni_streaming" in st.query_params:
        del st.query_params["omni_streaming"]
    y_axis = metrics[y_label]

    sub = df.dropna(subset=[x_axis, y_axis]).copy()
    if not include_legacy and "experiment_phase" in sub.columns:
        sub = sub[sub["experiment_phase"] != "legacy"].copy()
    if "experiment_phase" in sub.columns:
        # CI smoke runs are one-off c1 validation points, not comparison data.
        sub = sub[sub["experiment_phase"] != "ci"].copy()
    if mode_values:
        active_mode = "streaming" if streaming_on else "non_streaming"
        if active_mode not in mode_values:
            active_mode, _ = _resolve_benchmark_mode(mode_values, streaming_on)
        if active_mode:
            sub = sub[
                sub["benchmark_mode"].astype(str).str.lower() == active_mode
            ].copy()
    if response_format != "all" and "response_format" in sub.columns:
        sub = sub[
            sub["response_format"].astype(str).str.lower() == response_format
        ].copy()
    if x_axis == "concurrency":
        sub["concurrency"] = pd.to_numeric(sub["concurrency"], errors="coerce")
        sub = sub.dropna(subset=["concurrency"])
        concurrency_values = sorted(
            {float(value) for value in sub["concurrency"].dropna()}
        )
        if concurrency_values:
            with col2:
                if (
                    "omni_perf_max_concurrency" in st.session_state
                    and st.session_state["omni_perf_max_concurrency"]
                    not in concurrency_values
                ):
                    st.session_state.pop("omni_perf_max_concurrency")
                max_conc = st.selectbox(
                    "Show concurrency up to",
                    concurrency_values,
                    index=len(concurrency_values) - 1,
                    key="omni_perf_max_concurrency",
                    format_func=lambda value: (
                        str(int(value)) if float(value).is_integer() else str(value)
                    ),
                )
            sub = sub[sub["concurrency"] <= max_conc]

    st.caption(
        "N = measured requests per benchmark point (warmups and the 500-request "
        "burn-in excluded). 3.5 legacy: N=100; 3.6 Athena matrix: N=1000; "
        "3.6 base: N=10 (CI) and N=100/128/256 (saturation). "
        "Hover a point for its N, or select 'Requests sent (N)' as the Y-axis."
    )
    if "wav" in format_values and "pcm" in format_values:
        st.caption(
            "Comparing WAV vs PCM: match model/version, N, concurrency, streaming "
            "mode, and 24 kHz sample rate. WAV is PCM plus a header, but format "
            "handling can add overhead; report RTF and audio throughput alongside req/s."
        )

    if sub.empty:
        st.info(f"No data available for '{y_label}' with these filters.")
        return

    if "underrun" in str(y_axis).lower() and "model" in sub.columns:
        models_in_view = sub["model"].dropna().astype(str).str.lower()
        if models_in_view.str.contains("omnivoice").any():
            st.warning(
                "**OmniVoice underrun is 0 by construction — not a streaming win.** "
                "OmniVoice is a single-stage diffusion model that emits the whole "
                "waveform in one audio chunk. Underrun measures gaps between "
                "streamed chunks, so a single-chunk response can never register a "
                "deficit, even when RTF > 1. This is expected behavior, not "
                "missing or incorrect data. For OmniVoice, read TTFP ≈ E2EL (no "
                "incremental audio) instead; underrun is meaningful only for "
                "incrementally streaming two-stage models like Qwen3-TTS."
            )

    # One trace per deployment. Configurations share a color; a non-default
    # profile is dashed, and repeated deployments are dotted/dash-dot with
    # CI repeats faded, matching the RHAIIS duplicate-run treatment.
    sub["model_short"] = sub["model"].astype(str).str.split("/").str[-1]
    sub["version"] = sub["runtime_version"]
    sub["TP"] = pd.to_numeric(sub["tp"], errors="coerce")
    sub["uuid"] = sub["deployment_uuid"].fillna("").astype(str).str.strip()
    sub["run_identifier"] = (
        sub["accelerator"].fillna("?").astype(str)
        + " | "
        + sub["model_short"]
        + " | "
        + sub["recipe"].fillna("?").astype(str)
        + " | "
        + sub["runtime_version"].fillna("?").astype(str)
        + " | "
        + sub["task_type"].fillna("?").astype(str)
        + " | "
        + sub["dataset"].fillna("?").astype(str)
        + " | "
        + sub["response_format"].fillna("").astype(str).str.lower()
    )
    sub["runtime_args"] = sub["runtime_args"].fillna("").astype(str)
    sub["task_label"] = sub["task_type"].map(_task_label)
    sub["deployment_uuid_hover"] = sub["deployment_uuid"].fillna("").astype(str)
    sub["runtime_args_hover"] = sub["runtime_args"].str.replace(
        "; ", "<br>", regex=False
    )
    sub["response_format_label"] = (
        sub["response_format"].fillna("").astype(str).str.upper()
    )
    sub = add_trace_metadata(
        sub,
        series_column="run_identifier",
        legend_options={
            "include_accelerator": True,
            "include_model": True,
            "include_profile": True,
            "include_label": False,
            "include_tp": True,
            "include_dp": False,
        },
    )
    is_non_default_recipe = (
        sub["recipe"].fillna("").astype(str).str.lower().ne("default")
    )
    sub.loc[is_non_default_recipe & sub["line_style"].eq("solid"), "line_style"] = (
        "dash"
    )
    sub.loc[is_non_default_recipe & sub["line_style"].eq("dot"), "line_style"] = (
        "dashdot"
    )
    repeated = sub["line_style"].isin(["dot", "dashdot"]) & sub["uuid"].ne("")
    sub.loc[repeated, "line_opacity"] = 1.0
    sub["legend_label"] = sub.apply(_omni_legend_label, axis=1)

    default_color_map = deterministic_color_map(sub["run_identifier"])
    default_shape_map = dict.fromkeys(sorted(sub["run_identifier"].unique()), "circle")
    custom_colors = dict(st.session_state.get("omni_perf_custom_colors", {}))
    custom_shapes = {
        key: value
        for key, value in st.session_state.get("omni_perf_custom_shapes", {}).items()
        if value in MARKER_SYMBOLS
    }
    customizable_series = sorted(sub["run_identifier"].unique())

    fig = px.line(
        sub.sort_values([x_axis, "trace_label"]),
        x=x_axis,
        y=y_axis,
        color="trace_label",
        markers=True,
        title=f"<b>{y_label} vs {x_label}</b>",
        labels={x_axis: x_label, y_axis: y_label, "trace_label": "Run"},
        custom_data=PLOT_CUSTOM_DATA,
        template="plotly_white_light",
        category_orders={"trace_label": sub["trace_label"].unique().tolist()},
    )
    for trace in fig.data:
        trace_rows = sub[sub["trace_label"] == trace.name]
        if trace_rows.empty:
            continue
        first = trace_rows.iloc[0]
        color = custom_colors.get(
            first["run_identifier"], default_color_map[first["run_identifier"]]
        )
        trace.meta = first["trace_label"]
        trace.name = first["legend_label"]
        trace.line.color = color
        trace.line.dash = first["line_style"]
        trace.line.width = 2
        trace.marker.size = 10
        trace.marker.symbol = custom_shapes.get(
            first["run_identifier"], default_shape_map[first["run_identifier"]]
        )
        trace.marker.color = color
        trace.marker.line = {"width": 1, "color": "white"}
        trace.opacity = float(first["line_opacity"])
        trace.legendgroup = first["run_identifier"]
        format_line = (
            "Format: %{customdata[9]}<br>" if first.get("response_format") else ""
        )
        uuid_line = (
            "UUID: %{customdata[7]}<br>" if first.get("deployment_uuid_hover") else ""
        )
        runtime_line = (
            "Runtime args:<br>%{customdata[8]}<br>" if first.get("runtime_args") else ""
        )
        trace.hovertemplate = (
            f"{x_label}: %{{x}}<br>"
            f"{y_label}: %{{y}}<br>"
            "Accelerator: %{customdata[0]}<br>"
            "Model: %{customdata[1]}<br>"
            "Version: %{customdata[2]}<br>"
            "Task: %{customdata[3]}<br>"
            "Dataset: %{customdata[4]}<br>"
            "Requests: %{customdata[6]}<br>"
            + format_line
            + uuid_line
            + runtime_line
            + "<extra></extra>"
        )
    fig.update_layout(
        hovermode="closest",
        hoverdistance=60,
        legend_title_text=(
            "Run Details (Accelerator | Model | Version | Task | Dataset | TP)"
        ),
        legend={"font": {"size": 12}, "itemwidth": 42},
        height=560,
        margin={"l": 80, "r": 320, "t": 110, "b": 60},
        title={
            "font": {"size": 18},
            "x": 0.02,
            "xanchor": "left",
            "y": 0.94,
            "yanchor": "top",
        },
    )
    concurrency_ticks = sorted(
        {
            int(value)
            for value in sub["concurrency"].dropna().unique()
            if float(value).is_integer()
        }
    )
    if concurrency_ticks:
        fig.update_xaxes(
            type="log",
            tickmode="array",
            tickvals=concurrency_ticks,
            ticktext=[str(value) for value in concurrency_ticks],
            title_text="Concurrency (log scale)",
        )

    def _merge_plot_selection():
        points = st.session_state["omni_perf_chart"]["selection"]["points"]
        merged = set(st.session_state.get("omni_perf_lines", []))
        for point in points or []:
            curve = (
                point.get("curve_number", point.get("curveNumber"))
                if isinstance(point, dict)
                else None
            )
            if curve is not None and 0 <= curve < len(fig.data):
                merged.add(fig.data[curve].meta or fig.data[curve].name)
        st.session_state["omni_perf_lines"] = sorted(merged)

    def _clear_comparison():
        st.session_state["omni_perf_lines"] = []

    st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None,
        key="omni_perf_chart",
        on_select=_merge_plot_selection,
        selection_mode=("points", "box", "lasso"),
    )
    st.caption(
        "Click points, or box/lasso-select an area, to add lines to the comparison. "
        "Dashed = non-default configuration; dotted/dash-dot = repeated deployment; "
        "faded dots = exact repeats. You can also choose lines below."
    )

    trace_labels = (
        sub.drop_duplicates("trace_label")
        .set_index("trace_label")["legend_label"]
        .to_dict()
    )
    series_options = sorted(sub["trace_label"].unique())
    if "omni_perf_lines" in st.session_state:
        st.session_state["omni_perf_lines"] = [
            line
            for line in st.session_state["omni_perf_lines"]
            if line in series_options
        ]
    selected_lines = st.multiselect(
        "Plot lines to compare",
        series_options,
        key="omni_perf_lines",
        format_func=lambda key: trace_labels.get(key, key),
    )

    st.subheader("📄 Filtered Data for Plot Lines")
    st.caption("The table shows the source rows for the selected plot lines.")
    if selected_lines:
        selected_view = _blank_nan(
            _display_frame(sub[sub["trace_label"].isin(selected_lines)])
        )
        st.dataframe(
            selected_view,
            use_container_width=True,
            hide_index=True,
            column_config=_link_column_config(selected_view),
        )
        if st.button(
            "Clear comparison", key="omni_perf_clear", on_click=_clear_comparison
        ):
            pass
    else:
        st.caption("No plot lines selected.")

    if customizable_series:
        with st.expander("🎨 Customize", expanded=False):
            st.caption(
                "Choose a color and marker shape for a configuration. Repeated "
                "deployments keep dotted (or dash-dot) lines."
            )
            series_labels = {
                key: sub.loc[sub["run_identifier"] == key, "legend_label"]
                .iloc[0]
                .split(" | run ", 1)[0]
                for key in customizable_series
            }
            selected_series = st.selectbox(
                "Configuration",
                customizable_series,
                format_func=lambda key: series_labels[key],
                key="omni_perf_customize_series",
            )
            color_key = (
                "omni_perf_color_"
                + hashlib.sha1(
                    selected_series.encode(), usedforsecurity=False
                ).hexdigest()[:10]
            )
            shape_key = (
                "omni_perf_shape_"
                + hashlib.sha1(
                    selected_series.encode(), usedforsecurity=False
                ).hexdigest()[:10]
            )

            def _save_custom_color(series=selected_series, key=color_key):
                updated = dict(st.session_state.get("omni_perf_custom_colors", {}))
                updated[series] = st.session_state[key]
                st.session_state["omni_perf_custom_colors"] = updated

            def _save_custom_shape(series=selected_series, key=shape_key):
                updated = dict(st.session_state.get("omni_perf_custom_shapes", {}))
                updated[series] = st.session_state[key]
                st.session_state["omni_perf_custom_shapes"] = updated

            st.color_picker(
                "Line color",
                custom_colors.get(selected_series, default_color_map[selected_series]),
                key=color_key,
                on_change=_save_custom_color,
            )
            current_shape = custom_shapes.get(selected_series, "circle")
            st.selectbox(
                "Marker shape",
                MARKER_SYMBOLS,
                index=(
                    MARKER_SYMBOLS.index(current_shape)
                    if current_shape in MARKER_SYMBOLS
                    else 0
                ),
                key=shape_key,
                on_change=_save_custom_shape,
            )


def _concurrency_sort(value: str) -> tuple:
    try:
        return (0, float(value))
    except (TypeError, ValueError):
        return (1, str(value))


def _natural_key(value: str) -> list:
    return [
        (0, int(part)) if part.isdigit() else (1, part.lower())
        for part in re.split(r"(\d+)", str(value))
    ]


def _version_order(df: pd.DataFrame) -> list:
    versions = _values(df, "runtime_version")
    if "timestamp_utc" in df.columns and versions:
        timestamps = pd.to_datetime(df["timestamp_utc"], errors="coerce", utc=True)
        if timestamps.notna().any():
            latest = (
                df.assign(_ts=timestamps)
                .dropna(subset=["_ts"])
                .groupby("runtime_version")["_ts"]
                .max()
                .sort_values(kind="stable")
            )
            ordered = [version for version in latest.index if version in versions]
            ordered.extend(version for version in versions if version not in ordered)
            return ordered
    return sorted(versions, key=_natural_key)


def _common_prefix_length(left: str, right: str) -> int:
    length = 0
    for left_char, right_char in zip(str(left), str(right)):
        if left_char != right_char:
            break
        length += 1
    return length


def _compare_defaults(versions: list) -> tuple:
    candidate = versions[-1]
    baseline = max(
        versions[:-1],
        key=lambda version: (
            _common_prefix_length(version, candidate),
            versions.index(version),
        ),
    )
    return baseline, candidate


def _comparison_keys(base_df: pd.DataFrame, comparison_df: pd.DataFrame) -> list:
    """Return workload keys that can safely distinguish version comparisons.

    A key is included when either side has populated values. If both sides are
    entirely blank, the key carries no signal and is skipped. Rows missing an
    included key are excluded from the comparison rather than matched to a
    known workload.
    """
    keys = []
    for key in COMPARE_KEYS:
        if key not in base_df.columns or key not in comparison_df.columns:
            continue

        def _has_values(frame: pd.DataFrame, key: str = key) -> bool:
            values = frame[key].dropna().astype(str).str.strip().str.lower()
            return bool(values[~values.isin(["", "nan", "none", "n/a"])].any())

        if _has_values(base_df) or _has_values(comparison_df):
            keys.append(key)
    return keys


def _comparison_table(
    base_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    metric: str,
    direction: str,
) -> pd.DataFrame:
    if "task_type" not in base_df.columns or "task_type" not in comparison_df.columns:
        return _comparison_table_for_task(
            base_df,
            comparison_df,
            metric,
            direction,
            _comparison_keys(base_df, comparison_df),
        )

    tasks = sorted(
        set(base_df["task_type"].dropna()) | set(comparison_df["task_type"].dropna())
    )
    frames = []
    for task in tasks:
        task_base = base_df[base_df["task_type"] == task]
        task_comparison = comparison_df[comparison_df["task_type"] == task]
        if task_base.empty or task_comparison.empty:
            continue
        detail = _comparison_table_for_task(
            task_base,
            task_comparison,
            metric,
            direction,
            _comparison_keys(task_base, task_comparison),
        )
        if not detail.empty:
            frames.append(detail)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _comparison_table_for_task(
    base_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    metric: str,
    direction: str,
    keys: list,
) -> pd.DataFrame:
    base = base_df.dropna(subset=[metric]).copy()
    comparison = comparison_df.dropna(subset=[metric]).copy()
    if base.empty or comparison.empty:
        return pd.DataFrame()

    def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
        prepared = frame[keys + [metric]].copy()
        for key in keys:
            prepared[key] = _normalize_key(prepared[key])
        if keys:
            prepared = prepared[~prepared[keys].eq("n/a").any(axis=1)]
        if prepared.empty:
            return prepared
        prepared["_key"] = prepared[keys].astype(str).agg(" | ".join, axis=1)
        return prepared

    def _normalize_key(series: pd.Series) -> pd.Series:
        def _one(value) -> str:
            try:
                if pd.isna(value):
                    return "n/a"
            except (TypeError, ValueError):
                pass
            text = str(value).strip()
            if text.lower() in ("", "nan", "none", "n/a", "<na>"):
                return "n/a"
            try:
                numeric = float(text)
            except (TypeError, ValueError):
                return text
            return str(int(numeric)) if numeric.is_integer() else text

        return series.map(_one)

    base_prepared = _prepare(base)
    comparison_prepared = _prepare(comparison)
    if base_prepared.empty or comparison_prepared.empty:
        return pd.DataFrame()
    aggregations = {metric: "mean", **dict.fromkeys(keys, "first")}
    base_grouped = base_prepared.groupby("_key", as_index=False).agg(aggregations)
    comparison_grouped = comparison_prepared.groupby("_key", as_index=False).agg(
        aggregations
    )
    merged = base_grouped.merge(
        comparison_grouped, on="_key", suffixes=("_baseline", "_comparison")
    )
    merged["baseline"] = merged.pop(f"{metric}_baseline")
    merged["comparison"] = merged.pop(f"{metric}_comparison")
    for key in keys:
        merged[key] = merged.pop(f"{key}_baseline")
        comparison_column = f"{key}_comparison"
        if comparison_column in merged.columns:
            merged.pop(comparison_column)
    merged = merged.dropna(subset=["baseline", "comparison"])

    denominator = merged["baseline"].abs()
    merged["delta_pct"] = np.where(
        denominator > 0,
        (merged["comparison"] - merged["baseline"]) / denominator * 100,
        np.nan,
    )

    def _verdict(delta):
        if pd.isna(delta):
            return "n/a"
        if abs(delta) < COMPARE_FLAT_THRESHOLD_PCT:
            return "Flat"
        if direction == "higher":
            return "Better" if delta > 0 else "Worse"
        return "Better" if delta < 0 else "Worse"

    merged["verdict"] = merged["delta_pct"].apply(_verdict)
    concurrency_label = (
        merged["concurrency_label"].astype(str)
        if "concurrency_label" in merged.columns
        else pd.Series("n/a", index=merged.index)
    )
    merged["label"] = (
        merged["model"].astype(str).str.split("/").str[-1]
        + " | "
        + merged["task_type"].astype(str)
        + " | c="
        + concurrency_label
    )
    if "load_generator" in merged.columns and merged["load_generator"].nunique() > 1:
        merged["label"] += " | " + merged["load_generator"].astype(str)
    if "concurrency_label" in merged.columns:
        merged["_concurrency_sort"] = pd.to_numeric(
            merged["concurrency_label"], errors="coerce"
        ).fillna(9999)
    else:
        merged["_concurrency_sort"] = 9999
    sort_columns = ["model", "task_type", "_concurrency_sort"]
    if "load_generator" in merged.columns:
        sort_columns.append("load_generator")
    merged = merged.sort_values(sort_columns).drop(columns=["_concurrency_sort"])
    return merged


def _family_statistics(
    family: str, base_df: pd.DataFrame, comparison_df: pd.DataFrame
) -> list:
    config = COMPARE_METRIC_FAMILIES[family]
    if "columns" not in config:
        return []
    return [
        statistic
        for statistic in COMPARE_STATISTICS
        if (
            config["columns"].get(statistic)
            and base_df[config["columns"][statistic]].notna().any()
            and comparison_df[config["columns"][statistic]].notna().any()
        )
    ]


def _summary_statistics(base_df: pd.DataFrame, comparison_df: pd.DataFrame) -> list:
    statistics = []
    for statistic in COMPARE_STATISTICS:
        for family in COMPARE_SUMMARY_FAMILIES:
            config = COMPARE_METRIC_FAMILIES[family]
            if "columns" not in config:
                continue
            column = config["columns"].get(statistic)
            if (
                column
                and base_df[column].notna().any()
                and comparison_df[column].notna().any()
            ):
                statistics.append(statistic)
                break
    return statistics


def _default_compare_statistic(
    base_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    statistics: list,
) -> Optional[str]:
    if not statistics:
        return None
    tasks = set(base_df["task_type"].dropna().astype(str))
    if tasks & {"voice_clone", "default_voice", "voice_design"}:
        family = "Audio RTF"
    elif tasks and tasks <= {"text_to_text"}:
        family = "TTFT"
    else:
        family = None
    if family:
        available = _family_statistics(family, base_df, comparison_df)
        if "P95" in available:
            return "P95"
        if "Mean" in available:
            return "Mean"
        if available:
            return available[0]
    if "P95" in statistics:
        return "P95"
    if "Mean" in statistics:
        return "Mean"
    return statistics[0]


def _aggregate_delta(detail: pd.DataFrame) -> float:
    deltas = detail["delta_pct"].dropna() / 100.0
    if deltas.empty:
        return np.nan
    factors = 1 + deltas
    if (factors > 0).all():
        return (float(np.prod(factors)) ** (1 / len(factors)) - 1) * 100
    return float(deltas.mean() * 100)


def _model_comparison_summary(
    base_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    statistic: Optional[str],
) -> pd.DataFrame:
    core_group_keys = [
        "model",
        "task_type",
        "load_generator",
        "tp",
        "accelerator",
        "recipe",
    ]
    metric_columns = []
    for family in COMPARE_SUMMARY_FAMILIES:
        config = COMPARE_METRIC_FAMILIES[family]
        if "columns" in config:
            column = config["columns"].get(statistic)
            if (
                not column
                or not base_df[column].notna().any()
                or not comparison_df[column].notna().any()
            ):
                continue
            header = f"{config['short']} {statistic}"
        else:
            column = config["column"]
            if (
                not base_df[column].notna().any()
                or not comparison_df[column].notna().any()
            ):
                continue
            header = config["short"]
        metric_columns.append((header, column, config["direction"]))
    if not metric_columns:
        return pd.DataFrame()

    groups = {}
    cells = {}
    for header, column, direction in metric_columns:
        detail = _comparison_table(base_df, comparison_df, column, direction)
        if detail.empty:
            continue
        group_keys = [key for key in core_group_keys if key in detail.columns]
        detail["_group"] = (
            detail[group_keys].agg(" | ".join, axis=1) if group_keys else "all"
        )
        for group, subset in detail.groupby("_group", sort=False):
            if group not in groups:
                meta = subset.iloc[0]
                groups[group] = {key: meta[key] for key in group_keys}
            delta = _aggregate_delta(subset)
            if pd.isna(delta):
                cells[(group, header)] = "⚪ N/A"
            elif abs(delta) < COMPARE_FLAT_THRESHOLD_PCT:
                cells[(group, header)] = f"🟡 {delta:+.1f}%"
            elif (direction == "higher" and delta > 0) or (
                direction == "lower" and delta < 0
            ):
                cells[(group, header)] = f"🟢 {delta:+.1f}%"
            else:
                cells[(group, header)] = f"🔴 {delta:+.1f}%"

    rows = []
    for group, meta in groups.items():
        model = str(meta.get("model", "")).split("/")[-1]
        tp = str(meta.get("tp", "")).strip()
        if tp and tp != "n/a":
            model += f" (TP={tp})"
        row = {"Model": model}
        if "task_type" in meta:
            row["Task"] = _task_label(meta["task_type"])
        if "load_generator" in meta:
            row["Load generator"] = meta["load_generator"]
        if "accelerator" in meta:
            row["GPU"] = meta["accelerator"]
        if "recipe" in meta:
            row["Recipe"] = meta["recipe"]
        for header, _, _ in metric_columns:
            row[header] = cells.get((group, header), "⚪ N/A")
        rows.append(row)

    summary = pd.DataFrame(rows)
    for column in ("Load generator", "GPU"):
        if column in summary.columns and summary[column].nunique(dropna=False) <= 1:
            summary = summary.drop(columns=[column])
    return summary


def _compare_versions(df: pd.DataFrame):
    st.subheader("⚖️ Compare Versions")
    st.markdown(
        "💡 **Compare the same model, task, dataset, and concurrency across two runtime versions.**"
    )

    versions = _version_order(df)
    if len(versions) < 2:
        st.warning("Need at least two runtime versions in the data to compare.")
        return

    default_baseline, default_candidate = _compare_defaults(versions)
    if not st.session_state.get("omni_compare_url_loaded"):
        st.session_state.omni_compare_url_pending = {
            "baseline": _query_first("cv_base"),
            "candidate": _query_first("cv_comp"),
            "tasks": _query_first("cv_tasks"),
            "loadgen": _query_first("cv_loadgen"),
            "models": _query_first("cv_models"),
            "stat": _query_first("cv_stat"),
        }
        st.session_state.omni_compare_url_loaded = True
    pending = st.session_state.get("omni_compare_url_pending", {})
    if pending.get("baseline") in versions:
        st.session_state["omni_compare_baseline"] = pending["baseline"]
    if pending.get("candidate") in versions:
        st.session_state["omni_compare_candidate"] = pending["candidate"]
    for key in ("omni_compare_baseline", "omni_compare_candidate"):
        if st.session_state.get(key) not in versions:
            st.session_state.pop(key, None)
    st.session_state.setdefault("omni_compare_baseline", default_baseline)
    st.session_state.setdefault("omni_compare_candidate", default_candidate)

    col1, swap_col, col2 = st.columns([4, 0.5, 4])
    with col1:
        baseline = st.selectbox(
            "Select Version 1 (Baseline)",
            versions,
            key="omni_compare_baseline",
        )

    def _swap_versions():
        baseline_value = st.session_state.get("omni_compare_baseline")
        candidate_value = st.session_state.get("omni_compare_candidate")
        st.session_state["omni_compare_baseline"] = candidate_value
        st.session_state["omni_compare_candidate"] = baseline_value

    with swap_col:
        st.markdown("<div style='height: 1.65rem'></div>", unsafe_allow_html=True)
        st.button(
            "⇄",
            key="omni_compare_swap",
            help="Swap versions",
            on_click=_swap_versions,
        )
    with col2:
        candidate = st.selectbox(
            "Select Version 2 (Comparison)",
            versions,
            key="omni_compare_candidate",
        )

    if baseline == candidate:
        st.warning("Select two different versions to compare.")
        return

    base_all = df[df["runtime_version"] == baseline].copy()
    comparison_all = df[df["runtime_version"] == candidate].copy()

    common_tasks = sorted(
        set(base_all["task_type"].dropna()) & set(comparison_all["task_type"].dropna()),
        key=lambda task: (
            TASK_TYPE_ORDER.index(task)
            if task in TASK_TYPE_ORDER
            else len(TASK_TYPE_ORDER),
            str(task),
        ),
    )
    if not common_tasks:
        st.warning(f"No common tasks found between {baseline} and {candidate}.")
        return
    task_options = [(task, _task_label(task)) for task in common_tasks]
    task_labels = [label for _, label in task_options]
    task_key = _selection_key("omni_compare_tasks", baseline, candidate)
    if task_key in st.session_state:
        st.session_state[task_key] = [
            label for label in st.session_state[task_key] if label in task_labels
        ]
    pending_tasks = [
        task for task in (pending.get("tasks") or "").split(",") if task in common_tasks
    ]
    pending_task_labels = [_task_label(task) for task in pending_tasks]
    if pending_task_labels and task_key not in st.session_state:
        st.session_state[task_key] = pending_task_labels

    col_task, col_loadgen, col_models, col_stat = st.columns([2, 2, 2, 1.3])
    with col_task:
        selected_task_labels = st.multiselect(
            "Tasks",
            task_labels,
            default=task_labels,
            key=task_key,
            help=TASK_HELP,
        )
    if not selected_task_labels:
        st.info("Select at least one task type.")
        return
    selected_tasks = [
        task for task, label in task_options if label in selected_task_labels
    ]

    base_tasks = base_all[base_all["task_type"].isin(selected_tasks)]
    comparison_tasks = comparison_all[comparison_all["task_type"].isin(selected_tasks)]

    def _load_generators(frame: pd.DataFrame) -> set:
        values = frame["load_generator"].dropna().astype(str).str.strip()
        return set(values[~values.str.lower().isin(["", "nan", "none", "unknown"])])

    load_generators = sorted(
        _load_generators(base_tasks) & _load_generators(comparison_tasks),
        key=lambda value: (value == "offline", str(value)),
    )
    if not load_generators:
        st.warning("No common load generators found for the selected tasks.")
        return
    tts_tasks = {"voice_clone", "default_voice", "voice_design"}
    if "vllm-omni-bench-serve" in load_generators and tts_tasks & set(selected_tasks):
        preferred_load_generator = "vllm-omni-bench-serve"
    elif "guidellm" in load_generators:
        preferred_load_generator = "guidellm"
    else:
        preferred_load_generator = load_generators[0]
    loadgen_key = _selection_key(
        "omni_compare_loadgen", baseline, candidate, selected_tasks
    )
    if st.session_state.get(loadgen_key) not in load_generators:
        st.session_state.pop(loadgen_key, None)
    if (
        pending.get("loadgen") in load_generators
        and loadgen_key not in st.session_state
    ):
        st.session_state[loadgen_key] = pending["loadgen"]
    with col_loadgen:
        load_generator = st.selectbox(
            "Load generator",
            load_generators,
            index=load_generators.index(preferred_load_generator),
            key=loadgen_key,
            help=(
                "Only one load generator is compared at a time. GuideLLM, "
                "vLLM-Omni bench serve, and offline results are never mixed."
            ),
        )

    base_load = base_tasks[base_tasks["load_generator"] == load_generator]
    comparison_load = comparison_tasks[
        comparison_tasks["load_generator"] == load_generator
    ]
    common_models = sorted(
        set(base_load["model"].dropna()) & set(comparison_load["model"].dropna())
    )
    if not common_models:
        st.warning(
            f"No common models found between {baseline} and {candidate} for "
            f"the selected tasks and {load_generator}."
        )
        return

    model_key = _selection_key(
        "omni_compare_models",
        baseline,
        candidate,
        selected_tasks,
        [load_generator],
    )
    if model_key in st.session_state:
        st.session_state[model_key] = [
            model for model in st.session_state[model_key] if model in common_models
        ]
    pending_models = [
        model
        for model in (pending.get("models") or "").split(",")
        if model in common_models
    ]
    if pending_models and model_key not in st.session_state:
        st.session_state[model_key] = pending_models

    with col_models:
        models = _select_all_models_multiselect(
            "Models",
            common_models,
            model_key,
        )
    if not models:
        st.info("Select at least one model.")
        return

    base = base_load[base_load["model"].isin(models)]
    comparison = comparison_load[comparison_load["model"].isin(models)]

    summary_statistics = _summary_statistics(base, comparison)
    statistic = None
    if summary_statistics:
        preferred_statistic = _default_compare_statistic(
            base, comparison, summary_statistics
        )
        stat_key = _selection_key(
            "omni_compare_stat",
            baseline,
            candidate,
            selected_tasks,
            models,
            [load_generator],
        )
        if st.session_state.get(stat_key) not in summary_statistics:
            st.session_state.pop(stat_key, None)
        if (
            pending.get("stat") in summary_statistics
            and stat_key not in st.session_state
        ):
            st.session_state[stat_key] = pending["stat"]
        with col_stat:
            statistic = st.selectbox(
                "Statistic",
                summary_statistics,
                index=summary_statistics.index(preferred_statistic),
                key=stat_key,
                help=(
                    "Mean, Median, P95, or P99 where available. Throughput, "
                    "WER, RTFx, and transcription throughput are single values."
                ),
            )
    else:
        with col_stat:
            st.caption("Statistic: single value")
    st.session_state.pop("omni_compare_url_pending", None)

    base_concurrency = set(base["concurrency_label"].dropna().astype(str))
    comparison_concurrency = set(comparison["concurrency_label"].dropna().astype(str))
    common_concurrency = sorted(
        base_concurrency & comparison_concurrency, key=_concurrency_sort
    )
    if not common_concurrency:
        st.warning("No common concurrency levels found for both versions.")
        return
    st.caption("Using all common concurrency levels: " + ", ".join(common_concurrency))
    base = base[base["concurrency_label"].astype(str).isin(common_concurrency)]
    comparison = comparison[
        comparison["concurrency_label"].astype(str).isin(common_concurrency)
    ]

    context_parts = []
    for key, label in (
        ("accelerator", "GPU"),
        ("task_type", "Task"),
        ("dataset", "Dataset"),
        ("load_generator", "Load gen"),
    ):
        if key in base.columns and key in comparison.columns:
            raw_values = pd.concat([base[key], comparison[key]]).astype(str).str.strip()
            normalized = raw_values.str.lower()
            if normalized.isin(["", "nan", "none", "n/a"]).any():
                continue
            if raw_values.nunique() == 1:
                value = raw_values.iloc[0]
                context_parts.append(
                    f"{label}: {_task_label(value) if key == 'task_type' else value}"
                )

    title_col, popover_col = st.columns([5, 1])
    with title_col:
        st.markdown(
            "### "
            + (" | ".join(context_parts) if context_parts else "Version comparison")
        )
    with popover_col:
        with st.popover("ℹ️ How are these calculated?"):
            st.markdown(
                "**Matching:** rows are matched on model, task, concurrency, load "
                "generator, TP, accelerator, and dataset when both versions provide it.\n\n"
                "**Delta:** percent change of the comparison version relative to the "
                "baseline.\n\n"
                "**Summary:** each cell is the geometric mean of the per-concurrency "
                "deltas for that model/configuration.\n\n"
                "**Statistic:** Mean, Median, P95, or P99 where available. Throughput, "
                "WER, RTFx, and transcription throughput are single values.\n\n"
                "**Verdicts:** 🟢 Better, 🟡 Flat (±1%), 🔴 Worse. Verdicts account for "
                "metric direction: for lower-is-better metrics, a negative delta is better."
            )
    st.markdown(f"**Comparing:** {baseline} vs {candidate}")
    st.caption(
        "Each version/model/configuration is matched on common concurrency levels. "
        "Summary cells use the geometric mean of per-concurrency deltas. Only the "
        "selected load generator is used; results from different load generators "
        "are never mixed. "
        + (
            f"Statistic: {statistic} where available."
            if statistic
            else "Statistic: single values only."
        )
    )

    summary = _model_comparison_summary(base, comparison, statistic)
    st.subheader("Version comparison summary")
    if summary.empty:
        st.info(
            "No metric pairs are available for these versions and concurrency levels."
        )
        return
    st.dataframe(summary, use_container_width=True, hide_index=True)
    if (
        "Model" in summary.columns
        and summary["Model"].astype(str).str.contains("OmniVoice", case=False).any()
        and any("Underrun" in str(column) for column in summary.columns)
    ):
        st.caption(
            "OmniVoice underrun is 0 by construction: it is a single-stage "
            "diffusion model that delivers audio in one chunk, so the inter-chunk "
            "underrun metric cannot register a deficit. Flat/N/A underrun deltas "
            "for OmniVoice are not a streaming result; use TTFP ≈ E2EL instead."
        )
    st.caption(
        "🟢 Better · 🟡 Flat (±1%) · 🔴 Worse. Cells use the geometric mean of "
        "per-concurrency deltas for the selected statistic. Statistic changes apply "
        "to RTF, TTFP, underrun, TTFT, TPOT, and end-to-end latency; throughput, WER, "
        "RTFx, and transcription throughput are single values. Verdicts account for "
        "metric direction, so a negative delta is better for lower-is-better metrics."
    )
    st.download_button(
        "Download comparison summary CSV",
        data=summary.to_csv(index=False).encode("utf-8"),
        file_name="omni_version_comparison.csv",
        mime="text/csv",
    )
    st.query_params["cv_base"] = baseline
    st.query_params["cv_comp"] = candidate
    st.query_params["cv_tasks"] = ",".join(selected_tasks)
    st.query_params["cv_loadgen"] = load_generator
    st.query_params["cv_models"] = ",".join(models)
    st.query_params["cv_stat"] = statistic or ""


def _filtered_data(df: pd.DataFrame):
    st.subheader("📄 Filtered Data")
    show_all = st.toggle("Show all columns", value=False, key="omni_filtered_show_all")
    view = _blank_nan(df if show_all else _display_frame(df))
    st.dataframe(
        view,
        use_container_width=True,
        hide_index=True,
        column_config=_link_column_config(view),
    )
    st.download_button(
        "Download filtered CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="consolidated_dashboard_omni_filtered.csv",
        mime="text/csv",
    )


def _render_section(section: str, df: pd.DataFrame):
    if section == "🏠 Overview":
        _overview(df)
    elif section == "📊 Performance Plots":
        filtered = _main_filters(df)
        if filtered.empty:
            st.warning("No rows match the current filters.")
            return
        _performance_plots(filtered)
    elif section == "⚖️ Compare Versions":
        _compare_versions(df)
    elif section == "📄 Filtered Data":
        filtered = _main_filters(df)
        if filtered.empty:
            st.warning("No rows match the current filters.")
            return
        _filtered_data(filtered)
    elif section == "📋 View Logs":
        filtered = _main_filters(df)
        if filtered.empty:
            st.warning("No rows match the current filters.")
            return
        _view_logs(filtered)


def render_omni_dashboard(
    csv_path: str = "datasets/omni/consolidated_dashboard_omni.csv",
):
    """Render the Omni dashboard shell and the selected section."""
    csv_path = os.environ.get("OMNI_CSV_PATH", csv_path)
    st.header("vLLM-Omni Performance")
    st.caption(
        "Speech-out (TTS) benchmarks. Use Performance Plots to study model "
        "performance across versions and review throughput, TTFP, RTF, "
        "underrun, and audio throughput."
    )
    section = _render_sidebar_nav()
    df = load_omni_data(csv_path)
    if df is None or df.empty:
        st.warning("No Omni benchmark data is available.")
        return
    _render_section(section, df)
