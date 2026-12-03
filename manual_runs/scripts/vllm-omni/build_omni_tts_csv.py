#!/usr/bin/env python3
"""Build the staged Omni TTS dashboard CSV (Qwen3-TTS only).

Reads benchmark artifacts from the read-only recipe checkout and writes the
77-column schema documented in docs/omni-dashboard.md.

Groups:
  1. 3.5 legacy  -- results/3.5/benchmark_results.csv + raw JSON per json_file
  2. 3.6 base    -- results/3.6/ci/*.json + results/3.6/qwen3-tts-base-36ga/saturation/saturation_c*.json
  3. 3.6 Athena  -- results/athena/benchmark_results.csv Qwen3-TTS CustomVoice rows

Usage:
  python3 manual_runs/scripts/vllm-omni/build_omni_tts_csv.py [--recipe-root PATH] [--output PATH]
                                [--template PATH] [--mlflow-runs-json PATH]

Defaults:
  recipe root  ~/omni-perf-benchmark-recipe
  output       <dashboard-repo>/datasets/omni/consolidated_dashboard_omni.csv
  template     <dashboard-repo>/manual_runs/scripts/vllm-omni/templates/consolidated_dashboard_omni_tts_template.csv

--mlflow-runs-json is optional. Pass a saved MLflow runs/search response to
fill run IDs that are not present in the local metadata files.

Standard library only. The recipe checkout is never modified.
"""

import csv
import datetime
import glob
import json
import os
import re
import sys

DEFAULT_RECIPE_ROOT = os.path.expanduser("~/omni-perf-benchmark-recipe")

TEMPLATE_REL = os.path.join(
    "manual_runs",
    "scripts",
    "vllm-omni",
    "templates",
    "consolidated_dashboard_omni_tts_template.csv",
)
OUTPUT_REL = os.path.join("datasets", "omni", "consolidated_dashboard_omni.csv")

Q35_DIR = os.path.join("results", "3.5")
Q35_CSV = os.path.join(Q35_DIR, "benchmark_results.csv")
Q36_CI_JSON = os.path.join("results", "3.6", "ci", "ci_qwen3_tts_base_c1.json")
Q36_SAT_GLOB = os.path.join(
    "results", "3.6", "qwen3-tts-base-36ga", "saturation", "saturation_c*.json"
)
Q36_META = os.path.join("results", "3.6", "consolidated_dashboard_omni_metadata.json")
ATHENA_CSV = os.path.join("results", "athena", "benchmark_results.csv")
ATHENA_META = os.path.join(
    "results", "athena", "customvoice-36ga", "consolidated_metadata.json"
)

QWEN_TTS_PREFIX = "Qwen/Qwen3-TTS-"

DEFAULT_LOAD_GENERATOR = "vllm-omni-bench-serve"
DEFAULT_AUDIO_SAMPLE_RATE = "24000"
DEFAULT_GPU_MEM = '{"0":0.3,"1":0.3}'

# Raw bench JSON field -> dashboard column.
D_METRICS = {
    "e2el_ms_mean": "mean_e2el_ms",
    "e2el_ms_median": "median_e2el_ms",
    "e2el_ms_p95": "p95_e2el_ms",
    "e2el_ms_p99": "p99_e2el_ms",
    "request_throughput_rps": "request_throughput",
    "audio_ttfp_ms_mean": "mean_audio_ttfp_ms",
    "audio_ttfp_ms_median": "median_audio_ttfp_ms",
    "audio_ttfp_ms_p95": "p95_audio_ttfp_ms",
    "audio_ttfp_ms_p99": "p99_audio_ttfp_ms",
    "audio_rtf_mean": "mean_audio_rtf",
    "audio_rtf_median": "median_audio_rtf",
    "audio_rtf_p95": "p95_audio_rtf",
    "audio_rtf_p99": "p99_audio_rtf",
    "audio_duration_s_mean": "mean_audio_duration_s",
    "audio_duration_s_median": "median_audio_duration_s",
    "audio_duration_s_p95": "p95_audio_duration_s",
    "audio_duration_s_p99": "p99_audio_duration_s",
    "audio_underrun_s_mean": "mean_audio_underrun_s",
    "audio_underrun_s_median": "median_audio_underrun_s",
    "audio_underrun_s_p95": "p95_audio_underrun_s",
    "audio_underrun_s_p99": "p99_audio_underrun_s",
    "audio_throughput_x": "audio_throughput",
    "audio_output_duration_s_total": "total_audio_duration_s",
    "num_prompts": "num_prompts",
    "request_rate": "request_rate",
    "duration_s": "duration",
    "successful_requests": "completed",
    "errored_requests": "failed",
}

# Source-CSV fallback names for the 3.5 legacy CSV.
R35_METRICS = {
    "e2el_ms_mean": "e2el_mean",
    "e2el_ms_median": "e2el_median",
    "e2el_ms_p95": "e2el_p95",
    "e2el_ms_p99": "e2el_p99",
    "request_throughput_rps": "request_throughput",
    "audio_ttfp_ms_mean": "audio_ttfp_mean",
    "audio_ttfp_ms_median": "audio_ttfp_median",
    "audio_ttfp_ms_p95": "audio_ttfp_p95",
    "audio_ttfp_ms_p99": "audio_ttfp_p99",
    "audio_rtf_mean": "audio_rtf_mean",
    "audio_rtf_median": "audio_rtf_median",
    "audio_rtf_p95": "audio_rtf_p95",
    "audio_rtf_p99": "audio_rtf_p99",
    "audio_duration_s_mean": "audio_duration_mean",
    "audio_duration_s_median": "audio_duration_median",
    "audio_duration_s_p95": "audio_duration_p95",
    "audio_duration_s_p99": "audio_duration_p99",
    "audio_underrun_s_mean": "audio_underrun_mean",
    "audio_underrun_s_median": "audio_underrun_median",
    "audio_underrun_s_p95": "audio_underrun_p95",
    "audio_underrun_s_p99": "audio_underrun_p99",
    "audio_throughput_x": "audio_throughput",
    "audio_output_duration_s_total": "audio_duration_total",
    "num_prompts": "num_prompts",
    "request_rate": "request_rate",
    "duration_s": "total_duration_s",
    "successful_requests": "successful_requests",
    "errored_requests": "errored_requests",
}

# Source-CSV fallback names for the Athena CSV.
RATH_METRICS = {
    "e2el_ms_mean": "e2el_ms_mean",
    "e2el_ms_median": "e2el_ms_median",
    "e2el_ms_p95": "e2el_ms_p95",
    "e2el_ms_p99": "e2el_ms_p99",
    "request_throughput_rps": "request_throughput",
    "audio_ttfp_ms_mean": "audio_ttfp_ms_mean",
    "audio_ttfp_ms_median": "audio_ttfp_ms_median",
    "audio_ttfp_ms_p95": "audio_ttfp_ms_p95",
    "audio_ttfp_ms_p99": "audio_ttfp_ms_p99",
    "audio_rtf_mean": "audio_rtf_mean",
    "audio_rtf_median": "audio_rtf_median",
    "audio_rtf_p95": "audio_rtf_p95",
    "audio_rtf_p99": "audio_rtf_p99",
    "audio_underrun_s_mean": "audio_underrun_s_mean",
    "audio_underrun_s_median": "audio_underrun_s_median",
    "audio_underrun_s_p95": "audio_underrun_s_p95",
    "audio_underrun_s_p99": "audio_underrun_s_p99",
    "audio_throughput_x": "audio_throughput",
    "num_prompts": "num_prompts",
    "request_rate": "request_rate",
    "duration_s": "duration_s",
    "successful_requests": "completed",
    "errored_requests": "failed",
}

REQUIRED_COLUMNS = [
    "model",
    "task_type",
    "benchmark_tool",
    "load_generator",
    "concurrency",
    "accelerator",
    "runtime_version",
    "dataset",
    "modality",
    "input_modality",
    "output_modality",
]


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def as_text(value):
    """Render a JSON/CSV value as the CSV string used by the dashboard."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value != value:  # NaN
            return ""
        if value == float("inf"):
            return "inf"
        if value == float("-inf"):
            return "-inf"
        return repr(value)
    if isinstance(value, int):
        return str(value)
    return str(value).strip()


def pick(*values):
    """First value that is not None and not an empty string (0/false are valid)."""
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and value == "":
            continue
        return value
    return ""


def load_json(path):
    """Load a JSON file, returning an empty dict on failure."""
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def read_csv_rows(path):
    """Read a CSV file into a list of dictionaries."""
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_mlflow_index(path):
    """Index MLflow runs by run name and by (deployment_uuid, concurrency)."""
    if not path:
        return {}
    data = load_json(path)
    runs = data.get("runs", []) if isinstance(data, dict) else data
    by_name = {}
    by_uuid_concurrency = {}

    def _pairs(value):
        if isinstance(value, dict):
            return value
        if isinstance(value, list):
            return {
                item.get("key"): item.get("value")
                for item in value
                if isinstance(item, dict)
            }
        return {}

    for run in runs or []:
        info = run.get("info") or {}
        run_data = run.get("data") or {}
        tags = _pairs(run_data.get("tags"))
        params = _pairs(run_data.get("params"))
        run_id = as_text(info.get("run_id"))
        if not run_id:
            continue
        name = as_text(tags.get("mlflow.runName"))
        deployment_uuid = as_text(
            pick(tags.get("deployment_uuid"), params.get("deployment_uuid"))
        )
        concurrency = concurrency_str(
            pick(tags.get("concurrency"), params.get("max_concurrency"))
        )
        if name:
            by_name.setdefault(name, []).append((deployment_uuid, run_id))
        if deployment_uuid and concurrency:
            by_uuid_concurrency[(deployment_uuid, concurrency)] = run_id
    return {"by_name": by_name, "by_uuid_concurrency": by_uuid_concurrency}


def mlflow_run_id_for(mlflow_index, run_name, deployment_uuid, concurrency):
    """Look up a run id from the optional MLflow cache."""
    if not mlflow_index:
        return ""
    run_id = mlflow_index.get("by_uuid_concurrency", {}).get(
        (deployment_uuid, concurrency), ""
    )
    if run_id:
        return run_id
    candidates = [
        candidate_run_id
        for candidate_deployment, candidate_run_id in mlflow_index.get(
            "by_name", {}
        ).get(run_name, [])
        if not deployment_uuid
        or not candidate_deployment
        or candidate_deployment == deployment_uuid
    ]
    return candidates[0] if len(candidates) == 1 else ""


def slug(text):
    """Deterministic lowercase slug: non-alphanumerics collapse to '-'."""
    return re.sub(r"[^a-z0-9]+", "-", as_text(text).lower()).strip("-")


def concurrency_str(value):
    """Canonical integer-looking concurrency string."""
    text = as_text(value)
    if text == "":
        return ""
    try:
        number = float(text)
    except ValueError:
        return text
    if number.is_integer():
        return str(int(number))
    return text


def normalize_task_type(value):
    """Normalize legacy task names to the dashboard names."""
    text = as_text(value)
    if text == "custom_voice":
        return "default_voice"
    return text


def map_endpoint(value):
    """Map a bench backend name to its HTTP endpoint."""
    text = as_text(value)
    mapping = {"openai-audio-speech": "/v1/audio/speech"}
    if text in mapping:
        return mapping[text]
    if text.startswith("/"):
        return text
    return ""


def short_window_flag(duration_text):
    """Return true when a run is shorter than the steady-state window."""
    try:
        return "true" if float(duration_text) < 30 else "false"
    except (TypeError, ValueError):
        return ""


def normalize_timestamp(value, fallback_path):
    """Normalize YYYYMMDD-HHMMSS or ISO-8601 input to ISO-8601 UTC."""
    text = as_text(value)
    if text:
        if re.fullmatch(r"\d{8}-\d{6}", text):
            try:
                parsed = datetime.datetime.strptime(text, "%Y%m%d-%H%M%S")
                parsed = parsed.replace(tzinfo=datetime.timezone.utc)
                return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                pass
        try:
            parsed = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=datetime.timezone.utc)
            parsed = parsed.astimezone(datetime.timezone.utc)
            return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            pass
    if fallback_path and os.path.isfile(fallback_path):
        parsed = datetime.datetime.fromtimestamp(
            os.path.getmtime(fallback_path), datetime.timezone.utc
        )
        return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")
    return text


def strip_image_digest(image):
    """Return an image reference without its sha256 digest."""
    return re.split(r"@sha256:", as_text(image), maxsplit=1)[0]


def response_format_from_extra_body(extra_body):
    """Return response_format from an extra-body JSON object or string."""
    if isinstance(extra_body, str):
        if not extra_body.strip():
            return ""
        try:
            extra_body = json.loads(extra_body)
        except ValueError:
            return ""
    if not isinstance(extra_body, dict):
        return ""
    return as_text(extra_body.get("response_format"))


def compose_runtime_args(gpu_mem, max_seqs, max_batched):
    """Render the resolved deployment args for the dashboard hover."""
    parts = []
    for label, value in (
        ("gpu-mem", gpu_mem),
        ("max-seqs", max_seqs),
        ("max-batched-tokens", max_batched),
    ):
        text = as_text(value).strip()
        if text:
            parts.append(f"{label}={text}")
    return "; ".join(parts)


def find_log(json_path, extra_log_dir=""):
    """Cell log: same directory as the JSON, then a metadata bench_log_dir."""
    stem = os.path.splitext(os.path.basename(json_path))[0]
    candidates = [os.path.join(os.path.dirname(json_path), stem + ".log")]
    if extra_log_dir:
        candidates.append(os.path.join(extra_log_dir, stem + ".log"))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return ""


def continuity_ok_rate(log_path):
    """Last 'Streaming continuity OK rate: X%' line divided by 100."""
    if not log_path:
        return ""
    last = None
    try:
        with open(log_path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                match = re.search(
                    r"Streaming continuity OK rate:\s*([0-9]+(?:\.[0-9]+)?)\s*%",
                    line,
                )
                if match:
                    last = match.group(1)
    except OSError:
        return ""
    if last is None:
        return ""
    return as_text(float(last) / 100.0)


def stage_value(mapping, index):
    """Return a stage value by index or natural key order."""
    if not isinstance(mapping, dict) or not mapping:
        return ""
    for key in (str(index), index):
        if key in mapping:
            return as_text(mapping[key])

    # Fall back to the first/second stage by natural key order.
    def sort_key(key):
        try:
            return (0, int(key))
        except (TypeError, ValueError):
            return (1, str(key))

    keys = sorted(mapping.keys(), key=sort_key)
    if index < len(keys):
        return as_text(mapping[keys[index]])
    return ""


def apply_stages(row, data):
    """Populate the stage p50 columns; p95 stays blank for the current schema."""
    row["stage_0_ttft_ms_p50"] = ""
    row["stage_0_ttft_ms_p95"] = ""
    row["stage_1_ttft_ms_p50"] = ""
    row["stage_1_ttft_ms_p95"] = ""
    row["transfer_tx_ms_p50"] = ""
    row["transfer_tx_ms_p95"] = ""

    p50 = data.get("stage_durations_p50")
    if not isinstance(p50, dict) or not p50:
        return
    row["stage_0_ttft_ms_p50"] = stage_value(p50, 0)
    row["stage_1_ttft_ms_p50"] = stage_value(p50, 1)
    for key, value in p50.items():
        lowered = str(key).lower()
        if "transfer" in lowered or lowered in ("tx", "stage_gap", "gap"):
            row["transfer_tx_ms_p50"] = as_text(value)
            break


def apply_metrics(row, data, source_row, group):
    """Copy outcome metrics from the bench JSON or source CSV."""
    fallback = R35_METRICS if group == "3.5" else RATH_METRICS
    for column, data_key in D_METRICS.items():
        source_key = fallback.get(column) if source_row else None
        value = pick(
            data.get(data_key),
            source_row.get(source_key) if source_key else None,
        )
        row[column] = as_text(value)


def apply_audio_output(row, data, group, log_path, sample_rate, response_format):
    """Populate audio-output format and coverage fields."""
    row["audio_frames_total"] = (
        "" if group == "3.5" else as_text(data.get("total_audio_frames"))
    )
    row["audio_sample_rate_hz"] = as_text(sample_rate)
    row["audio_continuity_ok_rate"] = continuity_ok_rate(log_path)
    row["num_audio_ttfp_samples"] = (
        "" if group == "3.5" else as_text(data.get("num_audio_ttfp_samples"))
    )
    row["num_audio_rtf_samples"] = (
        "" if group == "3.5" else as_text(data.get("num_audio_rtf_samples"))
    )
    row["missing_audio_duration_count"] = as_text(
        data.get("missing_audio_duration_count")
    )
    row["audio_channels"] = "1"
    row["audio_bits_per_sample"] = "16"
    row["audio_codec"] = (
        "pcm_s16le" if as_text(response_format).lower() in ("wav", "pcm") else ""
    )
    row["audio_underrun_threshold_s"] = "0.1"


def build_notes(group, response_format_inferred, short_window):
    """Build the short notes string for a row."""
    notes = []
    if response_format_inferred:
        notes.append("response_format inferred")
    if short_window == "true":
        notes.append("short_window")
    return "; ".join(notes)


def new_row(header):
    """Create an empty row with the canonical columns."""
    return dict.fromkeys(header, "")


def match_pattern(patterns, recipe_root, absolute_path):
    """Return the metadata pattern whose glob contains this source file."""
    normalized = os.path.normpath(absolute_path)
    for pattern in patterns or []:
        pattern_glob = pattern.get("glob", "")
        if not pattern_glob:
            continue
        matches = glob.glob(os.path.join(recipe_root, pattern_glob))
        if any(os.path.normpath(match) == normalized for match in matches):
            return pattern
    return {}


def dataset_for_task(task_type):
    """Return the default dataset for a task type."""
    if task_type == "voice_clone":
        return "seed-tts"
    if task_type == "default_voice":
        return "seed-tts-text"
    return ""


def locale_for(dataset, task_type):
    """Return the locale filter for a dataset and task."""
    if dataset == "seed-tts" and task_type == "voice_clone":
        return "en"
    return ""


def tokenizer_override(model, tokenizer_id):
    """Return whether the bench tokenizer differs from the model."""
    model_text = as_text(model)
    tokenizer_text = as_text(tokenizer_id)
    if model_text and tokenizer_text and model_text != tokenizer_text:
        return "true"
    return "false"


# ---------------------------------------------------------------------------
# Group 1: 3.5 legacy
# ---------------------------------------------------------------------------


def build_35(recipe_root, header):
    """Build rows from the 3.5 legacy CSV and raw JSONs."""
    rows = []
    for source_row in read_csv_rows(os.path.join(recipe_root, Q35_CSV)):
        model = as_text(source_row.get("model"))
        if not model.startswith(QWEN_TTS_PREFIX):
            continue

        json_file = as_text(source_row.get("json_file"))
        relative_path = os.path.normpath(os.path.join(Q35_DIR, json_file))
        json_path = os.path.join(recipe_root, relative_path)
        data = load_json(json_path)

        task_type = normalize_task_type(source_row.get("task_type"))
        runtime_version = as_text(source_row.get("version"))
        concurrency = concurrency_str(
            pick(data.get("max_concurrency"), source_row.get("concurrency"))
        )
        profile = "default"
        phase = "legacy"

        row = new_row(header)
        row["run_key"] = "__".join(
            [
                slug(model),
                runtime_version,
                profile,
                task_type,
                "c" + concurrency,
                phase,
            ]
        )
        row["run_name"] = (
            f"legacy-3.5-{model}-{task_type}-{runtime_version}-c{concurrency}"
        )
        row["timestamp_utc"] = normalize_timestamp(
            source_row.get("timestamp"), json_path
        )
        row["cluster"] = "hera"
        row["deployment_uuid"] = ""
        row["mlflow_run_id"] = ""
        row["source_file"] = relative_path

        row["model"] = as_text(pick(data.get("model_id"), model))
        row["runtime_version"] = runtime_version
        row["image_tag"] = as_text(source_row.get("image_tag"))
        row["accelerator"] = as_text(source_row.get("accelerator"))
        # The doc records 1 GPU / TP=1 for every current Qwen3-TTS row; the
        # legacy CSV only carries TP.
        row["gpu_count"] = "1"
        row["tp"] = as_text(pick(source_row.get("tp"), "1"))

        row["modality"] = "audio"
        row["input_modality"] = "text"
        row["output_modality"] = "audio"
        row["task_type"] = task_type
        row["recipe"] = profile
        row["experiment_phase"] = phase
        row["benchmark_tool"] = as_text(source_row.get("benchmark_tool"))
        row["load_generator"] = DEFAULT_LOAD_GENERATOR
        row["api_endpoint"] = map_endpoint(data.get("endpoint_type"))
        row["benchmark_mode"] = "streaming"
        # 3.5 has no response_format in bench JSON; WAV is the server default.
        row["response_format"] = "wav"
        row["tokenizer_override"] = tokenizer_override(model, data.get("tokenizer_id"))
        row["status"] = "valid"
        row["runtime_args"] = as_text(source_row.get("runtime_args"))

        dataset = dataset_for_task(task_type)
        row["dataset"] = dataset
        row["locale"] = locale_for(dataset, task_type)
        row["concurrency"] = concurrency
        row["measured_concurrency"] = as_text(data.get("max_concurrent_requests"))

        apply_metrics(row, data, source_row, "3.5")
        row["short_window"] = short_window_flag(row["duration_s"])
        apply_stages(row, data)
        row["notes"] = build_notes("3.5", True, row["short_window"])
        apply_audio_output(
            row, data, "3.5", "", DEFAULT_AUDIO_SAMPLE_RATE, row["response_format"]
        )
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Group 2: 3.6 base (CI + saturation)
# ---------------------------------------------------------------------------


def build_36(recipe_root, header):
    """Build rows from the 3.6 base CI and saturation JSONs."""
    metadata = load_json(os.path.join(recipe_root, Q36_META))
    defaults = metadata.get("defaults", {})
    patterns = metadata.get("patterns", [])

    source_paths = []
    ci_path = os.path.join(recipe_root, Q36_CI_JSON)
    if os.path.isfile(ci_path):
        source_paths.append(ci_path)
    source_paths.extend(sorted(glob.glob(os.path.join(recipe_root, Q36_SAT_GLOB))))

    rows = []
    for json_path in source_paths:
        data = load_json(json_path)
        relative_path = os.path.normpath(os.path.relpath(json_path, recipe_root))
        pattern = match_pattern(patterns, recipe_root, json_path)

        concurrency = concurrency_str(
            pick(data.get("max_concurrency"), defaults.get("concurrency"))
        )
        phase = "ci" if "/ci/" in relative_path.replace(os.sep, "/") else "saturation"
        profile = "default"

        model = as_text(pick(data.get("model_id"), defaults.get("model")))
        runtime_version = as_text(defaults.get("runtime_version"))
        task_type = normalize_task_type(defaults.get("task_type"))
        if not task_type:
            task_type = "voice_clone"

        run_name_template = as_text(pattern.get("run_name_template"))
        if run_name_template:
            try:
                run_name = run_name_template.format(concurrency=concurrency)
            except (KeyError, IndexError, ValueError):
                run_name = run_name_template
        else:
            run_name = f"qwen3-tts-base-36ga_saturation_c{concurrency}"

        mlflow_run_id = as_text(pattern.get("mlflow_run_id"))
        if not mlflow_run_id:
            by_concurrency = pattern.get("mlflow_run_id_by_concurrency") or {}
            mlflow_run_id = as_text(by_concurrency.get(concurrency))

        extra_body = defaults.get("extra_body_json")
        response_format = response_format_from_extra_body(extra_body)
        response_format_inferred = not response_format
        if not response_format:
            response_format = "wav"

        log_dir = as_text(pattern.get("bench_log_dir"))
        log_path = find_log(
            json_path, os.path.join(recipe_root, log_dir) if log_dir else ""
        )
        sample_rate = pick(
            defaults.get("audio_sample_rate_hz"), DEFAULT_AUDIO_SAMPLE_RATE
        )

        row = new_row(header)
        row["run_key"] = "__".join(
            [
                slug(model),
                runtime_version,
                profile,
                task_type,
                "c" + concurrency,
                phase,
            ]
        )
        row["run_name"] = run_name
        row["timestamp_utc"] = normalize_timestamp(data.get("date"), json_path)
        row["cluster"] = "hera"
        row["deployment_uuid"] = as_text(pattern.get("deployment_uuid"))
        row["mlflow_run_id"] = mlflow_run_id
        row["source_file"] = relative_path

        row["model"] = model
        row["runtime_version"] = runtime_version
        row["image_tag"] = as_text(defaults.get("image_tag"))
        row["accelerator"] = as_text(defaults.get("accelerator"))
        row["gpu_count"] = as_text(pick(defaults.get("gpu_count"), "1"))
        row["tp"] = as_text(pick(defaults.get("tp"), "1"))

        row["modality"] = "audio"
        row["input_modality"] = "text"
        row["output_modality"] = "audio"
        row["task_type"] = task_type
        row["recipe"] = profile
        row["experiment_phase"] = phase
        row["benchmark_tool"] = as_text(
            pick(defaults.get("benchmark_tool"), "vllm-omni-bench-serve")
        )
        row["load_generator"] = as_text(
            pick(defaults.get("load_generator"), DEFAULT_LOAD_GENERATOR)
        )
        row["api_endpoint"] = map_endpoint(data.get("endpoint_type"))
        row["benchmark_mode"] = "streaming"
        row["response_format"] = response_format
        row["tokenizer_override"] = tokenizer_override(model, data.get("tokenizer_id"))
        row["status"] = "valid"
        row["runtime_args"] = compose_runtime_args(
            pick(defaults.get("gpu_memory_utilization"), DEFAULT_GPU_MEM),
            defaults.get("max_num_seqs"),
            defaults.get("max_num_batched_tokens"),
        )

        dataset = as_text(pick(defaults.get("dataset"), dataset_for_task(task_type)))
        row["dataset"] = dataset
        row["locale"] = as_text(
            pick(defaults.get("locale"), locale_for(dataset, task_type))
        )
        row["concurrency"] = concurrency
        row["measured_concurrency"] = as_text(data.get("max_concurrent_requests"))

        apply_metrics(row, data, None, "3.6")
        row["short_window"] = short_window_flag(row["duration_s"])
        apply_stages(row, data)
        row["notes"] = build_notes("3.6", response_format_inferred, row["short_window"])
        apply_audio_output(
            row, data, "3.6", log_path, sample_rate, row["response_format"]
        )
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Group 3: 3.6 Athena
# ---------------------------------------------------------------------------


def build_athena(recipe_root, header, mlflow_index=None):
    """Build rows from the Athena matrix CSV and cell artifacts."""
    metadata = load_json(os.path.join(recipe_root, ATHENA_META))
    defaults = metadata.get("defaults", {})
    patterns = metadata.get("patterns", [])

    rows = []
    for source_row in read_csv_rows(os.path.join(recipe_root, ATHENA_CSV)):
        model = as_text(source_row.get("model"))
        if not model.startswith(QWEN_TTS_PREFIX):
            continue

        relative_path = os.path.normpath(as_text(source_row.get("source_file")))
        json_path = os.path.join(recipe_root, relative_path)
        data = load_json(json_path)
        json_dir = os.path.dirname(json_path)
        cell_meta = load_json(os.path.join(json_dir, "cell_meta.json"))
        run_meta = load_json(os.path.join(json_dir, "run_meta.json"))

        run_config = run_meta.get("config") or {}
        model_config = run_config.get("model") or {}
        benchmark_config = run_config.get("benchmark") or {}

        task_type = normalize_task_type(
            pick(cell_meta.get("task_type"), source_row.get("task_type"))
        )
        runtime_version = as_text(
            pick(cell_meta.get("version"), source_row.get("version"))
        )
        profile = as_text(pick(cell_meta.get("profile"), source_row.get("profile")))
        concurrency = concurrency_str(
            pick(data.get("max_concurrency"), source_row.get("concurrency"))
        )
        phase = "matrix"

        run_dir = os.path.basename(os.path.dirname(os.path.dirname(relative_path)))
        run_name = f"{run_dir}-{profile}_c{concurrency}"

        model_id = as_text(
            pick(data.get("model_id"), source_row.get("model"), cell_meta.get("model"))
        )

        pattern = match_pattern(patterns, recipe_root, json_path)
        mlflow_run_id = ""
        by_concurrency = pattern.get("mlflow_run_id_by_concurrency") or {}
        if by_concurrency:
            mlflow_run_id = as_text(by_concurrency.get(concurrency))
        if not mlflow_run_id:
            mlflow_run_id = as_text(pattern.get("mlflow_run_id"))
        deployment_uuid = as_text(
            pick(cell_meta.get("deployment_uuid"), run_meta.get("deployment_uuid"))
        )
        if not mlflow_run_id:
            mlflow_run_id = mlflow_run_id_for(
                mlflow_index, run_name, deployment_uuid, concurrency
            )

        response_format = response_format_from_extra_body(cell_meta.get("extra_body"))
        if not response_format:
            response_format = response_format_from_extra_body(
                benchmark_config.get("extra_body")
            )
        response_format_inferred = not response_format
        if not response_format:
            response_format = "wav"

        dataset = as_text(pick(cell_meta.get("dataset"), source_row.get("dataset")))
        sample_rate = pick(
            defaults.get("audio_sample_rate_hz"), DEFAULT_AUDIO_SAMPLE_RATE
        )
        log_path = find_log(json_path)

        row = new_row(header)
        row["run_key"] = "__".join(
            [
                slug(model_id),
                runtime_version,
                profile,
                task_type,
                "c" + concurrency,
                phase,
            ]
        )
        row["run_name"] = run_name
        row["timestamp_utc"] = normalize_timestamp(
            pick(run_meta.get("started_at"), data.get("date")), json_path
        )
        row["cluster"] = "athena"
        row["deployment_uuid"] = deployment_uuid
        row["mlflow_run_id"] = mlflow_run_id
        row["source_file"] = relative_path

        row["model"] = model_id
        row["runtime_version"] = runtime_version
        row["image_tag"] = strip_image_digest(cell_meta.get("image"))
        row["accelerator"] = as_text(cell_meta.get("gpu_model"))
        row["gpu_count"] = as_text(pick(cell_meta.get("gpu_count"), "1"))
        row["tp"] = as_text(pick(model_config.get("tp"), "1"))

        row["modality"] = "audio"
        row["input_modality"] = "text"
        row["output_modality"] = "audio"
        row["task_type"] = task_type
        row["recipe"] = profile
        row["experiment_phase"] = phase
        row["benchmark_tool"] = as_text(
            pick(defaults.get("benchmark_tool"), "vllm-omni-bench-serve")
        )
        row["load_generator"] = as_text(
            pick(defaults.get("load_generator"), DEFAULT_LOAD_GENERATOR)
        )
        row["api_endpoint"] = map_endpoint(data.get("endpoint_type"))
        row["benchmark_mode"] = "streaming"
        row["response_format"] = response_format
        row["tokenizer_override"] = tokenizer_override(
            model_id, data.get("tokenizer_id")
        )
        row["runtime_args"] = compose_runtime_args(
            pick(
                model_config.get("gpu_memory_utilization"),
                DEFAULT_GPU_MEM if runtime_version == "vllm-omni-3.6.0-ga" else "",
            ),
            pick(cell_meta.get("max_num_seqs"), model_config.get("max_num_seqs")),
            pick(
                cell_meta.get("max_num_batched_tokens"),
                model_config.get("max_num_batched_tokens"),
            ),
        )
        # Every included Athena point has completed == num_prompts and failed == 0.
        row["status"] = "valid"

        row["dataset"] = dataset
        row["locale"] = locale_for(dataset, task_type)
        row["concurrency"] = concurrency
        row["measured_concurrency"] = as_text(data.get("max_concurrent_requests"))

        apply_metrics(row, data, source_row, "athena")
        row["short_window"] = short_window_flag(row["duration_s"])
        apply_stages(row, data)
        row["notes"] = build_notes(
            "athena", response_format_inferred, row["short_window"]
        )
        apply_audio_output(
            row, data, "athena", log_path, sample_rate, row["response_format"]
        )
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def dashboard_repo_root():
    """Return the dashboard repository root."""
    path = os.path.dirname(os.path.abspath(__file__))
    while True:
        if os.path.isdir(os.path.join(path, "manual_runs", "scripts")):
            return path
        parent = os.path.dirname(path)
        if parent == path:
            return os.getcwd()
        path = parent


def usage():
    """Return the CLI usage text."""
    return __doc__.strip()


def parse_args(argv):
    """Parse command-line arguments into paths."""
    recipe_root = DEFAULT_RECIPE_ROOT
    output = ""
    template = ""
    mlflow_runs_json = ""

    index = 1
    while index < len(argv):
        argument = argv[index]
        if argument in ("-h", "--help"):
            print(usage())
            raise SystemExit(0)

        name = argument
        value = None
        if argument.startswith("--") and "=" in argument:
            name, value = argument.split("=", 1)
        elif argument in (
            "--recipe-root",
            "--output",
            "--template",
            "--mlflow-runs-json",
        ):
            if index + 1 >= len(argv):
                raise SystemExit(f"Missing value for {argument}")
            value = argv[index + 1]
            index += 1
        else:
            raise SystemExit(f"Unknown argument: {argument}")

        if name == "--recipe-root":
            recipe_root = value
        elif name == "--output":
            output = value
        elif name == "--template":
            template = value
        elif name == "--mlflow-runs-json":
            mlflow_runs_json = value
        else:
            raise SystemExit(f"Unknown argument: {name}")
        index += 1

    repo_root = dashboard_repo_root()
    if not output:
        output = os.path.join(repo_root, OUTPUT_REL)
    if not template:
        template = os.path.join(repo_root, TEMPLATE_REL)

    return (
        os.path.abspath(os.path.expanduser(recipe_root)),
        os.path.abspath(os.path.expanduser(output)),
        os.path.abspath(os.path.expanduser(template)),
        (
            os.path.abspath(os.path.expanduser(mlflow_runs_json))
            if mlflow_runs_json
            else ""
        ),
    )


def read_header(template_path):
    """Read the canonical header from the template CSV."""
    if not os.path.isfile(template_path):
        raise SystemExit(f"Template not found: {template_path}")
    with open(template_path, encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
    if not header:
        raise SystemExit(f"Template has no header: {template_path}")
    return header


def main(argv):
    """Build the CSV and print a validation summary."""
    recipe_root, output_path, template_path, mlflow_runs_json = parse_args(argv)
    header = read_header(template_path)
    if len(header) != 77:
        raise SystemExit(
            f"Template must have 77 columns, found {len(header)}: {template_path}"
        )

    mlflow_index = load_mlflow_index(mlflow_runs_json)
    legacy_rows = build_35(recipe_root, header)
    base_rows = build_36(recipe_root, header)
    athena_rows = build_athena(recipe_root, header, mlflow_index)
    rows = legacy_rows + base_rows + athena_rows
    if not rows:
        raise SystemExit(
            f"No benchmark rows found under {recipe_root}. Check --recipe-root."
        )

    for row in rows:
        if "Voxtral" in row.get("model", "") or "OmniVoice" in row.get("model", ""):
            raise SystemExit(
                "Out-of-scope model leaked into output: {}".format(row.get("model"))
            )

    seen = {}
    resolved_collisions = 0
    for row in rows:
        key = row.get("run_key", "")
        if key in seen:
            suffix = "__".join(
                value
                for value in (
                    slug(row.get("deployment_uuid")),
                    slug(row.get("response_format")),
                    slug(row.get("run_name")),
                )
                if value
            )
            candidate = f"{key}__{suffix}" if suffix else key
            if candidate in seen:
                raise SystemExit(f"Duplicate run_key values: {key} and {candidate}")
            row["run_key"] = candidate
            key = candidate
            resolved_collisions += 1
        seen[key] = row

    missing_required = []
    for row in rows:
        for column in REQUIRED_COLUMNS:
            if not row.get(column):
                missing_required.append((row.get("run_key", ""), column))
    if missing_required:
        raise SystemExit(
            f"Required dashboard columns are blank: {missing_required[:10]}"
        )

    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=header, extrasaction="ignore", restval=""
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in header})

    print(f"3.5 legacy rows:  {len(legacy_rows)}")
    print(f"3.6 base rows:    {len(base_rows)}")
    print(f"3.6 Athena rows:  {len(athena_rows)}")
    print(f"total rows:       {len(rows)}")
    print(f"columns:          {len(header)}")
    print(f"resolved run_key collisions:{resolved_collisions}")
    print(f"written:          {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
