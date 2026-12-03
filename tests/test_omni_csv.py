"""Tests for the consolidated Omni dashboard CSV schemas and converter."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OMNI_DIR = ROOT / "datasets" / "omni"
TEMPLATE = OMNI_DIR / "consolidated_dashboard_omni_template.csv"
TTS_TEMPLATE = OMNI_DIR / "consolidated_dashboard_omni_tts_template.csv"
METADATA = OMNI_DIR / "consolidated_dashboard_omni_metadata.example.json"
CONVERTER = ROOT / "manual_runs" / "scripts" / "build_consolidated_omni_csv.py"

REQUIRED = {"model", "task_type", "benchmark_tool", "load_generator"}


def _read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _header(path):
    with path.open(newline="") as handle:
        return next(csv.reader(handle))


def test_legacy_template_schema():
    header = _header(TEMPLATE)
    assert len(header) == 165
    assert len(set(header)) == 165
    assert "gpu_model" not in header
    assert REQUIRED.issubset(header)
    assert "extra_json" in header
    assert "stage_metrics_json" in header


def test_tts_template_schema():
    header = _header(TTS_TEMPLATE)
    assert len(header) == 77
    assert len(set(header)) == 77
    assert REQUIRED.issubset(header)
    assert "recipe" in header
    assert "profile" not in header
    for column in (
        "run_key",
        "num_prompts",
        "response_format",
        "audio_ttfp_ms_p95",
        "audio_rtf_p95",
        "audio_underrun_s_p95",
    ):
        assert column in header


def test_converter_smoke(tmp_path):
    result = {
        "model_id": "example/tts-1b",
        "max_concurrency": 1,
        "num_prompts": 2,
        "request_throughput": 1.0,
        "completed": 2,
        "failed": 0,
        "mean_audio_rtf": 0.1,
        "mean_audio_ttfp_ms": 100.0,
        "audio_throughput": 10.0,
        "total_audio_duration_s": 4.0,
        "total_audio_frames": 96000,
    }
    json_path = tmp_path / "result.json"
    json_path.write_text(json.dumps(result))
    output = tmp_path / "consolidated.csv"
    template = tmp_path / "template.csv"

    subprocess.run(
        [
            sys.executable,
            str(CONVERTER),
            "--omni-json",
            str(json_path),
            "--metadata-json",
            str(METADATA),
            "--output",
            str(output),
            "--template",
            str(template),
        ],
        check=True,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    rows = _read_csv(output)
    assert len(rows) == 1
    row = rows[0]
    assert row["model"] == "example/tts-1b"
    assert row["load_generator"] == "vllm-omni-bench-serve"
    assert row["task_type"] == "voice_clone"
    assert row["concurrency"] == "1"
    assert row["model"] and row["benchmark_tool"]
    assert len(_header(template)) == 165


if __name__ == "__main__":
    pytest.main([__file__])
