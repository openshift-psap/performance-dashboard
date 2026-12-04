"""Tests for the consolidated Omni dashboard CSV schemas and converter."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES_DIR = ROOT / "manual_runs" / "scripts" / "vllm-omni" / "templates"
TEMPLATE = TEMPLATES_DIR / "consolidated_dashboard_omni_template.csv"
TTS_TEMPLATE = TEMPLATES_DIR / "consolidated_dashboard_omni_tts_template.csv"
CONVERTER = (
    ROOT / "manual_runs" / "scripts" / "vllm-omni" / "build_consolidated_omni_csv.py"
)

REQUIRED = {"model", "task_type", "benchmark_tool", "load_generator"}


def _metadata_file(tmp_path):
    path = tmp_path / "metadata.json"
    path.write_text(
        json.dumps(
            {
                "defaults": {
                    "source_format": "vllm-omni-bench-json",
                    "runtime": "vllm-omni",
                    "benchmark_tool": "vllm-omni-bench-serve",
                    "load_generator": "vllm-omni-bench-serve",
                    "task_type": "voice_clone",
                    "dataset": "seed-tts",
                    "modality": "audio",
                    "input_modality": "text",
                    "output_modality": "audio",
                    "audio_sample_rate_hz": 24000,
                    "gpu_count": 1,
                    "tp": 1,
                }
            }
        )
    )
    return path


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
            str(_metadata_file(tmp_path)),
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


def test_asr_distinct_measurements_without_run_id(tmp_path):
    input_csv = tmp_path / "asr.csv"
    input_csv.write_text(
        "model,wer,timestamp_utc,dataset,language,benchmark_tool,load_generator\n"
        "example/asr-1b,10.0,2026-01-01T00:00:00Z,librispeech,en,asr-bench,asr-bench\n"
        "example/asr-1b,12.0,2026-01-01T00:00:00Z,librispeech,en,asr-bench,asr-bench\n"
    )
    output = tmp_path / "consolidated.csv"
    template = tmp_path / "template.csv"

    subprocess.run(
        [
            sys.executable,
            str(CONVERTER),
            "--asr-csv",
            str(input_csv),
            "--metadata-json",
            str(_metadata_file(tmp_path)),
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
    assert len(rows) == 2
    assert len({row["run_name"] for row in rows}) == 2


def test_asr_exact_replays_still_deduplicate(tmp_path):
    input_csv = tmp_path / "asr.csv"
    input_csv.write_text(
        "model,wer,timestamp_utc,dataset,language,benchmark_tool,load_generator\n"
        "example/asr-1b,10.0,2026-01-01T00:00:00Z,librispeech,en,asr-bench,asr-bench\n"
        "example/asr-1b,10.0,2026-01-01T00:00:00Z,librispeech,en,asr-bench,asr-bench\n"
    )
    output = tmp_path / "consolidated.csv"
    template = tmp_path / "template.csv"

    subprocess.run(
        [
            sys.executable,
            str(CONVERTER),
            "--asr-csv",
            str(input_csv),
            "--metadata-json",
            str(_metadata_file(tmp_path)),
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
    assert rows[0]["run_name"].startswith("asr-example/asr-1b-librispeech-en-")


def test_legacy_distinct_measurements_without_json_file(tmp_path):
    legacy_csv = tmp_path / "legacy.csv"
    legacy_csv.write_text(
        "model,version,concurrency,request_rate,task_type,request_throughput\n"
        "example/tts-1b,v1,1,inf,voice_clone,1.0\n"
        "example/tts-1b,v1,1,inf,voice_clone,2.0\n"
    )
    output = tmp_path / "consolidated.csv"
    template = tmp_path / "template.csv"

    subprocess.run(
        [
            sys.executable,
            str(CONVERTER),
            "--legacy-csv",
            str(legacy_csv),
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
    assert len(rows) == 2
    assert len({row["run_name"] for row in rows}) == 2


def test_legacy_latency_percentile_distinguishes_rows(tmp_path):
    legacy_csv = tmp_path / "legacy.csv"
    legacy_csv.write_text(
        "model,version,concurrency,request_rate,task_type,audio_ttfp_p95\n"
        "example/tts-1b,v1,1,inf,voice_clone,100\n"
        "example/tts-1b,v1,1,inf,voice_clone,200\n"
    )
    output = tmp_path / "consolidated.csv"
    template = tmp_path / "template.csv"

    subprocess.run(
        [
            sys.executable,
            str(CONVERTER),
            "--legacy-csv",
            str(legacy_csv),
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
    assert len(rows) == 2
    assert len({row["run_name"] for row in rows}) == 2


def test_legacy_exact_replays_without_json_file_deduplicate(tmp_path):
    legacy_csv = tmp_path / "legacy.csv"
    legacy_csv.write_text(
        "model,version,concurrency,request_rate,task_type,request_throughput\n"
        "example/tts-1b,v1,1,inf,voice_clone,1.0\n"
        "example/tts-1b,v1,1,inf,voice_clone,1.0\n"
    )
    output = tmp_path / "consolidated.csv"
    template = tmp_path / "template.csv"

    subprocess.run(
        [
            sys.executable,
            str(CONVERTER),
            "--legacy-csv",
            str(legacy_csv),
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


def _asr_metadata_file(tmp_path):
    path = tmp_path / "asr-metadata.json"
    path.write_text(
        json.dumps(
            {
                "asr_defaults": {
                    "runtime_version": "asr-runtime-v1",
                    "dataset": "librispeech",
                    "cluster": "hera",
                    "benchmark_tool": "asr-bench",
                    "load_generator": "asr-bench",
                }
            }
        )
    )
    return path


def test_legacy_distinct_json_files_are_preserved(tmp_path):
    legacy_csv = tmp_path / "legacy.csv"
    legacy_csv.write_text(
        "model,version,concurrency,request_rate,json_file,task_type\n"
        "example/tts-1b,v1,1,inf,a.json,voice_clone\n"
        "example/tts-1b,v1,1,inf,b.json,voice_clone\n"
    )
    output = tmp_path / "consolidated.csv"
    template = tmp_path / "template.csv"

    subprocess.run(
        [
            sys.executable,
            str(CONVERTER),
            "--legacy-csv",
            str(legacy_csv),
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
    assert len(rows) == 2
    assert {row["benchmark_run_id"] for row in rows} == {"a.json", "b.json"}


def test_asr_defaults_survive_missing_source_columns(tmp_path):
    input_csv = tmp_path / "asr.csv"
    input_csv.write_text("model,wer\nexample/asr-1b,10.0\n")
    output = tmp_path / "consolidated.csv"
    template = tmp_path / "template.csv"

    subprocess.run(
        [
            sys.executable,
            str(CONVERTER),
            "--asr-csv",
            str(input_csv),
            "--metadata-json",
            str(_asr_metadata_file(tmp_path)),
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

    row = _read_csv(output)[0]
    assert row["runtime_version"] == "asr-runtime-v1"
    assert row["dataset"] == "librispeech"
    assert row["cluster"] == "hera"


def test_asr_offline_run_is_not_labeled_as_benchmark_tool(tmp_path):
    input_csv = tmp_path / "asr.csv"
    input_csv.write_text("model,wer,benchmark_tool\nexample/asr-1b,10.0,asr-bench\n")
    output = tmp_path / "consolidated.csv"
    template = tmp_path / "template.csv"

    subprocess.run(
        [
            sys.executable,
            str(CONVERTER),
            "--asr-csv",
            str(input_csv),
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

    row = _read_csv(output)[0]
    assert row["benchmark_tool"] == "asr-bench"
    assert row["load_generator"] == "offline"


def test_legacy_configuration_distinguishes_rows(tmp_path):
    legacy_csv = tmp_path / "legacy.csv"
    legacy_csv.write_text(
        "model,version,concurrency,request_rate,task_type,request_throughput,tp\n"
        "example/tts-1b,v1,1,inf,voice_clone,1.0,1\n"
        "example/tts-1b,v1,1,inf,voice_clone,1.0,2\n"
    )
    output = tmp_path / "consolidated.csv"
    template = tmp_path / "template.csv"

    subprocess.run(
        [
            sys.executable,
            str(CONVERTER),
            "--legacy-csv",
            str(legacy_csv),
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
    assert len(rows) == 2
    assert len({row["run_name"] for row in rows}) == 2


def test_asr_numeric_zero_is_not_replaced_by_default(tmp_path):
    input_json = tmp_path / "asr.json"
    input_json.write_text(
        json.dumps(
            {
                "model": "example/asr-1b",
                "wer": 10.0,
                "wer_ci_lower": 0,
                "wer_ci_upper": 2,
            }
        )
    )
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"asr_defaults": {"wer_ci_lower": 2}}))
    output = tmp_path / "consolidated.csv"
    template = tmp_path / "template.csv"

    subprocess.run(
        [
            sys.executable,
            str(CONVERTER),
            "--asr-json",
            str(input_json),
            "--metadata-json",
            str(metadata),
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

    row = _read_csv(output)[0]
    assert row["wer_ci_lower"] == "0"


if __name__ == "__main__":
    pytest.main([__file__])
