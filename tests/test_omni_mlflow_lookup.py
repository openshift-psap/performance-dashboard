"""Tests for the optional MLflow run-id lookup used by the Omni TTS builder."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "manual_runs" / "scripts" / "vllm-omni" / "build_omni_tts_csv.py"


def _builder_module():
    spec = importlib.util.spec_from_file_location("build_omni_tts_csv", BUILDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_builder_repo_root():
    module = _builder_module()
    assert Path(module.dashboard_repo_root()) == ROOT


def test_deployment_lookup_precedes_duplicate_run_name(tmp_path):
    runs = {
        "runs": [
            {
                "info": {"run_id": "run-a"},
                "data": {
                    "tags": {
                        "mlflow.runName": "same-name",
                        "deployment_uuid": "deployment-a",
                        "concurrency": "1",
                    },
                    "params": {},
                },
            },
            {
                "info": {"run_id": "run-b"},
                "data": {
                    "tags": {
                        "mlflow.runName": "same-name",
                        "deployment_uuid": "deployment-b",
                        "concurrency": "1",
                    },
                    "params": {},
                },
            },
        ]
    }
    path = tmp_path / "runs.json"
    path.write_text(json.dumps(runs))
    module = _builder_module()
    index = module.load_mlflow_index(str(path))

    assert module.mlflow_run_id_for(index, "same-name", "deployment-a", "1") == "run-a"
    assert module.mlflow_run_id_for(index, "same-name", "deployment-b", "1") == "run-b"
    assert module.mlflow_run_id_for(index, "same-name", "deployment-c", "1") == "run-b"
