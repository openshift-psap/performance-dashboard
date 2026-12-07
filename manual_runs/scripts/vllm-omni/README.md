# vLLM-Omni Manual Runs

Scripts for turning manual vLLM-Omni benchmark artifacts into the Omni
dashboard CSV.

## Scripts

| Script                           | Purpose                                                                                                                                        |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `build_omni_tts_csv.py`          | Build the staged 77-column TTS dashboard CSV from the 3.5 legacy, 3.6 base, and 3.6 Athena results.                                            |
| `build_consolidated_omni_csv.py` | Build the older 165-column consolidated schema used by the legacy converter.                                                                   |
| `extract_mlflow_runs.py`         | Optional MLflow export/backfill helper. Writes `runs.json` so the CSV builder can attach MLflow links when the benchmark files have no run ID. |

The dashboard reads the finished CSV; it does not import these scripts.

## Manual workflow

```text
1. vllm bench serve        -> result JSONs          (no MLflow ID)
2. export_athena_csv.py    -> raw benchmark CSV     (no MLflow ID)
3. log_to_mlflow.py        -> MLflow runs           (IDs live only in MLflow)
4. extract_mlflow_runs.py  -> runs.json             (IDs copied locally)
5. build_omni_tts_csv.py   -> dashboard CSV         (IDs joined into rows)
6. dashboard / S3          -> MLflow links + logs
```

`extract_mlflow_runs.py` is kept as executable documentation for the manual
backfill step. Future runs can avoid it by writing the ID mapping during the
MLflow upload step.

## Build the staged TTS CSV

```bash
python3 manual_runs/scripts/vllm-omni/build_omni_tts_csv.py \
  --recipe-root ~/omni-perf-benchmark-recipe \
  --output datasets/omni/consolidated_dashboard_omni.csv
```

Optional MLflow backfill:

```bash
export MLFLOW_TRACKING_URI='<mlflow tracking uri>'
export MLFLOW_WORKSPACE='<workspace>'
export MLFLOW_TRACKING_USERNAME='<username>'
export MLFLOW_TRACKING_PASSWORD='<password>'

python3 manual_runs/scripts/vllm-omni/extract_mlflow_runs.py \
  --experiment-id <experiment-id> \
  --name-regex '<run-name-regex>' \
  --artifact-pattern 'results/*.json' \
  --artifact-pattern 'logs/*.log' \
  --output-dir ~/Downloads/mlflow-extract

python3 manual_runs/scripts/vllm-omni/build_omni_tts_csv.py \
  --recipe-root ~/omni-perf-benchmark-recipe \
  --mlflow-runs-json ~/Downloads/mlflow-extract/runs.json \
  --output datasets/omni/consolidated_dashboard_omni.csv
```

## Build the legacy schema

```bash
python3 manual_runs/scripts/vllm-omni/build_consolidated_omni_csv.py \
  --omni-json path/to/omni-json/ \
  --legacy-csv path/to/legacy-benchmark_results.csv \
  --output datasets/omni/consolidated_dashboard_omni_legacy.csv
```

Add `--metadata-json PATH` when you have defaults or pattern overrides to supply.

See `docs/omni-dashboard.md` for the schema, dashboard sections, and deployment
configuration.

## Requirements

- Python 3.9+
- `mlflow` only for `extract_mlflow_runs.py`
- `pandas`/`streamlit` only for running the dashboard
