# Omni Dashboard — Methodology Checkpoint

Date: 2026-12-01  
Branch: `omni-dashboard-dev` (`8d0fb2d`)  
Jira: https://redhat.atlassian.net/browse/PSAP-3204  
GitHub: https://github.com/openshift-psap/performance-dashboard/issues/148

This is the methodology recap for the Omni view of the performance dashboard. It records the current design decisions, not a new implementation plan.

## Data flow

```
vLLM-Omni / GuideLLM / HF ASR benchmark
        │
        ├── result JSON + server logs
        ▼
MLflow run (metrics, params, artifacts)
        │
        ▼
build_consolidated_omni_csv.py
        │
        ▼
165-column consolidated CSV
        │
        ├── local path: OMNI_CSV_PATH
        └── S3: s3://$S3_BUCKET/$S3_KEY_OMNI
                │
                ▼
        Streamlit Omni dashboard
```

MLflow is the provenance layer. The CSV is the dashboard-facing, denormalized table. The dashboard never reads MLflow metrics directly; it reads the CSV and uses MLflow only for log retrieval.

## Schema principles

- One row per benchmark point: model + runtime/version + task + dataset + concurrency/request-rate + repetition.
- 165 columns, with sparse modality-specific fields. TTS, ASR, and text metrics are blank when not applicable.
- `accelerator` is the only hardware column; exact GPU SKU belongs in `extra_json.gpu_sku`.
- `benchmark_tool` is the exact CLI/tool; `load_generator` is the dashboard-facing family (`guidellm`, `vllm-omni-bench-serve`, `offline`).
- Add new metrics to `extra_json` first. Promote to a first-class column only when a dashboard panel must filter or chart it.
- Sanitized fixtures in the repo:
  - `consolidated_dashboard_omni_template.csv` — header only.
  - `consolidated_dashboard_omni_sample.csv` — TTS/ASR/text examples.
  - `consolidated_dashboard_omni_dummy_stt.csv` — 8 ASR/STT rows across two versions, plus matching logs.
- Legacy TTS rows without a dataset are shown as `(unspecified)` by the dataset filter; the raw `dataset` field is left untouched for version matching.

## Performance Plots

- Filter band: **Accelerator → Task → Dataset → Version → Load Generator → Model → TP**.
- Task labels include modality: `TTS - Voice Clone`, `TTS - Default Voice`, `TTS - Voice Design`, `ASR / STT - Transcription`, `Text - Text generation`.
- Task selector has a help tooltip with one bullet per task.
- Model selector has a **Select All Models** checkbox; removing a model unchecks it automatically.
- Dataset options cascade from the selected tasks and default to all.
- Filter selections use stable keys. Changing an upstream filter preserves valid downstream selections and prunes only invalid ones.
- Chart controls: X-axis (`Concurrency` or `Model`), Y-axis metric, `Show concurrency up to` ceiling.
- Concurrency is not a filter; all available concurrency values for the selected data are shown.
- Chart uses `plotly_white_light`, RHAIIS trace/layout styling, and point/box/lasso selection.
- Selecting points or areas adds plot lines; **Filtered Data for Plot Lines** shows their source rows and provides **Clear comparison**.

## Compare Versions

- Baseline/comparison selectors with a swap button.
- One **task type** and one **load generator** at a time. GuideLLM, vLLM-Omni bench serve, and offline rows are never mixed.
- Models selector with Select All Models.
- All common concurrency levels are used automatically.
- Rows are matched on model, task, concurrency, load generator, TP, and accelerator. Dataset is included per task when both versions provide it.
- Output is one model-level, all-metric summary table plus CSV download. No metric selector or chart.
- Cells are the geometric mean of per-concurrency deltas, classified as Better / Flat / Worse with a 1% flat threshold and metric direction.
- Statistic selector: Mean / Median / P95 / P99 where available. Throughput, WER, RTFx, and transcription throughput remain single values.
- Version defaults prefer the most recent version as comparison and the earlier version with the longest common prefix as baseline.

## View Logs

- One run selector and one **Fetch Log** button.
- Resolution order:
  1. MLflow artifacts under `MLFLOW_LOG_ARTIFACT_PREFIX` using `mlflow_run_id`.
  2. Local `.log` files under `OMNI_LOG_DIR`, matched by run name, run ID, run-ID prefix, or deployment UUID.
  3. S3 `S3_LOGS_PREFIX<deployment_uuid>.log`.
- Prefers the full server log, then startup log, then benchmark log.
- Shows the complete selected log and provides Download Full Log.

## URL persistence

- Active section: `section` query parameter.
- Compare Versions: `cv_base`, `cv_comp`, `cv_tasks`, `cv_loadgen`, `cv_models`, `cv_stat`.
- Widget state is hydrated on first load; subsequent changes update the URL.
- Performance Plots filter selections are **not** in the URL yet.

## Tests and fixtures

- `tests/test_omni_csv.py` — 5 tests: schema/sample, placeholder metadata, demo log, dummy STT fixture, converter smoke.
- `tests/test_omni_filter_persistence.py` — 6 tests: selections survive upstream changes, invalid values are pruned, fallback to all when nothing remains.
- Full suite: **191 passed**.
- Dummy STT fixture has GuideLLM c1/c8/c32 rows plus offline WER rows for `vllm-omni-3.5-ea2` and `vllm-omni-3.6.0-ga`.

## Deferred / open

- Label filter: deferred. Omni has no `label` column; `run_name`, `notes`, and `extra_json` exist.
- Performance Plots filter URL persistence: not implemented yet.
- ISL/OSL profile, multi-turn, spec-decoding, prefix-caching, turns, and prefix-token filters: not applicable or not implemented for the current TTS/ASR focus.
- Some RHAIIS sections remain placeholders (Competitive Analysis, Trends, Cost, Energy, IntelliConfig, Pareto, Runtime Configs).
- Open questions: TP/version labeling, `locale` vs `language`, dataset identity, offline ASR chart treatment.
