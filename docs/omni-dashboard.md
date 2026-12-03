# Omni Dashboard

The Omni dashboard is a separate view in the performance dashboard for benchmarks whose input and/or output is audio. It covers:

- **Speech-out (TTS)**: audio TTFP, RTF, underrun, audio throughput, continuity
- **Speech-in (ASR)**: WER, RTFx, transcription throughput
- **Text**: TTFT, TPOT, ITL, E2EL, token throughput
- **Future modalities**: image/video/omni rows can be added without changing the dashboard

The dashboard is a _view_ over the same metrics pipeline. It does not change collection or any other dashboard.

## Schema size and endpoint coverage — research memo (2026-12-02)

Status: **proposed, not final** — for engineering review.

### Why this memo

Two questions came up while merging the 3.5 and 3.6 Omni benchmark data:

1. Does audio output need its own CSV, since TTS can be benchmarked through several endpoints (including chat completions)?
2. Why does the Omni consolidated CSV have 165 columns when the RHAIIS dashboard CSV has 56?

Short answers: one table with an endpoint dimension is enough — a separate audio-output file is not required. The 165 count comes from five metric families stacked side by side, most of them carrying 5–11 percentile columns per metric. This memo records the endpoint coverage and the column math so we can decide how to split the schema.

### Endpoint coverage

The vLLM-Omni bench client registers several OpenAI-compatible backends. For the Seed-TTS datasets, the client explicitly accepts these backend families and rejects others:

| Endpoint                                                        | Bench backend                                                           | Used for                              | Metrics populated                                                                                                            | Metrics absent                                       |
| --------------------------------------------------------------- | ----------------------------------------------------------------------- | ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| `POST /v1/audio/speech`                                         | `openai-audio-speech`                                                   | TTS                                   | Audio TTFP, RTF, duration, underrun, frames, audio throughput, E2EL                                                          | TTFT/TPOT/ITL, output tokens (always 0)              |
| `POST /v1/chat/completions`                                     | `openai-chat-omni`                                                      | TTS / omni chat                       | Text TTFT, TPOT, ITL, output tokens, token throughput **and** audio TTFP, RTF, duration                                      | — (both families populate)                           |
| `WS /v1/realtime`                                               | `openai-realtime-duplex`, `openai-realtime-tts`, `openai-realtime-chat` | Streaming conversation / realtime TTS | Per-response duplex TTFT/TTFP, client TTFT/TTFP, client RTF, busy RTF, stall ratio, stream TTFP/RTF, session and turn counts | One-shot request latency in the same sense           |
| `POST /v1/audio/transcriptions`                                 | ASR harness                                                             | Speech-in / transcription             | WER, WER CI, RTFx, transcription throughput, input audio duration                                                            | Audio-output metrics                                 |
| `POST /v1/completions`, `POST /v1/chat/completions` (text only) | `openai`, `openai-chat`                                                 | Text → text                           | TTFT, TPOT, ITL, token throughput                                                                                            | Audio metrics. This is RHAIIS scope, not Omni scope. |

The important consequence: **the endpoint does not decide the schema; the output modality does.** A chat-completions TTS run produces both text and audio metrics in the same result JSON. An audio-speech run produces only audio metrics. A separate CSV per endpoint would duplicate identity columns and make cross-endpoint comparison harder.

### Evidence from the bench source

- `vllm_omni/benchmarks/patch/patch.py` — Seed-TTS backend validation accepts `openai-audio-speech`, `openai-chat-omni`, `openai-realtime-duplex`, `openai-realtime-tts`, and `openai-realtime-chat`.
- `async_request_openai_chat_omni_completions` — sends `POST /v1/chat/completions` with `stream: true`, and sets `modalities: ["text", "audio"]` for Seed-TTS requests.
- `async_request_openai_audio_speech` — sends `POST /v1/audio/speech`; the response is audio only.
- `vllm_omni/metrics/definitions.py` — defines the audio metric names and their mean/median/std/percentile aggregations.
- `vllm_omni/benchmarks/metrics/metrics.py` — defines the text and audio result fields, including `num_ttft_samples`, `num_audio_ttfp_samples`, and the per-stage metric struct.
- `vllm_omni/benchmarks/duplex_session_metrics.py` — defines the realtime/duplex response and stream metrics.

Observed in a real `openai-audio-speech` result JSON:

- Audio keys: `mean_`, `median_`, `p50_`, `p95_`, `p99_` for `audio_ttfp_ms`, `audio_rtf`, `audio_duration_s`, `audio_underrun_s`, plus `audio_throughput`, `total_audio_duration_s`, `total_audio_frames`, `num_audio_ttfp_samples`, `num_audio_rtf_samples`.
- Text keys: `num_ttft_samples` is nonzero, but there is **no** `mean_ttft_ms`, `mean_tpot_ms`, or `mean_itl_ms`; `total_output_tokens` and `output_throughput` are 0. Audio-speech has no text output.
- A chat-completions audio run would additionally carry the text TTFT/TPOT/ITL keys.

### Column count: RHAIIS vs Omni

RHAIIS `consolidated_dashboard.csv` has **56 columns**: 27 identity/workload columns plus 29 text metrics. It is long and narrow: one row per GuideLLM point, one metric family.

The Omni consolidated CSV has **165 columns**:

| Group                         | Columns | Contents                                                                                   |
| ----------------------------- | ------: | ------------------------------------------------------------------------------------------ |
| Core identity/config/workload |      60 | model, runtime, image, deployment UUID, MLflow IDs, dataset, concurrency, task, provenance |
| Text metrics                  |      43 | token counts, TTFT/TPOT/ITL/E2EL, token throughput                                         |
| Speech-out metrics            |      33 | audio TTFP/RTF/duration/underrun/throughput/continuity                                     |
| ASR metrics                   |       8 | WER, WER CI, RTFx, transcription throughput                                                |
| Stage/system                  |      16 | stage TTFT/gen-time, transfer, GPU                                                         |
| Extra                         |       5 | quality, extra_json, notes, source_file                                                    |

Most of the width is percentile columns. Each metric stores 5–11 statistics:

| Metric family        | Statistic columns |
| -------------------- | ----------------: |
| `ttft_ms_*`          |                 9 |
| `tpot_ms_*`          |                 6 |
| `itl_ms_*`           |                 6 |
| `e2el_ms_*`          |                11 |
| `audio_ttfp_ms_*`    |                 9 |
| `audio_rtf_*`        |                 9 |
| `audio_duration_s_*` |                 5 |
| `audio_underrun_s_*` |                 5 |

The table is sparse by design: a TTS row fills roughly 40 of 165 columns, a text row fills a different ~45, and an offline ASR row fills ~10. RHAIIS does not have this problem because it only carries text metrics.

### Reduction proposal

Four changes take the working table from 165 to roughly 46 + metric files:

1. **Text → text is RHAIIS scope, not Omni.** Drop the 31 token-generation columns (`prompt_tokens_*`, `output_tokens_*`, `ttft_ms_*`, `tpot_ms_*`, `itl_ms_*`, token throughput). Keep `e2el_ms_*` and `request_throughput_rps`; TTS and ASR both need them.
2. **Keep four statistics per metric: mean, median, p95, p99.** `median` and `p50` are the same number; keeping both was redundant. Drop `std`, `p25`, `p50`, `p75`, `p90`. This takes speech-out from 28 statistic columns to 16.
3. **GPU metrics stay in Grafana.** Drop `gpu_util_*`, `gpu_mem_used_mean_mb`, `gpu_power_mean_w`, `gpu_temp_max_c` from the CSV.
4. **Config columns become one `runtime_args` column**, the way RHAIIS displays launch args. Drop `gpu_memory_utilization`, `max_num_seqs`, `max_num_batched_tokens`, and `resolved_config_json` as separate columns.

**Current staged rollout:** one 77-column CSV = 49 run/core columns (identity 7,
model/runtime 7, task/protocol 13, workload 7, outcome 8, stage 6, notes 1) +
28 audio-output columns. `runtime_args` carries `gpu-mem`, `max-seqs`, and
`max-batched-tokens`. Performance Plots no longer show the recipe or
experiment-phase labels; hover shows the resolved runtime args, and legend
labels end at `dataset | TP`.

The 46-column split below remains the future target.

Proposed file set:

| File                    |                        Columns | Purpose                                                                                                                                                                                                                                                          |
| ----------------------- | -----------------------------: | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `omni_runs.csv`         |                         **46** | One row per benchmark point. Identity (7) + model/runtime (6) + protocol (11) + workload (7) + outcome (8) + stage (6) + notes (1). Used by filters, charts, and Filtered Data.                                                                                  |
| `omni_audio_output.csv` | **22 core / 30 with coverage** | `run_key` + audio-output metrics. 22 core, or 30 including the 8 coverage/format fields.                                                                                                                                                                         |
| `omni_text_output.csv`  |                         **34** | `run_key` + text-output metrics: sample counts (3), token counts (8), TTFT/TPOT/ITL (12), token throughput (2), ASR quality (8), join key (1). Offline ASR fills only the WER/RTFx block; online ASR and chat-completions TTS also fill the token/latency block. |
| `omni_run_config.csv`   |                         **20** | 1 join key + 19 provenance/config fields. Loaded only by View Logs and Runtime Server Configs, not by Filtered Data.                                                                                                                                             |

Column math: 46 runs + 30 audio + 34 text + 20 config = **130 columns total**, but no single view loads all four. A TTS view loads 46 + 30 + 20 = 96; an ASR view loads 46 + 34 + 20 = 100; Filtered Data loads runs + one metric file only (76 or 80).

### `omni_runs.csv` — 46 columns

- **Identity (7):** `run_key`, `run_name`, `timestamp_utc`, `repetition`, `cluster`, `deployment_uuid`, `mlflow_run_id`
- **Model/runtime (6):** `model`, `runtime_version`, `image_tag`, `accelerator`, `gpu_count`, `tp`
- **Task/protocol (11):** `task_type`, `recipe`, `experiment_phase`, `output_modality`, `benchmark_tool`, `load_generator`, `api_endpoint`, `benchmark_mode`, `response_format`, `tokenizer_override`, `status`
- **Workload (7):** `dataset`, `locale`, `num_prompts`, `request_rate`, `concurrency`, `measured_concurrency`, `short_window`
- **Outcome (8):** `duration_s`, `successful_requests`, `errored_requests`, `e2el_ms_{mean,median,p95,p99}` (4), `request_throughput_rps`
- **Stage (6):** `stage_0_ttft_ms_{p50,p95}` (2), `stage_1_ttft_ms_{p50,p95}` (2), `transfer_tx_ms_{p50,p95}` (2)
- **Notes (1):** `notes`

7 + 6 + 11 + 7 + 8 + 6 + 1 = **46**.

### `omni_audio_output.csv` — 22 core + 8 coverage = 30

- `run_key` (1)
- `audio_ttfp_ms_{mean,median,p95,p99}` (4)
- `audio_rtf_{mean,median,p95,p99}` (4)
- `audio_duration_s_{mean,median,p95,p99}` (4)
- `audio_underrun_s_{mean,median,p95,p99}` (4)
- `audio_throughput_x` (1)
- `audio_output_duration_s_total` (1)
- `audio_frames_total` (1)
- `audio_sample_rate_hz` (1)
- `audio_continuity_ok_rate` (1)
- Coverage: `num_audio_ttfp_samples`, `num_audio_rtf_samples`, `audio_skipped_requests`, `missing_audio_duration_count`, `audio_channels`, `audio_bits_per_sample`, `audio_codec`, `audio_underrun_threshold_s` (8)

1 + 4 + 4 + 4 + 4 + 1 + 1 + 1 + 1 + 1 = **22 core**; + 8 coverage = **30**.

### `omni_text_output.csv` — 34

- `run_key` (1)
- `num_ttft_samples`, `num_tpot_samples`, `num_itl_samples` (3)
- `prompt_tokens_{requested,total,mean,p99}` (4)
- `output_tokens_{requested,total,mean,p99}` (4)
- `ttft_ms_{mean,median,p95,p99}` (4)
- `tpot_ms_{mean,median,p95,p99}` (4)
- `itl_ms_{mean,median,p95,p99}` (4)
- `output_token_throughput`, `total_token_throughput` (2)
- `wer`, `wer_ci_lower`, `wer_ci_upper` (3)
- `rtfx`, `transcription_throughput_utterances_s`, `audio_input_duration_s_total`, `normalization`, `language` (5)

1 + 3 + 4 + 4 + 4 + 4 + 4 + 2 + 3 + 5 = **34**.

### `omni_run_config.csv` — 20

`run_key`, `namespace`, `deployment_pod_name`, `mlflow_parent_run_id`, `mlflow_experiment_id`, `model_revision`, `runtime`, `vllm_version`, `vllm_omni_version`, `image_digest`, `runtime_args`, `extra_body_json`, `tokenizer_id`, `dataset_path`, `dataset_split`, `num_warmups`, `turns`, `benchmark_tool_version`, `benchmark_backend`, `status_reason`.

1 join key + 19 provenance/config fields = **20**.

### How the files join

```mermaid
erDiagram
    omni_runs ||--o| omni_audio_output : "run_key"
    omni_runs ||--o| omni_text_output : "run_key"
    omni_runs ||--|| omni_run_config : "run_key"

    omni_runs {
        string run_key PK
        string model
        string runtime_version
        string recipe
        string task_type
        string output_modality
        string api_endpoint
        string benchmark_mode
        int concurrency
        int measured_concurrency
    }
    omni_audio_output {
        string run_key FK
        float audio_ttfp_ms_p95
        float audio_rtf_p95
        float audio_underrun_s_p95
        float audio_throughput_x
    }
    omni_text_output {
        string run_key FK
        float ttft_ms_p95
        float tpot_ms_p95
        float wer
        float rtfx
    }
    omni_run_config {
        string run_key FK
        string runtime_args
        string extra_body_json
        string tokenizer_id
    }
```

Join rules:

- `omni_runs` is the spine: exactly one row per benchmark point.
- `omni_audio_output` has 0 or 1 row per run; present when the run produces audio (TTS through any endpoint).
- `omni_text_output` has 0 or 1 row per run; present when the run produces text (ASR, or chat-completions TTS).
- `omni_run_config` has exactly 1 row per run.
- A chat-completions TTS run joins to **both** metric files with the same `run_key`.

```
run R1 (audio-speech TTS)   runs 1 ── 1 audio_output ── 1 run_config
                                  └── 0 text_output

run R2 (chat TTS)           runs 1 ── 1 audio_output ── 1 run_config
                                  └── 1 text_output

run R3 (ASR)                runs 1 ── 0 audio_output ── 1 run_config
                                  └── 1 text_output
```

```python
runs = pd.read_csv("omni_runs.csv")
audio = pd.read_csv("omni_audio_output.csv")
text = pd.read_csv("omni_text_output.csv")
config = pd.read_csv("omni_run_config.csv")

tts = runs.merge(audio, on="run_key", how="left")
asr = runs.merge(text, on="run_key", how="left")
full = runs.merge(audio, on="run_key", how="left") \
           .merge(text, on="run_key", how="left") \
           .merge(config, on="run_key", how="left")
```

Filtered Data should not show all 46 runs columns either. A task-aware preset of ~14 columns keeps the table readable:

- TTS: model, runtime_version, recipe, dataset, concurrency, audio TTFP p95, audio RTF p95, audio underrun p95, audio throughput, E2EL p95, duration, successful, errored, status.
- ASR: model, runtime_version, dataset, language, WER, RTFx, transcription throughput, input audio duration, duration, status.

The full column set stays available behind a “show all columns” toggle and the CSV download.

### Open questions for review

1. Is text → text definitively out of scope for Omni? This memo assumes yes.
2. Star split (`runs` + metric files + join on `run_key`) versus one wide CSV with a curated Filtered Data view? The split keeps every file near 50 columns; the wide file keeps the current loader unchanged.
3. Keep p99 as the outlier diagnostic, or restrict to mean/median/p95?
4. Should chat-completions TTS text metrics be stored in `text_output`, or omitted because pure TTS comparison is audio-only?
5. Should stage metrics live in `omni_runs` (joined into every view), or be duplicated into each metric file?
6. Does Filtered Data need a per-task column preset and a “show all columns” toggle?

---

## Data sources

| Mode  | Location                                                                        |
| ----- | ------------------------------------------------------------------------------- |
| Local | `datasets/omni/consolidated_dashboard_omni.csv`                                 |
| S3    | `s3://$S3_BUCKET/$S3_KEY_OMNI` (default key: `consolidated_dashboard_omni.csv`) |

Included in the repo:

| File                                                              | Purpose                                                                                 |
| ----------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `datasets/omni/consolidated_dashboard_omni_template.csv`          | Header-only 165-column template                                                         |
| `datasets/omni/consolidated_dashboard_omni_sample.csv`            | Sanitized TTS, ASR (HF harness), audio-to-text (GuideLLM), and text example rows        |
| `datasets/omni/consolidated_dashboard_omni_dummy_stt.csv`         | 8 sanitized ASR/STT test rows across two versions (GuideLLM c1/c8/c32 plus offline WER) |
| `datasets/omni/logs/dummy-stt-*.log`                              | Matching sanitized STT server logs for View Logs                                        |
| `datasets/omni/consolidated_dashboard_omni_metadata.example.json` | Example defaults for the converter                                                      |

The sample uses only `example/...` models and `demo` metadata. Do not commit production hostnames, deployment IDs, MLflow IDs, private image digests, or credentials.

## Dummy STT test data

`datasets/omni/consolidated_dashboard_omni_dummy_stt.csv` exercises the ASR/STT path without a real run:

- Model `example/asr-2b`, versions `vllm-omni-3.5-ea2` and `vllm-omni-3.6.0-ga`.
- GuideLLM online rows at concurrency 1, 8, and 32 with RTFx, transcription throughput, and E2EL Mean/Median/P95/P99.
- Offline WER rows for both versions using the HF ASR leaderboard harness.
- Matching logs under `datasets/omni/logs/` for View Logs.

Run the dashboard against it with:

```bash
OMNI_CSV_PATH=datasets/omni/consolidated_dashboard_omni_dummy_stt.csv \
OMNI_LOG_DIR=datasets/omni/logs \
streamlit run dashboard.py
```

To test STT alongside TTS data, concatenate the dummy rows with another consolidated CSV that has the same 165-column header.

## Row granularity

One row per benchmark point:

```
model + runtime/version + task + dataset + concurrency/request_rate + repetition
```

Blanks are allowed for fields that do not apply to a modality. The dashboard filters on `modality`, `task_type`, and `load_generator`; never compare rows across task types without checking the metric semantics.

## Required columns

Every row must have:

- `model`
- `task_type`
- `benchmark_tool`
- `load_generator`

Online TTS/text rows must also have `concurrency`. Offline ASR rows may leave `concurrency` blank because the leaderboard-style evaluation has no concurrency axis.

`benchmark_tool` is the exact CLI/tool; `load_generator` is the dashboard-facing family:

| `load_generator`          | Typical `benchmark_tool` |
| ------------------------- | ------------------------ |
| `guidellm`                | `guidellm`               |
| `vllm-omni-bench-serve`   | `vllm-omni bench serve`  |
| `hf-open-asr-leaderboard` | HF ASR harness           |

## Column groups

### Core

`schema_version`, `source_format`, `timestamp_utc`, `run_name`, `benchmark_run_id`, `repetition`, `mlflow_run_id`, `mlflow_parent_run_id`, `mlflow_experiment_id`, `cluster`, `namespace`, `deployment_uuid`, `deployment_pod_name`, `grafana_dashboard_uid`, `model`, `model_revision`, `runtime`, `runtime_version`, `vllm_version`, `vllm_omni_version`, `image_tag`, `image_digest`, `accelerator`, `gpu_count`, `tp`, `pp`, `dp`, `modality`, `input_modality`, `output_modality`, `task_type`, `benchmark_tool`, `benchmark_tool_version`, `load_generator`, `dataset`, `dataset_path`, `dataset_split`, `locale`, `num_prompts`, `num_utterances`, `request_rate`, `concurrency`, `measured_concurrency`, `num_warmups`, `turns`, `prefix_tokens`, `prefix_count`, `prefix_caching`, `spec_decoding`, `request_type`, `extra_body_json`, `runtime_args`, `env_vars_json`, `max_num_seqs`, `max_num_batched_tokens`, `duration_s`, `successful_requests`, `errored_requests`, `benchmark_start_ms`, `benchmark_end_ms`

`accelerator` is the only hardware column. Put an exact GPU SKU in `extra_json.gpu_sku` if it ever matters; do not add a second hardware column.

`load_generator` may be blank for offline accuracy-only rows (for example, the HF ASR leaderboard); `benchmark_tool` still identifies the scorer. The dashboard displays those rows as `offline` rather than treating the scorer as a load generator.

### Text

Prompt/output token means and P99, `ttft_ms_*`, `tpot_ms_*`, `itl_ms_*`, `e2el_ms_*`, `request_throughput_rps`, `output_token_throughput`, `total_token_throughput`.

### Speech out

`audio_ttfp_ms_*`, `audio_rtf_*`, `audio_duration_s_*`, `audio_underrun_s_*`, `audio_throughput_x`, `audio_output_duration_s_total`, `audio_frames_total`, `audio_sample_rate_hz`, `audio_continuity_ok_rate`.

### ASR

`wer`, `wer_ci_lower`, `wer_ci_upper`, `rtfx`, `transcription_throughput_utterances_s`, `audio_input_duration_s_total`, `normalization`, `language`.

### Stage / system

`stage_0_ttft_ms_*`, `stage_1_ttft_ms_*`, `stage_0_gen_time_ms_*`, `stage_1_gen_time_ms_*`, `transfer_tx_ms_*`, `stage_metrics_json`, optional `gpu_util_*`, `gpu_mem_used_mean_mb`, `gpu_power_mean_w`, `gpu_temp_max_c`.

### Extensibility

`quality_metric`, `quality_value`, `extra_json`, `notes`, `source_file`.

**Rule:** add new metrics to `extra_json` first. Promote a field to a first-class column only when a dashboard panel needs to filter or chart it. This keeps the schema stable and avoids one-off columns.

## Build the CSV

```bash
python manual_runs/scripts/build_consolidated_omni_csv.py \
  --metadata-json datasets/omni/consolidated_dashboard_omni_metadata.example.json \
  --omni-json path/to/omni-json/ \
  --asr-csv path/to/asr-results.csv \
  --output datasets/omni/consolidated_dashboard_omni.csv
```

Inputs:

- `--omni-json` — vLLM-Omni `bench serve --save-result` JSON file/dir/glob (repeatable)
- `--asr-csv` / `--asr-json` — optional ASR results (repeatable)
- `--legacy-csv` — optional legacy benchmark CSV
- `--metadata-json` — optional defaults/pattern overrides
- `--template` — optional path to write the header-only template

The converter prints a JSON summary with row counts, modality/task breakdown, and required-field blanks.

## Extract runs from MLflow

`manual_runs/scripts/extract_mlflow_runs.py` pulls run metadata and selected artifacts into a local folder. Credentials and the tracking server come from the environment; nothing is hardcoded.

```bash
export MLFLOW_TRACKING_URI=https://mlflow.example.com
export MLFLOW_WORKSPACE=my-workspace
export MLFLOW_TRACKING_USERNAME=...
export MLFLOW_TRACKING_PASSWORD=...

python manual_runs/scripts/extract_mlflow_runs.py \
  --experiment-id <experiment-id> \
  --name-regex '^my-benchmark-run_.*_c[0-9]+$' \
  --artifact-pattern 'results/*.json' \
  --artifact-pattern 'logs/*.log' \
  --output-dir ~/Downloads/mlflow-runs
```

Outputs:

- `runs.json` — full run records
- `runs_summary.csv` — flattened `param.*`, `metric.*`, and `tag.*` columns
- `manifest.json` — selection, downloaded files, skipped files, errors
- `artifacts/<run>/` — downloaded files, artifact paths preserved

Use `--dry-run` to preview the selection, `--run-id` for specific runs, `--skip-artifacts` for metadata only, and `--max-artifact-mb` to guard against large logs.

## Dashboard layout

The Omni view uses the same grouped sidebar navigation as RHAIIS. **Overview is the default page** and shows headline metrics plus a coverage table, with no filter panel.

**Performance Plots**:

- A horizontal RHAIIS-style filter band under a `Filter Your Data` section header: Accelerator → Task → Dataset → Version → Load Generator + Model → TP. Task labels include modality (`TTS - Voice Clone`, `ASR / STT - Transcription`, `Text - Text generation`), so there is no separate Input/Output filter. A help tooltip explains each task. The model selector includes a **Select All Models** checkbox. Dataset options cascade from the selected tasks and default to all, with legacy rows shown as `(unspecified)`. Concurrency is not filtered here; charts include every available concurrency value for the selected data.
- `Select X-Axis`: `Concurrency` or `Model`.
- `Select Y-Axis`: request/audio/token throughput, audio RTF/TTFP/underrun, text TTFT/TPOT/ITL/E2EL, WER, RTFx, or transcription throughput.
- `Show concurrency up to` ceiling.
- One Plotly line chart using the RHAIIS `plotly_white_light` template, markers, right-side legend, height 560, and RHAIIS margins.
- Clicking points, or box/lasso-selecting an area, adds plot lines to the comparison.
- A **Filtered Data for Plot Lines** section shows the source rows for the selected lines, with a **Clear comparison** button.

**Compare Versions**:

- Baseline and comparison version selectors with a swap button, plus task-type, load-generator, model, and statistic selectors. The model selector includes a **Select All Models** checkbox. All common concurrency levels are used automatically.
- Only one load generator is compared at a time. GuideLLM, vLLM-Omni bench serve, and offline rows are never mixed.
- The task selector cascades into model and metric options, so TTS and ASR/STT tasks are compared separately rather than mixed. Labels are modality-explicit: `TTS - Voice Clone`, `TTS - Default Voice`, `TTS - Voice Design`, `ASR / STT - Transcription`, `Text - Text generation`.
- A RHAIIS-style context title (GPU / task / dataset), a **Comparing:** line, and a “How are these calculated?” popover.
- Matches rows on model, task type, concurrency, load generator, TP, and accelerator. Dataset is included when both versions carry it.
- A model-level summary table with 🟢 Better / 🟡 Flat / 🔴 Worse cells. Each cell is the geometric mean of per-concurrency deltas.
- A Statistic selector (Mean / Median / P95 / P99 where available) applies to the table columns. Throughput, WER, RTFx, and transcription throughput remain single values.
- One summary table plus a CSV download; no separate metric selector or chart.
- The active section and Compare Versions selections are stored in the URL (`section`, `cv_base`, `cv_comp`, `cv_tasks`, `cv_loadgen`, `cv_models`, `cv_stat`), so a copied link restores them.

**Filtered Data** uses the same numbered filters and adds a CSV download. Other RHAIIS sections remain visible and show a placeholder until they are implemented.

**View Logs** selects a run and fetches its log. Source priority:

1. **MLflow artifacts** — when `MLFLOW_TRACKING_URI` and the row's `mlflow_run_id` are available. The artifact prefix defaults to `logs` (`MLFLOW_LOG_ARTIFACT_PREFIX`).
2. **Local log directory** — `OMNI_LOG_DIR` (default `datasets/omni/logs`), matched by `run_name`, `mlflow_run_id`, or `deployment_uuid`.
3. **S3** — `S3_LOGS_BUCKET` + `S3_LOGS_PREFIX` (default `logs/`), keyed by `deployment_uuid`.

Omni automatically picks the full server log, falling back to the startup log or benchmark log. The view always shows the complete log, and **Download Full Log** downloads it.

## Metric notes

- TTS RTF: lower is better; `<1.0` is faster than real time. `audio_rtf_p95 > 1.0` is the first sign the tail is no longer real-time.
- Audio TTFP: first audio packet latency, not text TTFT.
- Audio underrun: simulated playback gap; `>0` indicates silent gaps. Common SLO: `<100 ms`.
- ASR RTFx: audio-seconds processed per wall-second; higher is better.
- ASR WER: lower is better; report the normalization and dataset split.
- Per-token metrics (TTFT/TPOT/ITL) are text-output metrics. Pure TTS rows have no text output tokens, so those fields are blank; use audio TTFP for first-output latency.
