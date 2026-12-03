# Omni TTS CSV — column source map

Status: implementation spec for the first staged rollout.

Scope: **Qwen3-TTS only**, streaming `/v1/audio/speech`. No ASR, chat-completions,
or realtime rows yet. One row per benchmark point.

Output files:

| File                                                         | Purpose                                                       |
| ------------------------------------------------------------ | ------------------------------------------------------------- |
| `datasets/omni/consolidated_dashboard_omni.csv`              | Populated local data (do not commit; contains deployment IDs) |
| `datasets/omni/consolidated_dashboard_omni_tts_template.csv` | Header-only 77-column template for this staged schema         |

The combined staged CSV is **77 columns = 49 run/core columns + 28
audio-output columns**.

The legacy `datasets/omni/consolidated_dashboard_omni_template.csv` remains the
165-column schema for the older converter and fixtures.

## Input inventory

| Group      | Source                                                                                                              | Expected rows |
| ---------- | ------------------------------------------------------------------------------------------------------------------- | ------------: |
| 3.5 legacy | `results/3.5/benchmark_results.csv` + the raw JSON named by `json_file`                                             |            60 |
| 3.6 base   | `results/3.6/ci/ci_qwen3_tts_base_c1.json`, `results/3.6/qwen3-tts-base-36ga/saturation/saturation_c*.json`         |             9 |
| 3.6 Athena | `results/athena/benchmark_results.csv` (Qwen3-TTS CustomVoice rows) + `results/athena/<run>/<profile>/cell_c*.json` |            48 |
| **Total**  |                                                                                                                     |       **117** |

Athena has six Qwen3-TTS recipes × 8 concurrency points: 3.6 GA default,
3.6 GA B8, 3.6 fast-1 default, v0.30 default, v0.30 B8, v0.26 default.

Excluded: Voxtral rows (unsupported in streaming WAV), OmniVoice rows, and all
ASR/chat/realtime data. Paths are relative to the benchmark recipe checkout.

## Source keys

| Key    | Meaning                                                                                          |
| ------ | ------------------------------------------------------------------------------------------------ |
| `d`    | Raw vLLM-Omni bench result JSON for the cell (`cell_c*.json`, `saturation_c*.json`, `ci_*.json`) |
| `cm`   | `cell_meta.json` in the same directory as `d` (Athena only)                                      |
| `rm`   | `run_meta.json` in the same directory as `d` (Athena only)                                       |
| `v`    | `validation.json` in the same directory as `d` (Athena only)                                     |
| `r`    | Source CSV row (`benchmark_results.csv` from 3.5 or Athena)                                      |
| `meta` | `results/3.6/consolidated_dashboard_omni_metadata.json` defaults/patterns                        |
| `log`  | Bench log in the same directory as `d` (`cell_c*.log`)                                           |

Precedence: `d` → `cm` → `rm` → `v` → `r` → `meta` → derived/default.

## Column map

### Identity (7)

| Column            | Source                | Rule                                                                                                                                                                                                                                                                                                              |
| ----------------- | --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `run_key`         | derived               | `slug(model) + "__" + runtime_version + "__" + recipe + "__" + task_type + "__c" + concurrency + "__" + experiment_phase`. Must be unique across all rows.                                                                                                                                                        |
| `run_name`        | `r` / `meta`          | 3.5: `legacy-3.5-{model}-{task_type}-{version}-c{C}`. 3.6 base: `meta.run_name_template` or `qwen3-tts-base-36ga_saturation_c{C}` / `qwen3-tts-base-ci`. Athena: `{run_dir}-{profile}_c{C}` (e.g. `customvoice-36ga-default_c64`).                                                                                |
| `timestamp_utc`   | `r` / `d` / `rm`      | 3.5: `r.timestamp`. 3.6 base: `d.date` (`YYYYMMDD-HHMMSS`) or file mtime. Athena: `rm.started_at`. Normalize to ISO 8601 UTC.                                                                                                                                                                                     |
| `cluster`         | `r` / `meta` / `cm`   | Use a short project label (`hera` or `athena`), not a hostname.                                                                                                                                                                                                                                                   |
| `deployment_uuid` | `cm` / `meta`         | Athena: `cm.deployment_uuid`. 3.6 base: pattern `deployment_uuid`. 3.5: blank. Local-only field.                                                                                                                                                                                                                  |
| `mlflow_run_id`   | `meta` / MLflow cache | 3.6 base: by-concurrency mapping in `meta`. Athena: GA default/B8 from the local consolidated metadata; the other four recipes are filled from the optional `--mlflow-runs-json` cache, matched by run name or `(deployment_uuid, concurrency)`. 3.5: blank (legacy runs were not logged to the Omni experiment). |
| `source_file`     | derived               | Path to `d` relative to the recipe checkout.                                                                                                                                                                                                                                                                      |

### Model / runtime (7)

| Column            | Source                                                | Rule                                                                                                                                                                                                                                                                                                                                                   |
| ----------------- | ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `model`           | `d.model_id` / `r.model` / `meta.model`               | HuggingFace model ID.                                                                                                                                                                                                                                                                                                                                  |
| `runtime_version` | `r.version` / `meta.runtime_version` / `cm.version`   | Canonical label (`vllm-omni-3.5-ea2`, `vllm-omni-3.6.0-ga`, `vllm-omni-3.6-fast1`, `vllm-omni-v0.30.0`, `vllm-omni-v0.26.0`).                                                                                                                                                                                                                          |
| `image_tag`       | `r.image_tag` / `meta.image_tag` / `cm.image`         | Image ref; split `@sha256:` into tag + digest if needed.                                                                                                                                                                                                                                                                                               |
| `accelerator`     | `r.accelerator` / `meta.accelerator` / `cm.gpu_model` | GPU family, e.g. `H200`.                                                                                                                                                                                                                                                                                                                               |
| `gpu_count`       | `meta.gpu_count` / `cm.gpu_count`                     | 1 for all current rows.                                                                                                                                                                                                                                                                                                                                |
| `tp`              | `r.tp` / `meta.tp`                                    | 1 for all current Qwen3-TTS rows.                                                                                                                                                                                                                                                                                                                      |
| `runtime_args`    | `r.runtime_args` / `meta` / `cm` / `rm`               | Resolved deployment args for the hover: `gpu-mem=...; max-seqs=...; max-batched-tokens=...`. 3.5: source `runtime_args` (usually blank). 3.6 base: metadata `gpu_memory_utilization` (inferred `{"0":0.3,"1":0.3}` when absent), `max_num_seqs`, `max_num_batched_tokens`. Athena: `cell_meta`/`run_meta` values. Do not include the deploy YAML path. |

### Task / protocol (13)

| Column               | Source                                                                      | Rule                                                                                                                                            |
| -------------------- | --------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `modality`           | derived                                                                     | `audio`.                                                                                                                                        |
| `input_modality`     | derived                                                                     | `text`.                                                                                                                                         |
| `output_modality`    | derived                                                                     | `audio`.                                                                                                                                        |
| `task_type`          | `r.task_type` / `meta.task_type`                                            | Normalize `custom_voice` → `default_voice`.                                                                                                     |
| `recipe`             | `r.profile` / `cm.profile`                                                  | Output column is `recipe`; source metadata still calls it `profile`. 3.5 and 3.6 base: `default`. Athena: `default` or `b8`.                    |
| `experiment_phase`   | derived                                                                     | 3.5: `legacy`. 3.6 base: `ci` for the CI file, `saturation` for the ladder. Athena: `matrix`.                                                   |
| `benchmark_tool`     | `r.benchmark_tool` / derived                                                | 3.5: source value (`vllm-bench-serve`). 3.6: `vllm-omni-bench-serve`.                                                                           |
| `load_generator`     | derived                                                                     | `vllm-omni-bench-serve` for all rows so 3.5 and 3.6 compare in one series.                                                                      |
| `api_endpoint`       | `d.endpoint_type` / `r`                                                     | Map `openai-audio-speech` → `/v1/audio/speech`. All current rows use this endpoint.                                                             |
| `benchmark_mode`     | derived                                                                     | `streaming` (all current rows have TTFP/underrun).                                                                                              |
| `response_format`    | `cm.extra_body` / `rm.config.benchmark.extra_body` / `meta.extra_body_json` | Parse `response_format`. Explicit `wav` for Athena. 3.6 base and 3.5 have no explicit value: use `wav` (server default) and note it in `notes`. |
| `tokenizer_override` | derived                                                                     | `true` if `d.tokenizer_id != model`. All Qwen3-TTS rows are `false`.                                                                            |
| `status`             | `v.ok` / derived                                                            | `valid` for every included row. Excluded/failed rows do not enter this CSV.                                                                     |

### Workload (7)

| Column                 | Source                                 | Rule                                                                                                                                                                                                                                                                                                                     |
| ---------------------- | -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `dataset`              | `r.dataset` / `meta.dataset` / derived | 3.5: `seed-tts` for `voice_clone`, `seed-tts-text` for `default_voice`. 3.6 base: `seed-tts`. Athena: `seed-tts-text`.                                                                                                                                                                                                   |
| `locale`               | `meta.locale` / derived                | `en` for `seed-tts` voice-clone rows; blank for text-only datasets.                                                                                                                                                                                                                                                      |
| `num_prompts`          | `d.num_prompts` / `r.num_prompts`      | Measured request count.                                                                                                                                                                                                                                                                                                  |
| `request_rate`         | `d.request_rate` / `r.request_rate`    | `inf` for all current rows.                                                                                                                                                                                                                                                                                              |
| `concurrency`          | `d.max_concurrency` / `r.concurrency`  | Configured `--max-concurrency`.                                                                                                                                                                                                                                                                                          |
| `measured_concurrency` | `d.max_concurrent_requests`            | Observed maximum; blank if absent.                                                                                                                                                                                                                                                                                       |
| `short_window`         | derived                                | `true` when `duration_s < 30`; `false` otherwise. The 30 s minimum is the matrix protocol's steady-state gate. The 3.5 legacy runs used only 100 prompts, so many high-concurrency legacy points fall below it; that is a workload-size artifact, not a failed run. Current counts: 53 flagged = 41 legacy 3.5 + 12 3.6. |

### Outcome (8)

| Column                   | Source                                          | Rule                                |
| ------------------------ | ----------------------------------------------- | ----------------------------------- |
| `duration_s`             | `d.duration` / `r.total_duration_s`             | Measured wall-clock seconds.        |
| `successful_requests`    | `d.completed` / `r.successful_requests`         | Completed requests.                 |
| `errored_requests`       | `d.failed` / `r.errored_requests`               | Failed requests.                    |
| `e2el_ms_mean`           | `d.mean_e2el_ms` / `r.e2el_mean`                | End-to-end latency, ms.             |
| `e2el_ms_median`         | `d.median_e2el_ms` / `r.e2el_median`            | End-to-end latency, ms.             |
| `e2el_ms_p95`            | `d.p95_e2el_ms` / `r.e2el_p95`                  | End-to-end latency, ms.             |
| `e2el_ms_p99`            | `d.p99_e2el_ms` / `r.e2el_p99`                  | End-to-end latency, ms.             |
| `request_throughput_rps` | `d.request_throughput` / `r.request_throughput` | Completed requests per wall-second. |

### Stage / system (6)

| Column                | Source                  | Rule                                                                      |
| --------------------- | ----------------------- | ------------------------------------------------------------------------- |
| `stage_0_ttft_ms_p50` | `d.stage_durations_p50` | Key `0` or the first stage name. Blank when the JSON has `{}`.            |
| `stage_0_ttft_ms_p95` | —                       | Current bench JSON emits p50/p99 only; leave blank until a run emits p95. |
| `stage_1_ttft_ms_p50` | `d.stage_durations_p50` | Key `1` or the second stage name. Blank when absent.                      |
| `stage_1_ttft_ms_p95` | —                       | Blank (same reason).                                                      |
| `transfer_tx_ms_p50`  | `d.stage_durations_p50` | Transfer/stage-gap key if present. Blank otherwise.                       |
| `transfer_tx_ms_p95`  | —                       | Blank (same reason).                                                      |

### Notes (1)

| Column  | Source  | Rule                                                                                                                          |
| ------- | ------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `notes` | derived | Short provenance: `response_format inferred` for 3.5/3.6 base; `short_window` when duration < 30 s; endpoint/version caveats. |

### Audio output (28)

| Column                          | Source                                                  | Rule                                                                          |
| ------------------------------- | ------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `audio_ttfp_ms_mean`            | `d.mean_audio_ttfp_ms` / `r.audio_ttfp_mean`            | First-audio latency, ms.                                                      |
| `audio_ttfp_ms_median`          | `d.median_audio_ttfp_ms` / `r.audio_ttfp_median`        | ms.                                                                           |
| `audio_ttfp_ms_p95`             | `d.p95_audio_ttfp_ms` / `r.audio_ttfp_p95`              | ms.                                                                           |
| `audio_ttfp_ms_p99`             | `d.p99_audio_ttfp_ms` / `r.audio_ttfp_p99`              | ms.                                                                           |
| `audio_rtf_mean`                | `d.mean_audio_rtf` / `r.audio_rtf_mean`                 | Ratio; <1 is faster than real time.                                           |
| `audio_rtf_median`              | `d.median_audio_rtf` / `r.audio_rtf_median`             | Ratio.                                                                        |
| `audio_rtf_p95`                 | `d.p95_audio_rtf` / `r.audio_rtf_p95`                   | Ratio.                                                                        |
| `audio_rtf_p99`                 | `d.p99_audio_rtf` / `r.audio_rtf_p99`                   | Ratio.                                                                        |
| `audio_duration_s_mean`         | `d.mean_audio_duration_s` / `r.audio_duration_mean`     | Generated audio duration, s.                                                  |
| `audio_duration_s_median`       | `d.median_audio_duration_s` / `r.audio_duration_median` | s.                                                                            |
| `audio_duration_s_p95`          | `d.p95_audio_duration_s` / `r.audio_duration_p95`       | s; 3.5 may be blank.                                                          |
| `audio_duration_s_p99`          | `d.p99_audio_duration_s` / `r.audio_duration_p99`       | s.                                                                            |
| `audio_underrun_s_mean`         | `d.mean_audio_underrun_s` / `r.audio_underrun_mean`     | Max delivery gap, s; streaming only.                                          |
| `audio_underrun_s_median`       | `d.median_audio_underrun_s` / `r.audio_underrun_median` | s.                                                                            |
| `audio_underrun_s_p95`          | `d.p95_audio_underrun_s` / `r.audio_underrun_p95`       | s; 3.5 may be blank.                                                          |
| `audio_underrun_s_p99`          | `d.p99_audio_underrun_s` / `r.audio_underrun_p99`       | s.                                                                            |
| `audio_throughput_x`            | `d.audio_throughput` / `r.audio_throughput`             | Audio seconds per wall-second.                                                |
| `audio_output_duration_s_total` | `d.total_audio_duration_s` / `r.audio_duration_total`   | Sum of generated audio, s.                                                    |
| `audio_frames_total`            | `d.total_audio_frames`                                  | Total PCM samples; blank for 3.5.                                             |
| `audio_sample_rate_hz`          | `meta.audio_sample_rate_hz` / derived                   | 24000 for Qwen3-TTS WAV.                                                      |
| `audio_continuity_ok_rate`      | `log`                                                   | Last `Streaming continuity OK rate: X%` line divided by 100. Blank if no log. |
| `num_audio_ttfp_samples`        | `d.num_audio_ttfp_samples`                              | Valid TTFP sample count; blank for 3.5.                                       |
| `num_audio_rtf_samples`         | `d.num_audio_rtf_samples`                               | Valid RTF sample count; blank for 3.5.                                        |
| `missing_audio_duration_count`  | `d.missing_audio_duration_count`                        | Requests with no derivable duration; blank when absent.                       |
| `audio_channels`                | derived                                                 | `1` (mono) for WAV/PCM.                                                       |
| `audio_bits_per_sample`         | derived                                                 | `16` for PCM/WAV.                                                             |
| `audio_codec`                   | derived                                                 | `pcm_s16le` for `wav`/`pcm`; blank for unknown.                               |
| `audio_underrun_threshold_s`    | derived                                                 | `0.1` (bench default; env `VLLM_OMNI_BENCH_AUDIO_CONTINUITY_THRESHOLD_S`).    |

## Config naming

`recipe=b8` (source field `profile`) is the upstream Qwen3-TTS high-concurrency deploy profile
(`qwen3_tts_high_concurrency_mrv2_single_gpu.yaml`), where the Code2Wav decoder
batch size is 8. It also sets stage-0 `max_num_seqs=128` and stage-1
`max_num_seqs=32`. It is not a vLLM `--max-num-seqs=8` flag. The dashboard
shows the resolved `runtime_args` (`gpu-mem`, `max-seqs`,
`max-batched-tokens`), not the source profile label.

## Provenance phases

`experiment_phase` is provenance only and is not displayed in the dashboard:

- `ci` — single c1 smoke run (10 measured prompts); excluded from Performance Plots.
- `saturation` — c1–c128 ladder for the 3.6 base rows.
- `matrix` — six-recipe Athena matrix.
- `legacy` — 3.5 data.

## Dashboard MLflow link

The dashboard turns `mlflow_run_id` into the same kind of hyperlink RHAIIS uses:

```
{MLFLOW_BASE_URL}/#/experiments/{OMNI_MLFLOW_EXPERIMENT_ID}/runs/{run_id}/artifacts?workspace={MLFLOW_WORKSPACE}
```

`MLFLOW_BASE_URL` falls back to `MLFLOW_TRACKING_URI`; `OMNI_MLFLOW_EXPERIMENT_ID`
is read from the environment (no experiment ID is baked into the repo). Set
`MLFLOW_WORKSPACE` when the experiment lives under a named workspace. The link appears as a **View Run 🧪** column in Filtered Data.

The optional `--mlflow-runs-json` input is a saved response from
`POST /api/2.0/mlflow/runs/search` for the experiment. It lets the builder fill
run IDs that are not present in the local metadata files without making the
build depend on network access.

## Validation checks

1. Header is exactly 77 columns in the order above.
2. Row count is 117: 60 (3.5) + 9 (3.6 base) + 48 (Athena Qwen3-TTS).
3. `run_key` is non-empty and unique.
4. Required dashboard columns are non-empty: `model`, `task_type`, `benchmark_tool`,
   `load_generator`, `concurrency`, `accelerator`, `runtime_version`, `dataset`,
   `modality`, `input_modality`, `output_modality`.
5. `successful_requests + errored_requests == num_prompts` for every row.
6. Audio metric columns are non-empty for every row; stage columns may be blank.
7. No Voxtral or OmniVoice model appears.
8. All 57 3.6 rows have `mlflow_run_id`; all 60 3.5 rows leave it blank.
9. `runtime_args` is populated for all 57 3.6 rows and blank for all 60 3.5
   rows; no `deploy-config=` text appears.
