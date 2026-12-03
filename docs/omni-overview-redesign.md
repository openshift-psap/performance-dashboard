# Omni Overview — redesign proposal

Status: proposal for review. Scope: staged TTS-only dataset (117 Qwen3-TTS
rows, 4 models, 7 runtime versions, default/B8 configs). No code changed by
this document.

## 1. What the RHAIIS Overview does

### Genuinely useful

- Frames the page as **current release vs previous release**, not a data dump.
- Three headline cards answer "is this release better?": best throughput gain,
  worst regression, win rate.
- Coverage cards answer "what did we test?": models, accelerators, release
  health.
- **Upstream parity** is a real product question: does the downstream build
  match or beat the upstream vLLM release?
- "New in this release" is a useful one-line changelog.

### Overwhelming

- Nine or more cards before the first table: 3 KPI + 3 coverage + parity
  scorecards + family cards + accelerator cards + "new in release".
- The accelerator dimension is repeated three times (parity, family, per-
  accelerator) and is mostly irrelevant for a single-H200 Omni dataset.
- Dense HTML cards with 6-9 stats each; scanning takes minutes.
- Drill-down charts duplicate Performance Plots instead of linking to it.
- Per-model parity tables are useful for the owner, not for a glance.
- There is no clear "where do I go next?" path.

Keep the release framing, one row of KPIs, coverage counts, and the upstream
parity idea. Drop the per-accelerator repetition, embedded charts, and dense
stat cards.

## 2. Current Omni Overview

Today it is four KPI tiles (rows, models, best request throughput, best audio
throughput) and a coverage table grouped by modality/task/load generator.

Problems:

- "Best throughput" can come from a short-window, CI, or legacy row, so it is
  not a fair headline.
- No release framing, no SLO answer, no "what changed".
- The coverage table is an inventory, not an insight.
- No links into the real views.

## 3. Three concepts

### Concept A — Benchmark Status Board (recommended)

```
┌──────────────────────────────────────────────────────────────────────┐
│ Omni Overview · Qwen3-TTS                       Latest: 3.6 GA       │
│ 4 models · 7 runtime versions · 117 benchmark points                 │
├───────────────┬───────────────┬────────────────┬─────────────────────┤
│ SLO knee      │ Best audio    │ 3.6 vs upstream│ Data health         │
│ c2 across     │ throughput    │ Δ throughput   │ 57/117 MLflow       │
│ 4/6 recipes  │ 43.8 audio-s/s│ +X %           │ 53 short-window     │
│ [Open plots]  │ [Open plots]  │ [Compare]      │ [Filtered data]     │
├───────────────┴───────────────┴────────────────┴─────────────────────┤
│ SLO knee by configuration  (p95 TTFP <500 ms · RTF <1 · underrun <100 ms)
│ Model              Version   Config   Knee   TTFP   RTF   Underrun   │
│ 1.7B-CustomVoice   3.6 GA    default  c2     ✅     ✅    ❌ 118 ms  │
│ 1.7B-CustomVoice   3.6 GA    B8       c2     ✅     ✅    ❌ 115 ms  │
│ 1.7B-Base          3.6 GA    default  c2     ✅     ✅    ✅ 93 ms   │
│ ...                                                                  │
│ [Open Performance Plots with these filters]                          │
├──────────────────────────────────────────────────────────────────────┤
│ Upstream parity  3.6 GA vs v0.30 · 3.6 fast1 vs v0.26               │
│ Throughput Δ · TTFP p95 Δ · RTF p95 Δ at c2/c64/c128                │
│ [Open Compare Versions]                                              │
├──────────────────────────────────────────────────────────────────────┤
│ Jump to:  [Performance Plots]  [Compare Versions]                    │
│           [Filtered Data]      [View Logs]                           │
└──────────────────────────────────────────────────────────────────────┘
```

Data: `concurrency`, `audio_ttfp_ms_p95`, `audio_rtf_p95`,
`audio_underrun_s_p95`, `audio_throughput_x`, `request_throughput_rps`,
`short_window`, `experiment_phase`, `runtime_version`, `recipe`, `mlflow_run_id`.

Pros: answers state, SLO, change, and data trust in one screen; no embedded
charts; every section links to the real view.
Cons: needs a knee calculation and a small amount of parity math.

### Concept B — Release Readiness Scorecard

```
[Release pair selector: 3.6 GA vs 3.5 | 3.6 GA vs v0.30 | ...]
[Best gain] [Worst regression] [Win rate] [Health]
[Model x version matrix: green/yellow/red cells for tput / TTFP / RTF]
[Open Compare Versions] [Open Filtered Data]
```

Data: the same audio metrics, grouped by release pair.

Pros: mirrors RHAIIS's familiar release-pair mental model.
Cons: less useful when the question is "what is the current state across all
data"; can drift back into RHAIIS-lite.

### Concept C — SLO Knee Explorer

```
[SLO knee distribution: c1 | c2 | c4 | c8 | none]
[First failing gate: underrun 4 | TTFP 1 | RTF 1 | none 2]
[Gate matrix: model/version/config x c1..c128, ✅/❌ per gate]
[Click a row -> Performance Plots at that configuration]
```

Data: p95 audio metrics at every concurrency; `short_window` as a caveat.

Pros: uniquely useful for capacity planning; not a chart preview.
Cons: hides the throughput-only story; more computation; 3.5 lacks p95
underrun, so the matrix has "not measured" cells.

## 4. Recommendation

Ship **Concept A**, with Concept C's SLO knee table as the centerpiece. It is a
true overview: one row of KPIs, one SLO table, one parity strip, and four jump
cards. It avoids RHAIIS's repetition and embedded charts while keeping the
release-parity question.

Phasing:

1. KPI tiles + SLO knee table + jump cards + data-health expander.
2. Upstream parity strip (numbers), reusing the Compare Versions pair logic.
3. Optional: knee selector (c1/c2/c4/c8) and a "first failing gate" column.

## 5. Links, not previews

Every summary section must deep-link into the real view. The filter-persistence
work adds `omni_*` query params, which makes these links possible:

| Destination       | Query params                                                                                                            |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------- |
| Performance Plots | `section=📊 Performance Plots`, `omni_models`, `omni_versions`, `omni_tasks`, `omni_datasets`, optional `omni_tp_sizes` |
| Compare Versions  | `section=⚖️ Compare Versions`, `cv_base`, `cv_comp`, `cv_tasks`, `cv_loadgen`, `cv_models`, `cv_stat`                   |
| Filtered Data     | `section=📄 Filtered Data`, the same `omni_*` filters                                                                   |
| View Logs         | `section=📋 View Logs`, `omni_models`, `omni_versions`                                                                  |

Implementation options:

- A “View” button per SLO row that sets `section` + `omni_models`/`omni_versions`
  and reruns.
- Jump cards as `st.button`s with `on_click` setting the section and params.
- Do not embed Plotly charts in Overview. If a chart is needed, link to
  Performance Plots with the filters and metric preselected.

Config-specific rows (default vs B8) currently have no recipe filter. Add an
optional `omni_recipes` param and a small "Config" filter, or land on the
model/version and rely on the chart's dash/dot styles.

## 6. Implementation plan

Replace `_overview(df)` with:

- `_overview_kpis(df)` — compute:
  - `view = df[df["experiment_phase"] != "ci"]`
  - SLO knee per `(model, runtime_version, recipe, task_type, dataset)`:
    largest `concurrency` where all measured p95 gates pass
    (`audio_ttfp_ms_p95 < 500`, `audio_rtf_p95 < 1.0`,
    `audio_underrun_s_p95 < 0.1`); treat blank gate values as "not measured".
  - Best audio throughput from `short_window == false` rows.
  - Data health: rows, MLflow coverage, short-window count, stage coverage.
- `_overview_slo_table(view)` — compact table: model, version, config, knee,
  TTFP/RTF/underrun pass icons, first failing gate. Cap at one row per
  configuration; sort by model/version/config. Add a "View in Performance
  Plots" action.
- `_overview_parity(df)` — two release-pair summaries: 3.6 GA vs v0.30 and
  3.6 fast1 vs v0.26. Compute geometric-mean throughput delta and p95
  TTFP/RTF/underrun deltas at c2/c64/c128 for common model/task/dataset/config.
  Link to Compare Versions. Phase 1 can show pair cards without numbers.
- `_overview_jump_cards()` — four cards with deep links.
- `_overview_data_health(df)` — collapsed expander: rows by phase, MLflow
  coverage, short-window rows, stage coverage, missing fields.

Constants: `SLO_TTFP_P95_MS = 500`, `SLO_RTF_P95 = 1.0`,
`SLO_UNDERRUN_P95_S = 0.1`.

No new data is required for Phase 1. Everything is in the 77-column CSV.
Phase 2 parity needs only existing columns; no new collection.

## 7. Open questions

1. Is the headline release 3.6 GA, 3.6 fast1, or both?
2. Should the SLO table show default and B8 as separate rows, or only the
   recommended config?
3. Is the SLO knee fixed at the protocol's c2, or should it be computed per
   configuration and displayed as c1/c2/c4/none?
4. For 3.5 rows, p95 underrun is not measured. Show "not measured", or exclude
   legacy rows from the SLO table?
5. Upstream pairs: confirm 3.6 GA vs v0.30 and 3.6 fast1 vs v0.26.
6. Should data health be a visible strip or a collapsed expander?
7. Do we add a Config/recipe filter now, or land deep links on model/version
   only?
