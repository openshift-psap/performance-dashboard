"""Regression tests for run selection in the Overview release comparisons."""

import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard.py"


def test_overview_compares_latest_runs_for_matching_multiturn_workloads(
    tmp_path, monkeypatch, sample_csv_data
):
    current, previous = "RHAIIS-3.6-GA", "RHAIIS-3.5-GA"
    rows = []
    for version, run, timestamp, isl, prefix_tokens, prefix_count, throughput in [
        (current, "current", 200, 128, 512, 10000, 150),
        (previous, "latest", 300, 128, 512, 10000, 100),
        (previous, "older", 100, 128, 512, 10000, 1000),
        (previous, "swapped-prefix", 400, 128, 10000, 512, 2000),
        (previous, "other-prefix-count", 500, 128, 512, 512, 3000),
        (previous, "other-isl", 600, 256, 512, 10000, 4000),
        (current, "small-prefix-current", 300, 128, 256, 10000, 120),
        (previous, "small-prefix-previous", 400, 128, 256, 10000, 120),
    ]:
        for concurrency, factor in [(32, 1), (64, 2)]:
            rows.append(
                {
                    **sample_csv_data.iloc[0].to_dict(),
                    "model": "openai/gpt-oss-120b",
                    "version": version,
                    "uuid": run,
                    "guidellm_start_time_ms": timestamp,
                    "prompt toks": isl,
                    "output toks": 128,
                    "turns": 5,
                    "prefix_tokens": prefix_tokens,
                    "prefix_count": prefix_count,
                    "intended concurrency": concurrency,
                    "output_tok/sec": throughput * factor,
                    "ttft_median": 25,
                    "itl_median": 10,
                }
            )
    pd.DataFrame(rows).to_csv(tmp_path / "consolidated_dashboard.csv", index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("S3_BUCKET", raising=False)

    app = AppTest.from_file(str(DASHBOARD), default_timeout=30)
    app.query_params.update(
        {
            "section": "overview",
            "ov_pair": "Custom",
            "ov_baseline": current,
            "ov_compare": previous,
        }
    )
    app.run()
    assert not app.exception
    comparison_buttons = [
        button for button in app.button if (button.key or "").startswith("hm_cmp_H200_")
    ]
    assert len(comparison_buttons) == 2
    assert any("+50.0 %" in item.value for item in app.markdown)
    target = next(button for button in comparison_buttons if "512pt" in button.help)
    app.session_state["_hm_dlg_selected_metric"] = "Output Throughput"
    target.click().run()
    assert not app.exception
    plot = json.loads(app.get("plotly_chart")[-1].proto.spec)
    assert [trace["x"] for trace in plot["data"]] == [[32, 64], [32, 64]]
    assert [trace["y"] for trace in plot["data"]] == [[150, 300], [100, 200]]
