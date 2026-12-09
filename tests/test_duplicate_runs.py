"""Verify how the dashboard plots and compares repeated runs."""

import json
from base64 import b64decode
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit import cache_data
from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard.py"
CURRENT = "RHAIIS-3.6-GA"
PREVIOUS = "RHAIIS-3.5-GA"
MODEL = "openai/gpt-oss-120b"
CURRENT_RUN = "current-001"
LATEST_RUN = "latest-001"
OLDER_RUN = "older-0001"


def _axis_values(values):
    # Plotly Express can serialize a numeric series as a typed array.
    if isinstance(values, dict):
        values = np.frombuffer(b64decode(values["bdata"]), dtype=values["dtype"])
    return tuple(values)


@pytest.fixture
def dashboard_runs(tmp_path, monkeypatch, sample_csv_data, request):
    rows = []
    for version, uuid, started, tput, concurrencies in [
        (CURRENT, CURRENT_RUN, 3000, 150, [32, 64, 128]),
        (PREVIOUS, LATEST_RUN, 2000, 100, [32, 64]),
        (PREVIOUS, OLDER_RUN, 1000, 300, [32, 64, 128]),
    ]:
        for concurrency in concurrencies:
            row = {
                **sample_csv_data.iloc[0].to_dict(),
                "model": MODEL,
                "version": version,
                "uuid": uuid,
                "guidellm_start_time_ms": started,
                "prompt toks": 128,
                "output toks": 128,
                "turns": 5,
                "prefix_tokens": 512,
                "prefix_count": 10000,
                "prefix_caching": "yes",
                "intended concurrency": concurrency,
                "output_tok/sec": tput * concurrency / 32,
                "ttft_median": 25,
                "itl_median": 10,
                "runtime_args": (
                    "max-num-seqs: 256; tensor-parallel-size: 1"
                    if uuid == OLDER_RUN
                    else "tensor-parallel-size: 1; max-num-seqs: 256"
                ),
            }
            rows.append(row)
            for turn in (0, 1):
                rows.append({**row, "turn_index": turn, "output_tok/sec": tput + turn})
    pd.DataFrame(rows).to_csv(tmp_path / "consolidated_dashboard.csv", index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("S3_BUCKET", raising=False)
    cache_data.clear()
    request.addfinalizer(cache_data.clear)


def test_performance_plots_split_repeated_runs_by_uuid(dashboard_runs):
    app = AppTest.from_file(str(DASHBOARD), default_timeout=30)
    app.query_params.update(
        {
            "section": "performance_plots",
            "accelerators": "H200",
            "models": MODEL,
            "versions": PREVIOUS,
            "profile": "Multi-turn",
            "multiturn_isl_osl": "128/128",
            "mt_prefix_tokens": "512",
            "mt_prefix_count": "10000",
        }
    )
    app.run()
    turns = next(widget for widget in app.multiselect if widget.label == "Turns")
    turns.set_value([5]).run()
    assert not app.exception
    aggregate = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
    assert len(aggregate) == 2
    assert {trace["meta"].rsplit("=", 1)[-1] for trace in aggregate} == {
        LATEST_RUN,
        OLDER_RUN,
    }
    assert {trace["line"]["dash"] for trace in aggregate} == {"dot"}
    assert len({trace["line"]["color"] for trace in aggregate}) == 1
    assert {trace["opacity"] for trace in aggregate} == {0.55, 1.0}
    assert {_axis_values(trace["y"]) for trace in aggregate} == {
        (100, 200),
        (300, 600, 1200),
    }

    latest_line = next(
        index
        for index, trace in enumerate(aggregate)
        if trace["meta"].endswith(LATEST_RUN)
    )
    lines = next(
        widget for widget in app.multiselect if widget.label == "Plot lines to compare"
    )
    lines.set_value([latest_line]).run()
    assert not app.exception
    selected_rows = next(
        table.value for table in app.dataframe if "uuid" in table.value.columns
    )
    assert set(selected_rows["uuid"]) == {LATEST_RUN}

    app.selectbox(key="perf_plots_x_axis").set_value("Turn (Multi-turn)").run()
    turn_concurrency = next(
        widget for widget in app.multiselect if widget.label == "Concurrency"
    )
    turn_concurrency.set_value([32]).run()
    assert not app.exception
    turn_traces = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
    assert {trace["meta"].rsplit("=", 1)[-1] for trace in turn_traces} == {
        LATEST_RUN,
        OLDER_RUN,
    }
    assert all(_axis_values(trace["x"]) == (0, 1) for trace in turn_traces)


def test_compare_versions_uses_latest_run_for_metrics_charts_and_details(
    dashboard_runs,
):
    app = AppTest.from_file(str(DASHBOARD), default_timeout=30)
    app.query_params.update(
        {
            "section": "compare_versions",
            "cv_v1": CURRENT,
            "cv_v2": PREVIOUS,
            "cv_gpu": "H200",
            "cv_profile": "Multi-turn",
        }
    )
    app.run()
    assert not app.exception
    warning = next(w.value for w in app.warning if "Multiple runs found" in w.value)
    assert f"`{OLDER_RUN}`, excluded" in warning
    assert f"`{LATEST_RUN}`, used" in warning
    metric = "Output Throughput (Geometric Mean)"
    summary = next(table.value for table in app.dataframe if metric in table.value)
    assert "(+50.0%)" in summary[metric].iloc[0]
    details = next(table.value for table in app.dataframe if "uuid" in table.value)
    assert set(details["uuid"]) == {CURRENT_RUN, LATEST_RUN}
    assert set(details["intended concurrency"]) == {32, 64}

    app.button(key="cmp_btn_0").click().run()
    assert not app.exception
    traces = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
    assert [trace["x"] for trace in traces] == [[32, 64], [32, 64]]
    assert {tuple(trace["y"]) for trace in traces} == {(150, 300), (100, 200)}
