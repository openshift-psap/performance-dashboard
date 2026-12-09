"""Regression tests for Pareto's cascading filters and latest sweep."""

import json
from pathlib import Path

import pandas as pd
from streamlit import cache_data
from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard.py"
BASE = "RHAIIS-3.6-GA"
VARIANT = "RHAIIS-3.6-GA-bad"
OTHER_VERSION = "RHAIIS-3.6-fast2"
MODEL = "openai/gpt-oss-120b"
OTHER_MODEL = "meta-llama/Llama-3.3-70B-Instruct"
OUTPUT = "Output Tokens/sec/GPU"


def test_pareto_preserves_selections_and_plots_the_latest_run(
    tmp_path, monkeypatch, sample_csv_data, request
):
    points = pd.DataFrame(
        [
            (MODEL, BASE, "H200", 1000, 1000, "base", 1000, 1, 40),
            (MODEL, VARIANT, "MI355X", 512, 2048, "old", 1000, 1, 40),
            (MODEL, VARIANT, "MI355X", 512, 2048, "old", 1000, 4, 90),
            (MODEL, VARIANT, "MI355X", 512, 2048, "new", 2000, 1, 60),
            (MODEL, VARIANT, "MI355X", 512, 2048, "new", 2000, 2, 120),
            (MODEL, VARIANT, "MI355X", 512, 2048, "new", 2000, 2, 120),
            (OTHER_MODEL, OTHER_VERSION, "H200", 1000, 1000, "other", 1000, 1, 50),
        ],
        columns=[
            "model",
            "version",
            "accelerator",
            "prompt toks",
            "output toks",
            "uuid",
            "guidellm_start_time_ms",
            "intended concurrency",
            "output_tok/sec",
        ],
    )
    data = points.assign(
        **sample_csv_data.iloc[0].drop(points.columns, errors="ignore").to_dict()
    )
    data["total_tok/sec"] = 2 * points["output_tok/sec"]
    data["intended concurrency"] = points["intended concurrency"].astype(float)
    data.to_csv(tmp_path / "consolidated_dashboard.csv", index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("S3_BUCKET", raising=False)

    cache_data.clear()
    request.addfinalizer(cache_data.clear)
    app = AppTest.from_file(str(DASHBOARD), default_timeout=30)
    app.query_params.update(
        {
            "section": "pareto",
            "par_model": MODEL,
            "par_versions": VARIANT,
            "par_profile": "512/2048",
            "par_hw": "MI355X",
            "par_tput": OUTPUT,
        }
    )
    app.run()

    def assert_preferred_filters():
        assert not app.exception
        assert app.multiselect(key="pareto_version_select").value == [VARIANT]
        assert app.selectbox(key="pareto_isl_osl_select").value == "512/2048"
        assert app.selectbox(key="pareto_hw_select").value == "MI355X"
        assert app.selectbox(key="pareto_throughput_metric").value == OUTPUT

    assert_preferred_filters()
    charts = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
    assert len(charts) == 2
    for chart, comparison in zip(charts, ("End-to-End Latency", "Interactivity")):
        assert len(chart["data"]) == 1
        assert chart["data"][0]["name"] == f"{VARIANT} | MI355X (TP=1)"
        assert chart["data"][0]["y"] == [60, 120]
        assert chart["data"][0]["text"] == ["1", "2"]
        assert chart["layout"]["title"]["text"] == (
            f"Output Token Throughput per GPU vs. {comparison}"
        )
        assert [
            annotation["text"] for annotation in chart["layout"]["annotations"]
        ] == [
            "gpt-oss-120b\u2003\u2003|\u2003\u2003ISL/OSL: 512/2048",
            "Numbers on points = number of concurrent requests.",
        ]
        assert chart["layout"]["annotations"][0]["font"] == {"size": 16, "weight": 700}

    models = "pareto_model_select"
    app.multiselect(key=models).set_value([MODEL, OTHER_MODEL]).run()
    assert_preferred_filters()

    app.multiselect(key=models).set_value([OTHER_MODEL]).run()
    assert app.multiselect(key="pareto_version_select").value == [OTHER_VERSION]
    assert app.selectbox(key="pareto_throughput_metric").value == OUTPUT
    app.multiselect(key=models).set_value([MODEL]).run()
    assert_preferred_filters()

    app.sidebar.button(key="nav_🏠 Overview").click().run()
    app.sidebar.button(key="nav_🔄 Pareto Tradeoff Analysis").click().run()
    assert_preferred_filters()

    versions = "pareto_version_select"
    app.multiselect(key=versions).set_value([]).run()
    assert app.multiselect(key=versions).value == []
    app.run()
    assert app.multiselect(key=versions).value == []
