"""Regression tests for the Performance Plots label filter."""

import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard_taxonomy import DEFAULT_LABEL, decode_version_label_pairs

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard.py"


def _query_label_pairs(app):
    value = app.query_params["version_labels"]
    # Older AppTest versions wrap even a single URL parameter in a list.
    if isinstance(value, list):
        (value,) = value
    return decode_version_label_pairs(value)


def test_adding_a_release_selects_its_default_label(
    tmp_path, monkeypatch, sample_csv_data
):
    ga, fast, labeled_only = "RHAIIS-3.6-GA", "RHAIIS-3.6-fast2", "RHAIIS-3.6-fast3"
    versions = [
        ga,
        f"{ga}-tuned",
        fast,
        f"{fast}-experimental",
        f"{labeled_only}-tuned",
    ]
    rows = pd.concat(
        [sample_csv_data.iloc[[0]].assign(version=version) for version in versions],
        ignore_index=True,
    )
    rows["model"] = "openai/gpt-oss-120b"
    rows["uuid"] = [f"run-{index}" for index in rows.index]
    rows.to_csv(tmp_path / "consolidated_dashboard.csv", index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("S3_BUCKET", raising=False)

    app = AppTest.from_file(str(DASHBOARD), default_timeout=30)
    app.query_params.update({"section": "performance_plots", "versions": ga})
    app.run()
    assert not app.exception

    app.checkbox(key="show_label_filter").check().run()
    assert _query_label_pairs(app) == [(ga, DEFAULT_LABEL)]

    labels_key = "version_labels_filter_0"
    tuned_key = json.dumps((ga, "tuned"), separators=(",", ":"))
    app.multiselect(key=labels_key).set_value([tuned_key]).run()

    versions_key = "versions_filter_0"
    app.multiselect(key=versions_key).set_value([ga, fast]).run()
    expected = [(ga, "tuned"), (fast, DEFAULT_LABEL)]
    assert not app.exception
    assert [
        tuple(json.loads(key)) for key in app.multiselect(key=labels_key).value
    ] == expected
    assert set(_query_label_pairs(app)) == set(expected)

    app.multiselect(key=versions_key).set_value([ga, fast, labeled_only]).run()
    assert not app.exception
    assert set(_query_label_pairs(app)) == set(expected)
