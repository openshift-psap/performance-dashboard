"""Regression tests for Omni filter persistence.

Guards the bug where changing an upstream filter (for example Version)
reset downstream selections such as Model back to "all", which looked
like the filter was being ignored.
"""

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

HARNESS = """
import sys
sys.path.insert(0, {repo!r})
import streamlit as st
from omni_dashboard import _persistent_multiselect, _select_all_models_multiselect

MODE = st.radio("mode", ["wide", "narrow"], key="mode")
OPTIONS = {{
    "wide": ["m1", "m2", "m3", "m4"],
    "narrow": ["m1", "m3"],
}}[MODE]
KIND = st.radio("kind", ["plain", "select_all"], key="kind")
if KIND == "plain":
    sel = _persistent_multiselect("Model(s)", OPTIONS, "omni_model")
else:
    sel = _select_all_models_multiselect("Model(s)", OPTIONS, "omni_model")
st.write("selected", list(sel))
"""


def make_app(tmp_path: Path, kind: str) -> AppTest:
    repo = Path(__file__).resolve().parents[1]
    script = tmp_path / "harness.py"
    script.write_text(HARNESS.format(repo=str(repo)))
    at = AppTest.from_file(str(script), default_timeout=30)
    at.run()
    at.radio(key="kind").set_value(kind).run()
    return at


@pytest.mark.parametrize("kind", ["plain", "select_all"])
def test_selection_survives_upstream_change(tmp_path, kind):
    at = make_app(tmp_path, kind)
    at.multiselect[0].set_value(["m1", "m2"]).run()
    assert at.multiselect[0].value == ["m1", "m2"]

    at.radio(key="mode").set_value("wide").run()
    assert at.multiselect[0].value == ["m1", "m2"], (
        "changing an upstream filter must not reset downstream selections"
    )


@pytest.mark.parametrize("kind", ["plain", "select_all"])
def test_only_invalid_values_are_pruned(tmp_path, kind):
    at = make_app(tmp_path, kind)
    at.multiselect[0].set_value(["m1", "m2"]).run()

    at.radio(key="mode").set_value("narrow").run()
    assert at.multiselect[0].value == ["m1"]


@pytest.mark.parametrize("kind", ["plain", "select_all"])
def test_falls_back_to_all_when_nothing_is_valid(tmp_path, kind):
    at = make_app(tmp_path, kind)
    at.multiselect[0].set_value(["m4"]).run()

    at.radio(key="mode").set_value("narrow").run()
    assert at.multiselect[0].value == ["m1", "m3"]
