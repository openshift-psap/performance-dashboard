"""Regression test for Omni streaming-preference persistence."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

HARNESS = """
import sys

sys.path.insert(0, {repo!r})

import pandas as pd
import streamlit as st

from omni_dashboard import _performance_plots


def make_df():
    base = {{
        "accelerator": "H200",
        "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "runtime_version": "vllm-omni-3.6.0-ga",
        "tp": 1,
        "recipe": "default",
        "task_type": "voice_clone",
        "dataset": "seed-tts",
        "response_format": "wav",
        "runtime_args": "",
        "experiment_phase": "matrix",
        "concurrency": 1,
        "num_prompts": 1000,
    }}
    return pd.DataFrame(
        [
            {{
                **base,
                "benchmark_mode": "streaming",
                "deployment_uuid": "uuid-streaming",
                "request_throughput_rps": 1.0,
            }},
            {{
                **base,
                "benchmark_mode": "non_streaming",
                "deployment_uuid": "uuid-nonstreaming",
                "request_throughput_rps": 2.0,
            }},
        ]
    )


mode = st.radio("mode", ["both", "streaming_only"], key="mode")
df = make_df()
if mode == "streaming_only":
    df = df[df["benchmark_mode"] == "streaming"]
_performance_plots(df)
"""


def test_streaming_preference_survives_single_mode_filter(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    script = tmp_path / "harness.py"
    script.write_text(HARNESS.format(repo=str(repo)))
    at = AppTest.from_file(str(script), default_timeout=30)
    at.run()
    assert not at.exception
    assert at.toggle(key="omni_perf_streaming").value is True

    at.toggle(key="omni_perf_streaming").set_value(False).run()
    assert at.toggle(key="omni_perf_streaming").value is False

    at.radio(key="mode").set_value("streaming_only").run()
    assert at.toggle(key="omni_perf_streaming").value is True
    assert at.session_state["omni_perf_streaming_pref"] is False

    at.radio(key="mode").set_value("both").run()
    assert at.toggle(key="omni_perf_streaming").value is False
    assert not at.exception
