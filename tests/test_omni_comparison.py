"""Tests for Omni version-comparison workload matching."""

import pandas as pd

from omni_dashboard import _comparison_keys, _comparison_table_for_task


def _frame(num_prompts, modes, throughput):
    rows = len(num_prompts)
    return pd.DataFrame(
        {
            "model": ["example/tts-1b"] * rows,
            "task_type": ["default_voice"] * rows,
            "concurrency_label": [1] * rows,
            "load_generator": ["vllm-omni-bench-serve"] * rows,
            "num_prompts": num_prompts,
            "benchmark_mode": modes,
            "request_throughput_rps": throughput,
        }
    )


def test_key_is_included_when_only_one_side_has_values():
    base = _frame([100, None], [None, None], [1.0, 9.0])
    comparison = _frame([None], [None], [3.0])

    keys = _comparison_keys(base, comparison)

    assert "num_prompts" in keys
    assert "benchmark_mode" not in keys


def test_unknown_num_prompts_does_not_match_known_value():
    base = _frame([100, None], ["streaming", "streaming"], [1.0, 9.0])
    comparison = _frame([100], ["streaming"], [2.0])
    keys = _comparison_keys(base, comparison)

    table = _comparison_table_for_task(
        base, comparison, "request_throughput_rps", "higher", keys
    )

    assert len(table) == 1
    assert table.iloc[0]["baseline"] == 1.0
    assert table.iloc[0]["comparison"] == 2.0


def test_different_num_prompts_do_not_match():
    base = _frame([100], ["streaming"], [1.0])
    comparison = _frame([1000], ["streaming"], [2.0])
    keys = _comparison_keys(base, comparison)

    table = _comparison_table_for_task(
        base, comparison, "request_throughput_rps", "higher", keys
    )

    assert table.empty


def test_different_benchmark_modes_do_not_match():
    base = _frame([100], ["streaming"], [1.0])
    comparison = _frame([100], ["non-streaming"], [2.0])
    keys = _comparison_keys(base, comparison)

    table = _comparison_table_for_task(
        base, comparison, "request_throughput_rps", "higher", keys
    )

    assert table.empty


def test_all_unknown_keys_return_empty_instead_of_raising():
    base = _frame([None], ["streaming"], [1.0])
    comparison = _frame([100], ["streaming"], [2.0])
    keys = _comparison_keys(base, comparison)

    table = _comparison_table_for_task(
        base, comparison, "request_throughput_rps", "higher", keys
    )

    assert table.empty


def test_pd_na_key_is_treated_as_unknown():
    base = _frame([100, None], ["streaming", "streaming"], [1.0, 9.0])
    base["num_prompts"] = pd.array([100, pd.NA], dtype="Int64")
    comparison = _frame([100], ["streaming"], [2.0])
    keys = _comparison_keys(base, comparison)

    table = _comparison_table_for_task(
        base, comparison, "request_throughput_rps", "higher", keys
    )

    assert len(table) == 1
    assert table.iloc[0]["baseline"] == 1.0
