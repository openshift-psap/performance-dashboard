"""Tests for links and source-row selection in dashboard filtered tables."""

import pandas as pd
import pytest

from dashboard_observability import (
    add_observability_links,
    build_compare_filtered_rows,
    create_grafana_link,
    create_mlflow_link,
)

COMBINED_DASHBOARD = "/d/df28i54z7okcgf/vllm-2b-dcgm-complete-metrics-combined"


def _link_row(run, accelerator="H200", version="vLLM-0.28.0"):
    return pd.Series(
        {
            "accelerator": accelerator,
            "run": run,
            "version": version,
            "guidellm_start_time_ms": 1767000000000,
            "guidellm_end_time_ms": 1767000005000,
            "uuid": "run-uuid",
        }
    )


def test_grafana_link_uses_cluster_specific_h200_dashboard():
    row = pd.Series(
        {
            "accelerator": "H200",
            "run": "H200-ZEUS2-model-tp1",
            "version": "RHAIIS-3.6",
            "guidellm_start_time_ms": 1767000000000,
            "guidellm_end_time_ms": 1767000005000,
            "uuid": "run-uuid",
        }
    )

    link = create_grafana_link(row)

    assert "/d/d35f19c8f56250/vllm-2b-dcgm-metrics-psap-zeus-syd" in link
    assert "from=1767000000000&to=1767000005000" in link
    assert "var-deployment_uuid=run-uuid" in link


def test_grafana_link_uses_accelerator_dashboard():
    row = pd.Series(
        {
            "accelerator": "B200",
            "run": "B200-model-tp1",
            "version": "vLLM-0.28.0",
            "guidellm_start_time_ms": 1767000000000,
            "guidellm_end_time_ms": 1767000005000,
            "uuid": "run-uuid",
        }
    )

    link = create_grafana_link(row)

    assert "/d/psap-b200-mlperf/vllm-2b-dcgm-metrics-psap-b200-mlperf" in link


def test_grafana_link_uses_mi355x_dashboard():
    row = pd.Series(
        {
            "accelerator": "MI355X",
            "run": "MI355X-model-tp1",
            "version": "RHAIIS-3.6",
            "guidellm_start_time_ms": 1767000000000,
            "guidellm_end_time_ms": 1767000005000,
            "uuid": "mi355x-run-uuid",
        }
    )

    link = create_grafana_link(row)

    assert "/d/mi355x-rocm-gpu/vllm-2b-rocm-gpu-metrics-mi355x" in link
    assert "var-deployment_uuid=mi355x-run-uuid" in link
    assert "var-cluster_name=sno-mi355x" in link


@pytest.mark.parametrize(
    ("run", "cluster"),
    [
        ("athena-gpt-oss-tp2", "psap-fire-athena"),
        ("ATHENA_gpt-oss-tp2", "psap-fire-athena"),
        ("janus-gpt-oss-tp2", "psap-de-h200-cluster"),
        ("JANUS_gpt-oss-tp2", "psap-de-h200-cluster"),
    ],
)
def test_grafana_link_routes_athena_janus_to_combined_dashboard(run, cluster):
    link = create_grafana_link(_link_row(run))

    assert COMBINED_DASHBOARD in link
    assert f"var-cluster_name={cluster}" in link


def test_grafana_link_routes_b200_pirate_to_combined_dashboard():
    link = create_grafana_link(_link_row("b200-pirate-run", accelerator="B200_PIRATE"))

    assert COMBINED_DASHBOARD in link
    assert "var-cluster_name=psap-b200-nm" in link


@pytest.mark.parametrize(
    ("run", "expected_dashboard", "cluster"),
    [
        (
            "B200-b200-RedHatAI/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4-1",
            COMBINED_DASHBOARD,
            "psap-b200-nm",
        ),
        (
            "B200_B200-RedHatAI/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4-1",
            COMBINED_DASHBOARD,
            "psap-b200-nm",
        ),
        (
            "B200-openai/gpt-oss-120b-1",
            "/d/psap-b200-mlperf/vllm-2b-dcgm-metrics-psap-b200-mlperf",
            None,
        ),
        (
            "B200-B200x-run",
            "/d/psap-b200-mlperf/vllm-2b-dcgm-metrics-psap-b200-mlperf",
            None,
        ),
    ],
)
def test_grafana_link_routes_b200_runs_by_name(run, expected_dashboard, cluster):
    """Route NM-style B200 names to the combined dashboard and leave others alone."""
    link = create_grafana_link(_link_row(run, accelerator="B200"))

    assert expected_dashboard in link
    if cluster is None:
        assert "var-cluster_name=psap-b200-nm" not in link
    else:
        assert f"var-cluster_name={cluster}" in link


def test_grafana_link_routes_non_string_run_name_by_accelerator():
    """Fall back to accelerator-based routing when the run name is not a string."""
    link = create_grafana_link(_link_row(None, accelerator="B200"))

    assert "/d/psap-b200-mlperf/vllm-2b-dcgm-metrics-psap-b200-mlperf" in link


@pytest.mark.parametrize(
    ("run", "cluster"),
    [
        ("athena-gpt-oss-tp2", "psap-fire-athena"),
        ("janus-gpt-oss-tp2", "psap-de-h200-cluster"),
    ],
)
def test_sglang_link_preserves_athena_janus_cluster_filter(run, cluster):
    link = create_grafana_link(_link_row(run, version="SGLang-0.5.11"))

    assert "/d/sglang-dcgm-metrics-psap-rhaiis-h200/" in link
    assert f"var-cluster_name={cluster}" in link
    assert "var-model_name=$__all" in link


def test_mlflow_link_uses_experiment_and_run_ids():
    row = pd.Series({"mlflow_run_id": "abc123", "mlflow_experiment_id": "42"})

    link = create_mlflow_link(row, "https://mlflow.example", "forge-rhaiis")

    assert (
        link == "https://mlflow.example/#/experiments/42/runs/abc123/artifacts"
        "?workspace=forge-rhaiis"
    )


def test_add_observability_links_does_not_mutate_input():
    source = pd.DataFrame([{"mlflow_run_id": "abc123", "mlflow_experiment_id": 42}])

    linked = add_observability_links(source, "https://mlflow.example", "ws")

    assert "grafana_metrics_link" not in source
    assert "mlflow_link" not in source
    assert linked.loc[0, "mlflow_link"].endswith("/runs/abc123/artifacts?workspace=ws")


def test_add_observability_links_matches_row_builders_across_edge_cases():
    source = pd.DataFrame(
        [
            {
                "accelerator": "H200",
                "run": "H200-ZEUS2-model-tp1",
                "version": "RHAIIS-3.6",
                "guidellm_start_time_ms": 1767000000000,
                "guidellm_end_time_ms": 1767000005000,
                "uuid": "u1",
                "mlflow_run_id": "r1",
                "mlflow_experiment_id": "12",
            },
            {
                "accelerator": "H200",
                "run": "athena-gpt-oss-tp2",
                "version": "SGLang-0.5.11",
                "guidellm_start_time_ms": 1767300000000,
                "guidellm_end_time_ms": 1767300005000,
                "uuid": "u2",
                "mlflow_run_id": "",
                "mlflow_experiment_id": 12,
            },
            {
                "accelerator": "B200",
                "run": None,
                "version": "vLLM-0.28.0",
                "guidellm_start_time_ms": float("nan"),
                "guidellm_end_time_ms": 1767000005000,
                "uuid": "u3",
                "mlflow_run_id": "r3",
                "mlflow_experiment_id": float("inf"),
            },
            {
                "accelerator": "MI355X",
                "run": "MI355X-model-tp1",
                "version": "RHAIIS-3.6",
                "guidellm_start_time_ms": 1767000000000,
                "guidellm_end_time_ms": 1767000005000,
                "uuid": "u4",
                "mlflow_run_id": "r4",
                "mlflow_experiment_id": 7.0,
            },
        ]
    )

    linked = add_observability_links(source, "https://mlflow.example", "ws")
    expected_grafana = [create_grafana_link(row) for _, row in source.iterrows()]
    expected_mlflow = [
        create_mlflow_link(row, "https://mlflow.example", "ws")
        for _, row in source.iterrows()
    ]

    assert linked["grafana_metrics_link"].tolist() == expected_grafana
    assert linked["mlflow_link"].tolist() == expected_mlflow

    empty = add_observability_links(source.iloc[0:0], "https://mlflow.example", "ws")
    assert empty.empty
    assert list(empty["grafana_metrics_link"]) == []
    assert list(empty["mlflow_link"]) == []


def test_compare_filtered_rows_only_include_paired_models_and_selected_concurrency():
    v1 = pd.DataFrame(
        [
            {"model": "model/a", "TP": 1, "intended concurrency": 1, "label": "old"},
            {"model": "model/a", "TP": 1, "intended concurrency": 2, "label": "old"},
            {"model": "model/a", "TP": 2, "intended concurrency": 2, "label": "old"},
            {
                "model": "model/unpaired",
                "TP": 1,
                "intended concurrency": 2,
                "label": "old",
            },
        ]
    )
    v2 = pd.DataFrame(
        [
            {"model": "model/a", "TP": 1, "intended concurrency": 2, "label": "new"},
            {"model": "model/a", "TP": 3, "intended concurrency": 2, "label": "new"},
        ]
    )

    def slice_by_config(frame, model, config):
        return frame[(frame["model"] == model) & (frame["TP"] == config[1])]

    result = build_compare_filtered_rows(
        v1,
        v2,
        [("model/a", ("TP", 1), ("TP", 1))],
        slice_by_config,
        {2},
        label_1="selected-old",
        label_2="selected-new",
    )

    assert set(result["model"]) == {"model/a"}
    assert set(result["TP"]) == {1}
    assert set(result["intended concurrency"]) == {2}
    assert set(result["label"]) == {"selected-old", "selected-new"}
