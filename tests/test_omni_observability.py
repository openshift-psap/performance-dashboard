"""Tests for Omni MLflow link workspace selection."""

import pandas as pd

import omni_dashboard


def test_mlflow_link_uses_omni_workspace(monkeypatch):
    monkeypatch.setattr(omni_dashboard, "MLFLOW_BASE_URL", "https://mlflow.example")
    monkeypatch.setattr(omni_dashboard, "OMNI_MLFLOW_EXPERIMENT_ID", "392")
    monkeypatch.setattr(omni_dashboard, "OMNI_MLFLOW_WORKSPACE", "omni-workspace")

    link = omni_dashboard._mlflow_link(pd.Series({"mlflow_run_id": "abc123"}))

    assert link == (
        "https://mlflow.example/#/experiments/392/runs/abc123/artifacts"
        "?workspace=omni-workspace"
    )
