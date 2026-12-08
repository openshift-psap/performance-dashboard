"""Tests for the Omni dashboard container packaging."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_omni_dashboard_module_is_copied_into_image():
    dockerfile = (ROOT / "Dockerfile.openshift").read_text()
    assert "COPY omni_dashboard.py ." in dockerfile


def test_mlflow_client_dependency_is_declared():
    requirements = (ROOT / "requirements.txt").read_text()
    assert "mlflow-skinny" in requirements
