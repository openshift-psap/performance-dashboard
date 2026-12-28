"""Unit tests for the unified CSV/S3 data_store layer."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

import data_store

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _reset_caches():
    data_store.clear_data_caches()
    yield
    data_store.clear_data_caches()


def test_default_refresh_ttl_is_180_seconds():
    assert data_store.DEFAULT_REFRESH_TTL_SECONDS == 180


def test_dockerfile_copies_data_store():
    dockerfile = (ROOT / "Dockerfile.openshift").read_text()
    assert "COPY data_store.py ." in dockerfile


def test_resolve_dataset_config_reads_env_dynamically(monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "bench-bucket")
    monkeypatch.setenv("S3_KEY", "prod/rhaiis.csv")
    monkeypatch.setenv("S3_REGION", "us-west-2")

    bucket, key, region, local_path = data_store.resolve_dataset_config("rhaiis")
    assert bucket == "bench-bucket"
    assert key == "prod/rhaiis.csv"
    assert region == "us-west-2"
    assert local_path == "consolidated_dashboard.csv"
    assert data_store.get_data_source() == "S3"

    monkeypatch.delenv("S3_BUCKET", raising=False)
    assert data_store.get_data_source() == "local"


def test_resolve_dataset_config_rejects_unknown_dataset():
    with pytest.raises(ValueError, match="Unknown dataset"):
        data_store.resolve_dataset_config("unknown_suite")


def test_normalize_int_string_series_matches_legacy_behavior():
    series = pd.Series([512, 512.0, "10000", "256.0", "", None, float("nan"), "nan"])
    result = data_store.normalize_int_string_series(series)
    assert result.tolist() == ["512", "512", "10000", "256", "", "", "", ""]


def test_local_load_uses_mtime_and_reloads_on_change(tmp_path, monkeypatch):
    monkeypatch.delenv("S3_BUCKET", raising=False)
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame({"model": ["m1"], "val": [1]}).to_csv(csv_path, index=False)

    read_calls = 0
    orig_read_csv = pd.read_csv

    def counting_read_csv(*args, **kwargs):
        nonlocal read_calls
        read_calls += 1
        return orig_read_csv(*args, **kwargs)

    with patch("data_store.pd.read_csv", side_effect=counting_read_csv):
        df1, token1 = data_store.load_raw_dataset("rhaiis", str(csv_path))
        df2, token2 = data_store.load_raw_dataset("rhaiis", str(csv_path))
        assert token1 == token2
        assert read_calls == 1
        assert df1["val"].tolist() == [1]
        assert df2["val"].tolist() == [1]

        # Modify file contents and advance mtime to trigger cache refresh
        pd.DataFrame({"model": ["m1", "m2"], "val": [1, 2]}).to_csv(
            csv_path, index=False
        )
        stat = os.stat(csv_path)
        os.utime(csv_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

        df3, token3 = data_store.load_raw_dataset("rhaiis", str(csv_path))
        assert token3 != token1
        assert read_calls == 2
        assert df3["val"].tolist() == [1, 2]


def test_s3_load_skips_download_when_etag_unchanged_and_reloads_on_etag_change(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "rhaiis.csv")
    monkeypatch.setenv("S3_REGION", "us-east-1")
    fallback_csv = tmp_path / "fallback.csv"
    pd.DataFrame({"model": ["fallback"], "val": [0]}).to_csv(fallback_csv, index=False)

    current_etag = '"etag-v1"'
    current_payload = b"model,val\nm1,10\n"
    get_calls = 0

    def fake_head(bucket, key, region="us-east-1", **_kwargs):
        return {
            "ETag": current_etag,
            "LastModified": "2026-12-28T00:00:00Z",
            "ContentLength": len(current_payload),
        }

    def fake_read(bucket, key, region="us-east-1", **_kwargs):
        nonlocal get_calls
        get_calls += 1
        return current_payload

    with (
        patch("data_store.head_s3_object", side_effect=fake_head),
        patch("data_store.read_s3_object", side_effect=fake_read),
    ):
        df1, tok1 = data_store.load_raw_dataset("rhaiis", str(fallback_csv))
        assert df1["val"].tolist() == [10]
        assert get_calls == 1

        # Simulate TTL expiry of head_object check with unchanged ETag
        data_store._get_s3_version_token.clear()
        df2, tok2 = data_store.load_raw_dataset("rhaiis", str(fallback_csv))
        assert tok2 == tok1
        assert df2["val"].tolist() == [10]
        # Full CSV was NOT re-downloaded because ETag did not change
        assert get_calls == 1

        # Simulate new upload with different ETag
        current_etag = '"etag-v2"'
        current_payload = b"model,val\nm1,10\nm2,20\n"
        data_store._get_s3_version_token.clear()
        df3, tok3 = data_store.load_raw_dataset("rhaiis", str(fallback_csv))
        assert tok3 != tok1
        assert df3["val"].tolist() == [10, 20]
        assert get_calls == 2


def test_s3_failure_falls_back_to_local_csv(tmp_path, monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "broken-bucket")
    monkeypatch.setenv("S3_KEY", "missing.csv")
    local_csv = tmp_path / "local.csv"
    pd.DataFrame({"model": ["local_m"], "val": [42]}).to_csv(local_csv, index=False)

    with patch("data_store.head_s3_object", side_effect=RuntimeError("S3 unreachable")):
        df, token = data_store.load_raw_dataset("rhaiis", str(local_csv))
        assert token.startswith("local:")
        assert df["model"].tolist() == ["local_m"]
        assert df["val"].tolist() == [42]
