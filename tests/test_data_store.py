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


def _advance_mtime(path: Path) -> None:
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))


def test_s3_download_failure_after_head_refreshes_prepared_caches_on_local_change(
    tmp_path, monkeypatch, sample_csv_data
):
    """When S3 head succeeds but download fails, prepared caches must key on the local token."""
    import cpu_dashboard
    import llmd_dashboard

    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "rhaiis.csv")
    monkeypatch.setenv("S3_KEY_LLMD", "llmd.csv")
    monkeypatch.setenv("S3_KEY_CPU", "cpu.csv")
    monkeypatch.setenv("S3_REGION", "us-east-1")

    llmd_csv = tmp_path / "llmd.csv"
    cpu_csv = tmp_path / "cpu.csv"
    rhaiis_csv = tmp_path / "consolidated_dashboard.csv"

    base_row = sample_csv_data.iloc[[0]].copy()
    base_row.to_csv(llmd_csv, index=False)
    base_row.assign(core_count=64).to_csv(cpu_csv, index=False)
    base_row.to_csv(rhaiis_csv, index=False)

    unchanged_head = {
        "ETag": '"unchanged-etag"',
        "LastModified": "2026-12-28T00:00:00Z",
        "ContentLength": 123,
    }

    with (
        patch("data_store.head_s3_object", return_value=unchanged_head),
        patch("data_store.read_s3_object", side_effect=RuntimeError("GetObject 403")),
    ):
        llmd_df1 = llmd_dashboard.load_llmd_data(str(llmd_csv))
        rhaiis_cmp_df1 = llmd_dashboard.load_rhaiis_data(str(rhaiis_csv))
        cpu_df1 = cpu_dashboard.load_cpu_data(str(cpu_csv))
        assert llmd_df1 is not None and len(llmd_df1) == 1
        assert len(rhaiis_cmp_df1) == 1
        assert cpu_df1 is not None and len(cpu_df1) == 1

        # Update local fallback CSVs while S3 metadata remains completely unchanged.
        two_rows = sample_csv_data.iloc[:2].copy()
        two_rows.to_csv(llmd_csv, index=False)
        _advance_mtime(llmd_csv)
        two_rows.assign(core_count=64).to_csv(cpu_csv, index=False)
        _advance_mtime(cpu_csv)
        two_rows.to_csv(rhaiis_csv, index=False)
        _advance_mtime(rhaiis_csv)

        llmd_df2 = llmd_dashboard.load_llmd_data(str(llmd_csv))
        rhaiis_cmp_df2 = llmd_dashboard.load_rhaiis_data(str(rhaiis_csv))
        cpu_df2 = cpu_dashboard.load_cpu_data(str(cpu_csv))
        assert llmd_df2 is not None and len(llmd_df2) == 2
        assert len(rhaiis_cmp_df2) == 2
        assert cpu_df2 is not None and len(cpu_df2) == 2

        if (ROOT / "omni_dashboard.py").exists():
            import omni_dashboard

            monkeypatch.setenv("S3_KEY_OMNI", "omni.csv")
            omni_csv = tmp_path / "omni.csv"
            pd.DataFrame({"model": ["omni-v1"], "concurrency": [1]}).to_csv(
                omni_csv, index=False
            )
            omni_df1 = omni_dashboard.load_omni_data(str(omni_csv))
            assert omni_df1 is not None and len(omni_df1) == 1

            pd.DataFrame(
                {"model": ["omni-v1", "omni-v2"], "concurrency": [1, 2]}
            ).to_csv(omni_csv, index=False)
            _advance_mtime(omni_csv)
            omni_df2 = omni_dashboard.load_omni_data(str(omni_csv))
            assert omni_df2 is not None and len(omni_df2) == 2


def test_rhaiis_dashboard_refreshes_local_fallback_when_s3_download_fails(
    tmp_path, monkeypatch, sample_csv_data, request
):
    """RHAIIS prepared cache must refresh when S3 head succeeds, download fails, and local CSV changes."""
    from streamlit import cache_data
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "rhaiis.csv")
    monkeypatch.setenv("S3_REGION", "us-east-1")

    csv_path = tmp_path / "consolidated_dashboard.csv"
    v1_row = sample_csv_data.iloc[[0]].copy()
    v1_row["model"] = "fallback/model-v1"
    v1_row["version"] = "RHAIIS-3.6-GA"
    v1_row.to_csv(csv_path, index=False)

    unchanged_head = {
        "ETag": '"unchanged-etag"',
        "LastModified": "2026-12-28T00:00:00Z",
        "ContentLength": 123,
    }

    cache_data.clear()
    request.addfinalizer(cache_data.clear)
    dashboard_path = str(ROOT / "dashboard.py")

    with (
        patch("data_store.head_s3_object", return_value=unchanged_head),
        patch("data_store.read_s3_object", side_effect=RuntimeError("GetObject 403")),
    ):
        app1 = AppTest.from_file(dashboard_path, default_timeout=30)
        app1.query_params.update({"section": "filtered_data"})
        app1.run()
        assert not app1.exception
        models1 = next(m for m in app1.multiselect if "Model" in m.label).options
        assert models1 == ["fallback/model-v1"]

        # Modify the local fallback CSV while S3 ETag stays unchanged.
        v2_row = sample_csv_data.iloc[[0]].copy()
        v2_row["model"] = "fallback/model-v2"
        v2_row["version"] = "RHAIIS-3.6-GA"
        pd.concat([v1_row, v2_row], ignore_index=True).to_csv(csv_path, index=False)
        _advance_mtime(csv_path)

        app2 = AppTest.from_file(dashboard_path, default_timeout=30)
        app2.query_params.update({"section": "filtered_data"})
        app2.run()
        assert not app2.exception
        models2 = next(m for m in app2.multiselect if "Model" in m.label).options
        assert sorted(models2) == ["fallback/model-v1", "fallback/model-v2"]


def test_s3_recovery_after_download_failure_switches_from_local_fallback(
    tmp_path, monkeypatch, sample_csv_data
):
    """When S3 HEAD succeeds, GET fails, and the next GET succeeds with the same ETag, S3 data is served."""
    import llmd_dashboard

    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY_LLMD", "llmd.csv")
    monkeypatch.setenv("S3_REGION", "us-east-1")

    local_csv = tmp_path / "llmd.csv"
    local_row = sample_csv_data.iloc[[0]].copy()
    local_row["model"] = "local/fallback-model"
    local_row.to_csv(local_csv, index=False)

    s3_row = sample_csv_data.iloc[[0]].copy()
    s3_row["model"] = "s3/recovered-model"
    s3_bytes = s3_row.to_csv(index=False).encode("utf-8")

    unchanged_head = {
        "ETag": '"unchanged-etag"',
        "LastModified": "2026-12-28T00:00:00Z",
        "ContentLength": len(s3_bytes),
    }

    with (
        patch("data_store.head_s3_object", return_value=unchanged_head),
        patch(
            "data_store.read_s3_object",
            side_effect=[RuntimeError("transient GET failure"), s3_bytes],
        ),
    ):
        df_fallback = llmd_dashboard.load_llmd_data(str(local_csv))
        assert df_fallback is not None
        assert df_fallback["model"].tolist() == ["local/fallback-model"]

        # S3 recovers with the exact same ETag; prepared cache must not stay pinned to fallback.
        df_recovered = llmd_dashboard.load_llmd_data(str(local_csv))
        assert df_recovered is not None
        assert df_recovered["model"].tolist() == ["s3/recovered-model"]


def _install_fake_boto3(monkeypatch, client_factory):
    """Register minimal stub boto3/botocore modules so S3 auth tests run without boto3."""
    import sys
    import types

    unsigned_sentinel = object()
    fake_boto3 = types.ModuleType("boto3")
    fake_boto3.client = client_factory  # type: ignore[attr-defined]

    fake_botocore = types.ModuleType("botocore")
    fake_botocore.UNSIGNED = unsigned_sentinel  # type: ignore[attr-defined]

    fake_botocore_config = types.ModuleType("botocore.config")

    class _FakeConfig:
        def __init__(self, signature_version=None):
            self.signature_version = signature_version

    fake_botocore_config.Config = _FakeConfig  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)
    monkeypatch.setitem(sys.modules, "botocore", fake_botocore)
    monkeypatch.setitem(sys.modules, "botocore.config", fake_botocore_config)
    return unsigned_sentinel


def test_get_s3_client_preserves_env_session_token(monkeypatch):
    """Temporary AWS environment credentials must retain AWS_SESSION_TOKEN."""
    monkeypatch.delenv("S3_ANONYMOUS", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ASIAEXAMPLEKEY")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret-example")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "session-token-123")

    captured: list[dict] = []

    def fake_boto_client(service, **kwargs):
        assert service == "s3"
        captured.append(kwargs)
        return object()

    _install_fake_boto3(monkeypatch, fake_boto_client)

    data_store.get_s3_client(region="us-east-1")
    assert captured[-1] == {
        "region_name": "us-east-1",
        "aws_access_key_id": "ASIAEXAMPLEKEY",
        "aws_secret_access_key": "secret-example",
        "aws_session_token": "session-token-123",
    }

    # Explicit key/secret args without an explicit token should not inherit env's token.
    data_store.get_s3_client(
        region="us-east-1",
        aws_access_key_id="AKIAEXPLICIT",
        aws_secret_access_key="explicit-secret",
    )
    assert captured[-1] == {
        "region_name": "us-east-1",
        "aws_access_key_id": "AKIAEXPLICIT",
        "aws_secret_access_key": "explicit-secret",
    }


def test_s3_client_construction_failure_falls_back_to_unsigned(monkeypatch):
    """Credential discovery errors during boto3.client() should trigger unsigned fallback."""
    import io

    monkeypatch.delenv("S3_ANONYMOUS", raising=False)
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)

    class _FakeUnsignedClient:
        def head_object(self, Bucket, Key):
            assert Bucket == "public-bucket"
            assert Key == "public.csv"
            return {"ETag": '"pub-etag"', "ContentLength": 7}

        def get_object(self, Bucket, Key):
            assert Bucket == "public-bucket"
            assert Key == "public.csv"
            return {"Body": io.BytesIO(b"a,b\n1,2\n")}

    calls: list[dict] = []
    unsigned_sentinel = None

    def fake_boto_client(service, **kwargs):
        assert service == "s3"
        calls.append(kwargs)
        cfg = kwargs.get("config")
        if cfg is not None and cfg.signature_version is unsigned_sentinel:
            return _FakeUnsignedClient()
        raise RuntimeError("ProxyConnectionError during credential discovery")

    unsigned_sentinel = _install_fake_boto3(monkeypatch, fake_boto_client)

    data = data_store.read_s3_object("public-bucket", "public.csv")
    assert data == b"a,b\n1,2\n"
    assert len(calls) == 2

    # If unsigned attempt also fails, the exception must propagate.
    def always_fail(service, **kwargs):
        assert service == "s3"
        raise RuntimeError("always fails")

    _install_fake_boto3(monkeypatch, always_fail)
    with pytest.raises(RuntimeError, match="always fails"):
        data_store.read_s3_object("public-bucket", "public.csv")
