"""Tests for src/pipeline/fetch_data.py with a fake DVC opener (no DVC, no network)."""

from __future__ import annotations

import io

import pytest

from src.pipeline import fetch_data


class FakeDvc:
    def __init__(self, missing=()):
        self.calls = []
        self.missing = set(missing)

    def __call__(self, path, repo, rev):
        self.calls.append((path, rev))
        if path in self.missing:
            raise FileNotFoundError(path)
        return io.BytesIO(f"bytes of {path}".encode())


class PathMissingError(Exception):
    """Stands in for dvc.exceptions.PathMissingError (matched by name)."""


def test_files_land_in_the_load_data_layout(tmp_path):
    opener = FakeDvc()
    written = fetch_data.fetch(["train", "val", "gate", "bias"], tmp_path, opener=opener)
    assert set(written) == {"train", "val", "gate", "bias"}
    assert (tmp_path / "wikipedia" / "train.parquet").read_bytes() == \
        b"bytes of Data-Pipeline/data/processed/wikipedia/train.parquet"
    assert (tmp_path / "civil" / "bias_eval.parquet").exists()
    last_path = opener.calls[-1][0]
    assert last_path == "Data-Pipeline/data/processed/civil/bias_eval.parquet"


def test_revision_is_passed_through(tmp_path):
    opener = FakeDvc()
    fetch_data.fetch(["gate"], tmp_path, rev="abc123", opener=opener)
    assert opener.calls == [("Data-Pipeline/data/processed/wikipedia/gate.parquet", "abc123")]


def test_unknown_table_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown tables"):
        fetch_data.fetch(["nope"], tmp_path, opener=FakeDvc())


def test_drift_batches_land_where_the_retraining_job_reads_them(tmp_path):
    opener = FakeDvc()
    written = fetch_data.fetch([], tmp_path, opener=opener, drift_batches=[0, 1, 3])
    assert set(written) == {"drift_batch_00", "drift_batch_01", "drift_batch_03"}
    for k in (0, 1, 3):
        path = tmp_path / "civil" / "drift" / f"batch_{k:02d}.parquet"
        assert path.read_bytes() == \
            f"bytes of Data-Pipeline/data/processed/civil/drift/batch_{k:02d}.parquet".encode()
    assert not (tmp_path / "civil" / "drift" / "batch_02.parquet").exists()


def test_tables_and_drift_batches_together(tmp_path):
    opener = FakeDvc()
    written = fetch_data.fetch(["h2", "obfuscation"], tmp_path, opener=opener,
                               drift_batches=[0])
    assert set(written) == {"h2", "obfuscation", "drift_batch_00"}


def test_a_missing_drift_batch_fails_clearly_and_leaves_no_file(tmp_path):
    missing = "Data-Pipeline/data/processed/civil/drift/batch_02.parquet"
    opener = FakeDvc(missing=[missing])
    with pytest.raises(FileNotFoundError, match="batch_02.parquet"):
        fetch_data.fetch([], tmp_path, rev="abc123", opener=opener, drift_batches=[0, 1, 2])
    assert not (tmp_path / "civil" / "drift" / "batch_02.parquet").exists()


def test_dvcs_path_missing_error_becomes_a_clear_file_not_found(tmp_path):
    def opener(path, repo, rev):
        raise PathMissingError(path)

    with pytest.raises(FileNotFoundError, match="not found in DVC at revision HEAD"):
        fetch_data.fetch([], tmp_path, opener=opener, drift_batches=[5])


def test_bad_batch_numbers_are_refused_before_any_download(tmp_path):
    opener = FakeDvc()
    with pytest.raises(ValueError, match="0 or more"):
        fetch_data.fetch([], tmp_path, opener=opener, drift_batches=[-1])
    with pytest.raises(ValueError, match="repeated"):
        fetch_data.fetch([], tmp_path, opener=opener, drift_batches=[1, 1])
    assert opener.calls == []


def test_nothing_to_fetch_is_refused(tmp_path):
    with pytest.raises(ValueError, match="nothing to fetch"):
        fetch_data.fetch([], tmp_path, opener=FakeDvc())


def test_command_line_with_drift_batches(tmp_path, monkeypatch):
    opener = FakeDvc()
    monkeypatch.setattr(fetch_data, "_dvc_open", opener)
    assert fetch_data.main(["--out", str(tmp_path), "--tables", "gate",
                            "--drift-batches", "0", "1"]) == 0
    assert (tmp_path / "wikipedia" / "gate.parquet").exists()
    assert (tmp_path / "civil" / "drift" / "batch_01.parquet").exists()


def test_command_line_needs_tables_or_drift_batches(tmp_path):
    with pytest.raises(SystemExit):
        fetch_data.main(["--out", str(tmp_path)])
