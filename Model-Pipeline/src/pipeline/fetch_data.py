"""Copy the processed files a CI or retraining run needs from DVC into a writable folder.

The training image holds the code and the ``.dvc`` pointers but no data, and ``/app`` is not
writable by its user, so ``dvc pull`` can't fill ``Data-Pipeline/data/processed`` there. This
streams each file through ``dvc.api.open`` (the DVC remote, ``gs://distillate-mlops-data/dvc``,
with the job's own credentials) into ``--out``, in the layout ``load_data`` reads, so the run
can point ``paths.official_dir`` and ``pipeline.data_dir`` at it:

    python -m src.pipeline.fetch_data --out /tmp/processed --tables train val gate bias

A retraining run also needs the Civil drift batches it trains on and holds out
(docs/retraining.md): ``--drift-batches 0 1 2`` copies ``civil/drift/batch_00.parquet``,
``batch_01.parquet`` and ``batch_02.parquet`` (two-digit, zero-padded, as in processed.dvc)
into ``<out>/civil/drift/``, where the retraining config reads them:

    python -m src.pipeline.fetch_data --out /tmp/processed \
        --tables train val gate bias h2 obfuscation --drift-batches 0 1 2

Files are read at a Git revision (default ``HEAD``, the image's own commit). Without one, DVC
only looks at the workspace, and the image's workspace has no data, so every read fails. A file
missing from DVC at that revision fails the run with an error naming it, before training starts.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from src.data.load_data import REPO_ROOT, TABLES
from src.teacher.config import get_logger

logger = get_logger(__name__)
PROCESSED = "Data-Pipeline/data/processed"
DRIFT_DIR = "civil/drift"


def _dvc_open(path: str, repo: str, rev: str | None):
    import dvc.api

    return dvc.api.open(path, repo=repo, rev=rev, mode="rb")


def drift_batch_path(k: int) -> str:
    """A drift batch's path relative to the processed folder: civil/drift/batch_XX.parquet.

    XX is two digits, zero-padded (batch 3 is batch_03.parquet), as in processed.dvc.
    """
    return f"{DRIFT_DIR}/batch_{k:02d}.parquet"


def _is_missing(exc: Exception) -> bool:
    # dvc.api.open raises dvc's PathMissingError for a path that isn't tracked at the revision;
    # matched by name so this module doesn't import dvc just to recognise it.
    return isinstance(exc, FileNotFoundError) or type(exc).__name__ == "PathMissingError"


def _copy(relative: str, out: Path, repo: Path, rev: str | None, opener) -> int:
    """Copy one processed file to ``out/<relative>``; return its size in bytes."""
    path = f"{PROCESSED}/{relative}"
    target = out / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with opener(path, str(repo), rev) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
    except Exception as exc:
        target.unlink(missing_ok=True)  # never leave a half-written file behind
        if _is_missing(exc):
            raise FileNotFoundError(f"{path} not found in DVC at revision {rev}") from exc
        raise
    return target.stat().st_size


def fetch(tables: list[str], out: Path, repo: Path = REPO_ROOT, rev: str | None = "HEAD",
          opener=_dvc_open, drift_batches: list[int] | None = None) -> dict[str, int]:
    """Copy each table's file, and each requested drift batch, to ``out/<relative path>``.

    Returns the bytes written per table and per drift batch (``drift_batch_XX``, zero-padded).
    """
    drift_batches = list(drift_batches or [])
    if not tables and not drift_batches:
        raise ValueError("nothing to fetch: give tables, drift batches, or both")
    unknown = sorted(set(tables) - set(TABLES))
    if unknown:
        raise ValueError(f"unknown tables {unknown}; choose from {sorted(TABLES)}")
    if any(k < 0 for k in drift_batches):
        raise ValueError(f"drift batch numbers must be 0 or more, got {drift_batches}")
    if len(set(drift_batches)) != len(drift_batches):
        raise ValueError(f"drift batches repeated: {drift_batches}")

    written = {}
    for name in tables:
        written[name] = _copy(TABLES[name], out, repo, rev, opener)
        logger.info("%s: %s (%.1f MB)", name, out / TABLES[name], written[name] / 1e6)
    for k in drift_batches:
        relative = drift_batch_path(k)
        written[f"drift_batch_{k:02d}"] = _copy(relative, out, repo, rev, opener)
        logger.info("drift batch %d: %s", k, out / relative)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tables", nargs="*", default=[], choices=sorted(TABLES))
    parser.add_argument("--drift-batches", nargs="+", type=int, default=[],
                        help="Civil drift batches to copy, e.g. 0 1 2 (civil/drift/batch_XX)")
    parser.add_argument("--rev", default="HEAD", help="Git revision (default: HEAD)")
    args = parser.parse_args(argv)
    if not args.tables and not args.drift_batches:
        parser.error("give --tables, --drift-batches, or both")
    fetch(args.tables, args.out, rev=args.rev, opener=_dvc_open,
          drift_batches=args.drift_batches)
    return 0


if __name__ == "__main__":
    sys.exit(main())
