"""config.yaml and the stage schedule, shared by the locustfile, the summary and the H3 report."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path or CONFIG).read_text())
    for name, mode in cfg["modes"].items():
        stages = mode["stages"]
        if not stages or any(len(s) != 2 or s[0] <= 0 or s[1] <= 0 for s in stages):
            raise ValueError(f"modes.{name}.stages: each stage is [rate > 0, seconds > 0]")
    if cfg["service"] == "distillate-api":
        raise ValueError("the load test never targets the production service distillate-api")
    return cfg


def mode(cfg: Mapping[str, Any], name: str) -> dict[str, Any]:
    if name not in cfg["modes"]:
        raise ValueError(f"unknown mode {name!r}; one of {sorted(cfg['modes'])}")
    return cfg["modes"][name]


def stage_at(stages: Sequence[Sequence[float]], elapsed: float) -> int | None:
    """Index of the stage running ``elapsed`` seconds after the start; None once all ended."""
    end = 0.0
    for i, (_, seconds) in enumerate(stages):
        end += seconds
        if elapsed < end:
            return i
    return None


def stage_windows(stages: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
    """``(start, end)`` seconds of each stage."""
    out, start = [], 0.0
    for _, seconds in stages:
        out.append((start, start + seconds))
        start += seconds
    return out
