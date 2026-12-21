"""Small shared helpers for reading finished runs from the TensorBoard root."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from train import TrainConfig

TB_ROOT = Path(TrainConfig().tensorboard_dir)


def is_finished(run_name: str) -> bool:
    meta = TB_ROOT / run_name / "run_meta.json"
    return meta.exists() and json.loads(meta.read_text()).get("state") == "finished"


@lru_cache(maxsize=None)
def _accumulator(run_name: str):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(TB_ROOT / run_name), size_guidance={"scalars": 0})
    acc.Reload()
    return acc


def scalar(run_name: str, tag: str) -> tuple[np.ndarray, np.ndarray]:
    """(steps, values) for one tag, last value kept per step (resumed runs log twice)."""
    by_step = {e.step: e.value for e in _accumulator(run_name).Scalars(tag)}
    steps = np.array(sorted(by_step))
    return steps, np.array([by_step[s] for s in steps])


def final_val(run_name: str) -> float:
    return float(scalar(run_name, "val_loss")[1][-1])


def finished(names) -> list[str]:
    done = [n for n in names if is_finished(n)]
    for n in names:
        if n not in done:
            print(f"  not finished, skipped: {n}")
    return done
