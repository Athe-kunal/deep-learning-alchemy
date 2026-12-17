"""Experiment-tracking backends.

Every backend subclasses ``Writer``. Training only talks to the base-class
methods (``start``, ``log``, ``summary``, ``finish``), and plotting scripts only
use ``Writer.read_runs``. To add a backend, subclass ``Writer``, implement the
abstract methods, and register it with ``register_writer`` (or reference it as
an import path such as ``TrainConfig(writer="my_module:MyWriter")``).

Built-in backends:

- ``"tensorboard"``: event files under ``TrainConfig.tensorboard_dir/<run_name>``.
- ``"wandb"``: Weights & Biases (needs ``wandb login`` or a Modal secret).
- ``"none"``: no tracking; only console output.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import re
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from train import TrainConfig


STEP_KEY = "optimizer_step"


@dataclass
class RunRecord:
    """A finished or running experiment as read back from a backend."""

    name: str
    config: dict[str, Any]
    tags: tuple[str, ...]
    created_at: str = ""
    state: str = "unknown"
    url: str = ""
    summary: dict[str, Any] = field(default_factory=dict)
    # metric name -> sorted list of (optimizer_step, value)
    history: dict[str, list[tuple[int, float]]] = field(default_factory=dict)

    def metric(self, name: str) -> list[tuple[int, float]]:
        return self.history.get(name, [])

    def final_metric(self, name: str) -> float | None:
        value = _finite_float(self.summary.get(name))
        if value is not None:
            return value
        points = self.metric(name)
        return points[-1][1] if points else None


class Writer(ABC):
    """Base class for experiment-tracking backends.

    Lifecycle inside ``train``::

        writer = build_writer(config)
        run_id = writer.start(run_name=..., run_config=..., tags=..., resume_id=...)
        writer.log({"train_loss": ...}, step=step)      # many times
        writer.summary({"timing/total_seconds": ...})   # optional
        writer.finish(exit_code=0)

    ``start`` returns a backend run id (or None). It is stored in the training
    checkpoint and passed back as ``resume_id`` when training resumes.
    """

    name: str = "base"

    def __init__(self, config: "TrainConfig"):
        self.config = config

    @property
    def enabled(self) -> bool:
        """Whether per-step metrics are worth computing for this writer."""
        return True

    @property
    def url(self) -> str | None:
        """Human-readable location of the run (URL or directory), if any."""
        return None

    @abstractmethod
    def start(
        self,
        *,
        run_name: str,
        run_config: Mapping[str, Any],
        tags: Sequence[str],
        resume_id: str | None,
        start_step: int,
    ) -> str | None:
        """Open the run. Returns a run id to persist for resume."""

    @abstractmethod
    def log(self, metrics: Mapping[str, Any], step: int) -> None:
        """Record scalar metrics at an optimizer step."""

    def summary(self, metrics: Mapping[str, Any]) -> None:
        """Record end-of-run scalars. Default: log them at the last step."""

    @abstractmethod
    def finish(self, exit_code: int = 0) -> None:
        """Flush and close the run."""

    @classmethod
    def read_runs(cls, tag: str, config: "TrainConfig | None" = None) -> list[RunRecord]:
        """Load runs carrying ``tag`` for plotting. Optional for new writers."""
        raise NotImplementedError(f"{cls.__name__} does not support reading runs.")


class NullWriter(Writer):
    name = "none"

    @property
    def enabled(self) -> bool:
        return False

    def start(self, *, run_name, run_config, tags, resume_id, start_step):
        return resume_id

    def log(self, metrics, step):
        pass

    def finish(self, exit_code=0):
        pass

    @classmethod
    def read_runs(cls, tag, config=None):
        return []


def _finite_float(value) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _scalar_items(metrics: Mapping[str, Any]):
    for key, value in metrics.items():
        if key == STEP_KEY:
            continue
        if hasattr(value, "item") and getattr(value, "numel", lambda: 1)() == 1:
            value = value.item()
        if isinstance(value, bool):
            value = int(value)
        if isinstance(value, (int, float)):
            yield key, float(value)


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    return repr(value)


# Per-layer RMS metrics are logged as one tag per layer
# (logging/rms/model.layers.<N>.<sublayer>/<kind>), so TensorBoard shows each
# layer in its own chart. A Custom Scalars layout overlays all layers of one
# sublayer in a single chart. The layout lives in its own folder under the
# TensorBoard root (no run_meta.json, so it is not treated as a run) and
# applies to every run, finished or not.
LAYER_LAYOUT_DIRNAME = "_layer_layout"
LAYER_SUBMODULES = (
    # (name used in the tag, kinds that are logged for it)
    ("", ("activation",)),  # whole block output: model.layers.N
    ("input_layernorm", ("activation", "gradient", "parameter")),
    ("self_attn", ("activation",)),
    ("self_attn.q_proj", ("activation", "gradient", "parameter")),
    ("self_attn.k_proj", ("activation", "gradient", "parameter")),
    ("self_attn.v_proj", ("activation", "gradient", "parameter")),
    ("self_attn.o_proj", ("activation", "gradient", "parameter")),
    ("self_attn.q_norm", ("activation", "gradient", "parameter")),
    ("self_attn.k_norm", ("activation", "gradient", "parameter")),
    ("post_attention_layernorm", ("activation", "gradient", "parameter")),
    ("mlp", ("activation",)),
    ("mlp.gate_proj", ("activation", "gradient", "parameter")),
    ("mlp.up_proj", ("activation", "gradient", "parameter")),
    ("mlp.down_proj", ("activation", "gradient", "parameter")),
)


def layer_layout() -> dict:
    layout = {}
    for kind in ("activation", "gradient", "parameter"):
        charts = {}
        for sub, kinds in LAYER_SUBMODULES:
            if kind not in kinds:
                continue
            suffix = rf"\.{re.escape(sub)}" if sub else ""
            regex = rf"^logging/rms/model\.layers\.\d+{suffix}/{kind}$"
            charts[f"{kind}: {sub or 'block output'} (all layers)"] = ["Multiline", [regex]]
        layout[f"per-layer {kind} RMS"] = charts
    return layout


def write_layer_layout(tensorboard_dir: str | Path, force: bool = False) -> Path:
    """Write the all-layers Custom Scalars layout once under ``tensorboard_dir``."""
    from torch.utils.tensorboard import SummaryWriter

    layout_dir = Path(tensorboard_dir) / LAYER_LAYOUT_DIRNAME
    existing = list(layout_dir.glob("events.out.tfevents.*"))
    if existing and not force:
        return layout_dir
    layout_dir.mkdir(parents=True, exist_ok=True)
    for path in existing:
        path.unlink()
    writer = SummaryWriter(log_dir=str(layout_dir))
    writer.add_custom_scalars(layer_layout())
    writer.close()
    return layout_dir


class TensorBoardWriter(Writer):
    """Writes event files to ``<tensorboard_dir>/<run_name>``.

    Alongside the event files it writes ``run_meta.json`` (config, tags, state)
    so runs can be filtered by tag later; TensorBoard itself has no tags.
    View with ``uv run tensorboard --logdir <tensorboard_dir>``.

    GPU stats (utilization, memory, temperature, power, SM clock) are sampled
    every ``TrainConfig.system_metrics_interval`` seconds into ``system/gpuN/*``,
    stamped with the latest optimizer step and the wall-clock time. Set the
    interval to 0 to disable.
    """

    name = "tensorboard"
    META_FILENAME = "run_meta.json"

    def __init__(self, config):
        super().__init__(config)
        self._writer = None
        self._run_dir: Path | None = None
        self._meta: dict[str, Any] = {}
        self._last_step = 0
        # SummaryWriter is shared with the GPU monitor thread.
        self._lock = threading.Lock()
        self._gpu_monitor = None

    @property
    def url(self):
        return None if self._run_dir is None else str(self._run_dir)

    def _write_meta(self):
        assert self._run_dir is not None
        tmp_path = self._run_dir / f"{self.META_FILENAME}.tmp"
        tmp_path.write_text(json.dumps(self._meta, indent=2, default=_json_default))
        os.replace(tmp_path, self._run_dir / self.META_FILENAME)

    def start(self, *, run_name, run_config, tags, resume_id, start_step):
        from torch.utils.tensorboard import SummaryWriter

        self._run_dir = Path(self.config.tensorboard_dir) / run_name
        self._run_dir.mkdir(parents=True, exist_ok=True)
        try:
            write_layer_layout(self.config.tensorboard_dir)
        except Exception as error:  # a missing layout must never stop training
            print(f"Could not write the TensorBoard layer layout: {error}")
        meta_path = self._run_dir / self.META_FILENAME
        previous = {}
        if meta_path.exists():
            try:
                previous = json.loads(meta_path.read_text())
            except json.JSONDecodeError:
                previous = {}
        # Fresh run (no resume id): start a new run, dropping any stale events.
        run_id = resume_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        if resume_id is None or previous.get("run_id") != resume_id:
            for stale in self._run_dir.glob("events.out.tfevents.*"):
                stale.unlink()
            previous = {}
        # purge_step drops events past the resume point left by a crashed run.
        self._writer = SummaryWriter(
            log_dir=str(self._run_dir),
            purge_step=start_step if start_step > 0 else None,
        )
        self._meta = {
            "run_id": run_id,
            "name": run_name,
            "tags": list(tags),
            "created_at": previous.get(
                "created_at", datetime.now(timezone.utc).isoformat()
            ),
            "state": "running",
            "config": dict(run_config),
            "summary": previous.get("summary", {}),
        }
        self._write_meta()
        if not previous:
            self._writer.add_text(
                "config",
                "```\n" + json.dumps(run_config, indent=2, default=_json_default) + "\n```",
            )
            if tags:
                self._writer.add_text("tags", ", ".join(tags))
        self._last_step = start_step
        self._start_gpu_monitor()
        return run_id

    def _start_gpu_monitor(self):
        interval = float(getattr(self.config, "system_metrics_interval", 0) or 0)
        if interval <= 0:
            return
        from system_metrics import GPUMonitor

        monitor = GPUMonitor(self._log_system_metrics, interval=interval)
        if monitor.start():
            self._gpu_monitor = monitor

    def _log_system_metrics(self, metrics):
        walltime = time.time()
        with self._lock:
            if self._writer is None:
                return
            for key, value in metrics.items():
                self._writer.add_scalar(
                    key, value, global_step=self._last_step, walltime=walltime
                )

    def log(self, metrics, step):
        with self._lock:
            self._last_step = step
            for key, value in _scalar_items(metrics):
                self._writer.add_scalar(key, value, global_step=step)

    def summary(self, metrics):
        values = dict(_scalar_items(metrics))
        with self._lock:
            self._meta["summary"].update(values)
            for key, value in values.items():
                self._writer.add_scalar(key, value, global_step=self._last_step)
        self._write_meta()

    def finish(self, exit_code=0):
        if self._gpu_monitor is not None:
            self._gpu_monitor.stop()
            self._gpu_monitor = None
        with self._lock:
            if self._writer is None:
                return
            self._writer.flush()
            self._writer.close()
            self._writer = None
        self._meta["state"] = "finished" if exit_code == 0 else "interrupted"
        self._write_meta()

    @classmethod
    def read_runs(cls, tag, config=None):
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )

        if config is None:
            from train import TrainConfig

            config = TrainConfig()
        root = Path(config.tensorboard_dir)
        records = []
        for meta_path in sorted(root.glob(f"*/{cls.META_FILENAME}")):
            meta = json.loads(meta_path.read_text())
            if tag not in meta.get("tags", []):
                continue
            accumulator = EventAccumulator(
                str(meta_path.parent), size_guidance={"scalars": 0}
            )
            accumulator.Reload()
            history = {}
            for metric_name in accumulator.Tags().get("scalars", []):
                by_step = {
                    int(event.step): float(event.value)
                    for event in accumulator.Scalars(metric_name)
                    if math.isfinite(event.value)
                }
                history[metric_name] = sorted(by_step.items())
            records.append(
                RunRecord(
                    name=meta.get("name", meta_path.parent.name),
                    config=meta.get("config", {}),
                    tags=tuple(meta.get("tags", [])),
                    created_at=meta.get("created_at", ""),
                    state=meta.get("state", "unknown"),
                    url=str(meta_path.parent),
                    summary=meta.get("summary", {}),
                    history=history,
                )
            )
        return records


class WandbWriter(Writer):
    name = "wandb"

    def __init__(self, config):
        super().__init__(config)
        self._run = None

    @property
    def url(self):
        return None if self._run is None else self._run.url

    def start(self, *, run_name, run_config, tags, resume_id, start_step):
        import wandb

        kwargs = {
            "entity": self.config.wandb_entity,
            "project": self.config.wandb_project,
            "name": run_name,
            "config": dict(run_config),
            "tags": list(tags),
            "id": resume_id or wandb.util.generate_id(),
            "resume": "allow",
        }
        self._run = wandb.init(**kwargs)
        wandb.define_metric(STEP_KEY)
        wandb.define_metric("*", step_metric=STEP_KEY)
        return self._run.id

    def log(self, metrics, step):
        self._run.log({STEP_KEY: step, **metrics})

    def summary(self, metrics):
        self._run.summary.update(dict(metrics))

    def finish(self, exit_code=0):
        if self._run is not None:
            self._run.finish(exit_code=exit_code)
            self._run = None

    @classmethod
    def read_runs(cls, tag, config=None):
        import wandb

        if config is None:
            from train import TrainConfig

            config = TrainConfig()
        api = wandb.Api()
        runs = api.runs(
            f"{config.wandb_entity}/{config.wandb_project}",
            filters={"tags": {"$in": [tag]}},
        )
        records = []
        for run in runs:
            history: dict[str, dict[int, float]] = {}
            for row in run.scan_history():
                step = _finite_float(row.get(STEP_KEY, row.get("_step")))
                if step is None:
                    continue
                for key, value in row.items():
                    if key.startswith("_") or key == STEP_KEY:
                        continue
                    value = _finite_float(value)
                    if value is not None:
                        history.setdefault(key, {})[int(step)] = value
            records.append(
                RunRecord(
                    name=run.name or "",
                    config=dict(run.config),
                    tags=tuple(run.tags or ()),
                    created_at=str(getattr(run, "created_at", "") or ""),
                    state=run.state,
                    url=run.url,
                    summary=dict(run.summary),
                    history={k: sorted(v.items()) for k, v in history.items()},
                )
            )
        return records


WRITERS: dict[str, type[Writer]] = {
    NullWriter.name: NullWriter,
    TensorBoardWriter.name: TensorBoardWriter,
    WandbWriter.name: WandbWriter,
}


def register_writer(writer_cls: type[Writer]) -> type[Writer]:
    """Register a Writer subclass under ``writer_cls.name``. Usable as decorator.

    Registration only lives in the current process. For runs launched in a
    subprocess or on Modal, prefer the import-path form ``"module:ClassName"``.
    """
    if not (isinstance(writer_cls, type) and issubclass(writer_cls, Writer)):
        raise TypeError(f"Expected a Writer subclass, got {writer_cls!r}.")
    WRITERS[writer_cls.name] = writer_cls
    return writer_cls


def resolve_writer_class(spec: str | type[Writer]) -> type[Writer]:
    if isinstance(spec, type) and issubclass(spec, Writer):
        return spec
    if not isinstance(spec, str):
        raise TypeError(f"writer must be a name, import path or Writer subclass, got {spec!r}.")
    if spec in WRITERS:
        return WRITERS[spec]
    module_name, sep, qualname = spec.partition(":")
    if not sep:
        raise ValueError(
            f"Unknown writer {spec!r}. Expected one of {sorted(WRITERS)} or an "
            "import path like 'my_module:MyWriter'."
        )
    resolved: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        resolved = getattr(resolved, part)
    if not (isinstance(resolved, type) and issubclass(resolved, Writer)):
        raise TypeError(f"{spec!r} does not resolve to a Writer subclass.")
    return resolved


def build_writer(config: "TrainConfig") -> Writer:
    return resolve_writer_class(config.writer)(config)
