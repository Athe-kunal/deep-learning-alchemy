"""Background GPU sampler for experiment writers (similar to W&B system metrics).

``GPUMonitor`` polls NVML every ``interval`` seconds on a daemon thread and
hands a flat ``{"system/gpu0/utilization_percent": ..., ...}`` dict to a
callback. GPU indices match ``torch.cuda`` device indices (``cuda:0`` ->
``gpu0``), i.e. they are relative to ``CUDA_VISIBLE_DEVICES``.

If NVML is unavailable (no NVIDIA driver, CPU-only machine, or
``nvidia-ml-py`` not installed) the monitor prints one warning and does nothing.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from typing import Any

MetricsCallback = Callable[[dict[str, float]], None]

_BYTES_PER_GIB = 1024**3


def _visible_nvml_handles(pynvml) -> list[Any]:
    """NVML handles in torch.cuda device order."""
    try:
        import torch

        if torch.cuda.is_available():
            handles = []
            for index in range(torch.cuda.device_count()):
                uuid = str(torch.cuda.get_device_properties(index).uuid)
                if not uuid.startswith(("GPU-", "MIG-")):
                    uuid = f"GPU-{uuid}"
                handles.append(pynvml.nvmlDeviceGetHandleByUUID(uuid))
            return handles
    except Exception:
        pass  # Fall back to CUDA_VISIBLE_DEVICES parsing below.

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None or not visible.strip():
        return [
            pynvml.nvmlDeviceGetHandleByIndex(index)
            for index in range(pynvml.nvmlDeviceGetCount())
        ]
    handles = []
    for entry in (part.strip() for part in visible.split(",")):
        if not entry:
            continue
        if entry.isdigit():
            handles.append(pynvml.nvmlDeviceGetHandleByIndex(int(entry)))
        else:
            handles.append(pynvml.nvmlDeviceGetHandleByUUID(entry))
    return handles


def _try(fn, *args):
    try:
        return fn(*args)
    except Exception:
        return None  # Metric not supported on this GPU (e.g. power on some MIG/VMs).


class GPUMonitor:
    def __init__(self, callback: MetricsCallback, interval: float = 10.0):
        if interval <= 0:
            raise ValueError(f"interval must be positive, got {interval}.")
        self.callback = callback
        self.interval = interval
        self._pynvml = None
        self._handles: list[Any] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        """Start sampling. Returns False (and stays inert) if NVML is unusable."""
        try:
            import pynvml

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handles = _visible_nvml_handles(pynvml)
        except Exception as exc:
            print(f"GPU stats disabled: NVML unavailable ({exc}).")
            self._pynvml = None
            return False
        if not self._handles:
            print("GPU stats disabled: no visible GPUs.")
            return False
        self._thread = threading.Thread(
            target=self._run, name="gpu-monitor", daemon=True
        )
        self._thread.start()
        return True

    def sample(self) -> dict[str, float]:
        pynvml = self._pynvml
        metrics: dict[str, float] = {}
        for index, handle in enumerate(self._handles):
            prefix = f"system/gpu{index}"
            util = _try(pynvml.nvmlDeviceGetUtilizationRates, handle)
            if util is not None:
                metrics[f"{prefix}/utilization_percent"] = float(util.gpu)
                metrics[f"{prefix}/memory_bandwidth_percent"] = float(util.memory)
            memory = _try(pynvml.nvmlDeviceGetMemoryInfo, handle)
            if memory is not None and memory.total:
                metrics[f"{prefix}/memory_used_gib"] = memory.used / _BYTES_PER_GIB
                metrics[f"{prefix}/memory_percent"] = 100.0 * memory.used / memory.total
            temperature = _try(
                pynvml.nvmlDeviceGetTemperature, handle, pynvml.NVML_TEMPERATURE_GPU
            )
            if temperature is not None:
                metrics[f"{prefix}/temperature_c"] = float(temperature)
            power_mw = _try(pynvml.nvmlDeviceGetPowerUsage, handle)
            if power_mw is not None:
                metrics[f"{prefix}/power_watts"] = power_mw / 1000.0
                limit_mw = _try(pynvml.nvmlDeviceGetEnforcedPowerLimit, handle)
                if limit_mw:
                    metrics[f"{prefix}/power_percent"] = 100.0 * power_mw / limit_mw
            sm_clock = _try(
                pynvml.nvmlDeviceGetClockInfo, handle, pynvml.NVML_CLOCK_SM
            )
            if sm_clock is not None:
                metrics[f"{prefix}/sm_clock_mhz"] = float(sm_clock)
        return metrics

    def _run(self) -> None:
        # Sample immediately, then every `interval` seconds until stopped.
        while True:
            try:
                metrics = self.sample()
                if metrics:
                    self.callback(metrics)
            except Exception as exc:  # Never let monitoring kill training.
                print(f"GPU stats sampling failed: {exc}")
            if self._stop.wait(self.interval):
                return

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval + 5.0)
            self._thread = None
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
            self._pynvml = None
