"""Launch training runs on local GPUs (default) or on Modal (``--modal``).

Experiment launchers call ``launch_training_jobs(configs)``; where the runs go
is decided by the command line of the launcher script:

    uv run python -m experiments.lr_tuning.launch_lr_tuning                 # all local GPUs
    uv run python -m experiments.lr_tuning.launch_lr_tuning --gpus 0,2      # local GPUs 0 and 2
    uv run python -m experiments.lr_tuning.launch_lr_tuning --gpus 0,1,2,3 --gpus-per-run 2
    uv run python -m experiments.lr_tuning.launch_lr_tuning --modal         # Modal (H100)
    uv run python -m experiments.lr_tuning.launch_lr_tuning --modal --modal-gpu A100

Locally, each run is a separate process pinned with ``CUDA_VISIBLE_DEVICES`` to
``--gpus-per-run`` GPUs; runs are queued until a GPU group is free. Each run's
output is prefixed on the console and also written to ``<log-dir>/<run>.log``.
"""

from __future__ import annotations

import argparse
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from train import TrainConfig


DEFAULT_MODAL_GPU = "H100"


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Launch training runs locally (default) or on Modal.",
    )
    parser.add_argument(
        "--modal",
        action="store_true",
        help="Run on Modal instead of local GPUs.",
    )
    parser.add_argument(
        "--modal-gpu",
        default=None,
        help=f"Modal GPU type (default: launcher's choice, else {DEFAULT_MODAL_GPU}).",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help="Comma-separated local GPU ids, e.g. '0,1,3'. Default: all visible GPUs.",
    )
    parser.add_argument(
        "--gpus-per-run",
        type=int,
        default=1,
        help="Local GPUs per run (more than 1 uses DataParallel and disables compile).",
    )
    parser.add_argument(
        "--max-parallel-runs",
        type=int,
        default=None,
        help="Cap on concurrently running jobs.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Where local run logs go. Default: <scratch>/logs.",
    )
    args, _unknown = parser.parse_known_args(argv)
    return args


def _visible_gpu_ids() -> list[str]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip():
        return [gpu.strip() for gpu in visible.split(",") if gpu.strip()]
    import torch

    return [str(index) for index in range(torch.cuda.device_count())]


def _gpu_groups(gpu_ids: list[str], gpus_per_run: int) -> list[str]:
    if gpus_per_run < 1:
        raise ValueError(f"--gpus-per-run must be positive, got {gpus_per_run}.")
    if len(gpu_ids) < gpus_per_run:
        raise ValueError(
            f"Need {gpus_per_run} GPU(s) per run but only {gpu_ids or 'none'} available."
        )
    usable = len(gpu_ids) - len(gpu_ids) % gpus_per_run
    if usable != len(gpu_ids):
        print(f"Ignoring GPU(s) {gpu_ids[usable:]}: not enough for a full group.")
    return [
        ",".join(gpu_ids[start : start + gpus_per_run])
        for start in range(0, usable, gpus_per_run)
    ]


def _stream_output(process, prefix, log_path):
    with open(log_path, "a", buffering=1) as log_file:
        for line in process.stdout:
            log_file.write(line)
            sys.stdout.write(f"{prefix} {line}")
            sys.stdout.flush()


def _launch_local(
    configs: list["TrainConfig"],
    *,
    gpu_ids: list[str],
    gpus_per_run: int,
    max_parallel_runs: int | None,
    log_dir: str | Path | None,
):
    from metric_logging import importable_metric_loggers
    from train import checked_train_config, training_run_name
    from utils import MODEL_DIR

    groups = _gpu_groups(gpu_ids, gpus_per_run)
    if max_parallel_runs is not None:
        if max_parallel_runs < 1:
            raise ValueError(f"max_parallel_runs must be positive, got {max_parallel_runs}.")
        groups = groups[:max_parallel_runs]
    log_dir = Path(log_dir) if log_dir else Path(MODEL_DIR).parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    config_dir = Path(tempfile.mkdtemp(prefix="dl_alchemy_configs_"))

    print(
        f"Launching {len(configs)} local training run(s) on GPU group(s) {groups}; "
        f"logs in {log_dir}"
    )

    pending = list(enumerate(configs))
    free_groups = list(groups)
    running: dict[int, tuple[subprocess.Popen, threading.Thread, str, str]] = {}
    jobs = []
    repo_root = Path(__file__).resolve().parent

    def reap():
        for job_index, (process, thread, group, run_name) in list(running.items()):
            returncode = process.poll()
            if returncode is None:
                continue
            thread.join()
            del running[job_index]
            free_groups.append(group)
            status = "ok" if returncode == 0 else f"FAILED (exit {returncode})"
            print(f"[job {job_index}] {run_name}: {status}")
            jobs.append(
                {
                    "job_index": job_index,
                    "run_name": run_name,
                    "gpus": group,
                    "returncode": returncode,
                    "log_path": str(log_dir / f"{run_name}.log"),
                }
            )

    try:
        while pending or running:
            while pending and free_groups:
                job_index, config = pending.pop(0)
                group = free_groups.pop(0)
                config = checked_train_config(config)
                run_name = training_run_name(config)
                config = replace(
                    config,
                    metric_loggers=importable_metric_loggers(config.metric_loggers),
                )
                config_path = config_dir / f"job{job_index}.pkl"
                with open(config_path, "wb") as handle:
                    pickle.dump(config, handle)
                env = {
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": group,
                    "PYTHONUNBUFFERED": "1",
                }
                process = subprocess.Popen(
                    [sys.executable, "-m", "local_worker", str(config_path)],
                    cwd=repo_root,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                prefix = f"[job {job_index} gpu {group}]"
                thread = threading.Thread(
                    target=_stream_output,
                    args=(process, prefix, log_dir / f"{run_name}.log"),
                    daemon=True,
                )
                thread.start()
                running[job_index] = (process, thread, group, run_name)
                print(f"{prefix} started {run_name}")
            reap()
            if running:
                time.sleep(1.0)
    except KeyboardInterrupt:
        print("Interrupted; forwarding SIGINT so runs checkpoint and exit...")
        for process, *_ in running.values():
            process.send_signal(2)
        for process, thread, *_ in running.values():
            process.wait()
            thread.join()
        raise

    jobs.sort(key=lambda job: job["job_index"])
    failed = [job for job in jobs if job["returncode"] != 0]
    print(f"Finished {len(jobs)} run(s); {len(failed)} failed.")
    for job in failed:
        print(f"  job {job['job_index']} {job['run_name']}: see {job['log_path']}")
    return jobs


def launch_training_jobs(
    configs: list["TrainConfig"],
    *,
    gpu: str | None = None,
    max_parallel_runs: int | None = None,
    environment_name: str | None = None,
    argv: list[str] | None = None,
):
    """Run ``configs`` locally, or on Modal when ``--modal`` is on the command line.

    ``gpu`` and ``environment_name`` only apply to Modal. Command-line options
    (see module docstring) override the keyword defaults.
    """
    assert isinstance(
        configs, list
    ), "launch_training_jobs expects a list[TrainConfig]; use [config] for one job."
    if not configs:
        raise ValueError("launch_training_jobs requires at least one TrainConfig.")
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    if args.max_parallel_runs is not None:
        max_parallel_runs = args.max_parallel_runs

    if args.modal:
        from modal_train import launch_training_jobs as launch_modal_jobs

        kwargs = {
            "gpu": args.modal_gpu or gpu or DEFAULT_MODAL_GPU,
            "max_parallel_runs": max_parallel_runs,
        }
        if environment_name is not None:
            kwargs["environment_name"] = environment_name
        return launch_modal_jobs(configs, **kwargs)

    gpu_ids = (
        [gpu_id.strip() for gpu_id in args.gpus.split(",") if gpu_id.strip()]
        if args.gpus
        else _visible_gpu_ids()
    )
    if not gpu_ids:
        raise RuntimeError(
            "No local CUDA GPUs found. Pass --gpus, or use --modal to run on Modal."
        )
    return _launch_local(
        configs,
        gpu_ids=gpu_ids,
        gpus_per_run=args.gpus_per_run,
        max_parallel_runs=max_parallel_runs,
        log_dir=args.log_dir,
    )
