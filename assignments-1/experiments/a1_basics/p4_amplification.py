"""Problem 4: how tiny perturbations amplify during training.

Every run here is deterministic with the default seeds, so it is identical to
p3's deterministic-reference-1 except for one deliberate perturbation. Any
loss difference from that reference is caused by the perturbation (check
first that reference-1 and reference-2 match exactly).

(a) One-token flip at data load (the handout's starting comparison).
    Plus one whole sequence changed (train.py `perturb_data`): delete row 0
    (all later rows shift up one), insert a held-out row in front (all shift
    down one), or replace row 0 with a held-out row (nothing shifts).
(b) Multiplicative weight noise at step T: every parameter gets
        W += scale * rms(W) * N(0, 1)
    once, after the backward pass of step T. Varies the size (scale at fixed
    T) and the timing (T at fixed scale), to see how the size of a kick and
    the number of steps after it set the final gap.
"""

import torch

from launch import launch_training_jobs
from metric_logging import AFTER_BACKWARD, MetricLogger
from train import TrainConfig

TOKEN_FLIP = "p4-token-flip-v1"
WEIGHT_NOISE = "p4-weight-noise-v1"
NOISE_SEED = 1234  # fixed, so the noise itself is reproducible


def make_weight_noise(step, scale):
    """Build a module-level logger fn (importable by name in the training process)."""

    def perturb(ctx):
        if ctx.step != step:
            return {}
        with torch.no_grad():
            for index, param in enumerate(ctx.model.parameters()):
                generator = torch.Generator(device=param.device).manual_seed(NOISE_SEED + index)
                noise = torch.randn(param.shape, generator=generator, device=param.device, dtype=param.dtype)
                rms = param.float().square().mean().sqrt().to(param.dtype)
                param.add_(noise * (scale * rms))
        return {"p4/weight_noise_scale": scale}

    name = f"weight_noise_T{step}_s{scale:.0e}".replace("-", "m")
    perturb.__name__ = perturb.__qualname__ = name
    globals()[name] = perturb
    return perturb


def noise_run(step, scale):
    fn = make_weight_noise(step, scale)
    return TrainConfig(
        deterministic=True,
        run_name_suffix=f"T{step}-s{scale:.0e}-{WEIGHT_NOISE}",
        tags=(WEIGHT_NOISE,),
        metric_loggers=(*TrainConfig.metric_loggers, MetricLogger(event=AFTER_BACKWARD, fn=fn)),
    )


# (a) 1 run.
TOKEN_FLIP_RUNS = [
    TrainConfig(deterministic=True, perturb_one_token=True, run_name_suffix=TOKEN_FLIP, tags=(TOKEN_FLIP,)),
]

# (b) 5 runs. Size: 1e-6, 1e-4, 1e-2 of each weight's RMS at T=1000.
#     Timing: scale 1e-4 at T = 1000, 4000, 8000 (of 9375 steps).
NOISE_RUNS = [
    noise_run(1000, 1e-6),
    noise_run(1000, 1e-4),
    noise_run(1000, 1e-2),
    noise_run(4000, 1e-4),
    noise_run(8000, 1e-4),
]

# (b) fill-ins, 3 runs: a very early and a mid-late 1e-4 kick (timing curve),
#     and a big 1e-2 kick late (does size still not matter late in training?).
NOISE_FILL_RUNS = [
    noise_run(100, 1e-4),
    noise_run(6000, 1e-4),
    noise_run(8000, 1e-2),
]

DATA_POINT = "p4-data-point-v1"
DATA_POINT_RUNS = [
    TrainConfig(deterministic=True, perturb_data=mode, run_name_suffix=DATA_POINT, tags=(DATA_POINT,))
    for mode in ("delete_first", "insert_first", "replace_first")
]

PARTS = {"a": TOKEN_FLIP_RUNS, "a-data": DATA_POINT_RUNS, "b": NOISE_RUNS, "b-fill": NOISE_FILL_RUNS}
# a and b finished on 2026-12-18.
LAUNCH_PARTS = ("a-data",)
RUNS = [config for part in LAUNCH_PARTS for config in PARTS[part]]


def main():
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
