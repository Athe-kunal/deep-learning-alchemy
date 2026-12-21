"""Two queues for the 2026-12-19 batch (3 GPUs, ~6 h windows), in priority order.

Session 1 (24 runs, ~5.3 h on 3 GPUs):
    PYTHONPATH=. uv run python -m experiments.a1_basics.queue_2026_12_19 --gpus 1,2,3
Session 2 (20 runs, ~4.5 h on 3 GPUs):
    QUEUE_SESSION=2 PYTHONPATH=. uv run python -m experiments.a1_basics.queue_2026_12_19 --gpus 1,2,3
"""

import os

from experiments.a1_basics import p2_scaling_law_reliability as p2
from experiments.a1_basics import p3_measuring_variation as p3
from experiments.a1_basics import p4_amplification as p4
from experiments.a1_basics import p5_loss_curve_augury as p5
from experiments.a1_basics import p6_activation_gradient_norms as p6
from launch import launch_training_jobs

SESSION = int(os.environ.get("QUEUE_SESSION", "1"))

SESSION_RUNS = {
    1: [
        *p3.DATA_SEED_RUNS,      # P3 (b) data order alone, deterministic
        *p3.STANDARD_SEED_RUNS,  # P3 (a)/(c) quiz: standard recipe, seeds 4-13
        *p3.LR009_SEED_RUNS,     # P3 (c) quiz: lr 0.009, seeds 4-13
        *p5.RUNS,                # P5 quiz: lr 0.009 at the default recipe
    ],
    2: [
        *p3.BATCH16_SEED_RUNS,   # P3 (c) quiz: batch 16, seeds 4-13
        *p4.NOISE_FILL_RUNS,     # P4 (b) fill-ins, deterministic
        *p2.C7_RUNS,             # QK-norm at lr 1e-2, d4-d7
        *p6.RUNS,                # P6 (c): wd 0, warmup 30%, grad clip 0.1
    ],
}
RUNS = SESSION_RUNS[SESSION]


def main():
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
