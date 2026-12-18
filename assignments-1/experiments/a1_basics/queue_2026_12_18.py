"""One queue for the 2026-12-18 batch (2 GPUs x 6 h budget), in priority order.

The launcher hands the next run to whichever GPU frees up first, so if time
runs out, stop it and only the last (lowest-priority) runs are lost.

    PYTHONPATH=. uv run python -m experiments.a1_basics.queue_2026_12_18 --gpus 0,1
"""

from experiments.a1_basics import p2_scaling_law_reliability as p2
from experiments.a1_basics import p3_measuring_variation as p3
from experiments.a1_basics import p4_amplification as p4
from launch import launch_training_jobs

c8 = p2.C8_RUNS
RUNS = [
    *p3.REFERENCE_RUNS,   # determinism check + unperturbed reference for p4
    *p4.TOKEN_FLIP_RUNS,  # p4 (a)
    *p3.INIT_SEED_RUNS,   # weight-init variation
    *c8[:4],              # epochs 64 and 4, each with and without dropout 0.2
    *p4.NOISE_RUNS,       # p4 (b)
    *c8[4:],              # dropout 0.4 at 16 and 64 epochs
]


def main():
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
