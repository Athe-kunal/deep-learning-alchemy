"""2026-12-20 batch: the remaining Assignment 1 runs (24 runs, ~5.5-6 h on 3 GPUs).

    PYTHONPATH=. uv run python -m experiments.a1_basics.queue_2026_12_20 --gpus 1,2,3

Longest runs first so the short d6 runs fill the gaps at the end.
"""

from experiments.a1_basics import p3_measuring_variation as p3
from experiments.a1_basics import p4_amplification as p4
from experiments.a1_basics import p7_own_question as p7
from launch import launch_training_jobs

RUNS = [
    *p3.D10_SEED_RUNS,    # P3 (c) capability: d10, seeds 4-11 (~70 min each)
    *p4.DATA_POINT_RUNS,  # P4 (a) delete / insert / replace one sequence, deterministic
    *p7.RUNS,             # P7: rescuing no-QK-norm at lr 1e-2 (4 options + seed repeat)
    *p3.D6_SEED_RUNS,     # P3 (c) capability: d6, seeds 4-11 (~15 min each)
]


def main():
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
