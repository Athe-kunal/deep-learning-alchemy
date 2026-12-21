from launch import launch_training_jobs
from model_config import depth_model_config
from train import TrainConfig


# ---------------------------------------------------------------------------
# Deterministic references (handout). Two identical runs on the same GPU:
# their losses should match exactly. reference-1 is also the seed-42 sample
# of the init sweep below and the unperturbed run for p4_amplification.py.
# ---------------------------------------------------------------------------
REFERENCE_RUNS = [
    TrainConfig(deterministic=True, run_name_suffix="deterministic-reference-1"),
    TrainConfig(deterministic=True, run_name_suffix="deterministic-reference-2"),
]

# ---------------------------------------------------------------------------
# (b) Weight-initialization variation alone: deterministic kernels and the
# same data order (data_seed fixed), only model_seed changes. With
# reference-1 (seed 42) this gives 4 samples of the final loss.
# ---------------------------------------------------------------------------
INIT_SEED = "p3-init-seed-v1"
INIT_SEED_RUNS = [
    TrainConfig(deterministic=True, model_seed=seed, run_name_suffix=INIT_SEED, tags=(INIT_SEED,))
    for seed in (1, 2, 3)
]

# ---------------------------------------------------------------------------
# (b) Data-order variation alone: deterministic, model_seed 42, only the
# shuffle seed changes. With reference-1 (data_seed 42) = 4 samples.
# ---------------------------------------------------------------------------
DATA_SEED = "p3-data-seed-v1"
DATA_SEED_RUNS = [
    TrainConfig(deterministic=True, data_seed=seed, run_name_suffix=DATA_SEED, tags=(DATA_SEED,))
    for seed in (1, 2, 3)
]

# ---------------------------------------------------------------------------
# (a) + (c) The handout's quiz question (p. 14): paired model/data seeds 4-13,
# normal (non-deterministic) kernels, so all local sources vary at once.
# "standard" is P3 (a); batch16 and lr009 ask whether a hyperparameter
# changes the spread (does either more than double the SD?).
# ---------------------------------------------------------------------------
SEEDS = "p3-seeds-v1"
QUIZ_SEEDS = range(4, 14)


def seed_runs(label, **changes):
    return [
        TrainConfig(model_seed=seed, data_seed=seed, run_name_suffix=f"{label}-{SEEDS}", tags=(SEEDS, label),
                    **changes)
        for seed in QUIZ_SEEDS
    ]


STANDARD_SEED_RUNS = seed_runs("standard")
LR009_SEED_RUNS = seed_runs("lr009", learning_rate=0.009)
BATCH16_SEED_RUNS = seed_runs("batch16", batch_size=16)

# ---------------------------------------------------------------------------
# (c) Capability: does the run-to-run spread shrink for bigger, lower-loss models?
# Same paired seeds and recipe as "standard" (d8, n=10), at d6 and d10, n=8 each.
# With n=8 a sample SD is good to about +-27%, so only a large trend will show.
# ---------------------------------------------------------------------------
CAPABILITY = "p3-capability-v1"
CAPABILITY_SEEDS = range(4, 12)


def depth_seed_runs(depth):
    return [
        TrainConfig(model_config=depth_model_config(depth), model_seed=seed, data_seed=seed,
                    run_name_suffix=f"d{depth}-{CAPABILITY}", tags=(CAPABILITY,))
        for seed in CAPABILITY_SEEDS
    ]


D6_SEED_RUNS = depth_seed_runs(6)
D10_SEED_RUNS = depth_seed_runs(10)

# TODO: hardware alone (A100 here vs `--modal --modal-gpu H100`).

PARTS = {
    "ref": REFERENCE_RUNS,
    "init": INIT_SEED_RUNS,
    "data": DATA_SEED_RUNS,
    "standard": STANDARD_SEED_RUNS,
    "lr009": LR009_SEED_RUNS,
    "batch16": BATCH16_SEED_RUNS,
    "d6": D6_SEED_RUNS,
    "d10": D10_SEED_RUNS,
}
# ref/init finished 2026-12-18; data..batch16 finished 2026-12-19; d6/d10 run from queue_2026_12_20.
LAUNCH_PARTS = ("d6", "d10")
RUNS = [config for part in LAUNCH_PARTS for config in PARTS[part]]


def main():
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
