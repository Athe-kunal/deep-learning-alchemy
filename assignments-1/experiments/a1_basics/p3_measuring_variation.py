from launch import launch_training_jobs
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

# TODO: data_seed alone, hardware alone (A100 here vs `--modal --modal-gpu H100`),
# and all three together.

PARTS = {"ref": REFERENCE_RUNS, "init": INIT_SEED_RUNS}
LAUNCH_PARTS = ("ref", "init")
RUNS = [config for part in LAUNCH_PARTS for config in PARTS[part]]


def main():
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
