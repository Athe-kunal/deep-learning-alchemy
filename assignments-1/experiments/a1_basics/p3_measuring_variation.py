from launch import launch_training_jobs
from train import TrainConfig


RUNS = [
    TrainConfig(
        deterministic=True,
        run_name_suffix="deterministic-reference-1",
    ),
    TrainConfig(
        deterministic=True,
        run_name_suffix="deterministic-reference-2",
    ),
]


# TODO: Vary model_seed and data_seed separately and together.
# For hardware nondeterminism, run the same config on at least two GPU
# types, e.g. locally and with `--modal --modal-gpu A100`.


def main():
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
