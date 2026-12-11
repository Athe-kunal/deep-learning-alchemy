"""Subprocess entrypoint used by launch.py to run one TrainConfig locally."""

import pickle
import sys


def main(config_path: str) -> None:
    from train import TrainConfig, train

    with open(config_path, "rb") as handle:
        config = pickle.load(handle)
    if not isinstance(config, TrainConfig):
        raise TypeError(f"Expected a pickled TrainConfig, got {type(config).__name__}.")
    train(config)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m local_worker CONFIG.pkl")
    main(sys.argv[1])
