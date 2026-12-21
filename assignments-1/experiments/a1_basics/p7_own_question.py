"""Problem 7: our own prediction question.

Question (difficulty: medium)
-----------------------------
Removing QK-norm from the standard d8 recipe is nearly free at lr 3e-3
(val loss 2.950 vs 2.926), and keeping QK-norm at lr 1e-2 is also nearly free
(2.950). Removing QK-norm *and* training at lr 1e-2 ends at val loss 4.165.

Starting from that broken run (d8, no QK-norm, lr 1e-2, otherwise the standard
recipe: bs 64, linear decay, 1% warmup, wd 0.1, AdamW beta2 0.95, grad clip 1.0),
make exactly one change:

    (A) warmup 10% of steps instead of 1%
    (B) gradient clipping at 0.1 instead of 1.0
    (C) AdamW beta2 0.99 instead of 0.95
    (D) peak learning rate 6e-3 instead of 1e-2

1. Rank A-D by final validation loss (lowest first).
2. Which, if any, end below 3.0?

A repeat of the broken run with another init seed (model_seed 1) checks that
4.165 is not a one-seed accident.

Run:     PYTHONPATH=. uv run python -m experiments.a1_basics.p7_own_question
Answer:  PYTHONPATH=. uv run python -m experiments.a1_basics.p7_own_question --answer
"""

import sys

from launch import launch_training_jobs
from model_config import depth_model_config
from train import TrainConfig, checked_train_config, training_run_name

TAG = "p7-qknorm-rescue-v1"
BROKEN = dict(model_config=depth_model_config(8), qk_norm=False, learning_rate=1e-2)

OPTIONS = {
    "A warmup 10%": dict(warmup_percent=0.1),
    "B grad clip 0.1": dict(grad_norm=0.1),
    "C beta2 0.99": dict(beta2=0.99),
    "D lr 6e-3": dict(learning_rate=6e-3),
    "broken run, init seed 1": dict(model_seed=1),
}
RUNS = [
    TrainConfig(**{**BROKEN, **change}, run_name_suffix=TAG, tags=(TAG,))
    for change in OPTIONS.values()
]
# Reference: the original broken run from p2 (c2, d8): val loss 4.165.
BROKEN_REFERENCE = "p2-c2-no-qknorm-lr1e-2-v1"


def answer():
    from experiments.summary.tb_utils import final_val, is_finished

    results = {}
    for label, config in zip(OPTIONS, RUNS):
        name = training_run_name(checked_train_config(config))
        results[label] = final_val(name) if is_finished(name) else None
    reference = final_val(training_run_name(checked_train_config(
        TrainConfig(**BROKEN, run_name_suffix=BROKEN_REFERENCE, tags=(BROKEN_REFERENCE,)))))
    print(f"broken run (seed 42, from p2 c2):  {reference:.4f}")
    for label, loss in results.items():
        print(f"{label:<32} {loss:.4f}" if loss is not None else f"{label:<32} not finished")
    ranked = sorted((loss, label) for label, loss in results.items()
                    if label[0] in "ABCD" and loss is not None)
    print("ranking (best first): " + " < ".join(label.split()[0] for _, label in ranked))
    print("below 3.0: " + (", ".join(label.split()[0] for loss, label in ranked if loss < 3.0) or "none"))


def main():
    if "--answer" in sys.argv:
        answer()
    else:
        launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
