"""Problem 6 (c): move activation / gradient / parameter statistics on purpose.

Per-layer RMS of activations, gradients and parameters is logged by default
(TensorBoard "per-layer ... RMS" custom-scalar charts). Each run below changes
one hyperparameter of the default d8 recipe (lr 3e-3, wd 0.1, 1% warmup,
linear) to shift those statistics in a predictable place:

- wd 0: no pull toward zero, so weights (and activations) should keep
  growing, most visibly late in training.
- warmup 30%: small updates for the first 30% of training, so early weight /
  activation growth is delayed; the end state should be close to default.
- grad clip 0.1 (default 1.0): clips nearly every step early on, when
  gradients are largest, so it should shrink early updates but barely matter
  late, when gradient norms fall below the threshold.

Compare against the default run (model-d8-lr0.003-tok614M-lr-tuning-v1) and
the existing lr sweep (lr 1e-4 .. 3e-2), which scales everything at once.
"""

from launch import launch_training_jobs
from train import TrainConfig

P6_STATS = "p6-stats-v1"


def run(**changes):
    return TrainConfig(run_name_suffix=P6_STATS, tags=(P6_STATS,), **changes)


RUNS = [
    run(weight_decay=0.0),
    run(warmup_percent=0.3),
    run(grad_norm=0.1),
]


def main():
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
