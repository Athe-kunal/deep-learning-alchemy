from launch import launch_training_jobs
from train import TrainConfig

LEARNING_RATE_SCHEDULES = ("linear","cos","constant","wsd0.2")
RUN_NAME = "weight-decay-learning-rate-v1"
CONSTANT_RUN_NAME = "constant-lr-warmup-v1"

# Keep warmup at the same number of optimizer steps as the bs=64 default
# (1% of 9375 steps = ~93 steps). warmup_percent is a fraction of total steps,
# and total steps = num_train_sequences / batch_size, so it must grow with batch size.
BASE_WARMUP_STEPS = 93
BASE_BATCH_SIZE = TrainConfig.batch_size


def warmup_percent_for(batch_size, num_train_sequences=TrainConfig.num_train_sequences):
    total_steps = num_train_sequences // batch_size
    return round(BASE_WARMUP_STEPS / total_steps, 4)


def run(tag, *, batch_size=BASE_BATCH_SIZE, warmup_steps=None, **kwargs):
    """One TrainConfig tagged `tag`.

    Batch sizes above 64 get ~93 warmup steps (warmup_percent_for) unless
    warmup_steps or warmup_percent is given, and use micro-batches of 64 so they
    fit in memory like the earlier bs 128/256/512 runs.
    """
    if warmup_steps is not None:
        total_steps = TrainConfig.num_train_sequences // batch_size
        kwargs["warmup_percent"] = round(warmup_steps / total_steps, 4)
    elif batch_size != BASE_BATCH_SIZE and "warmup_percent" not in kwargs:
        kwargs["warmup_percent"] = warmup_percent_for(batch_size)
    return TrainConfig(
        batch_size=batch_size,
        num_micro_batches=max(1, batch_size // BASE_BATCH_SIZE),
        run_name_suffix=tag,
        tags=(tag,),
        force_run=True,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# (a) One hyperparameter at a time on a x3 log axis around the d8 default
#     (lr 3e-3, bs 64, wd 0.1, warmup 1%, linear). Already done:
#     LR 1e-4..3e-2 (lr-tuning-v1), batch 64..1024 (batch-size-tuning-v1),
#     wd 0.1/0.2/0.3/0.4 (weight-decay-learning-rate-v1). 7 new runs.
# ---------------------------------------------------------------------------
A_SWEEPS = "a-sweeps-v1"
A_RUNS = [
    # Weight decay: 0.01, 0.033, [0.1], [0.3], 1.0
    run(A_SWEEPS, weight_decay=0.01),
    run(A_SWEEPS, weight_decay=0.033),
    run(A_SWEEPS, weight_decay=1.0),
    # Warmup: 0.1%, 0.33%, [1%], 3%, 9% of 9375 steps (~9, 31, 94, 281, 844 steps)
    run(A_SWEEPS, warmup_percent=0.001),
    run(A_SWEEPS, warmup_percent=0.0033),
    run(A_SWEEPS, warmup_percent=0.03),
    run(A_SWEEPS, warmup_percent=0.09),
]

# ---------------------------------------------------------------------------
# (b) Pairs that co-vary. 15 runs.
# ---------------------------------------------------------------------------
# LR x batch size: does the best LR keep following sqrt(batch)?
# Best so far: bs64 3e-3, bs128 4e-3, bs256 >=6e-3; sqrt rule says bs512 ~8.5e-3.
B_LR_BS = "b-lr-bs-v1"
# LR x weight decay: is lr*wd what matters (best wd ~ 1/lr)?
# Grid lr {1e-3, 3e-3, 1e-2} x wd {0.033, 0.1, 0.3}; the lr 3e-3 and wd 0.1 cells exist.
B_LR_WD = "b-lr-wd-v1"
# LR x warmup: do high LRs need (and become less noisy with) longer warmup?
B_LR_WARMUP = "b-lr-warmup-v1"
# Batch size x warmup: fixed tokens (1% = 23 steps at bs256) vs ~93 steps (done) vs ~280 steps.
B_BS_WARMUP = "b-bs-warmup-v1"
# Batch size x weight decay: fewer steps means less time for lr*wd to act.
B_BS_WD = "b-bs-wd-v1"
B_RUNS = [
    run(B_LR_BS, batch_size=256, learning_rate=1e-2),
    run(B_LR_BS, batch_size=512, learning_rate=6e-3),
    run(B_LR_BS, batch_size=512, learning_rate=1e-2),

    run(B_LR_WD, learning_rate=1e-3, weight_decay=0.033),
    run(B_LR_WD, learning_rate=1e-3, weight_decay=0.3),
    run(B_LR_WD, learning_rate=1e-2, weight_decay=0.033),
    run(B_LR_WD, learning_rate=1e-2, weight_decay=0.3),

    run(B_LR_WARMUP, learning_rate=1e-2, warmup_percent=0.03),
    run(B_LR_WARMUP, learning_rate=1e-2, warmup_percent=0.09),
    run(B_LR_WARMUP, learning_rate=3e-2, warmup_percent=0.03),
    run(B_LR_WARMUP, learning_rate=3e-2, warmup_percent=0.09),

    run(B_BS_WARMUP, batch_size=256, learning_rate=6e-3, warmup_percent=0.01),
    run(B_BS_WARMUP, batch_size=256, learning_rate=6e-3, warmup_steps=280),

    run(B_BS_WD, batch_size=256, learning_rate=6e-3, weight_decay=0.2),
    run(B_BS_WD, batch_size=256, learning_rate=6e-3, weight_decay=0.4),
]

# ---------------------------------------------------------------------------
# (c) Schedulers x the hyperparameters above, plus other optimizer knobs.
#     All four schedules exist at lr 3e-3 (lr-scheduler-tuning-v1,
#     constant-lr-warmup-v1). 19 runs.
# ---------------------------------------------------------------------------
# Schedule x LR: does the best LR move with the schedule?
C_SCHED_LR = "c-schedule-lr-v1"
# Schedule x weight decay: does wd matter more without a final LR decay?
C_SCHED_WD = "c-schedule-wd-v1"
# Schedule x batch size: same ranking at bs256 (fewer steps)?
C_SCHED_BS = "c-schedule-bs-v1"
# Schedule x warmup: wsd liked 20% warmup; does cosine like longer warmup too?
C_SCHED_WARMUP = "c-schedule-warmup-v1"
# Other knobs: WSD decay length/shape, Adam beta2, gradient clipping.
C_EXTRA = "c-extra-knobs-v1"
C_RUNS = [
    *[run(C_SCHED_LR, lr_schedule=s, learning_rate=lr)
      for s in ("cos", "wsd0.2", "constant") for lr in (1e-3, 1e-2)],

    *[run(C_SCHED_WD, lr_schedule=s, weight_decay=wd)
      for s in ("constant", "wsd0.2") for wd in (0.033, 0.3)],

    run(C_SCHED_BS, batch_size=256, learning_rate=6e-3, lr_schedule="cos"),
    run(C_SCHED_BS, batch_size=256, learning_rate=6e-3, lr_schedule="wsd0.2"),

    run(C_SCHED_WARMUP, lr_schedule="cos", warmup_percent=0.03),

    run(C_EXTRA, lr_schedule="wsd0.1"),
    run(C_EXTRA, lr_schedule="wsd0.4"),
    run(C_EXTRA, lr_schedule="wsdcos0.2"),
    # beta2 at lr 1e-2 (beta2 0.95 there already exists: 2.950).
    run(C_EXTRA, learning_rate=1e-2, beta2=0.99),
    run(C_EXTRA, learning_rate=1e-2, beta2=0.9),
    # No gradient clipping at lr 3e-2 (clip 1.0 there: 3.001 / 3.024).
    run(C_EXTRA, learning_rate=3e-2, grad_norm=None),
]

# ---------------------------------------------------------------------------
# Quiz check: the easy example question on p. 6 of a1_basics.pdf ranks
# A (lr 3e-3, bs 64), B (lr 1e-3, bs 128), C (lr 9e-3, bs 128). A is the
# default run and bs 128 lr 1e-2 stands in for C; B had no run. The question's
# config only sets lr and batch size, so warmup stays at the default 1%.
# ---------------------------------------------------------------------------
QUIZ_CHECK = "quiz-check-v1"
QUIZ_RUNS = [
    run(QUIZ_CHECK, batch_size=128, learning_rate=1e-3, warmup_percent=0.01),
]

# Quiz check: the medium example question on p. 7 of a1_basics.pdf. Peak lr 9e-3
# and wd 1.0 (lr x wd x steps ~ 84, far above the 3-10 that worked), same
# 600k-sequence budget. Rank A (wsd0.2, no warmup), B (wsd0.2, 20% warmup),
# C (linear, 10% warmup). Prediction #14 in predictions.md: C < B < A.
# ---------------------------------------------------------------------------
QUIZ_MEDIUM = "quiz-medium-v1"
QUIZ_MEDIUM_RUNS = [
    run(QUIZ_MEDIUM, learning_rate=9e-3, weight_decay=1.0, lr_schedule="wsd0.2", warmup_percent=0.0),  # A
    run(QUIZ_MEDIUM, learning_rate=9e-3, weight_decay=1.0, lr_schedule="wsd0.2", warmup_percent=0.2),  # B
    run(QUIZ_MEDIUM, learning_rate=9e-3, weight_decay=1.0, lr_schedule="linear", warmup_percent=0.1),  # C
]

# Pick which parts to launch. Each part queues on the GPUs given with --gpus.
# a, b, c and quiz are finished; force_run=True would retrain them if relaunched.
# quiz-medium A and B finished; C was interrupted before its first checkpoint,
# so only C is relaunched (force_run=True would retrain A and B too).
PARTS = {"a": A_RUNS, "b": B_RUNS, "c": C_RUNS, "quiz": QUIZ_RUNS, "quiz-medium": QUIZ_MEDIUM_RUNS,
         "quiz-medium-c": QUIZ_MEDIUM_RUNS[2:]}
LAUNCH_PARTS = ("quiz-medium-c",)
RUNS = [config for part in LAUNCH_PARTS for config in PARTS[part]]

# Finished runs, kept for reference (force_run=True would retrain them):
#   weight-decay-learning-rate-v1: lr {1e-3, 3e-3, 1e-2, 3e-2} at wd 0.1;
#     wd {0.2, 0.3, 0.4} at lr 3e-3
#   constant-lr-warmup-v1: lr 3e-3, constant schedule, 1% warmup
#   batch-size-128-lr-tuning-v1: bs128 lr {3e-3..3e-1}, bs256 lr 6e-3


def main():
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
