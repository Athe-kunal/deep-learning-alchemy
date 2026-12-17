from launch import launch_training_jobs
from model_config import depth_model_config
from train import TrainConfig


# ---------------------------------------------------------------------------
# (a) Four recipes on the d4-d9 ladder. Finished (24 runs); kept here for
#     reference and not launched again (see LAUNCH_PARTS).
#     Plots: experiments/summary/plot_scaling_law.py
# ---------------------------------------------------------------------------
A_RUNS = []
seen_configs = set()
for depth in range(4, 10):
    for learning_rate, lr_schedule, dropout in [
        (0.003, "linear", 0.0),
        (0.003, "constant", 0.0),
        (0.003, "linear", 0.2),
        (0.03, "linear", 0.0),
    ]:
        config_key = (depth, learning_rate, lr_schedule, dropout)
        if config_key in seen_configs:
            continue
        seen_configs.add(config_key)
        A_RUNS.append(
            TrainConfig(
                model_config=depth_model_config(depth),
                learning_rate=learning_rate,
                lr_schedule=lr_schedule,
                dropout=dropout,
            )
        )


def run(tag, depth, **kwargs):
    """One run at `depth`, tagged and suffixed with `tag` so names stay unique."""
    return TrainConfig(
        model_config=depth_model_config(depth),
        run_name_suffix=tag,
        tags=(tag,),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Extrapolation checks for (a). Pre-registered from the d4-d9 fits
# (plot_scaling_law.py): baseline d10 = 2.844. Dropout's gap to baseline
# shrank from +0.17 (d5) to +0.12 (d9); does it keep shrinking?
# ---------------------------------------------------------------------------
A_CHECK = "p2-a-extrapolation-v1"
A_EXTENSION_RUNS = [
    run(A_CHECK, 10),  # baseline d10, predicted 2.844
    run(A_CHECK, 11),  # baseline d11, reference for dropout d11
    run(A_CHECK, 10, dropout=0.2),
    run(A_CHECK, 11, dropout=0.2),
]

# ---------------------------------------------------------------------------
# (b) Change the slope while keeping a clean power law (9 runs).
# ---------------------------------------------------------------------------
# b1. Width-scaled LR: lr = 3e-3 * 8 / depth (lr ~ C^(-1/6), the handout's
#     scaling recipe). Expect a steeper, still straight curve. d8 = baseline.
B1_WIDTH_LR = "p2-b1-width-lr-v1"
B1_RUNS = [
    run(B1_WIDTH_LR, depth, learning_rate=round(3e-3 * 8 / depth, 6))
    for depth in (4, 5, 6, 7, 9)
]

# b2. Data scaling: d8 on 1/16 .. 1/2 of the 614M tokens (fresh data, no
#     repeats). Loss vs tokens has its own slope. 1/1 = the d8 baseline.
B2_DATA = "p2-b2-data-scaling-v1"
B2_RUNS = [run(B2_DATA, 8, num_epochs=fraction) for fraction in (1 / 16, 1 / 8, 1 / 4, 1 / 2)]

# ---------------------------------------------------------------------------
# (c) Break the scaling law (17 runs).
# ---------------------------------------------------------------------------
# c1. Repeated data: 37,500 sequences x 16 epochs = the same 614M tokens but
#     1/16 of the unique data. Bigger models memorize faster: expect the
#     curve to bend upward with size (handout p. 11).
C1_REPEAT = "p2-c1-repeated-data-v1"
C1_RUNS = [run(C1_REPEAT, depth, num_train_sequences=37_500, num_epochs=16.0) for depth in range(4, 9)]

# c2. No QK-norm at lr 1e-2: attention logits grow with width, so larger
#     models should spike or diverge first.
C2_NO_QK_NORM = "p2-c2-no-qknorm-lr1e-2-v1"
C2_RUNS = [run(C2_NO_QK_NORM, depth, qk_norm=False, learning_rate=1e-2) for depth in range(4, 9)]

# c3. Huge batch: bs 1024 (586 steps) at the sqrt-scaled lr 1.2e-2, with ~93
#     warmup steps like the bs 64 default. The large-batch penalty depends on
#     model size, so the gap to baseline should change with depth.
C3_HUGE_BATCH = "p2-c3-bs1024-v1"
C3_RUNS = [
    run(C3_HUGE_BATCH, depth, batch_size=1024, num_micro_batches=16,
        learning_rate=1.2e-2, warmup_percent=round(93 / (600_000 // 1024), 4))
    for depth in range(4, 9)
]

# c4. Extend lr 3e-2 (missed d9 by +0.045): does the bend grow or diverge?
C4_HIGH_LR = "p2-c4-lr3e-2-extension-v1"
C4_RUNS = [run(C4_HIGH_LR, depth, learning_rate=0.03) for depth in (10, 11)]

# Pick which parts to launch. "a" is finished; leave it out so it is not rerun.
PARTS = {
    "a": A_RUNS,
    "a-ext": A_EXTENSION_RUNS,
    "b1": B1_RUNS,
    "b2": B2_RUNS,
    "c1": C1_RUNS,
    "c2": C2_RUNS,
    "c3": C3_RUNS,
    "c4": C4_RUNS,
}
LAUNCH_PARTS = ("a-ext", "b1", "b2", "c1", "c2", "c3", "c4")
RUNS = [config for part in LAUNCH_PARTS for config in PARTS[part]]


def main():
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
