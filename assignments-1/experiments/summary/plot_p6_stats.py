"""Problem 6: activation, gradient and parameter RMS.

Row 1 (P6 a): the default d8 run, per layer, at the start / middle / end of
training: block-output activation, down_proj gradient, down_proj parameter.
Row 2 (P6 c): global RMS over training for the default run vs runs that
change one hyperparameter to move these statistics (wd 0, warmup 30%,
grad clip 0.1).

    PYTHONPATH=. uv run python -m experiments.summary.plot_p6_stats
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from experiments.summary.plot_all_experiments import PLOT_DIR, TEXT, TEXT_MUTED, style_axes
from experiments.summary.tb_utils import finished, scalar

OUT_PATH = PLOT_DIR / "p6_stats.png"
DEFAULT = "model-d8-lr0.003-tok614M-lr-tuning-v1"
N_LAYERS = 8
INTERVENTIONS = {
    # run: (label, color)  (default drawn as a dashed neutral reference)
    "model-d8-lr0.003-tok614M-wd0.0-p6-stats-v1": ("weight decay 0", "#257de0"),
    "model-d8-lr0.003-tok614M-warmup0.3-p6-stats-v1": ("warmup 30%", "#f47230"),
    "model-d8-lr0.003-tok614M-gn0.1-p6-stats-v1": ("grad clip 0.1", "#00b894"),
}
# Ordinal times -> one hue, light to dark.
TIME_SHADES = {"start": "#9dc8f7", "middle": "#257de0", "end": "#0e3d7e"}
PER_LAYER = [
    ("activation", "", "Block output activation RMS"),
    ("gradient", ".mlp.down_proj", "mlp.down_proj gradient RMS"),
    ("parameter", ".mlp.down_proj", "mlp.down_proj parameter RMS"),
]


def per_layer(run, kind, sub):
    values = {}
    for layer in range(N_LAYERS):
        steps, v = scalar(run, f"logging/rms/model.layers.{layer}{sub}/{kind}")
        values[layer] = (steps, v)
    return values


def main() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(21, 12))
    fig.subplots_adjust(wspace=0.3, hspace=0.5)

    for ax, (kind, sub, name) in zip(axes[0], PER_LAYER):
        values = per_layer(DEFAULT, kind, sub)
        steps = values[0][0]
        picks = {"start": 0, "middle": len(steps) // 2, "end": len(steps) - 1}
        for when, idx in picks.items():
            y = [values[layer][1][idx] for layer in range(N_LAYERS)]
            ax.plot(range(1, N_LAYERS + 1), y, color=TIME_SHADES[when], linewidth=1.8, marker="o", markersize=5,
                    markeredgecolor="white", label=f"{when} (step {steps[idx]})")
            print(f"{name:<32}{when:<7} " + " ".join(f"{v:.3g}" for v in y))
        ax.set_yscale("log")
        ax.set_xticks(range(1, N_LAYERS + 1))
        ax.set_xlabel("Layer", fontsize=9, color=TEXT_MUTED)
        ax.set_ylabel(f"{name} (log)", fontsize=9, color=TEXT_MUTED)
        ax.legend(frameon=False, fontsize=8.5)
        ax.set_title(f"{'ABC'[PER_LAYER.index((kind, sub, name))]}. Default run: {name} by layer", loc="left",
                     fontsize=11, color=TEXT, pad=10)

    runs = finished(list(INTERVENTIONS))
    for i, (ax, kind) in enumerate(zip(axes[1], ("activation", "gradient", "parameter"))):
        steps, v = scalar(DEFAULT, f"logging/rms/global/{kind}")
        ax.plot(steps, v, color=TEXT_MUTED, linewidth=1.6, linestyle=(0, (4, 3)), label="default recipe")
        for run in runs:
            label, color = INTERVENTIONS[run]
            s, y = scalar(run, f"logging/rms/global/{kind}")
            ax.plot(s, y, color=color, linewidth=1.8, label=label)
            print(f"global {kind:<11}{label:<16} start {y[0]:.3g}  middle {y[len(y) // 2]:.3g}  end {y[-1]:.3g}"
                  f"   (default end {v[-1]:.3g})")
        ax.set_yscale("log")
        ax.set_xlabel("Optimizer step", fontsize=9, color=TEXT_MUTED)
        ax.set_ylabel(f"Global {kind} RMS (log)", fontsize=9, color=TEXT_MUTED)
        ax.legend(frameon=False, fontsize=8.5)
        ax.set_title(f"{'DEF'[i]}. Moving the global {kind} RMS", loc="left", fontsize=11, color=TEXT, pad=10)

    for ax in axes.flat:
        style_axes(ax)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n{OUT_PATH}")


if __name__ == "__main__":
    main()
