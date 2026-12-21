"""Problem 5 quiz (handout p. 16): the four candidate configs, drawn like the
handout's figure. First 25% of each run: raw train loss + a 51-step mean,
and an unsmoothed zoom on the first 800 steps.

    PYTHONPATH=. uv run python -m experiments.summary.plot_loss_curve_quiz
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from experiments.summary.plot_all_experiments import PLOT_DIR, TEXT, TEXT_MUTED, style_axes
from experiments.summary.tb_utils import final_val, finished, scalar

OUT_PATH = PLOT_DIR / "loss_curve_quiz.png"
STANDARD = "model-d8-lr0.003-tok614M-lr-tuning-v1"
CANDIDATES = {
    # option: (label, run, color)
    "A": ("A  standard d8", STANDARD, "#257de0"),
    "B": ("B  batch size 256", "model-d8-lr0.003-bs256-tok614M-batch-size-tuning-v1", "#f47230"),
    "C": ("C  lr 0.0003", "model-d8-lr0.0003-tok614M-lr-tuning-v1", "#00b894"),
    "D": ("D  lr 0.009", "model-d8-lr0.009-tok614M-p5-quiz-lr009-v1", "#f2a600"),
}
SMOOTH = 51


def rolling_mean(x, window=SMOOTH):
    pad = window // 2
    padded = np.pad(x, pad, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def main() -> None:
    runs = {k: v for k, v in CANDIDATES.items() if v[1] in finished([v[1]])}
    standard = final_val(STANDARD)
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5), gridspec_kw={"width_ratios": [1.3, 1, 0.8]})
    fig.subplots_adjust(wspace=0.3, bottom=0.25)
    ax_macro, ax_zoom, ax_final = axes
    print(f"{'option':<22}{'final val':>10}{'gap vs standard':>17}")
    for key, (label, name, color) in runs.items():
        steps, loss = scalar(name, "train_loss")
        quarter = steps <= steps.max() * 0.25
        ax_macro.plot(steps[quarter], loss[quarter], color=color, linewidth=0.6, alpha=0.35)
        ax_macro.plot(steps[quarter], rolling_mean(loss)[quarter], color=color, linewidth=1.8, label=label)
        early = steps <= 800
        ax_zoom.plot(steps[early], loss[early], color=color, linewidth=1.0, label=label)
        final = final_val(name)
        print(f"{label:<22}{final:>10.4f}{final - standard:>+17.4f}")
        i = list(CANDIDATES).index(key)
        ax_final.hlines(i, standard, final, color=color, linewidth=2.5)
        ax_final.scatter([final], [i], s=60, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        ax_final.annotate(f"{final - standard:+.3f}", (final, i), xytext=(8, 0), textcoords="offset points",
                          va="center", fontsize=9, color=TEXT)
    for ax in (ax_macro, ax_zoom):
        ax.set_ylim(2.9, 9.5)
        ax.set_xlabel("Optimizer step", fontsize=9, color=TEXT_MUTED)
        ax.set_ylabel("Train loss", fontsize=9, color=TEXT_MUTED)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax_macro.set_title("A. First 25% of training (faint = raw, solid = 51-step mean)", loc="left", fontsize=11,
                       color=TEXT, pad=10)
    ax_zoom.set_title("B. Early zoom, unsmoothed", loc="left", fontsize=11, color=TEXT, pad=10)
    ax_macro.text(0, -0.2, "Steps differ by batch size: bs 256 runs 2,343 steps, the others 9,375.",
                  transform=ax_macro.transAxes, va="top", fontsize=8.5, color=TEXT_MUTED)
    ax_final.axvline(standard, color=TEXT_MUTED, linewidth=1.2)
    ax_final.set_yticks(range(len(CANDIDATES)))
    ax_final.set_yticklabels([v[0] for v in CANDIDATES.values()], fontsize=9, color=TEXT)
    ax_final.invert_yaxis()
    ax_final.set_xlabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    ax_final.set_title("C. Terminal loss vs standard (2.926)", loc="left", fontsize=11, color=TEXT, pad=10)
    ax_final.text(0, -0.2, "Quiz bins: (a) ≤ +0.05, (b) ≤ +0.5, (c) > +0.5 finite,\n(d) diverged.",
                  transform=ax_final.transAxes, va="top", fontsize=8.5, color=TEXT_MUTED)
    for ax in axes:
        style_axes(ax)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n{OUT_PATH}")


if __name__ == "__main__":
    main()
