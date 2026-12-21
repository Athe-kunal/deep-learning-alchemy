"""Problem 3: how much does the final loss vary, and what changes the spread?

- Deterministic, one source at a time: init seed only, data order only
  (both with reference-1 = seed 42 as the 4th sample).
- Normal kernels, paired model/data seeds 4-13 (the handout quiz, p. 14):
  standard recipe, lr 0.009, batch 16. Question: which change makes the
  sample SD of final val loss more than twice the standard recipe's?

Writes plots/seed_spread.png and results/p3_seed_spread.csv.

    PYTHONPATH=. uv run python -m experiments.summary.plot_seed_spread
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.summary.plot_all_experiments import GRID, PLOT_DIR, TEXT, TEXT_MUTED, style_axes
from experiments.summary.tb_utils import final_val, finished, scalar

OUT_PATH = PLOT_DIR / "seed_spread.png"
CSV_PATH = Path(__file__).parent / "results" / "p3_seed_spread.csv"
DET = "model-d8-lr0.003-tok614M-deterministic-"
REFERENCE = DET + "deterministic-reference-1"

GROUPS = {
    # key: (label, run names, color)
    "init": ("init seed\nonly (det.)", [REFERENCE] + [DET + f"ms{s}-p3-init-seed-v1" for s in (1, 2, 3)],
             "#8a8a8a"),
    "data": ("data order\nonly (det.)", [REFERENCE] + [DET + f"ds{s}-p3-data-seed-v1" for s in (1, 2, 3)],
             "#8a8a8a"),
    "standard": ("standard\nall sources",
                 [f"model-d8-lr0.003-tok614M-ds{s}-ms{s}-standard-p3-seeds-v1" for s in range(4, 14)], "#257de0"),
    "lr009": ("lr 0.009\nall sources",
              [f"model-d8-lr0.009-tok614M-ds{s}-ms{s}-lr009-p3-seeds-v1" for s in range(4, 14)], "#f47230"),
    "batch16": ("batch 16\nall sources",
                [f"model-d8-lr0.003-bs16-tok614M-ds{s}-ms{s}-batch16-p3-seeds-v1" for s in range(4, 14)], "#00b894"),
}


def main() -> None:
    finals, rows = {}, []
    for key, (label, names, _) in GROUPS.items():
        done = finished(names)
        finals[key] = np.array([final_val(n) for n in done])
        rows += [{"group": key, "run": n, "final_val": round(v, 6)} for n, v in zip(done, finals[key])]
    sd = {k: float(np.std(v, ddof=1)) if len(v) > 1 else float("nan") for k, v in finals.items()}
    print(f"\n{'group':<10}{'n':>3}{'mean':>9}{'SD':>9}{'SD / standard':>15}")
    for k, v in finals.items():
        ratio = sd[k] / sd["standard"] if sd["standard"] == sd["standard"] and len(v) > 1 else float("nan")
        mean = f"{v.mean():.4f}" if len(v) else "—"
        print(f"{k:<10}{len(v):>3}{mean:>9}{sd[k]:>9.4f}{ratio:>15.2f}")
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["group", "run", "final_val"])
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 3, figsize=(21, 6.8), gridspec_kw={"width_ratios": [1.5, 1, 1.2]})
    fig.subplots_adjust(wspace=0.38, bottom=0.25)

    # A. Every final loss, per group, centred on the group mean so spreads compare directly.
    ax = axes[0]
    keys = [k for k in GROUPS if len(finals[k])]
    for i, k in enumerate(keys):
        v = finals[k] - finals[k].mean()
        jitter = np.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else np.zeros(1)
        ax.scatter(i + jitter, v, s=50, color=GROUPS[k][2], edgecolor="white", linewidth=1.5, zorder=3)
        if len(v) > 1:
            ax.errorbar([i + 0.3], [0], yerr=[sd[k]], fmt="_", color=TEXT, capsize=5, markersize=12)
            ax.annotate(f"SD {sd[k]:.4f}\nn={len(v)}", (i + 0.3, sd[k]), xytext=(4, 4), textcoords="offset points",
                        fontsize=8, color=TEXT, zorder=4,
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    ax.axhline(0, color=GRID, linewidth=1.2, zorder=0)
    ax.set_xticks(range(len(keys)))
    ax.set_xlim(-0.5, len(keys) + 0.1)  # room for the last group's SD label
    ax.set_xticklabels([GROUPS[k][0] for k in keys], fontsize=8.5, color=TEXT)
    ax.set_ylabel("Final val loss − group mean", fontsize=9, color=TEXT_MUTED)
    ax.set_title("A. Spread of the final loss, per source / recipe", loc="left", fontsize=11, color=TEXT, pad=10)
    ax.text(0, -0.2, "Each dot is one run. Bars = ±1 sample SD. Grey groups vary one source with\n"
                     "deterministic kernels; coloured groups vary everything (normal kernels).",
            transform=ax.transAxes, va="top", fontsize=8.5, color=TEXT_MUTED)

    # B. SD ratio to standard: the quiz criterion (> 2x).
    ax = axes[1]
    quiz = [k for k in ("standard", "lr009", "batch16") if len(finals[k]) > 1]
    for i, k in enumerate(quiz):
        r = sd[k] / sd["standard"]
        ax.hlines(i, 0, r, color=GROUPS[k][2], linewidth=2.5)
        ax.scatter([r], [i], s=70, color=GROUPS[k][2], edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"{r:.2f}×", (r, i), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9,
                    color=TEXT)
    ax.axvline(2, color=TEXT_MUTED, linestyle=(0, (4, 3)), linewidth=1.4)
    ax.text(2, len(quiz) - 0.45, " 2× = quiz threshold", fontsize=8.5, color=TEXT_MUTED)
    ax.set_yticks(range(len(quiz)))
    ax.set_yticklabels([GROUPS[k][0].split("\n")[0] for k in quiz], fontsize=8.5, color=TEXT)
    ax.set_ylim(-0.6, len(quiz) - 0.2)
    ax.set_xlim(0, max([3.0] + [sd[k] / sd["standard"] * 1.25 for k in quiz]))
    ax.set_xlabel("Sample SD of final val loss ÷ standard recipe's", fontsize=9, color=TEXT_MUTED)
    ax.set_title("B. Quiz: which change more than doubles the SD?", loc="left", fontsize=11, color=TEXT, pad=10)
    ax.text(0, -0.2, "With n = 10, a sample SD is uncertain by about ±25%,\nso ratios near 2 are not decisive.",
            transform=ax.transAxes, va="top", fontsize=8.5, color=TEXT_MUTED)

    # C. Spread over training: SD across seeds of val loss at each eval.
    ax = axes[2]
    for k in quiz:
        names = finished(GROUPS[k][1])
        curves = [scalar(n, "val_loss") for n in names]
        n_eval = min(len(c[1]) for c in curves)
        progress = np.linspace(0, 1, n_eval + 1)[1:]
        stack = np.stack([c[1][-n_eval:] for c in curves])
        ax.plot(progress * 100, stack.std(axis=0, ddof=1), color=GROUPS[k][2], linewidth=1.8,
                label=GROUPS[k][0].split("\n")[0] + ", seeds 4–13")
    ax.set_yscale("log")
    ax.set_xlabel("Training progress (%)", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("SD of val loss across seeds (log)", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("C. How the spread evolves during training", loc="left", fontsize=11, color=TEXT, pad=10)
    ax.text(0, -0.2, "Seed-to-seed SD at every validation step.\nThe final value is what the quiz scores.",
            transform=ax.transAxes, va="top", fontsize=8.5, color=TEXT_MUTED)

    for ax in axes:
        style_axes(ax)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n{OUT_PATH}\n{CSV_PATH}")


if __name__ == "__main__":
    main()
