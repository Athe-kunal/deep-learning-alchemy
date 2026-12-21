"""Follow-up runs of 2026-12-20: P3(c), P4(a) data point, P7 QK-norm rescue.

Writes three figures (one per prediction #24-#26) and results/followups_2026_12_20.csv:
- plots/p3c_capability_spread.png: seed spread at d6, d8, d10
- plots/p4_data_point.png: delete / insert / replace one sequence vs the reference
- plots/p7_qknorm_rescue.png: which intervention rescues no-QK-norm at lr 1e-2

    PYTHONPATH=. uv run python -m experiments.summary.plot_followups
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.summary.plot_all_experiments import GRID, PLOT_DIR, TEXT, TEXT_MUTED, style_axes
from experiments.summary.tb_utils import final_val, finished, scalar

CSV_PATH = Path(__file__).parent / "results" / "followups_2026_12_20.csv"
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY = "#8a8a8a"

SEED_GROUPS = {
    "d6": [f"model-d6-lr0.003-tok614M-ds{s}-ms{s}-d6-p3-capability-v1" for s in range(4, 12)],
    "d8": [f"model-d8-lr0.003-tok614M-ds{s}-ms{s}-standard-p3-seeds-v1" for s in range(4, 14)],
    "d10": [f"model-d10-lr0.003-tok614M-ds{s}-ms{s}-d10-p3-capability-v1" for s in range(4, 12)],
}

DET = "model-d8-lr0.003-tok614M-deterministic-"
P4_REFERENCE = DET + "deterministic-reference-1"
P4_RUNS = {
    "1 token flipped (P4, earlier)": DET + "perturb1tok-p4-token-flip-v1",
    "replace first sequence": DET + "data-replace_first-p4-data-point-v1",
    "delete first sequence": DET + "data-delete_first-p4-data-point-v1",
    "insert a sequence first": DET + "data-insert_first-p4-data-point-v1",
}

P7_RUNS = {
    # label: (run name, color, linestyle)
    "baseline: QK-norm, lr 3e-3": ("model-d8-lr0.003-tok614M-lr-tuning-v1", TEXT, ":"),
    "broken: no QK-norm, lr 1e-2": ("model-d8-lr0.01-tok614M-noqknorm-p2-c2-no-qknorm-lr1e-2-v1", GRAY, "-"),
    "broken, init seed 1": ("model-d8-lr0.01-tok614M-noqknorm-ms1-p7-qknorm-rescue-v1", GRAY, "--"),
    "A: warmup 10%": ("model-d8-lr0.01-tok614M-warmup0.1-noqknorm-p7-qknorm-rescue-v1", PALETTE[0], "-"),
    "B: grad clip 0.1": ("model-d8-lr0.01-tok614M-gn0.1-noqknorm-p7-qknorm-rescue-v1", PALETTE[1], "-"),
    "C: β2 0.99": ("model-d8-lr0.01-tok614M-noqknorm-b0.99-p7-qknorm-rescue-v1", PALETTE[2], "-"),
    "D: lr 6e-3": ("model-d8-lr0.006-tok614M-noqknorm-p7-qknorm-rescue-v1", PALETTE[3], "-"),
}


def smooth(y, k=101):
    pad = np.pad(y, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def save(fig, name):
    fig.savefig(PLOT_DIR / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", PLOT_DIR / name)


def plot_p3c(rows):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    rng = np.random.default_rng(0)
    ticks = []
    for i, (depth, names) in enumerate(SEED_GROUPS.items()):
        done = finished(names)
        v = np.array([final_val(n) for n in done])
        sd = np.std(v, ddof=1)
        rows += [{"experiment": "p3c", "group": depth, "run": n, "value": round(x, 6)} for n, x in zip(done, v)]
        dev = (v - v.mean()) * 1000
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), dev, s=48, color=PALETTE[0], edgecolor="white",
                   linewidth=1.5, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [sd * 1000] * 2, color=TEXT, lw=1.5)
        ax.plot([i - 0.25, i + 0.25], [-sd * 1000] * 2, color=TEXT, lw=1.5)
        ticks.append(f"{depth}\nSD {sd:.4f}\nn={len(v)}, mean {v.mean():.3f}")
    ax.axhline(0, color=GRID, lw=1)
    ax.set_xticks(range(3), ticks)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("final val loss − depth mean (×10⁻³)")
    ax.set_title("Seed spread vs model size (init + data seed varied, standard recipe)\n"
                 "bars = ±1 SD; an 8-seed SD is uncertain by about ±27%", fontsize=10, color=TEXT)
    style_axes(ax)
    save(fig, "p3c_capability_spread.png")


def plot_p4(rows):
    ref = final_val(P4_REFERENCE)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.axvspan(-2.8, 2.8, color="#eef4fc", zorder=0)
    ax.text(2.7, 3.55, "± init-seed SD (0.0028)", ha="right", va="center", fontsize=8.5, color=TEXT_MUTED)
    labels = list(P4_RUNS)
    for i, (label, name) in enumerate(P4_RUNS.items()):
        gap = (final_val(name) - ref) * 1000
        rows.append({"experiment": "p4a", "group": label, "run": name, "value": round(gap / 1000, 6)})
        color = GRAY if i == 0 else PALETTE[0]
        ax.plot([0, gap], [i, i], color=color, lw=2, zorder=2)
        ax.scatter([gap], [i], s=64, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(gap - 0.12, i + 0.28, f"{gap / 1000:+.5f}", ha="right", fontsize=9, color=TEXT)
    ax.axvline(0, color=TEXT_MUTED, lw=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(-0.6, 3.8)
    ax.set_xlim(-3.0, 3.0)
    ax.invert_yaxis()
    ax.set_xlabel(f"final val loss − deterministic reference ({ref:.4f}), ×10⁻³")
    ax.set_title("One training sequence changed (of 600k), everything else bit-identical", fontsize=10, color=TEXT)
    style_axes(ax)
    save(fig, "p4_data_point.png")


def plot_p7(rows):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.55})
    finals = {}
    for label, (name, color, ls) in P7_RUNS.items():
        steps, loss = scalar(name, "train_loss")
        ax.plot(steps, smooth(loss), color=color, ls=ls, lw=1.6, label=label)
        finals[label] = final_val(name)
        rows.append({"experiment": "p7", "group": label, "run": name, "value": round(finals[label], 6)})
    ax.set_ylim(2.8, 6.0)
    ax.set_xlabel("step")
    ax.set_ylabel("train loss (101-step mean)")
    ax.set_title("Training curves, d8", fontsize=10, color=TEXT)
    ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor=GRID, loc="upper right")
    style_axes(ax)

    order = sorted(finals, key=finals.get)
    for i, label in enumerate(order):
        name, color, _ = P7_RUNS[label]
        bx.barh(i, finals[label] - 2.5, left=2.5, height=0.6, color=color, edgecolor="white")
        bx.text(max(finals[label], 3.0) + 0.03, i, f"{finals[label]:.3f}", va="center", fontsize=9, color=TEXT)
    bx.axvline(3.0, color=PALETTE[7], lw=1.2, ls="--")
    bx.text(3.0, len(order) - 0.4, "3.0", color=TEXT, fontsize=9, ha="center")
    bx.set_yticks(range(len(order)), order)
    bx.set_xlim(2.5, 4.7)
    bx.set_ylim(len(order) - 0.2, -0.6)
    bx.set_xlabel("final val loss")
    bx.set_title("Final val loss, best at top", fontsize=10, color=TEXT)
    style_axes(bx)
    save(fig, "p7_qknorm_rescue.png")


def main():
    rows = []
    plot_p3c(rows)
    plot_p4(rows)
    plot_p7(rows)
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["experiment", "group", "run", "value"])
        w.writeheader()
        w.writerows(rows)
    print("wrote", CSV_PATH)


if __name__ == "__main__":
    main()
