"""Plot the learning rate over training for every schedule in lr_schedules.py.

Run from assignments-1/:
    uv run python scripts/plot_lr_schedules.py [--total 1000] [--warmup 100] [--out lr_schedules.png]
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lr_schedules import build_scheduler  # noqa: E402

SCHEDULES = [
    ("cos", "Cosine"),
    ("linear", "Linear decay"),
    ("const", "Constant"),
    ("wsd0.2", "WSD, linear decay (last 20%)"),
    ("wsdcos0.2", "WSD, cosine decay (last 20%)"),
]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # fixed categorical order
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def lr_curve(schedule, base_lr, warmup, total):
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=base_lr)
    sched = build_scheduler(opt, schedule, warmup, total)
    lrs = []
    for _ in range(total + 1):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return lrs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="lr_schedules.png")
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    steps = range(args.total + 1)
    for (key, name), color in zip(SCHEDULES, COLORS):
        const = key == "const"  # dashed + on top, so it stays visible where it overlaps WSD
        ax.plot(steps, lr_curve(key, args.lr, args.warmup, args.total),
                color=color, lw=2, label=name, solid_capstyle="round",
                ls=(0, (4, 3)) if const else "-", zorder=3 if const else 2)

    stable_end = args.total - int(args.total * 0.2)
    for x in (args.warmup, stable_end):
        ax.axvline(x, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
    ax.text(args.warmup, args.lr * 1.03, " warmup ends", color=MUTED, fontsize=8, va="bottom")
    ax.text(stable_end, args.lr * 1.03, " WSD decay starts", color=MUTED, fontsize=8, va="bottom")

    ax.set_title(f"Learning rate per step (peak {args.lr:g}, warmup {args.warmup}, "
                 f"{args.total} steps, min_lr 0)", color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel("step", color=MUTED)
    ax.set_ylabel("learning rate", color=MUTED)
    ax.set_xlim(0, args.total)
    ax.set_ylim(0, args.lr * 1.12)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower left")
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"saved {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
