"""How hyperparameters interact: final validation loss across pairs of settings.

Uses every finished run with a linear schedule (whatever its tag) and lays the
results out by hyperparameter value instead of by experiment:

  A. LR x batch size: final loss vs learning rate, one line per batch size.
     Parallel curves = no interaction; an optimum that moves with batch size =
     interaction (the sqrt-batch LR rule predicts where it moves).
  B. LR x weight decay grid at bs 64. Empty cells are combinations not run yet.
  C. Final loss vs lr * wd. If only the product mattered, both series would lie
     on one curve.
  D. Final weight RMS vs sqrt(lr / wd), the AdamW equilibrium prediction.

Repeated configs are averaged and each repeat is drawn as a small dot.

    uv run python -m experiments.summary.plot_interactions
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize

from experiments.summary.plot_all_experiments import (
    DEFAULTS,
    GRID,
    PLOT_DIR,
    REFERENCE,
    SERIES_COLORS,
    TEXT,
    TEXT_MUTED,
    load_runs,
    style_axes,
)

OUT_PATH = PLOT_DIR / "interactions.png"

# Panel A y-range; worse runs are pinned to the top edge with a "^" marker.
LOSS_RANGE = (2.90, 3.30)
# Panel B colour range; cells outside it saturate.
GRID_LOSS_RANGE = (2.915, 3.05)
PARAM_KEY = "logging/rms/global/parameter"

# Single-hue sequential ramp (light -> dark = worse -> better loss).
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_seq", ["#eaf2fc", "#a9cbf2", "#5e9fe8", "#257de0", "#1a5aa6", "#0f3a6e"]
)


def lr_label(lr: float) -> str:
    return f"{lr:.0e}".replace("e-0", "e-")


def is_standard_recipe(cfg) -> bool:
    """Default optimizer settings and standard warmup (1%, or ~93 steps for bs > 64).

    Runs that change warmup, beta1/beta2 or clipping would otherwise be averaged
    into the (batch, lr, wd) cells as if they were repeats. Different model seeds
    are kept: those are real repeats.
    """
    bs = int(cfg["batch_size"])
    standard_warmups = {DEFAULTS.warmup_percent, round(93 / (DEFAULTS.num_train_sequences // bs), 4)}
    return (
        float(cfg.get("warmup_percent", DEFAULTS.warmup_percent)) in standard_warmups
        and cfg.get("beta1", DEFAULTS.beta1) == DEFAULTS.beta1
        and cfg.get("beta2", DEFAULTS.beta2) == DEFAULTS.beta2
        and cfg.get("grad_norm", DEFAULTS.grad_norm) == DEFAULTS.grad_norm
    )


def collect(writer: str):
    """Finished linear-schedule runs keyed by (batch, lr, wd); values are lists."""
    by_key = defaultdict(list)
    for runs in load_runs(writer).values():
        for run in runs:
            if run.status != "finished" or run.final_val is None:
                continue
            cfg = run.config
            if cfg.get("lr_schedule") != "linear" or not is_standard_recipe(cfg):
                continue
            param = run.record.final_metric(PARAM_KEY)
            key = (int(cfg["batch_size"]), float(cfg["optim_lr"]), float(cfg["weight_decay"]))
            by_key[key].append((run.final_val, param))
    return by_key


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def setup_log_lr_axis(ax, lrs):
    ax.set_xscale("log")
    # Label only the 1-3-10 grid so dense sweeps (4e-3, 5e-3, ...) don't collide.
    grid = [m * 10.0 ** e for e in range(-6, 1) for m in (1, 3)]
    ax.set_xticks([t for t in grid if min(lrs) / 1.01 <= t <= max(lrs) * 1.01])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: lr_label(v)))
    ax.xaxis.set_minor_locator(mticker.NullLocator())


def panel_lr_batch(ax, by_key):
    """A: loss vs LR, one line per batch size (wd 0.1 only, so wd isn't mixed in)."""
    low, high = LOSS_RANGE
    batch_sizes = sorted({bs for bs, _, wd in by_key if wd == 0.1})
    all_lrs = sorted({lr for bs, lr, wd in by_key if wd == 0.1})
    for index, bs in enumerate(batch_sizes):
        color = SERIES_COLORS[index % len(SERIES_COLORS)]
        points = sorted((lr, [v for v, _ in by_key[(bs, lr, 0.1)]]) for b, lr, wd in by_key if b == bs and wd == 0.1)
        xs = [lr for lr, _ in points]
        ys = [mean(vals) for _, vals in points]
        shown = [min(y, high) for y in ys]
        best_lr, best_y = min(zip(xs, ys), key=lambda p: p[1])
        label = f"bs {bs}" + (f"  (best {lr_label(best_lr)}: {best_y:.3f})" if len(xs) > 1 else f"  ({lr_label(best_lr)} only)")
        ax.plot(xs, shown, color=color, linewidth=2.0, zorder=2, label=label)
        for (lr, vals), y in zip(points, ys):
            if y > high:
                ax.scatter([lr], [high], marker="^", s=60, color=color, edgecolor="white", linewidth=1.5, zorder=4)
                ax.annotate(f"{y:.2f}", (lr, high), xytext=(0, -14), textcoords="offset points",
                            ha="center", fontsize=7.5, color=TEXT_MUTED)
            else:
                ax.scatter([lr], [y], s=40, color=color, edgecolor="white", linewidth=1.5, zorder=3)
                if len(vals) > 1:
                    ax.scatter([lr] * len(vals), vals, s=10, color=color, alpha=0.6, zorder=3)
        # Ring the best point per batch size.
        if best_y <= high and len(xs) > 1:
            ax.scatter([best_lr], [best_y], s=180, facecolor="none", edgecolor=color, linewidth=1.8, zorder=4)
    setup_log_lr_axis(ax, all_lrs)
    ax.set_ylim(low, high + 0.01)
    style_axes(ax)
    ax.set_xlabel("Learning rate", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, labelcolor=TEXT)
    ax.set_title("A. Learning rate × batch size (wd 0.1, linear)", loc="left", fontsize=11, color=TEXT, pad=44)
    ax.text(0.0, -0.2,
            "Ring = best LR per batch size. ^ = off scale (value shown). Small dots = repeats.\n"
            "Warmup is ~93 steps for most bs ≥ 128 runs, 1% for bs 64 and the lr 3e-3 batch sweep.",
            transform=ax.transAxes, fontsize=7.5, color=TEXT_MUTED, va="top")


def panel_lr_wd_grid(ax, by_key):
    """B: LR x weight decay grid at bs 64; blank cells were never run."""
    keys = [(lr, wd) for bs, lr, wd in by_key if bs == 64]
    lrs = sorted({lr for lr, _ in keys})
    wds = sorted({wd for _, wd in keys})
    norm = Normalize(*GRID_LOSS_RANGE)
    for col, lr in enumerate(lrs):
        for row, wd in enumerate(wds):
            vals = [v for v, _ in by_key.get((64, lr, wd), [])]
            if not vals:
                ax.add_patch(plt.Rectangle((col - 0.5, row - 0.5), 1, 1, facecolor="#f5f5f5",
                                           edgecolor="white", linewidth=2, hatch="///", zorder=1))
                ax.text(col, row, "not run", ha="center", va="center", fontsize=7, color="#9a9a9a")
                continue
            y = mean(vals)
            # Reverse so darker = lower (better) loss.
            shade = 1 - norm(np.clip(y, *GRID_LOSS_RANGE))
            ax.add_patch(plt.Rectangle((col - 0.5, row - 0.5), 1, 1, facecolor=SEQUENTIAL(shade),
                                       edgecolor="white", linewidth=2, zorder=1))
            ink = "white" if shade > 0.55 else TEXT
            text = f"{y:.3f}" + (f"\n(n={len(vals)})" if len(vals) > 1 else "")
            ax.text(col, row, text, ha="center", va="center", fontsize=8, color=ink,
                    fontweight="bold" if y == min(mean([v for v, _ in by_key[(64, l, w)]]) for l, w in keys) else "normal")
    ax.set_xlim(-0.5, len(lrs) - 0.5)
    ax.set_ylim(-0.5, len(wds) - 0.5)
    ax.set_xticks(range(len(lrs)), [lr_label(lr) for lr in lrs])
    ax.set_yticks(range(len(wds)), [f"{wd:g}" for wd in wds])
    ax.tick_params(colors=TEXT_MUTED, labelsize=9, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Learning rate", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("Weight decay", fontsize=9, color=TEXT_MUTED)
    ax.set_title("B. Learning rate × weight decay (bs 64, linear)", loc="left", fontsize=11, color=TEXT, pad=44)
    ax.text(0.0, -0.2,
            f"Final val loss; darker = lower. Colour saturates outside {GRID_LOSS_RANGE[0]}–{GRID_LOSS_RANGE[1]}. Bold = best.\n"
            "Hatched cells are the combinations to run next to see the full interaction.",
            transform=ax.transAxes, fontsize=7.5, color=TEXT_MUTED, va="top")


def lr_and_wd_series(by_key):
    """The two one-factor sweeps at bs 64: vary LR (wd 0.1) and vary WD (lr 3e-3)."""
    vary_lr = sorted((lr, wd, by_key[(64, lr, wd)]) for bs, lr, wd in by_key if bs == 64 and wd == 0.1)
    vary_wd = sorted((lr, wd, by_key[(64, lr, wd)]) for bs, lr, wd in by_key if bs == 64 and lr == 3e-3)
    return [("vary lr (wd 0.1)", vary_lr, "lr"), ("vary wd (lr 3e-3)", vary_wd, "wd")]


def point_label(lr, wd, varies):
    return lr_label(lr) if varies == "lr" else f"wd {wd:g}"


def panel_product(ax, by_key):
    """C: final loss vs lr*wd for both one-factor sweeps."""
    low, high = 2.90, 3.10
    for index, (name, points, varies) in enumerate(lr_and_wd_series(by_key)):
        color = SERIES_COLORS[index]
        xs = [lr * wd for lr, wd, _ in points]
        ys = [mean([v for v, _ in vals]) for _, _, vals in points]
        ax.plot(xs, [min(y, high) for y in ys], color=color, linewidth=2.0, zorder=2, label=name)
        for (lr, wd, _), x, y in zip(points, xs, ys):
            off = y > high
            ax.scatter([x], [min(y, high)], marker="^" if off else "o", s=40, color=color,
                       edgecolor="white", linewidth=1.5, zorder=3)
            text = point_label(lr, wd, varies) + (f" ({y:.2f})" if off else "")
            ax.annotate(text, (x, min(y, high)), xytext=(5, 6 if index == 0 else -12),
                        textcoords="offset points", fontsize=7.5, color=TEXT_MUTED)
    ax.set_xscale("log")
    ax.set_ylim(low, high + 0.01)
    style_axes(ax)
    ax.set_xlabel("lr × weight decay  (sets the equilibrium rotation rate of the weights)", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=TEXT)
    ax.set_title("C. Does only lr × wd matter?  (bs 64)", loc="left", fontsize=11, color=TEXT, pad=8)
    ax.text(0.0, -0.2,
            "If loss depended only on the product, both lines would lie on one curve.\n"
            "At the same lr × wd, raising wd beats raising lr: lr also matters on its own (update noise).",
            transform=ax.transAxes, fontsize=7.5, color=TEXT_MUTED, va="top")


def panel_equilibrium(ax, by_key):
    """D: final weight RMS vs sqrt(lr/wd), the AdamW steady-state prediction."""
    xs_all, ys_all = [], []
    for index, (name, points, varies) in enumerate(lr_and_wd_series(by_key)):
        color = SERIES_COLORS[index]
        xs = [math.sqrt(lr / wd) for lr, wd, _ in points]
        ys = [mean([p for _, p in vals]) for _, _, vals in points]
        ax.scatter(xs, ys, s=40, color=color, edgecolor="white", linewidth=1.5, zorder=3, label=name)
        for (lr, wd, _), x, y in zip(points, xs, ys):
            ax.annotate(point_label(lr, wd, varies), (x, y), xytext=(5, 6 if index == 0 else -12),
                        textcoords="offset points", fontsize=7.5, color=TEXT_MUTED)
        xs_all += xs
        ys_all += ys
    # Fit y = c * x through the origin on runs that have had time to equilibrate
    # (lr * wd * steps >> 1); the low-lr runs never leave their init norm.
    fit = [(x, y) for x, y in zip(xs_all, ys_all) if x >= 0.09]
    if fit:
        c = sum(x * y for x, y in fit) / sum(x * x for x, _ in fit)
        line_x = np.geomspace(min(xs_all), max(xs_all), 50)
        ax.plot(line_x, c * line_x, color=REFERENCE, linewidth=1.4, linestyle=(0, (4, 3)), zorder=1,
                label="‖W‖ ∝ √(lr / wd)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    style_axes(ax)
    ax.set_xlabel("√(lr / weight decay)", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("Final global weight RMS", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=TEXT)
    ax.set_title("D. Weight size is set by lr / wd  (bs 64)", loc="left", fontsize=11, color=TEXT, pad=8)
    ax.text(0.0, -0.2,
            "AdamW steady state: each step adds ~lr of random-walk growth and removes lr·wd·W.\n"
            "Very low LRs (1e-4, 3e-4) never reach equilibrium and stay at the init norm (~0.042).",
            transform=ax.transAxes, fontsize=7.5, color=TEXT_MUTED, va="top")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--writer", default="tensorboard")
    args = parser.parse_args()

    by_key = collect(args.writer)
    if not by_key:
        raise RuntimeError("No finished linear-schedule runs found.")

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.subplots_adjust(hspace=0.42, wspace=0.22)
    panel_lr_batch(axes[0, 0], by_key)
    panel_lr_wd_grid(axes[0, 1], by_key)
    panel_product(axes[1, 0], by_key)
    panel_equilibrium(axes[1, 1], by_key)

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"{'bs':<6}{'lr':<8}{'wd':<6}{'n':<3}{'final val':<11}{'weight rms':<11}")
    for (bs, lr, wd), vals in sorted(by_key.items()):
        losses = [v for v, _ in vals]
        print(f"{bs:<6}{lr_label(lr):<8}{wd:<6g}{len(vals):<3}{mean(losses):<11.4f}"
              f"{mean([p for _, p in vals]) or float('nan'):<11.4f}"
              + ("  repeats: " + ", ".join(f"{v:.4f}" for v in losses) if len(losses) > 1 else ""))
    print(OUT_PATH)


if __name__ == "__main__":
    main()
