"""How hyperparameters interact: final validation loss across pairs of settings.

Uses every finished run (whatever its tag) and lays the results out by
hyperparameter value instead of by experiment:

  A. LR x batch size: final loss vs LR, one line per batch size. An optimum
     that moves with batch size = interaction (sqrt-batch rule).
  B. LR x weight decay grid (bs 64, linear).
  C. LR x warmup grid (bs 64, wd 0.1, linear).
  D. Schedule x LR grid (bs 64, wd 0.1, 1% warmup).
  E. Schedule x weight decay grid (bs 64, lr 3e-3, 1% warmup).
  F. Final loss vs lr * wd * steps, one line per (batch, lr): if the best weight
     decay is set by this product, the minima line up.

Grid cells that were never run are hatched. Repeated configs are averaged.

    uv run python -m experiments.summary.plot_interactions
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize

from experiments.summary.plot_all_experiments import (
    DEFAULTS,
    PLOT_DIR,
    SERIES_COLORS,
    TEXT,
    TEXT_MUTED,
    load_runs,
    style_axes,
    warmup_was_skipped,
)

OUT_PATH = PLOT_DIR / "interactions.png"

# Panel A y-range; worse runs are pinned to the top edge with a "^" marker.
LOSS_RANGE = (2.90, 3.30)
# Heatmap colour range; cells outside it saturate.
GRID_LOSS_RANGE = (2.91, 3.06)
PARAM_KEY = "logging/rms/global/parameter"
SCHEDULES = ("linear", "cos", "wsd0.2", "constant")
BASE_WARMUP_STEPS = 93

# Single-hue sequential ramp (light -> dark = worse -> better loss).
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_seq", ["#eaf2fc", "#a9cbf2", "#5e9fe8", "#257de0", "#1a5aa6", "#0f3a6e"]
)


@dataclass(frozen=True)
class Point:
    bs: int
    lr: float
    wd: float
    warmup: float  # warmup_percent
    schedule: str
    default_optim: bool  # beta1/beta2/clipping at their defaults
    loss: float
    param_rms: float | None

    @property
    def steps(self) -> int:
        return DEFAULTS.num_train_sequences // self.bs

    @property
    def standard_warmup(self) -> bool:
        """1% (the default), or ~93 steps for batch sizes above 64."""
        return self.warmup in (DEFAULTS.warmup_percent, round(BASE_WARMUP_STEPS / self.steps, 4))


def lr_label(lr: float) -> str:
    return f"{lr:.0e}".replace("e-0", "e-")


def collect(writer: str) -> list[Point]:
    points = []
    for runs in load_runs(writer).values():
        for run in runs:
            if run.status != "finished" or run.final_val is None or warmup_was_skipped(run):
                continue
            cfg = run.config
            points.append(Point(
                bs=int(cfg["batch_size"]),
                lr=float(cfg["optim_lr"]),
                wd=float(cfg["weight_decay"]),
                warmup=float(cfg["warmup_percent"]),
                schedule=str(cfg["lr_schedule"]),
                default_optim=(
                    cfg.get("beta1", DEFAULTS.beta1) == DEFAULTS.beta1
                    and cfg.get("beta2", DEFAULTS.beta2) == DEFAULTS.beta2
                    and cfg.get("grad_norm", DEFAULTS.grad_norm) == DEFAULTS.grad_norm
                ),
                loss=run.final_val,
                param_rms=run.record.final_metric(PARAM_KEY),
            ))
    return points


def select(points, **fixed):
    """Points with default optimizer settings matching every fixed field."""
    out = []
    for p in points:
        if not p.default_optim:
            continue
        if all(
            (getattr(p, key) if key != "standard_warmup" else p.standard_warmup) == value
            for key, value in fixed.items()
        ):
            out.append(p)
    return out


def prefer_step_warmup(points):
    """For bs > 64, drop 1%-warmup runs when the same config also ran with ~93 steps.

    The early lr 3e-3 batch sweep used 1% warmup (few steps at large batch); later
    runs use ~93 steps. Keep the 1% runs only where nothing better exists, so the
    two recipes are never averaged together as if they were repeats.
    """
    def key(p):
        return (p.bs, p.lr, p.wd, p.schedule)

    with_steps = {key(p) for p in points if p.bs > 64 and p.warmup != DEFAULTS.warmup_percent}
    return [p for p in points
            if not (p.bs > 64 and p.warmup == DEFAULTS.warmup_percent and key(p) in with_steps)]


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def note(ax, text):
    ax.text(0.0, -0.17, text, transform=ax.transAxes, fontsize=7.5, color=TEXT_MUTED, va="top")


def title(ax, text, pad=8):
    ax.set_title(text, loc="left", fontsize=11, color=TEXT, pad=pad)


def setup_log_lr_axis(ax, lrs):
    ax.set_xscale("log")
    # Label only the 1-3-10 grid so dense sweeps (4e-3, 5e-3, ...) don't collide.
    grid = [m * 10.0 ** e for e in range(-6, 1) for m in (1, 3)]
    ax.set_xticks([t for t in grid if min(lrs) / 1.01 <= t <= max(lrs) * 1.01])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: lr_label(v)))
    ax.xaxis.set_minor_locator(mticker.NullLocator())


def heatmap(ax, cells, cols, rows, col_label, row_label, xlabel, ylabel):
    """cells: {(col, row): [losses]}. Darker = lower loss; bold = best; hatched = not run."""
    norm = Normalize(*GRID_LOSS_RANGE)
    means = {key: mean(vals) for key, vals in cells.items() if vals}
    best = min(means.values()) if means else None
    for ci, col in enumerate(cols):
        for ri, row in enumerate(rows):
            y = means.get((col, row))
            if y is None:
                ax.add_patch(plt.Rectangle((ci - 0.5, ri - 0.5), 1, 1, facecolor="#f5f5f5",
                                           edgecolor="white", linewidth=2, hatch="///", zorder=1))
                ax.text(ci, ri, "not run", ha="center", va="center", fontsize=7, color="#9a9a9a")
                continue
            shade = 1 - norm(np.clip(y, *GRID_LOSS_RANGE))
            ax.add_patch(plt.Rectangle((ci - 0.5, ri - 0.5), 1, 1, facecolor=SEQUENTIAL(shade),
                                       edgecolor="white", linewidth=2, zorder=1))
            n = len(cells[(col, row)])
            ax.text(ci, ri, f"{y:.3f}" + (f"\n(n={n})" if n > 1 else ""), ha="center", va="center",
                    fontsize=8, color="white" if shade > 0.55 else TEXT,
                    fontweight="bold" if y == best else "normal")
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.set_xticks(range(len(cols)), [col_label(c) for c in cols])
    ax.set_yticks(range(len(rows)), [row_label(r) for r in rows])
    ax.tick_params(colors=TEXT_MUTED, labelsize=9, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel(xlabel, fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=TEXT_MUTED)


def grid_cells(points, col_key, row_key):
    cells = defaultdict(list)
    for p in points:
        cells[(getattr(p, col_key), getattr(p, row_key))].append(p.loss)
    return cells


GRID_NOTE = (f"Final val loss; darker = lower, saturating outside {GRID_LOSS_RANGE[0]}–{GRID_LOSS_RANGE[1]}. "
             "Bold = best in panel.")


def panel_lr_batch(ax, points):
    """A: loss vs LR, one line per batch size (wd 0.1, linear, standard warmup)."""
    low, high = LOSS_RANGE
    pts = prefer_step_warmup(select(points, wd=0.1, schedule="linear", standard_warmup=True))
    by_bs = defaultdict(lambda: defaultdict(list))
    for p in pts:
        by_bs[p.bs][p.lr].append(p.loss)
    for index, bs in enumerate(sorted(by_bs)):
        color = SERIES_COLORS[index % len(SERIES_COLORS)]
        series = sorted(by_bs[bs].items())
        xs = [lr for lr, _ in series]
        ys = [mean(vals) for _, vals in series]
        best_lr, best_y = min(zip(xs, ys), key=lambda q: q[1])
        label = f"bs {bs}" + (f"  (best {lr_label(best_lr)}: {best_y:.3f})" if len(xs) > 1 else f"  ({lr_label(best_lr)} only)")
        ax.plot(xs, [min(y, high) for y in ys], color=color, linewidth=2.0, zorder=2, label=label)
        for (lr, vals), y in zip(series, ys):
            if y > high:
                ax.scatter([lr], [high], marker="^", s=60, color=color, edgecolor="white", linewidth=1.5, zorder=4)
                ax.annotate(f"{y:.2f}", (lr, high), xytext=(0, -14), textcoords="offset points",
                            ha="center", fontsize=7.5, color=TEXT_MUTED)
            else:
                ax.scatter([lr], [y], s=40, color=color, edgecolor="white", linewidth=1.5, zorder=3)
                if len(vals) > 1:
                    ax.scatter([lr] * len(vals), vals, s=10, color=color, alpha=0.6, zorder=3)
        if best_y <= high and len(xs) > 1:
            ax.scatter([best_lr], [best_y], s=180, facecolor="none", edgecolor=color, linewidth=1.8, zorder=4)
    setup_log_lr_axis(ax, [p.lr for p in pts])
    ax.set_ylim(low, high + 0.01)
    style_axes(ax)
    ax.set_xlabel("Learning rate", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, labelcolor=TEXT)
    title(ax, "A. Learning rate × batch size (wd 0.1, linear)", pad=44)
    note(ax, "Ring = best LR per batch size. ^ = off scale (value shown). Small dots = repeats.\n"
             "Warmup: 1% at bs 64 and in the lr 3e-3 batch sweep, ~93 steps otherwise.")


def panel_lr_wd(ax, points):
    pts = select(points, bs=64, schedule="linear", warmup=0.01)
    cells = grid_cells(pts, "lr", "wd")
    heatmap(ax, cells, sorted({p.lr for p in pts if p.lr >= 1e-3}), sorted({p.wd for p in pts}),
            lr_label, lambda w: f"{w:g}", "Learning rate", "Weight decay")
    title(ax, "B. Learning rate × weight decay (bs 64, linear, 1% warmup)", pad=44)
    note(ax, GRID_NOTE + "\nThe best wd falls as LR rises: 0.3 at 1e-3, 0.2 at 3e-3, 0.1 at 1e-2.")


def panel_lr_warmup(ax, points):
    pts = select(points, bs=64, schedule="linear", wd=0.1)
    cells = grid_cells(pts, "lr", "warmup")
    heatmap(ax, cells, sorted({p.lr for p in pts if p.lr >= 1e-3}), sorted({p.warmup for p in pts}),
            lr_label, lambda w: f"{w:.2%}".replace(".00%", "%"), "Learning rate", "Warmup (fraction of steps)")
    title(ax, "C. Learning rate × warmup (bs 64, wd 0.1, linear)", pad=44)
    note(ax, GRID_NOTE + "\nLonger warmup lets higher LRs work: with 9% warmup the best LR moves from 3e-3 to 1e-2.")


def panel_schedule_lr(ax, points):
    pts = [p for p in select(points, bs=64, wd=0.1, warmup=0.01) if p.schedule in SCHEDULES]
    cells = grid_cells(pts, "lr", "schedule")
    heatmap(ax, cells, sorted({p.lr for p in pts if 1e-3 <= p.lr <= 1e-2}), list(SCHEDULES),
            lr_label, str, "Learning rate", "Schedule")
    title(ax, "D. Schedule × learning rate (bs 64, wd 0.1, 1% warmup)")
    note(ax, GRID_NOTE + "\nSchedules that stay at peak LR longer (wsd, constant) prefer a lower peak LR.")


def panel_schedule_wd(ax, points):
    pts = [p for p in select(points, bs=64, lr=3e-3, warmup=0.01) if p.schedule in SCHEDULES]
    cells = grid_cells(pts, "wd", "schedule")
    heatmap(ax, cells, [wd for wd in sorted({p.wd for p in pts}) if 0.03 <= wd <= 0.3], list(SCHEDULES),
            lambda w: f"{w:g}", str, "Weight decay", "Schedule")
    title(ax, "E. Schedule × weight decay (bs 64, lr 3e-3, 1% warmup)")
    note(ax, GRID_NOTE + "\nOpposite trends: linear wants more wd, wsd and constant want less.")


def panel_decay_product(ax, points):
    """F: loss vs lr*wd*steps per (batch, lr): do the minima line up?"""
    pts = prefer_step_warmup(select(points, schedule="linear", standard_warmup=True))
    groups = defaultdict(list)
    for p in pts:
        groups[(p.bs, p.lr)].append(p)
    # Only (batch, lr) pairs where weight decay was actually varied.
    series = [(key, sorted(g, key=lambda p: p.wd)) for key, g in sorted(groups.items())
              if len({p.wd for p in g}) >= 3]
    for index, ((bs, lr), g) in enumerate(series):
        color = SERIES_COLORS[index % len(SERIES_COLORS)]
        by_wd = defaultdict(list)
        for p in g:
            by_wd[p.wd].append(p)
        wds = sorted(by_wd)
        xs = [lr * wd * by_wd[wd][0].steps for wd in wds]
        ys = [mean([p.loss for p in by_wd[wd]]) for wd in wds]
        ax.plot(xs, ys, color=color, linewidth=2.0, zorder=2, label=f"bs {bs}, lr {lr_label(lr)}")
        ax.scatter(xs, ys, s=36, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        best = int(np.argmin(ys))
        ax.scatter([xs[best]], [ys[best]], s=170, facecolor="none", edgecolor=color, linewidth=1.8, zorder=4)
        for wd, x, y in zip(wds, xs, ys):
            ax.annotate(f"{wd:g}", (x, y), xytext=(4, 5), textcoords="offset points", fontsize=7, color=TEXT_MUTED)
    ax.axvspan(3, 10, color="#f2f2f2", zorder=0)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    style_axes(ax)
    ax.set_xlabel("lr × weight decay × total steps", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, labelcolor=TEXT)
    title(ax, "F. Best weight decay is set by lr × wd × steps (linear)", pad=44)
    note(ax, "Point labels = weight decay; ring = best wd for that (batch, lr). Shaded band: 3–10.\n"
             "1 / (lr × wd) is AdamW's forgetting timescale in steps; the product is how many times it fits in training.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--writer", default="tensorboard")
    args = parser.parse_args()

    points = collect(args.writer)
    if not points:
        raise RuntimeError("No finished runs found.")

    fig, axes = plt.subplots(3, 2, figsize=(16, 20))
    fig.subplots_adjust(hspace=0.6, wspace=0.22)
    panel_lr_batch(axes[0, 0], points)
    panel_lr_wd(axes[0, 1], points)
    panel_lr_warmup(axes[1, 0], points)
    panel_decay_product(axes[1, 1], points)
    panel_schedule_lr(axes[2, 0], points)
    panel_schedule_wd(axes[2, 1], points)

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUT_PATH)


if __name__ == "__main__":
    main()
