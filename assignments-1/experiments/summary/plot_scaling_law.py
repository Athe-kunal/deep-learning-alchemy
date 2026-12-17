"""Scaling-law plot for experiments/a1_basics/p2_scaling_law_reliability.py.

Final validation loss vs body compute for the d4-d9 ladder (width = 64*depth,
fixed 614M training tokens), one series per recipe, each fitted with

    L(C) = a * C^(-alpha) + eps

where C = 6*N*D relative to d8 and N = 14.5 * depth * width^2 (the handout's
non-embedding parameter count). At fixed tokens C/C_d8 = (depth/8)^3.

Panels:
  A. Fit on all depths, extrapolated to d20.
  B. Pre-registration check: fit on d4-d7 only, then compare with d8 and d9.
  C. Residuals of the full fit: curvature here means the power law is wrong.

    PYTHONPATH=. uv run python -m experiments.summary.plot_scaling_law
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from experiments.summary.plot_all_experiments import (
    GRID, PLOT_DIR, SERIES_COLORS, TEXT, TEXT_MUTED, style_axes,
)
from train import TrainConfig

OUT_PATH = PLOT_DIR / "scaling_law.png"
TB_ROOT = Path(TrainConfig().tensorboard_dir)
RUN_PATTERN = re.compile(r"^model-d(\d+)-lr([0-9.]+)-tok614M(-constant|-dropout0\.2)?$")
REFERENCE_DEPTH = 8
EXTRAPOLATE_TO = 20
PILOT_MAX_DEPTH = 7  # panel B fits d4-d7 and predicts d8, d9

# Fixed order = fixed colors (never re-assigned when a recipe is missing).
RECIPES = [
    ("baseline", "baseline (lr 3e-3, linear)"),
    ("constant", "constant LR schedule"),
    ("dropout", "dropout 0.2"),
    ("lr0.03", "lr 3e-2"),
]


@dataclass
class Point:
    recipe: str
    depth: int
    loss: float

    @property
    def compute(self) -> float:
        return (self.depth / REFERENCE_DEPTH) ** 3


def recipe_of(lr: str, suffix: str | None) -> str | None:
    if suffix == "-constant":
        return "constant"
    if suffix == "-dropout0.2":
        return "dropout"
    if float(lr) == 0.03:
        return "lr0.03"
    if float(lr) == 0.003:
        return "baseline"
    return None


def final_val_loss(run_dir: Path) -> float | None:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    if "val_loss" not in acc.Tags()["scalars"]:
        return None
    return acc.Scalars("val_loss")[-1].value


def load_points() -> list[Point]:
    points = []
    for run_dir in sorted(TB_ROOT.iterdir()):
        match = RUN_PATTERN.match(run_dir.name)
        meta_path = run_dir / "run_meta.json"
        if not match or not meta_path.exists():
            continue
        if json.loads(meta_path.read_text()).get("state") != "finished":
            print(f"skipping unfinished run: {run_dir.name}")
            continue
        recipe = recipe_of(match.group(2), match.group(3))
        loss = final_val_loss(run_dir)
        if recipe is None or loss is None or not np.isfinite(loss):
            continue
        points.append(Point(recipe, int(match.group(1)), loss))
    return points


def fit_power_law(compute, loss):
    """Least-squares fit of L = a*C^-alpha + eps; returns (a, alpha, eps).

    For each eps on a grid below min(L), log(L - eps) is linear in log C, so
    a and alpha come from a straight-line fit; keep the eps with the lowest
    squared error in loss space.
    """
    compute, loss = np.asarray(compute), np.asarray(loss)
    best = None
    for eps in np.linspace(0.0, loss.min() - 1e-4, 4000):
        slope, intercept = np.polyfit(np.log(compute), np.log(loss - eps), 1)
        pred = np.exp(intercept) * compute ** slope + eps
        sse = float(np.sum((pred - loss) ** 2))
        if best is None or sse < best[0]:
            best = (sse, np.exp(intercept), -slope, eps)
    _, a, alpha, eps = best
    return a, alpha, eps


def predict(params, compute):
    a, alpha, eps = params
    return a * np.asarray(compute) ** (-alpha) + eps


def depth_axis(ax, max_depth):
    depths = [4, 6, 8, 10, 12, 16, 20][: 1 + sum(d <= max_depth for d in [6, 8, 10, 12, 16, 20])]
    ax.set_xscale("log")
    ax.set_xticks([(d / REFERENCE_DEPTH) ** 3 for d in depths])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"d{round(REFERENCE_DEPTH * v ** (1 / 3))}\n{v:.2g}×"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel("Model (body compute relative to d8, fixed 614M tokens)", fontsize=9, color=TEXT_MUTED)


def by_recipe(points):
    groups = {}
    for p in sorted(points, key=lambda p: p.depth):
        groups.setdefault(p.recipe, []).append(p)
    return groups


def main() -> None:
    points = load_points()
    groups = by_recipe(points)
    print(f"{len(points)} finished runs")

    fig, axes = plt.subplots(1, 3, figsize=(20, 6.8), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    fig.subplots_adjust(wspace=0.28, bottom=0.27, top=0.85)
    far = np.geomspace(min(p.compute for p in points), (EXTRAPOLATE_TO / REFERENCE_DEPTH) ** 3, 200)

    print(f"\n{'recipe':<28}{'alpha':>7}{'eps':>8}{'a':>8}   d8 / d9 measured   d{EXTRAPOLATE_TO} predicted"
          "   | pilot d4-d7: d8 err, d9 err")
    ax_fit, ax_pilot, ax_resid = axes
    for index, (key, label) in enumerate(RECIPES):
        pts = groups.get(key, [])
        if len(pts) < 4:
            continue
        color = SERIES_COLORS[index]
        c = np.array([p.compute for p in pts])
        y = np.array([p.loss for p in pts])
        depths = [p.depth for p in pts]

        # A: full fit, extrapolated.
        params = fit_power_law(c, y)
        far_pred = predict(params, far)
        d_far = predict(params, (EXTRAPOLATE_TO / REFERENCE_DEPTH) ** 3)
        ax_fit.plot(far, far_pred, color=color, linewidth=1.6, linestyle=(0, (4, 3)), zorder=2)
        ax_fit.plot(c, predict(params, c), color=color, linewidth=2.0, zorder=2)
        ax_fit.scatter(c, y, s=40, color=color, edgecolor="white", linewidth=1.5, zorder=3,
                       label=f"{label}:  α={params[1]:.2f}, ε={params[2]:.2f}")
        ax_fit.annotate(f"{d_far:.3f}", (far[-1], far_pred[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT)

        # B: pilot fit on d4-d7, judged on d8-d9.
        pilot = [(ci, yi) for ci, yi, d in zip(c, y, depths) if d <= PILOT_MAX_DEPTH]
        held = [(ci, yi, d) for ci, yi, d in zip(c, y, depths) if d > PILOT_MAX_DEPTH]
        pilot_params = fit_power_law(*zip(*pilot))
        grid = np.geomspace(c.min(), c.max(), 100)
        ax_pilot.plot(grid, predict(pilot_params, grid), color=color, linewidth=1.6, linestyle=(0, (4, 3)), zorder=2)
        ax_pilot.scatter(*zip(*pilot), s=40, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        errors = []
        for ci, yi, d in held:
            ax_pilot.scatter([ci], [yi], s=70, facecolor="white", edgecolor=color, linewidth=2.0, zorder=4)
            errors.append(f"{yi - float(predict(pilot_params, ci)):+.3f}")

        # C: residuals of the full fit.
        resid = y - predict(params, c)
        ax_resid.plot(c, resid, color=color, linewidth=1.6, marker="o", markersize=5,
                      markeredgecolor="white", zorder=3)

        measured = " / ".join(f"{p.loss:.3f}" for p in pts if p.depth >= 8)
        print(f"{label:<28}{params[1]:>7.3f}{params[2]:>8.3f}{params[0]:>8.3f}   {measured:<19}"
              f"{d_far:>10.3f}      |  {', '.join(errors)}")

    # Panel A styling
    style_axes(ax_fit)
    depth_axis(ax_fit, EXTRAPOLATE_TO)
    ax_fit.axvspan((9.5 / REFERENCE_DEPTH) ** 3, far[-1] * 1.05, color="#f4f4f4", zorder=0)
    ax_fit.text((10 / REFERENCE_DEPTH) ** 3, ax_fit.get_ylim()[1], "extrapolation", va="top",
                fontsize=8.5, color=TEXT_MUTED)
    ax_fit.set_ylabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    handles, labels = ax_fit.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.09, 1.0),
               ncol=4, labelcolor=TEXT, markerscale=1.3)
    ax_fit.set_title("A. Fit on d4–d9, extrapolated to d20", loc="left", fontsize=11, color=TEXT, pad=10)
    ax_fit.text(0, -0.2, "L = a·C^(−α) + ε fitted per recipe (solid), extended to d20 (dashed);\n"
                         "numbers at right are the predicted d20 losses.",
                transform=ax_fit.transAxes, va="top", fontsize=8.5, color=TEXT_MUTED)

    # Panel B styling
    style_axes(ax_pilot)
    depth_axis(ax_pilot, 9)
    ax_pilot.set_ylabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    ax_pilot.set_title("B. Pre-registered: fit d4–d7, then check d8, d9", loc="left", fontsize=11,
                       color=TEXT, pad=10)
    ax_pilot.text(0, -0.2, "Filled = pilot runs used in the fit; hollow = held-out d8, d9.\n"
                           "Dashed = the pilot fit's prediction.",
                  transform=ax_pilot.transAxes, va="top", fontsize=8.5, color=TEXT_MUTED)

    # Panel C styling
    style_axes(ax_resid)
    depth_axis(ax_resid, 9)
    ax_resid.axhline(0, color=GRID, linewidth=1.2, zorder=1)
    ax_resid.set_ylabel("Measured − fitted loss", fontsize=9, color=TEXT_MUTED)
    ax_resid.set_title("C. Residuals of the full fit", loc="left", fontsize=11, color=TEXT, pad=10)
    ax_resid.text(0, -0.2, "Random scatter around 0 = power law fits.\n"
                           "A smooth bend = the trend is curving away from it.",
                  transform=ax_resid.transAxes, va="top", fontsize=8.5, color=TEXT_MUTED)

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n{OUT_PATH}")


if __name__ == "__main__":
    main()
