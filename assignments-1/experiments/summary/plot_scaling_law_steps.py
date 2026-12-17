"""Step-by-step walkthrough of the scaling-law fit, on the baseline recipe.

Each panel adds one idea:
  1. Raw data: final loss vs depth.
  2. Depth -> compute: C = 6*N*D relative to d8, plotted on a linear axis.
  3. Log compute axis: the curve still bends.
  4. Why it bends: a floor eps. log(L - eps) vs log C for several eps guesses.
  5. Pick eps: fit error for every guess; the minimum is the fitted floor.
  6. Result: the fitted curve back in loss space, extrapolated to d20.

    PYTHONPATH=. uv run python -m experiments.summary.plot_scaling_law_steps
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from experiments.summary.plot_all_experiments import (
    GRID, PLOT_DIR, SERIES_COLORS, TEXT, TEXT_MUTED, style_axes,
)
from experiments.summary.plot_scaling_law import (
    EXTRAPOLATE_TO, REFERENCE_DEPTH, TB_ROOT, final_val_loss, fit_power_law, predict,
)

OUT_PATH = PLOT_DIR / "scaling_law_steps.png"
TOKENS = 614.4e6
BLUE = SERIES_COLORS[0]


def body_params(depth: int) -> float:
    width = 64 * depth
    return 14.5 * depth * width**2


def depth_ticks(ax, depths):
    ax.set_xticks([(d / REFERENCE_DEPTH) ** 3 for d in depths])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"d{round(REFERENCE_DEPTH * v ** (1 / 3))}\n{v:.2g}"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())


def note(ax, text):
    ax.text(0, -0.24, text, transform=ax.transAxes, va="top", fontsize=8.5, color=TEXT_MUTED)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=11, color=TEXT, pad=10)


def dots(ax, x, y, **kwargs):
    ax.scatter(x, y, s=46, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3, **kwargs)


def main() -> None:
    depths = np.arange(4, 10)
    losses = np.array([final_val_loss(TB_ROOT / f"model-d{d}-lr0.003-tok614M") for d in depths])
    n = np.array([body_params(d) for d in depths])
    flops = 6 * n * TOKENS
    c = flops / (6 * body_params(REFERENCE_DEPTH) * TOKENS)

    a, alpha, eps = fit_power_law(c, losses)

    print(f"{'depth':<7}{'width':>6}{'N (M)':>9}{'FLOPs':>11}{'C':>7}{'loss':>8}")
    for d, ni, fi, ci, li in zip(depths, n, flops, c, losses):
        print(f"d{d:<6}{64 * d:>6}{ni / 1e6:>9.1f}{fi:>11.2e}{ci:>7.3f}{li:>8.4f}")
    print(f"\nfit: a={a:.4f}  alpha={alpha:.4f}  eps={eps:.4f}")
    for d in (8, 9, 10, 12, 16, 20):
        print(f"  predicted d{d}: {float(predict((a, alpha, eps), (d / REFERENCE_DEPTH) ** 3)):.4f}")

    fig, axes = plt.subplots(2, 3, figsize=(19, 11.5))
    fig.subplots_adjust(hspace=0.62, wspace=0.3)
    (ax1, ax2, ax3), (ax4, ax5, ax6) = axes

    # 1. Raw data
    dots(ax1, depths, losses)
    ax1.plot(depths, losses, color=BLUE, linewidth=1.2, alpha=0.5, zorder=2)
    for d, l in zip(depths, losses):
        ax1.annotate(f"{l:.3f}", (d, l), xytext=(6, 4), textcoords="offset points", fontsize=8, color=TEXT)
    ax1.set_xlabel("Depth (layers; width = 64 × depth)", fontsize=9, color=TEXT_MUTED)
    ax1.set_ylabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    title(ax1, "1. Raw data: loss vs depth")
    note(ax1, "Six runs, same recipe and 614M tokens; only the model size changes.\n"
              "Depth is not a good x-axis: one extra layer at d4 adds far less compute than at d9.")

    # 2. Compute on a linear axis
    dots(ax2, c, losses)
    ax2.plot(c, losses, color=BLUE, linewidth=1.2, alpha=0.5, zorder=2)
    for d, ci, l in zip(depths, c, losses):
        ax2.annotate(f"d{d}: C={ci:.2f}", (ci, l), xytext=(6, 4), textcoords="offset points", fontsize=8,
                     color=TEXT)
    ax2.set_xlabel("C = compute / compute of d8", fontsize=9, color=TEXT_MUTED)
    ax2.set_ylabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    title(ax2, "2. Convert size to compute")
    note(ax2, "N = 14.5 · depth · width² (non-embedding params);  FLOPs = 6 · N · tokens.\n"
              "Tokens are fixed, so C = (depth / 8)³: d4 = 0.125, d8 = 1, d9 = 1.42.\n"
              "Small models are bunched at the left: equal steps in C are not equal in effect.")

    # 3. Log compute axis
    dots(ax3, c, losses)
    slope, intercept = np.polyfit(np.log(c), losses, 1)
    grid = np.geomspace(c.min(), c.max(), 50)
    ax3.plot(grid, slope * np.log(grid) + intercept, color=TEXT_MUTED, linewidth=1.2,
             linestyle=(0, (4, 3)), zorder=2, label="straight line in log C")
    ax3.set_xscale("log")
    depth_ticks(ax3, depths)
    ax3.set_xlabel("C (log scale)", fontsize=9, color=TEXT_MUTED)
    ax3.set_ylabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    ax3.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=TEXT)
    title(ax3, "3. Log compute axis")
    note(ax3, "Each doubling of compute now gets equal width. The points almost form a line,\n"
              "but they bend: the drop per doubling shrinks as models grow. A straight line\n"
              "would eventually predict negative loss, so something must flatten it.")

    # 4. The floor: log(L - eps) vs log C for several guesses
    guesses = [(0.0, "ε = 0 (no floor)"), (eps, f"ε = {eps:.2f} (best)"), (2.8, "ε = 2.80 (too high)")]
    for index, (guess, label) in enumerate(guesses):
        color = [SERIES_COLORS[1], BLUE, SERIES_COLORS[3]][index]
        y = losses - guess
        s, i = np.polyfit(np.log(c), np.log(y), 1)
        # normalise each series to 1 at d8 so the three shapes share one axis
        ref = np.exp(i)
        ax4.scatter(c, y / ref, s=40, color=color, edgecolor="white", linewidth=1.5, zorder=3, label=label)
        ax4.plot(grid, np.exp(i) * grid**s / ref, color=color, linewidth=1.4, linestyle=(0, (4, 3)), zorder=2)
    ax4.set_xscale("log")
    depth_ticks(ax4, depths)
    ax4.set_yscale("log")
    ax4.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax4.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax4.set_xlabel("C (log scale)", fontsize=9, color=TEXT_MUTED)
    ax4.set_ylabel("(L − ε), scaled to 1 at d8 (log scale)", fontsize=9, color=TEXT_MUTED)
    ax4.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=TEXT)
    title(ax4, "4. Subtract a floor ε, then use log–log")
    note(ax4, "Model: L = a · C^(−α) + ε. Subtracting the right ε turns the curve into a\n"
              "straight line on log–log axes, with slope −α. Too small an ε leaves a bend;\n"
              "too large an ε bends it the other way. Dashed = best straight line for each guess.")

    # 5. Error for every eps guess
    eps_grid = np.linspace(0.0, losses.min() - 1e-3, 1500)
    sse = []
    for guess in eps_grid:
        s, i = np.polyfit(np.log(c), np.log(losses - guess), 1)
        sse.append(np.sum((np.exp(i) * c**s + guess - losses) ** 2))
    rmse = np.sqrt(np.array(sse) / len(losses))
    near = eps_grid[rmse <= 2 * rmse.min()]
    print(f"eps within 2x of the best fit error: {near.min():.2f} to {near.max():.2f}")
    ax5.axvspan(near.min(), near.max(), color="#eef4fc", zorder=0)
    ax5.plot(eps_grid, rmse, color=BLUE, linewidth=2.0, zorder=2)
    ax5.scatter([eps], [np.sqrt(min(sse) / len(losses))], s=110, facecolor="none", edgecolor=BLUE,
                linewidth=2.0, zorder=3)
    ax5.annotate(f"best ε = {eps:.2f}\nα = {alpha:.3f}, a = {a:.3f}", (eps, np.sqrt(min(sse) / len(losses))),
                 xytext=(-110, 40), textcoords="offset points", fontsize=8.5, color=TEXT,
                 arrowprops=dict(arrowstyle="-", color=TEXT_MUTED, linewidth=0.8))
    ax5.set_yscale("log")
    ax5.set_xlabel("ε guess", fontsize=9, color=TEXT_MUTED)
    ax5.set_ylabel("RMS fit error in loss (log scale)", fontsize=9, color=TEXT_MUTED)
    title(ax5, "5. Try every ε, keep the best")
    note(ax5, "For each ε: fit a straight line to log(L − ε) vs log C (gives α and a),\n"
              "convert back to loss, and measure the error. Shaded: every ε whose error is\n"
              f"within 2× of the best ({near.min():.2f}–{near.max():.2f}). These all fit d4–d9 but disagree at d20.")

    # 6. Result + extrapolation
    far = np.geomspace(c.min(), (EXTRAPOLATE_TO / REFERENCE_DEPTH) ** 3, 200)
    ax6.axvspan((9.5 / REFERENCE_DEPTH) ** 3, far[-1] * 1.05, color="#f4f4f4", zorder=0)
    ax6.axhline(eps, color=GRID, linewidth=1.4, linestyle=(0, (2, 2)), zorder=1)
    ax6.text(far[0], eps, f" floor ε = {eps:.2f}", va="bottom", fontsize=8.5, color=TEXT_MUTED)
    ax6.plot(far, predict((a, alpha, eps), far), color=BLUE, linewidth=1.6, linestyle=(0, (4, 3)), zorder=2)
    ax6.plot(c, predict((a, alpha, eps), c), color=BLUE, linewidth=2.0, zorder=2)
    dots(ax6, c, losses)
    for d in (12, 16, 20):
        x = (d / REFERENCE_DEPTH) ** 3
        y = float(predict((a, alpha, eps), x))
        ax6.scatter([x], [y], s=46, facecolor="white", edgecolor=BLUE, linewidth=1.8, zorder=3)
        ax6.annotate(f"d{d}: {y:.3f}", (x, y), xytext=(4, -16), textcoords="offset points", ha="center",
                     fontsize=8.5, color=TEXT)
    ax6.set_xscale("log")
    ax6.set_xticks([(d / REFERENCE_DEPTH) ** 3 for d in (4, 8, 12, 16, 20)])
    ax6.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"d{round(REFERENCE_DEPTH * v ** (1 / 3))}\n{v:.2g}×"))
    ax6.xaxis.set_minor_locator(mticker.NullLocator())
    ax6.set_xlabel("Model (C, log scale)", fontsize=9, color=TEXT_MUTED)
    ax6.set_ylabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    title(ax6, f"6. Fitted law, extrapolated to d{EXTRAPOLATE_TO}")
    note(ax6, f"L = {a:.3f} · C^(−{alpha:.3f}) + {eps:.2f}. Solid = fitted range (d4–d9),\n"
              "dashed = extrapolation (shaded). Hollow points are forecasts, not runs.\n"
              "The curve approaches the floor but never reaches it.")

    for ax in axes.flat:
        style_axes(ax)

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUT_PATH)


if __name__ == "__main__":
    main()
