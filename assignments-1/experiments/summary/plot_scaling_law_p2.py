"""Figure for the p2 extension runs (a-ext, b1, b2, c1-c4).

Reads experiments/summary/results/p2_scaling_law.csv (written by
experiments.summary.p2_results), so it works without checkpoints or a
TensorBoard scan.

    PYTHONPATH=. uv run python -m experiments.summary.p2_results   # refresh the CSV
    PYTHONPATH=. uv run python -m experiments.summary.plot_scaling_law_p2
"""

from __future__ import annotations

import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from experiments.summary.p2_results import OUT_PATH as CSV_PATH
from experiments.summary.plot_all_experiments import GRID, PLOT_DIR, TEXT, TEXT_MUTED, style_axes
from experiments.summary.plot_scaling_law import REFERENCE_DEPTH, fit_power_law, predict

OUT_PATH = PLOT_DIR / "scaling_law_p2.png"
FIT_MAX_DEPTH = 9  # the original ladder; d10, d11 are held out

# Fixed slot per series (the validated 8-slot categorical order), same in every panel.
COLORS = {
    "baseline": "#257de0",
    "constant": "#f47230",
    "dropout 0.2": "#00b894",
    "lr 3e-2": "#f2a600",
    "b1 width-scaled lr": "#ee7fac",
    "c1 repeated data": "#008a17",
    "c2 no qk-norm lr 1e-2": "#6a4ce2",
    "c3 bs 1024": "#ec4647",
}
LABELS = {
    "baseline": "baseline (lr 3e-3)",
    "dropout 0.2": "dropout 0.2",
    "lr 3e-2": "lr 3e-2",
    "b1 width-scaled lr": "lr = 3e-3 · 8/depth",
    "c1 repeated data": "38M tokens × 16 epochs",
    "c2 no qk-norm lr 1e-2": "no QK-norm, lr 1e-2",
    "c3 bs 1024": "bs 1024, lr 1.2e-2",
    "c5 repeated data + dropout 0.2": "38M × 16 epochs + dropout 0.2",
    "c6 no qk-norm lr 3e-3": "no QK-norm, lr 3e-3",
    "c7 qk-norm lr 1e-2": "QK-norm, lr 1e-2",
}
# The 8 slots are used up, so a variant shares its parent's hue and is drawn
# dashed with hollow markers (composite encoding, never a 9th generated hue).
VARIANT_OF = {
    "c5 repeated data + dropout 0.2": "c1 repeated data",
    "c6 no qk-norm lr 3e-3": "c2 no qk-norm lr 1e-2",
    "c7 qk-norm lr 1e-2": "baseline",
}
COLORS.update({key: COLORS[parent] for key, parent in VARIANT_OF.items()})
# d8, QK-norm, lr 1e-2 already exists from p1, so c7 only trains d4-d7.
P1_D8_LR1E2 = {"depth": 8, "val_loss": 2.950, "run": "model-d8-lr0.01-tok614M-lr-tuning-v1"}


def load():
    rows = defaultdict(list)
    with open(CSV_PATH) as f:
        for row in csv.DictReader(f):
            row = {**row, "depth": int(row["depth"]), "tokens_trained": int(row["tokens_trained"]),
                   "val_loss": float(row["val_loss"]), "train_loss": float(row["train_loss"])}
            rows[row["series"]].append(row)
    for series in rows.values():
        series.sort(key=lambda r: (r["depth"], r["tokens_trained"]))
    return rows


def compute(depth):
    return (np.asarray(depth, dtype=float) / REFERENCE_DEPTH) ** 3


def depth_axis(ax, depths):
    ax.set_xscale("log")
    ax.set_xticks(compute(depths))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"d{round(REFERENCE_DEPTH * v ** (1 / 3))}"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel("Model depth (compute ∝ depth³, 614M tokens)", fontsize=9, color=TEXT_MUTED)


def dot(ax, x, y, color, label=None, hollow=False, size=40):
    ax.scatter(x, y, s=size, zorder=4, label=label, linewidth=2.0 if hollow else 1.5,
               facecolor="white" if hollow else color, edgecolor=color if hollow else "white")


def series(ax, key, x, y, label=None):
    """Line + markers in the series' fixed style (variants dashed and hollow)."""
    variant = key in VARIANT_OF
    ax.plot(x, y, color=COLORS[key], linewidth=1.6, zorder=2, linestyle=(0, (4, 3)) if variant else "-")
    dot(ax, x, y, COLORS[key], label if label is not None else LABELS[key], hollow=variant,
        size=50 if variant else 40)


def note(ax, text):
    ax.text(0, -0.2, text, transform=ax.transAxes, va="top", fontsize=8.5, color=TEXT_MUTED)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=11, color=TEXT, pad=10)


def panel_extrapolation(ax, rows):
    print("\nA. fit d4-d9, predict d10/d11")
    for key in ("baseline", "dropout 0.2", "lr 3e-2"):
        pts = rows[key]
        fit = [(r["depth"], r["val_loss"]) for r in pts if r["depth"] <= FIT_MAX_DEPTH]
        held = [(r["depth"], r["val_loss"]) for r in pts if r["depth"] > FIT_MAX_DEPTH]
        params = fit_power_law(compute([d for d, _ in fit]), [y for _, y in fit])
        grid = np.geomspace(compute(4), compute(11), 100)
        ax.plot(grid, predict(params, grid), color=COLORS[key], linewidth=1.6, linestyle=(0, (4, 3)), zorder=2)
        errors = [y - float(predict(params, compute(d))) for d, y in held]
        error_text = ", ".join(f"d{d} {e:+.3f}" for (d, _), e in zip(held, errors))
        dot(ax, compute([d for d, _ in fit]), [y for _, y in fit], COLORS[key], f"{LABELS[key]}:  {error_text}")
        dot(ax, compute([d for d, _ in held]), [y for _, y in held], COLORS[key], hollow=True, size=70)
        print(f"  {key:<14} alpha={params[1]:.3f} eps={params[2]:.3f}  " +
              "  ".join(f"d{d} measured {y:.4f} predicted {y - e:.4f} err {e:+.4f}" for (d, y), e in zip(held, errors)))
    ax.axvspan(compute(9.5), compute(11.6), color="#f4f4f4", zorder=0)
    depth_axis(ax, [4, 5, 6, 7, 8, 9, 10, 11])
    ax.set_xlim(compute(3.8), compute(11.8))
    ax.set_ylabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    title(ax, "A. Pre-registered: fit d4–d9, then check d10, d11")
    note(ax, "Dashed = fit on filled points; hollow = held-out runs.\nLegend numbers = measured − predicted at d10, d11.")


def panel_width_lr(ax, rows):
    print("\nB. width-scaled lr vs fixed lr")
    baseline = [r for r in rows["baseline"] if r["depth"] <= FIT_MAX_DEPTH]
    d8 = next(r for r in baseline if r["depth"] == 8)  # lr 3e-3 * 8/8 is the baseline run itself
    scaled = sorted(rows["b1 width-scaled lr"] + [d8], key=lambda r: r["depth"])
    for key, pts in (("baseline", baseline), ("b1 width-scaled lr", scaled)):
        c = compute([r["depth"] for r in pts])
        y = [r["val_loss"] for r in pts]
        params = fit_power_law(c, y)
        grid = np.geomspace(c.min(), c.max(), 100)
        ax.plot(grid, predict(params, grid), color=COLORS[key], linewidth=1.6, zorder=2)
        dot(ax, c, y, COLORS[key], f"{LABELS[key]}:  α={params[1]:.3f}, ε={params[2]:.2f}")
        print(f"  {key:<20} alpha={params[1]:.3f} eps={params[2]:.3f} a={params[0]:.3f}")
    depth_axis(ax, [4, 5, 6, 7, 8, 9])
    ax.set_ylabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    title(ax, "B. (b) Learning rate scaled with width")
    gaps = ", ".join(f"d{s['depth']} {s['val_loss'] - b['val_loss']:+.3f}"
                     for s, b in zip(scaled, baseline) if s["depth"] != 8)
    note(ax, f"Scaled − fixed lr: {gaps}.\nd8 is shared (8/8 × 3e-3 is the baseline).")


def panel_data(ax, rows):
    print("\nC. d8 data scaling")
    pts = sorted(rows["b2 data scaling"] + [r for r in rows["baseline"] if r["depth"] == 8],
                 key=lambda r: r["tokens_trained"])
    tokens = np.array([r["tokens_trained"] for r in pts], dtype=float)
    y = np.array([r["val_loss"] for r in pts])
    rel = tokens / tokens.max()
    params = fit_power_law(rel, y)
    grid = np.geomspace(rel.min(), rel.max(), 100)
    ax.plot(grid * tokens.max(), predict(params, grid), color=COLORS["baseline"], linewidth=1.6, zorder=2)
    dot(ax, tokens, y, COLORS["baseline"], "d8 baseline recipe")
    resid = y - predict(params, rel)
    print(f"  L = {params[0]:.3f} * (D/614M)^-{params[1]:.3f} + {params[2]:.3f}; residuals "
          + ", ".join(f"{t / 1e6:.0f}M {r:+.3f}" for t, r in zip(tokens, resid)))
    for t, v in zip(tokens, y):
        ax.annotate(f"{v:.3f}", (t, v), xytext=(6, 4), textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_xticks(tokens)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v / 1e6:.0f}M"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel("Training tokens (fresh data, full LR schedule each)", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    title(ax, f"C. (b) Data scaling at d8:  β={params[1]:.2f}, ε={params[2]:.2f}")
    note(ax, "L = a·(D/614M)^(−β) + ε fitted on all five runs.\n"
             f"Largest residual: {np.abs(resid).max():.3f}.")


def panel_breaks(ax, rows):
    print("\nD. interventions that break the law (d4-d8)")
    for key in ("baseline", "c1 repeated data", "c2 no qk-norm lr 1e-2", "c3 bs 1024"):
        pts = [r for r in rows[key] if r["depth"] <= 8]
        c = compute([r["depth"] for r in pts])
        y = [r["val_loss"] for r in pts]
        ax.plot(c, y, color=COLORS[key], linewidth=1.6, zorder=2)
        dot(ax, c, y, COLORS[key], LABELS[key])
        print(f"  {key:<24} " + "  ".join(f"d{r['depth']} {r['val_loss']:.3f}" for r in pts))
    depth_axis(ax, [4, 5, 6, 7, 8])
    ax.set_ylabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    title(ax, "D. (c) Interventions that break the law")
    note(ax, "A law holds only if loss keeps falling smoothly with size.\n"
             "Rising or flattening lines mean extrapolation fails.")


def panel_dropout_gap(ax, rows):
    base = {r["depth"]: r["val_loss"] for r in rows["baseline"]}
    pts = [(r["depth"], r["val_loss"] - base[r["depth"]]) for r in rows["dropout 0.2"] if r["depth"] in base]
    print("\nE. dropout - baseline: " + ", ".join(f"d{d} {g:+.3f}" for d, g in pts))
    c = compute([d for d, _ in pts])
    g = [gap for _, gap in pts]
    ax.plot(c, g, color=COLORS["dropout 0.2"], linewidth=1.6, zorder=2)
    dot(ax, c, g, COLORS["dropout 0.2"])
    for d, gap in pts:
        ax.annotate(f"{gap:+.3f}", (compute(d), gap), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=8, color=TEXT)
    ax.axhline(0, color=GRID, linewidth=1.2, zorder=1)
    depth_axis(ax, [d for d, _ in pts])
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Dropout 0.2 − baseline val loss", fontsize=9, color=TEXT_MUTED)
    title(ax, "E. Dropout penalty vs depth")
    note(ax, "Positive = dropout hurts. Single epoch, so no overfitting\nfor dropout to fix.")


def panel_overfit(ax, rows):
    print("\nF. val - train gap")
    for key in ("baseline", "c1 repeated data", "c5 repeated data + dropout 0.2"):
        pts = [r for r in rows.get(key, []) if r["depth"] <= 8]
        if not pts:
            continue
        c = compute([r["depth"] for r in pts])
        gap = [r["val_loss"] - r["train_loss"] for r in pts]
        series(ax, key, c, gap)
        print(f"  {key:<20} " + ", ".join(f"d{r['depth']} {v:+.3f}" for r, v in zip(pts, gap)))
    ax.axhline(0, color=GRID, linewidth=1.2, zorder=1)
    depth_axis(ax, [4, 5, 6, 7, 8])
    ax.set_ylabel("Val − train loss", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    title(ax, "F. Why repeated data breaks it: overfitting")
    note(ax, "Train loss = mean of the last 50 logged steps. Dropout is on during\n"
             "training only, so the dropout run's train loss is inflated.")


def panel_repeat_dropout(ax, rows):
    print("\nG. repeated data: dropout vs none")
    for key in ("baseline", "c1 repeated data", "c5 repeated data + dropout 0.2"):
        pts = [r for r in rows.get(key, []) if r["depth"] <= 8]
        if not pts:
            continue
        series(ax, key, compute([r["depth"] for r in pts]), [r["val_loss"] for r in pts])
        print(f"  {key:<32} " + "  ".join(f"d{r['depth']} {r['val_loss']:.3f}" for r in pts))
    c1 = {r["depth"]: r["val_loss"] for r in rows["c1 repeated data"]}
    c5 = {r["depth"]: r["val_loss"] for r in rows.get("c5 repeated data + dropout 0.2", [])}
    diffs = ", ".join(f"d{d} {c5[d] - c1[d]:+.3f}" for d in sorted(c5) if d in c1)
    print(f"  dropout - no dropout: {diffs}")
    depth_axis(ax, [4, 5, 6, 7, 8])
    ax.set_ylabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    title(ax, "G. Does dropout help once data repeats?")
    note(ax, f"Dropout − no dropout (repeated data):\n{diffs}.")


def qk_points(rows):
    c7 = list(rows.get("c7 qk-norm lr 1e-2", []))
    if not any(r["depth"] == 8 for r in c7):
        c7.append(P1_D8_LR1E2)
    return {
        "baseline": [r for r in rows["baseline"] if r["depth"] <= 8],
        "c6 no qk-norm lr 3e-3": rows.get("c6 no qk-norm lr 3e-3", []),
        "c7 qk-norm lr 1e-2": sorted(c7, key=lambda r: r["depth"]),
        "c2 no qk-norm lr 1e-2": rows["c2 no qk-norm lr 1e-2"],
    }


def panel_qk_norm(ax, rows):
    print("\nH. QK-norm x lr")
    for key, pts in qk_points(rows).items():
        if not pts:
            continue
        series(ax, key, compute([r["depth"] for r in pts]), [r["val_loss"] for r in pts])
        print(f"  {key:<24} " + "  ".join(f"d{r['depth']} {r['val_loss']:.3f}" for r in pts))
    depth_axis(ax, [4, 5, 6, 7, 8])
    ax.set_ylabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    title(ax, "H. QK-norm × learning rate")
    have_c7 = len(qk_points(rows)["c7 qk-norm lr 1e-2"]) > 1
    note(ax, "Dashed, hollow = new runs: no QK-norm at lr 3e-3; QK-norm at lr 1e-2.\n"
             + ("" if have_c7 else "QK-norm lr 1e-2: only d8 so far (p1 run); c7 adds d4–d7."))


def panel_qk_cost(ax, rows):
    groups = qk_points(rows)
    print("\nI. cost of removing QK-norm")
    for (with_key, without_key, color_key, label) in (
        ("baseline", "c6 no qk-norm lr 3e-3", "c6 no qk-norm lr 3e-3", "at lr 3e-3"),
        ("c7 qk-norm lr 1e-2", "c2 no qk-norm lr 1e-2", "c2 no qk-norm lr 1e-2", "at lr 1e-2"),
    ):
        with_norm = {r["depth"]: r["val_loss"] for r in groups[with_key]}
        pts = [(r["depth"], r["val_loss"] - with_norm[r["depth"]]) for r in groups[without_key]
               if r["depth"] in with_norm]
        if not pts:
            continue
        series(ax, color_key, compute([d for d, _ in pts]), [g for _, g in pts], label)
        for d, gap in pts:
            # At d4 the two gaps nearly coincide: put the lr 3e-3 label below its point.
            below = d == 4 and label == "at lr 3e-3"
            ax.annotate(f"{gap:+.3f}", (compute(d), gap), xytext=(0, -14 if below else 8),
                        textcoords="offset points", ha="center", fontsize=8, color=TEXT)
        print(f"  {label}: " + ", ".join(f"d{d} {g:+.3f}" for d, g in pts))
    ax.set_yscale("log")
    ax.set_ylim(0.005, 3)
    ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1.0])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"+{v:g}"))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    depth_axis(ax, [4, 5, 6, 7, 8])
    ax.set_ylabel("No QK-norm − QK-norm val loss (log)", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    title(ax, "I. Cost of removing QK-norm vs depth")
    note(ax, "Positive = removing QK-norm hurts. Same lr on both sides of each difference.\n"
             "Log scale, so a 0.01 gap and a 1.0 gap both show.")


# Ordinal dropout levels: one hue, light -> dark (sequential, not categorical).
DROPOUT_SHADES = {0.0: "#6aabf1", 0.2: "#257de0", 0.4: "#0f4a96"}
EPOCHS_Y_MAX = 4.0  # 64 epochs without dropout (val 9.87) is drawn off-scale


def epochs_grid(rows):
    """{(epochs, dropout): row} at d8, from every series that shares the 614M-token d8 recipe."""
    grid = {}
    for key in ("baseline", "dropout 0.2", "c1 repeated data", "c5 repeated data + dropout 0.2", "c8 epochs x dropout"):
        for r in rows.get(key, []):
            if r["depth"] == 8 and r["tokens_trained"] == 614_400_000:
                grid[(float(r["num_epochs"]), float(r["dropout"]))] = r
    return grid


def panel_epochs_dropout(ax, rows):
    grid = epochs_grid(rows)
    print("\nJ. epochs x dropout (d8, 614M tokens)")
    for dropout, color in DROPOUT_SHADES.items():
        pts = sorted((e, r["val_loss"]) for (e, d), r in grid.items() if d == dropout)
        if not pts:
            continue
        on = [(e, v) for e, v in pts if v < EPOCHS_Y_MAX]
        off = [(e, v) for e, v in pts if v >= EPOCHS_Y_MAX]
        ax.plot([e for e, _ in on], [v for _, v in on], color=color, linewidth=1.8, zorder=2)
        ax.scatter([e for e, _ in on], [v for _, v in on], s=45, color=color, edgecolor="white",
                   linewidth=1.5, zorder=3, label=f"dropout {dropout:g}")
        offset = {0.0: (8, -12), 0.2: (8, 6), 0.4: (8, 0)}[dropout]
        for e, v in on:
            ax.annotate(f"{v:.2f}", (e, v), xytext=offset, textcoords="offset points", fontsize=8,
                        color=TEXT, ha="right" if offset[0] < 0 else "left")
        for e, v in off:  # off-scale: arrow at the top edge, joined by a dotted line
            top = EPOCHS_Y_MAX - 0.02
            ax.plot([on[-1][0], e], [on[-1][1], top], color=color, linewidth=1.4, linestyle=(0, (1, 2)), zorder=2)
            ax.annotate(f"{v:.2f} (off scale)", (e, top), xytext=(-10, -14), textcoords="offset points",
                        ha="right", fontsize=8, color=TEXT,
                        arrowprops=dict(arrowstyle="->", color=color, linewidth=1.4))
        print(f"  dropout {dropout:g}: " + ", ".join(f"{e:g} ep {v:.3f}" for e, v in pts))
    ax.set_xscale("log", base=4)
    ax.set_xticks([1, 4, 16, 64])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"{v:g} ep\n{614 / v:.3g}M unique"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlim(0.8, 110)
    ax.set_ylim(2.85, EPOCHS_Y_MAX)
    ax.set_xlabel("Epochs over the unique data (614M tokens trained in every run)", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("Final validation loss (d8)", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    title(ax, "J. Epochs × dropout: the best dropout rises with repetition")
    note(ax, "Best dropout: 0 at 1 and 4 epochs, 0.2 at 16, 0.4 at 64.\n"
             "64 epochs without dropout memorizes (train 0.26, val 9.87).")


def panel_epochs_gap(ax, rows):
    grid = epochs_grid(rows)
    for dropout, color in DROPOUT_SHADES.items():
        pts = sorted((e, r["val_loss"] - r["train_loss"]) for (e, d), r in grid.items() if d == dropout)
        if not pts:
            continue
        ax.plot([e for e, _ in pts], [g for _, g in pts], color=color, linewidth=1.8, zorder=2)
        ax.scatter([e for e, _ in pts], [g for _, g in pts], s=45, color=color, edgecolor="white",
                   linewidth=1.5, zorder=3, label=f"dropout {dropout:g}")
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_yticks([-0.05, 0, 0.05, 0.1, 1, 10])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.axhline(0, color=GRID, linewidth=1.2, zorder=1)
    ax.set_xscale("log", base=4)
    ax.set_xticks([1, 4, 16, 64])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g} ep"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlim(0.8, 110)
    ax.set_xlabel("Epochs over the unique data", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("Val − train loss (linear below 0.1, log above)", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    title(ax, "K. Overfitting gap vs repetition")
    note(ax, "Dropout runs measure train loss with dropout on, so their gap reads low.\n"
             "Without dropout the gap explodes from 0.03 (1 ep) to 9.6 (64 ep).")


def main() -> None:
    rows = load()
    fig, axes = plt.subplots(4, 3, figsize=(20, 24))
    fig.subplots_adjust(wspace=0.28, hspace=0.6)
    panel_extrapolation(axes[0, 0], rows)
    panel_width_lr(axes[0, 1], rows)
    panel_data(axes[0, 2], rows)
    panel_breaks(axes[1, 0], rows)
    panel_dropout_gap(axes[1, 1], rows)
    panel_overfit(axes[1, 2], rows)
    panel_repeat_dropout(axes[2, 0], rows)
    panel_qk_norm(axes[2, 1], rows)
    panel_qk_cost(axes[2, 2], rows)
    panel_epochs_dropout(axes[3, 0], rows)
    panel_epochs_gap(axes[3, 1], rows)
    axes[3, 2].axis("off")
    for ax in axes.flat:
        style_axes(ax)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n{OUT_PATH}")


if __name__ == "__main__":
    main()
