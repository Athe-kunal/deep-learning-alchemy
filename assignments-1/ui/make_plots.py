"""One focused single-panel figure per question in the presentation UI.

Each figure shows only the runs its question asks about. Writes ui/plots/*.png.

    PYTHONPATH=. uv run python ui/make_plots.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.summary.plot_all_experiments import GRID, PLOT_DIR, TEXT, TEXT_MUTED, style_axes
from experiments.summary.plot_scaling_law import fit_power_law, predict
from experiments.summary.plot_scaling_law_p2 import compute, depth_axis, load
from experiments.summary.tb_utils import final_val, scalar

OUT = Path(__file__).resolve().parent / "plots"
BLUE, ORANGE, GREEN, YELLOW, PINK, DKGREEN, PURPLE, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GRAY = "#8a8a8a"
TB = "model-d8-lr{lr}-{bs}tok614M-{tag}"


def fig(w=7.5, h=4.3):
    f, ax = plt.subplots(figsize=(w, h))
    style_axes(ax)
    return f, ax


def save(f, name):
    f.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(f)
    print("wrote", name)


def dot(ax, x, y, color, hollow=False, size=55, **kw):
    ax.scatter(x, y, s=size, zorder=4, linewidth=2 if hollow else 1.5,
               facecolor="white" if hollow else color, edgecolor=color if hollow else "white", **kw)


def smooth(y, k=101):
    pad = np.pad(y, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=11, color=TEXT, pad=8)


# ---------------------------------------------------------------- Problem 1
def p1_easy():
    bs64 = {lr: f"model-d8-lr{lr}-tok614M-lr-tuning-v1" for lr in ("0.0003", "0.001", "0.003", "0.01")}
    bs128 = {"0.001": "model-d8-lr0.001-bs128-tok614M-quiz-check-v1",
             "0.003": "model-d8-lr0.003-bs128-tok614M-batch-size-tuning-v1",
             **{lr: f"model-d8-lr{lr}-bs128-tok614M-warmup0.0198-batch-size-128-lr-tuning-v1"
                for lr in ("0.004", "0.005", "0.006", "0.01")}}
    f, ax = fig()
    for runs, color, label in ((bs64, BLUE, "batch 64"), (bs128, ORANGE, "batch 128")):
        lrs = sorted(runs, key=float)
        ys = [final_val(runs[lr]) for lr in lrs]
        ax.plot([float(x) for x in lrs], ys, color=color, lw=1.6, zorder=2, label=label)
        dot(ax, [float(x) for x in lrs], ys, color)
    a, b = final_val(bs64["0.003"]), final_val(bs128["0.001"])
    c = float(np.interp(np.log(0.009), np.log([0.006, 0.01]), [final_val(bs128["0.006"]), final_val(bs128["0.01"])]))
    dot(ax, [0.009], [c], ORANGE, hollow=True, size=80)
    for x, y, text, dy in ((0.003, a, f"A  {a:.3f}", -16), (0.001, b, f"B  {b:.3f}", 10),
                           (0.009, c, f"C  ≈{c:.3f}\n(interpolated)", 12)):
        ax.annotate(text, (x, y), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=9.5,
                    color=TEXT, fontweight="bold", va="bottom" if dy > 0 else "top")
    ax.set_xscale("log")
    ax.set_ylim(2.9, 3.2)
    ax.set_xlabel("peak learning rate")
    ax.set_ylabel("final val loss")
    ax.legend(frameon=False, loc="upper right")
    title(ax, "Final loss vs learning rate, d8, same token budget")
    save(f, "p1_easy.png")


def p1_medium():
    runs = {"A  wsd0.2, warmup 0%": ("model-d8-lr0.009-tok614M-wd1.0-warmup0.0-wsd0.2-quiz-medium-v1", BLUE),
            "B  wsd0.2, warmup 20%": ("model-d8-lr0.009-tok614M-wd1.0-warmup0.2-wsd0.2-quiz-medium-v1", ORANGE),
            "C  linear, warmup 10%": ("model-d8-lr0.009-tok614M-wd1.0-warmup0.1-quiz-medium-v1", GREEN)}
    f, ax = fig()
    s, y = scalar("model-d8-lr0.003-tok614M-lr-tuning-v1", "train_loss")
    ax.plot(s, smooth(y), color=TEXT, ls=":", lw=1.4, label="standard d8 (reference)  2.926")
    for label, (name, color) in runs.items():
        s, y = scalar(name, "train_loss")
        ax.plot(s, smooth(y), color=color, lw=1.6, label=f"{label}  {final_val(name):.3f}")
    ax.set_ylim(2.8, 4.6)
    ax.set_xlabel("step")
    ax.set_ylabel("train loss (101-step mean)")
    ax.legend(frameon=False, fontsize=9, title="run  ·  final val loss", title_fontsize=9, ncol=2,
              loc="upper center", bbox_to_anchor=(0.5, -0.16))
    title(ax, "lr 9e-3, weight decay 1.0: three schedule / warmup choices")
    save(f, "p1_medium.png")


# ---------------------------------------------------------------- Problem 2
def by_depth(rows, key):
    return {r["depth"]: r["val_loss"] for r in rows[key]}


def depth_plot(ax, depths):
    depth_axis(ax, depths)
    ax.set_xlim(compute(min(depths) - 0.25), compute(max(depths) + 0.4))
    ax.set_ylabel("final val loss")


def p2_extrapolation(rows, key, color, predicted, name, label):
    pts = by_depth(rows, key)
    fit_d = [d for d in sorted(pts) if d <= 9]
    held = [d for d in sorted(pts) if d > 9]
    params = fit_power_law(compute(fit_d), [pts[d] for d in fit_d])
    grid = np.geomspace(compute(4), compute(11.3), 100)
    f, ax = fig()
    ax.axvspan(compute(9.5), compute(11.5), color="#f4f4f4", zorder=0)
    ax.plot(grid, predict(params, grid), color=color, ls=(0, (4, 3)), lw=1.5, zorder=2, label="power-law fit on d4–d9")
    dot(ax, compute(fit_d), [pts[d] for d in fit_d], color, label="runs used for the fit")
    dot(ax, compute(held), [pts[d] for d in held], color, hollow=True, size=80, label="held-out runs (result)")
    ax.scatter(compute(list(predicted)), list(predicted.values()), marker="x", s=70, color=TEXT, zorder=5,
               label="prediction")
    summary = "\n".join(f"d{d}:  predicted {predicted[d]:.3f}   measured {pts[d]:.3f}   ({pts[d] - predicted[d]:+.3f})"
                        for d in held)
    ax.text(0.03, 0.05, summary, transform=ax.transAxes, fontsize=9.5, family="monospace", va="bottom",
            bbox=dict(facecolor="white", edgecolor=GRID, boxstyle="round,pad=0.4"))
    depth_plot(ax, list(range(4, 12)))
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    title(ax, label)
    save(f, name)


def p2_dropout_gap(rows):
    base, drop = by_depth(rows, "baseline"), by_depth(rows, "dropout 0.2")
    ds = sorted(set(base) & set(drop))
    gap = [drop[d] - base[d] for d in ds]
    f, ax = fig()
    ax.plot(ds, gap, color=BLUE, lw=1.6)
    dot(ax, ds, gap, BLUE)
    for d, g in zip(ds, gap):
        ax.annotate(f"+{g:.3f}", (d, g), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
    ax.axhline(0, color=TEXT_MUTED, lw=1)
    ax.text(ds[-1], 0.006, "baseline (no dropout)", ha="right", fontsize=9, color=TEXT_MUTED)
    ax.set_xticks(ds, [f"d{d}" for d in ds])
    ax.set_ylim(-0.02, 0.2)
    ax.set_ylabel("dropout 0.2 − baseline (val loss)")
    title(ax, "Dropout penalty vs depth (single pass over the data)")
    save(f, "p2a_dropout_gap.png")


def p2_series(rows, keys, name, label, extra=None):
    """Final val loss vs depth for a few named series."""
    f, ax = fig()
    depths = set()
    for key, color, ls, legend in keys:
        pts = by_depth(rows, key) if isinstance(key, str) else key
        ds = sorted(pts)
        depths |= set(ds)
        ax.plot(compute(ds), [pts[d] for d in ds], color=color, lw=1.6, ls=ls, zorder=2)
        dot(ax, compute(ds), [pts[d] for d in ds], color, hollow=ls != "-", label=legend)
    depth_plot(ax, sorted(depths))
    if extra:
        extra(ax)
    ax.legend(frameon=False, fontsize=9)
    title(ax, label)
    save(f, name)


def p2_width_lr(rows):
    base = {d: v for d, v in by_depth(rows, "baseline").items() if d <= 9}
    b1 = {**by_depth(rows, "b1 width-scaled lr"), 8: base[8]}
    legend = []
    for pts in (base, b1):
        ds = sorted(pts)
        legend.append(fit_power_law(compute(ds), [pts[d] for d in ds])[1])
    p2_series(rows, [(base, GRAY, "-", f"baseline, lr 3e-3 (α = {legend[0]:.3f})"),
                     (b1, BLUE, "--", f"lr = 3e-3 · 8/depth (α = {legend[1]:.3f})")],
              "p2b_width_lr.png", "Scaling the lr with width barely moves the law")


def p2_c8():
    grid = {0.0: {1: 2.9256, 4: 2.9654, 16: 3.5189, 64: 9.8701},
            0.2: {1: 3.062, 4: 3.072, 16: 3.1514, 64: 3.7957},
            0.4: {16: 3.2724, 64: 3.4913}}
    f, ax = fig()
    for (p, pts), color in zip(grid.items(), (GRAY, BLUE, ORANGE)):
        es = sorted(pts)
        ys = [min(pts[e], 4.05) for e in es]
        ax.plot(es, ys, color=color, lw=1.6, label=f"dropout {p}")
        dot(ax, es, ys, color)
    ax.annotate("dropout 0: 9.87 ↑ (off scale)", (64, 4.05), xytext=(-14, 0), textcoords="offset points", ha="right",
                va="center", fontsize=9, color=TEXT)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 64], ["1\n(614M unique)", "4\n(154M)", "16\n(38M)", "64\n(9.6M)"])
    ax.set_ylim(2.85, 4.1)
    ax.set_xlabel("epochs over the unique data (614M tokens trained in every run)")
    ax.set_ylabel("final val loss")
    ax.legend(frameon=False)
    title(ax, "d8: the more the data repeats, the more dropout helps")
    save(f, "p2c_c8.png")


def problem2():
    rows = load()
    p2_dropout_gap(rows)
    p2_extrapolation(rows, "baseline", BLUE, {10: 2.844, 11: 2.813}, "p2a_baseline.png",
                     "Baseline: fit d4–d9, extrapolate to d10, d11")
    p2_extrapolation(rows, "dropout 0.2", ORANGE, {10: 2.947, 11: 2.899}, "p2a_dropout.png",
                     "Dropout 0.2: fit d4–d9, extrapolate to d10, d11")
    p2_extrapolation(rows, "lr 3e-2", GREEN, {10: 2.985, 11: 2.969}, "p2a_lr3e-2.png",
                     "lr 3e-2: fit d4–d9, extrapolate to d10, d11")
    p2_width_lr(rows)
    base = {d: v for d, v in by_depth(rows, "baseline").items() if d <= 8}
    p2_series(rows, [(base, GRAY, "-", "baseline (614M unique tokens)"),
                     ("c1 repeated data", BLUE, "--", "38M unique tokens × 16 epochs")],
              "p2c_c1.png", "Repeated data: bigger models get worse")
    p2_series(rows, [(base, GRAY, "-", "baseline (QK-norm, lr 3e-3)"),
                     ("c2 no qk-norm lr 1e-2", BLUE, "--", "no QK-norm, lr 1e-2")],
              "p2c_c2.png", "No QK-norm at lr 1e-2 breaks from d6")
    p2_series(rows, [(base, GRAY, "-", "baseline (bs 64, 9,375 steps)"),
                     ("c3 bs 1024", BLUE, "--", "bs 1024, lr 1.2e-2 (586 steps)")],
              "p2c_c3.png", "Huge batch: the gap grows with depth")
    p2_series(rows, [(base, GRAY, "-", "baseline (fresh data)"),
                     ("c1 repeated data", BLUE, "--", "repeated 16×, no dropout (c1)"),
                     ("c5 repeated data + dropout 0.2", ORANGE, "--", "repeated 16× + dropout 0.2 (c5)")],
              "p2c_c5.png", "Dropout brings back the scaling law on repeated data")
    c7 = {**by_depth(rows, "c7 qk-norm lr 1e-2"), 8: 2.950}
    p2_series(rows, [(base, GRAY, "-", "QK-norm, lr 3e-3 (baseline)"),
                     ("c6 no qk-norm lr 3e-3", BLUE, "--", "no QK-norm, lr 3e-3 (c6)"),
                     (c7, GREEN, "--", "QK-norm, lr 1e-2 (c7)"),
                     ("c2 no qk-norm lr 1e-2", ORANGE, "--", "no QK-norm, lr 1e-2 (c2)")],
              "p2c_qk.png", "QK-norm × learning rate: only the combination breaks")
    p2_c8()


# ---------------------------------------------------------------- Problems 3, 4
DET = "model-d8-lr0.003-tok614M-deterministic-"
REF = DET + "deterministic-reference-1"
SEEDS = {
    "init seed only\n(deterministic)": [REF] + [DET + f"ms{s}-p3-init-seed-v1" for s in (1, 2, 3)],
    "data order only\n(deterministic)": [REF] + [DET + f"ds{s}-p3-data-seed-v1" for s in (1, 2, 3)],
    "all sources\n(standard, seeds 4–13)": [f"model-d8-lr0.003-tok614M-ds{s}-ms{s}-standard-p3-seeds-v1"
                                           for s in range(4, 14)],
    "batch 16\n(seeds 4–13)": [f"model-d8-lr0.003-bs16-tok614M-ds{s}-ms{s}-batch16-p3-seeds-v1" for s in range(4, 14)],
    "lr 0.009\n(seeds 4–13)": [f"model-d8-lr0.009-tok614M-ds{s}-ms{s}-lr009-p3-seeds-v1" for s in range(4, 14)],
}


def strip(groups, name, label, threshold=None):
    f, ax = fig(7.5, 4.6)
    rng = np.random.default_rng(0)
    sds = {}
    for i, (g, names) in enumerate(groups.items()):
        v = np.array([final_val(n) for n in names])
        sd = sds[g] = np.std(v, ddof=1)
        dev = (v - v.mean()) * 1000
        dot(ax, i + rng.uniform(-0.1, 0.1, len(v)), dev, BLUE, size=45)
        for s in (sd, -sd):
            ax.plot([i - 0.22, i + 0.22], [s * 1000] * 2, color=TEXT, lw=1.5)
    ax.axhline(0, color=GRID, lw=1)
    ref_sd = sds[list(groups)[0]] if threshold else None
    ticks = []
    for g, names in groups.items():
        extra = f" ({sds[g] / ref_sd:.2f}×)" if threshold else ""
        ticks.append(f"{g}\nSD {sds[g]:.4f}{extra}, n={len(names)}")
    ax.set_xticks(range(len(groups)), ticks, fontsize=9)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylabel("final val loss − group mean (×10⁻³)")
    title(ax, label + "\nbars = ±1 SD")
    save(f, name)


def p4_example():
    groups = {k: SEEDS[k] for k in ("all sources\n(standard, seeds 4–13)", "batch 16\n(seeds 4–13)",
                                    "lr 0.009\n(seeds 4–13)")}
    sds = {k: np.std([final_val(n) for n in v], ddof=1) for k, v in groups.items()}
    f, ax = fig(7.5, 4.2)
    base = sds["all sources\n(standard, seeds 4–13)"]
    names = ["standard", "batch 16", "lr 0.009"]
    vals = list(sds.values())
    ax.bar(range(3), vals, width=0.55, color=[GRAY, BLUE, ORANGE], edgecolor="white")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.00012, f"{v:.4f}\n{v / base:.2f}×", ha="center", fontsize=10)
    ax.axhline(2 * base, color=RED, ls="--", lw=1.2)
    ax.text(-0.42, 2 * base + 0.0001, "2 × standard", color=TEXT, fontsize=9)
    ax.set_xticks(range(3), names)
    ax.set_ylim(0, 0.0075)
    ax.set_ylabel("sample SD of final val loss (10 seeds)")
    title(ax, "Which change doubles the seed SD?")
    save(f, "p4_example.png")


def p4b():
    ref = final_val(REF)
    runs = {(t, s): DET + f"T{t}-s{s}-p4-weight-noise-v1"
            for t, s in ((100, "1e-04"), (1000, "1e-04"), (4000, "1e-04"), (6000, "1e-04"), (8000, "1e-04"),
                         (1000, "1e-06"), (1000, "1e-02"), (8000, "1e-02"))}
    f, ax = fig()
    for s, color in (("1e-06", GREEN), ("1e-04", BLUE), ("1e-02", ORANGE)):
        pts = sorted((t, (final_val(n) - ref) * 1e4) for (t, ss), n in runs.items() if ss == s)
        ax.plot([t for t, _ in pts], [g for _, g in pts], color=color, lw=1.6, zorder=2)
        dot(ax, [t for t, _ in pts], [g for _, g in pts], color, label=f"noise SD {s}", size=65)
    ax.axhline(0, color=TEXT_MUTED, lw=1)
    ax.set_xlabel("step T at which the weight noise is added (of 9,375)")
    ax.set_ylabel("final val − reference (×10⁻⁴)")
    ax.legend(frameon=False, loc="lower right")
    title(ax, "Weight noise: the later the kick, the less it matters")
    save(f, "p4b_noise.png")


# ---------------------------------------------------------------- Problem 5
P5 = {"A  standard d8": ("model-d8-lr0.003-tok614M-lr-tuning-v1", GRAY),
      "B  batch size 256": ("model-d8-lr0.003-bs256-tok614M-batch-size-tuning-v1", BLUE),
      "C  lr 0.0003": ("model-d8-lr0.0003-tok614M-lr-tuning-v1", GREEN),
      "D  lr 0.009": ("model-d8-lr0.009-tok614M-p5-quiz-lr009-v1", ORANGE)}


def p5():
    # question figure: the mystery curve, first quarter, no label (as in the handout)
    s, y = scalar(P5["D  lr 0.009"][0], "train_loss")
    keep = s <= s.max() * 0.25
    f, ax = fig(7.5, 4.0)
    ax.plot(s[keep], y[keep], color="#c9d9ef", lw=0.8, label="raw")
    ax.plot(s[keep], smooth(y, 51)[keep], color=BLUE, lw=1.6, label="51-step mean")
    ax.set_ylim(3, 9)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("train loss")
    ax.legend(frameon=False)
    title(ax, "Your friend's d8 run: first quarter")
    save(f, "p5_question.png")

    f, ax = fig()
    for label, (name, color) in P5.items():
        s, y = scalar(name, "train_loss")
        ax.plot(s / s.max(), smooth(y, 51), color=color, lw=1.6, label=f"{label}   final val {final_val(name):.3f}")
    ax.set_ylim(2.8, 4.5)
    ax.set_xlabel("fraction of training")
    ax.set_ylabel("train loss (51-step mean)")
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=9)
    title(ax, "The four candidate runs, full length")
    save(f, "p5_result.png")

# ---------------------------------------------------------------- recipe tuning, P1 (a)-(c)
def d8(rest):
    return f"model-d8-{rest}"


def finals(runs):
    return {k: final_val(d8(v)) for k, v in runs.items()}


def lines(ax, series, xlabel, ylabel="final val loss", logx=True, best=True):
    """series: [(label, color, {x: y})]. Rings the lowest point of each line."""
    for label, color, pts in series:
        xs = sorted(pts)
        ys = [pts[x] for x in xs]
        ax.plot(xs, ys, color=color, lw=1.6, zorder=2)
        dot(ax, xs, ys, color, label=label)
        if best:
            i = int(np.argmin(ys))
            ax.scatter([xs[i]], [ys[i]], s=190, facecolor="none", edgecolor=color, lw=1.6, zorder=3)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def recipe_rms():
    lrs = ["0.0001", "0.0003", "0.001", "0.003", "0.01", "0.03"]
    runs = {float(lr): d8(f"lr{lr}-tok614M-lr-tuning-v1") for lr in lrs}
    f, ax = fig()
    for kind, color, label in (("activation", ORANGE, "activation RMS"), ("gradient", BLUE, "gradient RMS")):
        end = {lr: scalar(r, f"logging/rms/global/{kind}")[1][-1] for lr, r in runs.items()}
        ref = end[0.001]
        xs = sorted(end)
        ys = [end[x] / ref for x in xs]
        ax.plot(xs, ys, color=color, lw=1.6)
        dot(ax, xs, ys, color, label=f"{label} at the end of training")
        ax.annotate(label, (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9.5, color=TEXT)
    ax.axhline(1, color=GRAY, lw=1, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(6e-5, 0.09)
    ax.set_xlabel("peak learning rate")
    ax.set_ylabel("× the value at lr 1e-3")
    ax.legend(frameon=False, loc="upper left")
    title(ax, "Higher lr: activations up, gradients down (d8, end of training)")
    save(f, "recipe_rms.png")


def recipe_constant():
    runs = [("linear decay, 1% warmup (default)", "lr0.003-tok614M-lr-tuning-v1", GRAY),
            ("constant, no warmup", "lr0.003-tok614M-constant-lr-scheduler-tuning-v1", ORANGE),
            ("constant, 1% warmup", "lr0.003-tok614M-constant-constant-lr-warmup-v1", BLUE)]
    f, ax = fig()
    for label, name, color in runs:
        s, y = scalar(d8(name), "train_loss")
        ax.plot(s / s.max(), smooth(y, 151), color=color, lw=1.6, label=f"{label}   final val {final_val(d8(name)):.3f}")
    ax.set_ylim(2.85, 3.6)
    ax.set_xlabel("fraction of training")
    ax.set_ylabel("train loss (151-step mean)")
    ax.legend(frameon=False)
    title(ax, "lr 3e-3: what the constant schedule loses, and when")
    save(f, "recipe_constant.png")


def recipe_bs128():
    bs64 = finals({float(lr): f"lr{lr}-tok614M-lr-tuning-v1"
                   for lr in ("0.0001", "0.0003", "0.001", "0.003", "0.01", "0.03")})
    bs128 = finals({0.001: "lr0.001-bs128-tok614M-quiz-check-v1",
                    0.003: "lr0.003-bs128-tok614M-batch-size-tuning-v1",
                    **{float(lr): f"lr{lr}-bs128-tok614M-warmup0.0198-batch-size-128-lr-tuning-v1"
                       for lr in ("0.004", "0.005", "0.006", "0.01", "0.03", "0.1", "0.3")}})
    f, ax = fig()
    lines(ax, [("batch 64", BLUE, bs64), ("batch 128", ORANGE, bs128)], "peak learning rate")
    ax.axvline(3e-3 * np.sqrt(2), color=GRAY, ls=":", lw=1.2)
    ax.text(3e-3 * np.sqrt(2) * 1.08, 3.42, "√2 × 3e-3 = 4.2e-3", fontsize=9, color=TEXT_MUTED)
    ax.set_ylim(2.9, 3.5)
    ax.legend(frameon=False, loc="lower left")
    title(ax, "Best lr at batch 64 and batch 128 (ring = best run)")
    save(f, "recipe_bs128.png")


def p1a_sweeps():
    sweeps = [
        ("learning rate (default 3e-3)", BLUE, 3e-3,
         {float(lr): f"lr{lr}-tok614M-lr-tuning-v1" for lr in ("0.0003", "0.001", "0.003", "0.01", "0.03")}),
        ("batch size (default 64)", ORANGE, 64,
         {64: "lr0.003-tok614M-lr-tuning-v1",
          **{b: f"lr0.003-bs{b}-tok614M-batch-size-tuning-v1" for b in (128, 256, 512, 1024)}}),
        ("weight decay (default 0.1)", GREEN, 0.1,
         {0.01: "lr0.003-tok614M-wd0.01-a-sweeps-v1", 0.033: "lr0.003-tok614M-wd0.033-a-sweeps-v1",
          0.1: "lr0.003-tok614M-lr-tuning-v1", 0.3: "lr0.003-tok614M-wd0.3-weight-decay-learning-rate-v1",
          1.0: "lr0.003-tok614M-wd1.0-a-sweeps-v1"}),
        ("warmup (default 1%)", YELLOW, 0.01,
         {0.001: "lr0.003-tok614M-warmup0.001-a-sweeps-v1", 0.0033: "lr0.003-tok614M-warmup0.0033-a-sweeps-v1",
          0.01: "lr0.003-tok614M-lr-tuning-v1", 0.03: "lr0.003-tok614M-warmup0.03-a-sweeps-v1",
          0.09: "lr0.003-tok614M-warmup0.09-a-sweeps-v1"}),
    ]
    top = 3.12
    f, ax = fig(8, 4.6)
    for label, color, default, runs in sweeps:
        pts = {x / default: v for x, v in finals(runs).items()}
        xs = sorted(pts)
        ys = [min(pts[x], top) for x in xs]
        ax.plot(xs, ys, color=color, lw=1.6, zorder=2)
        dot(ax, xs, ys, color, label=label)
        for x in xs:
            if pts[x] > top:
                ax.annotate(f"{pts[x]:.2f} ↑", (x, top), xytext=(0, 7), textcoords="offset points", ha="center",
                            fontsize=9, color=TEXT)
    ax.set_xscale("log")
    ax.set_ylim(2.9, top + 0.03)
    ax.set_xticks([0.1, 1 / 3, 1, 3, 9, 16], ["÷10", "÷3", "default", "×3", "×9", "×16"])
    ax.set_xlabel("value relative to the d8 default (log scale)")
    ax.set_ylabel("final val loss")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    title(ax, "One hyperparameter at a time, everything else at the default")
    save(f, "p1a_sweeps.png")


def p1b_lr_bs():
    series = [
        ("batch 64", BLUE, {3e-3: "lr0.003-tok614M-lr-tuning-v1", 1e-2: "lr0.01-tok614M-lr-tuning-v1",
                            3e-2: "lr0.03-tok614M-lr-tuning-v1"}),
        ("batch 128", ORANGE, {3e-3: "lr0.003-bs128-tok614M-batch-size-tuning-v1",
                               **{float(lr): f"lr{lr}-bs128-tok614M-warmup0.0198-batch-size-128-lr-tuning-v1"
                                  for lr in ("0.004", "0.005", "0.006", "0.01", "0.03")}}),
        ("batch 256", GREEN, {6e-3: "lr0.006-bs256-tok614M-warmup0.0397-batch-size-128-lr-tuning-v1",
                              1e-2: "lr0.01-bs256-tok614M-warmup0.0397-b-lr-bs-v1",
                              3e-2: "lr0.03-bs256-tok614M-warmup0.0397-batch-size--lr-tuning-v1"}),
        ("batch 512", YELLOW, {6e-3: "lr0.006-bs512-tok614M-warmup0.0794-b-lr-bs-v1",
                               1e-2: "lr0.01-bs512-tok614M-warmup0.0794-b-lr-bs-v1",
                               3e-2: "lr0.03-bs512-tok614M-warmup0.0794-batch-size--lr-tuning-v1"}),
    ]
    f, ax = fig()
    lines(ax, [(l, c, finals(r)) for l, c, r in series], "peak learning rate")
    ax.set_xticks([3e-3, 4e-3, 6e-3, 1e-2, 3e-2], ["3e-3", "4e-3", "6e-3", "1e-2", "3e-2"])
    ax.minorticks_off()
    ax.set_ylim(2.9, 3.28)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    title(ax, "lr × batch size, ~93 warmup steps (ring = best lr per batch)")
    save(f, "p1b_lr_bs.png")


def p1b_lr_wd():
    series = [
        ("lr 1e-3", BLUE, {0.033: "lr0.001-tok614M-wd0.033-b-lr-wd-v1", 0.1: "lr0.001-tok614M-lr-tuning-v1",
                           0.3: "lr0.001-tok614M-wd0.3-b-lr-wd-v1"}),
        ("lr 3e-3", ORANGE, {0.033: "lr0.003-tok614M-wd0.033-a-sweeps-v1", 0.1: "lr0.003-tok614M-lr-tuning-v1",
                             0.2: "lr0.003-tok614M-wd0.2-weight-decay-learning-rate-v1",
                             0.3: "lr0.003-tok614M-wd0.3-weight-decay-learning-rate-v1"}),
        ("lr 1e-2", GREEN, {0.033: "lr0.01-tok614M-wd0.033-b-lr-wd-v1", 0.1: "lr0.01-tok614M-lr-tuning-v1",
                            0.3: "lr0.01-tok614M-wd0.3-b-lr-wd-v1"}),
    ]
    f, ax = fig()
    lines(ax, [(l, c, finals(r)) for l, c, r in series], "weight decay")
    ax.set_xticks([0.033, 0.1, 0.2, 0.3], ["0.033", "0.1", "0.2", "0.3"])
    ax.set_ylim(2.905, 3.0)
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=3)
    title(ax, "lr × weight decay, batch 64 (ring = best wd per lr)")
    save(f, "p1b_lr_wd.png")


def p1b_lr_warmup():
    series = [
        ("lr 3e-3", BLUE, {1: "lr0.003-tok614M-lr-tuning-v1", 3: "lr0.003-tok614M-warmup0.03-a-sweeps-v1",
                           9: "lr0.003-tok614M-warmup0.09-a-sweeps-v1"}),
        ("lr 1e-2", ORANGE, {1: "lr0.01-tok614M-lr-tuning-v1", 3: "lr0.01-tok614M-warmup0.03-b-lr-warmup-v1",
                             9: "lr0.01-tok614M-warmup0.09-b-lr-warmup-v1"}),
        ("lr 3e-2", GREEN, {1: "lr0.03-tok614M-lr-tuning-v1", 3: "lr0.03-tok614M-warmup0.03-b-lr-warmup-v1",
                            9: "lr0.03-tok614M-warmup0.09-b-lr-warmup-v1"}),
    ]
    f, ax = fig()
    lines(ax, [(l, c, finals(r)) for l, c, r in series], "warmup (% of steps)", best=False)
    ax.set_xticks([1, 3, 9], ["1%\n(94 steps)", "3%\n(281)", "9%\n(844)"])
    ax.set_ylim(2.9, 3.04)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    title(ax, "lr × warmup, batch 64: longer warmup helps more at high lr")
    save(f, "p1b_lr_warmup.png")


def p1c_sched_lr():
    sched = {"linear": "{lr}-tok614M-lr-tuning-v1", "cosine": "{lr}-tok614M-cos-c-schedule-lr-v1",
             "wsd0.2": "{lr}-tok614M-wsd0.2-c-schedule-lr-v1", "constant": "{lr}-tok614M-constant-c-schedule-lr-v1"}
    at3 = {"linear": "lr0.003-tok614M-lr-tuning-v1", "cosine": "lr0.003-tok614M-cos-lr-scheduler-tuning-v1",
           "wsd0.2": "lr0.003-tok614M-wsd0.2-lr-scheduler-tuning-v1",
           "constant": "lr0.003-tok614M-constant-constant-lr-warmup-v1"}
    series = []
    for (name, pattern), color in zip(sched.items(), (BLUE, ORANGE, GREEN, YELLOW)):
        runs = {1e-3: pattern.format(lr="lr0.001"), 3e-3: at3[name], 1e-2: pattern.format(lr="lr0.01")}
        series.append((name, color, finals(runs)))
    f, ax = fig()
    lines(ax, series, "peak learning rate", best=False)
    ax.set_xticks([1e-3, 3e-3, 1e-2], ["1e-3", "3e-3", "1e-2"])
    ax.minorticks_off()
    ax.set_ylim(2.9, 3.3)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    title(ax, "Schedule × lr, batch 64, 1% warmup")
    save(f, "p1c_sched_lr.png")


def p1c_sched_wd():
    series = [
        ("linear", BLUE, {0.033: "lr0.003-tok614M-wd0.033-a-sweeps-v1", 0.1: "lr0.003-tok614M-lr-tuning-v1",
                          0.2: "lr0.003-tok614M-wd0.2-weight-decay-learning-rate-v1",
                          0.3: "lr0.003-tok614M-wd0.3-weight-decay-learning-rate-v1"}),
        ("wsd0.2", GREEN, {0.033: "lr0.003-tok614M-wd0.033-wsd0.2-c-schedule-wd-v1",
                           0.1: "lr0.003-tok614M-wsd0.2-lr-scheduler-tuning-v1",
                           0.3: "lr0.003-tok614M-wd0.3-wsd0.2-c-schedule-wd-v1"}),
        ("constant", YELLOW, {0.033: "lr0.003-tok614M-wd0.033-constant-c-schedule-wd-v1",
                              0.1: "lr0.003-tok614M-constant-constant-lr-warmup-v1",
                              0.3: "lr0.003-tok614M-wd0.3-constant-c-schedule-wd-v1"}),
    ]
    rel = []
    for label, color, runs in series:
        pts = finals(runs)
        rel.append((f"{label}  (wd 0.1: {pts[0.1]:.3f})", color, {k: v - pts[0.1] for k, v in pts.items()}))
    f, ax = fig()
    lines(ax, rel, "weight decay", ylabel="final val loss − its own wd 0.1 run")
    ax.axhline(0, color=GRAY, lw=1, ls=":")
    ax.set_xticks([0.033, 0.1, 0.2, 0.3], ["0.033", "0.1", "0.2", "0.3"])
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    title(ax, "Schedule × weight decay, lr 3e-3: opposite trends")
    save(f, "p1c_sched_wd.png")


def p1c_wsd():
    pts = finals({0.1: "lr0.003-tok614M-wsd0.1-c-extra-knobs-v1", 0.2: "lr0.003-tok614M-wsd0.2-lr-scheduler-tuning-v1",
                  0.4: "lr0.003-tok614M-wsd0.4-c-extra-knobs-v1", 1.0: "lr0.003-tok614M-lr-tuning-v1"})
    f, ax = fig()
    xs = sorted(pts)
    ax.plot(xs, [pts[x] for x in xs], color=BLUE, lw=1.6)
    dot(ax, xs[:-1], [pts[x] for x in xs[:-1]], BLUE, label="WSD (stable, then linear decay)")
    dot(ax, [1.0], [pts[1.0]], GRAY, size=70, label="linear (decays from the start)")
    for x in xs:
        ax.annotate(f"{pts[x]:.3f}", (x, pts[x]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9.5)
    ax.set_xticks(xs, ["10%", "20%", "40%", "100%\n(linear)"])
    ax.set_ylim(2.91, 2.965)
    ax.set_xlabel("share of training spent decaying the lr")
    ax.set_ylabel("final val loss")
    ax.legend(frameon=False, fontsize=9)
    title(ax, "WSD decay length, lr 3e-3")
    save(f, "p1c_wsd.png")


def p2b_data():
    pts = finals({38.4: "lr0.003-epochs0.0625-tok614M-p2-b2-data-scaling-v1",
                  76.8: "lr0.003-epochs0.125-tok614M-p2-b2-data-scaling-v1",
                  153.6: "lr0.003-epochs0.25-tok614M-p2-b2-data-scaling-v1",
                  307.2: "lr0.003-epochs0.5-tok614M-p2-b2-data-scaling-v1",
                  614.4: "lr0.003-tok614M-lr-tuning-v1"})
    f, ax = fig()
    xs = sorted(pts)
    ax.plot(xs, [pts[x] for x in xs], color=BLUE, lw=1.6)
    dot(ax, xs, [pts[x] for x in xs], BLUE)
    for x in xs:
        ax.annotate(f"{pts[x]:.3f}", (x, pts[x]), xytext=(6, 6), textcoords="offset points", fontsize=9.5)
    ax.set_xscale("log")
    ax.set_xticks(xs, ["38M", "77M", "154M", "307M", "614M"])
    ax.minorticks_off()
    ax.set_xlabel("training tokens (fresh data, one pass)")
    ax.set_ylabel("final val loss")
    title(ax, "d8, data scaling: fewer tokens, same recipe")
    save(f, "p2b_data.png")


# ---------------------------------------------------------------- P5 (a)-(c), P6
def p5_noise_bs():
    import csv
    rows = list(csv.DictReader(open(Path(__file__).resolve().parent.parent / "experiments/summary/results/p5_smoothness.csv")))
    by = {}
    for r in rows:
        b = int(r["batch_size"])
        if b <= 512:
            by.setdefault(b, []).append(float(r["sampling_noise"]))
    bs = sorted(by)
    f, ax = fig()
    for b in bs:
        ax.scatter([b] * len(by[b]), by[b], s=18, color=BLUE, alpha=0.35, edgecolor="none", zorder=2)
    med = [float(np.median(by[b])) for b in bs]
    ax.plot(bs, med, color=BLUE, lw=1.6, zorder=3)
    dot(ax, bs, med, BLUE, label="median over runs (dots: single runs)")
    ref = med[bs.index(64)] * np.sqrt(64 / np.array(bs, dtype=float))
    ax.plot(bs, ref, color=GRAY, ls=(0, (4, 3)), lw=1.3, label="1/√batch through batch 64")
    for b, m in zip(bs, med):
        ax.annotate(f"{m:.3f}", (b, m), xytext=(7, 4), textcoords="offset points", fontsize=9.5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(bs, [str(b) for b in bs])
    ax.set_yticks([0.01, 0.02, 0.04, 0.08, 0.16, 0.32], ["0.01", "0.02", "0.04", "0.08", "0.16", "0.32"])
    ax.minorticks_off()
    worst = max(by[64])
    ax.annotate("spiky run: lr 9e-3, wd 1.0, no warmup", (64, worst), xytext=(10, 0), textcoords="offset points",
                va="center", fontsize=9, color=TEXT_MUTED)
    ax.set_xlabel("batch size (sequences)")
    ax.set_ylabel("step-to-step train-loss noise (SD)")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    title(ax, f"Visible wiggle vs batch size, {sum(map(len, by.values()))} finished d8 runs")
    save(f, "p5_noise_bs.png")


def p5_opt_noise():
    import csv
    rows = list(csv.DictReader(open(Path(__file__).resolve().parent.parent / "experiments/summary/results/p5_smoothness.csv")))
    by = {}
    for r in rows:
        if (r["batch_size"] == "64" and r["schedule"] == "linear" and r["warmup"] == "0.01" and r["weight_decay"] == "0.1"
                and r["qk_norm"] == "True" and r["grad_norm"] == "1.0" and r["optimizer_noise_mid"]):
            by.setdefault(float(r["lr"]), []).append(float(r["optimizer_noise_mid"]))
    by.pop(0.009, None)  # off the ×3 grid, and its label collides with 1e-2
    lrs = sorted(by)
    med = [float(np.median(by[x])) for x in lrs]
    f, ax = fig()
    ax.plot(lrs, med, color=ORANGE, lw=1.6)
    dot(ax, lrs, med, ORANGE, label="optimizer noise (same batches, difference to a reference run)")
    for x, m in zip(lrs, med):
        ax.annotate(f"{m:.4f}", (x, m), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
    ax.axhline(0.039, color=BLUE, lw=1.3, ls=(0, (4, 3)))
    ax.text(1.2e-4, 0.033, "batch-sampling noise at batch 64: 0.039 (every lr)", fontsize=9, color=TEXT_MUTED)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.002, 0.06)
    ax.set_yticks([0.002, 0.005, 0.01, 0.02, 0.04], ["0.002", "0.005", "0.01", "0.02", "0.04"])
    ax.minorticks_off()
    ax.set_xlabel("peak learning rate (batch 64, linear decay)")
    ax.set_ylabel("noise SD, middle of training")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    title(ax, "The lr's own noise is ~10× below the batch noise")
    save(f, "p5_opt_noise.png")


def p5_spikes():
    runs = [("standard d8", "lr0.003-tok614M-lr-tuning-v1", GRAY),
            ("constant lr 3e-3 (no decay)", "lr0.003-tok614M-constant-constant-lr-warmup-v1", GREEN),
            ("no QK-norm, lr 1e-2 (c2)", "lr0.01-tok614M-noqknorm-p2-c2-no-qknorm-lr1e-2-v1", BLUE),
            ("lr 9e-3, wd 1.0, no warmup (P1 medium A)", "lr0.009-tok614M-wd1.0-warmup0.0-wsd0.2-quiz-medium-v1", ORANGE)]
    f, ax = fig()
    for label, name, color in runs:
        s, y = scalar(d8(name), "train_loss")
        ax.plot(s / s.max(), smooth(y, 15), color=color, lw=1.1, label=f"{label}   final val {final_val(d8(name)):.2f}")
    ax.set_ylim(2.7, 6.0)
    ax.set_xlabel("fraction of training")
    ax.set_ylabel("train loss (15-step mean)")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    title(ax, "Curve shapes that signal a problem")
    save(f, "p5_spikes.png")


P6_DEFAULT = "model-d8-lr0.003-tok614M-lr-tuning-v1"


def p6_layers():
    vals = {layer: scalar(P6_DEFAULT, f"logging/rms/model.layers.{layer}/activation") for layer in range(8)}
    steps = vals[0][0]
    f, ax = fig()
    for (when, idx), color in zip((("start", 0), ("middle", len(steps) // 2), ("end", len(steps) - 1)),
                                  ("#9dc8f7", BLUE, "#0e3d7e")):
        y = [vals[layer][1][idx] for layer in range(8)]
        ax.plot(range(1, 9), y, color=color, lw=1.8, marker="o", ms=6, mec="white", label=f"{when} (step {steps[idx]})")
    ax.set_yscale("log")
    ax.set_xticks(range(1, 9))
    ax.set_xlabel("layer")
    ax.set_ylabel("block-output activation RMS")
    ax.legend(frameon=False, fontsize=9)
    title(ax, "Standard d8: activation size by layer, start / middle / end")
    save(f, "p6_layers.png")


def p6_global():
    runs = [("default (wd 0.1, warmup 1%, clip 1.0)", P6_DEFAULT, GRAY, "-"),
            ("weight decay 0", "model-d8-lr0.003-tok614M-wd0.0-p6-stats-v1", BLUE, "-"),
            ("warmup 30%", "model-d8-lr0.003-tok614M-warmup0.3-p6-stats-v1", ORANGE, "-"),
            ("grad clip 0.1 (on top of default)", "model-d8-lr0.003-tok614M-gn0.1-p6-stats-v1", GREEN, "--")]
    f, ax = fig()
    for label, name, color, ls in runs:
        s, y = scalar(name, "logging/rms/global/parameter")
        ax.plot(s, y, color=color, lw=1.6, ls=ls, label=f"{label}   end {y[-1]:.3f}")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("parameter RMS (all weights)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    title(ax, "Moving the weight size with one hyperparameter")
    save(f, "p6_global.png")


NEW_PLOTS = [recipe_rms, recipe_constant, recipe_bs128, p1a_sweeps, p1b_lr_bs, p1b_lr_wd, p1b_lr_warmup,
             p1c_sched_lr, p1c_sched_wd, p1c_wsd, p2b_data, p5_noise_bs, p5_opt_noise, p5_spikes, p6_layers,
             p6_global]


def main():
    import sys
    OUT.mkdir(exist_ok=True)
    if sys.argv[1:]:  # e.g. `make_plots.py p1a_sweeps p6_global` regenerates just those
        for name in sys.argv[1:]:
            globals()[name]()
        return
    for plot in NEW_PLOTS:
        plot()
    p1_easy()
    p1_medium()
    problem2()
    strip({k: SEEDS[k] for k in list(SEEDS)[:3]}, "p3ab_sources.png",
          "Spread of final loss by source of randomness, d8")
    p4_example()
    p4b()
    p5()
    for name in ("p3c_capability_spread.png", "p4_data_point.png", "p7_qknorm_rescue.png"):
        shutil.copy(PLOT_DIR / name, OUT / name)


if __name__ == "__main__":
    main()
