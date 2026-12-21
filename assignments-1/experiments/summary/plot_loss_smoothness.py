"""P5 (b, c): what sets the micro-structure of the train loss curve, and which runs changed its shape.

Two kinds of step-to-step noise, separated by comparing runs that see the same batches:
  * sampling noise: the batch itself (some batches are harder). Measured as the SD of
    train loss around its 51-step moving average.
  * optimizer noise: what is left after subtracting a reference run that saw exactly the same
    batches (bs 64, data order 42, lr 3e-3 linear): SD of the de-trended difference.

Writes plots/loss_smoothness.png and results/p5_smoothness.csv.

    PYTHONPATH=. uv run python -m experiments.summary.plot_loss_smoothness
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.summary.tb_utils import TB_ROOT, scalar

OUT = Path(__file__).parent
REFERENCE = "model-d8-lr0.003-tok614M-lr-tuning-v1"
WINDOW = 51
MID = (0.4, 0.6)
LATE = (0.85, 0.99)
SPIKE = 0.1  # train loss this far above the same-batch reference (after de-trending)

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_MUTED, GRID = "#1f1f1f", "#5f5f5f", "#e6e6e6"


def detrend(values: np.ndarray) -> np.ndarray:
    padded = np.pad(values, WINDOW // 2, mode="edge")
    return values - np.convolve(padded, np.ones(WINDOW) / WINDOW, "valid")


def window(values: np.ndarray, span: tuple[float, float]) -> np.ndarray:
    n = len(values)
    return values[int(span[0] * n): int(span[1] * n)]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_MUTED)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=11.5, color=TEXT, pad=10)


def note(ax, text):
    ax.text(0, -0.2, text, transform=ax.transAxes, fontsize=8.5, color=TEXT_MUTED, va="top")


def candidate_runs():
    """Finished single-epoch d8 runs on the standard 614M tokens, no dropout."""
    for run_dir in sorted(TB_ROOT.iterdir()):
        meta_path = run_dir / "run_meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        config = meta["config"]
        if (meta.get("state") != "finished" or config["model_config"]["num_hidden_layers"] != 8
                or config["num_epochs"] != 1.0 or config["num_train_sequences"] != 600_000
                or config["dropout"] != 0 or config.get("perturb_data")):
            continue
        yield run_dir.name, config


def main():
    _, reference = scalar(REFERENCE, "train_loss")
    rows = []
    for name, config in candidate_runs():
        _, loss = scalar(name, "train_loss")
        row = {"run": name, "batch_size": config["batch_size"], "lr": config["learning_rate"],
               "schedule": config["lr_schedule"], "warmup": config["warmup_percent"],
               "weight_decay": config["weight_decay"], "qk_norm": config["qk_norm"], "grad_norm": config["grad_norm"],
               "data_seed": config["data_seed"],
               "sampling_noise": float(np.std(window(detrend(loss), MID)))}
        same_batches = config["batch_size"] == 64 and config["data_seed"] == 42 and len(loss) == len(reference)
        if same_batches and name != REFERENCE:
            diff = detrend(loss - reference)
            row["optimizer_noise_mid"] = float(np.std(window(diff, MID)))
            row["optimizer_noise_late"] = float(np.std(window(diff, LATE)))
            row["spikes"] = int(np.sum(diff[int(0.02 * len(diff)):] > SPIKE))
        if len(loss) == len(reference) and name != REFERENCE:
            row["residual_corr_with_reference"] = float(
                np.corrcoef(window(detrend(loss), MID), window(detrend(reference), MID))[0, 1])
        rows.append(row)
    by_name = {r["run"]: r for r in rows}

    fig, axes = plt.subplots(2, 3, figsize=(21, 12.5))
    fig.subplots_adjust(hspace=0.55, wspace=0.45)
    for ax in axes.flat:
        style(ax)

    # A. The wiggles are the batches: same-data runs at 10x different LR, plus another data order.
    ax = axes[0, 0]
    start, stop = 4600, 4760
    overlay = [
        ("model-d8-lr0.001-tok614M-lr-tuning-v1", "lr 1e-3, data order 42", PALETTE[0], "-"),
        (REFERENCE, "lr 3e-3, data order 42", PALETTE[1], "-"),
        ("model-d8-lr0.01-tok614M-lr-tuning-v1", "lr 1e-2, data order 42", PALETTE[2], "-"),
        ("model-d8-lr0.003-tok614M-ds4-ms4-standard-p3-seeds-v1", "lr 3e-3, data order 4", TEXT_MUTED, (0, (3, 2))),
    ]
    for name, label, color, linestyle in overlay:
        steps, loss = scalar(name, "train_loss")
        ax.plot(steps[start:stop], detrend(loss)[start:stop], color=color, linewidth=1.4, linestyle=linestyle,
                label=label)
    ax.axhline(0, color=TEXT_MUTED, linewidth=0.8)
    ax.set_xlabel("Optimizer step (mid-training, unsmoothed)", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("Train loss − 51-step mean", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    ax.set_ylim(-0.17, 0.2)
    corrs = [by_name[n]["residual_corr_with_reference"] for n, *_ in overlay[:3:2]]
    title(ax, "A. The wiggles are the batches, not the optimizer")
    note(ax, f"Same batches, 10× apart in LR: the wiggles correlate at r = {min(corrs):.3f}–{max(corrs):.3f}\n"
             f"(steps 40–60%). A different data order: r = "
             f"{by_name[overlay[3][0]]['residual_corr_with_reference']:.3f}.")

    # B. Sampling noise vs batch size.
    ax = axes[0, 1]
    sizes = sorted({r["batch_size"] for r in rows})
    medians = []
    for i, bs in enumerate(sizes):
        values = [r["sampling_noise"] for r in rows if r["batch_size"] == bs]
        medians.append(np.median(values))
        jitter = np.exp(np.linspace(-0.06, 0.06, len(values))) if len(values) > 1 else np.ones(1)
        ax.scatter(bs * jitter, values, s=22, color=PALETTE[0], alpha=0.45, edgecolor="none", zorder=3)
        ax.annotate(f"{medians[-1]:.3f}\nn={len(values)}", (bs, medians[-1]), xytext=(9, -2),
                    textcoords="offset points", fontsize=8, color=TEXT, va="center")
    ax.scatter(sizes, medians, s=70, color=PALETTE[0], edgecolor="white", linewidth=1.5, zorder=4,
               label="median per batch size")
    anchor = medians[sizes.index(64)]
    grid = np.array([12, 1400])
    ax.plot(grid, anchor * np.sqrt(64 / grid), color=TEXT_MUTED, linestyle=(0, (4, 3)), linewidth=1.2,
            label="∝ 1/√batch size (through bs 64)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Batch size (sequences of 1,024 tokens)", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("Sampling noise: SD of train loss − 51-step mean (log)", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    title(ax, "B. Batch size sets the visible noise: ∝ 1/√B")
    note(ax, "Each dot is one finished d8 run (steps 40–60%). LR, schedule, warmup and weight decay\n"
             "leave this unchanged: every bs 64 run sits at 0.039–0.040.")

    # C. Optimizer noise vs LR (bs 64, linear, wd 0.1, 1% warmup), mid-training.
    ax = axes[0, 2]
    same = [r for r in rows if "optimizer_noise_mid" in r]
    floor_runs = [r for r in same if r["lr"] == 0.003 and r["schedule"] == "linear" and r["weight_decay"] == 0.1
                  and r["warmup"] == 0.01 and r["qk_norm"]]
    floor = float(np.median([r["optimizer_noise_mid"] for r in floor_runs]))
    lr_series = {}
    for r in same:
        if r["schedule"] == "linear" and r["weight_decay"] == 0.1 and r["warmup"] == 0.01 and r["qk_norm"]:
            lr_series.setdefault(r["lr"], []).append(r["optimizer_noise_mid"])
    # Lower LRs descend on a different trend (de-trending leaves curvature); 9e-3 is one run next to 1e-2.
    lrs = sorted(lr for lr in lr_series if lr >= 1e-3 and lr != 0.009)
    ax.plot(lrs, [np.median(lr_series[lr]) for lr in lrs], color=PALETTE[0], linewidth=2, marker="o",
            markersize=7, markeredgecolor="white", label="vary peak LR (wd 0.1)")
    wd_series = {}
    for r in same:
        if r["lr"] == 0.003 and r["schedule"] == "linear" and r["warmup"] == 0.01 and r["qk_norm"]:
            wd_series.setdefault(r["weight_decay"], []).append(r["optimizer_noise_mid"])
    ax.axhline(floor, color=TEXT_MUTED, linestyle=(0, (4, 3)), linewidth=1.2)
    ax.annotate(f"floor {floor:.4f}: same recipe, independent run", (1e-3, floor), xytext=(0, -12),
                textcoords="offset points", fontsize=8, color=TEXT_MUTED)
    for lr in lrs:
        ax.annotate(f"{np.median(lr_series[lr]):.4f}", (lr, np.median(lr_series[lr])), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_xticks(lrs)
    ax.set_xticklabels([f"{lr:g}" for lr in lrs])
    ax.set_xlabel("Peak learning rate (bs 64, linear decay)", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("Optimizer noise: SD of de-trended (run − reference)", fontsize=9, color=TEXT_MUTED)
    ax.set_ylim(0, None)
    title(ax, "C. What the optimizer adds: ~10× less, grows with LR")
    wd_text = ", ".join(f"wd {wd:g}: {np.median(v):.4f}" for wd, v in sorted(wd_series.items()) if wd >= 0.2)
    note(ax, "Same batches as the reference, so batch difficulty cancels. Includes the reference's own noise.\n"
             f"Weight decay also adds noise at lr 3e-3 ({wd_text}).")

    # D. Optimizer noise over training: schedule.
    ax = axes[1, 0]
    schedule_runs = [
        ("model-d8-lr0.003-tok614M-constant-lr-scheduler-tuning-v1", "constant", PALETTE[1]),
        ("model-d8-lr0.003-tok614M-wsd0.2-lr-scheduler-tuning-v1", "wsd 0.2 (decay in last 20%)", PALETTE[2]),
        ("model-d8-lr0.003-tok614M-cos-lr-scheduler-tuning-v1", "cosine", PALETTE[3]),
        ("model-d8-lr0.003-tok614M-deterministic-deterministic-reference-1", "linear (another run of the reference)",
         PALETTE[0]),
    ]
    for name, label, color in schedule_runs:
        steps, loss = scalar(name, "train_loss")
        diff = detrend(loss - reference)
        rolling = np.sqrt(np.convolve(diff ** 2, np.ones(301) / 301, "same"))
        progress = 100 * steps / steps[-1]
        keep = (progress > 5) & (progress < 98)
        ax.plot(progress[keep], rolling[keep], color=color, linewidth=1.6, label=label)
    ax.axvspan(80, 100, color=GRID, alpha=0.6, zorder=0)
    ax.text(81, 0.0005, "wsd decays here", fontsize=8, color=TEXT_MUTED)
    ax.set_ylim(0, 0.01)  # constant LR's first ~10% is off scale: its trend differs from the reference's
    ax.set_xlabel("Training progress (%)", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("Optimizer noise (rolling 301-step RMS)", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    title(ax, "D. LR decay smooths the curve; constant LR does not")
    const = by_name[schedule_runs[0][0]]["optimizer_noise_late"]
    lin = by_name[schedule_runs[3][0]]["optimizer_noise_late"]
    note(ax, f"lr 3e-3, bs 64. Last 15% of training: constant {const:.4f} vs linear {lin:.4f}.\n"
             "Noise follows the current LR: wsd stays noisy until its decay starts.")

    # E. (c) Runs that changed the macro shape.
    ax = axes[1, 1]
    shape_runs = [
        (REFERENCE, "default recipe", TEXT_MUTED),
        ("model-d8-lr0.009-tok614M-wd1.0-warmup0.0-wsd0.2-quiz-medium-v1", "lr 9e-3, wd 1.0, no warmup, wsd", PALETTE[7]),
        ("model-d8-lr0.01-tok614M-noqknorm-p2-c2-no-qknorm-lr1e-2-v1", "lr 1e-2, no QK-norm", PALETTE[6]),
        ("model-d8-lr0.03-tok614M-lr-tuning-v1", "lr 3e-2", PALETTE[1]),
        ("model-d8-lr0.003-tok614M-constant-lr-scheduler-tuning-v1", "lr 3e-3, constant", PALETTE[2]),
    ]
    for name, label, color in shape_runs:
        steps, loss = scalar(name, "train_loss")
        smooth = np.convolve(np.pad(loss, 10, mode="edge"), np.ones(21) / 21, "valid")
        ax.plot(steps, smooth, color=color, linewidth=1.4 if name != REFERENCE else 1.8,
                linestyle=(0, (4, 3)) if name == REFERENCE else "-", label=label)
    ax.set_ylim(2.8, 5.6)
    ax.set_xlabel("Optimizer step", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("Train loss (21-step mean)", fontsize=9, color=TEXT_MUTED)
    legend = ax.legend(frameon=True, fontsize=8.5, loc="upper right", ncol=2, facecolor="white", framealpha=1)
    legend.get_frame().set_edgecolor("none")
    legend.set_zorder(5)
    title(ax, "E. Past runs that changed the macro shape")
    note(ax, "Spikes: no warmup + strong wd, or no QK-norm at high LR. Plateau: constant LR never gets\n"
             "the end-of-training drop. lr 3e-2: noisy, slow middle, recovers during decay.")

    # F. Spike counts.
    ax = axes[1, 2]
    spiky = sorted([r for r in same if r["spikes"] > 0], key=lambda r: r["spikes"])
    labels = [short_label(r) for r in spiky]
    totals = {label: labels.count(label) for label in labels}
    seen = {}
    for i, label in enumerate(labels):  # identical recipes (repeats) get a counter
        if totals[label] > 1:
            seen[label] = seen.get(label, 0) + 1
            labels[i] = f"{label} (repeat {seen[label]})"
    y = np.arange(len(spiky))
    ax.hlines(y, 0.8, [r["spikes"] for r in spiky], color=PALETTE[7], linewidth=2)
    ax.scatter([r["spikes"] for r in spiky], y, s=50, color=PALETTE[7], edgecolor="white", linewidth=1.5, zorder=3)
    for yi, r in zip(y, spiky):
        ax.annotate(str(r["spikes"]), (r["spikes"], yi), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 2000)
    ax.set_xlabel(f"Steps with loss > {SPIKE} above the same-batch reference (log)", fontsize=9, color=TEXT_MUTED)
    title(ax, "F. Spikes, measured against the same batches")
    note(ax, f"{len(same)} bs-64 runs on data order 42 checked; {len(same) - len(spiky)} have no spike at all.\n"
             "Every spiky run has a high LR (≥ 9e-3) or a high LR × weight decay.")

    path = OUT / "plots" / "loss_smoothness.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    csv_path = OUT / "results" / "p5_smoothness.csv"
    fields = ["run", "batch_size", "lr", "schedule", "warmup", "weight_decay", "qk_norm", "data_seed",
              "grad_norm", "sampling_noise", "optimizer_noise_mid", "optimizer_noise_late", "spikes",
              "residual_corr_with_reference"]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in sorted(rows, key=lambda r: (r["batch_size"], r["lr"], r["run"])):
            writer.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})

    print(f"reference floor (mid) {floor:.4f}; sampling noise medians: "
          + ", ".join(f"bs{s} {m:.4f}" for s, m in zip(sizes, medians)))
    for r in spiky:
        print(f"  spikes {r['spikes']:4d}  {r['run']}")
    print(path)
    print(csv_path)


def short_label(r) -> str:
    parts = [f"lr {r['lr']:g}"]
    if r["weight_decay"] != 0.1:
        parts.append(f"wd {r['weight_decay']:g}")
    if r["warmup"] != 0.01:
        parts.append(f"warmup {r['warmup']:g}")
    if r["schedule"] != "linear":
        parts.append(r["schedule"])
    if not r["qk_norm"]:
        parts.append("no QK-norm")
    if r["grad_norm"] != 1.0:
        parts.append("no clip" if r["grad_norm"] is None else f"clip {r['grad_norm']:g}")
    return ", ".join(parts)


if __name__ == "__main__":
    main()
