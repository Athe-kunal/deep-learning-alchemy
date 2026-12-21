"""Problems 3 and 4: run-to-run variation from weight init, and how tiny
perturbations amplify during training.

Every run is deterministic. The reference is p3's deterministic-reference-1
(seed 42). reference-2 is the determinism check; it must match exactly.

Writes plots/variation_amplification.png and results/p3_p4.csv.

    PYTHONPATH=. uv run python -m experiments.summary.plot_variation_amplification
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.summary.plot_all_experiments import GRID, PLOT_DIR, TEXT, TEXT_MUTED, style_axes
from train import TrainConfig

TB_ROOT = Path(TrainConfig().tensorboard_dir)
OUT_PATH = PLOT_DIR / "variation_amplification.png"
CSV_PATH = Path(__file__).parent / "results" / "p3_p4.csv"
PREFIX = "model-d8-lr0.003-tok614M-deterministic-"
REFERENCE = PREFIX + "deterministic-reference-1"
DETERMINISM_CHECK = PREFIX + "deterministic-reference-2"
SEEDS = {seed: PREFIX + f"ms{seed}-p3-init-seed-v1" for seed in (1, 2, 3)}
DATA_SEEDS = {seed: PREFIX + f"ds{seed}-p3-data-seed-v1" for seed in (1, 2, 3)}
SMOOTH = 51  # steps in the rolling mean of |train-loss difference|

# key -> (run name, label, color). Fixed slots of the validated categorical order.
PERTURBATIONS = {
    "token": (PREFIX + "perturb1tok-p4-token-flip-v1", "1 token flipped (at load)", "#f47230"),
    "T1000-1e-06": (PREFIX + "T1000-s1e-06-p4-weight-noise-v1", "noise 1e-6 at step 1000", "#00b894"),
    "T1000-1e-04": (PREFIX + "T1000-s1e-04-p4-weight-noise-v1", "noise 1e-4 at step 1000", "#257de0"),
    "T1000-1e-02": (PREFIX + "T1000-s1e-02-p4-weight-noise-v1", "noise 1e-2 at step 1000", "#f2a600"),
    "T4000-1e-04": (PREFIX + "T4000-s1e-04-p4-weight-noise-v1", "noise 1e-4 at step 4000", "#ee7fac"),
    "T8000-1e-04": (PREFIX + "T8000-s1e-04-p4-weight-noise-v1", "noise 1e-4 at step 8000", "#008a17"),
    "T100-1e-04": (PREFIX + "T100-s1e-04-p4-weight-noise-v1", "noise 1e-4 at step 100", "#6a4ce2"),
    "T6000-1e-04": (PREFIX + "T6000-s1e-04-p4-weight-noise-v1", "noise 1e-4 at step 6000", "#ec4647"),
    # Same hue as its 1e-4 partner, drawn dashed (size variant at the same step).
    "T8000-1e-02": (PREFIX + "T8000-s1e-02-p4-weight-noise-v1", "noise 1e-2 at step 8000", "#008a17"),
}
DASHED = {"T8000-1e-02"}
SIZE_KEYS = ("token", "T1000-1e-06", "T1000-1e-04", "T1000-1e-02")
TIMING_KEYS = ("T100-1e-04", "T1000-1e-04", "T4000-1e-04", "T6000-1e-04", "T8000-1e-04", "T8000-1e-02")
SEED_COLOR = "#8a8a8a"


def load(run_name):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(TB_ROOT / run_name), size_guidance={"scalars": 0})
    acc.Reload()
    # Keep the last value per step (a resumed run can log a step twice).
    train = {e.step: e.value for e in acc.Scalars("train_loss")}
    val = {e.step: e.value for e in acc.Scalars("val_loss")}
    steps = np.array(sorted(train))
    val_steps = np.array(sorted(val))
    return steps, np.array([train[s] for s in steps]), val_steps, np.array([val[s] for s in val_steps])


def diff_to(ref, run):
    steps, train, val_steps, val = run
    ref_train = dict(zip(ref[0], ref[1]))
    ref_val = dict(zip(ref[2], ref[3]))
    train_diff = np.array([t - ref_train[s] for s, t in zip(steps, train)])
    val_diff = np.array([v - ref_val[s] for s, v in zip(val_steps, val)])
    return steps, train_diff, val_steps, val_diff


def rolling_abs(x, window=SMOOTH):
    kernel = np.ones(window) / window
    return np.convolve(np.abs(x), kernel, mode="same")


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=11, color=TEXT, pad=10)


def note(ax, text):
    ax.text(0, -0.2, text, transform=ax.transAxes, va="top", fontsize=8.5, color=TEXT_MUTED)


def main() -> None:
    ref = load(REFERENCE)
    check = diff_to(ref, load(DETERMINISM_CHECK))
    from experiments.summary.tb_utils import is_finished

    seeds = {seed: load(name) for seed, name in SEEDS.items()}
    data_seeds = {seed: load(name) for seed, name in DATA_SEEDS.items() if is_finished(name)}
    perturbed = {key: diff_to(ref, load(name)) for key, (name, _, _) in PERTURBATIONS.items() if is_finished(name)}
    missing = [name for name, _, _ in PERTURBATIONS.values() if not is_finished(name)]
    missing += [name for name in DATA_SEEDS.values() if not is_finished(name)]
    for name in missing:
        print(f"  not finished, skipped: {name}")

    ref_final = ref[3][-1]
    seed_finals = [ref_final] + [run[3][-1] for run in seeds.values()]
    seed_sd = float(np.std(seed_finals, ddof=1))
    print(f"determinism check: max |train diff| {np.abs(check[1]).max():.2e}, "
          f"max |val diff| {np.abs(check[3]).max():.2e}")
    print("init seeds final val: " + ", ".join(f"{v:.4f}" for v in seed_finals) + f"  SD {seed_sd:.4f}")

    rows = [{"run": REFERENCE, "kind": "reference (seed 42)", "final_val": round(float(ref_final), 6),
             "diff_vs_reference": 0.0}]
    rows.append({"run": DETERMINISM_CHECK, "kind": "determinism check", "final_val": round(float(ref_final + check[3][-1]), 6),
                 "diff_vs_reference": float(check[3][-1])})
    for seed, run in seeds.items():
        rows.append({"run": SEEDS[seed], "kind": f"init seed {seed}", "final_val": round(float(run[3][-1]), 6),
                     "diff_vs_reference": round(float(run[3][-1] - ref_final), 6)})
    for seed, run in data_seeds.items():
        rows.append({"run": DATA_SEEDS[seed], "kind": f"data seed {seed}", "final_val": round(float(run[3][-1]), 6),
                     "diff_vs_reference": round(float(run[3][-1] - ref_final), 6)})
    for key, (name, label, _) in PERTURBATIONS.items():
        if key not in perturbed:
            continue
        d = perturbed[key][3][-1]
        rows.append({"run": name, "kind": label, "final_val": round(float(ref_final + d), 6),
                     "diff_vs_reference": round(float(d), 6)})
        print(f"{label:<28} final val diff {d:+.6f}   mean |train diff| last 500 steps "
              f"{np.abs(perturbed[key][1][-500:]).mean():.5f}")
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.subplots_adjust(wspace=0.32, hspace=0.55)

    # A. Init seeds vs seed 42 over training.
    ax = axes[0, 0]
    for i, (seed, run) in enumerate(seeds.items()):
        _, _, vs, vd = diff_to(ref, run)
        ax.plot(vs, vd, color=SEED_COLOR, linewidth=1.4, label="init seeds 1, 2, 3 − seed 42" if i == 0 else None)
    for i, (seed, run) in enumerate(data_seeds.items()):
        _, _, vs, vd = diff_to(ref, run)
        ax.plot(vs, vd, color=SEED_COLOR, linewidth=1.4, linestyle=(0, (4, 3)),
                label="data orders 1, 2, 3 − data order 42" if i == 0 else None)
    ax.plot(check[2], check[3], color=TEXT, linewidth=1.8, label="identical rerun (determinism check)")
    ax.axhline(0, color=GRID, linewidth=1.2, zorder=0)
    ax.set_ylim(-0.035, 0.035)
    ax.set_xlabel("Optimizer step", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("Val loss difference vs seed 42", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    title(ax, "A. Init seed (solid) and data order (dashed) vs seed 42")
    note(ax, "The identical rerun matches exactly at every step. Each other line changes\n"
             "one source only (deterministic kernels).")

    # B. Final val loss: init-seed spread vs perturbation spread.
    ax = axes[0, 1]
    ax.scatter(np.zeros(len(seed_finals)) + np.linspace(-0.06, 0.06, len(seed_finals)), seed_finals,
               s=60, color=SEED_COLOR, edgecolor="white", linewidth=1.5, zorder=3, label="init seed (4 runs)")
    ax.errorbar([0.25], [np.mean(seed_finals)], yerr=[seed_sd], fmt="_", color=TEXT, capsize=6, markersize=14)
    ax.annotate(f"SD {seed_sd:.4f}", (0.25, np.mean(seed_finals)), xytext=(10, 0), textcoords="offset points",
                va="center", fontsize=8.5, color=TEXT)
    if data_seeds:
        data_finals = [ref_final] + [run[3][-1] for run in data_seeds.values()]
        ax.scatter(1 + np.linspace(-0.06, 0.06, len(data_finals)), data_finals, s=60, color=SEED_COLOR,
                   edgecolor="white", linewidth=1.5, zorder=3)
        if len(data_finals) > 1:
            data_sd = float(np.std(data_finals, ddof=1))
            ax.errorbar([1.25], [np.mean(data_finals)], yerr=[data_sd], fmt="_", color=TEXT, capsize=6,
                        markersize=14)
            ax.annotate(f"SD {data_sd:.4f}", (1.25, np.mean(data_finals)), xytext=(10, 0),
                        textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
            print(f"data seeds final val: " + ", ".join(f"{v:.4f}" for v in data_finals) + f"  SD {data_sd:.4f}")
    keys = list(perturbed)
    for i, key in enumerate(keys):
        ax.scatter([2 + (i - (len(keys) - 1) / 2) * 0.05], [ref_final + perturbed[key][3][-1]], s=60,
                   color=PERTURBATIONS[key][2], edgecolor="white", linewidth=1.5, zorder=3,
                   marker="D" if key in DASHED else "o")
    ax.axhline(ref_final, color=GRID, linewidth=1.2, zorder=0)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["different\ninit seed", "different\ndata order", "one tiny\nperturbation (P4)"],
                       fontsize=9, color=TEXT)
    ax.set_xlim(-0.4, 2.6)
    ax.set_ylabel("Final validation loss", fontsize=9, color=TEXT_MUTED)
    title(ax, "B. Final loss: init seed vs data order vs tiny perturbation")
    note(ax, "Grey line = seed 42 reference (2.9272). Perturbation colors match panels C–E.\n"
             "Every perturbation lands within 0.0005 of the reference.")

    # C. Amplification by size (smoothed |train diff|, log).
    ax = axes[0, 2]
    for key in [k for k in SIZE_KEYS if k in perturbed]:
        steps, diff, _, _ = perturbed[key]
        _, label, color = PERTURBATIONS[key]
        ax.plot(steps, rolling_abs(diff), color=color, linewidth=1.6, label=label)
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 0.1)
    ax.set_xlabel("Optimizer step", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel(f"|train loss − reference| ({SMOOTH}-step mean)", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    title(ax, "C. Kick size: all sizes end at the same gap")
    note(ax, "A 1e-6 and a 1e-2 kick at step 1000 give the same curve: ~1e-4 at once,\n"
             "growing to a ~1e-3 plateau by step ~2000. The kick size does not matter.")

    # D. Zoom on the growth right after the kick.
    ax = axes[1, 0]
    for key in [k for k in SIZE_KEYS[1:] if k in perturbed]:
        steps, diff, _, _ = perturbed[key]
        _, label, color = PERTURBATIONS[key]
        mask = (steps >= 1000) & (steps <= 1400) & (diff != 0)
        ax.plot(steps[mask], np.abs(diff[mask]), color=color, linewidth=1.0, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Optimizer step (unsmoothed)", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("|train loss − reference|", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    title(ax, "D. Right after the kick: no memory of its size")
    note(ax, "Even a 1e-6 kick changes the next step's loss by ~1e-4, like a 1e-2 kick:\n"
             "(likely bf16 rounding: any change flips roundings everywhere at once).")

    # E. Amplification by timing.
    ax = axes[1, 1]
    for key in [k for k in TIMING_KEYS if k in perturbed]:
        steps, diff, _, _ = perturbed[key]
        _, label, color = PERTURBATIONS[key]
        ax.plot(steps, rolling_abs(diff), color=color, linewidth=1.6, label=label,
                linestyle=(0, (4, 2)) if key in DASHED else "-")
    # LR schedule shape as background (x in steps, y in axes fraction: no second axis).
    lr = np.clip(1 - (ref[0] - 94) / (9375 - 94), 0, 1)
    ax.fill_between(ref[0], 0, lr * 0.95, color="#f1f1f1", zorder=0, transform=ax.get_xaxis_transform())
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 0.1)
    ax.set_xlabel("Optimizer step (grey area = learning-rate schedule)", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel(f"|train loss − reference| ({SMOOTH}-step mean)", fontsize=9, color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    title(ax, "E. Kick timing: late kicks barely grow")
    note(ax, "Same 1e-4 kick at different steps (dashed: a 1e-2 kick at step 8000).\n"
             "Later kicks meet a smaller LR and fewer steps, so they amplify less.")

    # F. Final gap per perturbation vs seed SD.
    ax = axes[1, 2]
    keys = [k for k in PERTURBATIONS if k in perturbed]
    finals = [abs(perturbed[k][3][-1]) for k in keys]
    y = np.arange(len(keys))[::-1]
    for yi, k, v in zip(y, keys, finals):
        ax.hlines(yi, 1e-6, v, color=PERTURBATIONS[k][2], linewidth=2)
        ax.scatter([v], [yi], s=60, color=PERTURBATIONS[k][2], edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"{perturbed[k][3][-1]:+.6f}", (v, yi), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT)
    ax.axvline(seed_sd, color=SEED_COLOR, linestyle=(0, (4, 3)), linewidth=1.4)
    ax.text(seed_sd, len(keys) - 0.4, f" init-seed SD {seed_sd:.4f}", fontsize=8.5, color=TEXT_MUTED, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(1e-6, 0.05)
    ax.set_ylim(-0.6, len(keys) - 0.1)
    ax.set_yticks(y)
    short = {"token": "token flip", "T1000-1e-06": "1e-6 @ 1000", "T1000-1e-04": "1e-4 @ 1000",
             "T1000-1e-02": "1e-2 @ 1000", "T4000-1e-04": "1e-4 @ 4000", "T8000-1e-04": "1e-4 @ 8000",
             "T100-1e-04": "1e-4 @ 100", "T6000-1e-04": "1e-4 @ 6000", "T8000-1e-02": "1e-2 @ 8000"}
    ax.set_yticklabels([short[k] for k in keys], fontsize=8.5, color=TEXT)
    ax.set_xlabel("|final val loss − reference| (log)", fontsize=9, color=TEXT_MUTED)
    title(ax, "F. Final gap left by each perturbation")
    note(ax, "Each bar: one perturbation's final gap to the reference.\n"
             "Dashed line: the init-seed SD, for scale.")

    for ax in axes.flat:
        style_axes(ax)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n{OUT_PATH}\n{CSV_PATH}")


if __name__ == "__main__":
    main()
