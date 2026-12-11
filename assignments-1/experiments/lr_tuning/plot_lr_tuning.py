from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
import numpy as np

from experiments.lr_tuning.launch_lr_tuning import EXPERIMENT_KEY, LEARNING_RATES
from writers import RunRecord, resolve_writer_class


PLOT_DIR = Path(__file__).resolve().parent / "plots"
OUT_PATH = PLOT_DIR / f"{EXPERIMENT_KEY}_loss_summary.png"

PURPLE = "#7030A0"
LIGHT_BLUE = "#8CD9FF"
RED = "#e74c3c"
DARK = "#111111"
GRAY = "#777777"
LR_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "lr_purple_light_blue",
    [PURPLE, LIGHT_BLUE],
)
LR_NORM = mcolors.LogNorm(vmin=min(LEARNING_RATES), vmax=max(LEARNING_RATES))
LEFT_X_TICKS = [100, 300, 1_000, 3_000, 10_000]
LEFT_X_TICK_LABELS = ["100", "300", "1k", "3k", "10k"]
LEFT_Y_TICKS = [3, 4, 5, 6]
LEFT_Y_TICK_LABELS = ["3", "4", "5", "6"]


@dataclass(frozen=True)
class LRTuningRun:
    learning_rate: float
    val_loss: float
    train_loss: float | None
    val_steps: np.ndarray
    val_losses: np.ndarray
    name: str
    state: str
    created_at: str
    url: str


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["P052", "Palatino", "Palatino Linotype", "serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "P052",
            "mathtext.it": "P052:italic",
            "mathtext.bf": "P052:bold",
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.18,
        }
    )


def finite_float(value) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def run_learning_rate(run: RunRecord) -> float | None:
    for key in ("optim_lr", "learning_rate"):
        value = finite_float(run.config.get(key))
        if value is not None:
            return value

    match = re.search(
        r"-lr([0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)",
        run.name or "",
        re.IGNORECASE,
    )
    if match is None:
        return None
    return finite_float(match.group(1))


def expected_learning_rate(learning_rate: float | None) -> float | None:
    if learning_rate is None:
        return None
    for expected in LEARNING_RATES:
        if math.isclose(learning_rate, expected, rel_tol=1e-12, abs_tol=0.0):
            return expected
    return None


def created_at_sort_key(created_at: str) -> float:
    if not created_at:
        return 0.0
    try:
        return datetime.fromisoformat(created_at.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def is_exact_experiment_run(run: RunRecord) -> bool:
    return (run.name or "").endswith(f"-{EXPERIMENT_KEY}")


def matching_runs(writer: str = "tensorboard") -> list[LRTuningRun]:
    records = resolve_writer_class(writer).read_runs(EXPERIMENT_KEY)

    latest_by_lr = {}
    for run in records:
        if EXPERIMENT_KEY not in run.tags or not is_exact_experiment_run(run):
            continue
        learning_rate = expected_learning_rate(run_learning_rate(run))
        if learning_rate is None:
            continue
        sort_key = created_at_sort_key(run.created_at)
        current = latest_by_lr.get(learning_rate)
        if current is None or sort_key > current[0]:
            latest_by_lr[learning_rate] = (sort_key, run)

    collected = []
    for learning_rate in LEARNING_RATES:
        candidate = latest_by_lr.get(learning_rate)
        if candidate is None:
            continue
        _, run = candidate
        points = run.metric("val_loss")
        val_steps = np.array([step for step, _ in points])
        val_losses = np.array([value for _, value in points])
        val_loss = run.final_metric("val_loss")
        if val_loss is None:
            continue
        collected.append(
            LRTuningRun(
                learning_rate=learning_rate,
                val_loss=val_loss,
                train_loss=run.final_metric("train_loss"),
                val_steps=val_steps,
                val_losses=val_losses,
                name=run.name,
                state=run.state,
                created_at=run.created_at,
                url=run.url,
            )
        )
    return sorted(collected, key=lambda item: item.learning_rate)


def plot_runs(runs: list[LRTuningRun]) -> Path:
    if not runs:
        raise RuntimeError(
            f"No runs found for tag {EXPERIMENT_KEY!r}. For Modal runs, first copy "
            "the logs locally, e.g. `uv run modal volume get volume-dl_alchemy "
            "/tensorboard ~/dl_alchemy/`."
        )

    set_style()
    learning_rates = np.array([run.learning_rate for run in runs])
    val_losses = np.array([run.val_loss for run in runs])
    best_index = int(np.argmin(val_losses))

    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=(10, 4.2),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )

    for run in runs:
        if not run.val_losses.size:
            continue
        color = LR_CMAP(LR_NORM(run.learning_rate))
        ax_left.plot(
            run.val_steps + 1,
            run.val_losses,
            color=color,
            linewidth=1.8,
            alpha=0.9,
            label=f"{run.learning_rate:.0e}",
            zorder=4,
        )

    ax_left.set_xlabel("Optimizer step")
    ax_left.set_ylabel("Validation loss")
    ax_left.set_title("Loss Trajectories")
    ax_left.set_xscale("log")
    ax_left.set_yscale("log")
    ax_left.set_xticks(LEFT_X_TICKS)
    ax_left.set_xticklabels(LEFT_X_TICK_LABELS)
    ax_left.set_yticks(LEFT_Y_TICKS)
    ax_left.set_yticklabels(LEFT_Y_TICK_LABELS)
    ax_left.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_left.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_left.grid(True, which="major", linestyle=":", alpha=0.3)
    ax_left.grid(True, which="minor", axis="y", linestyle=":", alpha=0.15)
    ax_left.legend(title="LR", frameon=False, fontsize=8.5, title_fontsize=9, ncol=2)

    ax_right.plot(
        learning_rates,
        val_losses,
        color=GRAY,
        linewidth=1.0,
        alpha=0.45,
        zorder=3,
    )
    ax_right.scatter(
        learning_rates,
        val_losses,
        s=80,
        c=learning_rates,
        cmap=LR_CMAP,
        norm=LR_NORM,
        edgecolor=DARK,
        linewidth=1.2,
        zorder=5,
    )
    ax_right.scatter(
        [learning_rates[best_index]],
        [val_losses[best_index]],
        s=150,
        facecolors="none",
        edgecolor=RED,
        linewidth=2.0,
        zorder=6,
        label=f"best: {learning_rates[best_index]:.0e}",
    )

    ax_right.set_xscale("log")
    ax_right.set_xticks(list(LEARNING_RATES))
    ax_right.set_xticklabels(
        [f"{lr:.0e}" for lr in LEARNING_RATES],
        rotation=20,
        ha="right",
    )
    ax_right.set_xlabel("Learning rate")
    ax_right.set_ylabel("Final validation loss")
    ax_right.set_title("Final Loss")
    ax_right.margins(y=0.12)
    ax_right.grid(True, which="major", linestyle=":", alpha=0.3)
    ax_right.grid(True, which="minor", axis="y", linestyle=":", alpha=0.15)
    ax_right.legend(frameon=False, loc="best")

    for lr, loss in zip(learning_rates, val_losses, strict=True):
        ax_right.annotate(
            f"{loss:.3f}",
            xy=(lr, loss),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=GRAY,
            clip_on=False,
        )

    sm = mpl.cm.ScalarMappable(norm=LR_NORM, cmap=LR_CMAP)
    sm.set_array([])
    colorbar = fig.colorbar(sm, ax=[ax_left, ax_right], fraction=0.03, pad=0.02)
    colorbar.set_label("Learning rate")
    colorbar.set_ticks(list(LEARNING_RATES))
    colorbar.set_ticklabels([f"{lr:.0e}" for lr in LEARNING_RATES])

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH)
    plt.close(fig)
    return OUT_PATH


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--writer",
        default="tensorboard",
        help="Backend to read runs from: tensorboard, wandb, or module:WriterClass.",
    )
    args = parser.parse_args()
    runs = matching_runs(args.writer)
    for run in runs:
        print(
            f"lr={run.learning_rate:g} val_loss={run.val_loss:.6f} "
            f"eval_points={len(run.val_losses)} state={run.state} "
            f"created_at={run.created_at} name={run.name}"
        )
    print(plot_runs(runs).resolve())


if __name__ == "__main__":
    main()
