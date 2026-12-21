"""Summarize every logged experiment in one figure.

Top: one panel per experiment tag (validation loss vs training tokens), each
with the default recipe (bs 64, lr 3e-3, linear, 1% warmup) as a gray dashed
reference. Bottom: every finished run ranked by final validation loss.

Runs still logging are drawn dashed and left out of the ranking. Runs that
stopped logging long ago without finishing are reported as abandoned and
skipped.

    uv run python -m experiments.summary.plot_all_experiments
    uv run python -m experiments.summary.plot_all_experiments --writer wandb
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec

from train import TrainConfig, training_model_name
from writers import RunRecord, TensorBoardWriter, resolve_writer_class

PLOT_DIR = Path(__file__).resolve().parent / "plots"
OUT_PATH = PLOT_DIR / "all_experiments.png"

# Ranking x-axis stops here; worse runs are pinned to the edge with their value.
RANKING_MAX_LOSS = 3.3  # worse runs get an off-scale arrow with their value

# Runs marked "running" whose files have not changed for this long are abandoned.
STALE_MINUTES = 60

# Validated categorical palette (light surface), assigned in fixed order.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
REFERENCE = "#8a8a8a"
HIGHLIGHT = "#257de0"

OWN_FIGURE_TAG_PREFIXES = ("p2-", "p3-", "p4-", "p5-", "p6-")

# Friendly panel titles per tag; unknown tags fall back to the tag itself.
GROUP_TITLES = {
    "lr-tuning-v1": "Learning rate (bs 64, linear)",
    "lr-scheduler-tuning-v1": "LR schedule (bs 64, lr 3e-3)",
    "batch-size-tuning-v1": "Batch size (lr 3e-3, 1% warmup)",
    "batch-size--lr-tuning-v1": "Batch size (lr 3e-2, ~93 warmup steps)",
    "batch-size-128-lr-tuning-v1": "Learning rate at bs 128",
    "constant-lr-warmup-v1": "Constant LR with 1% warmup (bs 64, lr 3e-3)",
    "weight-decay-learning-rate-v1": "Weight decay and LR (bs 64, linear)",
    "a-sweeps-v1": "(a) Weight decay and warmup sweeps (bs 64, lr 3e-3)",
    "b-lr-bs-v1": "(b) LR x batch size",
    "b-lr-wd-v1": "(b) LR x weight decay (bs 64)",
    "b-lr-warmup-v1": "(b) LR x warmup (bs 64)",
    "b-bs-warmup-v1": "(b) Batch size x warmup (bs 256, lr 6e-3)",
    "b-bs-wd-v1": "(b) Batch size x weight decay (bs 256, lr 6e-3)",
    "c-schedule-lr-v1": "(c) Schedule x LR (bs 64)",
    "c-schedule-wd-v1": "(c) Schedule x weight decay (bs 64, lr 3e-3)",
    "c-schedule-bs-v1": "(c) Schedule x batch size (bs 256, lr 6e-3)",
    "c-schedule-warmup-v1": "(c) Schedule x warmup (cosine, 3%)",
    "c-extra-knobs-v1": "(c) WSD decay, Adam beta2, grad clipping",
    "quiz-check-v1": "Quiz check: bs 128, lr 1e-3 (p. 6 option B)",
    "quiz-medium-v1": "Quiz medium: lr 9e-3, wd 1.0 (p. 7)",
}

DEFAULTS = TrainConfig()
BASELINE = {
    "batch_size": DEFAULTS.batch_size,
    "optim_lr": DEFAULTS.learning_rate,
    "lr_schedule": DEFAULTS.lr_schedule,
    "warmup_percent": DEFAULTS.warmup_percent,
    "weight_decay": DEFAULTS.weight_decay,
}
# These plots compare hyperparameters on one setup: the default model on DCLM.
# Runs on other datasets (e.g. taxonomy_weekly) or other model sizes (the
# scaling-law sweep) are not comparable and are left out.
REFERENCE_DATASET = DEFAULTS.train_dataset.tag
REFERENCE_MODEL = training_model_name(DEFAULTS)


def is_reference_setup(record: RunRecord) -> bool:
    dataset = record.config.get("train_dataset") or {}
    tag = dataset.get("tag") if isinstance(dataset, dict) else getattr(dataset, "tag", None)
    return tag == REFERENCE_DATASET and record.config.get("model_name") == REFERENCE_MODEL
# Fields that can differ between runs, in the order used to build labels.
LABEL_FIELDS = (
    "optim_lr", "weight_decay", "lr_schedule", "batch_size", "warmup_percent",
    "beta2", "grad_norm", "model_seed",
)


@dataclass
class Run:
    record: RunRecord
    tag: str
    status: str  # finished | running | abandoned | interrupted

    @property
    def config(self):
        return self.record.config

    @property
    def total_steps(self) -> int:
        return int(self.config["total_steps"])

    @property
    def tokens_per_step(self) -> int:
        return int(self.config["batch_size"]) * int(
            self.config["train_tokens"] // self.config["num_train_sequences"]
        )

    def val_curve(self):
        points = self.record.metric("val_loss")
        return (
            [(step + 1) * self.tokens_per_step for step, _ in points],
            [value for _, value in points],
        )

    @property
    def last_step(self) -> int:
        points = self.record.metric("train_loss") or self.record.metric("val_loss")
        return points[-1][0] + 1 if points else 0

    @property
    def final_val(self) -> float | None:
        return self.record.final_metric("val_loss")

    @property
    def is_baseline(self) -> bool:
        return all(self.config.get(key) == value for key, value in BASELINE.items())


def format_field(key, value) -> str:
    if key == "optim_lr":
        return f"lr {value:.0e}".replace("e-0", "e-")
    if key == "lr_schedule":
        return str(value)
    if key == "batch_size":
        return f"bs {value}"
    if key == "warmup_percent":
        return f"warmup {value:g}"
    if key == "weight_decay":
        return f"wd {value:g}"
    if key == "beta2":
        return f"beta2 {value:g}"
    if key == "grad_norm":
        return "no clip" if value is None else f"clip {value:g}"
    if key == "model_seed":
        return f"seed {value}"
    return f"{key} {value}"


def warmup_was_skipped(run: Run) -> bool:
    """True if the config asked for warmup but the logged LR started at full value.

    Older ConstantScheduler runs ignored warmup_percent; this reads the logged
    learning rate instead of trusting the config.
    """
    if not run.config.get("warmup_percent"):
        return False
    learning_rates = run.record.metric("learning_rate")
    return bool(learning_rates) and learning_rates[0][1] >= 0.99 * float(run.config["optim_lr"])


def run_label(run: Run, varying: list[str]) -> str:
    fields = varying or ["optim_lr"]
    parts = []
    for key in fields:
        if key == "warmup_percent" and warmup_was_skipped(run):
            parts.append("no warmup (ignored)")
        else:
            parts.append(format_field(key, run.config.get(key)))
    return ", ".join(parts)


def varying_fields(runs: list[Run]) -> list[str]:
    return [
        key
        for key in LABEL_FIELDS
        if len({json.dumps(run.config.get(key)) for run in runs}) > 1
    ]


def run_status(record: RunRecord) -> str:
    if record.state == "finished":
        return "finished"
    if record.state == "running":
        run_dir = Path(record.url)
        if run_dir.is_dir():
            newest = max((p.stat().st_mtime for p in run_dir.iterdir()), default=0)
            if (time.time() - newest) / 60 > STALE_MINUTES:
                return "abandoned"
        return "running"
    return record.state


def all_tags(writer: str) -> list[str]:
    if resolve_writer_class(writer) is not TensorBoardWriter:
        return list(GROUP_TITLES)
    root = Path(TrainConfig().tensorboard_dir)
    tags = set()
    for meta_path in root.glob(f"*/{TensorBoardWriter.META_FILENAME}"):
        run_tags = json.loads(meta_path.read_text()).get("tags", [])
        # p2-p6 runs (scaling ladder, seeds, perturbations, ...) have their own figures. Skip all
        # of such a run's tags, so secondary labels like "standard" don't become P1 panels.
        if any(tag.startswith(OWN_FIGURE_TAG_PREFIXES) for tag in run_tags):
            continue
        tags.update(run_tags)
    known = [tag for tag in GROUP_TITLES if tag in tags]
    return known + sorted(tags - set(known))


def load_runs(writer: str) -> dict[str, list[Run]]:
    writer_cls = resolve_writer_class(writer)
    groups = {}
    for tag in all_tags(writer):
        runs = [
            Run(record=record, tag=tag, status=run_status(record))
            for record in writer_cls.read_runs(tag)
            if record.metric("val_loss") and is_reference_setup(record)
        ]
        if runs:
            groups[tag] = runs
    return groups


def find_baseline(groups: dict[str, list[Run]]) -> Run | None:
    candidates = [
        run
        for runs in groups.values()
        for run in runs
        if run.is_baseline and run.status == "finished"
    ]
    return min(candidates, key=lambda run: run.record.created_at) if candidates else None


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9, length=3)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def token_formatter(value, _pos):
    if value >= 1e9:
        return f"{value / 1e9:g}B"
    if value >= 1e6:
        return f"{value / 1e6:g}M"
    return f"{value:g}"


def plot_group(ax, title, runs, baseline, y_limits):
    shown = [run for run in runs if run.status in ("finished", "running")]
    varying = varying_fields(shown)
    if baseline is not None:
        xs, ys = baseline.val_curve()
        ax.plot(
            xs, ys, color=REFERENCE, linewidth=1.6, linestyle=(0, (4, 3)),
            label="default recipe", zorder=2,
        )
    order = sorted(
        shown,
        key=lambda run: [json.dumps(run.config.get(key), sort_keys=True) for key in varying]
        if not all(isinstance(run.config.get(k), (int, float)) for k in varying)
        else [run.config.get(key) for key in varying],
    )
    for index, run in enumerate(order):
        if baseline is not None and run.record.name == baseline.record.name:
            continue
        xs, ys = run.val_curve()
        label = run_label(run, varying)
        if run.status == "running":
            label += f" (running, {run.last_step / run.total_steps:.0%})"
        ax.plot(
            xs, ys,
            color=SERIES_COLORS[index % len(SERIES_COLORS)],
            linewidth=2.0,
            # Past the 6th series, reuse the hue order with a dash-dot line so
            # identity never depends on a repeated color alone.
            linestyle=(0, (2, 1.5)) if run.status == "running"
            else ((0, (6, 2, 1, 2)) if index >= len(SERIES_COLORS) else "-"),
            label=label,
            zorder=3,
        )
    style_axes(ax)
    ax.set_xscale("log")
    ax.set_ylim(*y_limits)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(token_formatter))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=8)
    ax.set_xlabel("Training tokens", fontsize=9, color=TEXT_MUTED)
    ax.set_ylabel("Validation loss", fontsize=9, color=TEXT_MUTED)
    # Curves start above the clipped top-left and end bottom-right, so lower-left is free.
    ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=TEXT, handlelength=2.2)


def plot_ranking(ax, ranked, baseline):
    names = []
    for run, label in ranked:
        name = f"{GROUP_TITLES.get(run.tag, run.tag).split(' (')[0]}: {label}"
        if run.is_baseline:
            name += "  [default recipe]"
        names.append(name)
    values = [run.final_val for run, _ in ranked]
    y_positions = list(range(len(ranked)))[::-1]
    best = min(values)
    x_max = max(min(max(values), RANKING_MAX_LOSS), best + 0.1)
    for y, (run, _), value in zip(y_positions, ranked, values):
        is_base = baseline is not None and run.is_baseline
        clipped = value > x_max
        shown = x_max if clipped else value
        ax.hlines(y, best - 0.02, shown, color=GRID, linewidth=1.0, zorder=1)
        ax.scatter(
            [shown], [y], s=64, zorder=3,
            marker=">" if clipped else "o",
            color=HIGHLIGHT if is_base else TEXT_MUTED,
            edgecolor="white", linewidth=2.0,
        )
        delta = "" if baseline is None or is_base else f"  ({value - baseline.final_val:+.3f})"
        text = f"{value:.3f}{delta}" + ("  off scale" if clipped else "")
        ax.annotate(
            text, xy=(shown, y), xytext=(-8 if clipped else 8, 0), textcoords="offset points",
            va="center", ha="right" if clipped else "left", fontsize=8.5, color=TEXT,
            bbox=dict(facecolor="white", edgecolor="none", pad=1) if clipped else None,
        )
    if baseline is not None:
        ax.axvline(baseline.final_val, color=REFERENCE, linewidth=1.0, linestyle=(0, (4, 3)), zorder=0)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(names, fontsize=9, color=TEXT)
    style_axes(ax)
    ax.grid(False, axis="y")
    ax.set_xlim(best - 0.02, x_max + 0.12 * (x_max - best))
    ax.set_xlabel("Final validation loss (lower is better)", fontsize=9, color=TEXT_MUTED)
    ax.set_title(
        "All finished runs, ranked  ·  blue = default recipe  ·  (±) = difference from default",
        loc="left", fontsize=11, color=TEXT, pad=8,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--writer", default="tensorboard")
    args = parser.parse_args()

    groups = load_runs(args.writer)
    if not groups:
        raise RuntimeError("No runs with validation loss found.")
    baseline = find_baseline(groups)

    finished_ranked = []
    for tag, runs in groups.items():
        varying = varying_fields([r for r in runs if r.status in ("finished", "running")])
        for run in runs:
            if run.status == "finished" and run.final_val is not None:
                finished_ranked.append((run, run_label(run, varying)))
    finished_ranked.sort(key=lambda item: item[0].final_val)

    all_final = [run.final_val for run, _ in finished_ranked]
    y_limits = (min(all_final) - 0.05, 4.5)

    panel_count = len(groups)
    columns = 3
    panel_rows = (panel_count + columns - 1) // columns
    ranking_height = max(4.0, 0.32 * len(finished_ranked))
    fig = plt.figure(figsize=(17, 4.4 * panel_rows + ranking_height + 1.0))
    grid = GridSpec(
        panel_rows + 1, columns, figure=fig,
        height_ratios=[4.4] * panel_rows + [ranking_height],
        hspace=0.42, wspace=0.22,
    )
    for index, (tag, runs) in enumerate(groups.items()):
        ax = fig.add_subplot(grid[index // columns, index % columns])
        plot_group(ax, GROUP_TITLES.get(tag, tag), runs, baseline, y_limits)

    # Use the spare panel cell (if any) for notes.
    notes = []
    abandoned = [run for runs in groups.values() for run in runs if run.status == "abandoned"]
    if abandoned:
        notes.append("Skipped (stopped without finishing):")
        notes += [f"  • {run.record.name}  (step {run.last_step}/{run.total_steps})" for run in abandoned]
    notes.append("")
    notes.append(f"Y axis clipped at {y_limits[1]} to show where runs end;")
    notes.append("early, higher-loss parts of the curves are cut off.")
    notes.append("Dashed colored lines are still training.")
    if panel_count % columns:
        ax = fig.add_subplot(grid[panel_rows - 1, columns - 1])
        ax.axis("off")
        ax.text(0, 1, "\n".join(notes), va="top", ha="left", fontsize=8.5, color=TEXT_MUTED, wrap=True)

    # Span only the right two columns: the long run labels sit in the left
    # column instead of pushing the whole figure wider.
    ranking_ax = fig.add_subplot(grid[panel_rows, 1:])
    plot_ranking(ranking_ax, finished_ranked, baseline)

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"{'rank':<5}{'final val':<11}{'vs default':<12}run")
    for rank, (run, label) in enumerate(finished_ranked, start=1):
        delta = "" if baseline is None else f"{run.final_val - baseline.final_val:+.3f}"
        print(f"{rank:<5}{run.final_val:<11.4f}{delta:<12}{GROUP_TITLES.get(run.tag, run.tag)}: {label}")
    running = [run for runs in groups.values() for run in runs if run.status == "running"]
    for run in running:
        print(f"running  {run.last_step}/{run.total_steps} steps, latest val {run.record.metric('val_loss')[-1][1]:.4f}: {run.record.name}")
    for run in abandoned:
        print(f"abandoned at step {run.last_step}/{run.total_steps}: {run.record.name}")
    print(OUT_PATH)


if __name__ == "__main__":
    main()
