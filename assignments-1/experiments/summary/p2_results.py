"""Dump final losses of every p2 (scaling-law reliability) run to a CSV.

The CSV is the durable record of p2: the plots read TensorBoard event files,
but this table keeps the numbers even if checkpoints or event files go away.

    PYTHONPATH=. uv run python -m experiments.summary.p2_results
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from train import TrainConfig

TB_ROOT = Path(TrainConfig().tensorboard_dir)
OUT_PATH = Path(__file__).parent / "results" / "p2_scaling_law.csv"
TOKENS_PER_EPOCH = 614_400_000  # 600k sequences x 1024 tokens (the "tok614M" in run names)
TRAIN_TAIL = 50  # train loss = mean of the last 50 logged points (single steps are noisy)

UNTAGGED = re.compile(r"^model-d(\d+)-lr([0-9.]+)-tok614M(-constant|-dropout0\.2)?$")
SERIES_BY_TAG = {
    "p2-a-extrapolation-v1": None,  # baseline or dropout, decided from the config
    "p2-b1-width-lr-v1": "b1 width-scaled lr",
    "p2-b2-data-scaling-v1": "b2 data scaling",
    "p2-c1-repeated-data-v1": "c1 repeated data",
    "p2-c2-no-qknorm-lr1e-2-v1": "c2 no qk-norm lr 1e-2",
    "p2-c3-bs1024-v1": "c3 bs 1024",
    "p2-c4-lr3e-2-extension-v1": "lr 3e-2",
    "p2-c5-repeated-data-dropout0.2-v1": "c5 repeated data + dropout 0.2",
    "p2-c6-no-qknorm-lr3e-3-v1": "c6 no qk-norm lr 3e-3",
    "p2-c7-qknorm-lr1e-2-v1": "c7 qk-norm lr 1e-2",
    "p2-c8-epochs-dropout-v1": "c8 epochs x dropout",
}
FIELDS = ["series", "depth", "learning_rate", "batch_size", "num_epochs", "dropout", "qk_norm",
          "tokens_trained", "val_loss", "train_loss", "run"]


def series_of(name: str, tags: list[str], config: dict) -> str | None:
    match = UNTAGGED.match(name)
    if match and not tags:
        if match.group(3) == "-constant":
            return "constant"
        if match.group(3) == "-dropout0.2":
            return "dropout 0.2"
        return "lr 3e-2" if float(match.group(2)) == 0.03 else "baseline"
    for tag in tags:
        if tag in SERIES_BY_TAG:
            return SERIES_BY_TAG[tag] or ("dropout 0.2" if config["dropout"] else "baseline")
    return None


def final_losses(run_dir: Path) -> tuple[float, float]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    val = acc.Scalars("val_loss")[-1].value
    train = [event.value for event in acc.Scalars("train_loss")[-TRAIN_TAIL:]]
    return val, sum(train) / len(train)


def collect() -> list[dict]:
    rows = []
    for run_dir in sorted(TB_ROOT.iterdir()):
        meta_path = run_dir / "run_meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        config = meta["config"]
        if config["train_dataset"]["tag"] != "dclm" or meta.get("state") != "finished":
            continue
        series = series_of(run_dir.name, meta.get("tags") or [], config)
        if series is None:
            continue
        val, train = final_losses(run_dir)
        sequences = config.get("num_train_sequences") or 600_000
        rows.append({
            "series": series,
            "depth": config["model_config"]["num_hidden_layers"],
            "learning_rate": config["learning_rate"],
            "batch_size": config["batch_size"],
            "num_epochs": config["num_epochs"],
            "dropout": config["dropout"],
            "qk_norm": config["qk_norm"],
            "tokens_trained": round(sequences * 1024 * config["num_epochs"]),
            "val_loss": round(val, 4),
            "train_loss": round(train, 4),
            "run": run_dir.name,
        })
    return sorted(rows, key=lambda r: (r["series"], r["depth"], r["tokens_trained"]))


def main() -> None:
    rows = collect()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['series']:<24} d{row['depth']:<3} tok {row['tokens_trained'] / 1e6:>6.1f}M  "
              f"val {row['val_loss']:.4f}  train {row['train_loss']:.4f}")
    print(f"\n{len(rows)} runs -> {OUT_PATH}")


if __name__ == "__main__":
    main()
