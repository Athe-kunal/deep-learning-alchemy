"""Add the all-layers chart layout to TensorBoard (Custom Scalars tab).

Per-layer RMS metrics are logged one tag per layer, so the Scalars tab shows
each layer in its own chart. This writes a Custom Scalars layout that overlays
all layers of each sublayer (e.g. mlp.down_proj, layers 0-7) in one chart, for
activations, gradients and parameters. It only adds a small layout file under
the TensorBoard root, so it works for finished runs without touching their
event files. New runs write it automatically (TensorBoardWriter.start).

    PYTHONPATH=. uv run python -m experiments.summary.tensorboard_layer_layout
    uv run tensorboard --logdir <tensorboard_dir>   # then open "Custom Scalars"
"""

import argparse

from train import TrainConfig
from writers import write_layer_layout


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir", default=TrainConfig().tensorboard_dir)
    parser.add_argument("--force", action="store_true", help="rewrite the layout if it exists")
    args = parser.parse_args()
    path = write_layer_layout(args.logdir, force=args.force)
    print(f"Layout written to {path}")


if __name__ == "__main__":
    main()
