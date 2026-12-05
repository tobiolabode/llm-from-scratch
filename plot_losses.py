"""Plot the training and validation losses recorded by scratchpad/train.py."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def load_losses(path: Path) -> tuple[list[float], list[float], list[float]]:
    """Return validation steps, per-step training losses, and validation losses."""
    with path.open(encoding="utf-8") as file:
        log = json.load(file)

    if not isinstance(log, dict):
        raise ValueError("The loss log must contain a JSON object.")

    steps = log.get("steps")
    train_losses = log.get("train")
    val_losses = log.get("val")
    if (
        not isinstance(steps, list)
        or not isinstance(train_losses, list)
        or not isinstance(val_losses, list)
    ):
        raise ValueError("The loss log must contain list fields named 'steps', 'train', and 'val'.")
    if not steps or not train_losses or len(steps) != len(val_losses):
        raise ValueError("'steps' and 'val' must have matching entries, and all loss lists must be non-empty.")

    for name, values in (("steps", steps), ("train", train_losses), ("val", val_losses)):
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in values
        ):
            raise ValueError(f"Every entry in '{name}' must be a finite number.")

    return [float(step) for step in steps], [float(loss) for loss in train_losses], [
        float(loss) for loss in val_losses
    ]


def plot_losses(log_path: Path, output_path: Path, smooth_window: int) -> None:
    if smooth_window < 1:
        raise ValueError("The smoothing window must be at least 1.")

    val_steps, train_losses, val_losses = load_losses(log_path)
    train_steps = np.arange(len(train_losses))
    window = min(smooth_window, len(train_losses))
    moving_average = np.convolve(
        train_losses, np.ones(window) / window, mode="valid"
    )
    average_steps = np.arange(window - 1, len(train_losses))

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(
        train_steps,
        train_losses,
        alpha=0.25,
        linewidth=0.8,
        label="Training loss (per step)",
    )
    axis.plot(
        average_steps,
        moving_average,
        linewidth=2,
        label=f"Training loss ({window}-step moving average)",
    )
    axis.plot(
        val_steps,
        val_losses,
        marker="o",
        markersize=3,
        linewidth=1.5,
        label="Validation loss",
    )
    axis.set(title=f"Training and validation loss: {log_path.name}", xlabel="Step", ylabel="Loss")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot training and validation loss from a loss_log.json file."
    )
    parser.add_argument("log", nargs="?", type=Path, default=Path("loss_log.json"))
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("loss_curve.png")
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=100,
        help="Training-loss moving-average width in steps (default: 100).",
    )
    args = parser.parse_args()

    try:
        plot_losses(args.log, args.output, args.smooth_window)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    print(f"Saved loss plot to {args.output}")


if __name__ == "__main__":
    main()
