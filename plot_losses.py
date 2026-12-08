"""Plot the training and validation losses recorded by scratchpad/train.py."""

# Compare several runs:
# python plot_losses.py runs/lr-1e-3/loss_log.json runs/lr-3e-3/loss_log.json runs/lr-3e-4/loss_log.json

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


def plot_losses(log_paths: list[Path], output_path: Path, smooth_window: int) -> None:
    if smooth_window < 1:
        raise ValueError("The smoothing window must be at least 1.")

    logs = [(path, *load_losses(path)) for path in log_paths]

    if len(logs) == 1:
        log_path, val_steps, train_losses, val_losses = logs[0]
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
        axis.set(
            title=f"Training and validation loss: {log_path.name}",
            xlabel="Step",
            ylabel="Loss",
        )
        axis.grid(alpha=0.25)
        axis.legend()
    else:
        figure, (train_axis, val_axis) = plt.subplots(
            2, 1, figsize=(11, 8), sharex=True
        )
        for log_path, val_steps, train_losses, val_losses in logs:
            label = (
                log_path.parent.name
                if log_path.name == "loss_log.json"
                else log_path.stem
            )
            window = min(smooth_window, len(train_losses))
            moving_average = np.convolve(
                train_losses, np.ones(window) / window, mode="valid"
            )
            average_steps = np.arange(window - 1, len(train_losses))
            train_axis.plot(average_steps, moving_average, label=label)
            val_axis.plot(
                val_steps, val_losses, marker="o", markersize=3, label=label
            )

        train_axis.set(
            title=f"Training loss ({smooth_window}-step moving average)",
            ylabel="Loss",
        )
        val_axis.set(title="Validation loss", xlabel="Step", ylabel="Loss")
        for axis in (train_axis, val_axis):
            axis.grid(alpha=0.25)
            axis.legend()
        figure.suptitle("Loss comparison across runs")

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot training and validation loss from one or more loss logs."
    )
    parser.add_argument(
        "logs",
        nargs="*",
        type=Path,
        help="Loss log JSON files (default: loss_log.json).",
    )
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=100,
        help="Training-loss moving-average width in steps (default: 100).",
    )
    args = parser.parse_args()
    logs = args.logs or [Path("loss_log.json")]
    output = args.output or Path(
        "loss_comparison.png" if len(logs) > 1 else "loss_curve.png"
    )

    try:
        plot_losses(logs, output, args.smooth_window)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    print(f"Saved loss plot to {output}")


if __name__ == "__main__":
    main()
