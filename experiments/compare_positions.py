"""Rescore the Dickinson GPT-2 BPE runs on every validation target and plot the curves."""

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scratchpad"))
from generate import generate
from model import GPT, POSITION_ENCODINGS
from train import validation_loss
from bpe_tokenizer import TiktokenBPETokenizer


def validation_curve(log):
    if "full_val" in log:
        steps = [*log["steps"], log["run"]["max_steps"]]
        losses = [*log["full_val"], log["summary"]["final_full_val_loss"]]
        return steps, losses
    return log["steps"], log["val"]


def score_run(directory, ids, tokenizer, log):
    run = log["run"]
    mode = run["model"]["position_encoding"]
    row = {"encoding": mode, "seed": run["seed"]}
    periodic = [str(step) for step in range(1000, run["max_steps"], 1000)]
    for name in ("best", *periodic, "final"):
        path = directory / f"checkpoint_{name}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        assert checkpoint["training"]["seed"] == run["seed"]
        assert checkpoint["training"]["max_steps"] == run["max_steps"]
        assert checkpoint["config"].position_encoding == mode
        assert checkpoint["tokenizer"]["encoding_name"] == "gpt2"
        # Match generate.py, which seeds before constructing the model.
        torch.manual_seed(123)
        model = GPT(checkpoint["config"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        row[f"val_{name}"] = validation_loss(model, ids)
        if name == "best":
            row["best_step"] = checkpoint["step"]
            row["sampled_best"] = checkpoint["val_loss"]
            row["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if name in ("best", "final"):
            sample = generate(model, "Hope is", None, None, tokenizer=tokenizer,
                              max_new_tokens=100, temperature=0.8, top_k=40)
            (directory / f"sample-{name}.txt").write_text(sample, encoding="utf-8")
    row["last_50_train"] = np.mean(log["train"][-50:])
    if "full_val" in log:
        steps, losses = validation_curve(log)
        full = dict(zip(steps, losses, strict=True))
        # Cross-check the GPU measurements against the saved models on CPU.
        np.testing.assert_allclose(
            [row["val_best"], row["val_final"]],
            [full[row["best_step"]], full[run["max_steps"]]], atol=1e-4,
        )
        row["min_full_step"] = min(full, key=full.get)
        row["min_full_loss"] = min(losses)
        if 1500 in full and run["max_steps"] > 1500:
            row["val_1500"] = full[1500]
            row["train_1451_1500"] = np.mean(log["train"][1450:1500])
    return row


def plot_curves(logs, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for mode, color, label in zip(POSITION_ENCODINGS, ("#3155a5", "#b45309", "#007865"),
                                  ("Learned", "Sinusoidal", "RoPE")):
        runs = logs[mode]
        train = np.array([log["train"] for log in runs])
        train = train.reshape(len(runs), -1, 50).mean(axis=2)
        steps, _ = validation_curve(runs[0])
        val = np.array([validation_curve(log)[1] for log in runs])
        for ax, x, y in ((axes[0], np.arange(1, train.shape[1] + 1) * 50, train),
                         (axes[1], steps[2:], val[:, 2:])):
            ax.plot(x, y.mean(axis=0), color=color, label=label, linewidth=2)
            ax.fill_between(x, y.min(axis=0), y.max(axis=0), color=color, alpha=0.15)
    validation = "all held-out tokens" if "full_val" in runs[0] else "sampled batches"
    for ax, title in zip(axes, ("Training · 50-step means", f"Validation · {validation} from step 100")):
        if len(runs[0]["train"]) > 1500:
            ax.axvline(1500, linestyle="--", linewidth=1, color="#777777")
        ax.set(title=title, xlabel="Training step")
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Loss (nats per BPE token, lower is better)")
    axes[1].legend(frameon=False)
    fig.suptitle("Dickinson poetry · mean and range across three seeds", fontsize=14)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Parent directory of the nine local runs")
    root = parser.parse_args().directory
    torch.set_num_threads(2)
    text = (ROOT / "data/poetry.txt").read_text(encoding="utf-8")
    tokenizer = TiktokenBPETokenizer()
    ids = torch.tensor(tokenizer.encode(text[139298:]))
    assert len(ids) == 4634
    logs = {mode: [] for mode in POSITION_ENCODINGS}
    rows = []
    baseline = None
    for mode in POSITION_ENCODINGS:
        for seed in (42, 43, 44):
            directory = root / f"{mode}-{seed}"
            log = json.loads((directory / "loss_log.json").read_text())
            run = log["run"]
            assert run["seed"] == seed and run["model"]["position_encoding"] == mode
            assert run["tokenizer"] == "gpt2" and len(log["train"]) == run["max_steps"]
            assert int(len(text) * run["train_fraction"]) == 139298
            settings = {**run, "seed": None, "model": {**run["model"], "position_encoding": None}}
            if baseline is None:
                baseline = settings
            if settings != baseline:
                raise ValueError(f"Training settings differ in {directory}")
            logs[mode].append(log)
            rows.append(score_run(directory, ids, tokenizer, log))
        scores = [row["val_final"] for row in rows if row["encoding"] == mode]
        print(f"{mode} mean final validation loss = {np.mean(scores):.4f}")
    with (root / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot_curves(logs, root / "curves.png")


if __name__ == "__main__":
    main()
