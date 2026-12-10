"""Train a small character-level GPT model.

Glossary
--------
Token
    The smallest unit the model reads. This project uses one character per token.
stoi / itos
    "String to integer" maps each character to its token ID; "integer to string"
    maps token IDs back to characters. They are inverse lookup dictionaries.
vocab_size
    Number of distinct characters (and therefore possible token IDs).
block_size
    Maximum number of context tokens presented to the model at once.
batch_size
    Number of token sequences processed together in one training step.
n_embd
    Size of each token's learned embedding vector and the model's hidden vectors.
n_head
    Number of attention heads used in each transformer block.
n_layer
    Number of transformer blocks stacked in the model.
Embedding
    A learned vector representing a token ID. The model adds a position embedding
    to each token embedding so it can also use the token's position in the sequence.
x / y
    A training example and its targets: y is x shifted one token to the left, so
    the model learns to predict the next character at every position.
"""

from pathlib import Path
import argparse
from datetime import datetime

import torch
from model import GPT, GPTConfig
from generate import generate

def load_data(filepath, block_size, batch_size, device, train_fraction=0.9):
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")

    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()

    # Build a character-level vocabulary and the two directions of its lookup.
    chars = sorted(set(text))
    vocab_size = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}

    # Turn each character into its integer token ID for model input.
    tokens = torch.tensor([stoi[c] for c in text], dtype=torch.long, device=device)
    print(f"Loaded {len(tokens)} tokens from {filepath}. Vocab size: {vocab_size}")

    def get_batch(split_tokens):
        # Pick batch_size starting positions; each position selects one sequence.
        ix = torch.randint(0, len(split_tokens) - block_size - 1, (batch_size,))
        # x has shape (batch_size, block_size); y contains each x sequence's next tokens.
        x = torch.stack([split_tokens[i:i+block_size] for i in ix]).to(device)
        y = torch.stack([split_tokens[i+1:i+block_size+1] for i in ix]).to(device)
        return x, y

    n = int(train_fraction * len(tokens))
    min_split_size = block_size + 2
    if n < min_split_size or len(tokens) - n < min_split_size:
        raise ValueError(
            f"Both data splits must contain at least {min_split_size} tokens "
            f"for block_size={block_size}; got {n} training and "
            f"{len(tokens) - n} validation tokens."
        )

    get_train = lambda: get_batch(tokens[:n])
    get_val = lambda: get_batch(tokens[n:])
    return get_train, get_val, vocab_size, stoi, itos


#### ### DEVICE SELECTION #####

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")     # Apple Silicon GPU
    elif torch.cuda.is_available():
        return torch.device("cuda")    # NVIDIA GPU
    return torch.device("cpu")



#### ### LEARNING RATE SCHEDULER #####
import math

def get_lr(step, warmup_steps, max_steps, max_lr, min_lr):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


# ### Optimizer with weight decay
# optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)


##### TRAINING LOOP #####
import json
from tqdm import tqdm

def train(data_path, max_steps=5000, batch_size=64,
          n_layer=6, n_head=6, n_embd=384, block_size=256, seed=42,
          max_lr=1e-3, min_lr=1e-4, warmup_steps=100,
          eval_interval=100, eval_batches=20, output_dir=None,
          train_fraction=0.9):
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1.")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")
    if max_lr <= 0 or min_lr <= 0 or min_lr > max_lr:
        raise ValueError("Learning rates must be positive, with min_lr <= max_lr.")
    if warmup_steps < 0:
        raise ValueError("warmup_steps cannot be negative.")
    if eval_interval < 1 or eval_batches < 1:
        raise ValueError("eval_interval and eval_batches must be at least 1.")

    run_dir = Path(output_dir).expanduser().resolve() if output_dir else Path.cwd()
    if output_dir:
        run_dir.mkdir(parents=True, exist_ok=True)
        if any(run_dir.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {run_dir}")

    torch.manual_seed(seed)
    print(f"using seed: {seed}")
    data_path = Path(data_path).expanduser().resolve()
    device = get_device()
    print(f"Using device: {device}")

    get_train_batch, get_val_batch, vocab_size, stoi, itos = load_data(
        data_path, block_size, batch_size, device, train_fraction=train_fraction
    )


    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        # Transformer architecture: depth, parallel attention heads, and vector width.
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
    )

    model = GPT(config).to(device)
    print(f"Model: {n_layer} layers, {n_head} heads, {n_embd} embedding size, {vocab_size} vocab size")

    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=0.01)

    training_settings = {
        "max_steps": max_steps,
        "batch_size": batch_size,
        "seed": seed,
        "train_fraction": train_fraction,
        "learning_rate": {
            "max_lr": max_lr,
            "min_lr": min_lr,
            "warmup_steps": warmup_steps,
            "schedule": "linear warmup then cosine decay",
        },
        "evaluation": {
            "interval": eval_interval,
            "batches": eval_batches,
        },
        "sample": {
            "prompt": "To be or not to be",
            "max_new_tokens": 100,
            "temperature": 0.8,
            "top_k": 40,
            "interval": eval_interval,
        },
        "model": {
            "n_layer": n_layer,
            "n_head": n_head,
            "n_embd": n_embd,
            "block_size": block_size,
            "vocab_size": vocab_size,
        },
    }
    loss_log = {
        "run": {
            "dataset_path": str(data_path),
            **training_settings,
        },
        "steps": [],
        "train": [],
        "val": [],
    }
    best_val_loss = float('inf')
    best_val_step = None


    pbar = tqdm(range(max_steps), desc="Training")
    for step in pbar:
        # ----- validation loss -----
        if step % eval_interval == 0:
            model.eval()
            with torch.no_grad():
                val_losses = []
                for _ in range(eval_batches):
                    x, y = get_val_batch()
                    _, loss = model(x, y)
                    val_losses.append(loss.item())
            val_loss = sum(val_losses) / len(val_losses)
            tqdm.write(f"Step {step:5d}: Validation loss: {val_loss:.4f}")

            loss_log["steps"].append(step)
            loss_log["val"].append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_step = step
                torch.save({
                    "step": step,
                    "val_loss": val_loss,
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "stoi": stoi,
                    "itos": itos,
                    "training": training_settings,
                }, run_dir / "checkpoint_best.pt")
                tqdm.write(f"Saved best checkpoint (val loss: {val_loss:.4f})")

            model.train()

        # ----- update learning rate -----
        lr = get_lr(step, warmup_steps, max_steps, max_lr, min_lr)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # ----- training step -----
        x, y = get_train_batch()
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")

        # ----- log training loss -----
        loss_log.setdefault("train", []).append(loss.item())

        # ----- generate sample -----
        if step > 0 and step % eval_interval == 0:
            model.eval()
            sample = generate(
                model,
                training_settings["sample"]["prompt"],
                stoi,
                itos,
                max_new_tokens=training_settings["sample"]["max_new_tokens"],
                temperature=training_settings["sample"]["temperature"],
                top_k=training_settings["sample"]["top_k"],
            )
            tqdm.write(f"\n--- Step {step} sample ---\n{sample}\n---\n")
            with (run_dir / "samples.txt").open("a", encoding="utf-8") as sample_file:
                sample_file.write(f"--- Step {step} ---\n{sample}\n\n")
            model.train()

        # ----- save checkpoint -----
        if step > 0 and step % 1000 == 0:
            torch.save({
                "step": step,
                "model_state_dict": model.state_dict(),
                "config": config,
                "stoi": stoi,
                "itos": itos,
                "training": training_settings,
            }, run_dir / f"checkpoint_{step}.pt")

    # --- save final checkpoint and loss log ---
    torch.save({
        "step": max_steps,
        "model_state_dict": model.state_dict(),
        "config": config,
        "stoi": stoi,
        "itos": itos,
        "training": training_settings,
    }, run_dir / "checkpoint_final.pt")

    loss_log["summary"] = {
        "completed_steps": max_steps,
        "best_val_loss": best_val_loss if best_val_step is not None else None,
        "best_val_step": best_val_step,
        "final_train_loss": loss_log["train"][-1] if loss_log["train"] else None,
    }

    with (run_dir / "loss_log.json").open("w", encoding="utf-8") as f:
        json.dump(loss_log, f, indent=2)

    return model, stoi, itos


def main():
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train a small character-level GPT.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=project_root / "data" / "shakespeare.txt",
        help="Training text file (default: the included Shakespeare dataset).",
    )
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=6)
    parser.add_argument("--n-embd", type=int, default=384)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.9,
        help="Fraction of tokens used for training; the remainder is validation (default: 0.9).",
    )
    parser.add_argument("--max-lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Dedicated, empty directory for this run's checkpoints, log, and samples.",
    )
    args = parser.parse_args()

    if args.output_dir is None:
        run_name = datetime.now().strftime("run-%Y%m%d-%H%M%S-%f")
        args.output_dir = Path("runs") / run_name
    try:
        train(
            args.data_path,
            max_steps=args.max_steps,
            batch_size=args.batch_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            block_size=args.block_size,
            seed=args.seed,
            train_fraction=args.train_fraction,
            max_lr=args.max_lr,
            min_lr=args.min_lr,
            warmup_steps=args.warmup_steps,
            eval_interval=args.eval_interval,
            eval_batches=args.eval_batches,
            output_dir=args.output_dir,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Run artifacts saved to {args.output_dir}")


if __name__ == "__main__":
    main()


# if __name__ == "__main__":
#     import sys
#     data_path = sys.argv[1] if len(sys.argv) > 1 else "../data/shakespeare.txt"
#     train(data_path)
