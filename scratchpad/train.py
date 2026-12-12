"""Train a small GPT model with character or GPT-2 BPE tokenization.

Glossary
--------
Token
    The smallest unit the model reads. This trainer supports characters or GPT-2
    byte-pair tokens.
stoi / itos
    In character mode, inverse lookup dictionaries map characters to token IDs.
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
    A learned vector representing a token ID. Position enters either through
    an added vector or through rotations of the attention queries and keys.
x / y
    A training example and its targets: y is x shifted one token to the left, so
    the model learns to predict the next token at every position.
"""

from pathlib import Path
import argparse
from datetime import datetime
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bpe_tokenizer import TiktokenBPETokenizer

from model import GPT, GPTConfig, POSITION_ENCODINGS
from generate import generate

def load_data(
    filepath, block_size, batch_size, device, train_fraction=0.9,
    tokenizer_name="character",
):
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")

    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()

    split_index = int(train_fraction * len(text))
    train_text, val_text = text[:split_index], text[split_index:]

    if tokenizer_name == "gpt2":
        tokenizer = TiktokenBPETokenizer()
        train_ids = tokenizer.encode(train_text)
        val_ids = tokenizer.encode(val_text)
        vocab_size = tokenizer.vocab_size
        stoi = itos = None
    elif tokenizer_name == "character":
        tokenizer = None
        chars = sorted(set(text))
        vocab_size = len(chars)
        stoi = {c: i for i, c in enumerate(chars)}
        itos = {i: c for c, i in stoi.items()}
        train_ids = [stoi[c] for c in train_text]
        val_ids = [stoi[c] for c in val_text]
    else:
        raise ValueError(f"Unknown tokenizer: {tokenizer_name}")

    train_tokens = torch.tensor(train_ids, dtype=torch.long, device=device)
    val_tokens = torch.tensor(val_ids, dtype=torch.long, device=device)
    print(
        f"Loaded {len(train_tokens) + len(val_tokens)} tokens from {filepath}. "
        f"Vocab size: {vocab_size}"
    )

    def get_batch(split_tokens):
        # Pick batch_size starting positions; each position selects one sequence.
        ix = torch.randint(0, len(split_tokens) - block_size - 1, (batch_size,))
        # x has shape (batch_size, block_size); y contains each x sequence's next tokens.
        x = torch.stack([split_tokens[i:i+block_size] for i in ix]).to(device)
        y = torch.stack([split_tokens[i+1:i+block_size+1] for i in ix]).to(device)
        return x, y

    min_split_size = block_size + 2
    if len(train_tokens) < min_split_size or len(val_tokens) < min_split_size:
        raise ValueError(
            f"Both data splits must contain at least {min_split_size} tokens "
            f"for block_size={block_size}; got {len(train_tokens)} training and "
            f"{len(val_tokens)} validation tokens."
        )

    get_train = lambda: get_batch(train_tokens)
    def get_val(*, full_split=False):
        if full_split:
            return val_tokens
        return get_batch(val_tokens)

    token_stats = {
        "train_characters": len(train_text),
        "train_tokens": len(train_tokens),
        "val_characters": len(val_text),
        "val_tokens": len(val_tokens),
    }
    return get_train, get_val, vocab_size, stoi, itos, tokenizer, token_stats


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


def batch_loss(model, x, y, micro_batch_size, backward=False):
    total_loss = 0.0
    batch_size = len(x)
    for start in range(0, batch_size, micro_batch_size):
        end = min(start + micro_batch_size, batch_size)
        _, loss = model(x[start:end], y[start:end])
        weight = (end - start) / batch_size
        if backward:
            (loss * weight).backward()
        total_loss += loss.item() * weight
    return total_loss


@torch.no_grad()
def validation_loss(model, ids):
    """Score every next token once, resetting context at each block boundary."""
    width = model.config.block_size
    total = 0.0
    for start in range(0, len(ids) - 1, width):
        window = ids[start:start + width + 1].unsqueeze(0)
        _, loss = model(window[:, :-1], window[:, 1:])
        total += loss.item() * (window.size(1) - 1)
    return total / (len(ids) - 1)


# ### Optimizer with weight decay
# optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)


##### TRAINING LOOP #####
import json
from tqdm import tqdm

def train(data_path, max_steps=5000, batch_size=64,
          n_layer=6, n_head=6, n_embd=384, block_size=256, seed=42,
          max_lr=1e-3, min_lr=1e-4, warmup_steps=100,
          eval_interval=100, eval_batches=20, output_dir=None,
          train_fraction=0.9, resume_from=None, tokenizer_name="character",
          position_encoding="learned", full_validation=False):
    resume_checkpoint = None
    resume_path = None
    saved_micro_batch_size = None
    if resume_from is not None:
        resume_path = Path(resume_from).expanduser().resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resume_checkpoint = torch.load(
            resume_path, map_location="cpu", weights_only=False
        )
        saved_config = resume_checkpoint["config"]
        saved_training = resume_checkpoint["training"]
        n_layer = saved_config.n_layer
        n_head = saved_config.n_head
        n_embd = saved_config.n_embd
        block_size = saved_config.block_size
        position_encoding = saved_config.position_encoding
        max_steps = saved_training["max_steps"]
        batch_size = saved_training["batch_size"]
        seed = saved_training["seed"]
        train_fraction = saved_training["train_fraction"]
        max_lr = saved_training["learning_rate"]["max_lr"]
        min_lr = saved_training["learning_rate"]["min_lr"]
        warmup_steps = saved_training["learning_rate"]["warmup_steps"]
        eval_interval = saved_training["evaluation"]["interval"]
        eval_batches = saved_training["evaluation"]["batches"]
        full_validation = saved_training["evaluation"].get("full_validation", False)
        tokenizer_name = saved_training.get("tokenizer", "character")
        saved_micro_batch_size = saved_training.get("micro_batch_size")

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

    if output_dir:
        run_dir = Path(output_dir).expanduser().resolve()
    elif resume_path is not None:
        run_dir = resume_path.parent
    else:
        run_dir = Path.cwd()
    if resume_path is not None and run_dir != resume_path.parent:
        raise ValueError("Resuming requires output_dir to match the checkpoint directory.")
    if output_dir or resume_path is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        if resume_path is None and any(run_dir.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {run_dir}")

    torch.manual_seed(seed)
    print(f"using seed: {seed}")
    data_path = Path(data_path).expanduser().resolve()
    device = get_device()
    print(f"Using device: {device}")

    (
        get_train_batch, get_val_batch, vocab_size, stoi, itos, tokenizer,
        token_stats,
    ) = load_data(
        data_path, block_size, batch_size, device,
        train_fraction=train_fraction, tokenizer_name=tokenizer_name,
    )

    micro_batch_size = saved_micro_batch_size or (
        min(batch_size, 4) if tokenizer_name == "gpt2" else batch_size
    )
    print(
        f"Tokenizer: {tokenizer_name}; effective batch size: {batch_size}; "
        f"micro-batch size: {micro_batch_size}"
    )

    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        # Transformer architecture: depth, parallel attention heads, and vector width.
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        position_encoding=position_encoding,
    )

    model = GPT(config).to(device)
    print(f"Position encoding: {position_encoding}")
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state_dict"])
    print(f"Model: {n_layer} layers, {n_head} heads, {n_embd} embedding size, {vocab_size} vocab size")

    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=0.01)
    if resume_checkpoint is not None:
        if "optimizer_state_dict" in resume_checkpoint:
            optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        else:
            print("Checkpoint has no optimizer state; AdamW state will restart.")
        start_step = resume_checkpoint["step"] + 1
        print(f"Resuming from step {resume_checkpoint['step']}.")
    else:
        start_step = 0

    training_settings = {
        "max_steps": max_steps,
        "batch_size": batch_size,
        "micro_batch_size": micro_batch_size,
        "seed": seed,
        "train_fraction": train_fraction,
        "tokenizer": tokenizer_name,
        "learning_rate": {
            "max_lr": max_lr,
            "min_lr": min_lr,
            "warmup_steps": warmup_steps,
            "schedule": "linear warmup then cosine decay",
        },
        "evaluation": {
            "interval": eval_interval,
            "batches": eval_batches,
            "full_validation": full_validation,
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
            "position_encoding": position_encoding,
        },
    }
    loss_log = {
        "run": {
            "dataset_path": str(data_path),
            "tokenizer_statistics": {
                **token_stats,
                "train_tokens_per_character": (
                    token_stats["train_tokens"] / token_stats["train_characters"]
                ),
                "val_tokens_per_character": (
                    token_stats["val_tokens"] / token_stats["val_characters"]
                ),
            },
            **training_settings,
            **(
                {"resumed_from_step": resume_checkpoint["step"]}
                if resume_checkpoint is not None else {}
            ),
        },
        "steps": [],
        "train": [],
        "val": [],
    }
    if full_validation:
        validation_ids = get_val_batch(full_split=True)
        loss_log["full_val"] = []
    best_val_loss = float('inf')
    best_val_step = None
    if resume_checkpoint is not None:
        best_checkpoint_path = run_dir / "checkpoint_best.pt"
        if best_checkpoint_path.is_file():
            best_checkpoint = torch.load(
                best_checkpoint_path, map_location="cpu", weights_only=False
            )
            best_val_loss = best_checkpoint["val_loss"]
            best_val_step = best_checkpoint["step"]


    checkpoint_interval = eval_interval if resume_checkpoint is not None else 1000
    pbar = tqdm(range(start_step, max_steps), desc="Training")
    for step in pbar:
        # ----- validation loss -----
        if step % eval_interval == 0:
            model.eval()
            with torch.no_grad():
                val_losses = []
                for _ in range(eval_batches):
                    x, y = get_val_batch()
                    val_losses.append(
                        batch_loss(model, x, y, micro_batch_size)
                    )
            val_loss = sum(val_losses) / len(val_losses)
            tqdm.write(f"Step {step:5d}: Validation loss: {val_loss:.4f}")

            loss_log["steps"].append(step)
            loss_log["val"].append(val_loss)
            if full_validation:
                full_loss = validation_loss(model, validation_ids)
                loss_log["full_val"].append(full_loss)
                tqdm.write(f"Step {step:5d}: Full validation loss: {full_loss:.5f}")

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
                    "tokenizer": (
                        {"type": "tiktoken", "encoding_name": "gpt2"}
                        if tokenizer is not None else {"type": "character"}
                    ),
                    "training": training_settings,
                    "optimizer_state_dict": optimizer.state_dict(),
                }, run_dir / "checkpoint_best.pt")
                tqdm.write(f"Saved best checkpoint (val loss: {val_loss:.4f})")

            model.train()

        # ----- update learning rate -----
        lr = get_lr(step, warmup_steps, max_steps, max_lr, min_lr)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # ----- training step -----
        x, y = get_train_batch()
        optimizer.zero_grad()
        loss = batch_loss(
            model, x, y, micro_batch_size, backward=True
        )
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        pbar.set_postfix(loss=f"{loss:.4f}", lr=f"{lr:.2e}")

        # ----- log training loss -----
        loss_log.setdefault("train", []).append(loss)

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
                tokenizer=tokenizer,
            )
            tqdm.write(f"\n--- Step {step} sample ---\n{sample}\n---\n")
            with (run_dir / "samples.txt").open("a", encoding="utf-8") as sample_file:
                sample_file.write(f"--- Step {step} ---\n{sample}\n\n")
            model.train()

        # ----- save checkpoint -----
        if step > 0 and step % checkpoint_interval == 0:
            torch.save({
                "step": step,
                "model_state_dict": model.state_dict(),
                "config": config,
                "stoi": stoi,
                "itos": itos,
                "tokenizer": (
                    {"type": "tiktoken", "encoding_name": "gpt2"}
                    if tokenizer is not None else {"type": "character"}
                ),
                "training": training_settings,
                "optimizer_state_dict": optimizer.state_dict(),
            }, run_dir / f"checkpoint_{step}.pt")

    # --- save final checkpoint and loss log ---
    torch.save({
        "step": max_steps,
        "model_state_dict": model.state_dict(),
        "config": config,
        "stoi": stoi,
        "itos": itos,
        "tokenizer": (
            {"type": "tiktoken", "encoding_name": "gpt2"}
            if tokenizer is not None else {"type": "character"}
        ),
        "training": training_settings,
        "optimizer_state_dict": optimizer.state_dict(),
    }, run_dir / "checkpoint_final.pt")

    loss_log["summary"] = {
        "completed_steps": max_steps,
        "best_val_loss": best_val_loss if best_val_step is not None else None,
        "best_val_step": best_val_step,
        "final_train_loss": loss_log["train"][-1] if loss_log["train"] else None,
        "best_val_loss_per_character": (
            best_val_loss * token_stats["val_tokens"] / token_stats["val_characters"]
            if best_val_step is not None else None
        ),
        "final_train_loss_per_character": (
            loss_log["train"][-1]
            * token_stats["train_tokens"] / token_stats["train_characters"]
            if loss_log["train"] else None
        ),
    }

    if full_validation:
        model.eval()
        loss_log["summary"]["final_full_val_loss"] = validation_loss(model, validation_ids)
        model.train()

    with (run_dir / "loss_log.json").open("w", encoding="utf-8") as f:
        json.dump(loss_log, f, indent=2)

    return model, stoi, itos


def main():
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Train a small GPT with character or GPT-2 BPE tokens."
    )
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
        "--position-encoding", choices=POSITION_ENCODINGS, default="learned",
        help="How the model encodes token order (default: learned).",
    )
    parser.add_argument(
        "--tokenizer",
        choices=("character", "gpt2"),
        default="character",
        help="Tokenization method (default: character).",
    )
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
        "--full-validation", action="store_true",
        help="Also score the entire validation split at each evaluation and at the end.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Dedicated, empty directory for this run's checkpoints, log, and samples.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="Resume a run from a checkpoint, using its saved training and model settings.",
    )
    args = parser.parse_args()

    if args.output_dir is None and args.resume_from is not None:
        args.output_dir = args.resume_from.expanduser().resolve().parent
    elif args.output_dir is None:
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
            tokenizer_name=args.tokenizer,
            position_encoding=args.position_encoding,
            max_lr=args.max_lr,
            min_lr=args.min_lr,
            warmup_steps=args.warmup_steps,
            eval_interval=args.eval_interval,
            eval_batches=args.eval_batches,
            full_validation=args.full_validation,
            output_dir=args.output_dir,
            resume_from=args.resume_from,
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
