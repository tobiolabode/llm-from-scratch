import json
from pathlib import Path
import shutil
import sys
import textwrap

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bpe_tokenizer import TiktokenBPETokenizer

from model import GPT


def wrap_text(text, width):
    return "\n".join(
        textwrap.fill(line, width=width) if line else ""
        for line in text.splitlines()
    )


@torch.no_grad()
def generate(
    model, prompt, stoi, itos, max_new_tokens=200, temperature=0.8,
    top_k=40, tokenizer=None,
):
    device = next(model.parameters()).device
    if tokenizer is None:
        tokens = [stoi[c] for c in prompt if c in stoi]
    else:
        tokens = tokenizer.encode(prompt)
    idx = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)

    model.eval()  # Set the model to evaluation mode
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.block_size:]  # Get the last block_size tokens
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature  # Focus on the last token's logits and apply temperature

        if top_k > 0:
            values, _ = torch.topk(logits, top_k)  # Get the top_k logits
            logits[logits < values[:, -1:]] = float("-inf")

        probs = torch.softmax(logits, dim=-1)  # Convert logits to probabilities
        next_token = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_token), dim=1)  # Append the new token to the sequence

    token_ids = idx[0].tolist()
    if tokenizer is not None:
        return tokenizer.decode(token_ids)
    return "".join(itos[i] for i in token_ids)




if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate text from a trained GPT checkpoint")
    parser.add_argument("checkpoint", help="Path to checkpoint file (e.g. checkpoint_final.pt)")
    parser.add_argument("--prompt", default="To be or not", help="Starting text for generation")
    parser.add_argument("--max_new_tokens", type=int, default=200, help="Number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (lower = more deterministic)")
    parser.add_argument("--top_k", type=int, default=40, help="Only sample from top-k most likely tokens")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--output", type=Path, help="Optional JSON file for the generation settings and output")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    stoi = checkpoint["stoi"]
    itos = checkpoint["itos"]
    tokenizer_config = checkpoint.get("tokenizer", {"type": "character"})
    if tokenizer_config["type"] == "tiktoken":
        tokenizer = TiktokenBPETokenizer(tokenizer_config["encoding_name"])
    elif tokenizer_config["type"] == "character":
        tokenizer = None
    else:
        raise ValueError(f"Unknown checkpoint tokenizer: {tokenizer_config['type']}")

    model = GPT(config)
    model.load_state_dict(checkpoint["model_state_dict"])

    output = generate(model, args.prompt, stoi, itos,
                      max_new_tokens=args.max_new_tokens,
                      temperature=args.temperature,
                      top_k=args.top_k,
                      tokenizer=tokenizer)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pretty_output_path = args.output.with_name(f"{args.output.stem}.pretty.txt")
        if args.output.exists() or pretty_output_path.exists():
            raise FileExistsError(
                f"JSON or pretty-text output already exists for {args.output}"
            )

        record = {
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "position_encoding": config.position_encoding,
            "prompt": args.prompt,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "seed": args.seed,
            "output": output,
        }
        with args.output.open("x", encoding="utf-8") as record_file:
            json.dump(record, record_file, indent=2, ensure_ascii=False)
            record_file.write("\n")

        with pretty_output_path.open("x", encoding="utf-8") as text_file:
            settings = (
                ("Checkpoint", record["checkpoint"]),
                ("Prompt", repr(record["prompt"])),
                ("Max new tokens", record["max_new_tokens"]),
                ("Temperature", record["temperature"]),
                ("Top-k", record["top_k"]),
                ("Seed", record["seed"]),
            )
            for name, value in settings:
                wrapped_setting = textwrap.fill(
                    f"{name}: {value}",
                    width=72,
                    subsequent_indent="  ",
                )
                text_file.write(f"{wrapped_setting}\n")
            text_file.write("\n")
            text_file.write("Generated text:\n")
            text_file.write(wrap_text(output, width=72))
            text_file.write("\n")

    terminal_width = max(20, shutil.get_terminal_size((80, 24)).columns)
    print(wrap_text(output, width=terminal_width))
    
