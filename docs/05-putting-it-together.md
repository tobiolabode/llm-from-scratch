# Part 5: Putting It All Together

Time to wire everything up, train on real data, and prepare for the competition.

## Project Structure

By now you should have:

```
scratchpad/
├── model.py           # GPT architecture (Part 2)
├── train.py           # Tokenization + data loading + training loop (Parts 1 & 3)
└── generate.py        # Text generation (Part 4)
```

The Shakespeare dataset is included in the repo at `data/shakespeare.txt` — no download needed.

### Google Colab

If you're using Colab instead of a local setup:

1. Open a new notebook at [colab.research.google.com](https://colab.research.google.com/)
2. Go to **Runtime → Change runtime type → GPU (T4)**
3. Install dependencies in the first cell:
   ```python
   !pip install -q torch numpy tqdm tiktoken matplotlib
   ```
4. Download Shakespeare:
   ```python
   import urllib.request, os
   os.makedirs("data", exist_ok=True)
   urllib.request.urlretrieve(
       "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
       "data/shakespeare.txt"
   )
   ```
5. Write your model, training loop, and generate code in notebook cells (paste from the docs or write it yourself)
6. Use `"data/shakespeare.txt"` as the data path (not `"../data/shakespeare.txt"`)

A ready-to-run notebook is also included at `colab.ipynb` in the repo.

## Step 1: Train

```bash
cd scratchpad
python train.py
```

The default config trains a 6L/6H/384D model (~10M params) on Shakespeare for 5000 steps with batch_size=64. On an M3 Pro this takes ~45 minutes. You'll see:

- Val loss + generated samples every 100 steps
- Checkpoints every 1000 steps
- Final checkpoint + loss log at the end

## Step 2: Generate

```bash
python generate.py checkpoint_final.pt
```

This loads a checkpoint and generates text from three prompts. You can pass any checkpoint file as an argument.

## Step 3: Experiment

Once the basic pipeline works, try these to build intuition before the competition:

### Model Size vs. Quality

Train three models on the same data and compare output quality:

| Config | Params | n_layer | n_head | n_embd | Expected Loss |
|--------|--------|---------|--------|--------|---------------|
| Tiny | ~0.5M | 2 | 2 | 128 | ~2.0 |
| Small | ~4M | 4 | 4 | 256 | ~1.5 |
| Medium | ~10M | 6 | 6 | 384 | ~1.2 |

Modify the `train()` call in `train.py`:

```python
# tiny — fast, good for testing ideas
model, stoi, itos = train(data_path, n_layer=2, n_head=2, n_embd=128)

# medium — default, good baseline
model, stoi, itos = train(data_path, n_layer=6, n_head=6, n_embd=384)

# large — needs more data to justify
model, stoi, itos = train(data_path, n_layer=12, n_head=12, n_embd=768)
```

### Context Length

Train with `block_size=128` vs `block_size=512`. Longer context lets the model capture full stanzas and rhyme schemes, but uses more memory (reduce batch_size to compensate).

### Learning Rate

Try `3e-4` (conservative), `1e-3` (default), and `3e-3` (aggressive). The right
learning rate depends on your model size and data.

### Our Project Workflow: Configuring and Saving Runs

The trainer accepts settings from the command line. Each run gets its own output
directory, and the loss log and checkpoints record the settings used. The output
directory must be empty so an experiment cannot silently overwrite a previous
run. Use `--train-fraction` to set the proportion of tokens used for training
(the remainder is validation). For example, to try a shorter run with a
different peak learning rate and a 60/40 split:

```bash
uv run python scratchpad/train.py --max-steps 1000 --max-lr 8e-4 --train-fraction 0.6 --output-dir runs/my-experiment
```

All other settings keep their defaults unless you pass additional options. Each
directory contains `loss_log.json`, checkpoints, and `samples.txt`. Plot a run
with `uv run python plot_losses.py runs/my-experiment/loss_log.json`. The trainer
also accepts `--data-path`, `--seed`, `--min-lr`, `--warmup-steps`,
`--eval-interval`, and `--eval-batches`; run it with `--help` to see all options.
For a fair comparison, change one setting at a time and use a different output
directory for every run.

Resume a partial run from one of its checkpoints with `--resume-from`; the run
continues in that checkpoint's directory using the saved settings:

```bash
uv run python scratchpad/train.py --resume-from runs/my-experiment/checkpoint_1000.pt
```

New checkpoints include AdamW state. Resuming from older checkpoints without
that state reloads the model weights but initializes a fresh optimizer.

## Plotting Training Loss

The training loop saves one training loss per step and a validation loss every 100
steps in `loss_log.json`. From the `scratchpad/` directory, create a plot with:

```bash
python ../plot_losses.py loss_log.json
```

This writes `loss_curve.png` in the current directory. You can choose a different
input, output path, or moving-average width:

```bash
python ../plot_losses.py loss_log.json --output experiment-1.png --smooth-window 200
```

### What to Look For

- **Train loss not decreasing**: Learning rate too low, or a bug
- **Train loss keeps decreasing while validation loss rises**: Overfitting — try more data, a smaller model, or stopping near the lowest validation loss
- **Loss spikes**: Reduce learning rate or check gradient clipping
- **Loss plateaus**: Model has learned what it can. More data or bigger model

The training curve is noisy because each point comes from a different batch; the
plot also shows a moving average to make its overall direction easier to compare
with the validation curve. Validation is measured less frequently, so it appears
at its own recorded step numbers.

To compare data splits, pass each run's loss log. Resumed runs use their saved
global step numbers, and a best-validation checkpoint absent from the resumed log
is shown as a separate marker:

```bash
uv run python plot_losses.py \
  runs/data-split-30/loss_log.json \
  runs/data-split-60/loss_log.json \
  runs/data-split-90/loss_log.json \
  --output runs/data-split-comparison.png
```

## Now: The Competition

You've trained a model, you've seen it overfit, you've experimented with configs. Now apply everything you've learned.

### [Part 6 — Competition: Best AI Poet →](06-competition.md)

The goal: find a good poetry dataset, train the best model you can, and submit the best poem your model generates. You can change anything — the data, the model size, the tokenizer, the training strategy. The only rules: you train it from scratch on your laptop, and the poem comes from the model.

## Further Reading

- [Karpathy's microgpt](http://karpathy.github.io/2026/02/12/microgpt/) — A full GPT in 200 lines of pure Python
- [build-nanogpt video lecture](https://github.com/karpathy/build-nanogpt) — 4-hour video building GPT-2 from an empty file
- [nanochat](https://github.com/karpathy/nanochat) — Full ChatGPT clone training pipeline
- [Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) — The original transformer paper
- [GPT-2 paper (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — Language models as unsupervised learners
- [TinyStories paper](https://arxiv.org/abs/2305.07759) — Small models trained on curated data
- [Chinchilla (2022)](https://arxiv.org/abs/2203.15556) — Optimal scaling of data vs. parameters
