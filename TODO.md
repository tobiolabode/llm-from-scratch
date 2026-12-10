# GPT Training Improvements

## Current training baseline

Manual snapshot of the defaults in `scratchpad/train.py`. This is documentation only; training does not read settings from this file. Update this section when changing the baseline.

| Area | Current setting |
|---|---|
| Dataset | `data/shakespeare.txt`, character-level tokens |
| Train / validation split | 90% / 10% |
| Seed | 42 |
| Model | 6 layers, 6 heads, 384 embedding size, 256-token context |
| Training | 5,000 steps, batch size 64 |
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | Linear warmup for 100 steps; cosine decay from `1e-3` to `1e-4` |
| Gradient clipping | Maximum norm 1.0 |
| Validation | Every 100 steps, average 20 batches |
| Training samples | Every 100 steps; prompt `To be or not to be`, 100 new tokens, temperature 0.8, top-k 40 |
| Device | Automatically selects MPS, then CUDA, otherwise CPU |
| Outputs | `checkpoint_best.pt`, `checkpoint_final.pt`, periodic checkpoints, and `loss_log.json` in the current working directory |

Checkpoint and log filenames are reused by later runs, so copy or rename them if you want to keep a particular run's artifacts.

## Baseline improvements

- [x] Add a configurable training seed and seed PyTorch before model initialization and batch sampling.
- [x] Save `checkpoint_best.pt` when validation loss improves.
(Optional) - [ ] Include the seed and training settings in periodic and final checkpoints too, so every checkpoint is traceable.
- [x] Record the dataset path and a short run summary alongside the loss log.

## Experiments

- [ ] Compare learned absolute position embeddings with fixed sinusoidal encodings using the same model and training setup.
- [x] Compare several learning rates while keeping the dataset and model configuration fixed; record validation loss and sample outputs for each run.
- [x] Plot training and validation loss from `loss_log.json` and use the curves to identify overfitting.
- [x] Compare model sizes while keeping data amount fixed; note when validation loss stops improving.
- [x] Compare training-data amounts while keeping model size fixed; note when validation loss stops improving.
- [x] Compare generation settings (prompt, temperature, and top-k) using the same checkpoint; save the exact settings with each sample.

#### Generation-settings comparison (2026-12-10)

All inference samples use `runs/data-split-90/checkpoint_best.pt`, 200 new
characters, and seeds 11, 22, and 33. Each sample has a JSON record of its
settings and output plus a wrapped `.pretty.txt` companion in the corresponding
directory.

- **Temperature:** Compared 0.5, 0.8, and 1.1 with prompt `To be or not` and
  top-k 40. The low-temperature samples looked somewhat more focused, while
  1.1 produced more unusual spellings and phrasing. This is a qualitative
  impression from three seeds, not a scored evaluation.
- **Top-k:** Compared 10, 25, and 40 with temperature 0.8 and prompt
  `To be or not`. Top-k 25 and 40 produced identical outputs for each of the
  three seeds; top-k 10 differed for all three. This only describes these
  sampled outputs, not the underlying distributions.
- **Prompt:** Compared `To be or not`, `Thou art not`, and `Come, gentle` with
  temperature 0.8 and top-k 40. All prompts are 12 characters. The first two
  share the ending `not`, so their similar early continuations may partly
  reflect that shared context. No prompt has been declared a quality winner.

Samples: `runs/generation-temperature/`, `runs/generation-top-k/`, and
`runs/generation-prompt/`.

#### Model-size comparison (2026-12-08)

All runs used the same Shakespeare 90%/10% split, seed 42, 5,000 steps, 256-token context, and learning-rate schedule. Batch size was 16 for every run to fit the largest configuration on the available GPU.

| Config | Layers / heads / embedding | Approx. parameters | Best validation loss (step) | Final training loss |
|---|---:|---:|---:|---:|
| Tiny | 2 / 2 / 128 | ~0.5M | 1.9690 (4500) | 1.8519 |
| Small | 4 / 4 / 256 | ~4M | 1.5524 (4800) | 1.3066 |
| Medium | 6 / 6 / 384 | ~10M | 1.5786 (4900) | 1.3504 |
| Larger | 8 / 8 / 512 | ~25M | 2.2504 (4800) | 2.2173 |

Small had the lowest validation loss; Medium was close but slightly worse. The Larger run did not show a clear overfitting gap: both training and validation losses remained high, and validation loss was still trending down late in training. It may need more optimization steps, so this run alone does not show that the larger model generalizes worse.

#### Training-data amount comparison (2026-12-10)

All runs used Shakespeare, seed 42, the default 6-layer / 6-head / 384-embedding model, 256-token context, batch size 64, 5,000 steps, and the same learning-rate schedule. The training fraction is a prefix of the file; validation uses the remaining suffix.

| Train / validation | Best validation loss (step) | Validation loss at step 4900 | Final training loss |
|---|---:|---:|---:|
| 30% / 70% | 1.8471 (800) | 5.3795 | 0.0667 |
| 60% / 40% | 1.7612 (1200) | 4.9981 | 0.0938 |
| 90% / 10% | 1.5577 (1700) | 3.5916 | 0.2085 |

More training data gave a lower best validation loss, but all three runs showed a large train/validation gap late in training. The 30% run was resumed from its latest saved checkpoint (`checkpoint_4000.pt`) after an interruption; that older checkpoint did not contain AdamW state, so optimizer moments restarted. Its best validation checkpoint from the original run was preserved, while the loss log contains the resumed segment only. Since each split uses a different validation suffix, these results are indicative rather than a perfectly controlled comparison on identical validation text.

## Data and tokenization

- [x] Add a tiktoken BPE wrapper and a small fixed-merge tokenizer to demonstrate BPE mechanics.
- [ ] Build a small, curated poetry dataset and preserve a held-out validation split.
- [ ] Compare the current character-level tokenizer with BPE on the same dataset and evaluation setup.
