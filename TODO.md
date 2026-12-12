# GPT Training Improvements

## Current training baseline

Manual snapshot of the defaults in `scratchpad/train.py`. This is documentation only; training does not read settings from this file. Update this section when changing the baseline.

| Area | Current setting |
|---|---|
| Dataset | `data/shakespeare.txt`, character-level tokens |
| Train / validation split | 90% / 10% |
| Seed | 42 |
| Model | 6 layers, 6 heads, 384 embedding size, 256-token context |
| Position encoding | Learned absolute by default. Use `--position-encoding sinusoidal` or `--position-encoding rope` to switch. |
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

- [x] Compare learned absolute position embeddings with fixed sinusoidal encodings using the same model and training setup.
  - [x] Add RoPE and compare all three on [Dickinson poetry](#dickinson-positional-encodings).
- [x] Compare several learning rates while keeping the dataset and model configuration fixed; record validation loss and sample outputs for each run.
- [x] Plot training and validation loss from `loss_log.json` and use the curves to identify overfitting.
- [x] Compare model sizes while keeping data amount fixed; note when validation loss stops improving.
- [x] Compare training-data amounts while keeping model size fixed; note when validation loss stops improving.
- [x] Compare generation settings (prompt, temperature, and top-k) using the same checkpoint; save the exact settings with each sample.

#### Dickinson positional encodings

On 2026-12-12, all nine runs used [Dickinson](data/poetry.md) with GPT-2
BPE (41,205 training tokens, 4,634 validation tokens), 2 layers, 2 heads,
width 128, 256-token context, batch size 4 and 1,500 updates. AdamW warmed
up for 100 steps to `1e-3`, then decayed to `1e-4` on a cosine schedule.
For each seed, shared weights and batches matched across modes. Learned
positions kept the original PyTorch initialization and added 32,768
trainable parameters to the 6,829,696 shared by all three models.

The trainer selected checkpoints using five sampled validation batches every
50 steps. We then rescored each selected and final checkpoint on all 4,633
next-token targets from the same 47 held-out poems. Lower loss is better.
The same validation split served for selection and scoring, so these are
validation results rather than independent test estimates.

| Encoding | Selected steps (seeds 42, 43, 44) | Mean selected validation | Mean final validation | Mean training, last 50 updates |
|---|---|---:|---:|---:|
| Learned absolute | 1300, 800, 750 | 5.9529 | 5.9483 | 5.1050 |
| Fixed sinusoidal | 400, 800, 750 | 5.8464 | 5.9737 | 4.6415 |
| RoPE | 400, 300, 250 | 5.5709 | 7.1358 | 0.6172 |

All losses are in nats per BPE token. RoPE had the lowest selected validation
loss on every seed. It also overfit fastest. By step 1,500, its training
loss had fallen far below the others while its validation loss was highest
on every seed. Learned and sinusoidal final losses were close and their
ranking varied by seed. For this setup, use an early RoPE checkpoint.

[Reproduction commands](docs/02-positional-encoding.md#reproduce-the-experiment).
Local artifacts under `runs/dickinson-positions-bpe/` include `scores.csv`,
`curves.png` and each run's checkpoints, logs and `sample-best.txt`.

##### Overfitting check at 4,000 steps

We repeated all nine Dickinson BPE runs from scratch with a 4,000-step cosine
schedule, keeping the other training settings and seeds fixed. We also scored
all 4,633 validation targets every 50 updates and at the end. Since the longer
schedule decays more slowly, the last two columns compare points **within the
4,000-step runs**. Losses are means across seeds in nats per BPE token.
Training loss averages the preceding 50 updates.

| Encoding | Steps with lowest validation loss (42, 43, 44) | Mean of minima | Validation at 1,500 → 4,000 | Training at 1,500 → 4,000 |
|---|---|---:|---:|---:|
| Learned absolute | 950, 1100, 800 | 5.9617 | 6.1588 → 6.4627 | 4.9526 → 4.5967 |
| Fixed sinusoidal | 450, 850, 650 | 5.8422 | 6.1621 → 6.5028 | 4.3707 → 3.4751 |
| RoPE | 250, 300, 300 | 5.5226 | 7.9650 → 8.8534 | 0.2910 → 0.0997 |

All nine runs overfit. From 1,500 to 4,000 steps each run improved on the
training batches and got worse on the held-out poems. RoPE had the lowest
early validation loss and the largest later increase. Learned and sinusoidal
finished close together, with their ordering varying across seeds.

The sampled validation batches still determined which checkpoint was saved.
Those selected checkpoints averaged 6.0118 for learned, 5.8740 for sinusoidal
and 5.5382 for RoPE on the full split. The strongest saved model was
`rope-43/checkpoint_best.pt` at step 300 (5.5178). These scores use the
validation poems for model selection and do not estimate independent test loss.

[Run and score the experiment](docs/02-positional-encoding.md#reproduce-the-experiment).
The local directory `runs/dickinson-positions-bpe-4000/` contains
`scores.csv`, `curves.png`, and paired `sample-best.txt` and `sample-final.txt`
in each run. The final seed-42 RoPE sample matched three nonempty training
lines exactly after trimming indentation and trailing spaces. The other
17 samples contained no such lines. This small prompt check illustrates
possible memorization. The loss curves are stronger evidence of overfitting.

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

#### Character vs GPT-2 BPE (2026-12-10)

Compared the 5,000-step character baseline (`runs/data-split-90/`) with a run
using GPT-2 BPE from `tiktoken` (`runs/bpe-gpt2-default/`). Both used
Shakespeare, a 90%/10% split at the same text boundary, seed 42, batch size 64,
6 layers / 6 heads / 384 embedding size, 256-token context, and the same
optimizer and learning-rate schedule. The BPE run used micro-batches of 4 with
gradient accumulation to preserve the effective batch size on the 4 GB GPU.

Losses below are approximate nats per source character: BPE's mean nats/token
was multiplied by its validation tokens-per-character ratio (0.3233). This
normalizes token granularity, though validation losses are still estimates
from sampled batches.

| Tokenizer | Best validation (step) | Validation at step 4900 | Final training loss |
|---|---:|---:|---:|
| Character | 1.5577 (1700) | 3.5916 | 0.2085 |
| GPT-2 BPE | 1.6684 (1700) | 2.3100 | 0.2820 |

Character-level had the better best validation score by about 7%. BPE's
validation score was lower at step 4900, suggesting it overfit less severely
late in this run; neither tokenizer won every comparison. The raw BPE losses
were 5.1609 nats/token at its best step and 7.1454 at step 4900, so they should
not be compared directly to character losses without normalizing token counts.
The BPE model had 30.0M parameters versus 10.8M for the character model because
its vocabulary is 50,257 tokens. It also encoded the 90% training text as
301,966 tokens rather than 1,003,854 characters, so each fixed-size batch
covered about 3.3 times as much source text. This is a same-default-settings
comparison, not a compute- or character-exposure-matched one. Results compare
this dataset and setup only.

## Data and tokenization

- [x] Add a tiktoken BPE wrapper and a small fixed-merge tokenizer to demonstrate BPE mechanics.
- [x] Build a small, curated poetry dataset and preserve a held-out validation split. [Dataset and training command](data/poetry.md)
- [x] Compare the current character-level tokenizer with BPE on the same dataset and evaluation setup.

## Transformer mechanics ablations

Keep the dataset, split, seed, training budget, and other model settings fixed.
Change one thing per run; record training/validation behavior and make a
prediction before each run.

| Done | Ablation | Change | What to observe |
|---|---|---|---|
| [ ] | No learning-rate warmup | Set warmup steps to 0 | Does early optimization become less stable? |
| [ ] | No positional embeddings | Remove position embeddings | How much does order-sensitive learning change? |
| [ ] | No MLP block | Remove the feed-forward block | How much can attention-only layers learn? |
| [ ] | Single-head attention | Use one head, keeping embedding width fixed | How do validation loss and learning speed change? |
| [ ] | No residual connections | Remove the residual paths | Do gradient flow and training stability worsen? |
| [ ] | No layer normalization | Remove the layer norms | How does optimization stability change? |
| [ ] | No causal mask (diagnostic only) | Allow attention to see later tokens | Demonstrate target leakage; this is not a valid GPT training setup. |
