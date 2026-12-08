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
- [ ] Compare model sizes and training-data amounts; change one variable at a time and note when validation loss stops improving.
- [ ] Compare generation settings (prompt, temperature, and top-k) using the same checkpoint; save the exact settings with each sample.

## Data and tokenization

- [ ] Build a small, curated poetry dataset and preserve a held-out validation split.
- [ ] Compare the current character-level tokenizer with BPE on the same dataset and evaluation setup.
