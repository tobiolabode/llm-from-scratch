# GPT Training Improvements

## Baseline improvements

- [x] Add a configurable training seed and seed PyTorch before model initialization and batch sampling.
- [x] Save `checkpoint_best.pt` when validation loss improves.
- [ ] Include the seed and training settings in periodic and final checkpoints too, so every checkpoint is traceable.
- [ ] Record the dataset path and a short run summary alongside the loss log.

## Experiments

- [ ] Compare several learning rates while keeping the dataset and model configuration fixed; record validation loss and sample outputs for each run.
- [ ] Plot training and validation loss from `loss_log.json` and use the curves to identify overfitting.
- [ ] Compare model sizes and training-data amounts; change one variable at a time and note when validation loss stops improving.
- [ ] Compare generation settings (prompt, temperature, and top-k) using the same checkpoint; save the exact settings with each sample.

## Data and tokenization

- [ ] Build a small, curated poetry dataset and preserve a held-out validation split.
- [ ] Compare the current character-level tokenizer with BPE on the same dataset and evaluation setup.
