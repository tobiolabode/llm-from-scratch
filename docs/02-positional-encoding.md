# Give two copies of “a” different positions

Start with `"aa"`. Imagine the token table gives both letters the vector
`[0.2, -0.1, 0.4, 0.3]`. What can we add to each copy so that the first
attention block can tell them apart?

## Write one row from memory

Picture two clock hands starting at 12. Each token moves the fast hand one
radian clockwise and the slow hand 0.01 radians. For each hand, sine gives
the horizontal coordinate of its tip and cosine gives the vertical coordinate.
At 12 and 6 the horizontal coordinate is zero. The vertical coordinate tells
you which way the hand points.

Write this four-number version first.

```python
import math

def position_vector(p):
    fast = p
    slow = p / 100
    return [math.sin(fast), math.cos(fast), math.sin(slow), math.cos(slow)]
```

**Why different speeds?** A step changes the fast pair noticeably. After the
fast hand goes around once, the slow hand has barely moved. Together they
let the model distinguish positions across different distances. Moving one
token always rotates each hand by its own fixed angle, wherever you start.

Try calculating rows 0 and 1 in radians before checking the table.

| Position | Fast angle | Slow angle | Position vector, rounded |
| --- | --- | --- | --- |
| 0 | 0 | 0 | [0, 1, 0, 1] |
| 1 | 1 | 0.01 | [0.841471, 0.540302, 0.010000, 0.999950] |
| 2 | 2 | 0.02 | [0.909297, −0.416147, 0.019999, 0.999800] |

Now add the token vector to row 0, one column at a time. You should get
`[0.2, 0.9, 0.4, 1.3]`. Predict the sum for row 1 before running the
[toy program](../positional_encoding.py) from the project root.

```bash
.venv/bin/python positional_encoding.py
```

## From four numbers to 384

Read `position_vector` in the toy program one line at a time.

1. Start with an empty row for one position.
2. Visit columns 0, 2, 4, … because each hand gets two coordinates.
3. Compute `scale = 10_000 ** (column / width)`. At width 4 the scales are
   `10_000 ** 0 = 1` and `10_000 ** 0.5 = 100`. That's where 100 came from.
4. Divide the position by that scale. A larger divisor means a slower hand.
5. Append sine and cosine of the **same angle**. The final check leaves off
   the last cosine if the width is odd.

Try changing `"aa"` to `"aaa"`. Which numbers stay identical across all three
letters? Which pair changes faster?

## Try it in GPT

In [the model](../scratchpad/model.py), `GPTConfig.position_encoding` selects
one of three ways to tell tokens apart. The trainer accepts the same choice
through `--position-encoding`. Tokenization is an independent decision.

| Choice | Where position enters | What training changes |
| --- | --- | --- |
| `learned` (default) | Add a row of `wpe` to each token | Each position has its own trainable row |
| `sinusoidal` | Add a row of `wpe` to each token | The rows stay fixed |
| `rope` | Rotate queries and keys inside every attention layer | Angles stay fixed while query and key projections learn |

For the first two choices, the forward pass adds a vector to each token.
Here is the fixed version written using the toy function.

```python
rows = [position_vector(p, config.n_embd) for p in range(config.block_size)]
table = torch.tensor(rows)
wpe = nn.Embedding.from_pretrained(table, freeze=True)
```

The actual implementation uses `position_angles` to compute all rows in
parallel. It initializes the model in the original order before replacing
or removing `wpe`. That keeps the random draws for the other weights and
the next batch aligned across modes when you reset the seed.

### RoPE uses the same angles to turn a vector

Take one pair of query coordinates `(a, b)`. For position `p`, turn it by
`angle = p / scale`. Each pair uses a different scale, just like the clock
hands above. Here the width is the size of **one head**.

```python
new_a = a * math.cos(angle) - b * math.sin(angle)
new_b = a * math.sin(angle) + b * math.cos(angle)
```

Try `(a, b) = (1, 0)` and `angle = math.pi / 2`. The result is `(0, 1)`
up to rounding. Its length is still one.

Apply this to queries and keys after splitting them into heads. Keep values
unchanged. Moving a query and key together by one position rotates both
by the same extra angle, preserving their dot product for fixed input vectors.
This is how the distance between positions enters the attention score.

See the [Dickinson comparison](../TODO.md#dickinson-positional-encodings)
for the BPE training settings and results.

### Reproduce the experiment

Run these commands from the repository root. Choose a new output directory
for each experiment. The trainer refuses to overwrite an existing run.

```bash
root=runs/dickinson-positions-bpe-4000-repeat
for seed in 42 43 44; do
  for mode in learned sinusoidal rope; do
    .venv/bin/python scratchpad/train.py \
      --data-path data/poetry.txt --train-fraction 0.899355659287 --tokenizer gpt2 \
      --n-layer 2 --n-head 2 --n-embd 128 --block-size 256 --batch-size 4 \
      --max-steps 4000 --eval-interval 50 --eval-batches 5 --full-validation \
      --seed "$seed" --position-encoding "$mode" --output-dir "$root/$mode-$seed"
  done
done
.venv/bin/python experiments/compare_positions.py "$root"
```

The original experiment used `--max-steps 1500` and omitted `--full-validation`.
Changing the step budget stretches the cosine learning-rate schedule. To
isolate what happens after step 1,500, compare steps 1,500 and 4,000 within
the longer run. The dashed line on the plot marks step 1,500.

Both experiments select `checkpoint_best.pt` using five sampled batches every
50 steps. The extra `--full-validation` pass records loss on the same 47 held-out
poems every 50 steps and once after the last update. It leaves batch sampling
and checkpoint selection unchanged. Each of the 4,633 next-token targets counts
once, including those in the short final block.

The comparison script scores the selected, periodic and final checkpoints
on that same text. In `scores.csv`, `val_best` scores the saved checkpoint
selected by sampled loss. The lowest observed full-split loss
(`min_full_loss`) can occur at a different step with no saved checkpoint.
For a qualitative comparison, `sample-best.txt` and `sample-final.txt` both
start with `Hope is` and use 100 new BPE tokens, seed 123, temperature 0.8
and top-k 40.
