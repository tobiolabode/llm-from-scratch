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

The current `wpe` starts with random values and learns them during training.
For the fixed version, add this field at the end of `GPTConfig` in
`scratchpad/model.py`.

```python
    position_encoding: str = "learned"
```

Import `position_vector` from `positional_encoding` at the top of the file,
or write your own version there. At the end of `GPT.__init__`, after weight
tying, add the following.

```python
        if config.position_encoding == "sinusoidal":
            rows = [position_vector(p, config.n_embd) for p in range(config.block_size)]
            table = torch.tensor(rows)
            self.transformer.wpe = nn.Embedding.from_pretrained(table, freeze=True)
```

This builds the 256 × 384 table once. Replacing `wpe` after initialization
lets both runs draw the same random starting weights for every other layer
when you reset the seed. Freezing keeps the 98,304 position values fixed
while the token embeddings and attention weights keep learning.

Leave these lines in `forward` alone.

```python
        tok_emb = self.transformer.wte(idx)    # (batch, time, 384)
        pos_emb = self.transformer.wpe(pos)    # (1, time, 384) in scratchpad/model.py
        x = tok_emb + pos_emb                  # (batch, time, 384)
```

Every sequence in the batch uses the same position rows. The next block
still receives 384 numbers per token.

For the comparison, set `position_encoding="learned"` and then
`position_encoding="sinusoidal"` in the `GPTConfig(...)` call in
`scratchpad/train.py`. Train each from scratch with the same seed, data,
and schedule. Use separate output directories and compare validation loss
at matching steps. Loading a learned checkpoint would overwrite the fixed table.
