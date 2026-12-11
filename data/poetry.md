# Dickinson poetry dataset

`poetry.txt` contains 446 numbered poems from Emily Dickinson’s three early
published series, in the editions prepared by Mabel Loomis Todd and Thomas
Wentworth Higginson. Project Gutenberg lists this edition as public domain in
the United States. [Project Gutenberg eBook #12242](https://www.gutenberg.org/ebooks/12242)

The build keeps line breaks, stanza breaks, and verse indentation. It removes
editorial titles, numbering, and notes, skips the front matter and index, and
deduplicates by case-insensitive word sequence. Poems are shuffled with seed 42.
A single blank line separates stanzas and two blank lines separate poems.

| Split | Poems | Characters |
| --- | ---: | ---: |
| Training | 399 | 139,298 |
| Validation | 47 | 15,589 |

The trainer splits a single file by character offset before tokenization.
`--train-fraction 0.899355659287` lands between poems, so both tokenizers can
use the same held-out text.

## Train

From the repository root, start with a small character-level model using the
local workshop trainer.

```bash
python scratchpad/train.py --data-path data/poetry.txt \
  --train-fraction 0.899355659287 --tokenizer character \
  --n-layer 2 --n-head 2 --n-embd 128 --batch-size 16 \
  --max-steps 500 --output-dir runs/poetry-character
```

## Rebuild

Download the Gutenberg HTML edition and run the Python script from the repository
root. The script prints the train fraction for the corpus it writes.

```bash
curl -fL https://www.gutenberg.org/cache/epub/12242/pg12242-images.html -o /tmp/dickinson-12242.html
python data/build_poetry.py /tmp/dickinson-12242.html data/poetry.txt
```
