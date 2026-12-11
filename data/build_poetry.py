"""Build the poetry corpus from Project Gutenberg eBook #12242's HTML."""

import argparse
from html import unescape
from itertools import accumulate
from pathlib import Path
from random import Random
import re


POEM_SEPARATOR = "\n\n\n"


def extract_poems(html):
    sections = re.split(
        r'<a id="(?:Series_One|Series_Two|Series_Three|Index_of_First_Lines)">',
        html,
    )
    if len(sections) != 5:
        raise ValueError("Expected the three series and index from Gutenberg eBook #12242.")

    poems = []
    seen = set()
    for series in sections[1:4]:
        for entry in re.split(r"<hr\b[^>]*>", series):
            wrappers = re.findall(r'<div class="pg_body_wrapper">(.*?)</div>', entry, re.S)
            lines = [
                unescape(re.sub(r"<[^>]+>", "", wrapper))
                .strip("\n").replace("\xa0", " ").rstrip()
                for wrapper in wrappers if not wrapper.startswith("<a ")
            ]
            body = "\n".join(lines).strip("\n")
            if not re.match(r"[IVXLCDM]+\.\n", body):
                continue

            # Gutenberg inserts a blank wrapper after each line and another at stanza breaks.
            body = re.sub(r"(?m)^\[[^\[\]]*\]$", "", body)
            stanzas = re.split(r"\n{3,}", body)
            while len(stanzas) > 1 and "\n" not in stanzas[0] and stanzas[0].isupper():
                stanzas.pop(0)
            poem = "\n\n".join(stanza.replace("\n\n", "\n") for stanza in stanzas)

            words = tuple(re.findall(r"\w+", poem.casefold()))
            if words and words not in seen:
                seen.add(words)
                poems.append(poem)
    if len(poems) < 2:
        raise ValueError("The source must contain at least two numbered poems.")
    return poems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Downloaded Gutenberg HTML file.")
    parser.add_argument("output", type=Path, help="Destination for the UTF-8 corpus.")
    args = parser.parse_args()

    poems = extract_poems(args.source.read_text(encoding="utf-8"))
    Random(42).shuffle(poems)
    text = POEM_SEPARATOR.join(poems) + "\n"

    offsets = list(accumulate(len(poem) + len(POEM_SEPARATOR) for poem in poems[:-1]))
    target = 0.9 * len(text)
    train_count, split = min(
        enumerate(offsets, start=1), key=lambda boundary: abs(boundary[1] - target)
    )
    # Aim inside the trainer's int(fraction * length) interval to avoid rounding down.
    fraction = (split + 0.5) / len(text)

    args.output.write_text(text, encoding="utf-8", newline="\n")
    print(f"{train_count} training poems and {len(poems) - train_count} validation poems")
    print(f"{split:,} training characters and {len(text) - split:,} validation characters")
    print(f"Trainer option --train-fraction {fraction:.12g}")


if __name__ == "__main__":
    main()
