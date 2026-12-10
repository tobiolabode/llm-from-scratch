"""Small BPE tokenizer examples: GPT-2 via tiktoken and fixed merges for learning."""

from collections.abc import Iterable

import tiktoken


class TiktokenBPETokenizer:
    """Thin wrapper around a named tiktoken encoding (GPT-2 by default)."""

    def __init__(self, encoding_name: str = "gpt2") -> None:
        self.encoding = tiktoken.get_encoding(encoding_name)

    @property
    def vocab_size(self) -> int:
        return self.encoding.n_vocab

    def encode(self, text: str) -> list[int]:
        return self.encoding.encode(text)

    def decode(self, token_ids: Iterable[int]) -> str:
        return self.encoding.decode(list(token_ids))


class HardcodedBPETokenizer:
    """A byte-level BPE example with a tiny, fixed, human-readable merge list."""

    merges = (
        (b"t", b"h"),
        (b"th", b"e"),
        (b" ", b"the"),
        (b"i", b"n"),
        (b"in", b"g"),
        (b"a", b"n"),
        (b"an", b"d"),
        (b" ", b"and"),
        (b"h", b"e"),
        (b"he", b"l"),
        (b"hel", b"l"),
        (b"hell", b"o"),
    )

    def __init__(self) -> None:
        self._merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._token_bytes = {
            token_id: bytes((token_id,)) for token_id in range(256)
        }
        self._token_ids = {
            token_bytes: token_id
            for token_id, token_bytes in self._token_bytes.items()
        }

        for token_id, (left, right) in enumerate(self.merges, start=256):
            merged = left + right
            self._token_bytes[token_id] = merged
            self._token_ids[merged] = token_id

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    def encode(self, text: str) -> list[int]:
        # Start with one token per UTF-8 byte; each merge combines two neighbors.
        tokens = [bytes((byte,)) for byte in text.encode("utf-8")]

        while len(tokens) > 1:
            ranked_pairs = (
                (self._merge_ranks[(left, right)], index)
                for index, (left, right) in enumerate(zip(tokens, tokens[1:]))
                if (left, right) in self._merge_ranks
            )
            best = min(ranked_pairs, default=None)
            if best is None:
                break

            best_rank, _ = best
            left_to_merge, right_to_merge = self.merges[best_rank]
            merged_tokens = []
            index = 0
            while index < len(tokens):
                if (
                    index + 1 < len(tokens)
                    and tokens[index] == left_to_merge
                    and tokens[index + 1] == right_to_merge
                ):
                    merged_tokens.append(left_to_merge + right_to_merge)
                    index += 2
                else:
                    merged_tokens.append(tokens[index])
                    index += 1
            tokens = merged_tokens

        return [self._token_ids[token] for token in tokens]

    def decode(self, token_ids: Iterable[int]) -> str:
        try:
            text_bytes = b"".join(self._token_bytes[token_id] for token_id in token_ids)
        except KeyError as error:
            raise ValueError(f"Unknown token ID: {error.args[0]}") from error
        return text_bytes.decode("utf-8")
