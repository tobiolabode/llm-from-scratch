import unittest

from bpe_tokenizer import HardcodedBPETokenizer, TiktokenBPETokenizer


class HardcodedBPETokenizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = HardcodedBPETokenizer()

    def test_merges_known_sequences_into_single_tokens(self) -> None:
        tokens = self.tokenizer.encode("hello the and")

        self.assertIn(267, tokens)  # "hello"
        self.assertIn(258, tokens)  # " the"
        self.assertIn(263, tokens)  # " and"
        self.assertLess(len(tokens), len("hello the and".encode("utf-8")))

    def test_round_trips_unicode_and_unmerged_bytes(self) -> None:
        text = "the café 🙂"

        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_rejects_unknown_token_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown token ID"):
            self.tokenizer.decode([self.tokenizer.vocab_size])


class TiktokenBPETokenizerTests(unittest.TestCase):
    def test_gpt2_encoding_matches_tiktoken_example_and_round_trips(self) -> None:
        tokenizer = TiktokenBPETokenizer()
        text = "Hello, world!"

        self.assertEqual(tokenizer.vocab_size, 50257)
        self.assertEqual(tokenizer.encode(text), [15496, 11, 995, 0])
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)


if __name__ == "__main__":
    unittest.main()
