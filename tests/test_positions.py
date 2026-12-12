import unittest

import torch

from positional_encoding import position_vector
from scratchpad.model import GPT, GPTConfig, RotaryEmbedding


def make_model(mode, width=8, heads=2):
    torch.manual_seed(42)
    return GPT(GPTConfig(13, 10, 1, heads, width, position_encoding=mode))


class PositionTests(unittest.TestCase):
    def test_sinusoidal_matches_handwritten_rows_and_stays_fixed(self):
        table = make_model("sinusoidal", width=5, heads=1).transformer.wpe.weight
        expected = torch.tensor([position_vector(p, 5) for p in range(10)])
        torch.testing.assert_close(table, expected)
        self.assertFalse(table.requires_grad)

    def test_rotation_preserves_norm_and_relative_scores(self):
        rotate = RotaryEmbedding(10, 4)
        # The x-axis rotates by one radian in the first pair and 0.01 in the second.
        axes = torch.tensor([1., 0., 1., 0.]).expand(2, -1)
        angles = torch.tensor([1., 0.01])
        expected = torch.stack((angles.cos(), angles.sin()), dim=-1).flatten()
        torch.testing.assert_close(rotate(axes)[1], expected)

        q, k = torch.randn(2, 3, 2, 1, 4)
        q = q.expand(-1, -1, 8, -1)
        k = k.expand_as(q)
        rq, rk = rotate(q), rotate(k)
        torch.testing.assert_close(rq[:, :, 0], q[:, :, 0])
        torch.testing.assert_close(rq.norm(dim=-1), q.norm(dim=-1))
        scores = (rq[:, :, 2:] * rk[:, :, :-2]).sum(-1)
        torch.testing.assert_close(scores, scores[..., :1].expand_as(scores))

    def test_shared_weights_and_next_batch_match(self):
        learned = make_model("learned")
        self.assertTrue(learned.transformer.wpe.weight.requires_grad)
        next_batch = torch.randint(1000, (16,))
        for mode in ("sinusoidal", "rope"):
            model = make_model(mode)
            torch.testing.assert_close(next_batch, torch.randint(1000, (16,)))
            for name, value in model.named_parameters():
                if name != "transformer.wpe.weight":
                    torch.testing.assert_close(value, learned.get_parameter(name))
            if mode == "rope":
                self.assertNotIn("wpe", model.transformer)
                self.assertIsInstance(model.transformer.h[0].attn.rope, RotaryEmbedding)

    def test_causal_forward_and_training(self):
        for mode in ("learned", "sinusoidal", "rope"):
            model = make_model(mode)
            ids = torch.randint(13, (2, 10))
            logits, loss = model(ids, ids)
            prefix, _ = model(ids[:, :4])
            torch.testing.assert_close(logits[:, :4], prefix)
            loss.backward()
            self.assertTrue(torch.isfinite(model.transformer.wte.weight.grad).all())
            if mode == "learned":
                self.assertIsNotNone(model.transformer.wpe.weight.grad)

    def test_older_config_defaults_to_learned(self):
        config = GPTConfig(13, 10, 1, 2, 8)
        del config.position_encoding  # Older checkpoints have no instance field.
        model = GPT(config)
        self.assertEqual(config.position_encoding, "learned")
        model.load_state_dict(make_model("learned").state_dict())

    def test_rejects_invalid_modes_and_odd_rotary_head_width(self):
        with self.assertRaises(ValueError):
            make_model("unknown")
        with self.assertRaisesRegex(ValueError, "even"):
            make_model("rope", width=6)
