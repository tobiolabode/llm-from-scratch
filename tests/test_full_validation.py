import unittest
from types import SimpleNamespace

import torch

from experiments.compare_positions import validation_curve, validation_loss


class FullValidationTests(unittest.TestCase):
    def test_counts_each_target_once_including_short_last_block(self):
        class Model:
            config = SimpleNamespace(block_size=4)

            def __call__(self, inputs, targets):
                torch.testing.assert_close(inputs + 1, targets)
                return None, targets.float().mean()

        # Target values 1..9 have mean 5. The last block has only target 9.
        self.assertEqual(validation_loss(Model(), torch.arange(10)), 5.0)

    def test_full_curve_includes_final_update(self):
        log = {
            "run": {"max_steps": 100},
            "steps": [0, 50],
            "val": [6.0, 5.7],
            "full_val": [6.1, 5.8],
            "summary": {"final_full_val_loss": 5.9},
        }
        self.assertEqual(validation_curve(log), ([0, 50, 100], [6.1, 5.8, 5.9]))
        self.assertEqual(log["steps"], [0, 50])

    def test_original_runs_still_use_sampled_curve(self):
        log = {"steps": [0, 50], "val": [6.0, 5.7]}
        self.assertEqual(validation_curve(log), ([0, 50], [6.0, 5.7]))
