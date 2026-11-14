"""Lightweight v5 20+10+4 temporal-support regression checks.

Extract the real weighting function body to avoid datasets/__init__.py importing
the entire training/data stack during this one-function contract test.
"""

import ast
from pathlib import Path
import unittest

import torch

from utils.prefix_conditioning import future_derivative_mask


def _source_frame_weights():
    path = Path(__file__).resolve().parents[2] / "utils" / "temporal_training.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "temporal_frame_weights"]
    if len(functions) != 1:
        raise RuntimeError("Expected exactly one source temporal_frame_weights")
    module = ast.Module(body=functions, type_ignores=[])
    namespace = {"torch": torch}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["temporal_frame_weights"]


temporal_frame_weights = _source_frame_weights()


class V5TemporalSupportChecks(unittest.TestCase):
    def test_twenty_known_ten_committed_four_lookahead_derivative_support(self):
        """All three orders must supervise the first generated endpoint."""
        condition_mask = torch.zeros(1, 34, 2, dtype=torch.bool)
        condition_mask[:, :20] = True
        condition = {
            "gt": torch.zeros(1, 34, 2),
            "outpainting_mask": condition_mask,
        }
        valid = torch.ones(1, 34)

        for order in (1, 2, 3):
            with self.subTest(order=order):
                selected = future_derivative_mask(valid, condition, order=order)
                first_free_derivative = 20 - order
                expected = torch.zeros(1, 34 - order)
                expected[:, first_free_derivative:] = 1
                torch.testing.assert_close(selected, expected)
                self.assertEqual(int(selected.sum().item()), 14)

                frame_weights = temporal_frame_weights(
                    34 - order,
                    free_tail_frames=14,
                    free_tail_weight=2.0,
                    boundary_prefix_frames=20,
                    boundary_radius=2,
                    boundary_weight=4.0,
                    derivative_order=order,
                    device="cpu",
                    dtype=torch.float32,
                )
                effective = selected * frame_weights.unsqueeze(0)
                torch.testing.assert_close(
                    effective[0, first_free_derivative:first_free_derivative + 3],
                    torch.full((3,), 8.0),
                )
                torch.testing.assert_close(
                    effective[0, first_free_derivative + 3:],
                    torch.full((11,), 2.0),
                )
                self.assertEqual(effective.sum().item(), 46.0)


if __name__ == "__main__":
    unittest.main()
