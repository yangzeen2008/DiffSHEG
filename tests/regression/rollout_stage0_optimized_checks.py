"""CPU-only v1 equivalence and direct-commit graph negative controls."""
import ast
import copy
import inspect
import unittest

import torch

from tests.regression.rollout_stage0_checks import ToyField, features, sampler
from utils.rollout_stage0 import run_stage0_rollout
from utils.rollout_stage0_optimized import (
    run_stage0_rollout_optimized, verify_direct_commit_ownership,
)
from utils.rollout_stage0_runtime import execution_state_hash, nested_tensor_hash


def fabricated_result(branch="cold_start"):
    """Equal-valued windows ensure negative controls test graph routing itself."""
    outputs = [torch.ones(1, 34, 2, requires_grad=True) for _ in range(4)]
    slices = [(0, 30), (20, 30), (20, 30), (20, 30)] if branch == "cold_start" else [(20, 30)] * 4
    pieces = [output[:, start:end] for output, (start, end) in zip(outputs, slices)]
    return {"outputs": outputs, "commit_pieces": pieces, "commit_slices": slices,
            "committed": torch.cat(pieces, dim=1), "branch": branch,
            "counts": {"model_forward_calls_total": 0}}


class OptimizedRolloutChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_only_rollout_body_extension_is_returning_actual_cat_inputs(self):
        old = ast.parse(inspect.getsource(run_stage0_rollout)).body[0]
        new = ast.parse(inspect.getsource(run_stage0_rollout_optimized)).body[0]
        old.body.pop(0); new.body.pop(0)  # Different explanatory docstrings.
        new.name = old.name
        returned = new.body[-1].value
        index = next(i for i, key in enumerate(returned.keys) if key.value == "commit_pieces")
        self.assertEqual(ast.dump(returned.values[index]), ast.dump(ast.Name(id="pieces", ctx=ast.Load())))
        returned.keys.pop(index); returned.values.pop(index)
        self.assertEqual(ast.dump(old), ast.dump(new))

    def test_actual_rk4_50_outputs_parameter_gradients_state_rng_and_saved_calls(self):
        for branch in ("cold_start", "self_history"):
            count = 4 if branch == "cold_start" else 5
            for mode in ("grad", "checkpoint"):
                with self.subTest(branch=branch, mode=mode):
                    original = ToyField().train()
                    original.dropout.eval()
                    modified = copy.deepcopy(original)
                    old_state, new_state = nested_tensor_hash(original.state_dict()), nested_tensor_hash(modified.state_dict())
                    before = execution_state_hash(original, "cpu")
                    # Both explicit differentiable paths must work under ambient no_grad.
                    with torch.no_grad():
                        old = run_stage0_rollout(sampler(), original, features(count), shape=(1, 34, 2),
                                                branch=branch, mode=mode, seed=141)
                        new = run_stage0_rollout_optimized(sampler(), modified, features(count), shape=(1, 34, 2),
                                                          branch=branch, mode=mode, seed=141)
                    self.assertEqual(old["counts"]["forward_network_calls"], 200 * count)
                    self.assertEqual(new["counts"], old["counts"])
                    self.assertTrue(torch.equal(old["committed"], new["committed"]))
                    for a, b in zip(old["outputs"], new["outputs"]):
                        self.assertTrue(torch.equal(a, b))
                    for a, b in zip(old["prefix_history"], new["prefix_history"]):
                        self.assertTrue(torch.equal(a["gt"], b["gt"]))
                        self.assertTrue(torch.equal(a["outpainting_mask"], b["outpainting_mask"]))
                    for key in ("commit_slices", "source_window_indices", "window_seeds", "seed_rule"):
                        self.assertEqual(old[key], new[key])
                    if branch == "self_history":
                        self.assertTrue(torch.equal(old["warmup_output"], new["warmup_output"]))
                        self.assertFalse(new["warmup_output"].requires_grad)
                        self.assertFalse(new["prefix_history"][0]["gt"].requires_grad)
                    self.assertEqual(before, execution_state_hash(original, "cpu"))
                    self.assertEqual(before, execution_state_hash(modified, "cpu"))

                    old_before, increments, offset = old["counts"]["model_forward_calls_total"], [], 0
                    for output, (start, end) in zip(old["outputs"], old["commit_slices"]):
                        prior = old["counts"]["model_forward_calls_total"]
                        probe = old["committed"][:, offset:offset+end-start].sum()
                        gradient = torch.autograd.grad(probe, output, retain_graph=True)[0]
                        expected = torch.zeros_like(output); expected[:, start:end] = 1
                        self.assertTrue(torch.equal(gradient, expected))
                        increments.append(old["counts"]["model_forward_calls_total"] - prior)
                        offset += end - start
                    self.assertEqual(increments, [600, 400, 200, 0] if mode == "checkpoint" else [0]*4)
                    new_before = new["counts"]["model_forward_calls_total"]
                    with torch.no_grad():
                        ownership = verify_direct_commit_ownership(new)
                    self.assertEqual(new["counts"]["model_forward_calls_total"], new_before)
                    self.assertEqual(old["counts"]["model_forward_calls_total"] - old_before,
                                     1200 if mode == "checkpoint" else 0)
                    for i, entry in enumerate(ownership):
                        expected_l1 = new["commit_pieces"][i].numel()
                        self.assertEqual(entry["local_gradient_l1"], expected_l1)
                        self.assertEqual(entry["lookahead_output_gradient_max"], 0)
                        self.assertEqual(entry["piece_route_gradient_l1"], [expected_l1 if j == i else 0 for j in range(4)])
                        self.assertEqual(entry["extra_field_calls"], 0)
                    gradients = []
                    for model, result in ((original, old), (modified, new)):
                        loss = result["committed"].square().mean() + .31 * result["committed"][:, ::3].mean()
                        values = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True)
                        self.assertTrue(all(torch.isfinite(value).all() for value in values))
                        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
                        gradients.append(values)
                    for a, b in zip(*gradients):
                        self.assertTrue(torch.equal(a, b))
                    self.assertEqual(nested_tensor_hash(original.state_dict()), old_state)
                    self.assertEqual(nested_tensor_hash(modified.state_dict()), new_state)
                    self.assertEqual(before, execution_state_hash(original, "cpu"))
                    self.assertEqual(before, execution_state_hash(modified, "cpu"))
                    self.assertTrue(all(original.seen_eval) and all(modified.seen_eval))
                    del old, new, original, modified, gradients

    def test_normal_mode_matches_v1_and_rejects_gradient_ownership(self):
        for branch in ("cold_start", "self_history"):
            count = 4 if branch == "cold_start" else 5
            model = ToyField()
            before = execution_state_hash(model, "cpu")
            old = run_stage0_rollout(sampler(), model, features(count), shape=(1, 34, 2), branch=branch, seed=59)
            new = run_stage0_rollout_optimized(sampler(), model, features(count), shape=(1, 34, 2), branch=branch, seed=59)
            self.assertTrue(torch.equal(old["committed"], new["committed"]))
            self.assertEqual(new["counts"]["model_forward_calls_total"], 200 * count)
            self.assertTrue(all(not piece.requires_grad for piece in new["commit_pieces"]))
            with self.assertRaisesRegex(ValueError, "differentiable"):
                verify_direct_commit_ownership(new)
            self.assertEqual(before, execution_state_hash(model, "cpu"))

    def test_wrong_slice_fails_even_when_every_tensor_value_is_equal(self):
        for branch in ("cold_start", "self_history"):
            value = fabricated_result(branch)
            value["commit_pieces"][1] = value["outputs"][1][:, 19:29]
            value["committed"] = torch.cat(value["commit_pieces"], dim=1)
            with self.assertRaisesRegex(RuntimeError, "required full-output slice"):
                verify_direct_commit_ownership(value)

    def test_reordered_actual_pieces_fail_even_with_equal_values(self):
        value = fabricated_result("self_history")
        value["commit_pieces"][0], value["commit_pieces"][1] = value["commit_pieces"][1], value["commit_pieces"][0]
        value["committed"] = torch.cat(value["commit_pieces"], dim=1)
        with self.assertRaisesRegex(RuntimeError, "required full-output slice"):
            verify_direct_commit_ownership(value)

    def test_reordered_claimed_pieces_fail_actual_cat_routing(self):
        value = fabricated_result("self_history")
        value["commit_pieces"][0], value["commit_pieces"][1] = value["commit_pieces"][1], value["commit_pieces"][0]
        with self.assertRaisesRegex(RuntimeError, "actual cat input"):
            verify_direct_commit_ownership(value)

    def test_detached_actual_piece_is_rejected(self):
        value = fabricated_result()
        value["commit_pieces"][1] = value["commit_pieces"][1].detach()
        value["committed"] = torch.cat(value["commit_pieces"], dim=1)
        with self.assertRaisesRegex(ValueError, "live"):
            verify_direct_commit_ownership(value)

    def test_detached_regrad_actual_piece_has_no_output_ownership(self):
        value = fabricated_result()
        value["commit_pieces"][1] = value["commit_pieces"][1].detach().requires_grad_()
        value["committed"] = torch.cat(value["commit_pieces"], dim=1)
        with self.assertRaisesRegex(RuntimeError, "required full-output slice"):
            verify_direct_commit_ownership(value)

    def test_fake_value_matching_replacement_pieces_are_not_actual_cat_inputs(self):
        value = fabricated_result()
        value["commit_pieces"] = [piece.clone() for piece in value["commit_pieces"]]
        with self.assertRaisesRegex(RuntimeError, "actual cat input"):
            verify_direct_commit_ownership(value)

    def test_detached_regrad_committed_tensor_has_no_piece_routing(self):
        value = fabricated_result()
        value["committed"] = value["committed"].detach().requires_grad_()
        with self.assertRaisesRegex(RuntimeError, "actual cat input"):
            verify_direct_commit_ownership(value)

    def test_frozen_boundaries_cannot_be_relabelled_and_proof_preserves_existing_grads(self):
        value = fabricated_result()
        for output in value["outputs"]:
            output.grad = torch.full_like(output, 7.)
        verify_direct_commit_ownership(value)
        self.assertTrue(all(torch.equal(output.grad, torch.full_like(output, 7.)) for output in value["outputs"]))
        value["commit_slices"][1] = (19, 29)
        with self.assertRaisesRegex(ValueError, "exact four frozen"):
            verify_direct_commit_ownership(value)


if __name__ == "__main__":
    unittest.main()
