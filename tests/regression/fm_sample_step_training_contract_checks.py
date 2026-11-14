"""Guard that inference RK4 step count does not enter the current FM loss."""

import unittest
import sys
from types import ModuleType, SimpleNamespace

import torch


class _ForbiddenLibrosa(ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise RuntimeError(f"FM contract test unexpectedly requested librosa.{name}")


sys.modules["librosa"] = _ForbiddenLibrosa("librosa")
try:
    from models.flow_matching import FlowMatching
finally:
    del sys.modules["librosa"]


class FmSampleStepTrainingContractChecks(unittest.TestCase):
    def test_training_loss_is_one_field_evaluation_independent_of_sampler_steps(self):
        motion = torch.linspace(-1.0, 1.0, 34 * 6).reshape(1, 34, 6)
        mask = torch.zeros_like(motion, dtype=torch.bool)
        mask[:, :20] = True
        condition = {"gt": motion.clone(), "outpainting_mask": mask}
        results = []
        for steps in (4, 8, 50):
            opt = SimpleNamespace(
                fm_sample_steps=steps, fm_solver="rk4", fm_transition_blend=0,
                fm_rotation_speed_limit_deg=0,
                fm_rotation_smoothing_strength=0, fm_prefix_condition=True,
                split_pos=3, axis_angle=False,
            )
            flow = FlowMatching(opt)
            calls = []

            def field(x, timesteps, **kwargs):
                calls.append(timesteps.clone())
                return x * 0.2

            torch.manual_seed(314159)
            result = flow.training_losses(field, motion, None, {"y": condition})
            self.assertEqual(len(calls), 1)
            results.append(result)

        for result in results[1:]:
            for key, reference_value in results[0].items():
                self.assertTrue(torch.equal(result[key], reference_value), key)


if __name__ == "__main__":
    unittest.main()
