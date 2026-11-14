"""UniDiffuser shared option flags survive normal and early-exit forwards."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from models.transformer import UniDiffuser


class ReplayStop(BaseException):
    pass


class ModelModeStateChecks(TestCase):
    @staticmethod
    def _bare_model(**flags):
        model = UniDiffuser.__new__(UniDiffuser)
        torch.nn.Module.__init__(model)
        model.opt = SimpleNamespace(**flags)
        return model

    def test_normal_forward_restores_caller_modes(self):
        model = self._bare_model(expression_only=True,
                                 expCondition_gesture_only="caller",
                                 gesture_only=True)

        def body(instance, *args, **kwargs):
            instance.opt.expression_only = False
            instance.opt.expCondition_gesture_only = "pred"
            instance.opt.gesture_only = False
            return "computed"

        with patch.object(UniDiffuser, "_forward_impl", body):
            self.assertEqual(model.forward(None, None), "computed")
        self.assertEqual((model.opt.expression_only,
                          model.opt.expCondition_gesture_only,
                          model.opt.gesture_only), (True, "caller", True))

    def test_early_exit_restores_all_modes(self):
        model = self._bare_model(expression_only=False,
                                 expCondition_gesture_only=None,
                                 gesture_only=False)

        def body(instance, *args, **kwargs):
            instance.opt.expression_only = True
            instance.opt.expCondition_gesture_only = "pred"
            instance.opt.gesture_only = True
            raise ReplayStop()

        with patch.object(UniDiffuser, "_forward_impl", body):
            with self.assertRaises(ReplayStop):
                model.forward(None, None)
        self.assertEqual((model.opt.expression_only,
                          model.opt.expCondition_gesture_only,
                          model.opt.gesture_only), (False, None, False))
