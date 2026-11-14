"""Offline target algebra and Adam delta equation; no production-model updates."""
import sys
import unittest
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'assets'))
from audit_v5_offline_repair import continue_relative_rotation, velocities
from audit_v5_adam_reset import adam_delta
from audit_v5_bn_only import snapshot_buffers, restore_buffers, update_audio_buffers
from v5_time_balance import time_balance_factors, balanced_gesture_derivatives


class OfflineRepairChecks(unittest.TestCase):
    def test_transport_preserves_prefix_and_future_increments(self):
        rng=np.random.default_rng(4)
        gt=Rotation.from_rotvec(rng.normal(0,.1,(34*2,3))).as_matrix().reshape(1,34,2,3,3)
        hist=Rotation.from_rotvec(rng.normal(0,.3,(34*2,3))).as_matrix().reshape(gt.shape)
        snapshot=hist.copy(); out=continue_relative_rotation(gt,hist)
        np.testing.assert_array_equal(out[:,:20],hist[:,:20])
        np.testing.assert_allclose(velocities(out)[:,19:],velocities(gt)[:,19:],atol=1e-10)
        np.testing.assert_array_equal(snapshot,hist)
        np.testing.assert_allclose(continue_relative_rotation(gt,gt),gt,atol=1e-14)

    def test_transport_does_not_promise_velocity_matching(self):
        angles=np.zeros((34,3)); gt=Rotation.from_rotvec(angles).as_matrix()[None,:,None]
        angles[19,0]=.5; hist=Rotation.from_rotvec(angles).as_matrix()[None,:,None]
        out=continue_relative_rotation(gt,hist)
        self.assertGreater(np.linalg.norm(velocities(out)[:,18]),20)
        self.assertLess(np.linalg.norm(velocities(out)[:,19]),1e-10)

    def test_invalid_prefix_rejected(self):
        matrix=np.broadcast_to(np.eye(3),(1,34,2,3,3))
        with self.assertRaises(ValueError):continue_relative_rotation(matrix,matrix,prefix=34)

    def test_adam_equation_matches_real_toy_optimizer_and_is_nonmutating(self):
        for steps in (0,5):
            param=torch.nn.Parameter(torch.tensor([.3,-.2,1.]))
            optimizer=torch.optim.Adam([param],lr=.0002)
            for _ in range(steps):
                param.grad=torch.tensor([.2,-.6,.1]); optimizer.step(); optimizer.zero_grad()
            gradient=torch.tensor([-.1,.4,.8]); state=optimizer.state.get(param,{})
            snapshot={k:v.clone() if torch.is_tensor(v) else v for k,v in state.items()}
            expected=adam_delta(gradient,state)
            for k,v in snapshot.items():torch.testing.assert_close(state[k],v,atol=0,rtol=0)
            before=param.detach().clone(); param.grad=gradient; optimizer.step()
            torch.testing.assert_close(param-before,expected,atol=6e-8,rtol=1e-4)

    def test_bn_only_updates_buffers_not_parameters_and_restores(self):
        encoder=torch.nn.Sequential(torch.nn.Conv1d(3,4,1),torch.nn.BatchNorm1d(4),torch.nn.GELU())
        encoder.eval().requires_grad_(False)
        parameters={name:p.clone() for name,p in encoder.named_parameters()}
        buffers=snapshot_buffers(encoder); features=torch.randn(8,10,3)+5
        before=encoder(features.transpose(-1,-2)).clone()
        update_audio_buffers([encoder],features)
        self.assertEqual(int(encoder[1].num_batches_tracked),1)
        self.assertFalse(torch.equal(encoder[1].running_mean,buffers['1.running_mean']))
        self.assertTrue(all(not module.training for module in encoder.modules()))
        for name,p in encoder.named_parameters():
            torch.testing.assert_close(p,parameters[name],atol=0,rtol=0); self.assertIsNone(p.grad)
        frozen=snapshot_buffers(encoder)
        encoder(features.transpose(-1,-2))
        for name,value in encoder.named_buffers():torch.testing.assert_close(value,frozen[name],atol=0,rtol=0)
        restore_buffers(encoder,buffers)
        torch.testing.assert_close(encoder(features.transpose(-1,-2)),before,atol=0,rtol=0)

    def test_bn_intervention_rejects_unfrozen_parameters(self):
        with self.assertRaises(ValueError):update_audio_buffers([torch.nn.BatchNorm1d(3)],torch.randn(8,10,3))

    def test_restore_rejects_invalid_buffer_contract(self):
        encoder=torch.nn.BatchNorm1d(3); buffers=snapshot_buffers(encoder)
        buffers['running_mean']=torch.zeros(4)
        with self.assertRaises(ValueError):restore_buffers(encoder,buffers)

    def test_time_balance_is_bounded_and_only_changes_gesture_derivatives(self):
        times=torch.tensor([0.,.05,.1,.5,1.])
        torch.testing.assert_close(time_balance_factors(times),torch.tensor([25.,25.,25.,1.,.25]))
        with self.assertRaises(ValueError):time_balance_factors(torch.tensor([float('nan')]))
        with self.assertRaises(ValueError):time_balance_factors(torch.tensor([1.1]))
        class ToyTrainer:
            fm_training_times=torch.tensor([.1,.5])
            def _weighted_gesture_temporal_loss(self,prediction,target):
                return (prediction-target).square().mean(dim=-1)
        trainer=ToyTrainer()
        pred=torch.tensor([[[1.,2.]],[[3.,4.]]],requires_grad=True)
        target=torch.zeros_like(pred)
        baseline=trainer._weighted_gesture_temporal_loss(pred,target)
        with balanced_gesture_derivatives(trainer):
            altered=trainer._weighted_gesture_temporal_loss(pred,target)
            torch.testing.assert_close(altered[:,0],baseline[:,0]*torch.tensor([25.,1.]))
            altered.sum().backward()
        torch.testing.assert_close(trainer._weighted_gesture_temporal_loss(pred,target),baseline)
        self.assertTrue(torch.isfinite(pred.grad).all())


if __name__=='__main__':unittest.main()
