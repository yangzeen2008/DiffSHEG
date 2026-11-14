"""New original-control graph checks with analytic CPU fixtures only.

No E9/real checkpoint/bank, RK4, generated output trajectory, Adam or step.
Synthetic frozen field calls and head VJPs are reported separately, never as
real E9 quality/evidence. Existing interfaces and risk sweeps are not rerun.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_original_objective_control import (OriginalArmField,build_control_graph,
    control_head_gradients,source_manifest)


def bind(path):
    p=Path(path).resolve();raw=p.read_bytes()
    return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def main(out):
    out=out.resolve();out.mkdir(exist_ok=False)
    import torch
    from utils.c010_arm_dual_executor import ArmVelocityResidual,arm_coordinates
    from utils.c010_arm_screen_gate import _parse_json
    tests=[];ad_calls=[0]
    def passed(name,**values):tests.append(dict(name=name,passed=True,**values))
    def reject(name,fn):
        try:fn()
        except ValueError as exc:passed(name,rejection=str(exc));return
        raise AssertionError('Missing rejection: '+name)
    class FrozenField(torch.nn.Module):
        def __init__(self):
            super().__init__()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(251025)
                self.encoder_ges=torch.nn.Module()
                self.encoder_ges.out=torch.nn.Linear(512,141)
            self.requires_grad_(False);self.eval();self.calls=0
        def forward(self,state,timesteps,**kw):
            self.calls+=1
            # A deterministic frozen surrogate, not an E9/model package or a
            # generated motion. Only the original output-affine hook is real.
            hidden=torch.sin(torch.arange(34*512,dtype=torch.float32).reshape(1,34,512)*.003)*.05
            gesture=self.encoder_ges.out(hidden)
            expression=torch.cos(torch.arange(34*51,dtype=torch.float32).reshape(1,34,51)*.007)*.02
            return torch.cat((gesture,expression),-1)
    parent=FrozenField();head=ArmVelocityResidual(512)
    saved_parent={k:v.detach().clone() for k,v in parent.state_dict().items()}
    saved_head={k:v.detach().clone() for k,v in head.state_dict().items()}
    def guard():
        assert all(not p.requires_grad and p.grad is None for p in parent.parameters())
        assert all(torch.equal(v,saved_parent[k]) for k,v in parent.state_dict().items())
        assert all(not m.training for m in parent.modules())
    e=SimpleNamespace(candidate=parent,residual=head,device=torch.device('cpu'),arm=torch.tensor(arm_coordinates()),
        _field_lock=threading.Lock(),_run_lock=threading.Lock(),_unchanged_parents=guard)
    field=OriginalArmField(e,origin='synthetic_fixture')
    motion=torch.sin(torch.arange(34*192,dtype=torch.float32).reshape(1,34,192)*.009)*.03
    semantic=torch.linspace(0.,1.,34,dtype=torch.float32)[None]
    stats=dict(aa_mean=torch.linspace(.01,.02,141),aa_std=torch.full((141,),.1),
               face_mean=torch.zeros(51),face_std=torch.full((51,),.2))
    features=dict(audio_emb=torch.zeros(1,34,128),person_id=torch.nn.functional.one_hot(torch.tensor([0]),30).float(),
        length=torch.tensor([34]),add_cond={'pretrain_aud_feat':torch.zeros(1,34,1024)},pe_type='pe_sinu')
    call=lambda seed=251701,sem=semantic,st=stats,feat=features:build_control_graph(
        field,feat,motion,sem,st,seed=seed,deadline=time.monotonic()+60)
    original_grad=torch.autograd.grad
    def grad(*a,**kw):ad_calls[0]+=1;return original_grad(*a,**kw)
    with (patch.object(torch.optim,'Adam',side_effect=AssertionError('No optimizer in graph verification')),
          patch.object(torch.autograd,'grad',side_effect=grad)):
        before=parent.calls
        reject('missing_semantic_rejected_before_field',lambda:call(sem=None))
        bad=dict(stats);bad.pop('face_std')
        reject('missing_face_std_rejected_before_field',lambda:call(st=bad))
        bad=dict(stats,aa_std=torch.full((141,),.001))
        reject('implicit_AA_refloor_rejected_before_field',lambda:call(st=bad))
        bad=copy.deepcopy(features);bad['audio_emb'].requires_grad_(True)
        reject('live_condition_graph_rejected_before_field',lambda:call(feat=bad))
        assert parent.calls==before
        rng=torch.random.get_rng_state().clone()
        unit=call()
        assert torch.equal(rng,torch.random.get_rng_state())
        expected={'loss_model_pred','loss_vel_rec','loss_temporal_tail','loss_acc_rec','loss_jerk_rec',
                  'loss_expression_vel','loss_expression_acc','loss_expression_jerk','loss_x0_rec'}
        assert set(unit.terms)==expected and set(unit.logs)==expected|{'final_loss'}
        assert unit.scalar.requires_grad and unit.scalar.dtype==torch.float32
        assert unit.receipt['field_calls']==1 and parent.calls-before==1
        assert not parent.encoder_ges.out._forward_hooks
        assert all(torch.isfinite(v) for v in unit.terms.values())
        assert abs(sum(unit.logs[k] for k in expected)-unit.logs['final_loss']) <= 1e-3+2e-5*unit.logs['final_loss']
        passed('full_original_nine_terms_live_scalar_one_field_no_optimizer',components=sorted(expected),loss=unit.logs['final_loss'])
        passed('private_prefix_noise_time_draws_leave_global_RNG_unchanged')
        # Compare the full original total with a tempting incorrect FM-only
        # surrogate on the SAME graph. No extra frozen field evaluation.
        total_bias=torch.autograd.grad(unit.scalar,head.layers[-1].bias,retain_graph=True)[0]
        primary_bias=torch.autograd.grad(unit.terms['loss_model_pred'],head.layers[-1].bias,retain_graph=True)[0]
        assert torch.isfinite(total_bias).all() and (total_bias-primary_bias).norm()>1e-6
        passed('auxiliary_terms_change_actual_head_signal_vs_primary_only',bias_gradient_difference=float((total_bias-primary_bias).norm()))
        readout=control_head_gradients((unit,))
        assert readout['gradient_L2']>0 and readout['vjp_calls']==1 and readout['field_calls']==1
        assert parent.calls-before==1 and all(p.grad is None for p in head.parameters())
        assert all(torch.equal(v,saved_head[k]) for k,v in head.state_dict().items())
        passed('same34392_head_has_finite_nonzero_original_gradient_without_parameter_writes',gradient_L2=readout['gradient_L2'])
        reject('control_graph_consumed_once_only',lambda:control_head_gradients((unit,)))
        base_calls=parent.calls
        a=call(seed=251702);b=call(seed=251703)
        assert parent.calls-base_calls==2
        pair_read=control_head_gradients((a,b))
        assert pair_read['vjp_calls']==1 and pair_read['field_calls']==2 and parent.calls-base_calls==2
        passed('multiple_control_draws_average_in_one_VJP_no_parent_recompute')
        reject('duplicate_graph_not_double_counted',lambda:control_head_gradients((a,a)))
        a=call(seed=251704,sem=torch.zeros_like(semantic));b=call(seed=251704,sem=torch.ones_like(semantic))
        assert b.logs['loss_x0_rec']>a.logs['loss_x0_rec']
        passed('archived_semantic_weighting_not_zero_filled_or_removed',sem0_huber=a.logs['loss_x0_rec'],sem1_huber=b.logs['loss_x0_rec'])
        # They are discarded unconsumed; no update and no automatic retry.
        del a,b
        field_before=parent.calls
        reject('expired_owner_deadline_prevents_field',lambda:build_control_graph(field,features,motion,semantic,stats,
            seed=251705,deadline=time.monotonic()-1))
        assert parent.calls==field_before
        passed('parents_head_and_hook_state_preserved')
    guard()
    assert all(torch.equal(v,saved_head[k]) for k,v in head.state_dict().items())
    assert all(p.grad is None for p in head.parameters())
    assert not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers','datasets') for n in sys.modules)
    result=dict(status='ORIGINAL_CONTROL_GRAPH_SYNTHETIC_CPU_PASS_NOT_RUNTIME_ADMISSION',passed=len(tests),tests=tests,
        source_bindings=source_manifest(),code_bindings=[bind(ROOT/'utils/c010_original_objective_control.py'),bind(Path(__file__))],
        actual_E9_model_calls=0,synthetic_frozen_field_forwards=parent.calls,synthetic_CPU_autodiff_calls=ad_calls[0],
        original_scalar_components=sorted(expected),trainable_head_parameters=sum(p.numel() for p in head.parameters()),
        real_bank_or_checkpoint_content_reads=0,real_generated_motion=0,optimizer_instances=0,optimizer_updates=0,
        CUDA_initialized=False,old_interfaces_or_risk_sweep_rerun=False,execution_ready=False,execution_enabled=False,
        actual_original_control_training_or_quality_validated=False,queued_actions=[])
    with (out/'offline_review_v1.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(dict(status=result['status'],passed=len(tests),synthetic_field_calls=parent.calls,
        synthetic_AD_calls=ad_calls[0],E9_calls=0,optimizer_updates=0),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'logs/c010_original_control_graph_20261025')
    main(p.parse_args().out)
