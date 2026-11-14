"""One new C7-only CPU scalar-graph check; no old suite or real model graph.

Uses one synthetic VJP over three shared scalar leaves and nine intermediate
weighted terms. Analytic expected value/derivatives are fixed independently.
No optimizer or parameters are updated. No data/checkpoint arrays are read.
"""
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'logs/c010_C7_loss_component_CPU_20261107_v1'


def bind(path):
    raw=path.read_bytes()
    return dict(path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def main():
    start=time.monotonic()
    OUT.mkdir(exist_ok=False)
    input_paths=[ROOT/'utils/c010_auxiliary_bundle_prepare_v1.py',
        ROOT/'utils/c010_auxiliary_bundle_real_backend_v1.py',
        ROOT/'assets/c010_owned_backend_v6.py',
        ROOT/'logs/c010_auxiliary_group_design_CPU_20261107_v1/design_v1.json']
    inputs=[bind(p) for p in input_paths]
    save('plan_v1.json',dict(status='C7_ONLY_SYNTHETIC_COMPONENT_CHECK',
        checks=['Shared-leaf analytic gradient, seven intermediate adjoints, and nine-term numeric logs.',
                'Nonfinite excluded term must be rejected before instance mutation.',
                'New component run entry must reject unconditionally.'],
        synthetic_VJP_budget=1,real_model_VJP_budget=0,updates=0,
        candidate_module=bind(ROOT/'utils/c010_auxiliary_group_c7_v1.py'),
        expected_selected_value=44600.,expected_original_value=61750.,
        expected_shared_leaf_gradient=[7800.,33400.,-14600.],
        independent_expected_values='Closed-form derivatives at x=1,y=2,z=-1, not the selected graph output.',
        original_inputs=inputs,no_legacy_suite_or_recovery_probe=True))
    results=[]
    try:
        import torch
        from utils import c010_auxiliary_group_c7_v1 as candidate
        torch.set_num_threads(1)
        assert not torch.cuda.is_initialized()
        design=json.loads(input_paths[-1].read_text(encoding='utf-8'))
        assert list(candidate.C7_TERMS)==design['recipes']['C7_group']
        contract=candidate.disabled_contract()
        assert not any(contract[k] for k in ('execution_enabled','training_authorized',
            'execution_ready','real_backend_implemented','real_loss_graph_verified'))
        x,y,z=[torch.tensor(v,dtype=torch.float32,requires_grad=True) for v in (1.,2.,-1.)]
        # Explicit toy quadratics; these are not the project's physical loss functions.
        terms=dict(loss_model_pred=1000*(x+2*y-z)**2,
            loss_vel_rec=1000*(2*x-y+z)**2,
            loss_temporal_tail=250*(x-3*y+2*z)**2,
            loss_acc_rec=500*(x+y+z)**2,
            loss_jerk_rec=100*(-x+2*y+2*z)**2,
            loss_expression_vel=1000*(x-y)**2,
            loss_expression_acc=500*(y-z)**2,
            loss_expression_jerk=100*(x+z)**2,
            loss_x0_rec=100*(3*x+y-2*z)**2)
        original_names=tuple(terms)
        total=terms[original_names[0]]
        for name in original_names[1:]: total=total+terms[name]
        assert float(total.detach())==61750.
        logs={name:float(value.detach()) for name,value in terms.items()}
        original_logs=dict(logs); identities={name:id(value) for name,value in terms.items()}
        trainer=SimpleNamespace(final_loss=total,loss_terms=terms)
        selected_logs=candidate.apply_after_original_losses(trainer,logs)
        assert float(trainer.final_loss.detach())==44600.
        grads=torch.autograd.grad(trainer.final_loss,(x,y,z)+tuple(terms.values()),allow_unused=True)
        leaf_grad=[float(v) for v in grads[:3]]
        assert leaf_grad==[7800.,33400.,-14600.]
        term_adjoints={name:None if value is None else float(value)
                       for name,value in zip(original_names,grads[3:])}
        assert term_adjoints=={'loss_model_pred':1.,'loss_vel_rec':1.,
            'loss_temporal_tail':None,'loss_acc_rec':1.,'loss_jerk_rec':1.,
            'loss_expression_vel':1.,'loss_expression_acc':1.,
            'loss_expression_jerk':1.,'loss_x0_rec':None}
        assert logs==original_logs and all(selected_logs[n]==v for n,v in logs.items())
        assert selected_logs['original_final_loss']==61750. and selected_logs['final_loss']==44600.
        assert identities=={n:id(v) for n,v in terms.items()} and trainer.loss_terms is terms
        assert all(v.grad is None for v in (x,y,z))
        assert [float(v.detach()) for v in (x,y,z)]==[1.,2.,-1.]
        results.append(dict(check='shared_scalar_graph_and_instance_selection',passed=True,
            original_total=61750.,selected_total=44600.,shared_leaf_gradient=leaf_grad,
            intermediate_adjoints=term_adjoints,all_nine_logged=True,terms_and_leaf_values_unchanged=True))
        bad=dict(terms);bad['loss_x0_rec']=torch.tensor(float('nan'),dtype=torch.float32,requires_grad=True)
        bad_total=bad[original_names[0]]
        for name in original_names[1:]: bad_total=bad_total+bad[name]
        invalid=SimpleNamespace(final_loss=bad_total,loss_terms=bad)
        try:
            candidate.apply_after_original_losses(invalid,{})
        except ValueError as exc:
            assert 'finite' in str(exc)
            assert invalid.final_loss is bad_total
            results.append(dict(check='excluded_nonfinite_term_rejected_before_mutation',passed=True,error=str(exc)))
        else: raise AssertionError('Excluded NaN silently accepted')
        try:
            candidate.run()
        except RuntimeError as exc:
            assert 'C7_COMPONENT_ONLY' in str(exc)
            results.append(dict(check='execution_entry_always_closed',passed=True,error=str(exc)))
        else: raise AssertionError('Dormant run entry accepted')
        assert not torch.cuda.is_initialized()
        assert all(bind(Path(v['path']))==v for v in inputs)
        assert not any(name in sys.modules for name in ('models','trainers'))
        save('result_v1.json',dict(status='PASS_NEW_C7_SYNTHETIC_COMPONENT_ONLY',checks=results,
            disabled_contract=contract,synthetic_VJP_calls=1,real_model_VJP_calls=0,
            model_calls=0,updates=0,optimizer_constructions=0,new_generation=0,
            new_motion_measurements=0,new_quality_scores=0,arrays_or_weights_loaded=0,
            CUDA_initialized=False,elapsed_seconds=time.monotonic()-start))
        save('completion_v1.json',dict(status='COMPLETE_COMPONENT_NOT_REAL_BACKEND',
            input_bindings=inputs,inputs_unchanged=True,
            output_bindings=[bind(OUT/'plan_v1.json'),bind(OUT/'result_v1.json')],
            implementation=bind(ROOT/'utils/c010_auxiliary_group_c7_v1.py'),
            verifier=bind(Path(__file__)),training_authorized=False,queue=[]))
        print(json.dumps(dict(status='PASS_NEW_C7_SYNTHETIC_COMPONENT_ONLY',checks=len(results),
            synthetic_VJP_calls=1,real_model_VJP_calls=0,updates=0,model_calls=0,
            CUDA_initialized=False,elapsed_seconds=time.monotonic()-start)))
    except Exception as exc:
        save('failure_v1.json',dict(status='STOP_NO_AUTOMATIC_RETRY',checks_completed=results,
            error_type=type(exc).__name__,error=str(exc),elapsed_seconds=time.monotonic()-start))
        raise


if __name__=='__main__':
    main()
