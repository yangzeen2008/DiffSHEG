"""Read completed left-cost attempt only; independent dual NNLS and native exit."""
import argparse
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import nnls

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_c010_left_block_parameter_v1 as R
from utils.c010_es_owned_process import require,bounded_json,file_binding,Identity,WindowsJob


def main(root):
    root=Path(root).resolve();actual=root/'actual_run';p=R.load(root/'enabled_protocol_v1.json')
    token=R.read(actual/'owner_token_v1.json');receipt=R.read(actual/'worker_owner_receipt_v1.json')
    completion=R.read(actual/'completion_v1.json');w=R.read(actual/'worker_result_v1.json');life=R.read(actual/'lifecycle_v1.json')
    require(completion['resources_closed'] and life['resources_closed'] and not life['remaining_job_PIDs'] and life['failure'] is None,'Completed owned lifecycle')
    alive={name:Identity(**ident).alive() for name,ident in [('owner',token['owner']),('worker',receipt['child'])]}
    require(not any(alive.values()) and receipt['return_code']==0,'Exact owner/worker identities exited')
    job=WindowsJob.__new__(WindowsJob);error=None
    try:
        job=WindowsJob(token['job_name'],open_existing=True)
    except ValueError as exc:
        require(str(exc).endswith(': 2'),'Job absent with ERROR_FILE_NOT_FOUND')
        error=2
    else:
        job.close();raise ValueError('Owned Job still exists')
    require(w['fields']==2400 and w['model_parameter_VJPs']==1 and w['all_states_unchanged'] and w['committed_updates']==w['parameter_perturbations']==0,'One immutable exact2400-field VJP')
    for b in p['source_bindings']:require(file_binding(b['path'])==b,'Original frozen sources preserved')
    bindings=[file_binding(actual/n) for n in ('owner_token_v1.json','worker_owner_receipt_v1.json','lifecycle_v1.json','completion_v1.json')]
    bounded_json(root/'native_exit_audit_v1.json',dict(status='LEFT_PARAMETER_COMPLETE_NATIVE_EXIT_AND_SOURCES_PASS',resources_closed=True,
        original_process_identities_alive=alive,kernel_job_open_error=error,fields=w['fields'],committed_updates=0,
        frozen_source_count=len(p['source_bindings']),source_bindings=bindings))
    readback=R.read(actual/'CPU_readback_v1.json');projection=readback['projection']
    if projection is None:
        bounded_json(root/'independent_joint_geometry_v1.json',dict(status='NO_JOINT_DIRECTION_AUDIT_BECAUSE_FINITE_WITNESS_NOT_SUPPORTED',
            readback_binding=file_binding(actual/'CPU_readback_v1.json'),new_model_calls=0,new_AD=0,committed_updates=0))
        return
    flatten=lambda blocks:np.concatenate([a.astype(np.float64).ravel() for a in blocks])
    def gradient(binding):
        require(file_binding(binding['path'])==binding,'Gradient intact')
        with np.load(binding['path'],allow_pickle=False) as z:return flatten([z[k] for k in ('DC','AC')])
    left=gradient(w['gradient_binding']);right=gradient(p['right_parameter_gradient_binding'])
    with np.load(p['old_parameter_gradients_binding']['path'],allow_pickle=False) as z:
        old={name:flatten([z[name+'_'+k] for k in ('DC','AC')]) for name in R.OBS}
    g=old['range'];u=-g;n=np.stack([right/np.linalg.norm(right),left/np.linalg.norm(left)])
    multipliers,residual_norm=nnls(n.T,u);independent=u-n.T@multipliers
    candidate=independent/np.linalg.norm(independent)
    b=projection['direction_binding'];require(b is not None,'No five-benefit candidate to verify')
    saved=gradient(b);difference=float(np.linalg.norm(saved-candidate))
    require(difference<1e-12 and np.max(n@independent)<1e-12,'Independent dual NNLS agrees with frozen KKT direction')
    slopes={**{k:float(v@saved) for k,v in old.items()},'right_arm40_50_amplitude_error':float(right@saved),'left_arm40_50_amplitude_error':float(left@saved)}
    require(all(slopes[k]<0 for k in R.OBS),'Saved joint direction retains all five first-order benefits')
    payload=dict(status='INDEPENDENT_DUAL_NNLS_CONFIRMS_JOINT_TWO_COST_FIRST_ORDER_DIRECTION',
        saved_direction_difference_L2=difference,dual_NNLS_multipliers=multipliers.tolist(),dual_residual_norm=float(residual_norm),
        unit_direction_slopes=slopes,range_descent_retained_fraction=-slopes['range']/float(np.linalg.norm(g)),
        normal_cosine=float(n[0]@n[1]),normal_Gram_condition=float(np.linalg.cond(n@n.T)),
        new_model_calls=0,new_AD=0,new_target_archive_parses=0,committed_updates=0,
        finite_joint_direction_evaluated=False,full_native14_nonregression_established=False,training_admitted=False,
        source_bindings=[file_binding(__file__),file_binding(actual/'CPU_readback_v1.json'),w['gradient_binding'],p['right_parameter_gradient_binding'],p['old_parameter_gradients_binding'],b])
    bounded_json(root/'independent_joint_geometry_v1.json',payload)
    print(dict(status=payload['status'],range_descent_retained_fraction=payload['range_descent_retained_fraction'],resources_closed=True))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);main(a.parse_args().root)
