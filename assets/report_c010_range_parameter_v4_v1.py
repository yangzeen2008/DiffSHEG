"""Read completed five-VJP evidence and close native identities, CPU-only.

No gradients, models, labels, coefficient choice or parameter direction applied.
"""
import ctypes
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_c010_forearm_range_parameter_v4 as R
from utils.c010_es_owned_process import file_binding,bounded_json,require,Identity,WindowsJob


def main(folder):
    import numpy as np
    root=Path(folder).resolve()/'actual_run';p=R.load(root.parent/'enabled_protocol_v4.json')
    c=R.read(root/'completion_v1.json');w=R.read(root/'worker_result_v1.json');life=R.read(root/'lifecycle_v1.json');f=R.read(root/'forward_complete_v1.json')
    require(c['status']=='ONE_W544_TRAIN_SOURCE_RANGE_PARAMETER_DIRECTION_COMPLETE_NOT_QUALITY_OR_TRAINING'
        and c['fields']==5600 and c['model_VJPs']==5 and c['updates']==0,'Only completed fixed five-VJP evidence')
    for b in c['bindings']:require(file_binding(b['path'])==b,'Exact completed evidence bytes')
    require(life['failure'] is None and life['resources_closed'] and w['all_states_unchanged']
        and f['loader_grad_mode'] is False and f['explicit_grad_mode'] is f['all_scalars_require_grad'] is f['same_point_forward_exact'] is True,'Actual repaired graph and immutable state')
    token=R.read(root/'owner_token_v1.json');exit=R.read(root/'worker_owner_receipt_v1.json')
    require(exit['return_code']==0 and exit['failure'] is None and not exit['kernel_job_remaining'],'Normal native worker exit')
    alive={'owner':Identity(**token['owner']).alive(),'worker':Identity(**exit['child']).alive()};require(not any(alive.values()),'Original process identities gone')
    try:job=WindowsJob(token['job_name'],open_existing=True)
    except ValueError:
        error=ctypes.get_last_error();require(error==2,'Original kernel Job destroyed')
    else:
        try:raise AssertionError('Original Job still exists')
        finally:job.close()
    require(file_binding(w['derivatives_binding']['path'])==w['derivatives_binding'],'Exact raw parameter derivative arrays')
    with np.load(w['derivatives_binding']['path'],allow_pickle=False) as z:
        grads={k:[z[k+'_'+b].astype(np.float64) for b in ('DC','AC')] for k in R.OBS}
    norm=lambda arrays:math.sqrt(math.fsum(float(x*x) for a in arrays for x in a.flat))
    norms={k:dict(DC=norm(v[:1]),AC=norm(v[1:]),all=norm(v)) for k,v in grads.items()}
    g=grads['range'];rows={'forearms':[6,7,8,18,19,20],'right_hand':[9,10,11],'nonforearm':[i for i in range(24) if i not in (6,7,8,18,19,20)]}
    locality={}
    for block,a in zip(('DC','AC'),g):
        total=float(np.sum(a*a));locality[block]={name:dict(gradient_L2=float(np.linalg.norm(a[ids])),squared_norm_fraction=None if total==0 else float(np.sum(a[ids]*a[ids]))/total) for name,ids in rows.items()}
    cosine={}
    for name,arrays in grads.items():
        d=norms['range']['all']*norms[name]['all'];cosine[name]=None if d==0 else math.fsum(float(a)*float(b) for x,y in zip(g,arrays) for a,b in zip(x.flat,y.flat))/d
    report=dict(status=c['status'],source=p['source']['clip'],window_indices=p['source']['window_indices'],noise_seed=p['noise_seed'],endpoint_step=544,
        actual_fields=5600,model_VJPs=5,updates=0,optimizer_instances=0,training_label_file_reads=1,development_label_file_reads=0,sealed_label_file_reads=0,
        scalar_values=f['scalar_values'],parameter_gradient_norms=norms,directions=c['directions'],range_gradient_parameter_row_locality=locality,
        range_to_metric_gradient_cosines=cosine,parameter_row_order='Canonical right arm four joints then left arm, each xyz; local parameter rows, not world-space joints',
        slope_units='Metric units per unit parameter L2 along negative raw range gradient; no step applied',
        interpretation='One fixed training source and FP32 local derivatives only. No finite update, robust sign certificate, deployment quality or universal target rejection.',
        same_point_forward_exact=True,all_scalar_graphs_live=True,all_states_unchanged=True,
        owner_seconds=life['owner_seconds'],peak_job_RSS_bytes=life['peak_job_RSS_bytes'],peak_GPU_allocated_bytes=w['peak_GPU_allocated_bytes'],peak_GPU_reserved_bytes=w['peak_GPU_reserved_bytes'],
        resources_closed=True,original_process_identities_alive=alive,kernel_job_open_error=error,
        coefficient_selected=False,quality_evaluated=False,default_promotion=False,automatic_retry=False,queued_actions=[])
    bounded_json(root.parent/'report_metrics_v1.json',report)
    bounded_json(root.parent/'final_handoff_v1.json',dict(status=c['status'],report_binding=file_binding(root.parent/'report_metrics_v1.json'),source_binding=file_binding(__file__),
        actual_fields=5600,model_VJPs=5,updates=0,all_states_unchanged=True,resources_closed=True,original_process_identities_alive=alive,kernel_job_open_error=error,
        bindings=[file_binding(root/n) for n in ('completion_v1.json','worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json','generation_receipt_v1.json','forward_complete_v1.json','parameter_derivatives_v1.npz','endpoint_observations_v1.npz','worker_owner_receipt_v1.json')],
        coefficient_selected=False,quality_evaluated=False,default_promotion=False,automatic_retry=False,queued_actions=[]))
    require('torch' not in sys.modules,'CPU-only saved derivative report')
    print(dict(status=report['status'],owner_seconds=life['owner_seconds'],resources_closed=True,directions=report['directions']))


if __name__=='__main__':
    require(len(sys.argv)==2,'One completed attempt folder required');main(sys.argv[1])
