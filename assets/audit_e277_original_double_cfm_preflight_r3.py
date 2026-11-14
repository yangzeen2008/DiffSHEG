# -*- coding: utf-8 -*-
"""CPU author review: complete metrics + fixed raw samples, no full-map export."""
from pathlib import Path
import ctypes,json,math,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e277_original_double_cfm_preflight_v1 as p


def not_live(row):
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong];k.OpenProcess.restype=ctypes.c_void_p
    k.GetProcessTimes.argtypes=[ctypes.c_void_p]+[ctypes.POINTER(ctypes.c_ulonglong)]*4;k.GetProcessTimes.restype=ctypes.c_int
    k.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong)];k.GetExitCodeProcess.restype=ctypes.c_int
    k.CloseHandle.argtypes=[ctypes.c_void_p];k.CloseHandle.restype=ctypes.c_int
    h=k.OpenProcess(0x1000,False,row['pid'])
    if not h:
        error=ctypes.get_last_error();p.require(error==87,'Absent original PID, not access error');return dict(pid=row['pid'],absent=True,native_error=error)
    try:
        birth,ex,kernel,user=[ctypes.c_ulonglong() for _ in range(4)];code=ctypes.c_ulong()
        p.require(k.GetProcessTimes(h,ctypes.byref(birth),ctypes.byref(ex),ctypes.byref(kernel),ctypes.byref(user)) and k.GetExitCodeProcess(h,ctypes.byref(code)),'Native original identity/exit observation')
        p.require(birth.value!=row['native_birth_100ns'] or code.value!=259,'Original worker no longer running')
        return dict(pid=row['pid'],observed_birth=birth.value,original_birth=row['native_birth_100ns'],exit_code=code.value,original_worker_live=False)
    finally:p.require(k.CloseHandle(h),'Observation handle closed')


def main():
    protocol=p.load('protocol_v1.json');outcome=p.load('actual_outcome_v1.json')
    source=p.snapshot('assets/audit_e277_original_double_cfm_preflight_r3.py')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    p.require(outcome['status']=='PASS_TWO_ORIGINAL_CASE_DOUBLE_CFM_CUDA_PREFLIGHT' and not outcome['errors'] and len(outcome['results'])==2,'Complete actual original case preflight')
    cleanup=outcome['owned_cleanup'];p.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and not cleanup['failure_facts'],'Owned native Job empty/closed')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    p.require('torch' not in sys.modules,'CPU author review does not import Torch')
    material={x['role']:x['binding']['path'] for x in protocol['materials']}
    config=json.loads((ROOT/material['config']).read_bytes());prefix_frames=int(config['fm_prefix_frames'])
    p.require(prefix_frames==20 and config['fm_prefix_unconditional_prob']==.2 and config['fm_prefix_context_noise_std']==.02,'Actual original bound CFM configuration')
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    summaries=[];processes=[]
    for i,case in enumerate(protocol['order']):
        row=outcome['results'][i];actual=p.load('worker_'+case+'_result.json')
        p.require(row['case']==actual['case']==case and all(row[k]==v for k,v in actual.items()),'Exact standalone worker outcome reproduced in parent')
        p.require(row['parent_popen_close']['physical_handle_closed'] and row['parent_popen_close']['primary_failure'] is None,'Original Popen physical close')
        processes.append(not_live(row));p.require(row['state_hash_before']==row['state_hash_after']==protocol['derived_float64_encoder_sha256'] and row['roundtrip_encoder_hash']==p.ENCODER,'Full actual double/source state restoration')
        p.require(row['all_original_state_and_RNG_modes_restored'] and row['optimizer_updates']==0,'Full actual state/RNG/mode receipts')
        p.require(p.snapshot(row['raw_binding']['path'])['binding']==row['raw_binding'],'Complete raw array binding')
        with np.load(ROOT/row['raw_binding']['path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
        expected={f'noise_w{w}_{key}_{mode}' for w in range(5) for key in ('img','noise_for_gt') for mode in ('reference','actual')}
        expected |= {mode+'_'+key for mode in ('eager','nonreentrant_recompute') for key in ('prediction','target','flow_time','prefix_gt','prefix_mask')}
        expected |= {'timefeature_'+n for n in ('time_embed','encoder_exp.time_embed','encoder_ges.time_embed')}|{'sample_eager','sample_recompute'}
        p.require(set(arrays)==expected and len(arrays)==35 and all(np.isfinite(x).all() for x in arrays.values()),'All35 raw finite arrays complete')
        for w in range(5):
            for key in ('img','noise_for_gt'):
                a=arrays[f'noise_w{w}_{key}_actual'];b=arrays[f'noise_w{w}_{key}_reference']
                p.require(a.shape==b.shape==(1,34,192) and b.dtype==np.float32,'All CUDA original float32 noise payloads')
                p.require(a.dtype==(np.float64 if key=='img' else np.float32) and np.array_equal(a,b.astype(a.dtype)),'Every actual CUDA draw value exactly preserved before promotion')
        for r in row['noise_boundary_records']:
            p.require(r['seed']==144123+r['window'] and r['CUDA_factory_values_exact'] and r['CUDA_RNG_exact'] and r['CPU_RNG_exact'],'Actual CUDA RNG observations')
            p.require(r['prefix_gradient_nonzero']==(0 if r['window']==0 else 3840) and r['prefix_double_values_exact'],'Cold/live prefix ownership')
        for key in ('prediction','target','flow_time','prefix_gt','prefix_mask'):
            a,b=arrays['eager_'+key],arrays['nonreentrant_recompute_'+key]
            p.require(a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),'All original field/prefix/time bytes equal: '+key)
        p.require(arrays['eager_prediction'].shape==arrays['eager_target'].shape==(4,34,192) and arrays['eager_prediction'].dtype==np.float64 and arrays['eager_target'].dtype==np.float32,'Actual mixed CFM prediction/target precision')
        p.require(arrays['eager_flow_time'].dtype==np.float32 and arrays['eager_flow_time'].shape==(4,) and np.all((arrays['eager_flow_time']>=0)&(arrays['eager_flow_time']<=1)),'Original continuous CFM times')
        mask=arrays['eager_prefix_mask'].all(-1);known=mask.sum(1)
        p.require(arrays['eager_prefix_mask'].dtype==np.bool_ and set(known.tolist()) <= {0,prefix_frames},'Actual original configured0/20 training prefix policy')
        # Recompute actual main prediction loss using all raw field coordinates.
        errors=(arrays['eager_prediction']-arrays['eager_target'])**2
        free=(~mask).astype(np.float64);per_frame=errors.mean(-1);main=1000*float(((per_frame*free).sum(1)/free.sum(1)).mean())
        p.require(np.isclose(main,row['records'][0]['losses']['loss_model_pred'],rtol=1e-14,atol=1e-10),'All-coordinate raw CFM main loss arithmetic')
        terms={'loss_model_pred','loss_vel_rec','loss_temporal_tail','loss_acc_rec','loss_jerk_rec','loss_expression_vel','loss_expression_acc','loss_expression_jerk','loss_x0_rec'}
        for record in row['records']:
            losses=record['losses'];p.require(set(losses)==terms|{'final_loss'} and all(math.isfinite(v) for v in losses.values()),'All9 actual enabled terms present')
            p.require(np.isclose(sum(losses[k] for k in terms),losses['final_loss'],rtol=1e-14,atol=1e-10),'Actual full term total')
            p.require(record['known_frames_per_row']==known.tolist(),'Original actual mask counts')
            bn=[x for x in record['BN_buffer_changes'] if x['counter_increment'] is not None]
            p.require(bn and all(x['counter_increment']==1 for x in bn),'Main BN counter once in each pass')
        p.require(row['records'][0]['losses']==row['records'][1]['losses'],'All actual full CFM terms exactly paired')
        metrics=row['per_parameter_comparisons'];layout=row['raw_sample_layout']
        p.require(len(metrics)==len(layout)==len({x['name'] for x in metrics})==552,'Complete actual parameter/name/sample coverage')
        count=offset=over=sample_over=bitwise=0;maximum=0.
        for m,l in zip(metrics,layout):
            n=int(np.prod(m['shape']));count+=n;indices=sorted(set(k*(n-1)//7 for k in range(8)))
            p.require(l==dict(name=m['name'],shape=m['shape'],start=offset,count=len(indices),indices=indices,gradient_None=False) and m['coordinates']==n and not m['both_None'],'All fixed sample coordinates and full metric coverage')
            a=arrays['sample_eager'][offset:offset+len(indices)];b=arrays['sample_recompute'][offset:offset+len(indices)];error=np.abs(a-b)
            bad=int(np.count_nonzero(error>protocol['gradient_atol']+protocol['gradient_rtol']*np.abs(a)))
            p.require(bad<=m['over_tolerance'] and float(error.max())<=m['max_abs_diff'],'Each raw gradient sample matches whole-map metric')
            p.require(0<=m['over_tolerance']<=m['different_coordinates']<=n and m['bitwise_equal']==(m['different_coordinates']==0),'Every full metric consistent')
            over+=m['over_tolerance'];sample_over+=bad;maximum=max(maximum,m['max_abs_diff']);bitwise+=m['bitwise_equal'];offset+=len(indices)
        p.require(count==row['parameter_coordinates']==156042224 and over==row['over_tolerance']==0 and maximum==row['max_abs_gradient_difference']==0 and bitwise==row['bitwise_equal_parameter_gradient_count']==552,'All full-map metrics reproduced')
        p.require(arrays['sample_eager'].dtype==arrays['sample_recompute'].dtype==np.float64 and arrays['sample_eager'].shape==arrays['sample_recompute'].shape==(offset,) and sample_over==0,'All fixed double gradient samples reviewed')
        p.require(row['actual_counts']==dict(joint=3,audio=3,expression=3,gesture=3),'Actual three real fields')
        summaries.append(dict(case=case,arrays=35,parameter_tensors=552,parameter_coordinates=count,bitwise_equal_parameters=bitwise,max_abs_diff=maximum,
            fixed_gradient_coordinates=offset,raw_gradient_values=offset*2,raw_CFM_main_loss=main,actual_full_loss=row['records'][0]['losses']['final_loss'],known_frames=known.tolist(),worker_absent=True))
    for r in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=r['binding'],identity=r['identity']))
    review=dict(status='AUTHOR_REVIEW_PASS_ORIGINAL_DOUBLE_CFM_CUDA_PREFLIGHT_WITH_METADATA_CORRECTION',protocol_prose_mismatch={'field':'original_CFM_prefix_policy','incorrect_fallback_label':24,'actual_byte_bound_config_and_executed_prefix':20,'actual_GPU_computation_changed':False,'correction':'Frozen prose label was inaccurate. Exact config/source/mask/random/loss computations are reviewed under original20 contract, failure record retained.'},independent_review=False,author_review_source=source['binding'],
        protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],actual_outcome_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],
        cases=summaries,owned_worker_exit_observations=processes,total_raw_arrays=70,total_raw_gradient_values=sum(x['raw_gradient_values'] for x in summaries),
        review_scope='All raw arrays/CFM main loss/complete metrics + fixed samples; full156M parameter maps not exported or independently recomputed, actual auxiliaries recorded by real trainer',
        optimizer_updates=0,training_authorized=False,original_full_four_window_gate='0/2 unchanged',quality='NOT_EVALUATED',next='Budget and implement fresh full four-window rollout diagnostics')
    print(json.dumps(dict(status=review['status'],binding=p.save('author_review_v1.json',review)),ensure_ascii=False))


if __name__=='__main__':main()
