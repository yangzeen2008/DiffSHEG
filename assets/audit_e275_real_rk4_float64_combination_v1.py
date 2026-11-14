# -*- coding: utf-8 -*-
"""CPU author review of original eight-direction float64 RK4 combination and raw sample sums."""
from pathlib import Path
import ctypes,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e275_real_rk4_float64_combination_v1 as p


def not_live(r):
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong];k.OpenProcess.restype=ctypes.c_void_p
    k.GetProcessTimes.argtypes=[ctypes.c_void_p]+[ctypes.POINTER(ctypes.c_ulonglong)]*4;k.GetProcessTimes.restype=ctypes.c_int
    k.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong)];k.GetExitCodeProcess.restype=ctypes.c_int
    k.CloseHandle.argtypes=[ctypes.c_void_p];k.CloseHandle.restype=ctypes.c_int
    h=k.OpenProcess(0x1000,False,r['pid'])
    if not h:
        error=ctypes.get_last_error();p.require(error==87,'Absent original PID, not access error');return dict(pid=r['pid'],absent=True,native_error=error)
    try:
        birth,exit,kernel,user=[ctypes.c_ulonglong() for i in range(4)];code=ctypes.c_ulong()
        p.require(k.GetProcessTimes(h,ctypes.byref(birth),ctypes.byref(exit),ctypes.byref(kernel),ctypes.byref(user)) and k.GetExitCodeProcess(h,ctypes.byref(code)),'Exact native observation')
        p.require(birth.value!=r['native_birth_100ns'] or code.value!=259,'Original worker not live')
        return dict(pid=r['pid'],original_birth=r['native_birth_100ns'],observed_birth=birth.value,exit_code=code.value,original_worker_live=False)
    finally:p.require(k.CloseHandle(h),'Observation handle closed')


def main():
    source=p.snapshot('assets/audit_e275_real_rk4_float64_combination_v1.py');raw=[p.snapshot(x.relative_to(ROOT).as_posix()) for x in sorted(p.OUT.iterdir()) if x.is_file()]
    protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json');r=p.load('worker_float64_result.json')
    for row in protocol['sources']+protocol['materials']+protocol['protected']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    p.require(o['status']==r['status']=='COMPLETE_REAL_RK4_FLOAT64_WEIGHTED_COMBINATION' and not o['errors'] and len(o['results'])==1,'Actual bounded weighted computation complete')
    c=o['owned_cleanup'];a=o['results'][0];p.require(c['job_empty'] and c['job_close']['closed'] and not c['failure_facts'] and a['parent_popen_close']['physical_handle_closed'] and a['parent_popen_close']['primary_failure'] is None,'Original owned resources physically closed')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    p.require('torch' not in sys.modules,'CPU-only author review')
    material={x['role']:x['binding']['path'] for x in protocol['materials']};p.require(p.snapshot(r['artifact_binding']['path'])['binding']==r['artifact_binding'],'Complete raw array binding')
    with np.load(ROOT/r['artifact_binding']['path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    with np.load(ROOT/material['seed_package'],allow_pickle=False) as z:seeds={k:z[k].copy() for k in z.files}
    with np.load(ROOT/material['original_component_package'],allow_pickle=False) as z:original={k:z[k].copy() for k in protocol['components']}
    with np.load(ROOT/material['point_reference'],allow_pickle=False) as z:point={k:z[k].copy() for k in ('input_noise32','timefeature_time_embed','timefeature_encoder_exp.time_embed','timefeature_encoder_ges.time_embed')}
    with np.load(ROOT/material['previous_float64_output'],allow_pickle=False) as z:previous={k:z[k].copy() for k in ('normal_output','checkpoint_output','initial_noise_normal32','initial_noise_checkpoint32','rk4_grid32','expected_model_times32','timefeature_times32','timefeature_time_embed','timefeature_encoder_exp.time_embed','timefeature_encoder_ges.time_embed')}
    old=json.loads((ROOT/material['float32_combination_result']).read_bytes());order=protocol['VJP_order'];trace_labels=['normal','checkpoint']+order
    features={'timefeature_time_embed','timefeature_encoder_exp.time_embed','timefeature_encoder_ges.time_embed'}
    expected_keys=features|{'normal_output','checkpoint_output','initial_noise_normal32','initial_noise_checkpoint32','rk4_grid32','expected_model_times32','timefeature_times32'}|{'seed_'+n for n in order}|{'trace_'+n for n in trace_labels}|{'sample_'+n for n in order+['reference']}
    p.require(set(arrays)==expected_keys and len(arrays)==40 and all(np.isfinite(v).all() for v in arrays.values()),'All40 finite raw arrays')
    p.require(arrays['normal_output'].shape==arrays['checkpoint_output'].shape==(1,34,192) and arrays['normal_output'].dtype==arrays['checkpoint_output'].dtype==np.float64 and arrays['normal_output'].tobytes()==arrays['checkpoint_output'].tobytes(),'Full normal/checkpoint byte parity')
    for key,value in previous.items():p.require(arrays[key].dtype==value.dtype and arrays[key].shape==value.shape and arrays[key].tobytes()==value.tobytes(),'Every previous forward/noise/grid/feature byte reproduced: '+key)
    p.require(order==['joint']+protocol['components'] and set(seeds)==set(order) and protocol['coefficient']==.125,'Original fixed order/coefficient')
    for name in order:p.require(seeds[name].dtype==np.float64 and seeds[name].shape==(1,30,192) and np.array_equal(seeds[name],arrays['seed_'+name]),'Exact frozen float64 seed: '+name)
    for name in protocol['components']:p.require(original[name].dtype==np.float32 and np.array_equal(seeds[name],original[name].astype(np.float64)),'Original component values unchanged: '+name)
    joint=seeds[protocol['components'][0]].copy()*.125
    for name in protocol['components'][1:]:joint+=seeds[name]*.125
    p.require(np.array_equal(joint,seeds['joint']),'All fulljoint seed coordinates independently summed')
    for key in ('initial_noise_normal32','initial_noise_checkpoint32'):p.require(arrays[key].dtype==np.float32 and arrays[key].tobytes()==point['input_noise32'].tobytes(),'Original actual first noise bytes')
    grid=arrays['rk4_grid32'];p.require(grid.dtype==np.float32 and grid.shape==(51,) and grid[0]==1 and grid[-1]==0 and np.all(np.diff(grid)<0),'Original timegrid')
    times=[]
    for tc,tn in zip(grid[:-1],grid[1:]):
        tc=float(tc);tn=float(tn);dt=tn-tc;times.extend(float(np.float32(t)*np.float32(1000.)) for t in (tc,tc+.5*dt,tc+.5*dt,tn))
    times=np.asarray(times,dtype=np.float32);p.require(np.array_equal(times,arrays['expected_model_times32']),'All200 original RK4 model times derived')
    for label in trace_labels:
        p.require(arrays['trace_'+label].dtype==np.float32 and np.array_equal(arrays['trace_'+label],times if label in ('normal','checkpoint') else times[::-1]),'Every complete real replay schedule')
        p.require(r['input_dtype_traces'][label]==(['torch.float32']+['torch.float64']*199 if label in ('normal','checkpoint') else ['torch.float64']*199+['torch.float32']),'Original retained input dtype schedule')
    unique=np.unique(times);p.require(np.array_equal(unique,arrays['timefeature_times32']) and len(unique)==r['unique_timefeature_points'],'Every actual distinct timefeature')
    first=int(np.flatnonzero(unique==1000.)[0])
    for key in features:p.require(arrays[key].dtype==np.float32 and arrays[key].shape==(len(unique),point[key].shape[1]) and arrays[key][first:first+1].tobytes()==point[key].tobytes(),'Allfeature shapes/firstpoint exact payload')
    rows=r['per_parameter_comparisons'];p.require(len(rows)==len({x['name'] for x in rows})==552,'All552 actual parameter rows');total=0
    for row in rows:
        count=int(np.prod(row['shape']));total+=count
        if not row['joint_None'] and not row['reference_None']:
            p.require(row['coordinates']==count and 0<=row['over_tolerance']<=row['different_coordinates']<=count,'All metric coverage')
            for key in ('joint_L2','reference_L2','diff_L2','max_abs_diff'):p.require(np.isfinite(row[key]) and row[key]>=0,'Finite actual norm/difference metric')
            p.require(np.isfinite(row['dot_product']),'Finite cross-product')
            for e in row['first_failures']:p.require(0<=e['flat_index']<count and e['allowed']==protocol['gradient_atol']+protocol['gradient_rtol']*abs(e['reference']) and e['abs_diff']==abs(e['joint']-e['reference'])>e['allowed'],'Full-map saved example arithmetic')
    j=sum(x.get('joint_L2',0.)**2 for x in rows)**.5;ref=sum(x.get('reference_L2',0.)**2 for x in rows)**.5;diff=sum(x.get('diff_L2',0.)**2 for x in rows)**.5;dot=sum(x.get('dot_product',0.) for x in rows)
    summary=dict(parameter_tensor_count=552,total_parameter_coordinates=total,over_tolerance_coordinates=sum(x.get('over_tolerance',0) for x in rows),over_tolerance_parameters=sum(x.get('over_tolerance',0)>0 for x in rows),different_coordinates=sum(x.get('different_coordinates',0) for x in rows),topology_failures=sum(x['joint_None']!=x['reference_None'] for x in rows),max_abs_diff=max(x.get('max_abs_diff',0.) for x in rows),joint_gradient_L2=j,reference_gradient_L2=ref,difference_L2=diff,dot_product=dot,cosine=None if j*ref==0 else dot/(j*ref),relative_difference_L2=None if ref==0 else diff/ref)
    p.require(summary==r['comparison_summary'] and total==156042224 and r['equivalence_matches']==(summary['over_tolerance_coordinates']==0 and summary['topology_failures']==0),'Every aggregate and numerical status derived')
    connected=[x for x in rows if not x['joint_None'] and not x['reference_None']];p.require(len(r['sample_metadata'])==len(connected),'Every connected parameter sampled');offset=sample_bad=0
    for entry,row in zip(r['sample_metadata'],connected):
        count=int(np.prod(row['shape']));indices=sorted(set(k*(count-1)//7 for k in range(8)));p.require(entry==dict(name=row['name'],shape=row['shape'],start=offset,count=len(indices),flat_indices=indices),'Fixed predetermined raw sample coordinates')
        sl=slice(offset,offset+len(indices));sj=arrays['sample_joint'][sl];sr=arrays['sample_reference'][sl]
        sample_sum=arrays['sample_'+protocol['components'][0]][sl].copy()*.125
        for name in protocol['components'][1:]:sample_sum+=arrays['sample_'+name][sl]*.125
        p.require(all(arrays['sample_'+n].dtype==np.float64 for n in order+['reference']) and np.array_equal(sample_sum,sr),'Every raw eight-component parameter sample reference independently summed')
        error=np.abs(sj-sr);bad=error>protocol['gradient_atol']+protocol['gradient_rtol']*np.abs(sr);p.require(int(np.count_nonzero(bad))<=row['over_tolerance'] and float(error.max())<=row['max_abs_diff'],'Raw joint/reference samples consistent with whole-map metric')
        sample_bad+=int(np.count_nonzero(bad));offset+=len(indices)
    p.require(offset==r['sample_coordinate_count'] and all(arrays['sample_'+n].shape==(offset,) for n in order+['reference']),'All10 raw sampled gradient vectors complete')
    p.require([x['component'] for x in r['component_presence']]==protocol['components'] and all(x['gradient_digest']==r['gradient_digests'][x['component']] for x in r['component_presence']),'All original component topology/content records')
    p.require(len(r['records'])==11 and r['parameter_VJPs']==9 and all(x['actual_counts']==dict(joint=200,audio=200,expression=200,gesture=200) for x in r['records']) and r['actual_counts']==dict(joint=2200,audio=2200,expression=2200,gesture=2200),'Exactly2200 actual complete fields')
    p.require(r['state_hash_before']==r['state_hash_after'] and r['state_roundtrip_before']==r['state_roundtrip_after']==p.ENCODER and r['all_modes_unchanged'] and r['RNG_restored'] and all(v==2200 for v in r['timefeature_calls'].values()),'Actualdtype/sourcevalue/state/mode/RNG observations')
    p.require(o['peak_tree_RSS_bytes']<=protocol['host_rss_bytes'] and r['cuda_peak_allocated_bytes']<=protocol['cuda_allocated_bytes'],'Original caps respected')
    for row in raw+[source]:p.verify(row)
    result=dict(status='AUTHOR_REVIEW_COMPLETE_REAL_RK4_FLOAT64_WEIGHTED_COMBINATION',source_binding=source['binding'],raw_bindings=[x['binding'] for x in raw],independent_review=False,
        arrays_reviewed=40,parameter_metric_rows_reviewed=552,fixed_parameter_coordinates_reviewed=offset,raw_gradient_values_reviewed=offset*10,fixed_sample_over_tolerance=sample_bad,
        comparison_summary=summary,all_original_component_values_preserved=True,all_raw_sample_reference_sums_replayed=True,normal_checkpoint_and_previous_forward_byte_identity=True,original_noise_and_all_stage_replay_times_verified=True,
        zero_parameters=[x['name'] for x in rows if not x['joint_None'] and not x['reference_None'] and x['joint_nonzero']==x['reference_nonzero']==0],
        original_float32_single_window_comparison=dict(over_tolerance_coordinates=old['over_tolerance_coordinates'],over_tolerance_parameters=old['over_tolerance_parameters'],max_abs_diff=old['max_abs_diff'],scope='Descriptive prior float32 operator/rounded jointseed; precision changes trajectory/Jacobian and joint summation, not samepoint oracle'),
        parameter_review_scope='Complete named metrics/aggregates and fixed raw joint/eight-components/reference samples; full new156M parameter maps not independently recalculated',
        physical_worker_observation=not_live(r),all_owned_resources_closed=True,actual_parameter_VJPs=9,actual_real_field_calls=2200,optimizer_updates=0,training_authorized=False,full_RK4_executed=True,original_four_window_gate='0/2 unchanged',quality='NOT_EVALUATED')
    p.save('author_review_v1.json',result);print(json.dumps(dict(status=result['status'],comparison=summary,sample_bad=sample_bad,raw_values=offset*10)))


if __name__=='__main__':main()
