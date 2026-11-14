# -*- coding: utf-8 -*-
"""CPU author review of immutable E270 outputs/seeds and complete metric topology."""
from pathlib import Path
import ctypes,hashlib,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e271_real_rk4_precision_control_v1 as probe
snapshot,verify,require=probe.snapshot,probe.verify,probe.require
OUT=probe.OUT;NS=probe.NS


def main():
    require(not (OUT/'author_review_v1.json').exists(),'One author review')
    raw=[snapshot(x.relative_to(ROOT).as_posix()) for x in sorted(OUT.iterdir()) if x.is_file()]
    script=snapshot('assets/audit_e271_real_rk4_precision_control_v1.py')
    p=probe.load('protocol_v1.json');o=probe.load('actual_outcome_v1.json');r=probe.load('worker_cold_result.json')
    for row in p['sources']+p['materials']+p['protected']:verify(dict(binding=row['binding'],identity=row['identity']))
    require(o['status']==r['status']=='COMPLETE_REAL_RK4_PRECISION_CONTROL' and not o['errors'],'Successful actual bounded computation')
    c=o['owned_cleanup'];require(c['job_empty'] and c['job_close']['closed'] and not c['failure_facts'],'Empty closed original Job')
    require(o['results'][0]['parent_popen_close']['physical_handle_closed'] and o['results'][0]['parent_popen_close']['primary_failure'] is None,'Closed original process handle')
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong];kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.CloseHandle.argtypes=[ctypes.c_void_p];kernel.CloseHandle.restype=ctypes.c_int
    kernel.GetProcessTimes.argtypes=[ctypes.c_void_p]+[ctypes.POINTER(ctypes.c_ulonglong)]*4;kernel.GetProcessTimes.restype=ctypes.c_int
    kernel.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong)];kernel.GetExitCodeProcess.restype=ctypes.c_int
    handle=kernel.OpenProcess(0x1000,False,r['pid']);worker_absence={}
    if not handle:
        error=ctypes.get_last_error();require(error==87,'Absent PID must be invalid parameter, not unknown access error');worker_absence=dict(pid=r['pid'],absent=True,native_error=error)
    else:
        try:
            birth,exit,k,u=[ctypes.c_ulonglong() for i in range(4)];code=ctypes.c_ulong()
            require(kernel.GetProcessTimes(handle,ctypes.byref(birth),ctypes.byref(exit),ctypes.byref(k),ctypes.byref(u)) and kernel.GetExitCodeProcess(handle,ctypes.byref(code)),'Native exact process observation')
            require(birth.value!=r['native_birth_100ns'] or code.value!=259,'Original worker cannot still be live')
            worker_absence=dict(pid=r['pid'],original_birth=r['native_birth_100ns'],observed_birth=birth.value,exit_code=code.value,original_worker_live=False)
        finally:require(kernel.CloseHandle(handle),'Review observation handle closed')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    require('torch' not in sys.modules,'No new GPU framework/model calls')
    m={x['role']:x['binding']['path'] for x in p['materials']}
    require(snapshot(r['artifact_binding']['path'])['binding']==r['artifact_binding'],'Actual complete output/seed binding')
    with np.load(ROOT/m['cotangents'],allow_pickle=False) as z:high={n:z[n].copy() for n in p['components']}
    with np.load(OUT/'outputs_and_seeds_v1.npz',allow_pickle=False) as z:arrays={n:z[n].copy() for n in z.files}
    with np.load(ROOT/m['baseline_arrays'],allow_pickle=False) as z:previous_arrays={n:z[n].copy() for n in z.files}
    previous=json.loads((ROOT/m['baseline_result']).read_bytes())
    require(set(arrays)==set(p['components'])|{'normal_output','checkpoint_output','joint_seed','reference64_seed','control_seed','cast_components_sum64'},'All14 raw artifacts')
    require(all(np.isfinite(v).all() for v in arrays.values()),'All raw arrays finite')
    require(arrays['normal_output'].shape==arrays['checkpoint_output'].shape==(1,34,192) and arrays['normal_output'].dtype==arrays['checkpoint_output'].dtype==np.float32,'Actual full float32 output')
    require(np.array_equal(arrays['normal_output'],arrays['checkpoint_output']),'Bitwise ordinary/checkpoint parity')
    require(all(np.array_equal(arrays[n],v) for n,v in previous_arrays.items()),'Every previous raw array bitwise reproduced')
    reference=reference64=cast_sum64=None;quantization={}
    for n in p['components']:
        require(high[n].dtype==np.float64 and high[n].shape==(1,60,192),'Actual float64 saved seed')
        require(arrays[n].dtype==np.float32 and arrays[n].shape==(1,30,192) and np.array_equal(arrays[n],high[n][:,:30,:].astype(np.float32)),'All coordinate crop/cast: '+n)
        quantization[n]=dict(max_abs_cast_error=float(np.abs(arrays[n].astype(np.float64)-high[n][:,:30,:]).max()),nonzero_coordinates=int(np.count_nonzero(arrays[n])))
        term=arrays[n]*np.float32(.125);term64=high[n][:,:30,:]*.125;castterm=arrays[n].astype(np.float64)*.125
        reference=term.copy() if reference is None else reference+term
        reference64=term64.copy() if reference64 is None else reference64+term64
        cast_sum64=castterm.copy() if cast_sum64 is None else cast_sum64+castterm
    require(np.array_equal(reference,arrays['joint_seed']) and np.array_equal(reference64,arrays['reference64_seed']) and np.array_equal(cast_sum64,arrays['cast_components_sum64']),'All three sums reproduced')
    require(arrays['cast_components_sum64'].dtype==np.float64 and arrays['control_seed'].dtype==np.float32 and np.array_equal(cast_sum64.astype(np.float32),arrays['control_seed']),'Actual new seed double sum and finalfloat32 cast')
    control=arrays['control_seed'];seed_control=dict(coordinates=5760,changed_coordinates=int(np.count_nonzero(control!=reference)),max_abs_change=float(np.abs(control.astype(np.float64)-reference.astype(np.float64)).max()),
        baseline_vs_cast_sum64_max=float(np.abs(reference.astype(np.float64)-cast_sum64).max()),control_vs_cast_sum64_max=float(np.abs(control.astype(np.float64)-cast_sum64).max()))
    require(seed_control==r['seed_precision_control'],'Every new seed rounding metric rederived')
    quantization['joint_sum']=dict(max_abs_total_error=float(np.abs(reference.astype(np.float64)-reference64).max()),max_abs_sum_error_after_cast=float(np.abs(reference.astype(np.float64)-sum(arrays[n].astype(np.float64)*.125 for n in p['components'])).max()))
    require(quantization==r['seed_quantization']==previous['seed_quantization'],'Original seed quantization observation reproduced')
    labels=['baseline_vs_reference32','baseline_vs_reference64','control_vs_reference32','control_vs_reference64','control_vs_baseline','reference64_vs_reference32']
    require(set(r['per_parameter_comparisons'])==set(r['comparison_summaries'])==set(labels),'All six predeclared contrasts')
    checked={};canonical=[x['name'] for x in previous['per_parameter_comparisons']]
    for label in labels:
        rows=r['per_parameter_comparisons'][label];require(len(rows)==len({x['name'] for x in rows})==552 and [x['name'] for x in rows]==canonical,'All552 parameters in fixed order')
        total=0
        for row in rows:
            count=int(np.prod(row['shape']));total+=count
            if not row['joint_None'] and not row['reference_None']:
                require(row['coordinates']==count and 0<=row['over_tolerance']<=row['different_coordinates']<=count and 0<=row['joint_nonzero']<=count and 0<=row['reference_nonzero']<=count,'Complete metric count coverage')
                for key in ('joint_L2','reference_L2','diff_L2','max_abs_diff'):require(np.isfinite(row[key]) and row[key]>=0,'Finite nonnegative complete gradient metric')
                for e in row['first_failures']:
                    require(0<=e['flat_index']<count and e['allowed']==p['gradient_atol']+p['gradient_rtol']*abs(e['reference']) and e['abs_diff']==abs(e['joint']-e['reference'])>e['allowed'],'Saved sample numerical arithmetic')
        require(total==r['total_parameter_coordinates']==156042224,'Every parameter coordinate represented')
        summary=dict(parameter_tensor_count=552,over_tolerance_coordinates=sum(x.get('over_tolerance',0) for x in rows),over_tolerance_parameters=sum(x.get('over_tolerance',0)>0 for x in rows),
            different_coordinates=sum(x.get('different_coordinates',0) for x in rows),topology_failures=sum(x['joint_None']!=x['reference_None'] for x in rows),max_abs_diff=max(x.get('max_abs_diff',0.) for x in rows),
            diff_L2=sum(x.get('diff_L2',0.)**2 for x in rows)**.5,compared_L2=sum(x.get('joint_L2',0.)**2 for x in rows)**.5,reference_L2=sum(x.get('reference_L2',0.)**2 for x in rows)**.5)
        require(summary==r['comparison_summaries'][label],'All recorded aggregate fields replayed: '+label);checked[label]=summary
    for old,new in zip(previous['per_parameter_comparisons'],r['per_parameter_comparisons']['baseline_vs_reference32']):require({k:new[k] for k in old}==old,'Every frozen baseline metric exactly reproduced')
    require(r['gradient_digests']['baseline_joint']==previous['joint_gradient_digest'] and r['gradient_digests']['reference32']==previous['reference_gradient_digest'] and r['component_presence']==previous['component_presence'],'Every complete old raw component, joint, reference content digest reproduced')
    require(len(r['records'])==12 and r['parameter_VJPs']==10 and len(r['component_presence'])==8,'Actual complete stage coverage')
    require(all(x['actual_counts']==dict(joint=200,audio=200,expression=200,gesture=200) for x in r['records']),'Each actual stage200 field/submodule calls')
    require(r['actual_counts']==dict(joint=2400,audio=2400,expression=2400,gesture=2400),'Total2400 real calls')
    require(r['state_hash_before']==r['state_hash_after']==p['encoder_sha256'] and r['RNG_restored'] and r['all_modes_unchanged'],'Unchanged model/buffers and restored RNG/modes')
    require(o['peak_tree_RSS_bytes']<=p['host_rss_bytes'] and r['cuda_peak_allocated_bytes']<=p['cuda_allocated_bytes'],'Unchanged caps actually respected')
    for row in raw+[script]:verify(row)
    result=dict(status='AUTHOR_REVIEW_COMPLETE_REAL_PRECISION_CONTROL',independent_review=False,source_binding=script['binding'],raw_bindings=[x['binding'] for x in raw],arrays_reviewed=14,
        parameter_metric_rows_reviewed=3312,parameter_raw_arrays_exported=False,parameter_review_scope='Source recipe, complete named metric topology/aggregates and saved example arithmetic plus original raw gradient digest reproduction; no independent full raw parameter-map recomputation',
        comparison_summaries=checked,seed_precision_control=seed_control,baseline_bitwise_content_reproduced=True,physical_worker_observation=worker_absence,
        completed_parameter_VJPs=10,real_field_calls=2400,all_owned_resources_closed=True,optimizer_updates=0,training_authorized=False,original_four_window_gate='0/2 unchanged',quality='NOT_EVALUATED')
    probe.save('author_review_v1.json',result)
    print(json.dumps(dict(status=result['status'],summaries=checked,seed_control=seed_control)))


if __name__=='__main__':main()
