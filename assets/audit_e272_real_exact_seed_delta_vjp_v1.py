# -*- coding: utf-8 -*-
"""CPU author review of real exact-seed-delta VJP metrics and fixed raw samples."""
from pathlib import Path
import ctypes,hashlib,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e272_real_exact_seed_delta_vjp_v1 as probe
snapshot,verify,require=probe.snapshot,probe.verify,probe.require
OUT=probe.OUT;NS=probe.NS


def main():
    require(not (OUT/'author_review_v1.json').exists(),'One author review')
    raw=[snapshot(x.relative_to(ROOT).as_posix()) for x in sorted(OUT.iterdir()) if x.is_file()]
    script=snapshot('assets/audit_e272_real_exact_seed_delta_vjp_v1.py')
    p=probe.load('protocol_v1.json');o=probe.load('actual_outcome_v1.json');r=probe.load('worker_cold_result.json')
    for row in p['sources']+p['materials']+p['protected']:verify(dict(binding=row['binding'],identity=row['identity']))
    require(o['status']==r['status']=='COMPLETE_REAL_EXACT_SEED_DELTA_VJP' and not o['errors'],'Successful actual bounded computation')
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
    require('torch' not in sys.modules,'No new network calls')
    m={x['role']:x['binding']['path'] for x in p['materials']}
    require(snapshot(r['artifact_binding']['path'])['binding']==r['artifact_binding'],'Complete raw output/seed/sample binding')
    with np.load(ROOT/m['seed_package'],allow_pickle=False) as z:seeds={k:z[k].copy() for k in z.files}
    with np.load(OUT/'outputs_seeds_and_fixed_samples_v1.npz',allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    with np.load(ROOT/m['baseline_arrays'],allow_pickle=False) as z:previous_outputs={k:z[k].copy() for k in ('normal_output','checkpoint_output')}
    previous=json.loads((ROOT/m['baseline_result']).read_bytes());plan=json.loads((ROOT/probe.PLAN).read_bytes())
    require(set(arrays)=={'normal_output','checkpoint_output','baseline_seed','control_seed','delta_seed','sample_baseline','sample_control','sample_delta','sample_observed_difference'},'All9 raw arrays')
    require(all(np.isfinite(v).all() for v in arrays.values()),'All finite arrays')
    require(arrays['normal_output'].shape==arrays['checkpoint_output'].shape==(1,34,192) and arrays['normal_output'].dtype==arrays['checkpoint_output'].dtype==np.float32,'Actual full output identity')
    require(np.array_equal(arrays['normal_output'],arrays['checkpoint_output']) and all(np.array_equal(arrays[k],v) for k,v in previous_outputs.items()),'Current and previous full outputs bitwise identical')
    for key,value in seeds.items():require(value.shape==(1,30,192) and value.dtype==np.float32 and np.array_equal(value,arrays[key+'_seed']),'Exact complete seed identity: '+key)
    require(np.array_equal(seeds['control'].astype(np.float64)-seeds['baseline'].astype(np.float64),seeds['delta'].astype(np.float64)) and np.count_nonzero(seeds['delta'])==6,'All seed delta entries losslessly float32')
    require(r['gradient_digests']['baseline']==plan['expected_gradient_digests']['baseline'] and r['gradient_digests']['control']==plan['expected_gradient_digests']['control'],'Original complete large VJP digest observations reproduced')
    for current,old in zip(r['baseline_control_comparisons'],previous['per_parameter_comparisons']['control_vs_baseline']):require({k:current[k] for k in old}==old,'Every old parameter difference metric reproduced')
    rows=r['per_parameter_comparisons'];require(len(rows)==len({x['name'] for x in rows})==552,'All actual named parameters')
    total=0
    for row in rows:
        count=int(np.prod(row['shape']));total+=count
        if not row['joint_None'] and not row['reference_None']:
            require(row['coordinates']==count and 0<=row['over_tolerance']<=row['different_coordinates']<=count and 0<=row['joint_nonzero']<=count and 0<=row['reference_nonzero']<=count,'All metric coverage')
            for key in ('joint_L2','reference_L2','diff_L2','max_abs_diff'):require(np.isfinite(row[key]) and row[key]>=0,'Finite norm/difference metric')
            require(np.isfinite(row['dot_product']),'Finite cross-product')
            for e in row['first_failures']:
                require(0<=e['flat_index']<count and e['allowed']==p['gradient_atol']+p['gradient_rtol']*abs(e['reference']) and e['abs_diff']==abs(e['joint']-e['reference'])>e['allowed'],'Full-map saved failure arithmetic')
    dl2=sum(x.get('joint_L2',0.)**2 for x in rows)**.5;ol2=sum(x.get('reference_L2',0.)**2 for x in rows)**.5;rl2=sum(x.get('diff_L2',0.)**2 for x in rows)**.5;dot=sum(x.get('dot_product',0.) for x in rows)
    summary=dict(parameter_tensor_count=552,total_parameter_coordinates=total,over_tolerance_coordinates=sum(x.get('over_tolerance',0) for x in rows),over_tolerance_parameters=sum(x.get('over_tolerance',0)>0 for x in rows),
        different_coordinates=sum(x.get('different_coordinates',0) for x in rows),topology_failures=sum(x['joint_None']!=x['reference_None'] for x in rows),max_abs_diff=max(x.get('max_abs_diff',0.) for x in rows),
        actual_delta_VJP_L2=dl2,observed_large_VJP_difference_L2=ol2,residual_L2=rl2,dot_product=dot,cosine=None if dl2==0 or ol2==0 else dot/(dl2*ol2),
        actual_delta_to_observed_L2_ratio=None if ol2==0 else dl2/ol2,residual_to_observed_L2_ratio=None if ol2==0 else rl2/ol2)
    require(summary==r['comparison_summary'] and total==r['total_parameter_coordinates']==156042224,'Every whole-map metric aggregate derived')
    offset=0;sample_bad=0;sample_parameters=0
    meta=r['sample_metadata'];connected=[x for x in rows if not x['joint_None'] and not x['reference_None']]
    require(len(meta)==len(connected),'Sample every connected named parameter')
    for entry,row in zip(meta,connected):
        count=int(np.prod(row['shape']));indices=sorted(set(k*(count-1)//7 for k in range(8)))
        require(entry==dict(name=row['name'],shape=row['shape'],start=offset,count=len(indices),flat_indices=indices),'Predeclared all-parameter fixed sample identity')
        selection=slice(offset,offset+len(indices));base=arrays['sample_baseline'][selection];control=arrays['sample_control'][selection];delta=arrays['sample_delta'][selection];observed=arrays['sample_observed_difference'][selection]
        require(base.dtype==control.dtype==delta.dtype==np.float32 and observed.dtype==np.float64,'Raw sample precision')
        require(np.array_equal(observed,control.astype(np.float64)-base.astype(np.float64)),'Every raw sample large-gradient difference recomputed')
        diff=np.abs(delta.astype(np.float64)-observed);bad=diff>p['gradient_atol']+p['gradient_rtol']*np.abs(observed)
        require(int(np.count_nonzero(bad))<=row['over_tolerance'] and float(diff.max())<=row['max_abs_diff'],'Raw sample agrees with whole-map summaries')
        for e in row['first_failures']:
            if e['flat_index'] in indices:
                idx=indices.index(e['flat_index']);require(e['joint']==float(delta[idx]) and e['reference']==float(observed[idx]),'Overlap of exported samples and full-map failure example')
        sample_bad+=int(np.count_nonzero(bad));sample_parameters+=bool(np.count_nonzero(bad));offset+=len(indices)
    require(offset==r['sample_coordinate_count'] and all(arrays['sample_'+k].shape==(offset,) for k in ('baseline','control','delta','observed_difference')),'No missing/extra raw samples')
    require(len(r['records'])==5 and r['parameter_VJPs']==3 and all(x['actual_counts']==dict(joint=200,audio=200,expression=200,gesture=200) for x in r['records']),'Five complete actual stages')
    require(r['actual_counts']==dict(joint=1000,audio=1000,expression=1000,gesture=1000),'Exact1000 calls')
    require(r['state_hash_before']==r['state_hash_after']==p['encoder_sha256'] and r['RNG_restored'] and r['all_modes_unchanged'],'Complete model/buffer and mode/RNG identity')
    require(o['peak_tree_RSS_bytes']<=p['host_rss_bytes'] and r['cuda_peak_allocated_bytes']<=p['cuda_allocated_bytes'],'Actual budget observations respected')
    for row in raw+[script]:verify(row)
    result=dict(status='AUTHOR_REVIEW_COMPLETE_REAL_EXACT_SEED_DELTA_VJP',source_binding=script['binding'],raw_bindings=[x['binding'] for x in raw],independent_review=False,
        arrays_reviewed=9,parameter_metric_rows_reviewed=1104,fixed_sample_coordinates_reviewed=offset,fixed_sample_over_tolerance=sample_bad,fixed_sample_over_tolerance_parameters=sample_parameters,
        comparison_summary=summary,baseline_control_complete_content_and_metrics_reproduced=True,all_seed_delta_coordinates_exact=True,
        parameter_review_scope='All named metrics/aggregates and examples, exact prior large-gradient digest reproduction plus fixed raw samples across all connected parameters; full new parameter maps not independently recalculated',
        physical_worker_observation=worker_absence,all_owned_resources_closed=True,completed_parameter_VJPs=3,real_field_calls=1000,optimizer_updates=0,training_authorized=False,original_four_window_gate='0/2 unchanged',quality='NOT_EVALUATED')
    probe.save('author_review_v1.json',result);print(json.dumps(dict(status=result['status'],comparison=summary,sample_bad=sample_bad)))


if __name__=='__main__':main()
