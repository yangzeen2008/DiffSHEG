# -*- coding: utf-8 -*-
"""CPU author review of immutable E270 outputs/seeds and complete metric topology."""
from pathlib import Path
import ctypes,hashlib,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e270_real_rk4_cotangent_r2 as probe
snapshot,verify,require=probe.snapshot,probe.verify,probe.require
OUT=probe.OUT;NS=probe.NS


def main():
    require(not (OUT/'author_review_v1.json').exists(),'One author review')
    raw=[snapshot(x.relative_to(ROOT).as_posix()) for x in sorted(OUT.iterdir()) if x.is_file()]
    script=snapshot('assets/audit_e270_real_rk4_cotangent_v1.py')
    p=probe.load('protocol_v1.json');o=probe.load('actual_outcome_v1.json');r=probe.load('worker_cold_result.json')
    for row in p['sources']+p['materials']+p['protected']:verify(dict(binding=row['binding'],identity=row['identity']))
    require(o['status']==r['status']=='COMPLETE_REAL_RK4_PARAMETER_VJP_DIAGNOSIS' and not o['errors'],'Successful actual bounded computation')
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
    require('torch' not in sys.modules,'No GPU framework or new network call')
    m={x['role']:x['binding']['path'] for x in p['materials']}
    require(snapshot(r['artifact_binding']['path'])['binding']==r['artifact_binding'],'Exact complete output/seed binding')
    with np.load(ROOT/m['cotangents'],allow_pickle=False) as z:high={n:z[n].copy() for n in p['components']}
    with np.load(OUT/'outputs_and_seeds_v1.npz',allow_pickle=False) as z:arrays={n:z[n].copy() for n in z.files}
    require(set(arrays)==set(p['components'])|{'normal_output','checkpoint_output','joint_seed','reference64_seed'},'All12 artifacts')
    require(all(np.isfinite(v).all() for v in arrays.values()),'All finite raw arrays')
    require(arrays['normal_output'].shape==arrays['checkpoint_output'].shape==(1,34,192) and arrays['normal_output'].dtype==arrays['checkpoint_output'].dtype==np.float32,'Actual full float32 output')
    require(np.array_equal(arrays['normal_output'],arrays['checkpoint_output']),'CPU bitwise output parity')
    reference=None;reference64=None;quantization={}
    for n in p['components']:
        require(high[n].dtype==np.float64 and high[n].shape==(1,60,192),'Bound saved high precision seed')
        require(arrays[n].dtype==np.float32 and arrays[n].shape==(1,30,192) and np.array_equal(arrays[n],high[n][:,:30,:].astype(np.float32)),'All coordinates exact crop/cast: '+n)
        quantization[n]=dict(max_abs_cast_error=float(np.abs(arrays[n].astype(np.float64)-high[n][:,:30,:]).max()),nonzero_coordinates=int(np.count_nonzero(arrays[n])))
        term=arrays[n]*np.float32(.125);term64=high[n][:,:30,:]*.125
        reference=term.copy() if reference is None else reference+term
        reference64=term64.copy() if reference64 is None else reference64+term64
    require(np.array_equal(reference,arrays['joint_seed']) and np.array_equal(reference64,arrays['reference64_seed']),'Both complete seed sums replayed')
    quantization['joint_sum']=dict(max_abs_total_error=float(np.abs(reference.astype(np.float64)-reference64).max()),max_abs_sum_error_after_cast=float(np.abs(reference.astype(np.float64)-sum(arrays[n].astype(np.float64)*.125 for n in p['components'])).max()))
    require(quantization==r['seed_quantization'],'Every seed quantization metric replayed')
    rows=r['per_parameter_comparisons'];require(len(rows)==len({x['name'] for x in rows})==552,'All unique parameter metrics')
    total=bad=different=topology=0;maxdiff=0.;zero=[]
    for row in rows:
        count=int(np.prod(row['shape']));total+=count;topology+=row['joint_None']!=row['reference_None']
        if not row['joint_None'] and not row['reference_None']:
            require(row['coordinates']==count and 0<=row['over_tolerance']<=row['different_coordinates']<=count,'Metric coverage/count ordering')
            for key in ('joint_L2','reference_L2','max_abs_diff'):require(np.isfinite(row[key]) and row[key]>=0,'Finite nonnegative metric')
            bad+=row['over_tolerance'];different+=row['different_coordinates'];maxdiff=max(maxdiff,row['max_abs_diff'])
            if not row['joint_nonzero'] and not row['reference_nonzero']:zero.append(row['name'])
            for e in row['first_failures']:
                require(0<=e['flat_index']<count and e['allowed']==p['gradient_atol']+p['gradient_rtol']*abs(e['reference']) and e['abs_diff']==abs(e['joint']-e['reference'])>e['allowed'],'Actual saved failure arithmetic')
    require((total,bad,different,topology,maxdiff)==(r['total_parameter_coordinates'],r['over_tolerance_coordinates'],r['different_coordinates'],r['topology_failures'],r['max_abs_diff']),'All parameter aggregates from complete named metrics')
    require(r['equivalence_matches']==(bad==0 and topology==0),'Completion is distinct from numeric equivalence')
    require(len(r['records'])==11 and r['parameter_VJPs']==9 and len(r['component_presence'])==8,'Exact stage coverage')
    require(all(x['actual_counts']==dict(joint=200,audio=200,expression=200,gesture=200) for x in r['records']),'Every actual stage count')
    require(r['actual_counts']==dict(joint=2200,audio=2200,expression=2200,gesture=2200),'Exact total field counts')
    require(r['state_hash_before']==r['state_hash_after']==p['encoder_sha256'] and r['RNG_restored'] and r['all_modes_unchanged'],'Complete state/mode/RNG observation')
    require(o['peak_tree_RSS_bytes']<=p['host_rss_bytes'] and r['cuda_peak_allocated_bytes']<=p['cuda_allocated_bytes'],'Observed resource caps')
    old_path='logs/rollout_component_diagnostic_remote_20261011/collected_v1/run/component_evidence/paired/combined_generated.npy'
    old=snapshot(old_path)
    require(old['binding']['bytes']==46208 and old['binding']['sha256']=='629c04815416f4b417cc69b6cc9b164bb47935de21a9671e74e14c9ee647cb72','Original archived endpoint output')
    archived=np.load(ROOT/old_path,allow_pickle=False)[:,:30,:];fresh=arrays['normal_output'][:,:30,:]
    archive_comparison=dict(coordinates=5760,different_coordinates=int(np.count_nonzero(archived!=fresh)),max_abs_diff=float(np.abs(archived.astype(np.float64)-fresh.astype(np.float64)).max()),scope='Descriptive hardware/output comparison only; no fresh loss cotangent')
    for row in raw+[script,old]:verify(row)
    result=dict(status='AUTHOR_REVIEW_COMPLETE_REAL_FIXED_COTANGENT',independent_review=False,source_binding=script['binding'],raw_bindings=[x['binding'] for x in raw],arrays_reviewed=12,
        parameter_metrics_reviewed=552,parameter_raw_arrays_exported=False,parameter_review_scope='Source recipe, all named metric topology/aggregates and saved example arithmetic; no independent raw parameter-map recomputation',
        parameter_coordinates=total,over_tolerance_coordinates=bad,over_tolerance_parameters=sum(x.get('over_tolerance',0)>0 for x in rows),different_coordinates=different,max_abs_diff=maxdiff,zero_parameters=zero,
        seed_quantization=quantization,archive_output_comparison=archive_comparison,archive_binding=old['binding'],physical_worker_observation=worker_absence,
        completed_parameter_VJPs=9,real_field_calls=2200,all_owned_resources_closed=True,optimizer_updates=0,training_authorized=False,original_four_window_gate='0/2 unchanged',quality='NOT_EVALUATED')
    probe.save('author_review_v1.json',result)
    print(json.dumps(dict(status=result['status'],bad=bad,archive=archive_comparison,quantization=quantization['joint_sum'])))


if __name__=='__main__':main()
