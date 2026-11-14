# -*- coding: utf-8 -*-
"""CPU author review of two real field workers, point identity and fixed samples."""
from pathlib import Path
import ctypes,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e273_single_real_field_precision_v1 as p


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
    source=p.snapshot('assets/audit_e273_single_real_field_precision_v1.py');raw=[p.snapshot(x.relative_to(ROOT).as_posix()) for x in sorted(p.OUT.iterdir()) if x.is_file()]
    protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json')
    for row in protocol['sources']+protocol['materials']+protocol['protected']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    p.require(o['status']=='COMPLETE_SINGLE_REAL_FIELD_PRECISION' and not o['errors'] and len(o['results'])==2,'Two actual workers complete')
    c=o['owned_cleanup'];p.require(c['job_empty'] and c['job_close']['closed'] and not c['failure_facts'],'Owned empty closed Job')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    p.require('torch' not in sys.modules,'CPU-only review')
    seed_material=next(x['binding']['path'] for x in protocol['materials'] if x['role']=='seed_package')
    with np.load(ROOT/seed_material,allow_pickle=False) as z:seeds={k:z[k].copy() for k in z.files}
    reports=[];arrays_by_case={};rows_by_case={}
    for case in protocol['order']:
        r=p.load(f'worker_{case}_result.json');a=next(x for x in o['results'] if x['case']==case)
        p.require(r['status']=='COMPLETE_SINGLE_REAL_FIELD_PRECISION' and a['parent_popen_close']['physical_handle_closed'] and a['parent_popen_close']['primary_failure'] is None,'Original physical process handle closed')
        p.require(p.snapshot(r['artifact_binding']['path'])['binding']==r['artifact_binding'],'Raw output/sample identity')
        with np.load(ROOT/r['artifact_binding']['path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
        arrays_by_case[case]=arrays;dtype=np.dtype(case)
        expected_point={'input_noise32','input_gt32','input_known_noise32','input_mel32','input_hubert32','input_person32','input_time32','input_length','input_mask'}
        features={'timefeature_time_embed','timefeature_encoder_exp.time_embed','timefeature_encoder_ges.time_embed'}
        p.require(set(arrays)==expected_point|features|{'normal_output','checkpoint_output','baseline_seed','control_seed','delta_seed','sample_baseline','sample_control','sample_delta','sample_observed_difference'},'All21 raw arrays per worker')
        p.require(all(np.isfinite(v).all() for v in arrays.values()),'All raw values finite')
        p.require(arrays['normal_output'].dtype==arrays['checkpoint_output'].dtype==dtype and arrays['normal_output'].shape==arrays['checkpoint_output'].shape==(1,34,192) and np.array_equal(arrays['normal_output'],arrays['checkpoint_output']),'Selecteddtype full output parity')
        for key,value in seeds.items():p.require(np.array_equal(value,arrays[key+'_seed']) and value.dtype==np.float32 and value.shape==(1,30,192),'Exact frozen full seeds')
        p.require(np.array_equal(seeds['control'].astype(np.float64)-seeds['baseline'].astype(np.float64),seeds['delta'].astype(np.float64)),'Exact seed delta identity')
        for key in expected_point-{'input_length','input_mask'}:p.require(arrays[key].dtype==np.float32,'Fixed sourcefloat32 point input')
        p.require(arrays['input_noise32'].shape==(1,34,192) and arrays['input_mel32'].shape==(1,34,128) and arrays['input_hubert32'].shape==(1,34,1024),'Full actual source input shapes')
        p.require(not np.any(arrays['input_gt32']) and not np.any(arrays['input_mask']) and arrays['input_mask'].dtype==np.bool_ and arrays['input_time32'].tolist()==[1000.] and arrays['input_person32'].shape==(1,30) and arrays['input_person32'][0,1]==1 and np.count_nonzero(arrays['input_person32'])==1,'Cold original speaker/time/context')
        p.require(all(arrays[k].dtype==np.float32 and arrays[k].ndim==2 for k in features),'Original float32 no-grad timefeature payload')
        rows=r['per_parameter_comparisons'];rows_by_case[case]=rows;p.require(len(rows)==len({x['name'] for x in rows})==552,'All552 named parameters')
        total=0
        for row in rows:
            count=int(np.prod(row['shape']));total+=count
            if not row['joint_None'] and not row['reference_None']:
                p.require(row['coordinates']==count and 0<=row['over_tolerance']<=row['different_coordinates']<=count,'Complete metric coverage')
                for key in ('joint_L2','reference_L2','diff_L2','max_abs_diff'):p.require(np.isfinite(row[key]) and row[key]>=0,'Finite metric norm')
                p.require(np.isfinite(row['dot_product']),'Finite cross-product')
                for e in row['first_failures']:p.require(0<=e['flat_index']<count and e['allowed']==protocol['gradient_atol']+protocol['gradient_rtol']*abs(e['reference']) and e['abs_diff']==abs(e['joint']-e['reference'])>e['allowed'],'Saved full-map example arithmetic')
        d=sum(x.get('joint_L2',0.)**2 for x in rows)**.5;diff=sum(x.get('reference_L2',0.)**2 for x in rows)**.5;res=sum(x.get('diff_L2',0.)**2 for x in rows)**.5;dot=sum(x.get('dot_product',0.) for x in rows)
        summary=dict(parameter_tensor_count=552,total_parameter_coordinates=total,over_tolerance_coordinates=sum(x.get('over_tolerance',0) for x in rows),over_tolerance_parameters=sum(x.get('over_tolerance',0)>0 for x in rows),different_coordinates=sum(x.get('different_coordinates',0) for x in rows),topology_failures=sum(x['joint_None']!=x['reference_None'] for x in rows),max_abs_diff=max(x.get('max_abs_diff',0.) for x in rows),actual_delta_VJP_L2=d,observed_large_VJP_difference_L2=diff,residual_L2=res,dot_product=dot,cosine=None if d*diff==0 else dot/(d*diff),residual_to_observed_L2_ratio=None if diff==0 else res/diff)
        p.require(summary==r['comparison_summary'] and total==156042224,'Every aggregate field replayed')
        connected=[x for x in rows if not x['joint_None'] and not x['reference_None']];offset=sample_bad=0
        p.require(len(connected)==len(r['sample_metadata']),'Fixed sample coverage every connected parameter')
        for entry,row in zip(r['sample_metadata'],connected):
            count=int(np.prod(row['shape']));indices=sorted(set(k*(count-1)//7 for k in range(8)));p.require(entry==dict(name=row['name'],shape=row['shape'],start=offset,count=len(indices),flat_indices=indices),'Predeclared sample coordinates')
            sl=slice(offset,offset+len(indices));base=arrays['sample_baseline'][sl];control=arrays['sample_control'][sl];delta=arrays['sample_delta'][sl];observed=arrays['sample_observed_difference'][sl]
            p.require(base.dtype==control.dtype==delta.dtype==dtype and observed.dtype==np.float64 and np.array_equal(observed,control.astype(np.float64)-base.astype(np.float64)),'Every raw sample subtraction independently replayed')
            error=np.abs(delta.astype(np.float64)-observed);bad=error>protocol['gradient_atol']+protocol['gradient_rtol']*np.abs(observed)
            p.require(int(np.count_nonzero(bad))<=row['over_tolerance'] and float(error.max())<=row['max_abs_diff'],'Samples consistent with full metric rows')
            sample_bad+=int(np.count_nonzero(bad));offset+=len(indices)
        p.require(offset==r['sample_coordinate_count'] and all(arrays['sample_'+k].shape==(offset,) for k in ('baseline','control','delta','observed_difference')),'All fixed raw sample arrays complete')
        p.require(len(r['records'])==5 and r['parameter_VJPs']==3 and all(x['actual_counts']==dict(joint=1,audio=1,expression=1,gesture=1) for x in r['records']) and r['actual_counts']==dict(joint=5,audio=5,expression=5,gesture=5),'Exactly5 real field calls')
        p.require(r['state_hash_before']==r['state_hash_after'] and r['state_roundtrip_before']==r['state_roundtrip_after']==p.ENCODER and r['all_modes_unchanged'] and r['RNG_restored'] and all(v==5 for v in r['timefeature_calls'].values()),'Full selecteddtype/sourcevalue state and timefeature observations')
        p.require(r['cuda_peak_allocated_bytes']<=protocol['cuda_allocated_bytes'],'CUDA allocator cap')
        reports.append(dict(case=case,summary=summary,arrays_reviewed=21,fixed_sample_coordinates=offset,fixed_sample_over_tolerance=sample_bad,physical_worker_observation=not_live(r)))
    a,b=arrays_by_case['float32'],arrays_by_case['float64'];identity_keys=sorted(k for k in a if k.startswith('input_') or k.startswith('timefeature_') or k.endswith('_seed'))
    p.require(all(np.array_equal(a[k],b[k]) and a[k].dtype==b[k].dtype for k in identity_keys),'Same exact point/timefeature/seeds in both workers')
    p.require([(x['name'],x['shape']) for x in rows_by_case['float32']]==[(x['name'],x['shape']) for x in rows_by_case['float64']],'Same parameter coverage across dtypes')
    output_difference=float(np.abs(a['normal_output'].astype(np.float64)-b['normal_output']).max())
    ratio=reports[0]['summary']['residual_L2']/reports[1]['summary']['residual_L2']
    p.require(o['peak_tree_RSS_bytes']<=protocol['host_rss_bytes'],'Owned tree RSS cap')
    for row in raw+[source]:p.verify(row)
    result=dict(status='AUTHOR_REVIEW_COMPLETE_SINGLE_REAL_FIELD_PRECISION',source_binding=source['binding'],raw_bindings=[x['binding'] for x in raw],independent_review=False,
        dtype_reports=reports,arrays_reviewed=42,parameter_metric_rows_reviewed=1104,fixed_sample_coordinates_reviewed=sum(x['fixed_sample_coordinates'] for x in reports),exact_point_feature_seed_identity_keys=identity_keys,
        same_source_point_values_across_dtypes=True,field_output_crossdtype_max_abs_difference=output_difference,float32_to_float64_residual_norm_ratio=ratio,
        parameter_review_scope='Complete named metrics/aggregates and saved examples plus fixed raw samples; not independent full156M raw gradient-map recomputation',
        all_owned_resources_closed=True,actual_parameter_VJPs=6,actual_real_field_calls=10,optimizer_updates=0,training_authorized=False,full_RK4_executed=False,original_four_window_gate='0/2 unchanged',quality='NOT_EVALUATED')
    p.save('author_review_v1.json',result);print(json.dumps(dict(status=result['status'],reports=reports,residual_ratio=ratio,output_difference=output_difference)))


if __name__=='__main__':main()
