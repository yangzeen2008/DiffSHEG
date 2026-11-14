# -*- coding: utf-8 -*-
"""CPU review of complete cut arrays, measured Jacobian and dtype contrast."""
from pathlib import Path
import hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
CUT='logs/e267_shared_operator_cuts_20261013'
GEO='logs/e268_geometry_pullback_conditioning_20261013'
PREC='logs/e269_endpoint_float64_contrast_20261013'
OLD='logs/e266_saved_endpoint_vjps_20261013'


def bind(path):
    path=Path(path)
    if not path.is_absolute():path=ROOT/path
    raw=path.read_bytes()
    return dict(path=path.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,value):
    path=ROOT/PREC/name;assert not path.exists()
    path.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf8')


def prepare():
    paths=['assets/audit_e267_e269_operator_precision_r2.py',OLD+'/gpu_leaf_gradients_v1.npz',
        CUT+'/physical_cut_gradients_v1.npz',CUT+'/angular_cut_gradients_v1.npz',
        CUT+'/worker_physical_result.json',CUT+'/worker_angular_result.json',
        GEO+'/geometry_arrays_v1.npz',GEO+'/worker_jacobian_result.json',PREC+'/gpu_leaf_gradients_v1.npz',PREC+'/worker_gpu_result.json']
    for namespace in (CUT,GEO,PREC):paths += [namespace+'/protocol_v1.json',namespace+'/actual_outcome_v1.json']
    save('review_protocol_r2.json',dict(status='FROZEN_COMPLETE_OPERATOR_AND_PRECISION_ARRAY_REVIEW',materials=[bind(x) for x in paths],
        CPU_seconds_budget=30,raw_arrays_all_reviewed=True,model_calls=0,cuda_calls=0,parameter_VJPs=0,optimizer_updates=0,training_authorized=False,independent_review=False))
    print('FROZEN_E267_E269_ALL_RAW_ARRAY_REVIEW')


def review():
    import numpy as np
    started=time.monotonic();q=json.loads((ROOT/PREC/'review_protocol_r2.json').read_bytes())
    for row in q['materials']:assert bind(row['path'])==row
    for namespace in (CUT,GEO,PREC):
        outcome=json.loads((ROOT/namespace/'actual_outcome_v1.json').read_bytes())
        assert not outcome['errors'] and outcome['owned_cleanup']['job_empty'] and outcome['owned_cleanup']['job_close']['closed']
        assert not outcome['owned_cleanup']['failure_facts']
        for result in outcome['results']:
            assert result['parent_popen_close']['physical_handle_closed'] and result['model_calls']==0 and result['optimizer_updates']==0
    p=json.loads((ROOT/CUT/'protocol_v1.json').read_bytes());cuts={};observations=[]
    def comparison(reference,actual):
        assert reference.shape==actual.shape and reference.dtype==actual.dtype
        delta=np.abs(reference.astype(np.float64)-actual.astype(np.float64));allow=p['gradient_atol']+p['gradient_rtol']*np.abs(reference.astype(np.float64))
        return dict(coordinates=reference.size,over_tolerance=int((delta>allow).sum()),bitwise_different=int(np.count_nonzero(reference!=actual)),maximum_abs_difference=float(delta.max()))
    def check_summary(ref,actual,report):
        values=comparison(ref,actual)
        assert {'coordinates','over_tolerance','maximum_abs_difference'} <= set(report)
        assert all(report[k]==v for k,v in values.items() if k in report)
        return values
    with np.load(ROOT/OLD/'gpu_leaf_gradients_v1.npz',allow_pickle=False) as z:old={k:z[k].copy() for k in ('joint','reference')}
    for label in p['order']:
        result=json.loads((ROOT/CUT/f'worker_{label}_result.json').read_bytes())
        with np.load(ROOT/CUT/f'{label}_cut_gradients_v1.npz',allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
        assert len(arrays)==result['array_count'] and all(v.dtype==np.float32 and np.isfinite(v).all() for v in arrays.values())
        assert result['endpoint_losses']==p['expected_endpoint_losses'] and result['scalar_losses_exactly_match_original']
        allowed_keys={f'{method}__{key}' for method in ('joint','reference') for key in p['cuts'][label]}|{'lifted_joint','lifted_reference'}
        metrics={}
        for key,shape in p['cuts'][label].items():
            assert list(arrays['joint__'+key].shape)==shape and list(arrays['reference__'+key].shape)==shape
            replay=None
            for component in p['components']:
                array_key=component+'__'+key;present=result['component_leaf_connections'][component][key]
                assert (array_key in arrays)==present
                if not present:continue
                allowed_keys.add(array_key);assert list(arrays[array_key].shape)==shape
                term=arrays[array_key]*np.float32(.125)
                replay=term.copy() if replay is None else (replay+term).astype(np.float32)
            assert np.array_equal(replay,arrays['reference__'+key])
            metrics[key]=check_summary(replay,arrays['joint__'+key],result['comparisons'][key])
        assert set(arrays)==allowed_keys
        lift=check_summary(arrays['lifted_reference'],arrays['lifted_joint'],result['upstream_geometry_pullback_comparison'])
        against_old={method:check_summary(old[method],arrays['lifted_'+method],result['pullbacks_versus_old_normalized_leaf_gradients'][method]) for method in ('joint','reference')}
        assert against_old['joint']['bitwise_different']==0
        assert result['actual_cut_leaf_VJPs']==9 and result['actual_upstream_geometry_VJPs']==2
        cuts[label]=arrays
        observations.append(dict(cut=label,comparisons=metrics,geometry_pullback=lift,against_original_leaf=against_old,all_reference_inputs_replayed_bitwise=True))
    with np.load(ROOT/GEO/'geometry_arrays_v1.npz',allow_pickle=False) as z:geometry={k:z[k].copy() for k in z.files}
    g_report=json.loads((ROOT/GEO/'worker_jacobian_result.json').read_bytes());j=geometry['pointwise_Jacobian'].astype(np.float64)
    assert j.shape==(1,60,47,9,3) and all(np.isfinite(v).all() for v in geometry.values())
    point={}
    for method in ('joint','reference'):
        assert np.array_equal(geometry['direct_'+method],cuts['physical']['lifted_'+method])
        seed=cuts['physical'][method+'__rotation'].astype(np.float64).reshape(1,60,47,9)
        terms=seed[...,None]*j;net=terms.sum(axis=-2);absolute=np.abs(terms).sum(axis=-2)
        local=terms[0,23,27,:,0];value=float(net[0,23,27,0]);ratio=float(absolute[0,23,27,0]/abs(value))
        reported=g_report['observations'][method]
        assert local.tolist()==reported['terms'] and value==reported['sum_float64'] and ratio==reported['cancellation_ratio']
        point[method]=dict(sum_abs=float(absolute[0,23,27,0]),sum_float64_of_measured_f32_terms=value,cancellation_ratio=ratio,
            actual_GPU_pullback=float(geometry['direct_'+method][0,23,81]),float64_dot_is_not_exact_Jacobian_or_gradient=True)
    with np.load(ROOT/PREC/'gpu_leaf_gradients_v1.npz',allow_pickle=False) as z:double={k:z[k].copy() for k in z.files}
    double_report=json.loads((ROOT/PREC/'worker_gpu_result.json').read_bytes())
    assert set(double)==set(p['components'])|{'joint','reference'} and all(v.shape==(1,60,192) and v.dtype==np.float64 and np.isfinite(v).all() for v in double.values())
    replay=None
    for component in p['components']:
        term=double[component]*np.float64(.125);replay=term.copy() if replay is None else replay+term
    assert np.array_equal(replay,double['reference'])
    double_cmp=check_summary(replay,double['joint'],double_report['comparison'])
    against_old={}
    for method in ('joint','reference'):
        against_old[method]=check_summary(old[method].astype(np.float64),double[method],double_report['versus_old_float32'][method])
    assert double_cmp['over_tolerance']==0 and double_cmp['maximum_abs_difference']==9.094947017729282e-13
    assert against_old['joint']['over_tolerance']==124 and against_old['reference']['over_tolerance']==125
    # The inherited text label says float32, but raw/source/protocol prove float64.
    qualified=dict(status='QUALIFIED_FLOAT64_REFERENCE_METADATA_VIEW',original_result_binding=bind(PREC+'/worker_gpu_result.json'),
        raw_results_preserved=True,effective_gradient_dtype='float64',effective_reference_accumulation_dtype='CPU float64',
        inherited_inaccurate_reference_label=double_report['comparison']['reference'],
        corrected_reference_label='fixed8 endpoint CPU float64 alpha-add',basis='All10 arrays are float64; actual gradient.cpu/clone/mul/add retains dtype; protocol declares CPU float64.',
        comparisons=double_cmp,against_old_float32=against_old,effective_std_floor_difference_max=double_report['effective_std_floor_difference_max'],
        original_float32_gate_not_replaced=True,independent_review=False)
    save('qualified_float64_result_r2.json',qualified)
    for row in q['materials']:assert bind(row['path'])==row
    assert time.monotonic()-started<q['CPU_seconds_budget']
    save('author_review_r2.json',dict(status='COMPLETE_AUTHOR_ALL_OPERATOR_AND_PRECISION_ARRAY_REVIEW',cut_reviews=observations,
        geometry_exemplar=point,geometry_Jacobian_blocks=2820,geometry_Jacobian_entries=76140,
        float64_review=qualified,raw_array_dtype_connections_and_values_reviewed=True,
        direct_joint_pullbacks_replay_original_float32_joint_bitwise=True,actual_GPU_autograd_calls=42,
        model_calls=0,parameter_VJPs=0,optimizer_updates=0,training_authorized=False,independent_review=False,
        original_full_RK4_gradient_gates_complete='0/2 unchanged',quality='NOT_EVALUATED',
        scope='One archived real Scott cold trajectory. Local numerical sensitivity evidence, not all original parameter failures or a specific CUDA kernel.',elapsed_seconds=time.monotonic()-started))
    print(json.dumps(dict(status='COMPLETE_E267_E269_RAW_REVIEW',float64_self_failures=0,float64_vs_old_failures=against_old,
        cancellation_ratios={k:v['cancellation_ratio'] for k,v in point.items()})))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('--prepare','--review')
    prepare() if sys.argv[1]=='--prepare' else review()
