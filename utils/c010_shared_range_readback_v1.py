"""Three same-point derivatives, saved one-sided witnesses and exact4 Gram."""
import math
from pathlib import Path
import numpy as np
from utils.c010_es_owned_process import require,file_binding,bounded_json
from utils.c010_range_finite_readback_v1 import read,layout
from utils.c010_four_range_geometry_v1 import analyze


def run(p,root):
    from utils.c010_arm_zero_update_pipeline import _verify_arrays
    from utils.c010_forearm_cross_range_numpy_v1 import training_pair2,features,paired_training_discrepancy,FOREARMS
    root=Path(root);w=read(root/'worker_result_v1.json');token=read(root/'owner_token_v1.json')
    require(w['failure'] is None and w['protocol_sha256']==token['protocol_sha256'] and w['attempt_nonce']==token['nonce']
        and w['fields']==7200 and w['model_parameter_VJPs']==w['opened_TRAIN_label_payload_reads']==3
        and w['all_states_unchanged'] and w['committed_updates']==w['parameter_perturbations']==w['optimizer_instances']==0,'Exact immutable three-VJP completion')
    old=p['Wayne_range_binding'];require(file_binding(old['path'])==old,'Reuse original Wayne vector')
    with np.load(old['path'],allow_pickle=False) as z:way=[z['range_'+k].astype(np.float64) for k in ('DC','AC')]
    flat=lambda a:np.concatenate([x.ravel() for x in a])
    gradients=[flat(way)];bindings=[old];witnesses=[];scalar_parity=[]
    b=p['finite_witness_point_package_binding'];require(file_binding(b['path'])==b,'Old finite point bytes, no application')
    with np.load(b['path'],allow_pickle=False) as z:delta=flat([z['plus_'+k].astype(np.float64)-z['baseline_'+k].astype(np.float64) for k in ('DC','AC')])
    old_readback=read(p['transfer_readback_binding']['path']);gate=read(p['rule_binding']['path'])['numeric_gate']
    for i,(row,record) in enumerate(zip(p['cohort'],w['derivatives'])):
        require(record['identity']==row['identity'] and record['fields']==2400 and record['global_fields']==2400*(i+1),'Three exact fixed source derivative records')
        b=record['gradient_binding'];require(file_binding(b['path'])==b,'Durable full parameter gradient')
        with np.load(b['path'],allow_pickle=False) as z:blocks=[z[k].astype(np.float64) for k in ('DC','AC')]
        require([x.shape for x in blocks]==[(24,65),(24,64)] and all(np.isfinite(x).all() for x in blocks),'Full3096 derivative, same coordinate order')
        gradients.append(flat(blocks));bindings.append(b)
        generation=read(record['generation_binding']['path']);require(generation['same_point_all_arrays_exact'] and generation['source_parameter_hash']==p['expected_original_parameter_hash'],'Same parameter point and full saved baseline')
        b=generation['arrays_binding'];require(file_binding(b['path'])==b,'Saved full forward arrays')
        with np.load(b['path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
        require(_verify_arrays(arrays,np)==generation['protection'],'Archived own-history and protection')
        b=record['endpoint_binding'];require(file_binding(b['path'])==b,'Already parsed TRAIN target cache')
        with np.load(b['path'],allow_pickle=False) as z:target=z['target'].copy();mean=z['mean'].copy();std=z['std'].copy()
        pair=lambda motion:features(training_pair2(motion,mean,std,layout()[0]),FOREARMS)
        cpu=paired_training_discrepancy(pair(arrays['candidate_committed']),pair(target))['loss']
        require(abs(cpu-row['baseline_range_CPU'])<=1e-12+1e-12*abs(cpu) and abs(cpu-record['scalar'])<=2e-6*max(1.,abs(cpu)),'Independent original range scalar at same baseline')
        scalar_parity.append(dict(identity=row['identity'],FP32=record['scalar'],CPU=cpu,previous_CPU=row['baseline_range_CPU']))
        previous=old_readback['source_results'][i];require(previous['identity']==row['identity'],'Existing finite response identity')
        observed=previous['metrics']['plus']['range']-previous['metrics']['baseline']['range'];predicted=math.fsum(float(a)*float(b) for a,b in zip(gradients[-1],delta))
        tau=gate['tau_absolute']+gate['tau_relative']*abs(cpu);limit=2*tau+gate['central_remainder_relative']*abs(predicted)
        witness=dict(identity=row['identity'],observed_plus_change=observed,predicted_plus_change=predicted,absolute_error=abs(observed-predicted),limit=limit,
            resolved=abs(predicted)>gate['span_resolution_factor']*2*tau,consistent=abs(observed-predicted)<=limit,
            kind='SAVED_ONE_SIDED_WITNESS_NOT_A_NEW_CENTRAL_DIFFERENCE',new_model_calls=0)
        witnesses.append(witness)
    require(len(gradients)==4 and len(w['derivatives'])==3,'Wayne reused plus exactly three new vectors')
    supported=all(x['resolved'] and x['consistent'] for x in witnesses)
    geometry=analyze(np.stack(gradients)) if supported else None
    if geometry is not None:bounded_json(root/'four_range_geometry_v1.json',dict(**geometry,source_order=p['source_order'],gradient_bindings=bindings))
    result=dict(status='FOUR_SOURCE_RANGE_DERIVATIVES_AND_SAVED_GEOMETRY_COMPLETE' if supported else 'THREE_RANGE_VJPS_COMPLETE_WITNESS_UNRESOLVED_GEOMETRY_NOT_ADMITTED',
        reused_parameter_gradient_count=1,new_parameter_VJPs=3,scalar_parity=scalar_parity,saved_one_sided_witnesses=witnesses,geometry=geometry,
        cached_TRAIN_target_archive_parses=3,new_direct_label_payload_reads=0,new_model_calls=0,new_AD=0,committed_updates=0,
        other_quality_constraints_feasible='UNKNOWN',full_quality_evaluated=False,training_admitted=False,default_promotion=False,
        source_bindings=[file_binding(__file__),file_binding(root/'worker_result_v1.json'),p['transfer_readback_binding'],p['finite_witness_point_package_binding']]+bindings)
    bounded_json(root/'CPU_readback_v1.json',result);return result
