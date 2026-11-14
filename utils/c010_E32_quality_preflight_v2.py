"""All16 raw captures validated before any GT reader; physical math unchanged."""
import hashlib
import json
import math
import os
from pathlib import Path

from utils import c010_E32_quality_contract_v2 as C
from utils import c010_E32_quality_pipeline_v1 as BASE
from utils.c010_es_owned_process import bounded_json,file_binding,require

generate=BASE.generate
strength_case=BASE.strength_case
summarize_strength=BASE.summarize_strength
decide=BASE.decide


def verify_capture(p,m,raw,arrays,cached,np,*,origin):
    """No labels or scores; use the original history/protection/noise checks."""
    from utils.c010_arm_zero_update_pipeline import CAPTURE_SCHEMA,_verify_arrays,_numpy_hash
    require(origin in ('synthetic_fixture','prospective_quality'),'Explicit raw-preflight provenance')
    C.case_check(p,m)
    require(raw['schema']==CAPTURE_SCHEMA and raw['status']=='COMPLETE_ZERO_UPDATE_CAPTURE'
        and raw['origin']==('synthetic_fixture' if origin=='synthetic_fixture' else 'prospective_capture'),'Complete original generic capture origin')
    require(raw['identity']==m['identity'] and raw['residual_sha256']==m['head_sha256'],'Raw capture belongs to this E32 endpoint/case')
    require(raw['endpoint_update'] is None and raw['residual_training_lineage']=='NOT_OBSERVED_BY_CAPTURE','Generic capture does not impersonate trained endpoint')
    require(all(type(raw[k]) is int and raw[k]==0 for k in ('optimizer_updates','backward_calls')) and raw['build_graph'] is False and raw['temporary_hooks_removed'] is True,'Graph-free immutable capture record')
    require(raw['attempted_field_calls']==dict(reference=800,candidate=800),'Complete root field counts')
    expected=dict(reference=800,candidate=800,stage_protected_values=4569600,committed_protected_values=10080,history_protected_values=10080)
    require(all(type(raw['executor_counts'][k]) is int and raw['executor_counts'][k]==v for k,v in expected.items()),'Complete original stage/commit/history support')
    protection=_verify_arrays(arrays,np)
    require(protection==raw['recomputed_protection'] and protection['protected_values_equal'] is True,'Raw own histories,stitch,protection and declaration agree')
    noise=[{key:_numpy_hash(arrays[f'noise_{key}_{i}']) for key in ('initial','prefix')} for i in range(4)]
    noise_sha=hashlib.sha256(json.dumps(noise,sort_keys=True,separators=(',',':')).encode('utf8')).hexdigest()
    require(noise_sha==raw['noise_sha256']==cached['baseline']['noise_sha256'] and raw['conditions_sha256']==cached['baseline']['conditions_sha256'],'Raw noise and conditions match cached C32 reference')
    return dict(index=m['index'],identity=m['identity'],head_sha256=m['head_sha256'],noise_sha256=noise_sha,conditions_sha256=raw['conditions_sha256'],protection=protection)


def preflight_all(p,index,cached,*,read_manifest,read_arrays,np,check,origin,on_failure=lambda report:None):
    require(len(index['cases'])==16 and [m['index'] for m in index['cases']]==list(range(16)),'Every original case must preflight before labels')
    old={(r['clip'],r['seed']):r for r in cached}
    require(len(cached)==len(old)==16,'Complete cached C32 reference metadata')
    rows=[]
    try:
        for m in index['cases']:
            check();raw=read_manifest(m);arrays=read_arrays(m)
            key=m['identity']['clip'],m['identity']['seed'];require(key in old,'Exact cached reference case')
            rows.append(verify_capture(p,m,raw,arrays,old[key],np,origin=origin));del arrays;check()
    except BaseException as exc:
        on_failure(dict(status='RAW_PREFLIGHT_STOP_BEFORE_LABEL_READER',origin=origin,validated_cases=len(rows),label_payload_reads=0,
            error_type=type(exc).__name__,error=str(exc),metrics_computed=False));raise
    return dict(status='SYNTHETIC_RAW_PREFLIGHT_TEST_ONLY' if origin=='synthetic_fixture' else 'ALL16_RAW_CAPTURE_PREFLIGHT_PASS_NOT_METRICS',
        origin=origin,cases=rows,validated_cases=16,label_payload_reads=0,metrics_computed=False,AD=0,updates=0)


def score(p,token,root,check):
    os.environ['CUDA_VISIBLE_DEVICES']='-1';root=Path(root)
    index,accepted=C.label_barrier(p,token,root)  # Before arrays, stats or labels.
    import numpy as np
    from scipy.spatial.transform import Rotation
    from utils.c010_arm_zero_update_pipeline import _read_capture_arrays
    from utils.c010_W544_quality_capture_v1 import measure_capture
    from utils.c010_es_bound_inputs import BoundInputs
    from assets.analyze_c010_C32_residual_transfer_v1 import old_math
    cached=C.read(p['C32_metrics_binding']['path'])['cases']
    preflight=preflight_all(p,index,cached,read_manifest=lambda m:C.read(m['component_manifest_binding']['path']),
        read_arrays=lambda m:_read_capture_arrays(m['arrays_binding']['path'],np),np=np,check=check,origin='prospective_quality',
        on_failure=lambda report:bounded_json(root/'raw_preflight_failure_v2.json',dict(report,protocol_sha256=C.digest(p),attempt_nonce=token['nonce'])))
    preflight.update(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'])
    bounded_json(root/'raw_preflight_v2.json',preflight)
    for binding in accepted:require(file_binding(binding['path'])==binding,'Accepted captures unchanged through preflight')
    cached_index={(r['clip'],r['seed']):r for r in cached}
    mean=np.load(p['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64);std=np.maximum(np.load(p['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
    require(mean.shape==std.shape==(141,) and np.isfinite(mean).all() and np.isfinite(std).all(),'Original fixed physical normalization')
    functions=old_math(np,Rotation)
    def physical(x):
        rotations=functions['axis_angle_rotations'](x[:,:141].astype(np.float64),mean,std)
        return np.diff(functions['velocity'](rotations)*math.pi/180*15,n=2,axis=0)*15**2
    inputs=BoundInputs(p,check_budget=check,read_receipt=lambda row:None)
    rows=[];strength_rows=[];requests=returns=0;failure=None
    try:
        for m in index['cases']:
            check();raw=C.read(m['component_manifest_binding']['path']);arrays=_read_capture_arrays(m['arrays_binding']['path'],np)
            require(raw['identity']==m['identity'] and raw['residual_sha256']==m['head_sha256'],'Generic component belongs to E32 wrapper')
            for name in ('component_manifest_binding','arrays_binding'):require(file_binding(m[name]['path'])==m[name],'Current case bytes unchanged before labels')
            verify_capture(p,m,raw,arrays,cached_index[m['identity']['clip'],m['identity']['seed']],np,origin='prospective_quality')
            s=strength_case(p,m['index'],arrays,np,physical);strength_rows.append(s)
            requests+=1;require(requests<=16,'Unique fixed label request cap')
            label=inputs.development_label(m['identity']);returns+=1
            bounded_json(root/f'label_read_{returns:02d}.json',dict(identity=m['identity'],ordinal=returns,protocol_sha256=C.digest(p),attempt_nonce=token['nonce']))
            metrics=measure_capture(dict(protection=raw['recomputed_protection'],conditions_sha256=raw['conditions_sha256'],noise_sha256=raw['noise_sha256']),arrays,label)
            for side,energies in s['arms'].items():
                for name,key in (('baseline','E9_energy'),('candidate','E32_energy')):
                    value=metrics[name]['self_motion']['gesture_jerk/interior/'+side]['prediction_energy'];expected=energies[key]
                    require(abs(value-expected)<=1e-7+1e-9*abs(value),'Original physical jerk and strength parity')
            rows.append(dict(schema='c010_E32_quality_row_v1',origin='prospective_quality',endpoint_update=32,protected_values_equal=True,**m['identity'],**metrics));del arrays
        require(requests==returns==inputs.payload_reads==len(rows)==16,'Complete unique label and metric support')
        strength=summarize_strength(strength_rows,p['data']['development']);decision=decide(rows,cached,p['data']['development'],strength,origin='prospective_quality')
        decision.update(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'])
        bounded_json(root/'paired_metrics_v1.json',dict(schema='c010_E32_quality_metrics_v1',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],origin='prospective_quality',cases=rows,label_reads=16,AD=0,updates=0))
        bounded_json(root/'strength_v1.json',dict(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],cases=strength_rows,summary=strength))
        bounded_json(root/'quality_decision_v1.json',decision)
        for b in accepted:require(file_binding(b['path'])==b,'Accepted generation unchanged through score')
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:bounded_json(root/'scorer_status_v1.json',dict(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],failure=failure,label_requests=requests,label_returns=returns,AD=0,updates=0))

