"""One original-radius packet for saved eleven-row witness; no model or AD."""
import math
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,file_binding,bounded_json
from utils.c010_range_finite_readback_v1 import read,point_hash
PARENT=ROOT/'logs/c010_solomon_block_real_20261026T005704Z'
OUT=ROOT/'logs/c010_fixed11_finite_design_20261026'


def main():
    plan=read(PARENT/'disabled_next_fixed11_finite_v1.json');h=read(PARENT/'final_handoff_v1.json')
    require(plan['epsilon']==1/1024 and plan['future_field_cap']==6400 and h['strict_all11_saved_gradient_descent_exists']
        and h['resources_closed'] and h['committed_updates']==0,'One saved fixed11 witness and bounded validation')
    for b in h['source_bindings']:require(file_binding(b['path'])==b,'Closed single-normal proof inputs intact')
    bindings=[file_binding(__file__),file_binding(PARENT/'disabled_next_fixed11_finite_v1.json'),file_binding(PARENT/'final_handoff_v1.json')]
    def blocks(binding,prefix):
        require(file_binding(binding['path'])==binding,'Fixed original bytes');bindings.append(binding)
        with np.load(binding['path'],allow_pickle=False) as z:return [z[prefix+k].copy() for k in ('DC','AC')]
    theta=blocks(plan['frozen_original_baseline_parameter_bytes_binding'],'baseline_')
    direction=blocks(plan['direction_binding'],'')
    manifest=read(plan['saved_baselines_manifest_binding']['path']);bindings.append(plan['saved_baselines_manifest_binding'])
    require(point_hash(theta)==manifest['expected_original_parameter_hash']
        and abs(math.fsum(float(v*v) for d in direction for v in d.ravel())-1)<1e-12,'Original W544 and saved unit witness')
    plus=[(a.astype(np.float64)+1/1024*d).astype(np.float32) for a,d in zip(theta,direction)]
    delta=np.concatenate([(q.astype(np.float64)-a.astype(np.float64)).ravel() for a,q in zip(theta,plus)])
    registry=read(plan['eleven_registry_binding']['path']);bindings.append(plan['eleven_registry_binding'])
    require(len(registry['rows'])==11 and registry['saved_Gram_positive_definite'],'Exact original11 normals only')
    predictions=[]
    for row in registry['rows']:
        b=row['binding'];require(file_binding(b['path'])==b,'Known gradient preserved');bindings.append(b)
        with np.load(b['path'],allow_pickle=False) as z:values=np.concatenate([z[k].astype(np.float64).ravel() for k in row['keys']])
        require(values.shape==(3096,) and np.isfinite(values).all(),'Complete same3096 coordinates')
        value=math.fsum(float(a)*float(b) for a,b in zip(values,delta));require(value<0,'Actual FP32 displacement retains all11 strict descent signs')
        predictions.append(dict(name=row['name'],identity=row['source_identity'],predicted_plus_change=value))
    ideal=np.concatenate([d.ravel()/1024 for d in direction]);rounding=float(np.linalg.norm(delta-ideal)/(1/1024))
    require(rounding<math.sqrt(np.finfo(np.float32).eps),'Original rounding gate')
    OUT.mkdir(exist_ok=False);packet=OUT/'fixed11_parameter_points_v1.npz'
    arrays={name+'_'+key:value for name,items in [('baseline',theta),('plus',plus),('direction',direction)] for key,value in zip(('DC','AC'),items)}
    with packet.open('xb') as f:np.savez_compressed(f,**arrays)
    with np.load(packet,allow_pickle=False) as z:require(set(z.files)==set(arrays) and all(np.array_equal(z[k],v) for k,v in arrays.items()),'Fixed packet exact readback')
    oldrule=ROOT/'logs/c010_common_finite_design_20261026/frozen_rule_v1.json';rule=read(oldrule)
    rule.update(status='FIXED11_FOUR_SOURCE_RULE_FROZEN_BEFORE_NEW_OUTPUTS',direction_binding=plan['direction_binding'],
        cached_baseline_plan_binding=file_binding(PARENT/'disabled_next_fixed11_finite_v1.json'),eleven_registry_binding=plan['eleven_registry_binding'])
    bounded_json(OUT/'frozen_rule_v1.json',rule)
    paths=[ROOT/'assets/run_c010_fixed11_finite_v1.py',ROOT/'assets/audit_c010_fixed11_finite_v1.py',
        ROOT/'utils/c010_common_finite_capture_v1.py',ROOT/'utils/c010_common_finite_readback_v1.py',oldrule,OUT/'frozen_rule_v1.json']
    bindings += [file_binding(x) for x in paths]
    for x in paths:
        if x.suffix=='.py':compile(x.read_text(encoding='utf-8'),str(x),'exec')
    for b in bindings:require(file_binding(b['path'])==b,'Preparation inputs immutable')
    result=dict(status='FIXED11_PACKET_ALL11_NEGATIVE_NOT_INFERENCE',point_package_binding=file_binding(packet),
        expected_original_parameter_hash=point_hash(theta),candidate_parameter_hash=point_hash(plus),direction_binding=plan['direction_binding'],
        predicted_plus_changes=predictions,relative_FP32_rounding_error_L2=rounding,
        new_model_calls=0,new_AD=0,new_parameter_VJPs=0,new_target_archive_parses=0,new_label_payload_reads=0,committed_updates=0,
        temporary_CPU_nonbaseline_parameter_points=1,source_bindings=list({b['path']:b for b in bindings}.values()),queued_actions=[])
    bounded_json(OUT/'CPU_preparation_v1.json',result)
    print(dict(status=result['status'],rounding=rounding,predictions={p['name']:p['predicted_plus_change'] for p in predictions}))


if __name__=='__main__':main()
