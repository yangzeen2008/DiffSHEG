"""One original-radius FP32 packet for the saved common direction, no sampling."""
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding
from utils.c010_range_finite_readback_v1 import read,point_hash

OUT=ROOT/'logs/c010_common_finite_design_20261026'
DESIGN=ROOT/'logs/c010_common_direction_design_20261026'


def main():
    OUT.mkdir(exist_ok=False);plan=read(DESIGN/'disabled_finite_validation_v1.json');h=read(DESIGN/'final_handoff_v1.json')
    require(h['status']=='CPU_COMMON_DIRECTION_FOUR_RANGE_AND_SIX_WAYNE_COSTS_SUPPORTED_PENDING_FINITE_ALL4_QUALITY'
        and plan['epsilon']==1/1024 and plan['future_field_cap']==6400,'One fixed four-source candidate design')
    for b in h['source_bindings']:require(file_binding(b['path'])==b,'Saved common-direction evidence intact')
    b=plan['frozen_original_baseline_parameter_bytes_binding'];require(file_binding(b['path'])==b,'Exact original parameter bytes')
    with np.load(b['path'],allow_pickle=False) as z:theta=[z['baseline_'+k].copy() for k in ('DC','AC')]
    b=plan['direction_binding'];require(file_binding(b['path'])==b,'Exact selected common unit direction')
    with np.load(b['path'],allow_pickle=False) as z:direction=[z[k].copy() for k in ('DC','AC')]
    manifest=read(plan['baseline_reuse_manifest_binding']['path'])
    require(point_hash(theta)==manifest['expected_original_parameter_hash'] and abs(sum(float(np.sum(d*d)) for d in direction)-1)<1e-12,'Original point and saved unit direction')
    plus=[(a.astype(np.float64)+1/1024*d).astype(np.float32) for a,d in zip(theta,direction)]
    delta=np.concatenate([(a.astype(np.float64)-b.astype(np.float64)).ravel() for a,b in zip(plus,theta)])
    rows=read(DESIGN/'ten_vector_inventory_and_Gram_v1.json')['rows'];predictions=[]
    for row in rows:
        require(file_binding(row['binding']['path'])==row['binding'],'Known full gradient binding')
        with np.load(row['binding']['path'],allow_pickle=False) as z:g=np.concatenate([z[k].astype(np.float64).ravel() for k in row['keys']])
        value=math.fsum(float(a)*float(b) for a,b in zip(g,delta));require(value<0,'Actual FP32 delta preserves all10 strict benefit signs')
        predictions.append(dict(name=row['name'],identity=row['source_identity'],predicted_plus_change=value))
    target=np.concatenate([d.ravel()/1024 for d in direction]);error=float(np.linalg.norm(delta-target)/(1/1024))
    require(error<math.sqrt(np.finfo(np.float32).eps),'Representable original-radius common step')
    packet=OUT/'fixed_common_points_v1.npz';payload={name+'_'+k:a for name,blocks in [('baseline',theta),('plus',plus),('direction',direction)] for k,a in zip(('DC','AC'),blocks)}
    with packet.open('xb') as f:np.savez_compressed(f,**payload)
    with np.load(packet,allow_pickle=False) as z:require(set(z.files)==set(payload) and all(np.array_equal(z[k],v) for k,v in payload.items()),'Exact fixed packet readback')
    cpu_binding=file_binding(ROOT/'logs/c010_cached_baseline_CPU_20261026/CPU_result_v1.json');cpu=read(cpu_binding['path'])
    require(cpu['status']=='NEW_CACHED_BASELINE_PAIR_CPU4_PASS' and cpu['check_count']==4,'Only new cache-reuse component proof')
    for b in cpu['source_bindings']:require(file_binding(b['path'])==b,'Frozen cache-reuse proof sources')
    bounded_json(OUT/'frozen_rule_v1.json',dict(status='COMMON_FOUR_SOURCE_CACHED_BASELINE_RULE_FIXED_BEFORE_OUTPUTS',
        epsilon=1/1024,candidate='plus',point_rule='FP32(FP64(original_W544)+epsilon*saved_common_direction), no renormalization or search',
        new_cases=4,saved_baselines_reused=4,new_fields=6400,AD=0,new_parameter_VJPs=0,
        acceptance='Each source range decreases beyond original tau; four other metric costs do not increase beyond original tau; all14 native amplitude absolute errors do not increase, tolerance0. All4 sources required.',
        target_policy='All4 candidate captures and native worker exit before parsing4 already-exposed target caches. No direct label/development/sealed reads.',
        direction_binding=plan['direction_binding'],cached_baseline_plan_binding=file_binding(DESIGN/'disabled_finite_validation_v1.json'),
        original_quality_gates_unchanged=True,coefficient_or_radius_scan=False,training_authorized=False,automatic_retry=False,queued_actions=[]))
    paths=[__file__,ROOT/'assets/run_c010_common_finite_v1.py',ROOT/'utils/c010_common_finite_capture_v1.py',ROOT/'utils/c010_common_finite_readback_v1.py',
        DESIGN/'final_handoff_v1.json',DESIGN/'ten_vector_inventory_and_Gram_v1.json',DESIGN/'disabled_finite_validation_v1.json',
        plan['baseline_reuse_manifest_binding']['path'],plan['frozen_original_baseline_parameter_bytes_binding']['path'],plan['direction_binding']['path'],OUT/'frozen_rule_v1.json']
    for path in paths:
        if Path(path).suffix=='.py':compile(Path(path).read_text(encoding='utf-8'),str(path),'exec')
    sources=[file_binding(x) for x in paths]+[row['binding'] for row in rows]+cpu['source_bindings']+[cpu_binding]
    bounded_json(OUT/'CPU_preparation_v1.json',dict(status='FIXED_COMMON_PACKET_ALL10_NEGATIVE_AND_CACHE_PROOF_PASS_NOT_INFERENCE',
        point_package_binding=file_binding(packet),expected_original_parameter_hash=point_hash(theta),candidate_parameter_hash=point_hash(plus),
        direction_binding=plan['direction_binding'],predicted_plus_changes=predictions,relative_FP32_rounding_error_L2=error,
        new_model_calls=0,new_AD=0,new_label_payload_reads=0,new_target_archive_parses=0,committed_updates=0,
        temporary_CPU_nonbaseline_parameter_points=1,source_bindings=list({b['path']:b for b in sources}.values())))
    print(dict(status='COMMON_FP32_PACKET_ALL10_NEGATIVE',relative_rounding_error=error,predicted_changes={row['name']:row['predicted_plus_change'] for row in predictions}))


if __name__=='__main__':main()
