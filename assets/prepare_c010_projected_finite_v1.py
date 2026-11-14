"""Freeze the saved projected direction, original radius and all14 native guards."""
import copy
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding
from utils.c010_range_finite_readback_v1 import read,point_hash
from utils.c010_native_arm_amplitude_v1 import measure,classify,combine

OUT=ROOT/'logs/c010_projected_finite_design_20261026'
PARAMETER=ROOT/'logs/c010_right_block_parameter_real_20261025T223048Z'
FINITE=ROOT/'logs/c010_range_finite_v2_real_20261025T220637Z'


def main():
    OUT.mkdir(exist_ok=False);h=read(PARAMETER/'final_handoff_v1.json');oldp=read(FINITE/'enabled_protocol_v2.json')
    direction_binding=h['projected_direction_binding'];require(file_binding(direction_binding['path'])==direction_binding,'Saved independently verified parameter direction')
    bounded_json(OUT/'frozen_rule_v1.json',dict(status='FIXED_SINGLE_CONSTRAINT_DIRECTION_RADIUS_AND_NATIVE14_GUARD_BEFORE_NEW_FINITE_OUTPUTS',
        direction_binding=direction_binding,epsilon=1/1024,point_order=['baseline','plus','minus'],candidate='plus',
        point_rule='FP32(FP64(original_W544_V)+sign*epsilon*saved_unit_direction); no renormalization or new margin.',
        core_five_rule_binding=oldp['rule_binding'],allowed_native_amplitude_regressions=0,native_amplitude_tolerance_added=0,
        native_support='Original left/right full60 plus all six10-frame blocks,14 readings. Same original ordered-pair RMS and absolute GT error.',
        native_guard='Every plus absolute amplitude error must be <= its baseline error; opposite point is control only.',
        boundary_cost_policy='Known constrained cost has zero first-order slope. Test actual nonincrease; do not demand its central span be nonzero. Original five-metric central gates stay unchanged.',
        training_authorized=False,new_gradient_batches=0,coefficient_margin_or_radius_search=False,automatic_retry=False,queued_actions=[]))
    with np.load(oldp['point_package_binding']['path'],allow_pickle=False) as z:theta=[z['baseline_'+b].copy() for b in ('DC','AC')]
    require(point_hash(theta)==oldp['expected_original_parameter_hash'],'Exact original parameter baseline')
    with np.load(direction_binding['path'],allow_pickle=False) as z:direction=[z[b].copy() for b in ('DC','AC')]
    require(all(a.shape==b.shape and np.isfinite(b).all() for a,b in zip(theta,direction)) and abs(sum(float(np.sum(a*a)) for a in direction)-1)<1e-12,'Saved direction already unit; do not renormalize')
    points={'baseline':theta}
    for point,sign in [('plus',1),('minus',-1)]:points[point]=[(a.astype(np.float64)+sign/1024*d).astype(np.float32) for a,d in zip(theta,direction)]
    delta={point:[a.astype(np.float64)-b.astype(np.float64) for a,b in zip(values,theta)] for point,values in points.items()}
    previous=read(ROOT/'logs/c010_forearm_range_parameter_v5_real_20261025T212115Z/actual_run/worker_result_v1.json')['derivatives_binding']
    require(file_binding(previous['path'])==previous,'Five old parameter gradients reused')
    with np.load(previous['path'],allow_pickle=False) as z:g={name:[z[name+'_'+b].astype(np.float64) for b in ('DC','AC')] for name in ('range','jerk_left','jerk_right','jerk_right_hand','arm_pose')}
    dot=lambda a,b:math.fsum(float(x)*float(y) for aa,bb in zip(a,b) for x,y in zip(aa.flat,bb.flat))
    predicted={point:{name:dot(gradient,dd) for name,gradient in g.items()} for point,dd in delta.items()}
    require(all(v<0 for v in predicted['plus'].values()),'Five intended benefit signs preserved under actual FP32 rounding')
    with np.load(PARAMETER/'actual_run/block_parameter_gradient_v1.npz',allow_pickle=False) as z:normal=[z[b].astype(np.float64) for b in ('DC','AC')]
    cost_prediction={point:dot(normal,dd) for point,dd in delta.items()}
    pack=OUT/'fixed_projected_parameter_points_v1.npz'
    payload={point+'_'+b:a for point,aa in points.items() for b,a in zip(('DC','AC'),aa)}
    payload.update({'direction_'+b:d for b,d in zip(('DC','AC'),direction)})
    with pack.open('xb') as f:np.savez_compressed(f,**payload)
    with np.load(pack,allow_pickle=False) as z:require(set(z.files)==set(payload) and all(np.array_equal(z[k],a) for k,a in payload.items()),'Exact projected packet readback')
    errors={point:math.sqrt(sum(float(np.sum((a-sign/1024*d)**2)) for a,d in zip(delta[point],direction)))/(1/1024) for point,sign in [('plus',1),('minus',-1)]}
    require(max(errors.values())<math.sqrt(np.finfo(np.float32).eps),'Representable projected displacement')
    # New native-reader wiring is checked against already completed old finite
    # outputs; old scalar, interface and lifecycle suites are not replayed.
    b=oldp['target_archive_binding'];require(file_binding(b['path'])==b,'Same exposed archived TRAIN target')
    with np.load(b['path'],allow_pickle=False) as z:target=z['target'].copy();mean=z['mean'].copy();std=z['std'].copy()
    motions={};captures=[]
    for point in ('baseline','plus','minus'):
        m=read(FINITE/'actual_run'/point/'capture_manifest_v1.json');capture=m['arrays_binding'];require(file_binding(capture['path'])==capture,'Old completed finite control')
        with np.load(capture['path'],allow_pickle=False) as z:motions[point]=z['candidate_committed'].copy()
        captures.append(capture)
    import torch
    torch.set_num_threads(2);rows=measure(motions,target,mean,std);old=read(FINITE/'native_arm_amplitude_sideband_v1.json')['rows']
    maximum=max(abs(row['amplitude_radians'][point]-next(x for x in old if (x['start'],x['stop'],x['group'])==(row['start'],row['stop'],row['group']))['amplitude_radians'][point]) for row in rows for point in row['amplitude_radians'])
    require(maximum<=1e-12,'New all14 reader matches existing unchanged native amplitude evidence')
    old_core=read(FINITE/'actual_run/CPU_readback_v1.json')['local_decision'];native=classify(rows)
    require(len(native['regressions'])==1 and native['regressions'][0]['group']=='right_arm' and native['regressions'][0]['start']==40
        and combine(old_core,native)['status']=='PROJECTED_FINITE_CORE_PASS_NATIVE14_COST_REMAINS','Old counterexample cannot be hidden by five-metric success')
    equal=copy.deepcopy(rows)
    for row in equal:row['absolute_GT_errors_radians']['plus']=row['absolute_GT_errors_radians']['baseline'];row['plus_error_change']=0.
    require(combine(old_core,classify(equal))['status']=='PROJECTED_FINITE_LOCAL_AND_NATIVE14_SUPPORTED','Native equality is allowed without adding tolerance')
    try:classify(rows[:-1])
    except ValueError:missing=True
    else:missing=False
    require(missing and not torch.cuda.is_initialized(),'Missing amplitude coordinate rejected; no CUDA')
    paths=[Path(__file__),ROOT/'assets/run_c010_projected_finite_v1.py',ROOT/'utils/c010_projected_finite_readback_v1.py',ROOT/'utils/c010_native_arm_amplitude_v1.py',
        ROOT/'utils/rollout_objectives.py',OUT/'frozen_rule_v1.json',PARAMETER/'final_handoff_v1.json',direction_binding['path'],oldp['point_package_binding']['path'],previous['path'],
        PARAMETER/'actual_run/block_parameter_gradient_v1.npz',FINITE/'native_arm_amplitude_sideband_v1.json']
    paths=[Path(a) for a in paths]
    for path in paths:
        if path.suffix=='.py':compile(path.read_text(encoding='utf-8'),str(path),'exec')
    bounded_json(OUT/'CPU_preparation_v1.json',dict(status='FIXED_PROJECTED_POINTS_AND_NATIVE14_CPU_CHECKS_PASS_NOT_FINITE_INFERENCE',
        projected_direction_binding=direction_binding,point_package_binding=file_binding(pack),epsilon=1/1024,predicted_changes=predicted,
        known_boundary_cost_predicted_changes=cost_prediction,relative_rounding_error_L2=errors,
        native_reader_maximum_old_value_difference=maximum,new_native_guard_checks=['old_finite_counterexample_is_rejected','equal_native_errors_allowed','missing_coordinate_rejected'],
        old_CPU_suites_reused_not_rerun=True,new_model_fields=0,AD=0,optimizer_instances=0,committed_updates=0,live_model_parameter_writes=0,
        temporary_CPU_counterfactual_copies=2,cached_TRAIN_target_archive_parses=1,original_label_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
        real_projected_inference_executed=False,source_bindings=[file_binding(x) for x in paths]+captures))
    print(dict(status='PROJECTED_PACKET_AND_NATIVE14_GUARD_PREPARED',native_parity_max_error=maximum,cost_prediction=cost_prediction,new_model_fields=0))


if __name__=='__main__':main()
