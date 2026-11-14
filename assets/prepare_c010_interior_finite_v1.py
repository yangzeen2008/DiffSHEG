"""One fixed joint direction packet; reuse established scorer and lifecycle proofs."""
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding
from utils.c010_range_finite_readback_v1 import read,point_hash

OUT=ROOT/'logs/c010_interior_finite_design_20261026'
PARAMETER=ROOT/'logs/c010_left_block_parameter_real_20261025T230228Z'
RIGHT=ROOT/'logs/c010_right_block_parameter_real_20261025T223048Z'
FINITE=ROOT/'logs/c010_range_finite_v2_real_20261025T220637Z'
NATIVE_PROOF=ROOT/'logs/c010_projected_finite_design_20261026/CPU_preparation_v1.json'


def main():
    OUT.mkdir(exist_ok=False);h=read(PARAMETER/'final_handoff_v1.json');oldp=read(FINITE/'enabled_protocol_v2.json')
    require(h['status']=='ONE_NEW_LEFT_GRADIENT_SUPPORTS_JOINT_TWO_COST_FIRST_ORDER_DIRECTION_NOT_FINITE_QUALITY' and h['resources_closed']
        and h['committed_updates']==0 and not h['finite_joint_direction_evaluated'],'Completed zero-update joint direction only')
    for b in h['source_bindings']:require(file_binding(b['path'])==b,'Previous actual evidence intact')
    proof=read(NATIVE_PROOF)
    require(proof['status']=='FIXED_PROJECTED_POINTS_AND_NATIVE14_CPU_CHECKS_PASS_NOT_FINITE_INFERENCE','Reuse original native14 proof')
    for b in proof['source_bindings']:require(file_binding(b['path'])==b,'Native14 sources intact, no old tests replayed')
    direction_binding=h['projected_direction_binding'];require(file_binding(direction_binding['path'])==direction_binding,'Saved independently verified joint direction')
    from utils.c010_interior_direction_v1 import select
    new_cpu=ROOT/'logs/c010_interior_budget_CPU_20261026/CPU_result_v1.json'
    cpu=read(new_cpu);require(cpu['status']=='NEW_INTERIOR_RETENTION_BUDGET_CPU3_PASS' and cpu['check_count']==3,'New budget fixtures passed')
    for b in cpu['source_bindings']:require(file_binding(b['path'])==b,'Budget fixture sources frozen')
    def vector(binding):
        require(file_binding(binding['path'])==binding,'Existing derivative binding')
        with np.load(binding['path'],allow_pickle=False) as z:return np.concatenate([z[k].astype(np.float64).ravel() for k in ('DC','AC')])
    joint=vector(direction_binding)
    cost_bindings0=[read(parent/'actual_run/worker_result_v1.json')['gradient_binding'] for parent in (RIGHT,PARAMETER)]
    normals=np.stack([vector(b) for b in cost_bindings0])
    original_grad=read(ROOT/'logs/c010_forearm_range_parameter_v5_real_20261025T212115Z/actual_run/worker_result_v1.json')['derivatives_binding']
    require(file_binding(original_grad['path'])==original_grad,'Existing five gradients')
    with np.load(original_grad['path'],allow_pickle=False) as z:
        gs={name:np.concatenate([z[name+'_'+k].astype(np.float64).ravel() for k in ('DC','AC')]) for name in ('range','jerk_left','jerk_right','jerk_right_hand','arm_pose')}
    interior,geometry=select(joint,normals,gs,retention=.99)
    # Independent direct inequality check at the selected single coefficient.
    q=-(normals/np.linalg.norm(normals,axis=1)[:,None]).sum(axis=0)
    kappa=geometry['selected_kappa'];split=math.sqrt(.99);raw=joint+kappa*q
    require(all(float(g@raw)<=split*float(g@joint)+1e-12 for g in gs.values()) and np.linalg.norm(raw)<=1/split+1e-12,'Multiplicative retained-benefit inequalities')
    direction_path=OUT/'fixed_interior_direction_v1.npz'
    with direction_path.open('xb') as f:np.savez_compressed(f,DC=interior[:24*65].reshape(24,65),AC=interior[24*65:].reshape(24,64))
    old_direction_binding=direction_binding;direction_binding=file_binding(direction_path)
    bounded_json(OUT/'direction_design_v1.json',dict(status='ONE_CLOSED_FORM_INTERIOR_DIRECTION_RETAINS99_NO_SAMPLING',geometry=geometry,
        source_direction_binding=old_direction_binding,direction_binding=direction_binding,
        new_model_calls=0,new_AD=0,new_target_archive_parses=0,committed_updates=0,
        source_bindings=[file_binding(ROOT/'utils/c010_interior_direction_v1.py'),old_direction_binding,original_grad]+cost_bindings0))
    bounded_json(OUT/'frozen_rule_v1.json',dict(status='FIXED_INTERIOR_DIRECTION_RETAIN99_RADIUS_AND_NATIVE14_GUARD_BEFORE_OUTPUTS',
        direction_binding=direction_binding,epsilon=1/1024,point_order=['baseline','plus','minus'],candidate='plus',
        point_rule='FP32(FP64(original_W544_V)+sign*epsilon*saved_unit_direction); the one saved interior unit direction is not renormalized again or changed.',
        derivative_retention_budget=.99,direction_design_binding=file_binding(OUT/'direction_design_v1.json'),core_five_rule_binding=oldp['rule_binding'],allowed_native_amplitude_regressions=0,native_amplitude_tolerance_added=0,
        native_support='Original left/right full60 plus six10-frame blocks;14 original RMS amplitude absolute GT errors.',
        native_guard='Every plus amplitude error <= baseline; minus is control only. No tolerance added.',
        boundary_cost_policy='Both cost slopes must be strictly negative after one closed-form99percent-retention correction. Actual native14 strict gate and original five central gates unchanged.',
        old_native_proof_binding=file_binding(NATIVE_PROOF),training_authorized=False,new_gradient_batches=0,
        coefficient_margin_or_radius_search=False,automatic_retry=False,automatic_extension=False,queued_actions=[]))
    b=oldp['point_package_binding'];require(file_binding(b['path'])==b,'Original baseline packet')
    with np.load(b['path'],allow_pickle=False) as z:theta=[z['baseline_'+b].copy() for b in ('DC','AC')]
    require(point_hash(theta)==oldp['expected_original_parameter_hash'],'Exact original W544 baseline')
    with np.load(direction_binding['path'],allow_pickle=False) as z:direction=[z[b].copy() for b in ('DC','AC')]
    require(all(a.shape==d.shape and np.isfinite(d).all() for a,d in zip(theta,direction))
        and abs(sum(float(np.sum(d*d)) for d in direction)-1)<1e-12,'Direction already unit; do not renormalize')
    points={'baseline':theta}
    for point,sign in [('plus',1),('minus',-1)]:points[point]=[(a.astype(np.float64)+sign/1024*d).astype(np.float32) for a,d in zip(theta,direction)]
    delta={point:[a.astype(np.float64)-b.astype(np.float64) for a,b in zip(values,theta)] for point,values in points.items()}
    old=read(ROOT/'logs/c010_forearm_range_parameter_v5_real_20261025T212115Z/actual_run/worker_result_v1.json')['derivatives_binding']
    require(file_binding(old['path'])==old,'Five saved gradients only')
    with np.load(old['path'],allow_pickle=False) as z:g={name:[z[name+'_'+b].astype(np.float64) for b in ('DC','AC')] for name in ('range','jerk_left','jerk_right','jerk_right_hand','arm_pose')}
    dot=lambda a,b:math.fsum(float(x)*float(y) for aa,bb in zip(a,b) for x,y in zip(aa.flat,bb.flat))
    predicted={point:{name:dot(gradient,dd) for name,gradient in g.items()} for point,dd in delta.items()}
    require(all(v<0 for v in predicted['plus'].values()),'Actual rounded deltas retain original five benefit signs')
    old_joint=read(ROOT/'logs/c010_joint_finite_design_20261026/CPU_preparation_v1.json')['predicted_changes']['plus']
    rounded_retention={name:value/old_joint[name] for name,value in predicted['plus'].items()}
    require(min(rounded_retention.values())>=.99,'Actual FP32 delta retains99percent versus prior rounded joint delta')
    costs={};cost_bindings=[]
    for side,parent in [('right',RIGHT),('left',PARAMETER)]:
        b=read(parent/'actual_run/worker_result_v1.json')['gradient_binding'];require(file_binding(b['path'])==b,'Saved true boundary gradient')
        with np.load(b['path'],allow_pickle=False) as z:normal=[z[k].astype(np.float64) for k in ('DC','AC')]
        costs[side]={point:dot(normal,dd) for point,dd in delta.items()};cost_bindings.append(b)
        require(costs[side]['plus']<0,'Both actual FP32 displacement costs strictly decrease')
    pack=OUT/'fixed_projected_parameter_points_v1.npz';payload={point+'_'+b:a for point,values in points.items() for b,a in zip(('DC','AC'),values)}
    payload.update({'direction_'+b:d for b,d in zip(('DC','AC'),direction)})
    with pack.open('xb') as f:np.savez_compressed(f,**payload)
    with np.load(pack,allow_pickle=False) as z:require(set(z.files)==set(payload) and all(np.array_equal(z[k],a) for k,a in payload.items()),'New exact packet readback')
    errors={point:math.sqrt(sum(float(np.sum((a-sign/1024*d)**2)) for a,d in zip(delta[point],direction)))/(1/1024) for point,sign in [('plus',1),('minus',-1)]}
    require(max(errors.values())<math.sqrt(np.finfo(np.float32).eps),'Representable single-radius direction')
    paths=[Path(__file__),ROOT/'assets/run_c010_interior_finite_v1.py',PARAMETER/'final_handoff_v1.json',PARAMETER/'independent_joint_geometry_v1.json',
        OUT/'frozen_rule_v1.json',OUT/'direction_design_v1.json',ROOT/'utils/c010_interior_direction_v1.py',old_direction_binding['path'],ROOT/'logs/c010_joint_finite_design_20261026/CPU_preparation_v1.json',direction_binding['path'],old['path'],oldp['point_package_binding']['path'],NATIVE_PROOF]
    for path in paths:
        if Path(path).suffix=='.py':compile(Path(path).read_text(encoding='utf-8'),str(path),'exec')
    sources=list({b['path']:b for b in proof['source_bindings']+cost_bindings+cpu['source_bindings']+[file_binding(new_cpu)]+[file_binding(x) for x in paths]}.values())
    bounded_json(OUT/'CPU_preparation_v1.json',dict(status='FIXED_INTERIOR_POINTS_RETAIN99_AND_REUSED_NATIVE14_PROOF_NOT_FINITE_INFERENCE',
        projected_direction_binding=direction_binding,point_package_binding=file_binding(pack),epsilon=1/1024,predicted_changes=predicted,
        both_boundary_cost_predicted_changes=costs,relative_rounding_error_L2=errors,rounded_retained_slope_fractions=rounded_retention,
        native14_proof_reused_not_rerun=file_binding(NATIVE_PROOF),old_CPU_and_interface_suites_not_rerun=True,
        new_model_fields=0,AD=0,new_parameter_VJPs=0,optimizer_instances=0,committed_updates=0,live_model_parameter_writes=0,
        temporary_CPU_counterfactual_copies=2,cached_TRAIN_target_archive_parses=0,original_label_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
        real_joint_inference_executed=False,source_bindings=sources))
    print(dict(status='FIXED_INTERIOR_RETAIN99_PACKET_READY_NO_NEW_TARGET_OR_MODEL',known_boundary_predictions=costs))


if __name__=='__main__':main()
