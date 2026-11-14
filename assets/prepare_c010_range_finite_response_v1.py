"""Freeze three CPU parameter copies and numerical gates; no inference launcher."""
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
from utils import c010_range_finite_response_v1 as F

OUT=ROOT/'logs/c010_range_finite_response_design_20261026'
OLD=ROOT/'logs/c010_forearm_range_parameter_v5_real_20261025T212115Z'
read=lambda path:json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    rule=read(OUT/'frozen_rule_v1.json')
    require(rule['epsilon_numerator']==1 and rule['epsilon_denominator']==1024 and rule['candidate']=='plus','Prior fixed radius and candidate')
    for b in rule['source_bindings']:require(file_binding(b['path'])==b,'Completed derivative evidence unchanged')
    p=read(OLD/'enabled_protocol_v5.json');w=read(OLD/'actual_run/worker_result_v1.json')
    digest=hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    require(digest==w['protocol_sha256'] and w['all_states_unchanged'],'Exact completed source protocol')
    row=p['endpoint']['snapshot'];binding=row['binding'];require(file_binding(binding['path'])==binding,'Bound small W544 snapshot')
    # Parse the small historical container on CPU. No parent checkpoint,
    # optimizer object, moments restore, gradient calculation or CUDA context.
    import torch
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    require(not torch.cuda.is_initialized(),'CPU-only preparation')
    bundle=torch.load(binding['path'],map_location='cpu',weights_only=True)
    require(bundle['absolute_step']==544 and _tree_hash(bundle['new_parameters'])==row['new_parameter_sha256']==w['restored_parameter_hash'],'Original W544 parameter identity')
    theta=tuple(bundle['new_parameters']['V_'+b].detach().numpy().copy() for b in F.BLOCKS)
    del bundle
    with np.load(w['derivatives_binding']['path'],allow_pickle=False) as z:
        gradients={name:tuple(z[name+'_'+b].copy() for b in F.BLOCKS) for name in F.OBS}
    points,delta,direction=F.points(theta,gradients['range'],float(rule['epsilon_numerator']/rule['epsilon_denominator']))
    epsilon=1/1024
    norms={name:float(np.linalg.norm(np.concatenate([a.ravel() for a in ds]))) for name,ds in delta.items()}
    require(norms['baseline']==0 and norms['plus']>0 and norms['minus']>0,'Nonzero representable counterfactual copies')
    require(abs(np.linalg.norm(np.concatenate([a.ravel() for a in direction]))-1)<1e-14,'Independent unit direction norm')
    rounding={name:float(np.linalg.norm(np.concatenate([(d-sign*epsilon*v).ravel() for d,v in zip(delta[name],direction)]))/epsilon)
        for name,sign in [('plus',1),('minus',-1)]}
    require(max(rounding.values())<math.sqrt(np.finfo(np.float32).eps),'FP32 point rounding below fixed numerical scale')
    prediction=F.predictions(gradients,delta)
    cpu=read(OLD/'actual_run/CPU_readback_v1.json');baseline={k:cpu['observable_parity'][k]['CPU'] for k in F.OBS}
    linear={point:{k:baseline[k]+prediction[point][k] for k in F.OBS} for point in points}
    gate=rule['numeric_gate'];affine=F.decide(linear,prediction,gate)
    require(affine['status']=='FINITE_LOCAL_SUPPORTED','Fixed radius produces resolved first-order predictions, not an actual finite result')
    fixtures=[]
    def fixture(name,values,predicted,expected):
        got=F.decide(values,predicted,gate)['status'];require(got==expected,'New numerical gate fixture: '+name);fixtures.append(dict(name=name,status=got))
    clone=lambda x:json.loads(json.dumps(x))
    fixture('independent_affine_response',linear,prediction,'FINITE_LOCAL_SUPPORTED')
    values=clone(linear);values['plus']['jerk_left']=baseline['jerk_left']+1
    fixture('range_gain_cannot_hide_jerk_regression',values,prediction,'REGRESSION_STOP')
    zero={point:{k:0. for k in F.OBS} for point in points};flat={point:dict(baseline) for point in points}
    fixture('unresolved_probe_is_inconclusive',flat,zero,'INCONCLUSIVE_PREDICTION_UNRESOLVED')
    values={point:{k:baseline[k]+.5*prediction[point][k] for k in F.OBS} for point in points}
    fixture('favorable_but_nonlinear_is_separate',values,prediction,'INCONCLUSIVE_NONLINEAR_RESPONSE')
    values=clone(linear);values['plus']['range']=baseline['range'];values['minus']['range']=baseline['range']-(prediction['plus']['range']-prediction['minus']['range'])
    fixture('central_agreement_without_range_gain',values,prediction,'INCONCLUSIVE_RANGE_RESPONSE_TOO_SMALL')
    for name,values in [('missing_opposite_point',{k:v for k,v in linear.items() if k!='minus'}),('nonfinite_score',clone(linear))]:
        if name=='nonfinite_score':values['plus']['arm_pose']=float('nan')
        try:F.decide(values,prediction,gate)
        except ValueError:fixtures.append(dict(name=name,status='REJECTED'))
        else:raise ValueError('Malformed finite response accepted: '+name)
    arrays={point+'_'+b:a for point,qs in points.items() for b,a in zip(F.BLOCKS,qs)}
    arrays.update({'direction_'+b:d for b,d in zip(F.BLOCKS,direction)})
    pack=OUT/'finite_parameter_points_v1.npz'
    with pack.open('xb') as f:np.savez_compressed(f,**arrays)
    with np.load(pack,allow_pickle=False) as saved:
        require(set(saved.files)==set(arrays) and all(np.array_equal(saved[k],a) for k,a in arrays.items()),'Exact point package readback')
    require(file_binding(binding['path'])==binding and not torch.cuda.is_initialized(),'Original snapshot unchanged, no CUDA')
    changed={name:sum(int(np.count_nonzero(q!=b)) for q,b in zip(qs,theta)) for name,qs in points.items()}
    result=dict(status='FINITE_PARAMETER_COPIES_AND_NUMERICAL_GATES_CPU_PASS_NOT_FINITE_INFERENCE',epsilon=epsilon,
        baseline_parameter_L2=float(np.linalg.norm(np.concatenate([a.astype(np.float64).ravel() for a in theta]))),
        actual_parameter_delta_L2=norms,changed_coordinates=changed,relative_rounding_error_L2=rounding,predicted_changes=prediction,
        predicted_resolution={k:v['central_resolved'] for k,v in affine['rows'].items()},fixtures=fixtures,fixture_count=len(fixtures),
        snapshot_containers_deserialized_on_CPU=1,historical_moments_parsed_not_restored=True,parent_checkpoints_loaded=0,
        label_payload_reads=0,target_archive_reads=0,model_calls=0,AD=0,optimizer_instances=0,live_parameter_writes=0,committed_updates=0,
        temporary_CPU_point_copies=2,CUDA_initialized=False,point_package_binding=file_binding(pack),
        source_bindings=[file_binding(x) for x in (Path(__file__),Path(F.__file__),OUT/'frozen_rule_v1.json',OLD/'enabled_protocol_v5.json',OLD/'actual_run/CPU_readback_v1.json')]+[binding,w['derivatives_binding']])
    bounded_json(OUT/'CPU_preparation_v1.json',result)
    design=dict(schema='c010_range_finite_response_disabled_design_v1',status='FINITE_RESPONSE_DESIGNED_CPU_PREPARED_RUNTIME_NOT_IMPLEMENTED',
        rule_binding=file_binding(OUT/'frozen_rule_v1.json'),CPU_binding=file_binding(OUT/'CPU_preparation_v1.json'),point_package_binding=file_binding(pack),
        training_point=p['source'],noise_seed=p['noise_seed'],quality_protocol_binding=p['quality_protocol_binding'],source_endpoint=p['endpoint'],
        baseline_archive_binding=w['endpoint_binding'],expected_original_parameter_hash=w['restored_parameter_hash'],
        generation_score_isolation='Generator receives parameter-only copies plus original conditions/noise. Direction is TRAIN-target-informed. Scorer alone opens one saved TRAIN target/statistics archive after all three captures.',
        fresh_baseline_required=True,baseline_arrays_must_exactly_equal_saved=True,reference_across_points_exact=True,protected_coordinates_exact=168,
        independent_cases=1,parameter_points=3,full_own_history_each_point=True,build_graph=False,
        budget=rule['future_budget'],resource_limits={**p['limits'],'worker_seconds':600,'watchdog_seconds':660,'owner_seconds':720},
        runtime_requirements=['Reuse owned native Job/watchdog/resource/STOP controls; one separate consumed scope, no retry or extension.',
            'Restore W544 once and verify original source; each serial point uses a distinct nonaliasing adapter parameter copy, fixed parents/base/geometry/features.',
            'No mutation of original W544 adapter, checkpoint, optimizer state or default inference. Verify point-copy bytes before/after each graph-free full chain.',
            'Persist raw committed/window/prefix/mask/noise arrays and field/identity receipts before scoring. Own candidate history and independent reference remain intact.',
            'All three full captures before opening saved TRAIN target. Reproduce baseline exactly; compare all references/protected coordinates and validate full state/resource closure.',
            'Use same five CPU physical definitions; evaluate fixed plus candidate, opposite point only as control. Do not choose the better sign, radius, source or noise.',
            'Pass the new numerical decision only after independent capture/source/state closure gates; this is not the existing development-quality gate or training admission.'],
        execution_enabled=False,execution_ready=False,training_authorized=False,committed_updates_permitted=False,
        temporary_inference_point_copies_permitted_only_in_separate_future_scope=True,runtime_entry=None,
        automatic_retry=False,automatic_extension=False,default_promotion=False,queued_actions=[])
    bounded_json(OUT/'disabled_design_v1.json',design)
    bounded_json(OUT/'final_handoff_v1.json',dict(status=design['status'],new_model_calls=0,new_AD=0,new_label_payload_reads=0,updates=0,
        finite_inference_executed=False,runtime_implemented=False,execution_enabled=False,automatic_retry=False,queued_actions=[],
        bindings=[file_binding(OUT/n) for n in ('frozen_rule_v1.json','finite_parameter_points_v1.npz','CPU_preparation_v1.json','disabled_design_v1.json')]))
    print(json.dumps({k:result[k] for k in ('status','epsilon','baseline_parameter_L2','actual_parameter_delta_L2','changed_coordinates','relative_rounding_error_L2','predicted_changes','fixture_count')},indent=2))


if __name__=='__main__':main()
