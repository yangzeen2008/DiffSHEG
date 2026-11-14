"""Small saved-evidence inventory and four-source objective design; no model/AD."""
import math
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,file_binding,bounded_json
from utils.c010_range_finite_readback_v1 import read

OUT=ROOT/'logs/c010_four_source_feasibility_20261026'
WAYNE=ROOT/'logs/c010_interior_finite_real_20261025T232006Z'
TRANSFER=ROOT/'logs/c010_transfer_real_20261025T233253Z'
FIVE=ROOT/'logs/c010_forearm_range_parameter_v5_real_20261025T212115Z/actual_run'
RIGHT=ROOT/'logs/c010_right_block_parameter_real_20261025T223048Z/actual_run'
LEFT=ROOT/'logs/c010_left_block_parameter_real_20261025T230228Z/actual_run'
OLD=ROOT/'logs/e561_shared_gradient_two_case_response_20261020'


def main():
    start=time.monotonic();OUT.mkdir(exist_ok=False);bindings=[]
    def small(path):
        path=Path(path);require(path.stat().st_size<8<<20,'Small JSON evidence only')
        bindings.append(file_binding(path));return read(path)
    p0=small(WAYNE/'enabled_protocol_v1.json');pt=small(TRANSFER/'enabled_protocol_v1.json')
    require(p0['expected_original_parameter_hash']==pt['expected_original_parameter_hash']
        and p0['point_package_binding']==pt['point_package_binding'] and p0['projected_direction_binding']==pt['projected_direction_binding'],
        'Same immutable parameters/direction/radius across all four sources')
    first=small(WAYNE/'final_handoff_v1.json');native0=small(WAYNE/'actual_run/native_amplitude_readback_v1.json')
    transfer=small(TRANSFER/'actual_run/CPU_readback_v1.json');ind=small(TRANSFER/'independent_transfer_gate_v1.json')
    require(first['native14_status']=='NATIVE14_NONREGRESSION' and transfer['passed_source_count']==ind['passed_source_count']==0,'Positive local and negative transfer evidence preserved')
    cases=[dict(identity=p0['identity'],effects=first['metric_effects'],native=native0['rows'],passed=True)]
    for i,row in enumerate(transfer['source_results']):
        require(row['identity']==pt['cohort'][i]['identity'],'All remaining sources in original order')
        cases.append(dict(identity=row['identity'],effects=row['decision']['metric_effects'],native=row['native_rows'],passed=False))
    require(len({r['identity']['clip'] for r in cases})==4,'Four clips, not sixteen independent windows')
    aggregate={}
    for name in cases[0]['effects']:
        base=[c['effects'][name]['baseline'] for c in cases];plus=[c['effects'][name]['plus'] for c in cases]
        if name=='range':
            b=math.fsum(base)/4;q=math.fsum(plus)/4;method='equal-source arithmetic mean of raw range loss, rad^4'
        else:
            b=math.sqrt(math.fsum(v*v for v in base)/4);q=math.sqrt(math.fsum(v*v for v in plus)/4)
            method='sqrt(equal-source mean of squared per-source RMS); descriptive pooled energy, not arithmetic mean RMS'
        aggregate[name]=dict(aggregation=method,baseline=b,plus=q,change=q-b,relative_change_percent=100*(q-b)/b,
            worsened_source_count=sum(c['effects'][name]['change']>0 for c in cases),source_count=4)
    require(aggregate['range']['change']<0 and aggregate['range']['worsened_source_count']==2
        and aggregate['jerk_left']['change']>0 and aggregate['jerk_left']['worsened_source_count']==3,'Existing average hides context-specific failures')
    bad=sum(r['plus_error_change']>0 for c in cases for r in c['native'])
    require(bad==22 and sum(len(c['native']) for c in cases)==56,'Same correlated native coordinates, no new quality gate')
    bounded_json(OUT/'four_source_scalar_readback_v1.json',dict(status='FOUR_SOURCE_FIXED_DIRECTION_AVERAGE_AND_PER_SOURCE_CONFLICT_READBACK',
        same_point_hash=pt['expected_original_parameter_hash'],source_identities=[c['identity'] for c in cases],aggregate_descriptors=aggregate,
        passed_sources=1,source_count=4,native_regressions=22,native_coordinates=56,designed_source_is_not_independent_validation=True,
        no_gate_changed=True,new_model_calls=0,new_AD=0,new_label_payload_reads=0,committed_updates=0))
    gradients=[];fw=small(FIVE/'worker_result_v1.json');b=fw['derivatives_binding']
    require(file_binding(b['path'])==b and b['bytes']<1<<20 and fw['restored_parameter_hash']==pt['expected_original_parameter_hash'],'Saved five true derivatives at identical W544 point')
    bindings.append(b)
    with np.load(b['path'],allow_pickle=False) as z:
        for name in ('range','jerk_left','jerk_right','jerk_right_hand','arm_pose'):
            blocks=[z[name+'_'+k] for k in ('DC','AC')]
            require([a.shape for a in blocks]==[(24,65),(24,64)] and all(np.isfinite(a).all() for a in blocks),'Complete finite3096 parameter coordinates')
            gradients.append(dict(observable=name,source_identity=p0['identity'],parameter_point=pt['expected_original_parameter_hash'],
                coordinates=3096,shapes=[[24,65],[24,64]],binding=b,keys=[name+'_DC',name+'_AC'],
                gradient_L2=math.sqrt(math.fsum(float(v)*float(v) for a in blocks for v in a.flat)),directly_reusable=True))
    for side,parent in [('right',RIGHT),('left',LEFT)]:
        w=small(parent/'worker_result_v1.json');gen=small(parent/'generation_receipt_v1.json');b=w['gradient_binding']
        require(gen['source_parameter_hash']==pt['expected_original_parameter_hash'] and gen['identity']==p0['identity']
            and file_binding(b['path'])==b and b['bytes']<1<<20,'Same-point local true normal')
        bindings.append(b)
        with np.load(b['path'],allow_pickle=False) as z:
            blocks=[z[k] for k in ('DC','AC')];require([a.shape for a in blocks]==[(24,65),(24,64)] and all(np.isfinite(a).all() for a in blocks),'Complete local3096 normal')
            gradients.append(dict(observable=side+'_arm40_50_amplitude_absolute_error',source_identity=p0['identity'],parameter_point=pt['expected_original_parameter_hash'],
                coordinates=3096,shapes=[[24,65],[24,64]],binding=b,keys=['DC','AC'],
                gradient_L2=math.sqrt(math.fsum(float(v)*float(v) for a in blocks for v in a.flat)),directly_reusable=True))
    old_registry=small(OLD/'saved_four_column_two_case_response_registry_v1.json')
    old_reference=small(OLD/'REFERENCE_CPU/actual_full_stable_current_gradient_reference_v1.json')
    require(old_registry['status']=='COMPLETE_SAME_E521_TWO_CASE_FOUR_COLUMN_REGISTRY' and old_reference['coordinates']==156042224,'Prior full-network study metadata')
    bounded_json(OUT/'derivative_reuse_inventory_v1.json',dict(status='CURRENT_W544_SEVEN_REUSABLE_VECTORS_ALL_ONE_SOURCE_SCOPE_LIMITED_INVENTORY',
        compatible_key=['W544 endpoint','whitened V_DC/V_AC named3096 coordinates','complete60 own-history sampler','exact source/windows/noise','exact observable and normalization'],
        inventory_scope='Named admitted W544 range-v5/right-cost/left-cost archives plus named old E561 reference registry; not a global absence proof over all logs.',
        directly_reusable_parameter_gradients=gradients,reusable_count=7,sources_with_directly_reusable_vectors=1,
        other3_sources_have='Full fixed-direction baseline/plus captures and19 finite metric responses each; not full gradients or proven Jacobians.',
        excluded_prior=dict(namespace=str(OLD),endpoint='E521',fixed_point_state_hash=old_registry['fixed_point_state_hash'],coordinates=old_reference['coordinates'],
            current_coordinates=3096,reason='Different named parameter coordinates, endpoint and objective/case contract. Do not concatenate, slice or reinterpret as W544 adapter gradients.',old_large_vector_payloads_read=0),
        old_partial_or_endpoint_derivatives_not_promoted=True,new_model_calls=0,new_AD=0,new_label_payload_reads=0,committed_updates=0))
    missing=[dict(identity=row['identity'],observable='range',coordinates=3096,reuse_same_point_baseline_binding=next(
        entry['arrays_binding'] for entry in small(TRANSFER/'actual_run/label_barrier_v1.json')['capture_proof'] if entry['case']==f"source_{row['index']:02d}_baseline"),
        new_forward_fields=1600,new_parameter_VJPs=1,max_candidate_rematerialization_fields=800,max_fields=2400) for row in pt['cohort']]
    bounded_json(OUT/'disabled_shared_range_design_v1.json',dict(status='SHARED_FOUR_SOURCE_RANGE_INFORMATION_DESIGN_ONLY_NOT_EXECUTABLE',
        execution_enabled=False,execution_ready=False,training_authorized=False,entrypoint=None,scope_created=False,queued_actions=[],
        question='Does an equal-source four-clip range objective have a shared descent direction at original W544, and does its mean descent hide individual losses?',
        shared_objective='L_shared=(L_Wayne+L_Scott+L_Solomon+L_Lawrence)/4 using the exact existing raw rad^4 range loss. No per-source gradient normalization in this objective.',
        source_weights=[.25,.25,.25,.25],source_and_noise_reselection=False,reuse_Wayne_range_gradient=gradients[0],missing_range_information=missing,
        missing_new_parameter_VJPs=3,max_new_fields=7200,max_fields_per_chain=2400,original_engine_per_chain_cap_unchanged=3200,
        worker_seconds_planning_cap=600,watchdog_seconds_planning_cap=660,owner_seconds_planning_cap=720,
        budget_is_planning_not_runtime_admission=True,optimizer_instances=0,committed_updates=0,new_finite_parameter_points=0,
        generation_policy='Each same-point complete graph must equal its saved baseline before its already-open TRAIN target is parsed; reuse graph verification, restore and one-VJP components.',
        outputs_before_any_candidate='Four exact same-coordinate range vectors;4x4 Gram/cosines and each-source slope of the exact equal-source mean gradient; no new step or coefficient.',
        common_descent_analysis='Separate mean-objective descent from strict per-source range feasibility; a numerical convex-combination certificate may address only the four range halfspaces. Neither implies jerk/pose/native14 or full quality feasibility.',
        acceptance_obligations='All four source range conditions plus per-source left/right/hand jerk, pose and14 native amplitude errors retained separately for any later candidate validation. No averaging away regression.',
        no_56_native_or_all_metric_gradient_expansion=True,missing_all_metric_parameter_derivatives_not_hidden=True,
        no_training_or_objective_mismatch_conclusion=True,no_coefficient_or_radius_fit=True,no_automatic_retry=True,
        no_repeat=['first-source seven gradients','native14/physical metric calibration','old output-cotangent projection','old E521 shared-gradient or commit/lookahead tests','old lifecycle/interface suites'],
        source_bindings=bindings))
    require('torch' not in sys.modules and time.monotonic()-start<60,'CPU-only small evidence analysis within60seconds')
    bounded_json(OUT/'final_handoff_v1.json',dict(status='FOUR_SOURCE_MEAN_MASKING_AND_SEVEN_GRADIENT_REUSE_COMPLETE_THREE_RANGE_VECTORS_MISSING',
        CPU_seconds=time.monotonic()-start,new_model_calls=0,new_GPU_calls=0,new_AD=0,new_label_payload_reads=0,optimizer_instances=0,committed_updates=0,
        old_large_gradient_payloads_read=0,reusable_gradients=7,reusable_gradient_source_count=1,missing_new_range_gradients=3,
        shared_all_quality_feasibility='UNKNOWN_NOT_MEASURED',current_runtime_created=False,current_scope_created=False,training_admitted=False,default_promotion=False,queued_actions=[],
        source_bindings=bindings,output_bindings=[file_binding(OUT/n) for n in ('four_source_scalar_readback_v1.json','derivative_reuse_inventory_v1.json','disabled_shared_range_design_v1.json')]))
    print(dict(status='FOUR_SOURCE_INFORMATION_INVENTORY_AND_DISABLED_DESIGN_COMPLETE',reusable_gradients=7,missing_range_gradients=3,new_model_calls=0))


if __name__=='__main__':main()
