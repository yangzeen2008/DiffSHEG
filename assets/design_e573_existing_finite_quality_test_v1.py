"""Define the direct quality test and resolve it from already admitted finite records."""
from pathlib import Path
from fractions import Fraction as F
import json,os,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
from assets.two_case_finite_gate_e528_v1 import evaluate_case
NS='logs/e573_minimum_finite_quality_test_design_20261020'
PREV='logs/e572_local_expansion_stopping_decision_20261020'
SOURCE='assets/design_e573_existing_finite_quality_test_v1.py'
CONTRACT='logs/e528_two_case_finite_contract_20261020_r2/two_case_finite_acceptance_contract_v1.json'
SCOTT='logs/e521_fixed_reserve_candidate_20261020'
WAYNE='logs/e526_saved_first_triplet_readback_20261020'
ORIGINAL='logs/e525_first_cross_clip_triplet_20261020'
ZERO=dict(new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0)


def save(name,value):
    e.budget()
    with (ROOT/NS/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n');f.flush();os.fsync(f.fileno())
    return e.binding(NS+'/'+name)


def main():
    def audit(event,args):
        e.require(event not in ('subprocess.Popen','socket.__new__'),'No design child/network/solver')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.npz','.npy','.bin','.tar','.pt','.pth'),'Only existing JSON/source, no scientific payload')
    sys.addaudithook(audit)
    scope_path=PREV+'/next_CPU_minimum_end_to_end_quality_test_design_scope_v1.json';scope=e.read(scope_path)
    paths=[CONTRACT,SOURCE,'assets/two_case_finite_gate_e528_v1.py',SCOTT+'/actual_outcome_v1.json',SCOTT+'/GPU_worker_result_v1.json',
        SCOTT+'/independent_serialized_output_and_original_gates_readback_v1.json',SCOTT+'/post_delivery_check_v1.json',
        WAYNE+'/independent_saved_triplet_readback_v1.json',WAYNE+'/post_delivery_check_v1.json',ORIGINAL+'/actual_outcome_v1.json',ORIGINAL+'/execution_plan_v1.json',
        'logs/e569_retained_Scott_two_case_response_20261020/actual_outcome_v1.json',PREV+'/post_delivery_check_v1.json']
    inputs=[e.binding(scope_path)]+scope['input_bindings']+[e.binding(x) for x in paths]
    contract=e.read(CONTRACT);plan=e.read(ORIGINAL+'/execution_plan_v1.json');sr=e.read(SCOTT+'/independent_serialized_output_and_original_gates_readback_v1.json')
    wr=e.read(WAYNE+'/independent_saved_triplet_readback_v1.json');original=e.read(ORIGINAL+'/actual_outcome_v1.json');sgpu=e.read(SCOTT+'/GPU_worker_result_v1.json')
    e.require(contract['schema']=='E528_TWO_DEVELOPMENT_CASE_FINITE_CONJUNCTION_V1' and contract['acceptance_rule']=='EVERY_FIXED_CASE_EVERY_ORIGINAL_GATE'
        and contract['fixed_diagnostic_point_state_hash']==plan['expected_point_state_hashes']['fixed_E521']==sgpu['point_state_hash'],'Original fixed candidate identity, no new point')
    e.require(sr['full_execution_complete'] and sr['actual_point_passed'] and sr['all13_shapes_masks_and_history_checked']
        and wr['status']=='COMPLETE_E526_SAVED_FIRST_TRIPLET_INDEPENDENT_READBACK' and wr['CPU_only'] and wr['original_E525_stop_preserved']
        and wr['historical_val_exposure_disclosed'] and not wr['untouched_test_or_generalization_claim'],'Only originally admitted finite outputs, disclosed development exposure')
    e.require(original['status']=='STOP_FIRST_TRIPLET_NO_RETRY' and original['methods_executed']==3
        and original['completed_phases']==['B1_GPU','CFM_GPU','REF_CPU','E521_GPU','FINAL_CPU'] and original['errors'],'Original terminal dtype-check failure preserved, never overwritten')
    e.require(wr['details_binding']==contract['cases'][1]['saved_native_values_binding'],'Admitted repaired readback belongs to original Wayne details')
    inputs += [wr['reference_contract_binding'],wr['details_binding']]
    reference=e.read(wr['reference_contract_binding']['path'])
    for label,key in [('B1_GPU','unmoved_B1'),('CFM_GPU','original_CFM_fixed_point'),('E521_GPU','fixed_E521')]:
        path=ORIGINAL+'/'+label+'/GPU_worker_result_v1.json';inputs.append(e.binding(path));gpu=e.read(path)
        e.require(gpu['point_state_hash']==plan['expected_point_state_hashes'][key] and gpu['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800)
            and gpu['source_probe_restored'],'Original three finite forward state identities/counts, no reconstruction now')
    cases=[];pairings=[];observations=[]
    for ci,case in enumerate(contract['cases']):
        inputs.append(case['saved_native_values_binding']);detail=e.read(case['saved_native_values_binding']['path'])
        if ci==0:
            native=detail['native']['profiles']['fixed_candidate'];primitive=[x['value'] for x in detail['all5985_actual_values']]
            b={x['metric']:x['baseline'] for x in detail['native']['comparisons']['vs_unmoved_B1']['rows']}
            f={x['metric']:x['baseline'] for x in detail['native']['comparisons']['vs_original_CFM']['rows']}
            receipt_binding=e.binding(SCOTT+'/independent_serialized_output_and_original_gates_readback_v1.json')
        else:
            native=detail['native_profile'];primitive=detail['primitive_values'];profiles=reference['strict_paired_reference_profiles'];b=profiles['unmoved_B1'];f=profiles['original_CFM_fixed_point']
            receipt_binding=e.binding(WAYNE+'/independent_saved_triplet_readback_v1.json')
        result=evaluate_case(case,native,primitive)
        e.require(len(native)==len(b)==len(f)==173 and set(native)==set(b)==set(f),'All candidate/control native keys, no selection')
        rows=[]
        for g in case['native173']:
            key=g['metric'];value=native[key]
            e.require(g['cap']==min(b[key],f[key]),'Every original own-case strict paired-reference cap')
            rows.append(dict(metric=key,unmoved_B1=b[key],original_CFM=f[key],fixed_E521=value,original_cap=g['cap'],passed=F(value)<=F(g['cap']),
                change_vs_B1_exact=str(F(value)-F(b[key])),change_vs_CFM_exact=str(F(value)-F(f[key]))))
        expected=(dict(native=173,canonical=42,floor=1440,physical_failed=0),dict(native=75,canonical=14,floor=1439,physical_failed=100))[ci]
        e.require(result['passed_native173']==expected['native'] and result['passed_canonical42']==expected['canonical'] and result['passed_floor1440']==expected['floor']
            and len(result['failed_physical_sides'])==expected['physical_failed'] and all(x['passed'] for x in result['OR_groups']),'Original full finite decisions, no changed threshold')
        local=[]
        for g in case['local_caps']:
            passed=F(native[g['metric']])<=F(g['local_prediction_upper']);e.require(passed,'Original stricter Scott protection remains passed')
            local.append(dict(metric=g['metric'],value=native[g['metric']],original_upper=g['local_prediction_upper'],passed=passed))
        both=result['all_guards_passed'] and all(x['passed'] for x in local)
        cases.append(dict(case_id=case['case_id'],development_role=case['development_role'],verdict='PASS' if both else 'FAIL',full_original_result=result,
            stricter_local_checks=local,full_OR_alternatives=13680,native_pairings=rows,finite_output_binding=case['saved_output_binding'],original_finite_admission_binding=receipt_binding,
            regressions_vs_B1=sum(F(native[k])>F(b[k]) for k in native),regressions_vs_CFM=sum(F(native[k])>F(f[k]) for k in native)))
        observations.append(dict(case_id=case['case_id'],original_case_contract=case,source_detail_binding=case['saved_native_values_binding']))
    e.require([x['verdict'] for x in cases]==['PASS','FAIL'] and cases[1]['regressions_vs_B1']==wr['native_worsenings_vs_B1']==91
        and cases[1]['regressions_vs_CFM']==wr['native_worsenings_vs_CFM']==33,'Actual paired finite evidence rejects fixed-candidate joint claim')
    for b in inputs:e.check(b)
    (ROOT/NS).mkdir(exist_ok=False)
    result=save('existing_finite_two_case_quality_replay_v1.json',dict(status='COMPLETE_EXISTING_FINITE_SCALARS_REPLAY_NO_NEW_OUTPUT',cases=cases,
        joint_verdict='FAIL',joint_passed=False,pooled_score_used=False,all_cases_required=True,candidate_point_state_hash=contract['fixed_diagnostic_point_state_hash'],
        original_E525_terminal_failure_preserved=True,Wayne_reuse_admitted_by_original_E526_independent_readback=True,
        current_stage_did_not_reopen_raw_output_archives=True,development_exposure_disclosed=True,no_untouched_test_or_generalization_claim=True,**ZERO))
    design=save('minimum_finite_quality_test_and_already_known_verdict_v1.json',dict(status='MINIMUM_DIRECT_QUALITY_TEST_ALREADY_RESOLVED_NEGATIVELY_BY_EXISTING_EVIDENCE',
        hypothesis='The unchanged fixed E521 parameter correction satisfies every original strict paired-reference quality/protection requirement in both existing development cases.',
        experimental_unit='Each named cold-start60-unique-frame case;173 metrics/42 aliases/overlapping windows are not independent samples.',
        cases=[dict(case_id=x['case_id'],development_role=x['development_role']) for x in cases],candidate_state_hash=contract['fixed_diagnostic_point_state_hash'],
        comparator_state_hashes={k:plan['expected_point_state_hashes'][k] for k in ('unmoved_B1','original_CFM_fixed_point')},
        control_protocol='Original same-case/same-seed paired inputs/statistics and RK4/50/four windows,800 fields per network, independent generated20-frame history per method, GT CPU scoring only. Reuse original admitted controls/finite outputs; never substitute a JVP, other case or old anchor.',
        full_original_contract_binding=e.binding(CONTRACT),frozen_case_contracts=observations,
        primary_acceptance='Both cases simultaneously pass every173 native guard,42 aliases,5985 physical primitives/11970 sides,1440 floors,7OR/13680 alternatives and own retained stricter local caps. Native caps stay min(original own-case B1,original own-case CFM), scientific tolerance0, no pooled score.',
        supportive_reporting='Keep all173 changes versus each reference, amplitudes/jerk/motion floors and physical/OR failures; improvement of selected metrics never overrides primary failure.',
        existing_finite_result_binding=result,primary_verdict='FAIL_ALREADY_OBSERVED',prospective_or_preregistered_claim=False,
        fact_already_known_before_this_design=True,new_knowledge_this_stage_is_evidence_alignment_and_no_rerun_decision=True,
        stop_rule='The first original case failure rejects this fixed-candidate joint acceptance claim. Do not rerun the same point, retune on Wayne, pick favourable metrics, relax caps, launch remaining7 cases or promote/train.',
        inference_limit='This rejects only this fixed candidate meeting this strict two-development-case claim; it does not reject every local-correction method, establish population generalization or prove a global/nonlinear impossibility.',
        minimum_additional_GPU_calls_to_answer_this_hypothesis=0,minimum_additional_AD_calls=0,minimum_additional_parameter_points=0,
        missing_information_for_this_specific_verdict=False,no_future_ready_GPU_plan_issued=True,no_new_candidate_defined=True,
        if_asking_about_a_different_method='Requires a distinct falsifiable mechanism and concrete quality-test design; current derivative rank or a changed proof support alone does not define a new method.',**ZERO))
    decision=save('fixed_E521_quality_claim_retirement_v1.json',dict(status='RETIRE_FIXED_E521_TWO_CASE_SUCCESS_CLAIM_AND_REDUNDANT_RETEST_BRANCH',
        test_design_binding=design,actual_finite_result_binding=result,retire_this_candidate_as_current_joint_success_claim=True,
        do_not_retire_entire_research_method=True,stop_same_candidate_GPU_repetition=True,stop_current_five_column_fit_and_automatic_gradient_rotation=True,
        current_development_quality=dict(Scott173=173,Wayne173=75),next_focus='CPU compare concrete method changes against the actual cross-case failure, not more bookkeeping for the same fixed point.',
        no_default_inference_or_checkpoint_promotion=True,no_training_admission=True,**ZERO))
    next_scope=save('next_CPU_method_change_decision_scope_v1.json',dict(status='CPU_ONLY_COMPARE_CONCRETE_METHOD_CHANGES_OR_RECORD_SCIENTIFIC_STOP',
        input_bindings=[design,result,decision]+inputs,
        scope='CPU-only inspect existing method source and admitted finite/certificate failure evidence to compare at most two concrete mechanism-level method changes targeting cross-case protection/quality conflict. For each state what computational dependence changes, why it could avoid this fixed global-correction limitation, falsifiable hypothesis, original full quality/protection acceptance, minimum evidence/cost and stop rule. Recommend one bounded implementation specification only if the mechanism and evidence justify it; otherwise record scientific stop. Do not implement yet, create any candidate/step/coefficients/output seed/gradient/parameter point, run solver/model/AD/GPU, train, read arrays/maps/sealed output, add cases or automatically restart local-direction expansion. This is a source/JSON method decision, not manuscript writing or a ready execution plan.',
        maximum_method_options=2,new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,automatic_retries=0))
    for b in inputs:e.check(b)
    save('CPU_completion_v1.json',dict(status='COMPLETE_E573_MINIMUM_FINITE_QUALITY_TEST_DESIGN_AND_EXISTING_VERDICT',input_bindings=inputs,result_binding=result,design_binding=design,decision_binding=decision,next_scope_binding=next_scope,
        CPU_seconds=time.monotonic()-e.BEGAN,CPU_peak_RSS_bytes=e.PEAK,arrays_or_maps_read=False,new_model_outputs=0,**ZERO))
    print(json.dumps(dict(status='COMPLETE_E573_CPU_DESIGN',direct_quality_test='ALREADY_FAILS_ON_EXISTING_FINITE_EVIDENCE',additional_GPU_needed=0,Scott_native_passed=173,Wayne_native_passed=75)))


if __name__=='__main__':main()
