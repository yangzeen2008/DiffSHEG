"""Deterministic wiring of original forward lifecycle to the fixed E513 point."""
from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parents[1]
TARGET='assets/execute_e515_fixed_correction_v1.py'
PREP='logs/e514_fixed_correction_pipeline_20261020'


def once(text,old,new):
    assert text.count(old)==1,(old,text.count(old))
    return text.replace(old,new,1)


def build():
    s=(ROOT/'assets/execute_e470_real_fixed_point_v2.py').read_text('utf8')
    s=s.replace('assets/execute_e470_real_fixed_point_v2.py',TARGET)
    s=s.replace('logs/e470_real_fixed_point_20261020_v2','logs/e515_fixed_correction_20261020')
    s=s.replace('logs/e469_original_environment_20261020_v2',PREP)
    s=s.replace('E470_NONCE','E515_NONCE').replace('E470_PHASE','E515_PHASE')
    s=once(s,"HELPER='assets/fixed_parameter_combination_e466_v1.py'","HELPER='assets/fixed_E470_affine_correction_e513_v1.py'")
    old='    from assets.fixed_parameter_combination_e466_v1 import stream_anchor_state_hash,stream_fixed_candidate_state,parameter_named_digest'
    s=once(s,old,'    from assets.fixed_parameter_combination_e466_v1 import stream_anchor_state_hash,parameter_named_digest\n    from assets.fixed_E470_affine_correction_e513_v1 import stream_corrected_E470_state')
    old='state,construction=stream_fixed_candidate_state(np=np,torch=torch,params_cpu=params_cpu,B1=B1,catalog=catalog,readiness=readiness,root=ROOT,device=opt.device,budget=budget,require=require,expected_normalized_digests=expected_normalized)'
    new="state,construction=stream_corrected_E470_state(np=np,torch=torch,params_cpu=params_cpu,B1=B1,catalog=catalog,readiness=readiness,root=ROOT,device=opt.device,budget=budget,require=require,expected_normalized_digests=expected_normalized,expected_E470_receipt=read(plan['E470_construction_binding']['path']),scalar_contract=read(plan['correction_coefficient_binding']['path']))"
    s=once(s,old,new)
    s=s.replace("candidate_binding=plan['candidate_binding']","candidate_binding=plan['correction_coefficient_binding']")
    start=s.index('    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves',s.index('def cpu_worker():'))
    end=s.index('\ndef resource_inventory',start)
    body='''    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(protocol,budget)
    from assets.review_e514_fixed_correction_output_v1 import review
    details=review(np=np,torch=torch,raw=raw,physical=physical,read=read,archive=archive,
        model=get('model'),baseline_details=read(plan['E470_details_binding']['path']),
        E470_raw=archive(plan['E470_output_binding']['path']),
        registry=read(plan['current_registry_binding']['path']),
        scalar_contract=read(plan['correction_coefficient_binding']['path']),budget=budget,require=require)
    details.update(evidence_kind='ONE_REAL_FIXED_CORRECTION_FROM_E470_ZERO_OPTIMIZER_UPDATES',
        raw_binding=gpu['raw_binding'],candidate_binding=plan['correction_coefficient_binding'],construction_binding=gpu['construction_binding'])
    binding=save('actual_native_and_physical_all_original_gates_v1.json',details)
    native=details['native'];guards=details['physical'];passed=details['actual_point_all_original_gates_passed']
    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row,budget)
    budget();save('CPU_review_v1.json',dict(status='COMPLETE_REAL_FIXED_CORRECTION_FULL_NATIVE_AND_PHYSICAL_CPU_REVIEW',details_binding=binding,raw_binding=gpu['raw_binding'],actual_point_passed=passed,passed_native173=native['passed_original173_metrics'],passed_canonical42=native['passed_original42_regions'],passed_floor1440=native['passed_lower_floors'],physical_failed_sides=len(guards['failed_physical_sides']),OR_groups_passed=sum(v['passed'] for v in guards['OR_groups']),OR_alternatives=guards['OR_alternatives_checked'],CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,source_and_GPU_resources_restored_before_CPU=True,new_parameter_points=1,new_optimizer_updates=0,new_AD_calls=0,training_authorized=False))

'''
    s=s[:start]+body+s[end:]
    s=once(s,"    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row)\n    ready,inventory=resource_inventory(plan)",
        "    independent=read(scope['independent_preflight_binding']['path']);require(independent['pipeline_ready_for_one_case'],'Independent complete pipeline readiness before any GPU consumption')\n    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row)\n    ready,inventory=resource_inventory(plan)")
    compile(s,TARGET,'exec')
    return s


def main():
    with (ROOT/TARGET).open('x',encoding='utf8',newline='\n') as f:f.write(build())
    print('Generated one fixed-correction executor; not executed')


if __name__=='__main__':main()
