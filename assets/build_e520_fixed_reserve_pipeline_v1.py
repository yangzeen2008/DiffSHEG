"""Deterministic reuse of the exercised E514/E515 lifecycle for E519 scalars."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PREP='logs/e520_fixed_reserve_candidate_pipeline_20261020'
ACTUAL='logs/e521_fixed_reserve_candidate_20261020'
TARGET='assets/execute_e521_fixed_reserve_candidate_v1.py'
PREPARER='assets/prepare_e520_fixed_reserve_pipeline_v1.py'
REVIEW='assets/review_e520_fixed_reserve_candidate_v1.py'


def once(text,old,new):
    assert text.count(old)==1,(old,text.count(old))
    return text.replace(old,new,1)


def build():
    s=(ROOT/'assets/execute_e515_fixed_correction_v1.py').read_text('utf8')
    s=s.replace('assets/execute_e515_fixed_correction_v1.py',TARGET).replace('logs/e515_fixed_correction_20261020',ACTUAL)
    s=s.replace('logs/e514_fixed_correction_pipeline_20261020',PREP).replace('E515_NONCE','E521_NONCE').replace('E515_PHASE','E521_PHASE')
    s=s.replace('from assets.review_e514_fixed_correction_output_v1 import review','from assets.review_e520_fixed_reserve_candidate_v1 import review')
    s=once(s,"scalar_contract=read(plan['correction_coefficient_binding']['path']),budget=budget,require=require)",
        "scalar_contract=read(plan['correction_coefficient_binding']['path']),E515_details=read(plan['E515_details_binding']['path']),budget=budget,require=require)")
    compile(s,TARGET,'exec');return s


def preparation():
    s=(ROOT/'assets/prepare_e514_fixed_correction_pipeline_v1.py').read_text('utf8')
    s=s.replace('logs/e514_fixed_correction_pipeline_20261020',PREP).replace('assets/prepare_e514_fixed_correction_pipeline_v1.py',PREPARER)
    s=s.replace('assets/execute_e515_fixed_correction_v1.py',TARGET).replace('assets/review_e514_fixed_correction_output_v1.py',REVIEW)
    s=s.replace('E514_NONCE','E520_NONCE').replace('PASS_E514_REAL','PASS_E520_REAL')
    s=s.replace('logs/e513_serialized_affine_witness_preparation_20261020/next_CPU_owned_fixed_correction_pipeline_scope_v1.json',
                'logs/e519_exact_empirical_reserve_witness_20261020/next_fixed_reserve_candidate_validation_scope_v1.json')
    s=s.replace('assets.build_e514_fixed_correction_executor_v1','assets.build_e520_fixed_reserve_pipeline_v1')
    s=s.replace('assets/build_e514_fixed_correction_executor_v1.py','assets/build_e520_fixed_reserve_pipeline_v1.py')
    s=once(s,"files=[SOURCE,TARGET,REVIEW,'assets/build_e520_fixed_reserve_pipeline_v1.py','assets/fixed_E470_affine_correction_e513_v1.py']",
        "files=[SOURCE,TARGET,REVIEW,'assets/build_e520_fixed_reserve_pipeline_v1.py','assets/fixed_E470_affine_correction_e513_v1.py','assets/review_e514_fixed_correction_output_v1.py']")
    s=s.replace('from assets.review_e514_fixed_correction_output_v1 import review','from assets.review_e520_fixed_reserve_candidate_v1 import review')
    s=once(s,"        budget=budget,require=c.require)","        E515_details=read(plan['E515_details_binding']['path']),budget=budget,require=c.require)")
    marker="    for b in plan['input_bindings']:verify(b)\n    budget();save('real_E470_saved_output_replay_v1.json'"
    new="""    reference515=read(plan['E515_details_binding']['path']);raw515=archive(plan['E515_output_binding']['path'])
    replay515=review(np=np,torch=torch,raw=raw515,physical=physical,read=read,archive=archive,
        model=read(physical['inputs']['model']['binding']['path']),baseline_details=reference,E470_raw=raw,
        registry=read(design['current_registry_binding']['path']),scalar_contract=read(design['serialized_coefficient_contract_binding']['path']),
        E515_details=reference515,budget=budget,require=c.require)
    c.require(replay515['native']['profiles']==reference515['native']['profiles']
              and replay515['all5985_actual_values']==reference515['all5985_actual_values']
              and replay515['physical']==reference515['physical']
              and replay515['native']['passed_original173_metrics']==169
              and replay515['native']['passed_original42_regions']==40
              and replay515['native']['passed_lower_floors']==1440
              and len(replay515['physical']['failed_physical_sides'])==4
              and all(r['change']==0 for r in replay515['all173_actual_changes_from_E515']),
              'Actual saved E515 replays exactly and all173 E515 comparisons are zero')
    save('real_E515_saved_output_replay_v1.json',dict(status='PASS_REAL_SAVED_E515_ALL173_5985_GUARDS_AND_COMPARISON',
        native_rows=173,primitive_rows=5985,original_sides=11970,OR_groups=7,OR_alternatives=13680,
        passed_native173=169,passed_canonical42=40,passed_floor1440=1440,failed_sides=4,
        all_actual_values_and_original_guard_records_exact=True,all173_E515_comparison_changes_zero=True,
        CUDA_initialized=False,model_calls=0,new_parameter_points=0,new_solver_calls=0))
    for b in plan['input_bindings']:verify(b)
    budget();save('real_E470_saved_output_replay_v1.json'"""
    s=once(s,marker,new)
    s=once(s,"    inputs += [c.snapshot(path)['binding'] for path in files]",
        "    inputs += [c.snapshot(path)['binding'] for path in files]\n    E515_details=design['prior_actual_comparison_binding'];E515_output=read(E515_details['path'])['raw_binding']\n    inputs += [E515_details,E515_output,c.snapshot('assets/review_e514_fixed_correction_output_v1.py')['binding']]")
    s=once(s,"        worker_environment=env,worker_seconds=90", "        E515_details_binding=E515_details,E515_output_binding=E515_output,worker_environment=env,worker_seconds=90")
    s=once(s,"        CPU_pipeline_readiness_binding=outcome,actual_GPU_runtime_exercised=False)",
        "        CPU_pipeline_readiness_binding=outcome,E515_details_binding=E515_details,E515_output_binding=E515_output,actual_GPU_runtime_exercised=False)")
    s=once(s,"    staged['small_inputs'] += [c.snapshot(b['path']) for b in add", "    add += [E515_details,E515_output]\n    staged['small_inputs'] += [c.snapshot(b['path']) for b in add")
    compile(s,PREPARER,'exec');return s


def preflight():
    s=(ROOT/'assets/audit_e514_fixed_correction_preflight_v1.py').read_text('utf8')
    s=s.replace('from assets import prepare_e514_fixed_correction_pipeline_v1','from assets import prepare_e520_fixed_reserve_pipeline_v1')
    s=s.replace('assets.build_e514_fixed_correction_executor_v1','assets.build_e520_fixed_reserve_pipeline_v1')
    s=s.replace('E515_NONCE','E521_NONCE').replace('E515_PHASE','E521_PHASE')
    s=s.replace('from assets.review_e514_fixed_correction_output_v1 import review','from assets.review_e520_fixed_reserve_candidate_v1 import review')
    s=s.replace('PASS_INDEPENDENT_E514_READY','PASS_INDEPENDENT_E520_READY')
    marker="    contract=p.read(plan['correction_coefficient_binding']['path'])"
    add="""    replay515=p.read(p.NS+'/real_E515_saved_output_replay_v1.json')
    p.c.require(replay515['all_actual_values_and_original_guard_records_exact']
                and replay515['all173_E515_comparison_changes_zero'] and replay515['passed_native173']==169
                and replay515['failed_sides']==4 and replay515['new_parameter_points']==0
                and "E515_details=read(plan['E515_details_binding']['path'])" in text,
                'Real E515 saved replay and explicit bound comparison wiring')
    expected=p.read('logs/e519_exact_empirical_reserve_witness_20261020/admitted_serialized_conditional_coefficient_contract_v1.json')
    p.c.require(p.read(plan['correction_coefficient_binding']['path'])==expected
                and plan['E515_details_binding']['path'].startswith('logs/e515_fixed_correction_20261020/'),
                'New admitted E519 bytes, E515 used only for comparison')
    contract=p.read(plan['correction_coefficient_binding']['path'])"""
    s=once(s,marker,add);compile(s,'preflight','exec');return s


def actual_audit():
    s=(ROOT/'assets/audit_e515_actual_fixed_correction_v1.py').read_text('utf8')
    s=s.replace('from assets import execute_e515_fixed_correction_v1','from assets import execute_e521_fixed_reserve_candidate_v1')
    s=s.replace('assets/audit_e515_actual_fixed_correction_v1.py','assets/audit_e521_fixed_reserve_candidate_v1.py')
    s=s.replace('PASS_E515_INDEPENDENT','PASS_E521_INDEPENDENT')
    marker="    registry=p.read(plan['current_registry_binding']['path']);coeff="
    block="""    reference515=p.read(plan['E515_details_binding']['path'])['native']['profiles']['fixed_candidate']
    changes515=details['all173_actual_changes_from_E515'];resolved515=[];new515=[];kept515=[];worsened515=[]
    c.require(len(changes515)==173 and {r['metric'] for r in changes515}==set(caps),'All173 E515 comparisons present once')
    for row in changes515:
        key=row['metric'];old=reference515[key];value=native['profiles']['fixed_candidate'][key];cap=caps[key]
        c.require(row==dict(metric=key,E515_value=old,actual_value=value,original_cap=cap,
            E515_passed=old<=cap,actual_passed=value<=cap,change=value-old,worsened=value>old,
            newly_failed=old<=cap<value,resolved=old>cap>=value),'Independent complete E515 gains and regressions')
        if old>cap>=value:resolved515.append(row)
        if old<=cap<value:new515.append(row)
        if old<=cap and value<=cap:kept515.append(row)
        if value>old:worsened515.append(row)
    c.require(sum(reference515[k]<=caps[k] for k in caps)==169
        and details['E515_resolved_failed_metrics']==resolved515 and details['E515_newly_failed_metrics']==new515
        and details['E515_original169_passed_metrics_retained']==kept515
        and details['all173_numeric_worsenings_from_E515']==worsened515,'All169 prior passes and four failed targets fully retained as comparisons')
    registry=p.read(plan['current_registry_binding']['path']);coeff="""
    s=once(s,marker,block)
    s=once(s,"        all173_numeric_worsenings_from_E470=worsened470,", "        all173_numeric_worsenings_from_E470=worsened470,\n        all173_actual_changes_from_E515=changes515,E515_resolved_failed_metrics=resolved515,E515_newly_failed_metrics=new515,\n        E515_original169_passed_metrics_retained=kept515,all173_numeric_worsenings_from_E515=worsened515,")
    compile(s,'actual_audit','exec');return s


def main():
    outputs={TARGET:build(),PREPARER:preparation(),'assets/audit_e520_fixed_reserve_preflight_v1.py':preflight(),
        'assets/audit_e521_fixed_reserve_candidate_v1.py':actual_audit()}
    assert all(not (ROOT/path).exists() for path in outputs),'Fresh deterministic generated files only'
    for path,source in outputs.items():
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(source)
    print('Generated E520 CPU replay/preflight and E521 actual executor/auditor; none executed')


if __name__=='__main__':main()
