"""Freeze CPU-only exact passing-case review and exposed-val design."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e522_passed_case_and_validation_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json');r=p.read(p.NS+'/CPU_result_v1.json')
    audit=p.read(p.NS+'/independent_exact_guards_and_stdlib_val_readback_v1.json')
    for b in plan['input_bindings']:p.verify(b)
    for k in ('metric_binding','physical_binding','validation_design_binding'):p.verify(r[k])
    p.c.require(audit['exact_positive_original_sides']==11970 and audit['E515_retained']==169
        and audit['E515_resolved']==4 and audit['E515_numeric_worsenings']==121
        and audit['fixed_reserve_overshoot_in_passed_four']==[19] and audit['independently_decoded_input_fields']==16
        and audit['target_overlap_pairs']==audit['audio_overlap_pairs']==60 and audit['val_prior_exposure_disclosed']
        and not audit['new_independent_test_claim'] and not audit['GPU_execution_ready'],
        'All actual quality, regression and exposure boundaries retained')
    for key in ('new_validation_outputs','new_GPU_calls','new_model_calls','new_parameter_points','new_output_points','new_coefficients','new_solver_calls','optimizer_updates'):
        p.c.require(r[key]==0,'No current extra execution: '+key)
    actual_plan=p.read(p.PRIOR+'/execution_plan_v1.json')
    for row in actual_plan['sources']+actual_plan['protected']+actual_plan['small_inputs']:p.c.verify(row)
    scope=p.read(p.NS+'/next_CPU_first_cross_clip_case_preparation_scope_v1.json')
    for b in scope['input_bindings']:p.verify(b)
    p.c.require(not scope['current_stage_GPU_authorized'] and not scope['remaining_cases_auto_authorized']
        and scope['first_case']['case_id']=='1_wayne_0_89_89/144123/cold_start_first60',
        'Next stage only CPU preparation of fixed first triplet')
    out=p.read(p.NS+'/CPU_owned_outcome_v1.json');p.c.require(not out['errors'] and out['resources_closed'] and p.closed(out['owned_cleanup']),'Original CPU resources closed')
    proc=out['owned_cleanup']['popen_close']['original_process'];fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    def command(args):
        s=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(s.returncode==0,'Delivery command passed: '+args[-1]);return dict(exit_code=s.returncode,stdout=s.stdout,stderr=s.stderr)
    update=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS)
    p.c.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    files=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/p.NS).iterdir()) if x.is_file()]
    files+=['assets/'+n for n in ('analyze_e522_passed_case_and_validation_v1.py','audit_e522_passed_case_and_validation_v1.py',
        'publish_e522_passed_case_and_validation_v1.py','finalize_e522_delivery_v1.py')]+DOCS
    p.c.require(not any(path.endswith('/post_delivery_check_v1.json') for path in files),'Fresh CPU review delivery receipt')
    p.save('post_delivery_check_v1.json',dict(status='PASS_E522_ACTUAL_PASS_REVIEW_AND_EXPOSED_VAL_CPU_PREPARATION_SCOPE_DELIVERED',
        bindings=[p.c.snapshot(path)['binding'] for path in files],actual_quality='173/173_42/42_1440/1440_7/7_OR_SINGLE_TUNED_CASE',
        E515_resolved=4,E515_retained=169,E515_numeric_worsenings=121,exact_positive_original_sides=11970,
        empirical_reserve_error_bound_certified=False,val_sources=4,frozen_development_cases=8,untouched_test_claim=False,
        GPU_execution_ready=False,first_validation_case_executed=False,original_CPU_exit_fact=fact,
        original_sources_model_trainer_manuscript_and_inputs_preserved=True,
        new_GPU_calls=0,new_parameter_points=0,new_output_points=0,new_coefficients=0,new_solver_calls=0,optimizer_updates=0,
        next_work='CPU only first fixed open-val bank adapter, fresh B1/CFM references and case-local173/physical contract preparation',
        workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E522_DELIVERY',files=len(files),original_CPU_exit_fact=fact,broken_links=0,diff_check_exit=0)))


if __name__=='__main__':main()
