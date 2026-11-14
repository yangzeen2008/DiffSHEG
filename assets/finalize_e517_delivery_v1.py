"""Freeze empirical-reserve preparation without consuming the future screen."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e517_empirical_reserve_protocol_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_preparation_plan_v1.json');result=p.read(p.NS+'/CPU_preparation_result_v1.json')
    audit=p.read(p.NS+'/independent_empirical_reserve_preflight_v1.json')
    for b in plan['input_bindings']:p.verify(b)
    admitted=p.read(p.NS+'/independently_admitted_one_reserve_screen_plan_v1.json')
    for b in admitted['input_bindings']:p.verify(b)
    p.c.require(audit['ready_for_one_CPU_screen'] and audit['original_conjunctive_sides']==11970
                and audit['OR_alternatives']==13680 and audit['positive_side_reserves']==5985
                and audit['old_fixed_witness_reserved_failed_sides']==[19,25,228,262]
                and all(g['passed'] for g in audit['OR_groups'])
                and audit['full_residual_used_once_no_double_square'] and audit['original_scientific_bounds_unchanged'],
                'Prepared whole-contract empirical reserves independently reviewed')
    p.c.require(not (ROOT/'logs/e518_empirical_reserve_screen_20261020').exists()
                and not audit['empirical_reserve_is_certified_error_bound']
                and audit['E470_columns_not_E515_derivatives'] and audit['future_negative_result_only_conditional'],
                'Future screen not consumed and conditional-model boundary retained')
    for key in ('new_solver_calls','new_GPU_calls','new_model_calls','new_AD_calls','new_parameter_points','new_output_points','new_coefficients','optimizer_updates'):
        p.c.require(result[key]==0,'No current-stage extra work: '+key)
    original=p.read(plan['original_execution_plan_binding']['path'])
    for row in original['sources']+original['protected']+original['small_inputs']:p.c.verify(row)
    outcome=p.read(p.NS+'/CPU_owned_outcome_v1.json')
    p.c.require(not outcome['errors'] and outcome['resources_closed'] and p.closed(outcome['owned_cleanup']),'Original preparation CPU native resources closed')
    proc=outcome['owned_cleanup']['popen_close']['original_process']
    fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command passed: '+args[-1])
        return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    update=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS)
    p.c.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    files=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/p.NS).iterdir()) if x.is_file()]
    files+=['assets/'+name for name in ('prepare_e517_empirical_reserve_protocol_v1.py','audit_e517_empirical_reserve_protocol_v1.py',
        'execute_e518_empirical_reserve_screen_v1.py','publish_e517_empirical_reserve_protocol_v1.py','finalize_e517_delivery_v1.py')]+DOCS
    p.c.require(not any(x.endswith('/post_delivery_check_v1.json') for x in files),'Fresh immutable reserve-preparation receipt')
    p.save('post_delivery_check_v1.json',dict(status='PASS_E517_EXACT_EMPIRICAL_RESERVES_AND_UNEXECUTED_CPU_SCREEN_PROTOCOL_DELIVERED',
        bindings=[p.c.snapshot(x)['binding'] for x in files],original_sides=11970,OR_alternatives=13680,positive_side_reserves=5985,
        old_fixed_witness_reserved_failed_sides=[19,25,228,262],original_OR_groups_still_satisfied=7,
        original_scientific_bounds_unchanged=True,observed_full_residual_used_once=True,
        empirical_reserve_error_bound_certified=False,original_model_infeasibility_claim=False,
        E518_actual_screen_executed=False,original_sources_model_trainer_manuscript_and_inputs_preserved=True,
        original_CPU_exit_fact=fact,new_solver_calls=0,new_GPU_calls=0,new_parameter_points=0,new_output_points=0,new_coefficients=0,optimizer_updates=0,
        actual_quality='169/173_40/42_1440/1440_7/7_OR_NOT_FULLY_ACCEPTED',
        next_work='One prepared bounded CPU conditional reserve proof screen, no parameter point or gradient',
        workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E517_DELIVERY',files=len(files),exit_fact=fact,workbench_broken_links=0,diff_check_exit=0)))


if __name__=='__main__':main()
