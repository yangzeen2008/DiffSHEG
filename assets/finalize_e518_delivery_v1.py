"""Freeze one completed conditional proof screen and unexecuted next stage."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e518_empirical_reserve_screen_v1 as p
from assets.finalize_e431_screen23_v1 import closed
from assets.audit_e273_single_real_field_precision_v1 import not_live
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    audit=p.read(p.NS+'/independent_positive_support_readback_v1.json')
    for b in plan['input_bindings']:p.p.verify(b)
    p.p.verify(result['discovery_binding']);discovery=p.read(result['discovery_binding']['path'])
    p.c.require(result['status']=='UNDECIDED_NO_EXACT_CONDITIONAL_PROOF' and result['certificate_binding'] is None
        and result['new_solver_calls']==discovery['new_solver_calls']==1 and discovery['objective_float']>0
        and audit['support_indices']==discovery['support_indices'] and len(audit['support_indices'])==14
        and audit['exact_column_residuals']==['0']*13 and audit['positive_dual_feasible_value_is_only_upper_bound_on_minimum']
        and not audit['global_dual_optimality_exactly_certified'] and not audit['conditional_affine_feasibility_certified']
        and not audit['parameter_coefficients_computed'] and not audit['empirical_reserve_error_bound_certified'],
        'Screen and independent audit retain the undecided conditional conclusion')
    for key in ('new_GPU_calls','new_model_calls','new_parameter_points','new_output_points','new_coefficients','optimizer_updates'):
        p.c.require(result[key]==0,'No unplanned execution: '+key)
    original=p.read(plan['original_execution_plan_binding']['path'])
    for row in original['sources']+original['protected']+original['small_inputs']:p.c.verify(row)
    outcome=p.read(p.NS+'/CPU_owned_outcome_v1.json')
    p.c.require(not outcome['errors'] and outcome['resources_closed'] and closed(outcome['owned_cleanup']),'Original CPU native resources closed')
    proc=outcome['owned_cleanup']['popen_close']['original_process']
    fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    scope=p.read(p.NS+'/next_one_CPU_exact_reserve_witness_scope_v1.json')
    for b in scope['input_bindings']:p.p.verify(b)
    future=p.read(scope['prepared_plan_binding']['path'])
    for b in future['input_bindings']:p.p.verify(b)
    p.c.require(not (ROOT/'logs/e519_exact_empirical_reserve_witness_20261020').exists()
        and future['fixed_support_indices']==audit['support_indices'] and future['exact_linear_systems']==1
        and future['coefficient_proposals']==1 and future['numerical_solver_calls']==0
        and future['actual_parameter_points']==future['actual_output_points']==future['GPU_calls']==0,
        'Future one exact coefficient proposal prepared but not executed')
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command passed: '+args[-1])
        return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    update=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS)
    p.c.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    files=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/p.NS).iterdir()) if x.is_file()]
    files+=['assets/'+n for n in ('execute_e518_empirical_reserve_screen_v1.py','audit_e518_positive_conditional_screen_v1.py',
        'execute_e519_exact_reserve_witness_v1.py','publish_e518_conditional_screen_v1.py','finalize_e518_delivery_v1.py')]+DOCS
    p.c.require(not any(x.endswith('/post_delivery_check_v1.json') for x in files),'Fresh immutable delivery receipt')
    p.save('post_delivery_check_v1.json',dict(status='PASS_E518_UNDECIDED_CONDITIONAL_SCREEN_AND_UNEXECUTED_EXACT_PROPOSAL_PLAN_DELIVERED',
        bindings=[p.c.snapshot(x)['binding'] for x in files],original_CPU_exit_fact=fact,
        numerical_solver_calls=1,new_coefficients=0,new_GPU_calls=0,new_parameter_points=0,new_output_points=0,optimizer_updates=0,
        conditional_feasibility_certified=False,exact_global_dual_optimality_certified=False,negative_certificate_found=False,
        empirical_reserve_error_bound_certified=False,E519_executed=False,
        original_sources_model_trainer_manuscript_and_inputs_preserved=True,
        actual_quality='169/173_40/42_1440/1440_7/7_OR_NOT_FULLY_ACCEPTED',
        next_work='One fixed14 support exact coefficient proposal, all11970 sides and13680 OR alternatives, serialization and independent review',
        workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E518_DELIVERY',files=len(files),original_CPU_exit_fact=fact,broken_links=0,diff_check_exit=0)))


if __name__=='__main__':main()
