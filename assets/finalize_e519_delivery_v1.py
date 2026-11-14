"""Freeze exact conditional feasibility, scalar bytes and future finite test scope."""
from pathlib import Path
from fractions import Fraction as F
import json,struct,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e519_exact_reserve_witness_v1 as p
from assets.finalize_e431_screen23_v1 import closed
from assets.audit_e273_single_real_field_precision_v1 import not_live
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    audit=p.read(p.NS+'/independent_integer_dot_full_conditional_witness_v1.json')
    for b in plan['input_bindings']:p.p.p.verify(b)
    for key in ('coefficient_binding','checks_binding'):p.p.p.verify(result[key])
    p.c.require(result['exact_linear_systems_solved']==result['new_parameter_coefficient_proposals']==1
        and audit['conditional_affine_feasibility_certified'] and audit['conditional_OR_feasibility_certified']
        and audit['conjunctive_maxmin_optimality_exactly_certified'] and audit['primal_dual_gap_exact']=='0'
        and audit['original_sides']==11970 and audit['OR_alternatives']==13680 and len(audit['OR_groups'])==7
        and not any(audit[k] for k in ('original_exact_failed_sides','original_serialized_failed_sides',
            'conditional_exact_failed_sides','conditional_serialized_failed_sides'))
        and F(audit['exact_guaranteed_serialized_conditional_margin'])>0
        and not audit['actual_network_feasibility_claim'] and not audit['empirical_reserve_error_bound_certified'],
        'Independent exact/serialized full conditional witness, no actual-network claim')
    for k in ('new_numerical_solver_calls','new_GPU_calls','new_model_calls','new_parameter_points','new_output_points','optimizer_updates'):
        p.c.require(result[k]==0,'No unplanned work: '+k)
    original=p.read(plan['original_execution_plan_binding']['path'])
    for row in original['sources']+original['protected']+original['small_inputs']:p.c.verify(row)
    out=p.read(p.NS+'/CPU_owned_outcome_v1.json')
    p.c.require(not out['errors'] and out['resources_closed'] and closed(out['owned_cleanup']),'Original CPU native resources closed')
    proc=out['owned_cleanup']['popen_close']['original_process']
    fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    scope=p.read(p.NS+'/next_fixed_reserve_candidate_validation_scope_v1.json')
    for b in scope['input_bindings']:p.p.p.verify(b)
    design=p.read(scope['construction_design_binding']['path']);contract=p.read(scope['serialized_coefficient_contract_binding']['path'])
    coefficient=p.read(result['coefficient_binding']['path'])
    p.c.require(contract['serialized_affine_contract_passed'] and contract['original_and_conditional_affine_contract_passed']
        and contract['serialized_coefficients']==coefficient['serialized_coefficients']
        and struct.pack('<13d',*contract['serialized_coefficients']).hex()==coefficient['coefficient_bytes_hex']
        and design['fixed_coefficient_bytes_sha256']==coefficient['coefficient_bytes_sha256']
        and design['no_increment_on_E515'] and design['no_reuse_of_old_E513_scalars']
        and not design['actual_point_materialized'] and scope['maximum_new_unique_parameter_points']==1
        and scope['new_scalar_proposals']==scope['new_solver_calls']==scope['optimizer_updates']==scope['automatic_retries']==0
        and scope['minimum_GPU_free_MiB']==10240 and scope['minimum_host_available_GiB']==16
        and not (ROOT/scope['future_preparation_namespace']).exists() and not (ROOT/scope['future_actual_namespace']).exists(),
        'Same scalar candidate, fixed E470 start and unconsumed future one-point resource gates')
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command passed: '+args[-1])
        return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    update=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS)
    p.c.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    files=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/p.NS).iterdir()) if x.is_file()]
    files+=['assets/'+n for n in ('execute_e519_exact_reserve_witness_v1.py','audit_e519_exact_reserve_witness_v1.py',
        'publish_e519_conditional_witness_v1.py','finalize_e519_delivery_v1.py')]+DOCS
    p.c.require(not any(x.endswith('/post_delivery_check_v1.json') for x in files),'Fresh immutable E519 receipt')
    p.save('post_delivery_check_v1.json',dict(status='PASS_E519_EXACT_CONDITIONAL_WITNESS_AND_FIXED_ACTUAL_VALIDATION_SCOPE_DELIVERED',
        bindings=[p.c.snapshot(path)['binding'] for path in files],original_CPU_exit_fact=fact,
        conditional_affine_feasibility_certified=True,conditional_OR_feasibility_certified=True,primal_dual_gap_exact='0',
        empirical_reserve_error_bound_certified=False,actual_network_feasibility_claim=False,
        exact_systems=1,scalar_proposals=1,new_numerical_solver_calls=0,new_GPU_calls=0,new_parameter_points=0,new_output_points=0,optimizer_updates=0,
        original_sources_model_trainer_manuscript_and_inputs_preserved=True,
        actual_quality='169/173_40/42_1440/1440_7/7_OR_UNCHANGED_NOT_FULLY_ACCEPTED',
        next_work='CPU wire/preflight same fixed candidate then one fresh-resource-gated actual GPU point and full CPU/independent review',
        future_preparation_executed=False,future_actual_executed=False,
        workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E519_DELIVERY',files=len(files),original_CPU_exit_fact=fact,broken_links=0,diff_check_exit=0)))


if __name__=='__main__':main()
