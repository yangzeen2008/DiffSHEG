"""Freeze the positive saved-model witness, bounded stop and full exact check."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e510_thirteen_current_column_feasibility_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
from assets.finalize_e431_screen23_v1 import closed
SEARCH=p.NS
EXTRACT='logs/e511_exact_thirteen_column_affine_witness_20261020'
NS='logs/e512_independent_saved_affine_witness_20261020'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();result=p.read(NS+'/independent_exact_witness_readback_v1.json')
    classification=p.read(SEARCH+'/independent_search_classification_v1.json')
    witness=p.read(EXTRACT+'/exact_affine_coefficient_witness_v1.json')
    p.c.require(result['full_original_primitive_affine_contract_satisfied']
                and result['strict_uniform_conjunction_witness']
                and result['original_conjunctive_sides_checked']==11970
                and result['all_seven_original_OR_groups_satisfied'] and result['OR_alternatives_checked']==13680
                and not result['failed_original_side_indices'] and not result['failed_margin_side_indices']
                and len(result['all_eleven_current_failed_side_responses'])==11
                and result['all_fourteen_original_active_equalities_exact'], 'Full exact original stored-affine contract witness')
    p.c.require(classification['full_model_feasible'] is None
                and not result['coefficients_recomputed'] and not result['coefficients_applied']
                and not result['finite_parameter_point_verified'] and not result['finite_nonlinear_feasibility_claim']
                and witness['exact_linear_systems_solved']==1 and result['new_solver_calls']==0
                and result['exact_linear_systems_solved']==0,'Accurate scope, explicit coefficient extraction and no finite-point admission')
    exits=[]
    for ns in (SEARCH,EXTRACT,NS):
        plan=p.read(ns+'/CPU_plan_v1.json')
        for b in plan['input_bindings']:p.verify(b)
        outcome=p.read(ns+'/CPU_owned_outcome_v1.json')
        p.c.require(outcome['resources_closed'] and closed(outcome['owned_cleanup']),'Every original CPU Job and handle closed')
        if ns==EXTRACT:
            p.c.require(outcome['status']=='STOP_EXACT_CPU_WITNESS_NO_RETRY'
                        and 'Bounded exact witness artifact' in (ROOT/ns/'CPU_stderr.txt').read_text('utf8'),
                        'Export limit stop retained, never represented as complete')
        else:p.c.require(not outcome['errors'],'Completed numerical search and independent check')
        proc=outcome['owned_cleanup']['popen_close']['original_process']
        exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    original=p.read(p.read(SEARCH+'/CPU_plan_v1.json')['original_execution_plan_binding']['path'])
    for row in original['sources']+original['protected']+original['small_inputs']:p.c.verify(row)
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command passed: '+args[-1])
        return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    update=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS)
    p.c.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    files=[]
    for ns in (SEARCH,EXTRACT,NS):
        files += [x.relative_to(ROOT).as_posix() for x in sorted((ROOT/ns).iterdir()) if x.is_file()]
    files += ['assets/'+name for name in (
        'analyze_e510_thirteen_current_column_feasibility_v1.py','audit_e510_undecided_search_v1.py',
        'verify_e511_exact_affine_witness_v1.py','audit_e512_saved_affine_witness_v1.py',
        'publish_e512_exact_affine_witness_v1.py','finalize_e512_delivery_v1.py')]+DOCS
    p.c.require(not any(x.endswith('/post_delivery_check_v1.json') for x in files),'Fresh immutable delivery receipt')
    bindings=[p.c.snapshot(x)['binding'] for x in files]
    # A new receipt belongs only to E512; numerical and stopped extraction logs
    # remain intact, including their original classification and failure.
    obj=dict(status='PASS_E510_E511_E512_EXACT_SAVED_THIRTEEN_COLUMN_AFFINE_FEASIBILITY_DELIVERED',bindings=bindings,
        original_sources_model_trainer_manuscript_and_fixed_inputs_preserved=True,
        current_existing_direction_indices=result['current_existing_direction_indices'],
        exact_uniform_scaled_margin=result['exact_uniform_scaled_margin'],
        original_conjunctive_sides_satisfied=11970,original_OR_groups_satisfied=7,OR_alternatives_checked=13680,
        full_original_stored_primitive_affine_contract_satisfied=True,
        E510_numerical_result_kept_undecided=True,E511_export_limit_stop_preserved=True,
        E512_existing_coefficients_only_no_resolve=True,
        new_numerical_solver_calls=1,exact_linear_systems_solved=1,new_GPU_calls=0,new_model_calls=0,
        new_parameter_points=0,new_gradient_directions=0,optimizer_updates=0,
        finite_nonlinear_feasibility_claim=False,true_derivative_error_bounds_certified=False,
        same_point_quality='163/173_UNCHANGED_REJECTED',original_process_exit_facts=exits,
        next_stage='CPU serialization-rounding and single finite-point validation protocol preparation',
        workbench_update=update,workbench_check=check,diff_check=diff)
    raw=(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    with (ROOT/NS/'post_delivery_check_v1.json').open('xb') as f:f.write(raw)
    print(json.dumps(dict(status=obj['status'],files=len(bindings),process_exits=exits,workbench_broken_links=0,diff_check_exit=0)))


if __name__=='__main__':main()
