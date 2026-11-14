"""Freeze saved-only residual evidence, independent identities and resource facts."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e516_saved_correction_residuals_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    for b in plan['input_bindings']:p.verify(b)
    for key in ('residual_binding','decomposition_binding','feature_binding'):p.verify(result[key])
    residual=p.read(result['residual_binding']['path']);audit=p.read(p.NS+'/independent_saved_residual_readback_v1.json')
    p.c.require(residual['original_sides_checked']==11970 and audit['passed_original_sides']==11966
                and audit['failed_sides']==[19,25,228,262] and audit['four_failed_sides_all_improved']
                and audit['dimensionless_priority']==[25,262,228,19]
                and all(r['exact_identity_passed'] for r in audit['decomposition_checks']),
                'Full original exact residuals and four independently certified saved-feature identities')
    original=p.read(plan['original_execution_plan_binding']['path'])
    actual=p.read(plan['actual_details_binding']['path']);scalars=p.read(original['correction_coefficient_binding']['path'])
    for g,pred,observed in zip(residual['OR_groups'],scalars['OR_groups'],actual['physical']['OR_groups']):
        p.c.require(g['metric']==pred['metric']==observed['metric']
                    and g['predicted_satisfying_count']==pred['satisfied_count']
                    and g['actual_satisfying_count']==observed['satisfying_count']
                    and g['candidates']==pred['candidate_count']==observed['candidate_count']
                    and g['predicted_passed'] and g['actual_passed'], 'All OR counts agree with both independent original source records')
    p.c.require(len(residual['OR_groups'])==7 and residual['OR_alternatives_checked']==13680
                and not actual['E470_newly_failed_metrics'] and len(actual['E470_resolved_failed_metrics'])==6,
                'All original existential alternatives and real gains/regressions preserved')
    for key in ('new_GPU_calls','new_model_calls','new_AD_calls','new_parameter_points','new_output_points','new_solver_calls','optimizer_updates'):
        p.c.require(result[key]==0,'Saved-only analysis no additional work '+key)
    for row in original['sources']+original['protected']+original['small_inputs']:p.c.verify(row)
    outcome=p.read(p.NS+'/CPU_owned_outcome_v1.json')
    p.c.require(not outcome['errors'] and outcome['resources_closed'] and p.closed(outcome['owned_cleanup']),'All original analysis CPU native resources closed')
    proc=outcome['owned_cleanup']['popen_close']['original_process']
    fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery check passed: '+args[-1])
        return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    update=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS)
    p.c.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    files=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/p.NS).iterdir()) if x.is_file()]
    files += ['assets/'+name for name in ('analyze_e516_saved_correction_residuals_v1.py',
        'audit_e516_saved_residual_decompositions_v1.py','publish_e516_saved_residuals_v1.py','finalize_e516_delivery_v1.py')]+DOCS
    p.c.require(not any(x.endswith('/post_delivery_check_v1.json') for x in files),'Fresh immutable saved-analysis delivery receipt')
    p.save('post_delivery_check_v1.json',dict(status='PASS_E516_EXACT_SAVED_RESIDUALS_AND_INTEGER_FEATURE_IDENTITIES_DELIVERED',
        bindings=[p.c.snapshot(x)['binding'] for x in files],original_sides_checked=11970,
        actual_failed_original_sides=[19,25,228,262],dimensionless_diagnostic_order=[25,262,228,19],
        all_four_failures_actually_improved=True,all_four_saved_feature_square_identities_independently_checked=True,
        current_quality='169/173_40/42_1440/1440_7/7_OR_NOT_FULLY_ACCEPTED',
        original_sources_model_trainer_manuscript_and_inputs_preserved=True,original_CPU_exit_fact=fact,
        new_GPU_calls=0,new_model_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_points=0,new_output_points=0,optimizer_updates=0,
        parameter_rounding_and_network_nonlinearity_disentangled=False,network_Hessian_claim=False,
        next_work='CPU preparation of empirical per-side residual-reserve feasibility protocol, no new solve or point in preparation',
        workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E516_DELIVERY',files=len(files),exit_fact=fact,workbench_broken_links=0,diff_check_exit=0)))


if __name__=='__main__':main()
