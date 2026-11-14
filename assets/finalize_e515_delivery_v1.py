"""Freeze single actual correction results, source preservation and cleanup."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e515_fixed_correction_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
from assets.finalize_e431_screen23_v1 import closed
PREP='logs/e514_fixed_correction_pipeline_20261020'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();plan=p.load('execution_plan_v1.json');out=p.load('actual_outcome_v1.json')
    audit=p.load('independent_serialized_output_and_original_gates_readback_v1.json')
    gpu=p.load('GPU_worker_result_v1.json');cpu=p.load('CPU_review_v1.json')
    p.require(not out['errors'] and audit['full_execution_complete']
              and audit['actual_point_passed']==out['actual_point_passed']==cpu['actual_point_passed'],
              'Complete scientific readback, separate from point acceptance')
    p.require(audit['original_physical_sides_checked']==11970 and audit['OR_alternatives']==13680
              and len(audit['all173_original_native_decisions'])==173
              and len(audit['all173_actual_changes_from_E470'])==173
              and audit['new_unique_parameter_points']==1 and audit['new_VJP_calls']==audit['new_JVP_calls']==audit['optimizer_updates']==0,
              'Exactly one original full-case forward and all original scientific guards')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:p.verify(row)
    for key in ('raw_binding','capture_binding','construction_binding'):
        b=gpu[key];p.require(p.c.snapshot(b['path'])['binding']==b,'Durable single-point output unchanged')
    scalar=p.read(plan['correction_coefficient_binding']['path'])
    construction=p.read(gpu['construction_binding']['path'])
    p.require(construction['serialized_coefficient_bytes_hex']==scalar['coefficient_bytes_hex']
              and construction['base_E470_parameter_named_digest']==p.read(plan['E470_construction_binding']['path'])['candidate_parameter_named_digest'],
              'Actual point used fixed13 scalars at exact audited E470 parameter bytes')
    exits=[]
    for path in (PREP+'/CPU_owned_outcome_v1.json',p.NS+'/GPU_owned_phase_outcome_v1.json',p.NS+'/CPU_owned_phase_outcome_v1.json'):
        o=p.read(path);p.require(not o['errors'] and o['resources_closed'] and closed(o['owned_cleanup']),'Every original process Job and physical handle closed')
        proc=o['owned_cleanup']['popen_close']['original_process']
        exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.require(r.returncode==0,'Delivery check passed: '+args[-1])
        return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    update=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS)
    p.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    nvidia=command(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'])
    files=[]
    for ns in (PREP,p.NS):
        files += [x.relative_to(ROOT).as_posix() for x in sorted((ROOT/ns).iterdir()) if x.is_file()]
    files += ['assets/'+name for name in ('build_e514_fixed_correction_executor_v1.py',
        'prepare_e514_fixed_correction_pipeline_v1.py','review_e514_fixed_correction_output_v1.py',
        'audit_e514_fixed_correction_preflight_v1.py','execute_e515_fixed_correction_v1.py',
        'audit_e515_actual_fixed_correction_v1.py','publish_e515_actual_fixed_correction_v1.py',
        'finalize_e515_delivery_v1.py','fixed_E470_affine_correction_e513_v1.py')]+DOCS
    p.require(not any(x.endswith('/post_delivery_check_v1.json') for x in files),'Fresh immutable once-only actual case delivery')
    bindings=[p.c.snapshot(x)['binding'] for x in files]
    p.save('post_delivery_check_v1.json',dict(status='PASS_E514_E515_SINGLE_ACTUAL_FIXED_CORRECTION_AND_FULL_ORIGINAL_GATES_DELIVERED',
        bindings=bindings,actual_point_passed=audit['actual_point_passed'],passed_native173=audit['passed_native173'],
        passed_canonical42=audit['passed_canonical42'],passed_floor1440=audit['passed_floor1440'],
        failed_physical_sides=len(audit['all_failed_physical_sides']),OR_groups_passed=sum(g['passed'] for g in audit['OR_groups']),
        E470_resolved_failed_metric_count=len(audit['E470_resolved_failed_metrics']),
        E470_original163_passed_metrics_retained=len(audit['E470_original163_passed_metrics_retained']),
        E470_new_failed_metric_count=len(audit['E470_newly_failed_metrics']),
        E470_all173_numeric_worsening_count=len(audit['all173_numeric_worsenings_from_E470']),
        original_sources_model_trainer_manuscript_and_fixed_inputs_preserved=True,
        original_process_exit_facts=exits,new_unique_parameter_points=1,new_GPU_forward_cases=1,
        new_JVP_calls=0,new_VJP_calls=0,new_solver_calls=0,optimizer_updates=0,
        automatic_retries=0,checkpoint_promoted=False,default_inference_changed=False,
        broader_case_quality_evaluated=False,next_work='CPU only saved actual output and current-affine residual diagnosis',
        workbench_update=update,workbench_check=check,diff_check=diff,post_cleanup_nvidia=nvidia))
    print(json.dumps(dict(status='PASS_E514_E515_DELIVERY',files=len(bindings),
        actual_point_passed=audit['actual_point_passed'],passed_native173=audit['passed_native173'],
        original_process_exit_facts=exits,workbench_broken_links=0,diff_check_exit=0)))


if __name__=='__main__':main()
