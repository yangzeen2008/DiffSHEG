"""Freeze actual existing3 JVP delivery, checks and original process exits."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e509_same_point_direction03_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
from assets.finalize_e431_screen23_v1 import closed
PREP='logs/e508_existing_direction03_preparation_20261020'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();out=p.load('actual_outcome_v1.json');plan=p.load('execution_plan_v1.json')
    result=p.load('thirteen_current_columns_comparison_result_v1.json')
    audit=p.load('independent_thirteen_column_extension_readback_v1.json')
    admitted=p.load('independent_actual_current_point_response_readback_v1.json')
    preflight=p.read(PREP+'/independent_direction03_preflight_readback_v1.json')
    p.require(not out['errors'] and admitted['current_direction_admitted']
              and not admitted['actual_point_passed'] and audit['original_model_trainer_manuscript_and_inputs_preserved'],
              'Full actual pipeline and independent review completed')
    p.require(audit['original_six_selected_passed_guards_still_passed']==[14,29,72,98,111,156]
              and len(audit['passed_native_lineages'])==6
              and audit['actual_direction_metric']=='component_mse/face_reconstruction/seam/mouth_jaw'
              and preflight['catalog_access_indices']==preflight['old_response_indices']==[3,3,3],
              'Existing3 and all six original passed native lineages')
    exits=[]
    for path in (PREP+'/CPU_owned_outcome_v1.json',p.NS+'/GPU_owned_phase_outcome_v1.json',p.NS+'/CPU_owned_phase_outcome_v1.json'):
        o=p.read(path);p.require(not o['errors'] and closed(o['owned_cleanup']),'Original native resources closed')
        proc=o['owned_cleanup']['popen_close']['original_process']
        exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    for row in plan['sources']+plan['protected']+plan['small_inputs']:p.verify(row)
    generation=p.read(PREP+'/source_generation_v1.json')
    for k,b in generation.items():
        if k.endswith('_binding'):p.require(p.c.snapshot(b['path'])['binding']==b,'Generated reviewed source preserved')
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.require(r.returncode==0,'Delivery command passed: '+args[-1])
        return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    update=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS)
    p.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    nvidia=command(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'])
    files=[]
    for ns in (PREP,p.NS):
        files += [x.relative_to(ROOT).as_posix() for x in sorted((ROOT/ns).iterdir()) if x.is_file()]
    files += ['assets/'+s for s in (
        'build_e508_existing_direction03_v1.py','prepare_e508_existing_direction03_v1.py',
        'same_point_direction03_jvp_e508_v1.py','current_point_response_e508_v1.py',
        'audit_e508_direction03_preflight_v1.py','execute_e509_same_point_direction03_v1.py',
        'finalize_e509_same_point_direction03_v1.py','compare_e509_thirteen_current_columns_v1.py',
        'audit_e509_thirteen_column_extension_v1.py','publish_e509_real_direction03_v1.py','finalize_e509_delivery_v1.py')]+DOCS
    p.require(not any(x.endswith('/post_delivery_check_v1.json') for x in files),'Fresh once-only delivery')
    bindings=[p.c.snapshot(x)['binding'] for x in files]
    p.save('post_delivery_check_v1.json',dict(
        status='PASS_E508_E509_REAL_DIRECTION03_THIRTEEN_CURRENT_COLUMNS_AND_SIX_NATIVE_LINEAGES_DELIVERED',
        bindings=bindings,current_existing_direction_indices=[6,21,9,20,1,13,2,10,4,22,0,16,3],
        selected_thirteen_row_rank=result['selected_thirteen_row_rank'],
        current03_weighted_slack_slope=result['current03_weighted_slack_slope'],
        old_certificate_still_proves_thirteen_column_infeasibility=result['old_certificate_still_proves_thirteen_column_infeasibility'],
        original_six_selected_passed_guards_still_passed=audit['original_six_selected_passed_guards_still_passed'],
        passed_native_lineages=audit['passed_native_lineages'],
        selected_mouth_seam_reconstruction_native=audit['selected_mouth_seam_reconstruction_native'],
        original_process_exit_facts=exits,original_sources_model_trainer_manuscript_and_inputs_preserved=True,
        same_point_quality='163/173_UNCHANGED_REJECTED',new_unique_parameter_points=0,
        raw_normalization_sign=1,existing_orientation=1,
        actual_direction_metric='component_mse/face_reconstruction/seam/mouth_jaw',
        new_gradient_directions=0,new_parameter_JVPs_this_case=1,new_solver_calls=0,optimizer_updates=0,
        all_original_guards_joint_feasibility_evaluated=False,finite_step_safety_evaluated=False,
        full23_current_matrix_available=False,next_CPU_joint_analysis_columns=13,
        workbench_update=update,workbench_check=check,diff_check=diff,post_cleanup_nvidia=nvidia))
    print(json.dumps(dict(status='PASS_E508_E509_DELIVERY',files=len(bindings),exits=exits,
        workbench_broken_links=0,diff_check_exit=0),ensure_ascii=False))


if __name__=='__main__':main()
