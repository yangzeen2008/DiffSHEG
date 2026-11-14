"""Freeze binary64 scalar proof and source-only fixed-point construction design."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e513_serialized_affine_witness_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json')
    for b in plan['input_bindings']:p.p.verify(b)
    result=p.read(p.NS+'/CPU_result_v1.json');p.p.verify(result['serialized_coefficient_contract_binding'])
    contract=p.read(result['serialized_coefficient_contract_binding']['path'])
    audit=p.read(p.NS+'/independent_serialization_construction_readback_v1.json')
    design=p.read(p.NS+'/one_fixed_correction_forward_design_v1.json')
    p.c.require(contract['serialized_affine_contract_passed'] and audit['full_serialized_affine_contract_passed']
                and contract['original_conjunctive_sides_checked']==11970 and not contract['failed_original_side_indices']
                and contract['OR_alternatives_checked']==13680 and len(contract['OR_groups'])==7
                and all(g['passed'] for g in contract['OR_groups']), 'All original serialized scalar affine constraints passed')
    p.c.require(audit['helper_source_review_only'] and not audit['helper_runtime_exercised']
                and not audit['complete_GPU_executor_prepared'] and not design['actual_GPU_executor_generated']
                and not design['actual_point_materialized'] and not contract['coefficients_applied']
                and not result['new_GPU_calls'] and not result['new_solver_calls'] and not result['new_parameter_points'],
                'Scalar and source preparation scope retained, no false real-execution readiness')
    for key,b in design.items():
        if key.endswith('_binding'):p.p.verify(b)
    scope=p.read(plan['scope_binding']['path']);original=p.read(scope['original_execution_plan_binding']['path'])
    for row in original['sources']+original['protected']+original['small_inputs']:p.c.verify(row)
    out=p.read(p.NS+'/CPU_owned_outcome_v1.json')
    p.c.require(not out['errors'] and out['resources_closed'] and p.closed(out['owned_cleanup']),'Original CPU process Job and physical handles closed')
    proc=out['owned_cleanup']['popen_close']['original_process']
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
    files += ['assets/'+x for x in ('prepare_e513_serialized_affine_witness_v1.py',
        'fixed_E470_affine_correction_e513_v1.py','audit_e513_serialization_and_construction_v1.py',
        'publish_e513_serialization_preparation_v1.py','finalize_e513_delivery_v1.py')]+DOCS
    p.c.require(not any(x.endswith('/post_delivery_check_v1.json') for x in files),'Fresh immutable delivery receipt')
    p.save('post_delivery_check_v1.json',dict(status='PASS_E513_SERIALIZED_SCALAR_AFFINE_PROOF_AND_E470_START_SOURCE_DESIGN_DELIVERED',
        bindings=[p.c.snapshot(x)['binding'] for x in files],
        fixed_coefficient_bytes_sha256=contract['coefficient_bytes_sha256'],
        exact_maximum_scaled_rounding_loss_bound=contract['exact_maximum_scaled_rounding_loss_bound'],
        exact_guaranteed_retained_scaled_margin=contract['exact_guaranteed_retained_scaled_margin'],
        original_conjunctive_sides_satisfied=11970,original_OR_groups_satisfied=7,OR_alternatives_checked=13680,
        independent_IEEE_bit_decode_and_additive_perturbation_readback=True,
        source_only_construction_reviewed=True,construction_helper_runtime_exercised=False,
        complete_GPU_executor_prepared=False,actual_finite_point_validated=False,
        parameter_product_sum_or_network_error_certified=False,
        original_sources_model_trainer_manuscript_and_inputs_preserved=True,original_CPU_exit_fact=fact,
        new_solver_calls=0,new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,optimizer_updates=0,
        same_point_quality='163/173_UNCHANGED_REJECTED',
        next_stage='CPU complete owned single fixed-correction forward executor and original native CPU review preparation',
        workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E513_DELIVERY',files=len(files),exit_fact=fact,workbench_broken_links=0,diff_check_exit=0)))


if __name__=='__main__':main()
