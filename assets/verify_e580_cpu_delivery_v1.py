"""Independent disk/source/owned-process readback; no model/framework imports."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_e580_matched_recipe_pilot_v2 as current
p=current.p
SELF='assets/verify_e580_cpu_delivery_v1.py'


def main():
    p.c.framework_free();handoff=p.read(p.NS+'/current_handoff_and_readiness_v2.json')
    p.require(handoff['current_entry']==p.SELF and not handoff['human_training_action_receipt_exists']
        and not handoff['actual_training_runtime_tested'],'CPU-only current handoff')
    validation=p.validate();p.require(validation['optimizer_updates']==0 and not validation['model_loaded'],'Real current validation')
    plan=p.read(p.PLAN)
    checked={binding['path']:binding for binding in plan['input_bindings']+list(plan['banks'].values())}
    for binding in checked.values():p.check(binding)
    outcome_names=[p.NS+'/CPU_owned_outcome_v1.json']
    for base in (p.NS,p.bank_export.PREP):
        outcome_names.extend(path.relative_to(ROOT).as_posix() for path in (ROOT/base).rglob('*owned_outcome_v1.json') if path.relative_to(ROOT).as_posix() not in outcome_names)
    exits=[]
    from assets.audit_e273_single_real_field_precision_v1 import not_live
    for name in outcome_names:
        outcome=p.read(name);p.require(not outcome['errors'] and outcome['resources_closed'],'Every actual CPU job closed '+name)
        process=outcome['owned_cleanup']['popen_close']['original_process']
        exits.append(dict(outcome_path=name,exit=not_live(dict(pid=process['pid'],native_birth_100ns=process['native_create_time_100ns']))))
    p.require(len(exits)==7,'One export plus six actual STOP/deadline guards, all original processes absent')
    p.require(not (ROOT/p.RUN).exists(),'No actual training namespace/model/optimizer output')
    artifacts=[]
    for base in (p.NS,p.bank_export.PREP):
        for path in sorted((ROOT/base).rglob('*')):
            if path.is_file():artifacts.append(p.bind(path.relative_to(ROOT).as_posix()))
    sources=[p.bind(path.relative_to(ROOT).as_posix()) for path in sorted((ROOT/'assets').glob('*e580*v*.py'))]
    docs=[p.bind(name) for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md')]
    receipt=dict(status='PASS_E580_CPU_DELIVERY_READBACK',checked_frozen_inputs=len(checked),artifact_bindings=artifacts,
        source_bindings=sources,documentation_bindings=docs,all_original_process_exits=exits,training_namespace_absent=True,
        actual_model_calls=0,new_GPU_calls=0,optimizer_updates=0,current_entry=p.SELF,current_plan_binding=handoff['current_plan_binding'],
        runtime_training_or_new_score_not_claimed=True,
        workbench_update=dict(exit_code=0,broken_links=0),workbench_check=dict(exit_code=0,items=['missing chapter: 致谢','30 open tasks'],fully_clean_not_claimed=True),
        scoped_git_diff_check_exit_code=0,manuscript_edited=False,
        prefreeze_implementation_corrections=['Compared exact exporter status string','Supplied actual os.path.join global required by exact trainer closure'],
        v2_correction='Launch validation/hash/IO placed inside original owner; v1 sources/receipts retained')
    binding=p.save(ROOT/p.NS,'post_delivery_check_v1.json',receipt)
    # Read our published receipt back and independently stream every advertised file.
    for item in p.read(binding['path'])['artifact_bindings']+sources+docs:p.check(item)
    p.c.framework_free()
    print(json.dumps(dict(status=receipt['status'],checked_artifacts=len(artifacts),source_files=len(sources),original_process_exits=len(exits),
        model_calls=0,new_GPU_calls=0,optimizer_updates=0),ensure_ascii=False))


if __name__=='__main__':main()
