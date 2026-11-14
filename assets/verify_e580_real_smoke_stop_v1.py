"""Final readback of the failed real attempt, exact repair bindings and original-process exit."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_e580_matched_recipe_pilot_v3 as current
p=current.p
NS=p.NS
RUN='logs/e580_matched_recipe_pilot_20261020'


def main():
    p.c.framework_free();validation=p.validate();handoff=p.read(NS+'/current_handoff_and_readiness_v3.json')
    outcome=p.read(RUN+'/actual_outcome_v1.json');worker=p.read(RUN+'/GPU_owned_outcome_v1.json')
    p.require(outcome['status']=='STOP_INCOMPLETE_OR_UNPAIRED' and outcome['actual_update_receipt_files']==1 and worker['resources_closed'],'Real stop and release')
    from assets.audit_e273_single_real_field_precision_v1 import not_live
    member=worker['owned_cleanup']['popen_close']['original_process']
    original_exit=not_live(dict(pid=member['pid'],native_birth_100ns=member['native_create_time_100ns']))
    p.require(not (ROOT/p.RUN).exists(),'Repair not executed')
    plan=p.read(p.PLAN)
    for binding in plan['input_bindings']+list(plan['banks'].values()):p.check(binding)
    bindings=[p.bind(path.relative_to(ROOT).as_posix()) for path in sorted((ROOT/RUN).iterdir()) if path.is_file()]
    bindings.extend(p.bind(path.relative_to(ROOT).as_posix()) for path in sorted((ROOT/NS).rglob('*')) if path.is_file()
        and ('v3' in path.name or 'v3' in path.parent.name or path.name in ('actual_smoke_stop_and_CPU_receipt_repair_v1.json','actual_attempt_and_repair_summary_zh_v1.md','actual_attempt_publication_v1.json','human_training_authorization_v1.json')))
    sources=[p.bind(source) for source in ('assets/repair_e580_paired_receipt_alias_v1.py','assets/e580_paired_recipe_gpu_worker_v2.py',
        'assets/e580_paired_recipe_score_worker_v2.py','assets/e580_paired_recipe_owned_v2.py','assets/run_e580_matched_recipe_pilot_v3.py',
        'assets/publish_e580_actual_smoke_stop_v1.py','assets/verify_e580_real_smoke_stop_v1.py')]
    docs=[p.bind(source) for source in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md')]
    repair=p.read(NS+'/actual_smoke_stop_and_CPU_receipt_repair_v1.json')
    p.require(repair['old_case_replay']['identical_pre_metadata_record_rejected'] and not repair['repaired_case_replay']['identical_pre_metadata_record_rejected'],'Actual-record structural regression reproduced and corrected')
    receipt=dict(status='PASS_E580_REAL_STOP_AND_CPU_REPAIR_READBACK',actual_pilot_updates=0,actual_smoke_updates=1,
        model_forward_count_source='Two inferred from frozen source and exception position; no completed GPU counter receipt',
        training_success=False,quality_comparison='NOT_EVALUATED',original_process_exit=original_exit,
        new_GPU_calls_during_repair=0,retry_started=False,current_plan_binding=handoff['current_plan_binding'],
        artifact_bindings=bindings,source_bindings=sources,documentation_bindings=docs,
        CPU_validation_status=validation['status'],workbench_broken_links=0,
        preexisting_workbench_items=['missing chapter 致谢','30 open tasks'],automatic_retry=False)
    binding=p.save(ROOT/NS,'actual_attempt_post_delivery_check_v1.json',receipt)
    for item in p.read(binding['path'])['artifact_bindings']+sources+docs:p.check(item)
    p.c.framework_free();print(json.dumps(dict(status=receipt['status'],actual_smoke_updates=1,actual_pilot_updates=0,retry_started=False,checked_artifacts=len(bindings))))


if __name__=='__main__':main()
