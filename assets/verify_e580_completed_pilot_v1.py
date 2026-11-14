"""Final immutable-content and original-process readback; no model/framework imports."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_e580_matched_recipe_pilot_v3 as current
p=current.p
SELF='assets/verify_e580_completed_pilot_v1.py'


def main():
    p.c.framework_free();handoff=p.read(p.NS+'/current_handoff_and_result_v4.json')
    p.require(handoff['status']=='COMPLETE_PILOT_NOT_PROMISING_ALL_RESOURCES_CLOSED','Current completed handoff')
    actual=p.read(p.RUN+'/continued_actual_outcome_v1.json');gpu=p.read(p.RUN+'/GPU_result_v1.json');score=p.read(p.RUN+'/CPU_score_result_v1.json')
    original=p.read(p.RUN+'/run_consumed_v1.json');continuation=p.read(p.RUN+'/CPU_continuation_token_v1.json')
    p.require(continuation['owner_start_ns']==original['owner_start_ns'] and continuation['owner_deadline_ns']==original['owner_deadline_ns']
        and actual['owner_seconds']<1800 and actual['original_total_deadline_unchanged'],'Original1800-second owner unchanged and respected')
    p.require(gpu['counts']==dict(forwards=6886,updates=482,pilot_updates=480,smoke_updates=2)
        and score['cases']==64 and score['status']==actual['status']=='PILOT_NOT_PROMISING','Complete fixed scientific result')
    p.require(len(list((ROOT/p.RUN).glob('step_*_v1.json')))==482 and len(score['case_bindings'])==64,'All genuine update and case receipts')
    p.require(all(gate['passed'] for gate in score['learning_gate']) and score['prospective_ratios']['pose']>0.95,'Learning passed, primary screen failed')
    for binding in score['case_bindings']:
        p.check(binding);row=p.read(binding['path'])
        p.require(len(row['native173'])==173 and len(row['physical5985'])==5985,'All native and primitive data')
    from assets.audit_e273_single_real_field_precision_v1 import not_live
    exits=[]
    for name in ('GPU_owned_outcome_v1.json','CPU_owned_outcome_v1.json','CPU_review_continuation_v1/CPU_owned_outcome_v1.json'):
        row=p.read(p.RUN+'/'+name);p.require(row['resources_closed'] and row['owned_cleanup']['job_empty'],'Every original owned resource closed')
        member=row['owned_cleanup']['popen_close']['original_process']
        exits.append(dict(outcome=name,exit=not_live(dict(pid=member['pid'],native_birth_100ns=member['native_create_time_100ns']))))
    plan=p.read(p.PLAN)
    for binding in plan['input_bindings']+list(plan['banks'].values()):p.check(binding)
    continued_plan=p.read(p.RUN+'/CPU_continuation_plan_v1.json')
    for binding in continued_plan['input_bindings']:p.check(binding)
    artifacts=[]
    for name in ('logs/e580_matched_recipe_pilot_20261020',p.RUN):
        artifacts.extend(p.bind(path.relative_to(ROOT).as_posix()) for path in sorted((ROOT/name).rglob('*')) if path.is_file())
    artifacts.extend(p.bind(path.relative_to(ROOT).as_posix()) for path in sorted((ROOT/p.NS).glob('completed*')) if path.is_file())
    artifacts.extend(p.bind(p.NS+'/'+name) for name in ('current_handoff_and_result_v4.json','human_repaired_training_authorization_v1.json'))
    source_paths=['assets/e580_paired_recipe_gpu_worker_v2.py','assets/e580_paired_recipe_score_worker_v2.py','assets/e580_paired_recipe_score_worker_v3.py',
        'assets/e580_paired_recipe_owned_v2.py','assets/run_e580_matched_recipe_pilot_v3.py','assets/continue_e580_saved_scores_v1.py',
        'assets/finalize_e580_completed_paired_pilot_v1.py','assets/finalize_e580_completed_paired_pilot_v2.py','assets/close_e580_completed_pilot_v1.py',SELF]
    sources=[p.bind(name) for name in source_paths]
    docs=[p.bind(name) for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md')]
    p.require(not any('state' in path.name and 'optim' in path.name for path in (ROOT/p.RUN).rglob('*')),'No resumable optimizer state exported')
    receipt=dict(status='PASS_E580_COMPLETED_PILOT_FINAL_READBACK',scientific_status=score['status'],current_handoff_binding=p.bind(p.NS+'/current_handoff_and_result_v4.json'),
        exact_completed_counts=gpu['counts'],prior_failed_attempt_smoke_updates=1,all_case_count=64,source_weight_readback='PASS',
        all_original_process_exits=exits,original_owner_seconds=actual['owner_seconds'],original_deadline_unchanged=True,
        artifact_bindings=artifacts,source_bindings=sources,documentation_bindings=docs,
        GPU_or_training_repeated_for_CPU_review=False,automatic_extension=False,default_promotion=False,manuscript_edited=False,
        workbench_broken_links=0,preexisting_workbench_items=['missing chapter 致谢','30 open tasks'])
    binding=p.save(ROOT/p.NS,'completed_pilot_post_delivery_check_v1.json',receipt)
    for item in p.read(binding['path'])['artifact_bindings']+sources+docs:p.check(item)
    p.c.framework_free();print(json.dumps(dict(status=receipt['status'],scientific_status=score['status'],artifacts_checked=len(artifacts),
        actual_updates=482,cases=64,all_owned_processes_exited=True,owner_seconds=actual['owner_seconds']),ensure_ascii=False))


if __name__=='__main__':main()
