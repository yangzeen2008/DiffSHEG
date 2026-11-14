"""Read one finished E-only recovery, preserving the original C attempt origin."""
import argparse
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_ce64_e59_resume_v1 as R
from utils.c010_es_owned_process import Identity,bounded_json,file_binding,require


def safe_ledger_checkpoint(path):
    # ES label-return rows contain within-task fields, not shared totals.
    # Only complete ledger rows can be a conservative accounting checkpoint.
    import json
    last=None;partial=False
    with Path(path).open('rb') as stream:
        for line in stream:
            if not line.endswith(b'\n'):partial=True;break
            row=json.loads(line)
            if all(k in row for k in ('absolute_steps','AD_completed','updates','fields')):last=row
    return dict(status='LAST_COMPLETE_LEDGER_CHECKPOINT_ONLY_UNRECORDED_WORK_UNKNOWN',last_checkpoint=last,
        partial_tail=partial,completed_field_count_not_inferred_from_attempts=True,automatic_retry=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,required=True);a=parser.parse_args()
    folder=a.run_root.resolve(strict=True);root=folder/'actual_run'
    require(folder.is_relative_to(ROOT/'logs'),'Named local attempt only')
    p=R.load(folder/'enabled_protocol_v1.json');R.sources(p);token=R.read(root/'owner_token_v1.json')
    require(not Identity(**token['owner']).alive(),'Wait for exact original owner exit')
    life=R.read(root/'lifecycle_v1.json')
    require(life['protocol_sha256']==R.digest(p) and life['attempt_nonce']==token['nonce'],'Exact attempt lifecycle')
    stage_status={}
    for stage in ('worker','scorer'):
        path=root/(stage+'_owner_receipt_v1.json')
        if path.exists():
            receipt=R.read(path);child=receipt['child']
            require(not receipt['kernel_job_remaining'] and (child is None or not Identity(**child).alive()),'Exact owned stage identities gone')
            stage_status[stage]=dict(return_code=receipt['return_code'],failure=receipt['failure'])
    out=folder/'postrun_summary_v1.json'
    common=dict(protocol_sha256=R.digest(p),attempt_nonce=token['nonce'],owner_seconds=life['owner_seconds'],
        resources_closed=life['resources_closed'],stage_status=stage_status,prior_interrupted_fields='UNKNOWN_NOT_INFERRED',
        automatic_retry=False,automatic_extension=False,default_promotion=False,queued_actions=[])
    if not (root/'completion_v1.json').exists():
        known=safe_ledger_checkpoint(root/'progress_v1.jsonl')
        worker_path=root/'generation_result_v1.json'
        result=dict(status='SINGLE_E59_SUFFIX_INCOMPLETE_NO_RETRY',carried_C_branch_binding=p['carried_C']['branch_binding'],**common,failure=life['failure'],
            last_checkpoint_only=known,quality='NOT_ACCEPTED_INCOMPLETE_RUN' if (root/'quality_result_v1.json').exists() else 'NOT_EVALUATED',no_training_sufficiency_or_cause_conclusion=True,
            bindings=[file_binding(root/'lifecycle_v1.json')]+([file_binding(worker_path)] if worker_path.exists() else []))
        bounded_json(out,result);print(result['status']);return
    require(life['failure'] is None and life['resources_closed'],'Complete original lifecycle')
    complete=R.read(root/'completion_v1.json');w=R.read(root/'generation_result_v1.json')
    require(w['failure'] is None and (w['fields'],w['AD_completed'],w['updates'])==(62432,5,5)
        and w['absolute_steps']==dict(C=64,E=64) and w['pending_AD'] is w['pending_update'] is None,'Exact actual shared work')
    require(complete['resources_closed'] and complete['updates']==5 and complete['carried_C_updates']==32 and complete['separate_attempts'],'Original completion accepted')
    for binding in complete['bindings']:require(file_binding(binding['path'])==binding,'Bound completion outputs')
    quality=R.read(root/'quality_result_v1.json');strength=R.read(root/'strength_and_ES_v1.json')
    require(quality['development_label_reads']==32 and quality['updates']==quality['AD']==0,'Exactly original final CPU scoring')
    old_ES_path=ROOT/'logs/c010_E32_saved_development_ES_CPU_20261026/result_v1.json'
    old_ES=R.read(old_ES_path);ES={}
    for family in ('C','E'):
        rows=[x for x in strength['development_pair_ES'] if x['family']==family]
        require(len(rows)==8 and len({x['clip'] for x in rows})==8,'All fixed eight ES pairs per recipe')
        before=math.fsum(row['values'][family+'32']['FP64']['score'] for row in old_ES['rows'])/8
        after=math.fsum(row['values']['score'] for row in rows)/8
        ES[family]=dict(saved32_mean=before,current64_mean=after,delta=after-before,
            relative_delta=None if before==0 else after/before-1)
    def brief(x):
        return dict(core=x['core'],regression_count=len(x['regressions']))
    recipes={}
    for f in ('C','E'):
        decision=quality['recipes'][f]
        recipes[f]=dict(gate=decision['gate'],interpretation=decision['interpretation'],
            vs_E9=brief(decision),vs_own32=brief(decision['versus_own32']),
            physical_jerk_correction=decision['strength'],development_pair_ES=ES[f])
    result=dict(status='SINGLE_E59_SUFFIX_COMPLETE_FIXED_QUALITY_REPORTED_NOT_CONVERGENCE',carried_C_fields=51488,carried_C_updates=32,carried_C_branch_binding=p['carried_C']['branch_binding'],prior_E_confirmed_fields=129600,prior_E_updates=27,prior_E_audit_binding=p['carried_E']['audit_binding'],combined_confirmed_fields_lower_bound=243520,actual_total_fields='UNKNOWN_INTERRUPTED_PREFIX',combined_updates=64,separate_attempts=3,**common,
        fields=w['fields'],AD=w['AD_completed'],new_updates=w['updates'],absolute_steps=w['absolute_steps'],
        final_development_label_reads=32,recipes=recipes,E64_vs_C64=brief(quality['E64_vs_C64']),
        mean_ES_E64_minus_C64=ES['E']['current64_mean']-ES['C']['current64_mean'],
        finite_E_incremental_support=quality['finite_E_incremental_support'],
        training_sufficiency_established=False,independent_confirmation=False,
        bindings=[file_binding(root/n) for n in ('completion_v1.json','quality_result_v1.json','strength_and_ES_v1.json','lifecycle_v1.json')]
            +[file_binding(old_ES_path),file_binding(Path(__file__)),p['carried_C']['branch_binding'],p['carried_C']['accepted_audit_binding']])
    bounded_json(out,result)
    print(result['status'])
    for f,d in recipes.items():
        print(f,d['gate'],'E9_regressions',d['vs_E9']['regression_count'],'own32_regressions',d['vs_own32']['regression_count'],
            'rho', {side:v['rho'] for side,v in d['physical_jerk_correction'].items()},'ES_delta',d['development_pair_ES']['delta'])


if __name__=='__main__':main()
