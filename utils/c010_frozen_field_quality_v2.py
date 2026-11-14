"""Single zero-model preflight repair; same generation/scoring, original clocks.

Only E9 file byte metadata changes. The first stopped attempt and its source
stay immutable. No second repair, new samples, weights, compute or time budget.
"""
from pathlib import Path
import time
from utils import c010_frozen_field_quality_v1 as OLD
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity

ROOT=OLD.ROOT
PRIOR=ROOT/'logs/c010_frozen_field_quality_single_20261026T221645Z/actual_run'
DEFAULT=ROOT/'logs/c010_frozen_field_quality_runtime_20261027/disabled_protocol_v3.json'
FLAGS=OLD.FLAGS;LIMITS=OLD.LIMITS
read=OLD.read;digest=OLD.digest;sources=OLD.sources;journal_accounting=OLD.journal_accounting
generate=OLD.generate;score=OLD.score


def recovery_budget():
    t=read(PRIOR/'owner_token_v1.json');w=read(PRIOR/'generation_result_v1.json');life=read(PRIOR/'lifecycle_v1.json')
    receipt=read(PRIOR/'worker_owner_receipt_v1.json')
    require(life['resources_closed'] and not life['remaining_job_PIDs']
        and not Identity(**t['owner']).alive() and not Identity(**receipt['child']).alive(),'Prior exact processes closed')
    require(w['completed_case_fields']==0 and w['cases']==[] and w['live_last_counts'] is None
        and w['label_payload_reads']==w['updates']==w['AD']==0 and w['peak_GPU_allocated_bytes']==0
        and w['failure']['message']=='Streamed input binding changed' and not (PRIOR/'loaded_states_v1.json').exists(),
        'Only this model-free metadata failure can receive one repair')
    return dict(original_owner_start=t['start'],worker_deadline=t['worker_deadline'],
                watchdog_deadline=t['watchdog_deadline'],owner_deadline=t['owner_deadline'],
                prior_attempt=str(PRIOR),prior_nonce=t['nonce'])


def build(path=DEFAULT):
    p=OLD.build(path);prior=read(PRIOR.parent/'enabled_protocol_v1.json')
    first=p['parent_checkpoints'][0]
    require(first['binding']['sha256']==prior['parent_checkpoints'][0]['binding']['sha256'], 'Expected E9 content SHA unchanged')
    first['binding']['bytes']=Path(first['binding']['path']).stat().st_size
    require(first['binding']['bytes']==1878148394,'Correct E9 size; not E1401878148842')
    p.update(schema='c010_frozen_three_track_quality_v2_zero_model_preflight_repair',
        absolute_budget_origin=recovery_budget(),zero_model_preflight_repairs=1,prior_attempt_retained=True)
    paths=[Path(__file__),ROOT/'assets/run_c010_frozen_field_quality_v2.py',PRIOR/'owner_token_v1.json',
        PRIOR/'generation_result_v1.json',PRIOR/'lifecycle_v1.json',PRIOR/'worker_owner_receipt_v1.json',
        PRIOR.parent/'enabled_protocol_v1.json']
    p['input_bindings']+= [file_binding(f) for f in paths]
    return p


def load(path=DEFAULT):
    p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),'Only enabled flags can differ from exact repair')
    require(all(type(p[k]) is bool for k in FLAGS) and p['training_authorized'] is False,'Inference only')
    return p


def admit(p,scope):
    OLD.admit(p,scope);s=read(scope['path'])
    require(s['zero_model_preflight_repair_of']==str(PRIOR)
        and s['absolute_budget_origin']==p['absolute_budget_origin']==recovery_budget()
        and time.monotonic()<p['absolute_budget_origin']['worker_deadline'],
        'One identified zero-model technical restart under original remaining clock')
