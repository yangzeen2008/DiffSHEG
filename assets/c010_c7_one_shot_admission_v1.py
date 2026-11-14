"""One named C7 admission contract; no issuer, launcher or import-time action.

Local authorization records assert a future explicit user start; they are not
cryptographic proof of a chat message. This module never creates those records.
Old permits, changed science, absent approval and reused claims cannot start.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
RUN_ID='c010_C7_seven_term_20261107_single_v1'
PREP=ROOT/'logs/c010_C7_one_shot_preparation_CPU_20261107_v1'
ACTIVATION=ROOT/'logs/c010_C7_one_shot_activation_20261107_single_v1'
OUTPUT=ROOT/'logs/c010_C7_real_20261107_single_v1'
CONTRACT=PREP/'execution_contract_v1.json'
AUTHORIZATION=ACTIVATION/'explicit_start_authorization_v1.json'
ACTIVE_PLAN=ACTIVATION/'active_plan_v1.json'
PERMIT=ACTIVATION/'single_attempt_permit_v1.json'
CLAIM=ACTIVATION/'exclusive_launch_claim_v1.json'
ACTIVE_FLAGS=('execution_enabled','training_authorized','evaluation_authorized','execution_ready','stage_bridge_enabled')
ACTIVE_STATUS='C7_ONE_SHOT_ACTIVE_ONLY_WITH_EXPLICIT_START'


def require(ok,message):
    if not ok:raise RuntimeError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def checked(binding,expected=None):
    require(type(binding) is dict,'Concrete text binding')
    path=Path(binding['path']).resolve()
    require(path.suffix in ('.py','.json') and 'sealed' not in str(path).lower(),'Source/metadata binding only')
    require(expected is None or path==Path(expected).resolve(),'Exact named binding path')
    require(path.stat().st_size==binding['bytes']<=1 << 20,'Bounded text binding')
    raw=path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==binding['sha256'],'Bound text SHA')
    return path


def read_json(path):
    path=Path(path)
    require(path.suffix=='.json' and path.stat().st_size<=1 << 20,'Bounded JSON metadata')
    with path.open('rb') as stream:raw=stream.read((1 << 20)+1)
    require(len(raw)<=1 << 20,'Bounded JSON bytes')
    return json.loads(raw)


def active_flags(plan):
    require(type(plan) is dict and all(plan.get(key) is True for key in ACTIVE_FLAGS),
            'C7_ONE_SHOT_DISABLED_NO_CURRENT_EXPLICIT_START')


def validate_projection(active,template):
    """Only named activation slots may change; every scientific leaf is fixed."""
    active_flags(active)
    require(active.get('status')==ACTIVE_STATUS and active.get('activation_id')==RUN_ID
            and active.get('activation_identity')==RUN_ID,'Exact C7 activation identity')
    require(active.get('output_root')==str(OUTPUT) and active.get('permit') is None,'Named new run, external permit only')
    require(active.get('training_arms')==['C7_group'] and not active.get('queue'), 'Single C7, no queue')
    require(active.get('automatic_retry') is False and active.get('automatic_resume') is False,'No retry/resume')
    projected=copy.deepcopy(active)
    for key in ACTIVE_FLAGS+('status','activation_id','activation_identity','output_root'):
        require(key in template,'Explicit activation slot in disabled template')
        projected[key]=copy.deepcopy(template[key])
    require(digest(projected)==digest(template),'C7 scientific contract or non-activation metadata changed')
    return True


def load_activation(*,starting=False):
    require(AUTHORIZATION.is_file(),'C7_ONE_SHOT_NOT_ACTIVATED_NO_AUTHORIZATION_RECORD')
    authorization=read_json(AUTHORIZATION)
    require(authorization.get('schema')=='c010_C7_explicit_start_authorization_v1'
            and authorization.get('run_id')==RUN_ID,'New named C7 authorization, never old A/B')
    approval=authorization.get('approval',{})
    require(approval.get('explicit_current_scope_start') is True
            and type(approval.get('user_message_id')) is str and bool(approval['user_message_id'].strip())
            and type(approval.get('user_instruction')) is str and bool(approval['user_instruction'].strip()),
            'Future explicit current-scope user start must be recorded; continue is not issuance')
    require(approval['user_instruction'].strip() not in ('继续','继续推进','按方案继续','按你的方向继续推进')
            and approval.get('acknowledge_unverified_full_production_chain') is True,
            'No continuation-only approval; first full-chain limitations must be acknowledged')
    issued,expires=authorization.get('issued_at_unix'),authorization.get('expires_at_unix')
    require(all(type(v) in (int,float) and math.isfinite(v) for v in (issued,expires))
            and 0<expires-issued<=1800,'Bounded new-start validity window')
    if starting:require(issued<=time.time()<=expires,'Fresh start authorization, no stale start')
    contract=read_json(checked(authorization['contract_binding'],CONTRACT))
    require(contract['schema']=='c010_C7_one_shot_execution_contract_v1' and contract['run_id']==RUN_ID,'Named contract')
    template=read_json(checked(contract['disabled_plan_binding'],PREP/'disabled_plan_v1.json'))
    plan=read_json(checked(authorization['active_plan_binding'],ACTIVE_PLAN))
    permit=read_json(checked(authorization['permit_binding'],PERMIT))
    validate_projection(plan,template)
    require(permit.get('explicit_current_plan_start') is True and permit.get('single_attempt') is True
            and permit.get('activation_id')==RUN_ID and permit.get('protocol_sha256')==digest(plan)
            and permit.get('output_root')==str(OUTPUT) and permit.get('automatic_retry') is False,
            'One current C7 plan/permit, no historical starts')
    require(contract['owner_total_seconds']==6000 and contract['expected_counts']['model_calls']==9761
            and contract['expected_counts']['completed_updates']==755,'Fixed C7 execution envelope')
    require(contract['single_attempt'] is True and contract['automatic_retry'] is False,'One consumed attempt')
    for row in plan['runtime_source_bindings']:checked(row)
    return plan,permit


def require_claim(plan):
    require(CLAIM.is_file(),'C7 exclusive outer claim absent')
    claim=read_json(CLAIM)
    require(claim.get('run_id')==RUN_ID and claim.get('protocol_sha256')==digest(plan)
            and claim.get('absolute_total_seconds')==6000 and claim.get('actual_owner_launches_allowed')==1
            and claim.get('automatic_retry') is False,'Exact exclusive C7 supervisor claim')
    require(time.monotonic()<claim['started_monotonic']+6000,'Original outer deadline, never renewed')
    import psutil
    supervisor=psutil.Process(claim['supervisor_pid']);current=psutil.Process()
    require(supervisor.create_time()==claim['supervisor_create_time'] and supervisor.is_running()
            and supervisor.pid in [p.pid for p in current.parents()], 'Live original claimed supervisor ancestry')
    return claim


def closed_gate(plan,permit):
    active_flags(plan)  # Before metadata, identity, hardware, root or process work.
    current,current_permit=load_activation()
    require(digest(plan)==digest(current) and permit==current_permit,'Exactly the authorized plan and permit')
    require_claim(plan)


def child_bootstrap():
    plan,permit=load_activation()
    closed_gate(plan,permit)
    return plan,permit
