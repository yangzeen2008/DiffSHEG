"""Disabled fresh E-only recovery with immutable, separately attributed C64."""
import copy
from pathlib import Path
from utils import c010_ce64_runtime_v2 as B
from utils.c010_es_owned_process import file_binding,require,Identity

ROOT=B.ROOT;read=B.read;digest=B.digest;FLAGS=B.FLAGS
NAMES=B.NAMES;SHAPES=B.SHAPES;validate_bundle=B.validate_bundle
journal_accounting=B.journal_accounting
STOPPED=ROOT/'logs/c010_CE64_authorized_single_20261026T113809Z'
DEFAULT=ROOT/'logs/c010_CE64_E_recovery_CPU_20261026/disabled_protocol_v1.json'
FILES=('utils/c010_ce64_recovery_v1.py','utils/c010_ce64_recovery_ports_v1.py',
    'utils/c010_ce64_recovery_score_v1.py','assets/run_c010_CE64_E_recovery_v1.py')


def validate_C_metadata(C,audit,worker):
    require(C['family']=='C' and C['status']=='OWN32_TO64_COMPLETE_NOT_QUALITY' and C['failure'] is None,
        'Only the completed original C branch is reusable')
    require([s['step'] for s in C['snapshots']]==list(range(32,65))
        and [g['step'] for g in C['gradient_traces']]==list(range(33,65)) and len(C['quality_cases'])==16,
        'Original C64 snapshots, gradients and captures required')
    require(audit['status']=='STOPPED_RUN_C64_ACTUAL_ADAM_AND_FIXED16_RAW_AUDIT_PASS_NOT_PAIRED_QUALITY'
        and audit['C_numeric_audit']['block_steps']==128 and len(audit['C_raw_capture_checks'])==16
        and audit['original_E9_reference_bytes_preserved'] and audit['completed_real_run_C_new_updates']==32
        and audit['completed_real_run_E_new_updates']==0,'Previously accepted C64 audit only')
    require(worker['branches']==dict(C=C) and worker['absolute_steps']==dict(C=64,E=32)
        and (worker['fields'],worker['AD_completed'],worker['updates'])==(51488,32,32),
        'Original failed paired attempt is not a completed new worker')


def verify_audit_chain(audit):
    for b in audit['bindings']:
        require(file_binding(b['path'])==b,'Original accepted C audit binding changed')
    expected=(STOPPED/'stopped_C_CPU_audit_v1/plan_v1.json').resolve()
    match=[b for b in audit['bindings'] if Path(b['path']).resolve()==expected]
    require(len(match)==1,'Exactly one original accepted C audit plan')
    original=read(expected)
    for b in original['bindings']:
        require(file_binding(b['path'])==b,'Previously audited C artifact changed')


def build(path=DEFAULT):
    old=B.load(STOPPED/'enabled_protocol_v2.json');root=STOPPED/'actual_run'
    C=read(root/'C/branch_result_v1.json');w=read(root/'generation_result_v1.json')
    audit=read(STOPPED/'stopped_C_CPU_audit_v1/result_v1.json');validate_C_metadata(C,audit,w);verify_audit_chain(audit)
    p=copy.deepcopy(old);tasks=[]
    for t in old['tasks']:
        if t['family']=='E':tasks.append(dict(t,original_task_index=t['index'],index=len(tasks)))
    require(len(tasks)==90 and sum(t['field_cap'] for t in tasks)==192032
        and sum(t['kind']=='endpoint_update' for t in tasks)==32,'Exact remaining E-only budget')
    limits=dict(old['limits'],owner_seconds=12200,worker_seconds=11600,watchdog_seconds=11900)
    require(limits['owner_seconds']+read(root/'lifecycle_v1.json')['owner_seconds']<14400,
        'Proposed new cap plus previous spent owner time below original four hours, never inherited permission')
    carried=dict(root=str(root/'C'),branch_binding=file_binding(root/'C/branch_result_v1.json'),
        worker_binding=file_binding(root/'generation_result_v1.json'),owner_token_binding=file_binding(root/'owner_token_v1.json'),
        lifecycle_binding=file_binding(root/'lifecycle_v1.json'),worker_receipt_binding=file_binding(root/'worker_owner_receipt_v1.json'),
        accepted_audit_binding=file_binding(STOPPED/'stopped_C_CPU_audit_v1/result_v1.json'),
        original_attempt_nonce=w['attempt_nonce'],fields=51488,AD=32,updates=32,absolute_step=64,
        outcome='C_COMPLETE_OLD_PAIRED_ATTEMPT_FAILED',read_only=True)
    paths=[ROOT/x for x in FILES]+[STOPPED/'enabled_protocol_v2.json',STOPPED/'single_start_scope_v1.json.used.json',
        STOPPED/'stopped_C_CPU_audit_v1/plan_v1.json']
    bindings=old['input_bindings']+[file_binding(x) for x in paths]
    bindings += [v for k,v in carried.items() if k.endswith('_binding')]
    bindings += [s['binding'] for s in C['snapshots']+C['gradient_traces']]
    bindings += [m[k] for m in C['quality_cases'] for k in ('arrays_binding','component_manifest_binding')]
    p.update(schema='c010_CE64_E_only_recovery_protocol_v1',protocol_file=str(Path(path).resolve()),
        status='IMPLEMENTED_DISABLED_E_RECOVERY_NOT_RUN',tasks=tasks,field_cap=192032,VJPs=32,updates=32,
        limits=limits,carried_C=carried,initial_absolute_steps=dict(C=64,E=32),
        combined_completed_target=dict(fields=243520,AD=64,updates=64,separate_attempts=True),
        input_bindings=list({b['path']:b for b in bindings}.values()))
    for flag in FLAGS:p[flag]=False
    return p


def load(path=DEFAULT):
    p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),
        'Only explicit E-recovery admission flags may change')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed recovery flags')
    return p


def verify_carried_C(p):
    carried=p['carried_C']
    for k,b in carried.items():
        if k.endswith('_binding'):require(file_binding(b['path'])==b,'Immutable carried C origin: '+k)
    C=read(carried['branch_binding']['path']);w=read(carried['worker_binding']['path'])
    audit=read(carried['accepted_audit_binding']['path']);validate_C_metadata(C,audit,w);verify_audit_chain(audit)
    life=read(carried['lifecycle_binding']['path']);receipt=read(carried['worker_receipt_binding']['path'])
    token=read(carried['owner_token_binding']['path'])
    require(life['resources_closed'] and not life['remaining_job_PIDs'] and not receipt['kernel_job_remaining']
        and not Identity(**token['owner']).alive() and not Identity(**receipt['child']).alive(),
        'Original C worker and owner must be gone before new E process')
    require(token['nonce']==carried['original_attempt_nonce']==life['attempt_nonce']==w['attempt_nonce'],
        'Separate original C attempt identity retained')
    return C


def sources(p):
    require(p==load(p['protocol_file']),'Exact recovery protocol')
    for b in p['input_bindings']:require(file_binding(b['path'])==b,'Frozen recovery source changed: '+b['path'])
    for s in p['start_snapshots'].values():require(file_binding(s['binding']['path'])==s['binding'],'Original own32 snapshot bytes')
    verify_carried_C(p)


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'E recovery disabled before scope, output, model or optimizer')
    require(file_binding(scope['path'])==scope and scope['bytes']<65536,'Bound new one-use recovery scope')
    a=read(scope['path'])
    require(a['schema']=='c010_CE64_E_only_recovery_start_v1' and a['source']=='direct_user_message'
        and a['intent']=='start_one_E32_to64_with_carried_C64_and_quality' and a['user_instruction']
        and a['protocol_sha256']==digest(p) and a['limits']==p['limits']
        and (a['fields'],a['VJPs'],a['updates'])==(192032,32,32)
        and a['carried_C_branch_binding']==p['carried_C']['branch_binding']
        and a['allow_retry'] is a['allow_extension'] is False,'New E-only permission; old consumed paired scope cannot be reused')


class Ledger(B.Ledger):
    def __init__(self,plan,check,event):
        super().__init__(plan,check,event);self.absolute=dict(C=64,E=32)

    def begin(self,t):
        require(t['family']=='E','No C task or C model in recovery')
        super().begin(t)

    def field(self):
        require(self.fields<192032,'New E-only shared field cap')
        super().field()

    def before_AD(self):
        require(self.AD_attempts<32,'New E-only AD cap')
        super().before_AD()

    def before_update(self):
        require(self.updates<32,'New E-only update cap')
        super().before_update()


def fresh_E_worker():
    import sys
    require('datasets' not in sys.modules and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),
        'E-only worker must enter a fresh process before parent loading')
