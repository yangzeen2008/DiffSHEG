"""Disabled five-update E59 suffix; previous attempts remain immutable origins."""
import copy
import hashlib
import io
from pathlib import Path

from utils import c010_ce64_recovery_v1 as P
from utils.c010_es_owned_process import Identity, file_binding, require

ROOT=P.ROOT; read=P.read; digest=P.digest; FLAGS=P.FLAGS
NAMES=P.NAMES; SHAPES=P.SHAPES; validate_bundle=P.validate_bundle
journal_accounting=P.journal_accounting
STOPPED=ROOT/'logs/c010_CE64_E_recovery_authorized_single_20261026T151445Z'
DEFAULT=ROOT/'logs/c010_CE64_E59_suffix_CPU_20261027/disabled_protocol_v1.json'
FILES=('utils/c010_ce64_e59_resume_v1.py','utils/c010_ce64_e59_ports_v1.py',
       'utils/c010_ce64_e59_score_v1.py','assets/run_c010_CE64_E59_suffix_v1.py')


def prefix():
    """Read accepted post-stop provenance; never invent a worker final manifest."""
    a=STOPPED/'deadline_prefix_CPU_audit_v1'
    result=read(a/'result_v1.json'); index=read(a/'derived_saved_index_v1.json')
    require(result['status']=='DEADLINE_STOPPED_ACTUAL_E_PREFIX_ADAM_PASS_NOT_QUALITY'
        and result['accepted_reuse'] and result['returned_and_saved_new_updates']==27
        and result['numeric_blocks']==108 and result['last_saved_absolute_step']==59,
        'Accepted actual E32-to59 prefix only')
    require(index['origin']=='POSTSTOP_DERIVED_INDEX_FROM_COMPLETE_TASKS'
        and [s['step'] for s in index['snapshots']]==list(range(32,60))
        and [g['step'] for g in index['gradient_traces']]==list(range(33,60)),
        'Complete derived prefix; not original final manifest')
    for b in result['bindings']+read(a/'plan_v1.json')['bindings']:
        require(file_binding(b['path'])==b,'Previously accepted E prefix changed')
    actual=STOPPED/'actual_run'; token=read(actual/'owner_token_v1.json')
    receipt=read(actual/'worker_owner_receipt_v1.json'); life=read(actual/'lifecycle_v1.json')
    finalizer=read(STOPPED/'automatic_finalizer_started_v1.json')
    require(life['resources_closed'] and not life['remaining_job_PIDs'] and not receipt['kernel_job_remaining'],
        'Prior E resources closed')
    for v in (token['owner'],receipt['child'],finalizer['identity']):
        require(not Identity(**v).alive(),'Prior exact E process must be gone')
    require(not (actual/'generation_result_v1.json').exists(), 'Preserve absent final worker manifest')
    return result,index,token


def build(path=DEFAULT):
    old=P.load(STOPPED/'enabled_protocol_v1.json'); P.sources(old)
    a,index,token=prefix(); p=copy.deepcopy(old)
    # Only incomplete original tasks, preserving absolute steps, inputs and seeds.
    tasks=[dict(old['tasks'][0],index=0,step=59,prior_E_task_index=0)]
    for t in old['tasks']:
        if t['index']>=55:
            tasks.append(dict(t,index=len(tasks),prior_E_task_index=t['index']))
    require(len(tasks)==36 and sum(t['field_cap'] for t in tasks)==62432
        and [t['step'] for t in tasks if t['kind']=='endpoint_update']==list(range(60,65)),
        'Only five missing updates, monitors and fixed16')
    carried=dict(root=str(STOPPED/'actual_run/E'),
        index_binding=file_binding(STOPPED/'deadline_prefix_CPU_audit_v1/derived_saved_index_v1.json'),
        audit_binding=file_binding(STOPPED/'deadline_prefix_CPU_audit_v1/result_v1.json'),
        lifecycle_binding=file_binding(STOPPED/'actual_run/lifecycle_v1.json'),
        owner_binding=file_binding(STOPPED/'actual_run/owner_token_v1.json'),
        consumed_scope_binding=file_binding(STOPPED/'single_E_recovery_scope_v1.json.used.json'),
        attempt_nonce=token['nonce'],confirmed_fields=129600,AD=27,updates=27,
        extra_interrupted_fields='UNKNOWN_NOT_INFERRED',read_only=True)
    bindings=old['input_bindings']+[file_binding(ROOT/n) for n in FILES]
    bindings += [file_binding(STOPPED/'enabled_protocol_v1.json')]
    bindings += [v for k,v in carried.items() if k.endswith('_binding')]
    bindings += [s['binding'] for s in index['snapshots']+index['gradient_traces']]
    p.update(schema='c010_CE64_E59_suffix_protocol_v1',protocol_file=str(Path(path).resolve()),
        status='IMPLEMENTED_DISABLED_E59_SUFFIX_NOT_RUN',tasks=tasks,field_cap=62432,VJPs=5,updates=5,
        limits=dict(old['limits'],owner_seconds=7200,worker_seconds=6600,watchdog_seconds=6900),
        carried_E=carried,initial_absolute_steps=dict(C=64,E=59),
        combined_completed_target=dict(confirmed_fields_lower_bound=243520,actual_fields='UNKNOWN_INTERRUPTED_PREFIX',
            AD=64,updates=64,separate_attempts=3),
        input_bindings=list({b['path']:b for b in bindings}.values()))
    p['start_snapshots']['E']=copy.deepcopy(index['snapshots'][-1])
    for k in FLAGS:p[k]=False
    return p


def load(path=DEFAULT):
    p=read(path); expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),
        'Only explicit suffix admission flags may differ')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed suffix flags')
    return p


def verify_carried_C(p):return P.verify_carried_C(p)


def sources(p):
    require(p==load(p['protocol_file']),'Exact E59 suffix protocol')
    for b in p['input_bindings']:
        require(file_binding(b['path'])==b,'Frozen suffix source changed')
    require(p['start_snapshots']['E']==prefix()[1]['snapshots'][-1],'Audited E59 source only')
    verify_carried_C(p)


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'E59 suffix disabled before scope, output or model')
    require(file_binding(scope['path'])==scope and scope['bytes']<65536,'New bounded suffix scope')
    a=read(scope['path'])
    require(a['schema']=='c010_CE64_E59_suffix_start_v1' and a['source']=='direct_user_message'
        and a['intent']=='start_one_E59_to64_and_original_fixed_quality' and a['user_instruction']
        and a['protocol_sha256']==digest(p) and a['limits']==p['limits']
        and (a['fields'],a['VJPs'],a['updates'])==(62432,5,5)
        and a['carried_E_audit_binding']==p['carried_E']['audit_binding']
        and a['carried_C_branch_binding']==p['carried_C']['branch_binding']
        and a['allow_retry'] is a['allow_extension'] is False,
        'Explicit new suffix scope; consumed older attempts confer no extension')


def restore_into(head,optimizer,plan,family,check=lambda:None):
    """Restore the saved E59 head and every Adam value, without optimizer.step."""
    import torch
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    require(family=='E' and list(head.state_dict())==list(NAMES) and not optimizer.state,
        'Fresh exclusive E head and Adam only')
    s=plan['start_snapshots']['E']; b=s['binding']; check()
    require(s['step']==59 and b['bytes']<2<<20,'Exact bounded E59 container')
    raw=Path(b['path']).read_bytes()
    require(len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256'],'Hash/parse same E59 bytes')
    bundle=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    validate_bundle(bundle,s,plan['optimizer'],step=59)
    require([id(q) for q in optimizer.param_groups[0]['params']]==[id(q) for q in head.parameters()],
        'Exact local ordered parameters')
    head.load_state_dict(bundle['head'],strict=True); optimizer.load_state_dict(bundle['optimizer'])
    current=optimizer.state_dict(); require(_tree_hash(head.state_dict())==s['head_sha256'],'Exact E59 head')
    for i,q in enumerate(head.parameters()):
        require(q.grad is None,'No carried gradient')
        for k in ('step','exp_avg','exp_avg_sq'):
            require(torch.equal(current['state'][i][k].detach().cpu(),bundle['optimizer']['state'][i][k]),
                'Exact E59 moments and absolute counter')
        for k in ('exp_avg','exp_avg_sq'):
            require(optimizer.state[q][k].device==q.device,'Moments on local head device')
    check()
    return dict(family='E',step=59,head_sha256=s['head_sha256'],snapshot_binding=b,Adam_empty=False,
        moment_blocks=4,absolute_steps=[float(current['state'][i]['step']) for i in range(4)],optimizer_steps_performed=0)


class Ledger(P.B.Ledger):
    def __init__(self,plan,check,event):
        super().__init__(plan,check,event); self.absolute=dict(C=64,E=59)
    def begin(self,t):
        require(t['family']=='E','No C task in suffix'); super().begin(t)
    def field(self):
        require(self.fields<62432,'Suffix field cap'); super().field()
    def before_AD(self):
        require(self.AD_attempts<5,'Five suffix AD cap'); super().before_AD()
    def before_update(self):
        require(self.updates<5,'Five suffix updates cap'); super().before_update()


fresh_E_worker=P.fresh_E_worker
