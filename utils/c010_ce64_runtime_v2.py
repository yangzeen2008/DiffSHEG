"""Version2 paired continuation, binding independent raw quality verification."""
import hashlib
import io
import json
import math
from pathlib import Path

from utils.c010_es_owned_process import bounded_json,file_binding,require

ROOT=Path(__file__).resolve().parents[1]
DESIGN=ROOT/'logs/c010_CE32_to64_design_only_20261026/design_only_v1.json'
OLD_E=ROOT/'logs/c010_E32_authorized_single_20261026T060759Z'
DEFAULT=ROOT/'logs/c010_CE64_runtime_CPU_v2r2_20261026/disabled_protocol_v2.json'
FLAGS=('execution_enabled','execution_ready','training_authorized')
FILES=('utils/c010_ce64_runtime_v2.py','utils/c010_ce64_runtime_v1.py','utils/c010_ce64_ports_v1.py','utils/c010_ce64_score_v2.py','assets/run_c010_CE64_owned_v2.py')
NAMES=('layers.0.weight','layers.0.bias','layers.2.weight','layers.2.bias')
SHAPES=((64,512),(64,),(24,64),(24,))


def read(p):
    p=Path(p);require(p.stat().st_size<8<<20,'Bounded metadata');return json.loads(p.read_text('utf8'))


def digest(p):return hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def tasks(cases):
    rows=[]
    def add(family,kind,step,source=-1,seeds=(),cap=0,case=None):
        rows.append(dict(index=len(rows),family=family,kind=kind,step=step,source_index=source,seeds=list(seeds),field_cap=cap,case=case))
    for family in ('C','E'):
        add(family,'restore',32)
        if family=='C':
            for i in range(4):add(family,'endpoint_monitor',32,i,[261004000+i],3200)
        for step in range(33,65):
            if family=='C':add(family,'original_update',step,(step-1)%4,[261001000+100*step+j for j in range(8)],8)
            else:add(family,'endpoint_update',step,(step-1)%4,[261002000+step],4800)
            add(family,'snapshot',step)
        for i in range(4):
            add(family,'original_monitor',64,i,[261003000+100*i+j for j in range(8)],8)
            add(family,'endpoint_monitor',64,i,[261004000+i],3200)
        for case in cases:add(family,'quality_capture',64,case['source_index'],[case['identity']['seed']],1600,case)
        add(family,'close',64)
    return rows


def build(path=DEFAULT):
    d=read(DESIGN);e=read(OLD_E/'enabled_learning_protocol_v2.json');q=read(OLD_E/'enabled_quality_protocol_v2.json')
    schedule=tasks(q['cases']);limits=dict(d['proposed_limits']);limits['owner_seconds']=limits.pop('global_owner_seconds')
    paths=[DESIGN,OLD_E/'enabled_learning_protocol_v2.json',OLD_E/'enabled_quality_protocol_v2.json']+[ROOT/x for x in FILES]
    bindings=[file_binding(p) for p in paths]+d['bindings']+e['local_bindings']+e['inherited_source_bindings']+q['local_bindings']+q['source_bindings']
    bindings += [file_binding(ROOT/x) for x in ('utils/c010_e32_real_ports_v1.py','utils/c010_c32_real_ports.py','utils/c010_e32_readback_v2.py',
        'utils/c010_conditional_endpoint_pair.py','utils/c010_original_objective_control.py','utils/c010_arm_zero_update_pipeline.py','utils/c010_arm_screen_metrics.py',
        'utils/c010_es_control_evaluation.py','assets/run_c010_E32_quality_v2.py')]
    bindings += [q['C32_metrics_binding'],q['C32_index_binding'],file_binding(OLD_E/'quality_actual/paired_metrics_v1.json')]+list(q['stats'].values())
    bindings=list({b['path']:b for b in bindings}.values())
    require(sum(t['field_cap'] for t in schedule)==243520 and sum(t['kind'].endswith('_update') for t in schedule)==64,'Paired exact task budget')
    return dict(schema='c010_CE64_continuation_protocol_v2',protocol_file=str(Path(path).resolve()),
        execution_enabled=False,execution_ready=False,training_authorized=False,status='IMPLEMENTED_DISABLED_REAL_RESUME_NOT_RUN',
        design_binding=file_binding(DESIGN),limits=limits,tasks=schedule,field_cap=243520,VJPs=64,updates=64,
        start_snapshots=d['start_snapshots_copied_from_existing_metadata'],optimizer=d['optimizer'],parent=e['parent'],data=e['data'],
        original_candidate_binding=e['original_candidate_binding'],parent_loader_source_bindings=e['parent_loader_source_bindings'],
        cases=q['cases'],stats=q['stats'],arm_coordinates=q['arm_coordinates'],C32_cases=q['C32_cases'],
        E32_cases=read(OLD_E/'quality_actual/capture_index_v1.json')['cases'],
        old_metrics=dict(C=q['C32_metrics_binding'],E=file_binding(OLD_E/'quality_actual/paired_metrics_v1.json')),
        input_bindings=bindings,automatic_retry=False,automatic_extension=False,independent_confirmation=False,queued_actions=[])


def load(path=DEFAULT):
    p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),'Only explicit admission flags may change')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed admission flags');return p


def sources(p):
    require(p==load(p['protocol_file']),'Exact bound continuation plan')
    for b in p['input_bindings']:require(file_binding(b['path'])==b,'Frozen continuation source changed: '+b['path'])
    for s in p['start_snapshots'].values():require(file_binding(s['binding']['path'])==s['binding'],'Exact own32 snapshot bytes')


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'CE64 disabled before scope, output, parents or optimizer')
    require(file_binding(scope['path'])==scope and scope['bytes']<65536,'Exact one-use new scope')
    a=read(scope['path'])
    require(a['schema']=='c010_CE64_single_start_v1' and a['source']=='direct_user_message' and a['intent']=='start_one_CE32_to64_learning_and_quality'
        and a['user_instruction'] and a['protocol_sha256']==digest(p) and a['limits']==p['limits']
        and (a['fields'],a['VJPs'],a['updates'])==(243520,64,64) and a['allow_retry'] is a['allow_extension'] is False,'Explicit bounded learning scope, never inherited')


def validate_bundle(bundle,snapshot,opt,*,step):
    import torch
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    require(set(bundle)=={'step','head','optimizer'} and bundle['step']==step and list(bundle['head'])==list(NAMES),'Own absolute checkpoint layout')
    require(_tree_hash(bundle['head'])==snapshot['head_sha256'],'Own family head fingerprint')
    groups=bundle['optimizer']['param_groups'];state=bundle['optimizer']['state']
    require(len(groups)==1 and groups[0]['params']==[0,1,2,3] and set(state)=={0,1,2,3},'All four nonempty Adam blocks')
    g=groups[0]
    require(g['lr']==opt['learning_rate'] and tuple(g['betas'])==tuple(opt['betas']) and g['eps']==opt['eps'] and g['weight_decay']==opt['weight_decay']
        and g['foreach'] is opt['foreach'] and g.get('amsgrad',False) is False and g.get('maximize',False) is False,'Original Adam math unchanged')
    for i,(name,shape) in enumerate(zip(NAMES,SHAPES)):
        value=bundle['head'][name];item=state[i]
        require(value.dtype==torch.float32 and tuple(value.shape)==shape and torch.isfinite(value).all(),'Finite original FP32 head')
        require(set(item)=={'step','exp_avg','exp_avg_sq'} and item['step'].numel()==1 and float(item['step'])==step,'Exact absolute Adam counter')
        for key in ('exp_avg','exp_avg_sq'):
            v=item[key];require(v.dtype==torch.float32 and tuple(v.shape)==shape and torch.isfinite(v).all(),'Finite full original Adam moment')
        require((item['exp_avg_sq']>=0).all(),'Nonnegative second moment')


def restore_into(head,optimizer,plan,family,check=lambda:None):
    """Restore fresh exclusive objects; never call optimizer.step or alter originals."""
    import torch
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    require(family in ('C','E') and list(head.state_dict())==list(NAMES) and not optimizer.state,'Fresh local objects, explicit own family')
    snapshot=plan['start_snapshots'][family];b=snapshot['binding'];check()
    require(b['bytes']<2<<20,'Bounded small-head/Adam container')
    raw=Path(b['path']).read_bytes();require(len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256'],'Hash/parse same snapshot bytes')
    bundle=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    validate_bundle(bundle,snapshot,plan['optimizer'],step=32)
    require([id(p) for p in optimizer.param_groups[0]['params']]==[id(p) for p in head.parameters()],'Exact ordered local optimizer parameters')
    head.load_state_dict(bundle['head'],strict=True);optimizer.load_state_dict(bundle['optimizer'])
    current=optimizer.state_dict();require(_tree_hash(head.state_dict())==snapshot['head_sha256'],'Loaded exact own head')
    for i,param in enumerate(head.parameters()):
        require(param.grad is None,'No restored gradient')
        for key in ('step','exp_avg','exp_avg_sq'):
            require(torch.equal(current['state'][i][key].detach().cpu(),bundle['optimizer']['state'][i][key]),'Restored exact own moments and counter')
        require(optimizer.state[param]['exp_avg'].device==param.device and optimizer.state[param]['exp_avg_sq'].device==param.device,'Moments on local parameter device')
    check();return dict(family=family,step=32,head_sha256=snapshot['head_sha256'],snapshot_binding=b,Adam_empty=False,
        moment_blocks=4,absolute_steps=[float(current['state'][i]['step']) for i in range(4)],optimizer_steps_performed=0)


class Ledger:
    def __init__(self,plan,check,event):
        self.plan,self.check,self.event=plan,check,event;self.active=None;self.within=0;self.fields=0;self.completed=[]
        self.AD_attempts=self.AD_completed=self.updates=0;self.absolute=dict(C=32,E=32);self.pending_AD=self.pending_update=None

    def begin(self,t):
        self.check();require(self.active is None and t==self.plan['tasks'][len(self.completed)],'Exact common ordered task')
        self.active=t;self.within=0;self.event(dict(event='task_begin',task=t,**self.accounting()))

    def field(self):
        self.check();require(self.active is not None and self.within<self.active['field_cap'] and self.fields<243520,'Per-task and shared field attempt caps')
        self.within+=1;self.fields+=1

    def before_AD(self):
        t=self.active;self.check();required=8 if t['kind']=='original_update' else 3200
        require(t['kind'] in ('original_update','endpoint_update') and self.absolute[t['family']]+1==t['step'] and self.within==required
            and self.AD_attempts==self.AD_completed==self.updates and self.updates<64,'One AD only after complete original or paired graph')
        self.AD_attempts+=1;self.pending_AD=(t['family'],t['step']);self.event(dict(event='AD_begin',**self.accounting()))

    def after_AD(self):
        t=self.active;require(self.pending_AD==(t['family'],t['step']) and self.within==t['field_cap'],'Complete own AD/rematerialization')
        self.AD_completed+=1;self.pending_AD=None;self.event(dict(event='AD_return',**self.accounting()));self.check()

    def before_update(self):
        t=self.active;self.check();require(self.pending_AD is self.pending_update is None and self.AD_completed==self.updates+1
            and self.within==t['field_cap'] and self.absolute[t['family']]+1==t['step'],'Complete absolute-step gradient before optimizer')
        self.pending_update=(t['family'],t['step']);self.event(dict(event='update_begin',**self.accounting()))

    def updated(self):
        t=self.active;require(self.pending_update==(t['family'],self.absolute[t['family']]+1) and t['step']==self.absolute[t['family']]+1,'Own native update returned exactly once')
        self.absolute[t['family']]+=1;self.updates+=1;self.pending_update=None;self.event(dict(event='update_return',**self.accounting()))

    def finish(self):
        self.check();require(self.within==self.active['field_cap'] and self.pending_AD is self.pending_update is None,'Complete task with no uncertain native action')
        self.completed.append(self.active['index']);self.event(dict(event='task_complete',**self.accounting()));self.active=None

    def accounting(self):
        return dict(fields=self.fields,AD_attempts=self.AD_attempts,AD_completed=self.AD_completed,updates=self.updates,
            absolute_steps=dict(self.absolute),pending_AD=self.pending_AD,pending_update=self.pending_update,
            possible_AD_completed_upper=self.AD_completed+int(self.pending_AD is not None),possible_updates_upper=self.updates+int(self.pending_update is not None),
            completed_tasks=list(self.completed))


def journal_accounting(path):
    path=Path(path)
    if not path.exists():return dict(status='NO_SAFE_CHECKPOINT_COUNTS_UNKNOWN')
    last=None;partial=False
    with path.open('rb') as f:
        for line in f:
            if not line.endswith(b'\n'):partial=True;break
            row=json.loads(line)
            if 'fields' in row:last=row
    return dict(status='LAST_JOURNAL_CHECKPOINT_ONLY_UNRECORDED_WORK_UNKNOWN',last_checkpoint=last,partial_tail=partial,
        completed_field_count_not_inferred_from_attempts=True,automatic_retry=False)
