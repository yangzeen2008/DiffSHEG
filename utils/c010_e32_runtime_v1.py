"""Independent E32 schedule/accounting. No tensor/model imports at module load."""
from pathlib import Path
import hashlib
import json
import math
import time

from utils.c010_es_owned_process import bounded_json, file_binding, require

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT/'logs/c010_C32_E32_design_only_20261026/disabled_comparison_design_v1.json'
OLD = ROOT/'logs/c010_ce2_fixed_single_attempt_20261024T212119Z'
DEFAULT = ROOT/'logs/c010_E32_runtime_CPU_20261026/disabled_protocol_v1.json'
FLAGS = ('execution_enabled','execution_ready','training_authorized')
FILES = ('utils/c010_e32_runtime_v1.py','utils/c010_e32_real_ports_v1.py','assets/run_c010_E32_owned_v1.py')
# New proposal, not inherited permission or an estimate of completion time.
LIMITS = dict(owner_seconds=14400,worker_seconds=13800,watchdog_seconds=14100,
    CPU_scoring_seconds=120,worker_RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,
    GPU_reserved_bytes=8<<30,minimum_available_host_bytes=12<<30,
    minimum_free_GPU_bytes=9<<30,minimum_free_output_disk_bytes=2<<30,
    output_bytes=512<<20,log_bytes=64<<20)


def read(path):
    p=Path(path); require(p.stat().st_size <= 8<<20,'Bounded E32 metadata')
    return json.loads(p.read_text(encoding='utf8'))


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf8')).hexdigest()


def tasks():
    rows=[]
    def add(kind,step,source=-1,seeds=(),cap=0):
        rows.append(dict(index=len(rows),kind=kind,step=step,source_index=source,seeds=list(seeds),field_cap=cap))
    add('initialize',0)
    for step in range(1,33):
        add('endpoint_update',step,(step-1)%4,[261002000+step],4800)
        add('snapshot',step)
    for source in range(4):
        add('original_monitor',32,source,[261003000+100*source+i for i in range(8)],8)
        add('endpoint_monitor',32,source,[261004000+source],3200)
    return rows


def build(path=DEFAULT):
    d=read(DESIGN); old=read(OLD/'enabled_protocol_v1.json'); w=read(OLD/'actual_run/production_worker_v1.json')
    init=w['initializations']['E_complete_self_history_full_ES']
    require(init['adam_state_empty'] and init['trainable_parameters']==34392,'Original common empty-Adam E initialization')
    receipt=read(OLD/'actual_run/E_complete_self_history_full_ES_head_8_receipt_v1.json')
    inputs=[DESIGN,OLD/'enabled_protocol_v1.json',OLD/'actual_run/production_worker_v1.json',
        OLD/'actual_run/E_complete_self_history_full_ES_head_8_receipt_v1.json']
    inputs += [ROOT/f for f in FILES]
    inputs += [ROOT/f for f in ('utils/c010_c32_real_ports.py','utils/c010_conditional_endpoint_pair.py',
        'utils/c010_es_control_objective.py','utils/c010_es_owned_process.py','utils/c010_ce_live_outputs.py',
        'utils/c010_pinned_output_scan_v2.py')]
    return dict(schema='c010_E32_owned_learning_protocol_v1',protocol_file=str(Path(path).resolve()),
        status='IMPLEMENTED_DISABLED_REAL_E32_NOT_EXECUTED',execution_enabled=False,execution_ready=False,training_authorized=False,
        design_binding=file_binding(DESIGN),local_bindings=[file_binding(p) for p in inputs],
        inherited_source_bindings=old['source_bindings'],parent=old['parent'],optimizer=old['optimizer'],
        residual=old['residual'],original_terms=old['original_terms'],data=old['data'],
        original_candidate_binding=old['original_candidate_binding'],input_join_binding=old['input_join_binding'],
        parent_loader_source_bindings=old['source_bindings'],initial_head_sha256=init['head_sha256'],
        E8_binding=receipt['binding'],tasks=tasks(),field_cap=166432,VJPs=32,updates=32,snapshots=33,
        limits=LIMITS,limits_proposal_not_completion_prediction=True,quality_auto_start=False,
        quality_implemented=False,quality_evaluated=False,training_sufficiency_established=False,
        old_C32_reuse_conditional=True,automatic_retry=False,automatic_extension=False,queued_actions=[])


def load(path=DEFAULT):
    selected=Path(path).resolve(); p=read(selected); expected=build(selected)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),'Only explicit E32 flags may differ from bound protocol')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed E32 flags')
    return p


def sources(p):
    require(p==load(p['protocol_file']),'Exact E32 protocol')
    for b in p['local_bindings']+p['inherited_source_bindings']+[p['E8_binding']]:
        require(file_binding(b['path'])==b,'E32 source binding changed')


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'E32 disabled before scope,output,model or payload access')
    require(p==load(p['protocol_file']),'Exact E32 runtime')
    require(type(scope) is dict and scope['bytes']<=65536 and file_binding(scope['path'])==scope,'Bound separate single E32 start')
    a=read(scope['path'])
    require(a['schema']=='c010_E32_single_start_v1' and a['source']=='direct_user_message'
        and a['intent']=='one_E32_learning_only' and bool(a['user_instruction'])
        and a['protocol_sha256']==digest(p) and a['limits']==LIMITS
        and (a['fields'],a['VJPs'],a['updates'])==(166432,32,32)
        and a['allow_retry'] is a['allow_extension'] is False,'Exact independent learning-only scope')


class Ledger:
    def __init__(self,check,event):
        self.check,self.event=check,event
        self.fields=self.AD_attempts=self.AD_completed=self.updates=0
        self.active=None;self.within=0;self.completed=[];self.pending_AD=self.pending_update=None

    def begin(self,t):
        self.check();require(self.active is None and t==tasks()[len(self.completed)],'Exact E32 ordered task')
        self.active=t;self.within=0;self.event(dict(event='task_begin',task=t))

    def field(self):
        self.check();t=self.active
        require(t is not None and self.within<t['field_cap'] and self.fields<166432,'E32 per-task/global field cap')
        self.fields+=1;self.within+=1
        self.event(dict(event='field',task=t['index'],total=self.fields,within_task=self.within))

    def before_AD(self):
        t=self.active;self.check()
        require(t['kind']=='endpoint_update' and self.within==3200 and self.AD_attempts==self.AD_completed==self.updates==t['step']-1,'One E VJP after both complete draws')
        self.AD_attempts+=1;self.pending_AD=t['step'];self.event(dict(event='AD_begin',step=t['step']))

    def after_AD(self):
        t=self.active
        require(self.pending_AD==t['step'] and self.within==4800,'E candidate recomputation complete')
        self.AD_completed+=1;self.pending_AD=None;self.event(dict(event='AD_return',step=t['step']))
        self.check()

    def before_update(self):
        self.check();t=self.active
        require(self.pending_update is None and self.pending_AD is None and self.AD_completed==self.updates+1==t['step'] and self.within==4800,'Complete E gradient before step')
        self.pending_update=t['step'];self.event(dict(event='update_begin',step=t['step']))

    def updated(self):
        t=self.active
        require(self.pending_update==self.updates+1==t['step'],'Actual E optimizer return once')
        # Preserve returned work even if the deadline expires during step().
        self.updates+=1;self.pending_update=None;self.event(dict(event='update_return',step=self.updates))

    def finish(self):
        self.check();t=self.active
        require(self.within==t['field_cap'] and self.pending_AD is self.pending_update is None,'Complete E32 task')
        self.completed.append(t['index']);self.event(dict(event='task_complete',task=t['index'],fields=self.fields,updates=self.updates));self.active=None

    def accounting(self):
        return dict(fields=self.fields,AD_attempts=self.AD_attempts,AD_completed=self.AD_completed,updates=self.updates,
            pending_AD=self.pending_AD,pending_update=self.pending_update,
            possible_AD_completed_upper=self.AD_completed+int(self.pending_AD is not None),
            possible_updates_upper=self.updates+int(self.pending_update is not None),completed_tasks=list(self.completed))


def drive(p,ports,check,event=lambda row:None):
    require(ports.origin in ('prospective_learning','synthetic_fixture'),'Explicit new E32 origin')
    ledger=Ledger(check,event);state=dict(origin=ports.origin,snapshots=[],monitors=[],update_readouts=[],failure=None,prefix_E8_verified=False)
    try:
        for t in p['tasks']:
            ledger.begin(t);kind=t['kind']
            if kind=='initialize':
                ports.begin(ledger);s=ports.snapshot(0)
                require(s['step']==0 and s['Adam_empty'] is True and s['head_sha256']==p['initial_head_sha256'],'Original E zero head and empty Adam')
                state['snapshots'].append(s)
            elif kind=='snapshot':
                require(t['step']==ledger.updates,'Snapshot follows own returned optimizer update')
                s=ports.snapshot(t['step']);require(s['step']==t['step'] and s['Adam_empty'] is False,'Full head/Adam step')
                if t['step']==8:
                    require(ports.replay_E8(s) is True,'E8 mismatch: STOP before step9,do not change tolerance')
                    state['prefix_E8_verified']=True
                state['snapshots'].append(s);event(dict(event='snapshot_published',snapshot=s))
            else:
                if kind=='endpoint_update':
                    require(t['step']<=8 or state['prefix_E8_verified'],'No step9 before E8 replay')
                    values,gradient=ports.pair(t,ledger)
                    ledger.before_update();norm=ports.update(gradient,ledger.updated)
                    require(ledger.updates==t['step'] and math.isfinite(norm),'Actual E update and finite gradient norm')
                    state['update_readouts'].append(dict(step=t['step'],source_index=t['source_index'],values=values,preclip_gradient_L2=norm))
                elif kind=='endpoint_monitor':values,_=ports.pair(t,ledger)
                elif kind=='original_monitor':values,_=ports.original_monitor(t)
                else:raise ValueError('Unknown E32 task')
                require(all(type(v) in (int,float) and math.isfinite(v) for v in values.values()),'Finite saved monitor values')
                if kind.endswith('_monitor'):state['monitors'].append(dict(kind=kind,step=32,source_index=t['source_index'],values=values))
            ledger.finish()
        require((ledger.fields,ledger.AD_completed,ledger.updates,len(state['snapshots']),len(state['monitors']))==(166432,32,32,33,8),'Complete E32 endpoint coverage')
        require(state['prefix_E8_verified'] and ports.parents_unchanged(),'Replay and frozen parents preserved')
        state['status']='SYNTHETIC_TEST_ONLY' if ports.origin=='synthetic_fixture' else 'E32_LEARNING_COMPLETE_NOT_QUALITY'
    except BaseException as exc:
        state['failure']=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        state.update(ledger.accounting());state['actual_model_calls']=0 if ports.origin=='synthetic_fixture' else ledger.fields
        state['actual_updates']=0 if ports.origin=='synthetic_fixture' else ledger.updates
        ports.close(state)
    return state


def journal_accounting(path):
    """After termination: preserve intervals if native exit skipped Python close."""
    path=Path(path)
    if not path.exists():return dict(status='NO_JOURNAL_COUNTS_NOT_ESTABLISHED')
    require(path.stat().st_size<=LIMITS['log_bytes'],'Bounded E32 failure journal')
    fields=ad_begin=ad_return=step_begin=step_return=labels=0;tail=False
    with path.open('rb') as stream:
        for raw in stream:
            if not raw.endswith(b'\n'):
                tail=True;break
            e=json.loads(raw);kind=e['event']
            if kind=='field':
                require(type(e['total']) is int and e['total']==fields+1 and e['total']<=166432,'Journal entered field sequence');fields=e['total']
            elif kind=='AD_begin':
                require(e['step']==ad_begin+1 and ad_begin==ad_return,'One pending journal AD');ad_begin=e['step']
            elif kind=='AD_return':
                require(e['step']==ad_begin==ad_return+1,'Journal AD return');ad_return=e['step']
            elif kind=='update_begin':
                require(e['step']==step_begin+1==ad_return and step_begin==step_return,'One pending journal step');step_begin=e['step']
            elif kind=='update_return':
                require(e['step']==step_begin==step_return+1,'Journal optimizer return');step_return=e['step']
            elif kind=='ES_label_return':labels+=1
    return dict(status='JOURNAL_OBSERVED_RETURNS_WITH_UNCERTAINTY',field_entry_events=fields,
        completed_field_calls_after_native_failure='NOT_ESTABLISHED_FROM_PRE_FORWARD_EVENTS',
        AD_completed_lower=ad_return,AD_completed_upper=ad_begin,updates_lower=step_return,updates_upper=step_begin,
        ES_label_return_events=labels,truncated_final_line=tail,not_a_completion_receipt=True)
