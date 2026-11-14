"""JSON-only absolute-step continuation controller; disabled protocol default.

This core does not implement a process owner, GPU ports or training launcher.
"""
import copy
import math
from pathlib import Path
from utils import c010_x2_learning_contract_v1 as OLD
from utils.c010_es_owned_process import bounded_json,file_binding,require

ROOT=OLD.ROOT
DESIGN=ROOT/'logs/c010_W32_fixed_extension_design_20261025/disabled_design_v1.json'
DEFAULT=ROOT/'logs/c010_W32_extension_runtime_20261025/disabled_protocol_v1.json'
W='fresh_symmetric_whitened'
FLAGS=('execution_enabled','execution_ready','training_authorized','parameter_updates_permitted')
read=OLD.read;digest=OLD.digest;sources=OLD.sources


def build(path):
    d=read(DESIGN);base=OLD.load(ROOT/'logs/c010_x2_learning_real_20261025T095851Z/enabled_protocol_v1.json');OLD.sources(base)
    worker=read(Path(base['protocol_file']).parent/'actual_run/worker_result_v1.json')
    p=copy.deepcopy(base);p.update(schema='c010_W32_extension_protocol_v1',protocol_file=str(Path(path).resolve()),design_binding=file_binding(DESIGN),design=d,tasks=d['tasks'],limits=d['training_limits'],
        source_protocol_binding=file_binding(base['protocol_file']),source_endpoint=d['starting_endpoint'],source_lineage=worker['lineages'][W],
        restored_baseline_monitors=[r for r in worker['monitors'] if r['scheme']==W and r['step']==32],
        training_process_owner_implemented=False,real_training_ports_implemented=False,full_quality_runner_implemented=False,public_training_entrypoint=None,automatic_quality_start=False)
    for key in FLAGS:p[key]=False
    new=[file_binding(ROOT/x) for x in ('utils/c010_W32_extension_contract_v1.py','utils/c010_W32_Adam_restore_v1.py','utils/c010_W544_quality_identity_v1.py','assets/prepare_c010_W32_extension_runtime_v1.py')]
    p['source_bindings']=list({b['path']:b for b in base['source_bindings']+new+[file_binding(DESIGN)]}.values());return p


def load(path=DEFAULT):
    path=Path(path).resolve();p=read(path);d=read(DESIGN)
    require(p['schema']=='c010_W32_extension_protocol_v1' and p['protocol_file']==str(path) and p['design_binding']==file_binding(DESIGN),'Independent continuation protocol')
    old=OLD.load(p['source_protocol_binding']['path']);require(file_binding(old['protocol_file'])==p['source_protocol_binding'],'Exact actual x2 source')
    w=read(Path(old['protocol_file']).parent/'actual_run/worker_result_v1.json')
    require(p['design']==d and p['tasks']==d['tasks'] and p['limits']==d['training_limits'] and p['source_endpoint']==d['starting_endpoint'],'No changed dose, endpoint or resource budget')
    require(p['source_lineage']==w['lineages'][W] and p['source_endpoint']==next(r for r in w['snapshots'] if r['scheme']==W and r['step']==32),'Only own actual W32 checkpoint')
    require(p['restored_baseline_monitors']==[r for r in w['monitors'] if r['scheme']==W and r['step']==32],'Exact W32 replay baseline, not zero/C32')
    require(all(p[k]==old[k] for k in ('original_candidate_binding','parent','parent_loader_source_bindings','factory_handoff_binding')),'Original objective/data/parent/features unchanged')
    require(d['additional_updates']==512 and d['endpoint_absolute_step']==544 and d['learning_rate']==old['design']['optimizer']['LR_fixed_for_each_scheme'][W],'Continue actual rate and optimizer trajectory')
    require(all(type(p[k]) is bool for k in FLAGS) and p['automatic_quality_start'] is False and p['automatic_retry'] is p['automatic_extension'] is False,'No implicit quality, retries or extensions')
    sources(p);return p


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'Continuation disabled before data, model, restore or optimizer')
    require(p==load(p['protocol_file']),'Exact saved continuation protocol before any admission')
    require(type(scope) is dict and scope['bytes']<=65536 and file_binding(scope['path'])==scope,'Separate bound continuation scope')
    a=read(scope['path']);require(a['schema']=='c010_W32_extension_start_v1' and a['source']=='direct_user_message' and bool(a['user_instruction'])
        and a['intent']=='start_one_W32_plus512_original_objective_continuation' and a['protocol_sha256']==digest(p)
        and a['fields']==4224 and a['updates']==a['VJPs']==512 and a['initial_absolute_step']==32 and a['endpoint_absolute_step']==544
        and a['limits']==p['limits'] and a['allow_retry'] is a['allow_extension'] is False,'New absolute-step scope, never old U/W permission reuse')


def check_restore(p,r,origin):
    require(r['schema']=='c010_W32_Adam_restore_receipt_v1' and r['origin']==origin and r['scheme']==W and r['absolute_step']==32
        and r['source_binding']==p['source_endpoint']['binding'] and r['parameter_sha256']==p['source_endpoint']['new_parameter_sha256']
        and r['optimizer_state_exact'] is True and r['parameters_exact'] is True
        and all(type(r[k]) is int for k in ('absolute_step','fields_before_restore','updates_since_resume'))
        and r['fields_before_restore']==r['updates_since_resume']==0,'Complete own-parameter/moment restore before any field')


def snapshot_identity(row,absolute,origin):
    require(row['schema']=='c010_W32_extension_snapshot_row_v1' and row['origin']==origin and row['scheme']==W
        and type(row['absolute_step']) is int and type(row['relative_step']) is int and row['absolute_step']==absolute and row['relative_step']==absolute-32,'Explicit new snapshot identity, not old step32 relabeling')


def operation_checks(p,state):
    result=[]
    for source in range(4):
        a=next(r['values']['final_loss'] for r in state['monitors'] if r['absolute_step']==32 and r['source_index']==source)
        b=next(r['values']['final_loss'] for r in state['monitors'] if r['absolute_step']==544 and r['source_index']==source)
        require(all(type(x) in (float,int) and math.isfinite(x) and x>=0 for x in (a,b)),'Finite source loss')
        result.append(dict(source_index=source,restored_W32_baseline=a,final_W544=b,passed=a-b>1e-5+1e-4*a))
    return result


def classify(p,s):
    require(s['origin'] in ('synthetic_fixture','prospective_learning') and s['failure'] is None and s['pending_update'] is None and s['optimizer_step_outcome_unknown'] is False,'No runtime failure or uncertain update')
    require(all(type(s[k]) is int for k in ('initial_absolute_step','absolute_step','updates','VJPs','update_attempts','VJP_attempts','fields'))
        and s['initial_absolute_step']==32 and s['absolute_step']==544 and s['updates']==s['VJPs']==s['update_attempts']==s['VJP_attempts']==512
        and s['fields']==4224 and s['tasks']==p['tasks'] and len(s['snapshots'])==513,'Exact additional work, not historical64/736')
    check_restore(p,s['restore_receipt'],s['origin'])
    for absolute,row in enumerate(s['snapshots'],32):snapshot_identity(row,absolute,s['origin'])
    require(s['optimizer_instances']==1 and s['parents_verified_schemes']==[W],'Single continued W optimizer and frozen parents')
    expected=[{k:t[k] for k in ('absolute_step','relative_step','source_index')} for t in p['tasks'] if t['kind']=='monitor']
    require([{k:r[k] for k in expected[0]} for r in s['monitors']]==expected,'All16 monitor identities')
    for source in range(4):
        r=next(x for x in s['monitors'] if x['absolute_step']==32 and x['source_index']==source)
        require(r['values']==p['restored_baseline_monitors'][source]['values'],'Initial monitor exactly replays original W32')
    checks=operation_checks(p,s);require(s['operation_checks']==checks,'Recomputed restored-baseline operation gate')
    passed=all(x['passed'] for x in checks);require(s['terminal_kind']==('OPERATION_PASS_NOT_QUALITY' if passed else 'OPERATION_STOP'),'No operation STOP relabeling')
    return dict(status='SYNTHETIC_CONTROLLER_ONLY' if s['origin']=='synthetic_fixture' else 'COMPLETE_CONTINUATION_COUNTERS_NOT_OWNED_RUNTIME_ADMISSION',operation_passed=passed,quality_eligible=False,updates_since_resume=512,initial_absolute_step=32,absolute_step=544)


def drive(p,ports,check,*,scope=None):
    require(ports.origin in ('synthetic_fixture','prospective_learning'),'Explicit controller origin')
    if ports.origin=='prospective_learning':admit(p,scope);sources(p)
    else:require(not any(p[k] for k in FLAGS),'Synthetic controller only on disabled protocol')
    state=dict(origin=ports.origin,initial_absolute_step=32,absolute_step=32,fields=0,VJP_attempts=0,VJPs=0,update_attempts=0,updates=0,pending_update=None,
        restore_receipt=None,snapshots=[],monitors=[],tasks=[],failure=None,terminal_kind=None,operation_checks=[],quality_evaluated=False,queued_actions=[])
    active=[None];within=[0]
    def tick():
        check();require(active[0] is not None and within[0]<8 and state['fields']<4224,'Exact per-task and added field cap');within[0]+=1;state['fields']+=1
    def before_vjp():
        check();require(active[0]['kind']=='update' and within[0]==8 and state['VJP_attempts']==state['updates'],'One VJP after complete8 fields');state['VJP_attempts']+=1
    def committed():
        task=active[0];require(state['pending_update']==task['index'] and state['absolute_step']+1==task['absolute_step'],'Only exact next continuation commit')
        state['updates']+=1;state['absolute_step']=task['absolute_step'];state['pending_update']=None
    try:
        state['restore_receipt']=ports.initialize();check_restore(p,state['restore_receipt'],ports.origin)
        state['snapshots'].append(ports.snapshot(32));snapshot_identity(state['snapshots'][-1],32,ports.origin)
        for task in p['tasks']:
            check();require(task['index']==len(state['tasks']),'Exact fixed task order');active[0]=task;within[0]=0
            values,payload=ports.graphs(task,tick,before_vjp);require(within[0]==8,'Exactly8 logical fields')
            if task['kind']=='update':
                require(state['absolute_step']+1==task['absolute_step'] and task['relative_step']==state['updates']+1 and payload is not None and state['VJP_attempts']==state['VJPs']+1,'Absolute/relative gradient identity')
                state['VJPs']+=1;state['pending_update']=task['index'];state['update_attempts']+=1;ports.apply(task,payload,committed);require(state['pending_update'] is None,'Update return must be known')
                row=ports.snapshot(state['absolute_step']);snapshot_identity(row,state['absolute_step'],ports.origin);state['snapshots'].append(row)
            else:
                require(payload is None and state['absolute_step']==task['absolute_step'],'No monitor gradient or substituted step')
                if task['absolute_step']==32:require(values==p['restored_baseline_monitors'][task['source_index']]['values'],'Baseline drift stops before first update')
                state['monitors'].append(dict(absolute_step=task['absolute_step'],relative_step=task['relative_step'],source_index=task['source_index'],values=values))
            state['tasks'].append(copy.deepcopy(task));active[0]=None;check()
        state['operation_checks']=operation_checks(p,state);state['terminal_kind']='OPERATION_PASS_NOT_QUALITY' if all(x['passed'] for x in state['operation_checks']) else 'OPERATION_STOP'
    except BaseException as exc:
        state['terminal_kind']='RUNTIME_FAILURE';state['failure']=dict(type=type(exc).__name__,message=str(exc),task=active[0]);raise
    finally:ports.close(state)
    classify(p,state);return state
