"""Framework-free controller for the disabled fixed U/W32-step design."""
import copy
import hashlib
import json
from pathlib import Path
from utils.c010_es_owned_process import file_binding,require,bounded_json

ROOT=Path(__file__).resolve().parents[1]
DESIGN=ROOT/'logs/c010_whitened_finite_design_20261025/disabled_learning_design_v1.json'
DEFAULT=ROOT/'logs/c010_split_learning_runtime_20261025/disabled_protocol_v1.json'
SCHEMES=('fresh_unwhitened','fresh_symmetric_whitened')


def read(path):return json.loads(Path(path).read_text('utf-8'))
def digest(p):return hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def load(path=None):
    path=DEFAULT if path is None else Path(path).resolve();p=read(path);d=read(DESIGN)
    require(p['schema']=='c010_split_learning_runtime_v1' and p['protocol_file']==str(path),'Explicit new learning protocol')
    require(p['design_binding']==file_binding(DESIGN),'Exact fixed design binding')
    require(p['design']==d and p['tasks']==d['tasks'],'No scientific/budget changes')
    limits=copy.deepcopy(d['training_limits']);limits['CPU_scoring_seconds']=limits.pop('CPU_readback_seconds')
    require(p['limits']==limits and p['quality_execution_implemented'] is p['automatic_quality_start'] is False,'Fixed resource caps, quality is a separate scope')
    gpu=read(ROOT/'logs/c010_whitened_zero_runtime_v2_20261025/fixed_GPU_result_handoff_v1.json')
    old=read(next(b['path'] for b in gpu['bindings'] if Path(b['path']).name=='enabled_protocol_v1.json'))
    require(all(p[k]==old[k] for k in ('original_candidate_binding','parent','parent_loader_source_bindings','factory_handoff_binding')),'Exact actual GPU/data/base lineage')
    require(all(type(p[k]) is bool for k in ('execution_enabled','execution_ready','training_authorized','parameter_updates_permitted')),'Typed disabled flags')
    return p


def sources(p):
    for b in p['source_bindings']:require(file_binding(b['path'])==b,'Bound new learning source/input changed: '+b['path'])


def admit(p,scope):
    require(all(p[k] is True for k in ('execution_enabled','execution_ready','training_authorized','parameter_updates_permitted')),'Learning disabled before scope/token/data/model/optimizer')
    require(type(scope) is dict and scope['bytes']<=65536 and file_binding(scope['path'])==scope,'New separate single-start scope')
    a=read(scope['path'])
    require(a['schema']=='c010_split_learning_start_v1' and a['source']=='direct_user_message'
        and a['intent']=='start_one_fixed_U_W32_learning_pair' and a['protocol_sha256']==digest(p)
        and bool(a['user_instruction']) and a['fields']==736 and a['VJPs']==a['updates']==64
        and a['limits']==p['limits'] and a['allow_retry'] is a['allow_extension'] is False,'Exact new learning scope; no inherited zero-update scope')


def drive(p,ports,check):
    require(ports.origin in ('synthetic_fixture','prospective_learning'),'Explicit driver origin')
    state=dict(origin=ports.origin,fields=0,VJP_attempts=0,VJPs=0,update_attempts=0,updates=0,pending_update=None,
        scheme_updates={s:0 for s in SCHEMES},snapshots=[],monitors=[],tasks=[],failure=None,quality_evaluated=False,queued_actions=[])
    active=[None];within=[0];scheme=None
    def tick():
        check();require(active[0] is not None and within[0]<8 and state['fields']<736,'Exact per-task and whole field budget')
        within[0]+=1;state['fields']+=1
    def before_vjp():
        check();require(active[0]['kind']=='update' and within[0]==8 and state['VJP_attempts']==state['updates'],'One VJP per complete update graph set')
        state['VJP_attempts']+=1
    def committed():
        t=active[0];require(state['pending_update']==t['index'],'One matching optimizer completion')
        state['updates']+=1;state['scheme_updates'][t['scheme']]+=1;state['pending_update']=None
    try:
        for task in p['tasks']:
            check();require(task['index']==len(state['tasks']),'Exact task order')
            active[0]=task;within[0]=0;wanted=SCHEMES[0] if task['scheme']=='shared_zero' else task['scheme']
            if wanted!=scheme:
                require(wanted in SCHEMES and (scheme is None or state['scheme_updates'][scheme]==32),'Fixed U then W sequence')
                ports.initialize(wanted);scheme=wanted;state['snapshots'].append(ports.snapshot(0))
            values,gradient=ports.graphs(task,tick,before_vjp)
            require(within[0]==8,'Complete8-field graph set')
            if task['kind']=='update':
                require(state['VJP_attempts']==state['VJPs']+1 and gradient is not None,'Actual gradient receipt')
                state['VJPs']+=1;state['pending_update']=task['index'];state['update_attempts']+=1
                require(state['scheme_updates'][wanted]==task['step']-1,'Exact own optimizer step')
                ports.apply(task,gradient,committed)
                require(state['pending_update'] is None,'Missing actual optimizer completion')
                state['snapshots'].append(ports.snapshot(task['step']))
            else:
                require(gradient is None,'Monitor must not request AD')
                state['monitors'].append(dict(scheme=task['scheme'],step=task['step'],source_index=task['source_index'],values=values))
            check();state['tasks'].append(copy.deepcopy(task));active[0]=None
        require(state['fields']==736 and state['VJPs']==state['updates']==64 and all(n==32 for n in state['scheme_updates'].values()),'Complete fixed pair counts')
        checks=[]
        for s in SCHEMES:
            for source in range(4):
                baseline=next(r['values']['final_loss'] for r in state['monitors'] if r['scheme']=='shared_zero' and r['source_index']==source)
                final=next(r['values']['final_loss'] for r in state['monitors'] if r['scheme']==s and r['step']==32 and r['source_index']==source)
                checks.append(dict(scheme=s,source_index=source,baseline=baseline,final=final,passed=baseline-final>1e-5+1e-4*baseline))
        state['operation_checks']=checks
        state['operation_decision']='BOTH_OPTIMIZATION_OPERATIONS_PASS_NOT_QUALITY' if all(c['passed'] for c in checks) else 'OPTIMIZATION_INCONCLUSIVE_STOP'
    except BaseException as exc:
        state['failure']=dict(type=type(exc).__name__,message=str(exc),task=active[0]);raise
    finally:ports.close(state)
    return state
