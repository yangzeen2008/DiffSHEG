"""Versioned C32 calibration contract and dependency-injected task controller.

Imports no model or tensor library. Public real execution needs a separate,
single-use user-start binding; synthetic ports cannot enter that public path.
"""
import copy
import hashlib
import json
import math
from pathlib import Path

from utils.c010_es_owned_process import bounded_json,file_binding,require

ROOT=Path(__file__).resolve().parents[1]
DESIGN=ROOT/'logs/c010_c32_calibration_design_20261025/disabled_design_v1.json'
DEFAULT=ROOT/'logs/c010_c32_runtime_20261025/disabled_runtime_v2.json'
FILES=('utils/c010_c32_runtime_v2.py','utils/c010_c32_real_ports.py','utils/c010_c32_runtime.py',
       'assets/run_c010_c32_calibration_v2.py','assets/prepare_c010_c32_runtime_v2.py')


def read(path):
    path=Path(path);require(path.stat().st_size<=8<<20,'Bounded C32 JSON')
    return json.loads(path.read_text(encoding='utf-8'))


def digest(plan):
    return hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()


def load(path=None):
    selected=DEFAULT if path is None else Path(path)
    p=read(selected);design=read(DESIGN)
    require(p['schema']=='c010_C32_bounded_runtime_v2' and p['protocol_file']==str(selected.resolve()),'Explicit C32 runtime identity')
    require(p['design_binding']==file_binding(DESIGN),'Exact disabled design lineage')
    excluded={'schema','status','execution_enabled','execution_ready','training_authorized','executable_entrypoint','source_bindings'}
    require(all(p[k]==v for k,v in design.items() if k not in excluded),'Frozen C32 scientific/budget fields')
    inventory={b['path']:b for b in p['source_bindings']}
    require(all(inventory.get(b['path'])==b for b in design['source_bindings']),'Original sources preserved')
    require(all(str((ROOT/f).resolve()) in inventory for f in FILES),'C32 runtime source coverage')
    require(all(type(p[k]) is bool for k in ('execution_enabled','execution_ready','training_authorized')),'Typed C32 flags')
    lineage=design['prior_attempt_bindings'][0]
    require(p['parent_loader_lineage_binding']==lineage and file_binding(lineage['path'])==lineage
            and p['parent_loader_source_bindings']==read(lineage['path'])['source_bindings'],'Exact existing parent-loader lineage')
    return p


def sources(p):
    require(p==load(p['protocol_file']),'Exact C32 plan')
    for b in p['source_bindings']+p['parent_loader_source_bindings']:
        require(file_binding(b['path'])==b,'C32 bound source changed: '+b['path'])


def admit(p,authorization):
    require(p==load(p['protocol_file']),'Exact C32 runtime')
    require(p['execution_enabled'] is p['execution_ready'] is p['training_authorized'] is True,
            'C32 disabled before authorization, output, token, data or model access')
    require(type(authorization) is dict and authorization['bytes']<=65536
            and file_binding(authorization['path'])==authorization,'Separate bound C32 start required')
    a=read(authorization['path'])
    require(a['schema']=='c010_C32_single_start_v1' and a['source']=='direct_user_message'
            and a['intent']=='start_one_C32_calibration' and a['protocol_sha256']==digest(p)
            and type(a['user_instruction']) is str and bool(a['user_instruction'].strip()),'C32 user-start scope')
    require(a['updates']==32 and a['field_cap']==384 and a['head_VJPs']==32 and a['limits']==p['limits']
            and a['allow_retry'] is a['allow_extension'] is False,'Fixed C32 single-attempt bounds')
    return a


def claim(p,authorization):
    admit(p,authorization)
    path=Path(authorization['path'])
    bounded_json(path.with_name(path.name+'.used.json'),dict(schema='c010_C32_start_used_v1',
        protocol_sha256=digest(p),authorization=authorization,automatic_retry=False))


def prepare():
    base=read(DESIGN);old=read(base['prior_attempt_bindings'][0]['path'])
    p=copy.deepcopy(base)
    p.update(schema='c010_C32_bounded_runtime_v2',status='IMPLEMENTED_DISABLED_REAL_PATH_NOT_EXECUTED',
        protocol_file=str(DEFAULT),design_binding=file_binding(DESIGN),
        executable_entrypoint=str(ROOT/'assets/run_c010_c32_calibration_v2.py'),
        parent_loader_lineage_binding=base['prior_attempt_bindings'][0],
        parent_loader_source_bindings=old['source_bindings'])
    inventory={b['path']:b for b in p['source_bindings']}
    inventory.update({str((ROOT/f).resolve()):file_binding(ROOT/f) for f in FILES})
    p['source_bindings']=list(inventory.values())
    DEFAULT.parent.mkdir(exist_ok=True);bounded_json(DEFAULT,p);sources(load())
    return p


def drive(p,ports,check,event=lambda row:None):
    """Only the supplied ports can perform fields/AD/updates; no public fixture flag."""
    require(ports.origin in ('prospective_run','synthetic_fixture'),'Explicit C32 origin')
    state=dict(origin=ports.origin,fields=0,VJP_attempts=0,VJPs=0,updates=0,pending_update=None,
               monitors=[],updates_readouts=[],snapshots=[],completed_tasks=[],prefix_step8_verified=False)
    active=[None];within=[0];observations=[0];failure=None
    def tick():
        check();require(active[0] is not None and within[0]<active[0]['field_cap'] and state['fields']<384,'C32 exact field cap')
        within[0]+=1;state['fields']+=1
        event(dict(event='field',task=active[0]['index'],total=state['fields'],within_task=within[0]))
    def before_vjp():
        check();require(active[0]['kind']=='original_update' and within[0]==8 and state['VJP_attempts']==state['updates'],'One VJP after eight graphs')
        state['VJP_attempts']+=1
    def observed():
        require(active[0]['kind']=='original_monitor' and active[0]['step'] in (0,32),'Only fixed endpoint training observations')
        observations[0]+=1;require(observations[0]<=64,'C32 observation count')
    try:
        for task in p['tasks']:
            check();active[0]=task;within[0]=0
            event(dict(event='task_begin',task=task['index'],kind=task['kind'],step=task['step']))
            kind=task['kind']
            if kind=='initialize_fresh_C_and_empty_Adam':
                ports.begin(p,tick,observed,lambda:active[0],lambda:within[0]);snap=ports.snapshot(0)
                require(snap['head_sha256']==p['prefix_replay']['initial_head_content_sha256'],'Exact original initial head')
                state['snapshots'].append(snap)
            elif kind in ('original_update','original_monitor'):
                values,gradient=ports.graphs(task,before_vjp)
                require(within[0]==8 and set(values)==set(p['original_terms'])|{'final_loss'}
                        and all(type(v) in (int,float) and math.isfinite(v) for v in values.values()),'Complete finite original nine terms')
                if kind=='original_monitor':
                    state['monitors'].append(dict(step=task['step'],source_index=task['source_index'],values=values))
                else:
                    state['VJPs']+=1;require(state['VJPs']==state['VJP_attempts'] and task['step']==state['updates']+1,'Complete ordered VJP')
                    check();state['pending_update']=task['step']
                    def updated():
                        require(state['pending_update']==task['step'],'One actual step callback')
                        state['updates']+=1;state['pending_update']=None
                        event(dict(event='updated',step=state['updates']))
                    norm=ports.update(gradient,updated)
                    require(state['updates']==task['step'] and state['pending_update'] is None,'Actual optimizer completion receipt')
                    state['updates_readouts'].append(dict(step=task['step'],source_index=task['source_index'],values=values,preclip_gradient_L2=norm))
            elif kind=='save_head_and_Adam_no_fields':
                require(state['updates']==task['step'],'Snapshot only after actual update')
                snap=ports.snapshot(task['step']);state['snapshots'].append(snap)
                if task['step']==8:
                    require(snap['head_sha256']==p['prefix_replay']['step8_head_content_sha256'],'Step8 differs from archived C: STOP before step9')
                    state['prefix_step8_verified']=True
            else:raise ValueError('Unknown C32 task')
            require(within[0]==task['field_cap'],'No dummy/missing field calls')
            check()
            state['completed_tasks'].append(task['index']);event(dict(event='task_complete',task=task['index'],fields=state['fields'],updates=state['updates']))
        require((state['fields'],state['VJPs'],state['updates'],len(state['snapshots']),len(state['monitors']),observations[0])==
                (384,32,32,33,16,64) and state['prefix_step8_verified'],'Complete C32 fixed coverage')
        state['parent_states_unchanged']=ports.parents_unchanged()
        require(state['parent_states_unchanged'] is True,'Frozen parents changed')
        check()
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        state['failure']=failure;state['observation_count']=observations[0]
        ports.close(state)
    return state


def classify(p,worker):
    require(all(type(worker[k]) is int for k in ('fields','updates','VJPs','VJP_attempts'))
            and worker['failure'] is None and worker['fields']==384 and worker['updates']==worker['VJPs']==worker['VJP_attempts']==32
            and worker['pending_update'] is None and worker['prefix_step8_verified'] and worker['parent_states_unchanged'],'C32 completion before decision')
    if worker['origin']=='prospective_run':
        require(worker['peak_GPU_allocated_bytes']<=p['limits']['GPU_allocated_bytes']
                and worker['peak_GPU_reserved_bytes']<=p['limits']['GPU_reserved_bytes'],'Observed C32 GPU peaks')
    bank={(m['step'],m['source_index']):m['values']['final_loss'] for m in worker['monitors']}
    require(set(bank)=={(s,i) for s in (0,8,16,32) for i in range(4)}
            and len(worker['snapshots'])==33 and worker['observation_count']==64
            and worker['completed_tasks']==[t['index'] for t in p['tasks']],'C32 observation/monitor/task coverage')
    rows=[];m=p['control_monitor']
    for source in range(4):
        a=bank[0,source];b=bank[32,source];threshold=m['per_source_absolute_resolution']+m['per_source_relative_resolution']*a
        rows.append(dict(source_index=source,baseline=a,candidate=b,drop=a-b,resolution=threshold,passed=a-b>threshold))
    ok=all(r['passed'] for r in rows)
    decision=p['decision']['pass_status'] if ok else p['decision']['fail_status']
    return dict(status='SYNTHETIC_TEST_ONLY' if worker['origin']=='synthetic_fixture' else decision,
        origin=worker['origin'],calibration_decision=decision,checks=rows,
        control_optimized=ok,quality_evaluated=False,producer_authenticated=False,default_promotion=False,
        training_sufficiency_established=False,unique_FM_root_cause_established=False,automatic_extension=False,queued_actions=[])


def publication_fits(p,packet,used_bytes,log_bytes):
    size=len(json.dumps(packet,ensure_ascii=False,indent=2,allow_nan=False).encode("utf-8"))
    require(size<=8<<20 and used_bytes+size<=p["limits"]["output_bytes"]
            and log_bytes<=p["limits"]["log_bytes"],"C32 completion publication reservation")
    return size
