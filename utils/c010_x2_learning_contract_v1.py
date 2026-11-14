"""Exact x2 design contract and finite controller; no framework or model imports."""
import copy
import math
from pathlib import Path
from utils import c010_split_learning_contract_v1 as OLD
from utils.c010_es_owned_process import file_binding,require

ROOT=OLD.ROOT
DESIGN=ROOT/'logs/c010_common_initial_effect_x2_design_20261025/disabled_learning_design_v1.json'
BASE=ROOT/'logs/c010_split_learning_runtime_v2_20261025/disabled_protocol_v2.json'
DEFAULT=ROOT/'logs/c010_x2_learning_runtime_20261025/disabled_protocol_v1.json'
SCHEMES=OLD.SCHEMES
FLAGS=('execution_enabled','execution_ready','training_authorized','parameter_updates_permitted')
read=OLD.read
digest=OLD.digest
sources=OLD.sources


def load(path=None):
    path=DEFAULT if path is None else Path(path).resolve();p=read(path);d=read(DESIGN);base=OLD.load(BASE)
    require(p['schema']=='c010_x2_learning_runtime_v1' and p['protocol_file']==str(path),'Explicit separate x2 learning protocol')
    require(p['design_binding']==file_binding(DESIGN) and p['base_runtime_binding']==file_binding(BASE),'Exact x2 design and repaired base')
    require(p['design']==d and p['tasks']==d['tasks'] and d['common_initial_effect_factor']==2,'No scientific dose/schedule replacement')
    limits=copy.deepcopy(d['training_limits']);limits['CPU_scoring_seconds']=limits.pop('CPU_readback_seconds')
    require(p['limits']==limits and p['quality_execution_implemented'] is p['automatic_quality_start'] is False
        and p['automatic_retry'] is p['automatic_extension'] is False,'Fixed bounds, no phase start or retry')
    require(all(p[k]==base[k] for k in ('original_candidate_binding','parent','parent_loader_source_bindings','factory_handoff_binding')),'Exact unchanged parent/data/geometry provenance')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed x2 execution flags')
    return p


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'X2 learning disabled before scope/token/data/model/optimizer')
    require(type(scope) is dict and scope['bytes']<=65536 and file_binding(scope['path'])==scope,'Separate unused x2 start scope')
    a=read(scope['path'])
    require(a['schema']=='c010_x2_learning_start_v1' and a['source']=='direct_user_message' and bool(a['user_instruction'])
        and a['intent']=='one_common_effect_x2_U_W32_pair_with_U_gate_stop' and a['protocol_sha256']==digest(p)
        and a['fields']==736 and a['VJPs']==a['updates']==64 and a['common_factor']==2
        and a['limits']==p['limits'] and a['allow_retry'] is a['allow_extension'] is False,'Exact new bounded dose; old scopes cannot be reused')


def operation_checks(worker,scheme):
    rows=[]
    for source in range(4):
        initial=[r for r in worker['monitors'] if r['scheme']=='shared_zero' and r['step']==0 and r['source_index']==source]
        final=[r for r in worker['monitors'] if r['scheme']==scheme and r['step']==32 and r['source_index']==source]
        require(len(initial)==len(final)==1,'Unique complete source monitors at the fixed32 boundary')
        a,b=initial[0]['values']['final_loss'],final[0]['values']['final_loss']
        require(type(a) in (int,float) and type(b) in (int,float) and math.isfinite(a) and math.isfinite(b) and a>=0 and b>=0,'Finite typed nonnegative original losses')
        rows.append(dict(scheme=scheme,source_index=source,baseline=a,final=b,passed=a-b>1e-5+1e-4*a))
    return rows


def classify(p,w):
    """Recompute terminal meaning, never trust a declared PASS or exit code alone."""
    require(w['origin'] in ('synthetic_fixture','prospective_learning') and w['failure'] is None
        and w['pending_update'] is None and w['optimizer_step_outcome_unknown'] is False,'No runtime failure, pending or unknown update')
    kind=w['terminal_kind'];require(kind in ('U_OPERATION_STOP','PAIR_OPERATION_STOP','PAIR_OPTIMIZATION_PASS'),'Explicit terminal operation outcome')
    partial=kind=='U_OPERATION_STOP';count=32 if partial else 64;field=384 if partial else 736;groups=SCHEMES[:1] if partial else SCHEMES
    for key,value in (('fields',field),('updates',count),('VJPs',count),('update_attempts',count),('VJP_attempts',count)):
        require(type(w[key]) is int and w[key]==value,'Exact terminal accounting '+key)
    require(all(type(w['scheme_updates'][s]) is int for s in SCHEMES) and w['scheme_updates']=={SCHEMES[0]:32,SCHEMES[1]:0 if partial else 32}
        and w['tasks']==p['tasks'][:48 if partial else 92],'Exact completed task prefix, no W task on U stop')
    require(type(w['optimizer_instances']) is int and w['optimizer_instances']==len(groups) and w['parents_verified_schemes']==list(groups),'Exact initialized and verified groups')
    expected_monitors=[{k:t[k] for k in ('scheme','step','source_index')} for t in p['tasks'][:48 if partial else 92] if t['kind']=='monitor']
    require([{k:r[k] for k in ('scheme','step','source_index')} for r in w['monitors']]==expected_monitors,'Every completed monitor identity and order is preserved')
    require(len(w['snapshots'])==(33 if partial else 66) and all(type(r['step']) is int for r in w['snapshots'])
        and all([r['step'] for r in w['snapshots'] if r['scheme']==s]==list(range(33)) for s in groups),'Complete own snapshot sequences')
    rows=[r for s in groups for r in operation_checks(w,s)]
    require(w['operation_checks']==rows,'Declared original operation checks agree with independent recomputation')
    upass=all(r['passed'] for r in rows[:4]);wpass=not partial and all(r['passed'] for r in rows[4:])
    require((kind=='U_OPERATION_STOP' and not upass) or (kind=='PAIR_OPERATION_STOP' and upass and not wpass)
        or (kind=='PAIR_OPTIMIZATION_PASS' and upass and wpass),'Boundary outcome cannot be relabelled')
    decision='BOTH_OPTIMIZATION_OPERATIONS_PASS_NOT_QUALITY' if kind=='PAIR_OPTIMIZATION_PASS' else 'OPTIMIZATION_INCONCLUSIVE_STOP'
    require(w['operation_decision']==decision and w['controlled_stop']==(None if kind=='PAIR_OPTIMIZATION_PASS' else dict(scheme=SCHEMES[0] if partial else SCHEMES[1],step=32,failed_sources=[r['source_index'] for r in rows[-4:] if not r['passed']])),'Exact controlled stop separate from runtime error')
    expected_boundaries=[]
    for i,s in enumerate(groups):
        own=rows[4*i:4*i+4]
        expected_boundaries.append(dict(scheme=s,fields=384 if i==0 else 736,updates=32 if i==0 else 64,tasks=48 if i==0 else 92,passed=all(r['passed'] for r in own)))
    require(w['operation_boundaries']==expected_boundaries,'U boundary is checked before W initialization')
    return dict(kind=kind,groups=groups,fields=field,updates=count,snapshots=33 if partial else 66,observation_sets=64 if partial else 96,
        quality_eligible=kind=='PAIR_OPTIMIZATION_PASS',operation_checks=rows)


def publication(p,w,reader):
    view=classify(p,w)
    require(w['origin']=='prospective_learning','Synthetic controller artifacts cannot publish real completion')
    expected='X2_U_OPERATION_STOP_ARTIFACT_READBACK_PASS_NOT_PAIR_OR_QUALITY' if view['kind']=='U_OPERATION_STOP' else 'NEW_V_ADAM_AND_PAIR_ARTIFACT_READBACK_PASS_NOT_QUALITY'
    require(reader['status']==expected and reader['snapshots']==view['snapshots'] and reader['observation_sets']==view['observation_sets']
        and reader['terminal_kind']==view['kind'],'Exact independent reader result for the actual terminal kind')
    if view['quality_eligible']:
        return 'completion_v1.json',dict(schema='c010_x2_learning_completion_v1',status='X2_FIXED_PAIR_COMPLETE_OPTIMIZATION_PASS_NOT_QUALITY',quality_eligible=True)
    return 'operation_stop_v1.json',dict(schema='c010_x2_learning_operation_stop_v1',status='X2_U_OPERATION_STOP_NOT_PAIR_OR_QUALITY' if view['kind']=='U_OPERATION_STOP' else 'X2_PAIR_OPERATION_STOP_NOT_QUALITY',quality_eligible=False)


def drive(p,ports,check):
    require(ports.origin in ('synthetic_fixture','prospective_learning'),'Explicit x2 controller origin')
    state=dict(origin=ports.origin,fields=0,VJP_attempts=0,VJPs=0,update_attempts=0,updates=0,pending_update=None,
        scheme_updates={s:0 for s in SCHEMES},snapshots=[],monitors=[],tasks=[],failure=None,terminal_kind=None,
        operation_checks=[],operation_boundaries=[],controlled_stop=None,quality_evaluated=False,queued_actions=[])
    active=[None];within=[0];scheme=None
    def tick():
        check();require(active[0] is not None and within[0]<8 and state['fields']<736,'Bounded x2 field call')
        within[0]+=1;state['fields']+=1
    def before_vjp():
        check();require(active[0]['kind']=='update' and within[0]==8 and state['VJP_attempts']==state['updates'],'One actual VJP per complete update graph set')
        state['VJP_attempts']+=1
    def committed():
        task=active[0];require(state['pending_update']==task['index'],'One matching completed x2 update')
        state['updates']+=1;state['scheme_updates'][task['scheme']]+=1;state['pending_update']=None
    try:
        for task in p['tasks']:
            check();require(task['index']==len(state['tasks']),'Exact x2 task order');active[0]=task;within[0]=0
            wanted=SCHEMES[0] if task['scheme']=='shared_zero' else task['scheme']
            if wanted!=scheme:
                require(wanted in SCHEMES and (scheme is None or state['scheme_updates'][scheme]==32),'Fixed U then W')
                if wanted==SCHEMES[1]:require(len(state['operation_boundaries'])==1 and state['operation_boundaries'][0]['passed'],'U gate before any W initialization')
                ports.initialize(wanted);scheme=wanted;state['snapshots'].append(ports.snapshot(0))
            values,gradient=ports.graphs(task,tick,before_vjp);require(within[0]==8,'Complete8-field task')
            if task['kind']=='update':
                require(state['VJP_attempts']==state['VJPs']+1 and gradient is not None,'Actual new gradient receipt')
                state['VJPs']+=1;state['pending_update']=task['index'];state['update_attempts']+=1
                require(state['scheme_updates'][wanted]==task['step']-1,'Own exact x2 step')
                ports.apply(task,gradient,committed);require(state['pending_update'] is None,'Missing actual optimizer return')
                state['snapshots'].append(ports.snapshot(task['step']))
            else:
                require(gradient is None,'No monitor AD');state['monitors'].append(dict(scheme=task['scheme'],step=task['step'],source_index=task['source_index'],values=values))
            check();state['tasks'].append(copy.deepcopy(task));active[0]=None
            if task['scheme'] in SCHEMES and task['kind']=='monitor' and task['step']==32:
                finals=[r for r in state['monitors'] if r['scheme']==wanted and r['step']==32]
                if len(finals)==4:
                    rows=operation_checks(state,wanted);passed=all(r['passed'] for r in rows)
                    state['operation_checks'].extend(rows);state['operation_boundaries'].append(dict(scheme=wanted,fields=state['fields'],updates=state['updates'],tasks=len(state['tasks']),passed=passed))
                    if not passed:
                        state['terminal_kind']='U_OPERATION_STOP' if wanted==SCHEMES[0] else 'PAIR_OPERATION_STOP'
                        state['controlled_stop']=dict(scheme=wanted,step=32,failed_sources=[r['source_index'] for r in rows if not r['passed']])
                        state['operation_decision']='OPTIMIZATION_INCONCLUSIVE_STOP';return state
        require(state['fields']==736 and state['updates']==state['VJPs']==64 and all(n==32 for n in state['scheme_updates'].values()),'Complete fixed x2 pair counts')
        state['terminal_kind']='PAIR_OPTIMIZATION_PASS';state['operation_decision']='BOTH_OPTIMIZATION_OPERATIONS_PASS_NOT_QUALITY'
    except BaseException as exc:
        state['terminal_kind']='RUNTIME_FAILURE';state['failure']=dict(type=type(exc).__name__,message=str(exc),task=active[0]);raise
    finally:ports.close(state)
    return state
