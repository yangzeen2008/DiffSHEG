"""C(original full objective) vs E(complete endpoint ES) preparation driver.

Equal8 updates and source-window slots, explicitly unequal actual field cost.
No launcher or enabled protocol. Supplied backend code is not executed by the
integer rehearsal. Original data and endpoint label callbacks have distinct roles.
"""
from dataclasses import dataclass,asdict
import copy
import math
import time

C='C_original_full_nine_term'
E='E_complete_self_history_full_ES'
RECIPES=(C,E)


def require(ok,message):
    if not ok:raise ValueError(message)


@dataclass(frozen=True)
class Task:
    index:int
    phase:str
    recipe:str
    kind:str
    step:int
    source_index:int=-1
    seeds:tuple=()
    field_cap:int=0


def original_seeds(base,slot):
    return tuple(base+slot*100+i for i in range(8))


def tasks(preparation):
    rows=[]
    def add(phase,recipe,kind,step,source=-1,seeds=(),cap=0):
        rows.append(Task(len(rows),phase,recipe,kind,step,source,tuple(seeds),cap))
    def monitor(phase,recipe,step):
        for source in range(4):
            add(phase,recipe,'original_monitor',step,source,original_seeds(261003000,source),8)
            add(phase,recipe,'endpoint_monitor',step,source,(261004000+source,),3200)
    add('shared',C,'reset',0);monitor('shared','shared',0)
    for recipe in RECIPES:
        phase=recipe+'/training'
        if recipe==E:add(phase,recipe,'reset',0)
        for step in range(1,9):
            source=(step-1)%4
            add(phase,recipe,'original_update' if recipe==C else 'endpoint_update',step,source,
                original_seeds(261001000,step) if recipe==C else (261002000+step,),8 if recipe==C else 4800)
            if step in (4,8):
                add(phase,recipe,'snapshot',step);monitor(phase,recipe,step)
    for recipe in RECIPES:
        phase=recipe+'/development';add(phase,recipe,'restore_endpoint',8)
        for source,row in enumerate(preparation['data']['development']):
            for seed in row['noise_seeds']:add(phase,recipe,'development',8,source,(seed,),1600)
    require(sum(x.field_cap for x in rows)==153824,'Original/endpoint field ledger mismatch')
    return tuple(rows)


class Ledger:
    """No inherited old4800-only update assumption or per-recipe budget reset."""
    def __init__(self,preparation,*,deadline,phase_seconds,clock=time.monotonic,cancelled=lambda:False,
                 resource_check=lambda:None,event=lambda row:None):
        require(type(deadline) in (int,float) and math.isfinite(deadline),'Explicit total owner deadline')
        require(set(phase_seconds)=={t.phase for t in tasks(preparation)}
                and all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in phase_seconds.values()),
                'Explicit per-phase limits; no old-permit fallback')
        self.plan,self.deadline,self.phase_caps=preparation,deadline,dict(phase_seconds)
        self.clock,self.cancelled,self.resource_check,self.event=clock,cancelled,resource_check,event
        self.total=0;self.active=None;self.active_calls=0;self.completed=[]
        self.updates=dict.fromkeys(RECIPES,0);self.phase_started={};self.phase_calls={}
        self.update_attempts=dict.fromkeys(RECIPES,0);self.pending_update=None
    def check(self):
        require(self.clock()<self.deadline and not self.cancelled(),'Absolute C/E deadline or cancellation')
        if self.active:
            require(self.clock()-self.phase_started[self.active.phase]<self.phase_caps[self.active.phase],
                    'C/E accumulated phase deadline')
        self.resource_check()
    def begin(self,task):
        require(self.active is None and task.index==len(self.completed)
                and task==tasks(self.plan)[len(self.completed)],'Exact C/E task sequence')
        self.active,self.active_calls=task,0;self.phase_started.setdefault(task.phase,self.clock());self.check()
    def field(self):
        self.check();t=self.active
        require(t is not None and self.active_calls<t.field_cap and self.total<153824,'No field outside per-task/whole C/E budget')
        self.active_calls+=1;self.total+=1;self.phase_calls[t.phase]=self.phase_calls.get(t.phase,0)+1
        self.event(dict(event='field',task=t.index,total=self.total,within_task=self.active_calls))
    def before_update(self):
        self.check();t=self.active
        require(t is not None and (t.recipe,t.kind,t.field_cap) in
                ((C,'original_update',8),(E,'endpoint_update',4800)), 'Only recipe-appropriate updates')
        require(self.active_calls==t.field_cap and self.updates[t.recipe]==t.step-1
                and sum(self.updates.values())<16,'Complete own graph(s), exact step before update')
        require(self.pending_update is None,'One update attempt per macro task')
        self.pending_update=(t.index,t.recipe,t.step);self.update_attempts[t.recipe]+=1
    def updated(self):
        t=self.active
        require(t is not None and self.pending_update==(t.index,t.recipe,t.step)
                and self.updates[t.recipe]==t.step-1,'Actual step receipt matches its preflight')
        # A successful optimizer.step is recorded even if time expires during
        # that call. The following finish/check can reject the whole attempt.
        self.updates[t.recipe]+=1;self.pending_update=None
    def finish(self):
        self.check();t=self.active
        require(t is not None and self.active_calls==t.field_cap and self.pending_update is None,'Incomplete C/E task')
        if t.kind.endswith('_update'):require(self.updates[t.recipe]==t.step,'Update receipt missing')
        row=dict(**asdict(t),actual_fields=self.active_calls,completed_elapsed=self.clock())
        self.completed.append(row);self.event(dict(event='task_complete',**row));self.active=None


def drive_preparation(*args,**kwargs):
    # No convenience flag enables a partially prepared scientific design.
    raise ValueError('Preparation-only C/E driver: no frozen enabled runtime/admission; training remains disabled')


def _drive(preparation,backend,ledger):
    failure=None
    try:
        for task in tasks(preparation):
            ledger.begin(task);backend.perform(task,ledger);ledger.finish()
        require(ledger.total==153824 and ledger.updates==dict.fromkeys(RECIPES,8),'C/E pair incomplete')
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc),failed_task=None if ledger.active is None else asdict(ledger.active))
        raise
    finally:backend.close(failure)


def endpoint_label_callback(inputs,row,task,ledger):
    """Local ES pair read order, not a claim that C's labels never existed in RAM."""
    require(task.kind in ('endpoint_update','endpoint_monitor'),'Original-control labels have a separate role')
    identity={k:row[k] for k in ('clip','source_speaker_id','window_indices')};identity['seed']=row['noise_seed']
    consumed=False
    def load():
        nonlocal consumed
        require(not consumed and ledger.active is task and ledger.active_calls==3200,
                'ES label callback once, after both complete generation returns')
        consumed=True
        return inputs._label(row,identity)
    return load


class SuppliedBackend:
    """New macro-update connection, not the old separation-ablation backend.

    original_sources: the four readonly joined training objects.
    endpoint_inputs: condition-only export loader plus separate lazy label role.
    capture callback must use a NEW C/E namespace; old A/B capture/evaluator
    is intentionally not invoked or relabeled by this component.
    """
    def __init__(self,preparation,executor,original_sources,endpoint_inputs,*,deadline,cancelled,
                 snapshot,readout,capture,close_owned):
        import torch
        from utils.c010_arm_dual_executor import ArmDualTrajectoryExecutor,ArmVelocityResidual
        require(isinstance(executor,ArmDualTrajectoryExecutor) and len(original_sources)==4,'Original executor and joined sources')
        require(callable(close_owned),'Explicit cleanup callback')
        self.p,self.e,self.sources,self.inputs=preparation,executor,tuple(original_sources),endpoint_inputs
        self.deadline,self.cancelled=deadline,cancelled
        self.snapshot,self.readout,self.capture,self.close_owned=snapshot,readout,capture,close_owned
        params=tuple(executor.residual.parameters())
        require(sum(p.numel() for p in params)==34392 and all(p.grad is None for p in params),'Clean same34392 head')
        expected=ArmVelocityResidual(executor.residual.layers[0].in_features,seed=241024).state_dict()
        require(all(torch.equal(v.detach().cpu(),expected[k]) for k,v in executor.residual.state_dict().items()),'Exact shared initial head')
        self.initial=copy.deepcopy(executor.residual.state_dict())
        self.saved={};self.optimizer=None;self.optimizer_instances=[];self.recipe=None;self.hooks=[];self.ledger=None
    def perform(self,t,ledger):
        import torch
        from utils.c010_original_objective_control import OriginalArmField,build_control_graph,control_head_gradients
        from utils.c010_conditional_endpoint_pair import generate_conditional_endpoint_pair
        from utils.c010_es_control_objective import selected_head_gradients
        e=self.e;head=e.residual;params=tuple(head.parameters())
        if self.ledger is None:
            self.ledger=ledger
            for model in (e.reference,e.candidate):self.hooks.append(model.register_forward_pre_hook(lambda module,args:ledger.field()))
        require(self.ledger is ledger,'One C/E global ledger')
        if t.kind=='reset':
            require(t.recipe in RECIPES and t.recipe not in self.saved,'Fresh C/E initialization only')
            e._unchanged_parents();head.load_state_dict(self.initial,strict=True)
            for p in params:p.grad=None
            o=self.p['optimizer']
            self.optimizer=torch.optim.Adam(params,lr=o['learning_rate'],betas=tuple(o['betas']),eps=o['eps'],
                weight_decay=o['weight_decay'],foreach=o['foreach'])
            require(not self.optimizer.state,'No carried Adam moments')
            self.optimizer_instances.append(self.optimizer);self.recipe=t.recipe
            self.saved[t.recipe]={0:copy.deepcopy(head.state_dict())}
            self.snapshot(t.recipe,0,self.saved[t.recipe][0],'new_empty_Adam_same_initial_head');return
        if t.kind=='snapshot':
            require(self.recipe==t.recipe,'Own head snapshot')
            state=copy.deepcopy(head.state_dict());self.saved[t.recipe][t.step]=state
            self.snapshot(t.recipe,t.step,state,'diagnostic_only' if t.step==4 else 'fixed_endpoint');return
        if t.kind=='restore_endpoint':
            require(8 in self.saved[t.recipe],'Fixed own8 endpoint')
            head.load_state_dict(self.saved[t.recipe][8],strict=True);self.recipe=t.recipe;return
        if t.kind=='development':
            require(self.recipe==t.recipe and t.step==8,'Own fixed deployment endpoint')
            self.capture(e,t,ledger);return
        require(t.recipe in ('shared',self.recipe),'C/E live head mismatch')
        row=self.p['data']['train'][t.source_index];gradient=None
        if t.kind.startswith('original_'):
            source=self.sources[t.source_index]
            require(source.row==row and source.receipt['endpoint_commits_exact_equal'],'Exact verified source join')
            field=OriginalArmField(e,origin='prospective_control');graphs=[]
            try:
                for slot,seed in enumerate(t.seeds):
                    feature,motion,semantic,statistics=source.original_arguments(slot//2,device=e.device)
                    graphs.append(build_control_graph(field,feature,motion,semantic,statistics,seed=seed,
                        deadline=self.deadline,cancelled=self.cancelled))
                require(len(graphs)==8,'Four windows times two original draws')
                values={name:sum(g.logs[name] for g in graphs)/8 for name in graphs[0].logs}
                if t.kind=='original_update':gradient=control_head_gradients(tuple(graphs))
                receipt=dict(origin='prospective_control',graphs=8,field_calls=field.calls,
                    objective='unchanged_full_original_nine_terms',no_parent_recompute_requested=True)
            finally:
                graphs.clear()
                # The loop local must not retain the last original graph.
                if 'g' in locals():del g
        else:
            require(t.kind in ('endpoint_update','endpoint_monitor'),'Known C/E pair task')
            features,identity=self.inputs.conditions(row,device=e.device)
            source_identity={k:identity[k] for k in ('clip','source_speaker_id','window_indices')}
            pair=None
            try:
                pair=generate_conditional_endpoint_pair(e,features,source_identity=source_identity,pair_seed=t.seeds[0],
                    load_labels=endpoint_label_callback(self.inputs,row,t,ledger),deadline_monotonic=self.deadline,cancelled=self.cancelled)
                values={name:float(getattr(pair.terms,attr).detach()) for name,attr in
                        (('attraction','attraction'),('repulsion','repulsion'),('full_ES','score'))}
                if t.step==0:require(all(torch.equal(x['candidate_committed'],x['reference_committed']) for x in pair.rollouts),'Shared zero-head own-reference equality')
                receipt=dict(pair.receipt)
                if t.kind=='endpoint_update':gradient=selected_head_gradients(pair,'B_full_ES')
            finally:pair=None
        if t.kind.endswith('_monitor'):
            self.readout(t,values,receipt);return
        require(gradient is not None,'Selected macro-gradient required')
        ledger.before_update();self.optimizer.zero_grad(set_to_none=True)
        try:
            require(len(gradient['gradients'])==len(params),'Complete same-head gradient tuple')
            for p,g in zip(params,gradient['gradients']):
                require(p.shape==g.shape and torch.isfinite(g).all(),'Complete finite macro gradient');p.grad=g
            torch.nn.utils.clip_grad_norm_(params,self.p['optimizer']['max_grad_norm'],error_if_nonfinite=True)
            ledger.check();self.optimizer.step();ledger.updated()
            require(all(torch.isfinite(p).all() for p in params),'Finite updated C/E head')
        finally:self.optimizer.zero_grad(set_to_none=True)
        e._unchanged_parents()
        self.readout(t,dict(values,gradient_L2=gradient['gradient_L2']),receipt)
    def close(self,failure):
        try:
            for h in self.hooks:h.remove()
            self.hooks.clear()
            if self.optimizer is not None:self.optimizer.zero_grad(set_to_none=True)
            self.optimizer=None;self.optimizer_instances.clear();self.saved.clear();self.initial.clear()
        finally:self.close_owned(failure)


def rehearse(preparation,*,fail_at=None):
    """Integer events only; simulated field/update counts never real receipts."""
    class Recording:
        def __init__(self):self.closed=False;self.failure=None
        def perform(self,t,l):
            if t.index==fail_at:raise ValueError('Injected C/E schedule interruption')
            for _ in range(t.field_cap):l.field()
            if t.kind.endswith('_update'):l.before_update();l.updated()
        def close(self,failure):self.closed=True;self.failure=failure
    rows=tasks(preparation);b=Recording()
    l=Ledger(preparation,deadline=1.,phase_seconds={t.phase:1. for t in rows},clock=lambda:0.)
    try:_drive(preparation,b,l)
    except ValueError:pass
    return dict(origin='synthetic_schedule_fixture',simulated_fields=l.total,simulated_updates=l.updates,
        simulated_update_attempts=l.update_attempts,completed=l.completed,cleanup_callback_called=b.closed,failure=b.failure,
        actual_model_calls=0,actual_optimizer_updates=0,actual_quality_evaluated=False)
