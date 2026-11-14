"""New full-profile cadence/epoch/deadline fixtures, without numerical work.

No PairSchedule draws, arrays, gradients, BN simulation, Torch or processes.
The synthetic counter/API cadence is not actual training or repeated math QA.
"""
import copy
import json
import os
from pathlib import Path
import sys
import types

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from assets.c010_antithetic_full_training_services_v1 import (
    FullTrainingLease,FullTrainingIO,FullTrainingAPIs,FixedTrainingBudget,PER_ARM,FULL_LIMITS)
from assets.c010_antithetic_full_training_port_v1 import ScopedTrainingRuntime
from assets.c010_antithetic_learning_backend_v1 import Counters,Limits
from assets.c010_antithetic_probe_services_v1 import canonical_sha
from utils.c010_antithetic_learning_cpu_v1 import BatchPlan


def rejected(fn):
    try:fn()
    except Exception:return
    raise AssertionError('Expected rejection')


def lease_fixture(root,clock):
    owner,worker=dict(pid=11,create_time=1.),dict(pid=22,create_time=2.)
    c=dict(schema='c010_full_pair_train_scope_v1',stage='TRAIN_I',nonce='CPU_SCOPE_ONLY',
        root=str(root),owner=owner,owner_started=0.,stage_started=1000.,deadline=3700.,
        formal_start_authorized=True,training_authorized=True,full_pair_training_only=True,
        generation_authorized=False,scoring_authorized=False,per_arm=PER_ARM,
        epochs=[10,11,12,13,14],limits=FULL_LIMITS)
    g=dict(schema='c010_full_pair_train_grant_v1',stage='TRAIN_I',nonce=c['nonce'],root=c['root'],
        owner=owner,worker=worker,scope='ONE_FIXED_FIVE_EPOCH_TRAIN_ARM',contract_sha256=canonical_sha(c))
    identity=lambda:dict(current=worker,ancestors=[owner])
    return FullTrainingLease(g,c,identity=identity,clock=clock),g,c,identity


def facade(root,*,fail_step=None):
    calls=dict(grad=0,clip=0,step=0,save=0)
    class Tensor:
        def backward(self):raise AssertionError('No backward')
    class Optimizer:
        def __init__(self):pass
        def step(self):raise AssertionError('No generic step')
    class Adam(Optimizer):
        def step(self):
            calls['step']+=1
            if calls['step']==fail_step:raise RuntimeError('CPU simulated partial later update')
    def grad(*args,**kwargs):calls['grad']+=1;return None
    def save(*args,**kwargs):calls['save']+=1
    t=types.SimpleNamespace(Tensor=Tensor,optim=types.SimpleNamespace(Optimizer=Optimizer,Adam=Adam),
        autograd=types.SimpleNamespace(grad=grad,backward=lambda:None),save=save)
    guard=FullTrainingAPIs(t,fixture_only=True).install()
    encoder=object();optimizer=Adam()
    def clip(networks):assert networks==[encoder];calls['clip']+=1
    class Core:
        synthetic_only=True
        def __init__(self):
            self.trainer=types.SimpleNamespace(encoder=encoder,opt_encoder=optimizer)
            self.original_clip=clip
        def attach_counter(self,c):self.counter=c
        def paired_microbatch(self,draw,div,budget):
            for branch in (0,1):
                self.counter.begin_branch(branch);self.counter.root();self.counter.vjp_start()
                t.autograd.grad();self.counter.vjp_end();self.counter.end_branch()
            self.counter.commit_pair()
        def optimizer_boundary(self,budget):
            self.counter.clip_start();self.original_clip([self.trainer.encoder])
            self.counter.step_start();self.trainer.opt_encoder.step();self.counter.step_end()
        def checkpoint(self,arm,epoch,schedule,output):
            t.save({})
            return dict(path=str(root/arm/('e%03d.tar'%epoch)),synthetic_marker=True)
    sealed=[]
    services=types.SimpleNamespace(guard=guard,lease=types.SimpleNamespace(check=lambda _:None),
        io=types.SimpleNamespace(seal=lambda path:sealed.append(path)))
    core=Core();scoped=ScopedTrainingRuntime(core,services)
    scoped.attach_counter(Counters(BatchPlan(),synthetic=True))
    return t,guard,scoped,core,calls,sealed,clip


def pair(scoped,epoch,index):
    scoped.counter.begin_pair(epoch,index)
    scoped.paired_microbatch(types.SimpleNamespace(key=(epoch,index)),None,None)
    if scoped.counter.boundary:scoped.optimizer_boundary(None)


def main():
    out=ROOT/'logs/c010_antithetic_full_training_scope_CPU_20261107_v1'
    out.mkdir(exist_ok=False);checks=[]
    now=[1500.];lease,g,c,identity=lease_fixture(out,lambda:now[0])
    lease.check('LEARNING_SCOPE')
    for schema in ('c010_zero_update_probe_grant_v1','c010_minimum_update_grant_v1'):
        old=copy.deepcopy(g);old['schema']=schema
        rejected(lambda old=old:FullTrainingLease(old,c,identity=identity))
    for field,value in (('formal_start_authorized',False),('per_arm',dict(PER_ARM,updates=756))):
        bad=copy.deepcopy(c);bad[field]=value;bg=copy.deepcopy(g);bg['contract_sha256']=canonical_sha(bad)
        rejected(lambda:FullTrainingLease(bg,bad,identity=identity,clock=lambda:1500.).check('LEARNING_SCOPE'))
    checks.append('distinct_full_schema_formal_start_and_exact_fixed_quota')
    policy=FullTrainingIO(lease,fixture_only=True)
    for epoch in range(10,15):
        for suffix in ('','.partial'):
            policy.authorize_open(os.fsencode(out/'evidence/learning/I'/('e%03d.tar'%epoch+suffix)),'xb',os.O_WRONLY|os.O_CREAT)
    for path in ('I/e009.tar','I/e015.tar','AT/e010.tar','I/extra.npy'):
        rejected(lambda path=path:policy.authorize_open(out/'evidence/learning'/path,'wb',os.O_WRONLY|os.O_CREAT))
    checks.append('only_current_five_epoch_files_and_partials_no_old_or_extra_payload')
    sample=lambda:dict(host_rss_bytes=0,cuda_allocated_bytes=0,cuda_reserved_bytes=0)
    budget=FixedTrainingBudget(Limits(**FULL_LIMITS),sample,lease=lease,started=0.,clock=lambda:now[0])
    budget.stage_start('TRAIN_I',2700);assert budget.stage_deadline==3700.
    now[0]=1800.;budget.stage_start('TRAIN_I',2700);assert budget.stage_deadline==3700.
    rejected(lambda:budget.stage_start('TRAIN_AT',2700))
    now[0]=3700.;rejected(budget.check)
    checks.append('restoration_and_reentry_cannot_extend_issued_absolute_deadline')
    t,guard,scoped,core,calls,sealed,clip=facade(out)
    try:
        for epoch in range(10,15):
            for index in range(301):pair(scoped,epoch,index)
            scoped.checkpoint('I',epoch,None,None)
        receipt=guard.verify_complete()
        assert calls==dict(grad=3010,clip=755,step=755,save=5) and len(sealed)==5
        assert scoped.counter.receipt()['actual_research_updates']==0
        assert receipt['pairs_completed']==1505 and receipt['epochs_completed']==5 and not receipt['failed']
        rejected(lambda:scoped.optimizer_boundary(None))
        assert calls['step']==755
    finally:guard.close()
    assert core.original_clip is clip
    checks.append('full_API_cadence_only_3010_fake_grad_755_fake_steps_five_epoch_seals_and_cap')
    t,guard,scoped,core,calls,sealed,_=facade(out)
    try:
        for index in range(301):pair(scoped,10,index)
        scoped.counter.begin_pair(11,0)
        rejected(lambda:scoped.paired_microbatch(types.SimpleNamespace(key=(11,0)),None,None))
        assert calls['grad']==602 and calls['save']==0
    finally:guard.close()
    checks.append('cannot_enter_next_epoch_without_previous_clean_save')
    t,guard,scoped,core,calls,sealed,_=facade(out,fail_step=4)
    try:
        for index in range(7):pair(scoped,10,index)
        rejected(lambda:pair(scoped,10,7))
        assert calls['step']==4 and guard.step_attempts==4 and guard.step_completed==3
        assert scoped.counter.steps_completed==3 and scoped.counter.possible_partial_step and guard.failed
        rejected(lambda:scoped.optimizer_boundary(None));assert calls['step']==4
    finally:guard.close()
    checks.append('later_update_partial_failure_preserves_completed_prefix_without_retry')
    assert 'torch' not in sys.modules
    value=dict(status='PASS_NEW_FULL_TRAINING_SCOPE_AND_EPOCH_CADENCE_CPU_ONLY',check_groups=len(checks),checks=checks,
        cadence_is_hand_driven_synthetic_counter_and_fake_APIs=True,no_PairSchedule_draws_or_array_math=True,
        real_model_calls=0,real_VJPs=0,real_parameter_updates=0,Torch_imported=False,
        real_processes_launched=0,GPU_queries=0,old_suites_rerun=0,formal_activation_created=False,
        generation=0,quality_scores=0,automatic_retry=False,queue=[])
    with (out/'result_v1.json').open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
    print(json.dumps(value))


if __name__=='__main__':main()
