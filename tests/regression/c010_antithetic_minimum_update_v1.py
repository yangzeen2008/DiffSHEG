"""New non-neural fixtures for independent one-update roles and API limits.

Hand-driven branch counters and fake APIs are not Torch/VJP/update evidence.
"""
import copy
import json
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assets.c010_antithetic_learning_backend_v1 import Counters
from assets.c010_antithetic_minimum_update_services_v1 import (
    MinimumUpdateAPIs, MinimumUpdateIO, MinimumUpdateLease, PER_ARM)
from assets.c010_antithetic_probe_services_v1 import ProbeLease, canonical_sha
from utils.c010_antithetic_learning_cpu_v1 import BatchPlan


def rejected(fn):
    try: fn()
    except Exception: return
    raise AssertionError('Forbidden operation accepted')


def lease_fixture(root):
    owner, worker = dict(pid=11, create_time=1.), dict(pid=22, create_time=2.)
    c = dict(schema='c010_minimum_update_scope_v1', stage='MINSTEP_I', nonce='fixture',
             root=str(root), owner=owner, owner_started=0., deadline=20., per_arm=PER_ARM,
             training_authorized=True, minimum_update_only=True,
             generation_authorized=False, scoring_authorized=False)
    g = dict(schema='c010_minimum_update_grant_v1', stage='MINSTEP_I', nonce='fixture',
             scope='ONE_ORIGINAL_ADAM_UPDATE', root=str(root), owner=owner, worker=worker,
             contract_sha256=canonical_sha(c))
    identity = lambda: dict(current=worker, ancestors=[owner])
    return MinimumUpdateLease(g, c, identity=identity, clock=lambda: 10.), g, c, identity


def facade(*, failing_step=False):
    calls = dict(grad=0, clip=0, step=0, save=0)
    class Tensor:
        def backward(self): raise AssertionError('Original backward should never be called')
    class Optimizer:
        def __init__(self): pass
        def step(self): raise AssertionError('Generic step should never be called')
    class Adam(Optimizer):
        def step(self):
            calls['step'] += 1
            if failing_step: raise RuntimeError('simulated_partial_Adam_failure')
    def grad(*a, **k): calls['grad'] += 1; return ('fake_gradient',)
    def save(*a, **k): calls['save'] += 1
    def clip(networks): calls['clip'] += 1
    t = types.SimpleNamespace(Tensor=Tensor, optim=types.SimpleNamespace(Optimizer=Optimizer, Adam=Adam),
                              autograd=types.SimpleNamespace(grad=grad, backward=lambda: None), save=save)
    guard = MinimumUpdateAPIs(t, fixture_only=True).install()
    original_step = guard.stack._exit_callbacks  # Keep stack live, never invoke a model.
    counter = Counters(BatchPlan(), synthetic=True)
    runtime = types.SimpleNamespace(counter=counter, trainer=types.SimpleNamespace(opt_encoder=Adam()), original_clip=clip)
    guard.bind_runtime(runtime)
    return t, guard, runtime, calls, clip


def pairs(t, guard, runtime):
    c = runtime.counter
    for micro in (0, 1):
        c.begin_pair(10, micro)
        with guard.action('PAIR_'+str(micro)):
            for branch in (0, 1):
                c.begin_branch(branch); c.root(); c.vjp_start()
                t.autograd.grad()
                c.vjp_end(); c.end_branch()
            c.commit_pair()


def update(guard, runtime):
    c = runtime.counter
    with guard.action('UPDATE'):
        c.clip_start(); runtime.original_clip(['fake_network'])
        c.step_start(); runtime.trainer.opt_encoder.step(); c.step_end()


def main():
    out = ROOT/'logs/c010_antithetic_minimum_update_CPU_20261107_v1'
    out.mkdir(exist_ok=False)
    checks = []
    lease, g, c, identity = lease_fixture(out)
    lease.check('MINIMUM_UPDATE')
    rejected(lambda: ProbeLease(g, c, identity=identity, clock=lambda: 10.).check('PROBE_PAIR'))
    old_g = copy.deepcopy(g); old_g['schema'] = 'c010_zero_update_probe_grant_v1'
    rejected(lambda: MinimumUpdateLease(old_g, c, identity=identity))
    bigger = copy.deepcopy(c); bigger['per_arm']['updates'] = 2
    bigger_g = copy.deepcopy(g); bigger_g['contract_sha256'] = canonical_sha(bigger)
    rejected(lambda: MinimumUpdateLease(bigger_g, bigger, identity=identity, clock=lambda: 10.).check('MINIMUM_UPDATE'))
    rejected(lambda: lease.check('FULL_TRAINING'))
    checks.append('independent_schema_and_exact_one_update_scope')
    policy = MinimumUpdateIO(lease, fixture_only=True)
    for suffix in ('', '.partial'):
        policy.authorize_open(os.fsencode(out/'evidence'/('minimum_update_I.tar'+suffix)), 'xb', os.O_WRONLY | os.O_CREAT)
    for name in ('minimum_update_AT.tar', 'probe_roundtrip_E9.tar', 'minimum_update_I_extra.tar'):
        rejected(lambda name=name: policy.authorize_open(out/'evidence'/name, 'xb', os.O_WRONLY | os.O_CREAT))
    checks.append('only_current_arm_new_snapshot_and_partial_allowed')
    t, guard, runtime, calls, original_clip = facade()
    try:
        pairs(t, guard, runtime); update(guard, runtime)
        with guard.action('ROUNDTRIP'): t.save({})
        assert calls == dict(grad=4, clip=1, step=1, save=1)
        assert runtime.counter.receipt()['counter_origin'] == 'CPU_FIXTURE_ONLY'
        assert runtime.counter.receipt()['actual_research_updates'] == 0
        assert guard.receipt() == dict(optimizer_constructions=1, grad_attempts=4, grad_completed=4,
                                      clip_attempts=1, clip_completed=1, step_attempts=1, step_completed=1,
                                      save_attempts=1, failed=False)
    finally: guard.close()
    assert runtime.original_clip is original_clip
    checks.append('exact_four_fake_VJPs_one_clip_one_fake_Adam_one_save_and_patch_restoration')
    t, guard, runtime, calls, _ = facade()
    try: rejected(lambda: update(guard, runtime)); assert not calls['step']
    finally: guard.close()
    checks.append('update_before_two_microbatches_rejected')
    t, guard, runtime, calls, _ = facade()
    try:
        with guard.action('PAIR_0'):
            t.autograd.grad(); t.autograd.grad()
        rejected(lambda: t.autograd.grad())
        assert calls['grad'] == 2 and guard.failed
    finally: guard.close()
    checks.append('extra_out_of_scope_autograd_poisoned_without_call')
    t, guard, runtime, calls, _ = facade(failing_step=True)
    try:
        pairs(t, guard, runtime)
        rejected(lambda: update(guard, runtime))
        assert guard.step_attempts == 1 and guard.step_completed == 0 and guard.failed
        assert runtime.counter.possible_partial_step and runtime.counter.steps_completed == 0
        rejected(lambda: update(guard, runtime))
        assert calls['step'] == 1
    finally: guard.close()
    checks.append('failed_Adam_consumed_no_retry_and_partial_step_preserved')
    t, guard, runtime, calls, _ = facade()
    try:
        pairs(t, guard, runtime); update(guard, runtime)
        rejected(lambda: update(guard, runtime))
        assert calls['step'] == 1
    finally: guard.close()
    checks.append('second_update_rejected')
    assert 'torch' not in sys.modules
    value = dict(status='PASS_NEW_MINIMUM_UPDATE_ROLE_API_CPU_FIXTURES_ONLY', checks=checks,
                 check_count=len(checks), Torch_imported=False, research_roles_issued=0,
                 real_model_calls=0, real_VJPs=0, real_optimizer_updates=0, generation=0, quality_scores=0,
                 CPU_optimizer_invocations_are_synthetic=True, real_owner_or_worker_launched=False,
                 training_activated=False, old_suites_rerun=0, automatic_retry=False, queue=[])
    with (out/'result_v1.json').open('x', encoding='utf-8') as f: json.dump(value, f, indent=2)
    print(json.dumps(value))


if __name__ == '__main__': main()
