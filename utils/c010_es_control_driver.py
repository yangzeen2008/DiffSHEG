"""Disabled paired orchestration and a supplied-executor backend.

No checkpoint loader, process launcher, data discovery, runtime admission or CLI.
The public drive() rejects the currently frozen disabled specification BEFORE
touching a backend. Rehearsal uses only the built-in integer recording backend.
A future owned-process/data/resource adapter is still required for real work.
"""
from dataclasses import dataclass, asdict
import copy
import hashlib
import json
import math
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/'logs/c010_es_repulsion_control_protocol_20261025/paired_protocol_v1.json'
PROTOCOL_SHA256 = '3d3a544765f39bdf8c878702c6a983481efb68f1b30adbf1d8197eae293d857e'
RECIPES = ('A_attraction', 'B_full_ES')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_protocol():
    raw = PROTOCOL.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PROTOCOL_SHA256, 'Frozen new protocol changed')
    return json.loads(raw)


@dataclass(frozen=True)
class Task:
    index: int
    phase: str
    recipe: str
    kind: str
    step: int
    source_index: int = -1
    seed: int = -1
    field_cap: int = 0


def tasks(plan):
    """Pure metadata, one shared zero bank, no endpoint/checkpoint selection."""
    rows = []
    def add(phase, recipe, kind, step, source_index=-1, seed=-1, field_cap=0):
        rows.append(Task(len(rows), phase, recipe, kind, step, source_index, seed, field_cap))
    add('shared', RECIPES[0], 'reset', 0)
    add('shared', 'shared', 'snapshot', 0)
    for row in plan['common']['train_monitor']['fixed_conditions']:
        add('shared', 'shared', 'monitor', 0, row['source_index'], row['pair_seed'], 3200)
    for recipe in RECIPES:
        phase = recipe+'/train'
        if recipe == RECIPES[1]:
            add(phase, recipe, 'reset', 0)
        for row in plan['common']['train_schedule']:
            step = row['update']
            add(phase, recipe, 'update', step, row['source_index'], row['pair_seed'], 4800)
            if step in (4, 8):
                add(phase, recipe, 'snapshot', step)
                for m in plan['common']['train_monitor']['fixed_conditions']:
                    add(phase, recipe, 'monitor', step, m['source_index'], m['pair_seed'], 3200)
    for recipe in RECIPES:
        phase = recipe+'/development'
        add(phase, recipe, 'restore_endpoint', 8)
        for i, row in enumerate(plan['data']['development']):
            for seed in row['noise_seeds']:
                add(phase, recipe, 'development', 8, i, seed, 1600)
    require(sum(t.field_cap for t in rows) == 192000, 'New whole-pair ledger mismatch')
    return tuple(rows)


class Ledger:
    """Hooks call field() BEFORE every actual field attempt, including recompute.

    Clocks cover setup and cleanup too. External resource sampling must check
    the whole owned process tree; this in-worker ledger cannot supply that.
    """
    def __init__(self, plan, *, start, clock=time.monotonic, cancelled=lambda: False,
                 resource_check=lambda: None, write_event=lambda row: None):
        require(type(start) in (int, float) and math.isfinite(start), 'Absolute start required')
        self.plan, self.start, self.clock = plan, start, clock
        self.cancelled, self.resource_check, self.write_event = cancelled, resource_check, write_event
        self.total = 0
        self.phase_calls, self.phase_started, self.update_counts = {}, {}, dict.fromkeys(RECIPES, 0)
        self.active, self.active_calls, self.completed = None, 0, []

    def check(self):
        now = self.clock()
        require(math.isfinite(now) and now >= self.start, 'Monotonic elapsed time required')
        require(now-self.start < self.plan['limits']['worker_seconds'], 'Absolute worker deadline')
        require(not self.cancelled(), 'Whole paired task cancelled')
        if self.active:
            phase = self.active.phase
            limit = (self.plan['limits']['shared_initial_monitor_seconds'] if phase == 'shared'
                     else self.plan['limits']['development_seconds_per_recipe'] if phase.endswith('/development')
                     else self.plan['limits']['train_and_fixed_monitors_seconds_per_recipe'])
            require(now-self.phase_started[phase] < limit, 'Phase deadline: '+phase)
        self.resource_check()

    def begin(self, task):
        require(self.active is None and task.index == len(self.completed), 'Strict task order required')
        self.active, self.active_calls = task, 0
        self.phase_started.setdefault(task.phase, self.clock())
        self.check()

    def field(self):
        self.check()
        require(self.active is not None, 'Field outside planned task')
        require(self.active_calls < self.active.field_cap, 'Task field cap reached')
        require(self.total < self.plan['call_accounting']['total_actual_field_cap'], 'Whole-pair field cap reached')
        self.total += 1
        self.active_calls += 1
        self.phase_calls[self.active.phase] = self.phase_calls.get(self.active.phase, 0)+1
        self.write_event(dict(event='field_attempt', task=self.active.index, recipe=self.active.recipe,
                              step=self.active.step, total=self.total, task_calls=self.active_calls))

    def before_update(self):
        self.check()
        task = self.active
        require(task is not None and task.kind == 'update' and self.active_calls == 4800,
                'Complete pair forward and single VJP before optimizer update')
        require(self.update_counts[task.recipe] == task.step-1, 'Exact per-recipe update order')
        require(sum(self.update_counts.values()) < 16, 'No extra optimizer update')

    def updated(self):
        # Call immediately after the actual step; before_update is the preflight.
        self.update_counts[self.active.recipe] += 1

    def finish(self):
        self.check()
        task = self.active
        require(task is not None and self.active_calls == task.field_cap, 'Incomplete task field ledger')
        if task.kind == 'update':
            require(self.update_counts[task.recipe] == task.step, 'Actual update receipt missing')
        row = dict(**asdict(task), actual_fields=self.active_calls,
                   completed_elapsed=self.clock()-self.start)
        self.write_event(dict(event='task_complete', **row))
        self.completed.append(row)
        self.active = None


def _drive(plan, backend, ledger):
    """Internal lifecycle; no retries. Keep partial ledger on any exception."""
    failure = None
    try:
        for task in tasks(plan):
            ledger.begin(task)
            backend.perform(task, ledger)
            ledger.finish()
        require(ledger.total == 192000 and ledger.update_counts == dict.fromkeys(RECIPES, 8),
                'Whole matched pair incomplete')
    except BaseException as exc:
        failure = dict(type=type(exc).__name__, message=str(exc),
                       failed_task=None if ledger.active is None else asdict(ledger.active))
        raise
    finally:
        backend.close(failure)


def drive(plan, backend, *, ledger):
    require(plan == load_protocol(), 'Only the SHA-bound frozen protocol is accepted')
    require(plan.get('execution_enabled') is True and plan.get('execution_ready') is True
            and plan.get('training_authorized_by_this_spec') is True,
            'Frozen preparation is disabled; no model/backend call permitted')
    # No protocol with those flags is supplied or created by this module.
    _drive(plan, backend, ledger)


class SuppliedExecutorBackend:
    """Future worker component, never constructs/admits models or reads banks.

    Caller owns executor, labels, output storage,
    full resource guard, CPU scorer, and an external process watchdog. Callback
    'capture' must export the new namespace (never old64k protocol receipts).
    """
    def __init__(self, plan, executor, *, conditions, labels, snapshot, capture,
                 monitor_record, deadline, cancelled, close_owned):
        import torch
        from utils.c010_arm_dual_executor import ArmDualTrajectoryExecutor, ArmVelocityResidual
        require(isinstance(executor, ArmDualTrajectoryExecutor), 'Original dual executor required')
        require(callable(close_owned), 'Explicit owned cleanup required')
        self.plan, self.executor, self.conditions, self.labels = plan, executor, conditions, labels
        self.snapshot_writer, self.capture, self.monitor_record = snapshot, capture, monitor_record
        self.deadline, self.cancelled, self.close_owned = deadline, cancelled, close_owned
        params = tuple(executor.residual.parameters())
        require(sum(p.numel() for p in params) == 34392 and all(p.grad is None for p in params),
                'Original clean34392 parameter head required')
        require(torch.count_nonzero(executor.residual.layers[-1].weight) == 0
                and torch.count_nonzero(executor.residual.layers[-1].bias) == 0,
                'Fresh zero last affine required')
        expected = ArmVelocityResidual(executor.residual.layers[0].in_features,
                                       seed=plan['common']['initialization_local_seed']).state_dict()
        require(all(torch.equal(v.detach().cpu(), expected[k])
                    for k, v in executor.residual.state_dict().items()), 'Exact original fixed-seed initial head required')
        self.initial = copy.deepcopy(executor.residual.state_dict())
        self.saved, self.optimizer, self.recipe = {}, None, None
        self.optimizer_instances = []  # retain object identities until cleanup
        self.field_hooks = []
        self.bound_ledger = None

    def perform(self, task, ledger):
        import torch
        from utils.c010_conditional_endpoint_pair import generate_conditional_endpoint_pair
        from utils.c010_es_control_objective import selected_head_gradients
        head = self.executor.residual
        if self.bound_ledger is None:
            self.bound_ledger = ledger
            for model in (self.executor.reference, self.executor.candidate):
                self.field_hooks.append(model.register_forward_pre_hook(lambda module, args: ledger.field()))
        require(self.bound_ledger is ledger, 'One absolute ledger for both recipes required')
        if task.kind == 'reset':
            require(task.recipe in RECIPES and task.recipe not in self.saved, 'One fresh recipe only')
            self.executor._unchanged_parents()
            head.load_state_dict(self.initial, strict=True)
            for p in head.parameters():
                p.grad = None
            o = self.plan['common']['optimizer']
            self.optimizer = torch.optim.Adam(head.parameters(), lr=o['learning_rate'],
                betas=tuple(o['betas']), eps=o['eps'], weight_decay=o['weight_decay'], foreach=o['foreach'])
            require(not self.optimizer.state, 'Fresh independent Adam moments')
            self.optimizer_instances.append(self.optimizer)
            self.recipe = task.recipe
            self.saved[task.recipe] = {0: copy.deepcopy(head.state_dict())}
            self.snapshot_writer(task.recipe, 0, self.saved[task.recipe][0], 'fresh_Adam_empty_state')
            return
        if task.kind == 'restore_endpoint':
            require(8 in self.saved[task.recipe], 'Only fixed8-step endpoint available')
            head.load_state_dict(self.saved[task.recipe][8], strict=True)
            self.recipe = task.recipe
            return
        if task.kind == 'snapshot':
            recipe = self.recipe if task.recipe == 'shared' else task.recipe
            state = copy.deepcopy(head.state_dict())
            self.saved[recipe][task.step] = state
            # Initial snapshot already exported at reset; no duplicate file.
            if task.step:
                self.snapshot_writer(recipe, task.step, state, 'diagnostic_only' if task.step == 4 else 'fixed_endpoint')
            return
        if task.kind == 'development':
            require(self.recipe == task.recipe and task.step == 8, 'Own fixed endpoint required')
            self.capture(self.executor, task, ledger)
            return
        require(task.recipe in ('shared', self.recipe), 'Live head recipe mismatch')
        row = self.plan['data']['train'][task.source_index]
        features, identity = self.conditions(row)
        source_identity = {k: identity[k] for k in ('clip', 'source_speaker_id', 'window_indices')}
        require(all(source_identity[k] == row[k] for k in source_identity), 'Fixed training condition required')
        pair = None
        try:
            pair = generate_conditional_endpoint_pair(self.executor, features, source_identity=source_identity,
                pair_seed=task.seed, load_labels=self.labels(row), deadline_monotonic=self.deadline,
                cancelled=self.cancelled)
            values = {name: float(getattr(pair.terms, attr).detach()) for name, attr in
                      (('attraction', 'attraction'), ('repulsion', 'repulsion'), ('full_ES', 'score'))}
            if task.kind == 'monitor':
                if task.step == 0:
                    require(all(torch.equal(r['candidate_committed'], r['reference_committed'])
                                for r in pair.rollouts), 'Shared zero bank must equal own reference')
                self.monitor_record(task, values, pair.receipt)
                return
            require(task.kind == 'update', 'Unknown pair task')
            readout = selected_head_gradients(pair, task.recipe)
            params = tuple(head.parameters())
            # Release live pair before optimizer state or parameters change.
            del pair
            pair = None
            ledger.before_update()
            self.optimizer.zero_grad(set_to_none=True)
            try:
                for p, grad in zip(params, readout['gradients']):
                    require(p.shape == grad.shape and torch.isfinite(grad).all(), 'Complete finite gradient assignment')
                    p.grad = grad
                torch.nn.utils.clip_grad_norm_(params, self.plan['common']['optimizer']['max_grad_norm'],
                                               error_if_nonfinite=True)
                ledger.check()
                self.optimizer.step()
                ledger.updated()  # record even if later parameter/parent checks fail
                require(all(torch.isfinite(p).all() for p in params), 'Nonfinite updated head')
            finally:
                self.optimizer.zero_grad(set_to_none=True)
            self.executor._unchanged_parents()
            self.monitor_record(task, dict(values, selected_gradient_L2=readout['gradient_L2']),
                                dict(selected_objective=readout['objective_attribute'], vjp_calls=1))
        finally:
            pair = None

    def close(self, failure):
        try:
            for hook in self.field_hooks:
                hook.remove()
            self.field_hooks.clear()
            if self.optimizer is not None:
                self.optimizer.zero_grad(set_to_none=True)
            self.optimizer = None
            self.optimizer_instances.clear()
            self.saved.clear()
            self.initial.clear()
        finally:
            self.close_owned(failure)


class _RecordingBackend:
    """Integer-only schedule simulation: no tensors/parameters/Adam/fields."""
    def __init__(self, fail_at=None):
        self.fail_at, self.events, self.closed, self.failure = fail_at, [], False, None

    def perform(self, task, ledger):
        self.events.append(asdict(task))
        if task.index == self.fail_at:
            raise ValueError('Injected schedule interruption')
        # This rehearses accounting transitions, not actual field executions.
        for _ in range(task.field_cap):
            ledger.field()
        if task.kind == 'update':
            ledger.before_update()
            ledger.updated()

    def close(self, failure):
        self.closed, self.failure = True, failure


def rehearse(plan, *, fail_at=None, clock=None, cancelled=lambda: False):
    backend = _RecordingBackend(fail_at)
    clock = (lambda: 0.) if clock is None else clock
    ledger = Ledger(plan, start=0., clock=clock, cancelled=cancelled)
    try:
        _drive(plan, backend, ledger)
    except ValueError:
        pass
    return dict(origin='synthetic_schedule_fixture', simulated_fields=ledger.total,
                simulated_updates=dict(ledger.update_counts), completed=ledger.completed,
                cleanup_callback_called=backend.closed, failure=backend.failure,
                actual_model_calls=0, actual_optimizer_updates=0,
                worker_process_created=False, runtime_or_quality_admission=False)
