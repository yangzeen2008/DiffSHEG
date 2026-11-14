"""Default-closed zero-update observer; no CLI, restore factory or owner issuer.

The private runner composes the new components for synthetic integration tests.
It is also the intended dormant worker body. Cooperative checks do not replace
an independently supervised worker capable of interrupting a blocked call.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time

from assets import c010_antithetic_components_v1 as C

TERMS = ('loss_model_pred', 'loss_vel_rec', 'loss_temporal_tail', 'loss_acc_rec',
         'loss_jerk_rec', 'loss_expression_vel', 'loss_expression_acc',
         'loss_expression_jerk', 'loss_x0_rec')
SEEDS = dict(endpoint=2026110701, flow_time=2026110702, other_randomness=730925)


class ObservationStop(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise ObservationStop(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode('utf-8')).hexdigest()


@dataclass(frozen=True)
class Limits:
    owner_seconds: int = 1200
    active_seconds: int = 960
    cleanup_seconds: int = 120
    setup_publication_reserve_seconds: int = 120
    minimum_GPU_free_bytes: int = 10 << 30
    minimum_host_available_bytes: int = 16 << 30
    host_RSS_bytes: int = 12 << 30
    cuda_allocated_bytes: int = 8 << 30
    cuda_reserved_bytes: int = 9 << 30
    output_bytes: int = 8 << 30
    vector_bytes: int = 1 << 30
    json_bytes: int = 1 << 20
    reduction_temporary_bytes: int = 256 << 20
    block_coordinates: int = 262144


def disabled_contract():
    return dict(schema='c010_antithetic_observer_contract_v1',
        execution_enabled=False, training_authorized=False, quality_admission=False,
        parent='original_E9', parent_adam_step=1510, learning_rate=2e-5,
        batch_shape=[16, 34, 192], train_indices=list(range(664, 680)),
        loss_terms=list(TERMS), original_weighted_total=True,
        parameter_scope='FULL_ORIGINAL_ENCODER', preserve_expression_condition_detach=True,
        labels=list(C.LABELS), private_random_streams=dict(SEEDS),
        endpoint_generation='four sequential independent CPU-generator FP32 Gaussian bases; device copy only',
        time_generation='one separate private CPU-generator uniform batch; shared by all branches',
        model_calls=8, VJPs=8, updates=0, limits=asdict(Limits()),
        single_attempt=True, automatic_retry=False, automatic_resume=False,
        owner_implemented=False, activation=None, permit=None, claim=None, queue=[])


class Budget:
    """Fail-closed cooperative boundaries, with injected read-only telemetry."""
    def __init__(self, *, sample, stop_requested, clock=time.monotonic, limits=None):
        self.limits = Limits() if limits is None else limits
        require(self.limits == Limits(), 'Exact proposed observation limits required')
        self.sample, self.stop_requested, self.clock = sample, stop_requested, clock
        self.started = self.clock()
        self.active_started = None
        self.cleanup_started = None
        self.checks = 0
        self.maxima = {}

    def check(self, *, preflight=False):
        now = self.clock()
        require(not self.stop_requested(), 'Observation stop requested')
        require(now-self.started < self.limits.owner_seconds, 'Owner total deadline')
        if self.cleanup_started is not None:
            require(now-self.cleanup_started < self.limits.cleanup_seconds, 'Cleanup deadline')
        elif self.active_started is not None:
            require(now-self.active_started < self.limits.active_seconds, 'Active deadline')
            require(now-self.started < self.limits.owner_seconds-self.limits.cleanup_seconds,
                    'Cleanup reserve reached')
        metrics = self.sample()
        caps = dict(host_RSS_bytes=self.limits.host_RSS_bytes,
                    cuda_allocated_bytes=self.limits.cuda_allocated_bytes,
                    cuda_reserved_bytes=self.limits.cuda_reserved_bytes,
                    output_bytes=self.limits.output_bytes)
        for field, cap in caps.items():
            value = metrics.get(field)
            require(type(value) is int and 0 <= value <= cap, 'Invalid or exceeded resource: '+field)
            self.maxima[field] = max(value, self.maxima.get(field, 0))
        if preflight:
            floors = dict(GPU_free_bytes=self.limits.minimum_GPU_free_bytes,
                          host_available_bytes=self.limits.minimum_host_available_bytes,
                          disk_free_bytes=self.limits.output_bytes)
            for field, floor in floors.items():
                require(type(metrics.get(field)) is int and metrics[field] >= floor,
                        'Resource admission floor: '+field)
        self.checks += 1
        return metrics

    def begin_active(self):
        require(self.active_started is None, 'Active phase is single-use')
        self.check(preflight=True)
        self.active_started = self.clock()

    def begin_cleanup(self):
        if self.cleanup_started is None:
            self.cleanup_started = self.clock()
        # Mandatory state rollback must run even after STOP/deadline/telemetry failure.


class Ledger:
    def __init__(self, budget):
        self.budget = budget
        self.model_calls = self.VJPs = 0
        self.completed = []
        self.current = None
        self.branch_models = self.branch_VJPs = 0
        self.forbidden_attempts = []

    def begin(self, label):
        self.budget.check()
        require(self.current is None and len(self.completed) < 8 and
                label == C.LABELS[len(self.completed)], 'Exact single-pass branch order required')
        self.current = label
        self.branch_models = self.branch_VJPs = 0

    def model(self):
        self.budget.check()
        require(self.current is not None and self.branch_models == 0 and self.model_calls < 8,
                'One root forward per branch, at most eight')
        self.branch_models += 1
        self.model_calls += 1  # attempted calls are counted before entering the body

    def vjp(self):
        self.budget.check()
        require(self.current is not None and self.branch_models == 1 and
                self.branch_VJPs == 0 and self.VJPs < 8, 'One VJP after one root forward required')
        self.branch_VJPs += 1
        self.VJPs += 1

    def finish(self):
        require(self.branch_models == self.branch_VJPs == 1, 'Branch call counts incomplete')
        self.completed.append(self.current)
        self.current = None
        self.budget.check()

    def forbid(self, operation):
        self.forbidden_attempts.append(operation)
        raise ObservationStop('Forbidden zero-update operation: '+operation)

    def receipt(self):
        return dict(model_call_attempts=self.model_calls, VJP_attempts=self.VJPs,
                    completed_branches=list(self.completed), forbidden_attempts=list(self.forbidden_attempts),
                    optimizer_updates=0)


class PrivateBridgeSchedule:
    """Private CPU generators; no global reseed or device RNG consumption."""
    def __init__(self, torch, shape, device):
        self.torch, self.shape, self.device = torch, tuple(shape), device
        self.generator = torch.Generator(device='cpu').manual_seed(SEEDS['endpoint'])
        times = torch.Generator(device='cpu').manual_seed(SEEDS['flow_time'])
        self.times = torch.rand(self.shape[0], generator=times, dtype=torch.float32, device='cpu').to(device)
        self.next_index, self.positive = 0, None

    def next(self, label):
        require(self.next_index < 8 and label == C.LABELS[self.next_index], 'Private noise schedule order')
        if self.next_index % 2 == 0:
            self.positive = self.torch.randn(self.shape, generator=self.generator,
                dtype=self.torch.float32, device='cpu').to(self.device)
            noise = self.positive
        else:
            noise = -self.positive
            self.positive = None
        self.next_index += 1
        return C.FixedBridgeInputs(noise, self.times, self.torch, expected_shape=self.shape)


class _CheckedWriter(C.GradientStoreWriter):
    def __init__(self, *args, budget, **kwargs):
        self.budget = budget
        super().__init__(*args, **kwargs)

    def _bytes(self, stream, value):
        self.budget.check()
        super()._bytes(stream, value)


def _save_exclusive(path, value, maximum=1 << 20):
    raw = (json.dumps(value, indent=2, allow_nan=False)+'\n').encode('utf-8')
    require(len(raw) <= maximum, 'Observation JSON cap')
    with path.open('xb') as stream:
        stream.write(raw)


def _execute_bound(adapter, output, budget, contract):
    """Dormant worker body. Only synthetic adapters are dispatched this version.

    Not an authorization or OS security boundary; run_real_observation never
    calls it. Future admission must supply an independently owned adapter.
    """
    require(contract == disabled_contract(), 'Exact disabled observation contract')
    require(adapter.synthetic_only is True, 'No real-model dispatch implemented in this version')
    output = Path(output).resolve()
    budget.check(preflight=True)
    output.mkdir(exist_ok=False)
    ledger = Ledger(budget)
    records, result, primary, cleanup_error = [], None, None, None
    try:
        budget.begin_active()
        with adapter.open(ledger):
            writer = _CheckedWriter(output/'gradients', adapter.layout,
                max_vector_bytes=budget.limits.vector_bytes, max_total_bytes=budget.limits.output_bytes,
                block_coordinates=budget.limits.block_coordinates, budget=budget)
            for label in C.LABELS:
                ledger.begin(label)
                record = None
                try:
                    with adapter.branch(label) as record:
                        # Returned gradients are consumed before the graph transaction exits.
                        with adapter.gradients(label) as gradients:
                            writer.write(label, gradients)
                        budget.check()
                finally:
                    if record is not None:
                        records.append(dict(label=label, transaction=record))
                require(not record.get('cleanup_errors'), 'Branch cleanup errors')
                for flag in ('options_restored', 'graph_references_restored', 'RNG_restored'):
                    require(record.get(flag) is True, 'Missing branch restoration: '+flag)
                ledger.finish()
            require(ledger.model_calls == ledger.VJPs == 8, 'Exactly eight forwards and VJPs required')
            require(not ledger.forbidden_attempts, 'Forbidden operation attempt invalidates observation')
            def moments(name, start, count):
                budget.check()
                return adapter.moments(name, start, count)
            # First-pass block boundaries also check the budget without changing old component source.
            from unittest.mock import patch
            original_scan = C._scan
            def checked_scan(*args, **kwargs):
                from contextlib import closing
                with closing(original_scan(*args, **kwargs)) as source:
                    for chunk in source:
                        budget.check()
                        yield chunk
            with patch.object(C, '_scan', checked_scan):
                result = C.streamed_readout(writer.root, writer.layout_digest, moments, adapter.adam,
                    block_coordinates=budget.limits.block_coordinates)
            budget.check()
    except BaseException as exc:
        primary = exc
    finally:
        budget.begin_cleanup()
        try:
            adapter.verify_closed()
        except BaseException as exc:
            cleanup_error = dict(type=type(exc).__name__, message=str(exc))
        receipt = dict(schema='c010_antithetic_observer_worker_v1',
            status='PASS_SYNTHETIC_INTEGRATION_ONLY' if primary is None and cleanup_error is None else 'STOP',
            contract_sha256=digest(contract), synthetic_only=True, counts=ledger.receipt(),
            branches=records, failure=None if primary is None else dict(type=type(primary).__name__, message=str(primary)),
            cleanup_failure=cleanup_error, budget_checks=budget.checks,
            observed_synthetic_resource_maxima=budget.maxima, real_model_dispatch=False,
            actual_research_model_calls=0, actual_research_VJPs=0, training_started=False,
            quality_admission=False, automatic_retry=False, queue=[])
        # A publication failure must never replace the original computation error.
        try:
            _save_exclusive(output/'worker_result_v1.json', receipt)
            if receipt['status'] != 'STOP':
                _save_exclusive(output/'readout_v1.json', result)
                budget.check()
                _save_exclusive(output/'completion_v1.json', dict(status=receipt['status'],
                    readout_sha256=hashlib.sha256((output/'readout_v1.json').read_bytes()).hexdigest(),
                    worker_result_sha256=hashlib.sha256((output/'worker_result_v1.json').read_bytes()).hexdigest(),
                    contract_sha256=digest(contract), actual_research_model_calls=0, actual_research_VJPs=0,
                    optimizer_updates=0, quality_admission=False))
        except BaseException:
            if primary is None:
                raise
        if primary is not None:
            raise primary
        require(cleanup_error is None, 'Adapter final restoration failed: '+str(cleanup_error))
    return receipt, result


def run_real_observation(*args, **kwargs):
    # Unconditional, before any caller, disk, telemetry, imports, factory or permit handling.
    raise ObservationStop('REAL_OBSERVATION_DISABLED_NO_CURRENT_OWNER_OR_ADMISSION')


def owner_main(*args, **kwargs):
    return run_real_observation(*args, **kwargs)


def child_main(*args, **kwargs):
    return run_real_observation(*args, **kwargs)
