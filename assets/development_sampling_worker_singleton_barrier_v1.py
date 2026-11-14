"""Pure bounded callback barrier; metadata never issues initialization rights.

The caller owns the original native Job query and original QPC/STOP/resource
checks. Extra typed members cause waiting only. This helper has no clock,
native reader, publication, process, framework, or capability factory.
"""

SCHEMA = 'development_sampling_worker_singleton_barrier_v1'
MAX_BARRIER_ITERATIONS = 240001
WAIT_SECONDS = 0.001


class SingletonBarrierError(ValueError):
    pass


def _require(value, message):
    if not value:
        raise SingletonBarrierError(message)


def _pid(value):
    _require(type(value) is int and 0 < value <= 0xffffffff,
             'An exact positive native DWORD PID is required')
    return value


def _members(value, root_pid):
    _require(type(value) is list and 1 <= len(value) <= 3,
             'One complete bounded native Job member list is required')
    for pid in value:
        _pid(pid)
    _require(value == sorted(set(value)) and root_pid in value,
             'Sorted unique complete members must contain the original root')
    return list(value)


def wait_singleton(root_pid, read_members, observe_budget, sleep):
    """Return only after a fresh complete original Job query equals [root].

    The original-budget callback runs before every query and before every
    waiting sleep. Its first exception propagates unchanged. The iteration
    cap supplements that original deadline and cannot extend it.
    """
    root_pid = _pid(root_pid)
    _require(callable(read_members) and callable(observe_budget) and callable(sleep),
             'Explicit original readers, budget checks, and waiting callback required')
    waits = 0
    for attempts in range(1, MAX_BARRIER_ITERATIONS + 1):
        observe_budget()
        members = _members(read_members(), root_pid)
        if members == [root_pid]:
            return dict(schema=SCHEMA, status='OBSERVED_SINGLETON_METADATA_ONLY',
                root_pid=root_pid, attempts=attempts, waits=waits, current_members=members,
                actual_authority=False, execution_authorized=False, model_authority=False,
                reference_authority=False, scientific_completion=False,
                lifetime_renewed=False, original_budget_callback_required=True)
        _require(attempts < MAX_BARRIER_ITERATIONS,
                 'Original singleton barrier iteration cap reached without admission')
        observe_budget()
        sleep(WAIT_SECONDS)
        waits += 1
    raise SingletonBarrierError('Original singleton barrier cannot issue authority')


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', native_calls=0,
        process_launches=0, framework_imports=0, model_calls=0,
        maximum_iterations=MAX_BARRIER_ITERATIONS, waiting_seconds=WAIT_SECONDS,
        actual_authority=False, execution_authorized=False, model_authority=False,
        reference_authority=False, scientific_completion=False,
        lifetime_renewed=False, cached_singleton_admission=False)
