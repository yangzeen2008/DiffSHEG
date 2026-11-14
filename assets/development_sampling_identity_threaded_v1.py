"""CPU-only identity candidate with directory barriers and four-file batches.

The V1 compiler and field/rejection rules are retained. File observations are
reordered across a batch: declared-order error selection is not sequential or
instantaneous filesystem equivalence. Only declarations and owned threads are
reused; stat results and task results are not cached across passes. Joining and
shutdown are not interruptible deadlines or native custody/Job mechanisms.
"""
from concurrent.futures import ThreadPoolExecutor
import os
import threading
import weakref

from assets import development_sampling_identity_plan_v1 as baseline

original = baseline.original
SCHEMA = 'development_sampling_identity_threaded_v1'
IdentityPlan = baseline.IdentityPlan
IdentityPlanError = baseline.IdentityPlanError
_pools = weakref.WeakKeyDictionary()


def compile_plan(source_rows, runtime_files, *, root):
    """Return the original registered V1 token without I/O or thread creation."""
    return baseline.compile_plan(source_rows, runtime_files, root=root)


def _error(error):
    try:
        message = str(error)
    except BaseException:
        message = '<exception message unavailable>'
    return dict(module=type(error).__module__, type=type(error).__name__, message=message)


def _pool(pool):
    original._require(type(pool) is FilePool and pool in _pools,
                      'Exact constructor-registered FilePool required')
    return _pools[pool]


def _resources(state):
    executor = state['executor']
    threads = tuple(executor._threads) if executor is not None else ()
    return dict(schema=SCHEMA, max_workers=4, threads_started=len(threads),
        threads_alive=sum(thread.is_alive() for thread in threads),
        closed=state['closed'], close_attempted=state['close_attempted'],
        close_failure=dict(state['close_failure']) if state['close_failure'] is not None else None,
        shutdown_wait=True, shutdown_returned=state['shutdown_returned'],
        passes_started=state['passes_started'], passes_completed=state['passes_completed'],
        passes_failed=state['passes_failed'], pass_active=state['pass_active'],
        readiness_tasks_completed=state['readiness_tasks_completed'],
        observed_metadata_stored=False, metadata_only=True, actual_authority=False,
        execution_ready=False)


class FilePool:
    """Exactly four owned CPython executor threads, with one explicit shutdown."""
    __slots__ = ('__weakref__',)

    def __init__(self, max_workers=4):
        original._require(type(self) is FilePool and self not in _pools
            and type(max_workers) is int and max_workers == 4, 'Exactly four owned file workers')
        state = dict(executor=None, lock=threading.Lock(), closed=False,
            close_attempted=False, close_failure=None, pass_active=False,
            passes_started=0, passes_completed=0, passes_failed=0,
            readiness_tasks_completed=0, shutdown_returned=False)
        _pools[self] = state
        release = threading.Event()
        futures = []
        try:
            state['executor'] = ThreadPoolExecutor(max_workers=4,
                thread_name_prefix='identity-threaded-v1')
            # Start all workers before admitting metadata. CPython submit may
            # enqueue before thread.start fails. Failure releases readiness and
            # closes started threads; queued readiness completion is not claimed.
            try:
                for _ in range(4):
                    futures.append(state['executor'].submit(release.wait))
            finally:
                release.set()
            for future in futures:
                future.result()
                state['readiness_tasks_completed'] += 1
        except BaseException as error:
            release.set()
            if state['executor'] is not None:
                state['close_attempted'] = True
                try:
                    state['executor'].shutdown(wait=True)
                    state['shutdown_returned'] = True
                    original._require(not any(thread.is_alive()
                        for thread in tuple(state['executor']._threads)),
                        'Owned shutdown returned with live file workers')
                    state['closed'] = True
                except BaseException as close_error:
                    state['close_failure'] = _error(close_error)
            initialization = _resources(state)
            initialization.update(initialization_failure=_error(error),
                readiness_completion_observed=state['readiness_tasks_completed'],
                queued_readiness_completion_claimed=False)
            error.file_pool_initialization_partial = initialization
            error.identity_threaded_partial = dict(schema=SCHEMA, stage='pool_initialization',
                pool=initialization, filesystem_observations_attempted=0)
            raise

    def receipt(self):
        state = _pool(self)
        with state['lock']:
            return _resources(state)

    def close(self):
        state = _pool(self)
        with state['lock']:
            original._require(not state['pass_active'], 'Cannot close an active identity pass')
            original._require(not state['close_attempted'], 'Owned shutdown cannot be retried')
            state['close_attempted'] = True
        try:
            state['executor'].shutdown(wait=True)
            with state['lock']:
                state['shutdown_returned'] = True
            original._require(not any(thread.is_alive()
                for thread in tuple(state['executor']._threads)),
                'Owned shutdown returned with live file workers')
        except BaseException as error:
            with state['lock']:
                state['close_failure'] = _error(error)
            error.identity_threaded_pool_partial = self.receipt()
            raise
        with state['lock']:
            state['closed'] = True
        return self.receipt()


def _file(item, lstat):
    ordinal, path, expected, fields, kind = item
    facts = dict(ordinal=ordinal, path=path, kind=kind, attempted=0, returned=0,
                 stage='not_started', complete=False, error=None)
    try:
        for label, message in (('first', 'Original ' + kind + ' identity before final check'),
                               ('final', 'Original ' + kind + ' final identity')):
            facts['stage'] = label + '_lstat'
            facts['attempted'] += 1
            info = lstat(path)
            facts['returned'] += 1
            facts['stage'] = label + '_plain'
            original._plain(info, directory=False)
            facts['stage'] = label + '_fields'
            original._require(baseline._values(info, fields) == expected, message)
        facts.update(stage='complete', complete=True)
        return facts, None
    except BaseException as error:
        facts['error'] = _error(error)
        return facts, error


def _batch(state, items, lstat, partial):
    futures, errors = [], []
    batch = dict(ordinals=[item[0] for item in items], submitted=[], tasks=[],
        submission_failure=None, join_errors=[], drained=False)
    partial['batches'].append(batch)
    for item in items:
        try:
            future = state['executor'].submit(_file, item, lstat)
        except BaseException as error:
            facts = dict(ordinal=item[0], error=_error(error))
            batch['submission_failure'] = facts
            errors.append((item[0], error))
            break
        futures.append((item, future))
        batch['submitted'].append(item[0])
        partial['submitted_task_ordinals'].append(item[0])
    for item, future in futures:
        # A main-thread join interruption is retained; waiting again drains the
        # same task and never repeats its filesystem operation or submission.
        error = None
        while True:
            try:
                facts, error = future.result()
                break
            except BaseException as join_error:
                batch['join_errors'].append(dict(ordinal=item[0], error=_error(join_error)))
                errors.append((item[0], join_error))
                if future.done():
                    try:
                        facts, error = future.result()
                    except BaseException as result_error:
                        errors.append((item[0], result_error))
                        facts = dict(ordinal=item[0], path=item[1], kind=item[4],
                            attempted=None, returned=None, stage='future_result_unknown',
                            complete=False, result_counts_known=False, error=_error(result_error))
                        error = None
                    break
        batch['tasks'].append(facts)
        for field in ('attempted', 'returned'):
            key = 'file_lstat_' + field
            if facts[field] is not None:
                partial[key + '_known'] += facts[field]
            partial[key] = None if partial[key] is None or facts[field] is None else partial[key] + facts[field]
        partial['future_results_completed'] += 1
        if error is not None:
            errors.append((item[0], error))
    batch['drained'] = all(future.done() for _, future in futures)
    partial['drained'] = all(value['drained'] for value in partial['batches'])
    if errors:
        errors.sort(key=lambda value: value[0])
        partial['primary_ordinal'] = errors[0][0]
        partial['secondary_errors'].extend(dict(ordinal=ordinal, error=_error(error))
                                            for ordinal, error in errors[1:])
        raise errors[0][1]


def check_plan(plan, *, pool):
    """Fresh observations; directory barriers and drained batches of at most four."""
    record = baseline._registered(plan)
    state = _pool(pool)
    with state['lock']:
        original._require(not state['close_attempted'] and not state['closed'], 'FilePool is closed')
        original._require(not state['pass_active'], 'Concurrent identity passes are forbidden')
        state['pass_active'] = True
        state['passes_started'] += 1
    partial = dict(schema=SCHEMA, directory_lstat_attempted=0, directory_lstat_returned=0,
        file_lstat_attempted=0, file_lstat_returned=0, file_lstat_attempted_known=0,
        file_lstat_returned_known=0, directory_operations=[], batches=[],
        submitted_task_ordinals=[], future_results_completed=0, primary_ordinal=None,
        secondary_errors=[], drained=True, filesystem_operation_order_unchanged=False,
        observed_metadata_stored_across_passes=False, failure_selection='DECLARED_FILE_ORDINAL')
    success = False
    try:
        operations = tuple((operation, str(path), expected, fields, kind)
                           for operation, path, expected, fields, kind in record.operations)
        lstat = os.lstat
        position = ordinal = 0
        while position < len(operations):
            operation, path, expected, fields, kind = operations[position]
            if operation == 'directory':
                facts = dict(operation_ordinal=position, path=path, returned=False,
                             complete=False, stage='lstat', error=None)
                partial['directory_operations'].append(facts)
                partial['directory_lstat_attempted'] += 1
                try:
                    info = lstat(path)
                    facts['returned'] = True
                    partial['directory_lstat_returned'] += 1
                    facts['stage'] = 'plain'
                    original._plain(info, directory=True)
                    facts.update(stage='complete', complete=True)
                except BaseException as error:
                    facts['error'] = _error(error)
                    raise
                position += 1
                continue
            items = []
            while position < len(operations) and len(items) < 4:
                operation, path, expected, fields, kind = operations[position]
                if operation == 'directory':
                    break
                items.append((ordinal, path, expected, fields, kind))
                ordinal += 1
                position += 1
            _batch(state, items, lstat, partial)
        success = True
        return dict(status='PASS_METADATA_IDENTITIES_ONLY', source_files=record.source_count, runtime_files=8,
            directory_lstat_calls=partial['directory_lstat_returned'],
            file_lstat_calls=partial['file_lstat_returned'],
            total_lstat_calls=partial['directory_lstat_returned'] + partial['file_lstat_returned'],
            declared_source_bytes=record.source_bytes, source_identity_fields=list(original.SOURCE_FIELDS),
            runtime_identity_fields=list(original.RUNTIME_FIELDS), directory_cache_scope='CURRENT_PASS_ONLY',
            raw_sha256_verified=False, metadata_only=True, actual_authority=False, execution_ready=False)
    except BaseException as error:
        for field in ('attempted', 'returned'):
            files = partial['file_lstat_' + field]
            partial['total_lstat_' + field] = None if files is None else partial['directory_lstat_' + field] + files
        error.identity_threaded_partial = partial
        raise
    finally:
        with state['lock']:
            state['pass_active'] = False
            state['passes_completed' if success else 'passes_failed'] += 1


def describe():
    receipt = baseline.describe()
    receipt.update(schema=SCHEMA, candidate_only=True, production_wired=False,
        max_workers=4, maximum_batch_files=4,
        path_dispatch='os.lstat(str)', pathname_accessor_monkeypatch_equivalence=False,
        filesystem_operation_order_unchanged=False, per_file_two_read_order_preserved=True,
        directory_barriers_preserved=True, failure_selection='DECLARED_FILE_ORDINAL',
        speculative_later_file_observations_allowed=True, all_submitted_tasks_drained=True,
        worker_budget_callbacks=False, join_interruptible_deadline=False,
        thread_runtime_scope='EXPLICIT_OWNED_POOL', automatic_shutdown_retry=False,
        cpython_executor_private_thread_receipt=True, native_custody=False)
    return receipt
