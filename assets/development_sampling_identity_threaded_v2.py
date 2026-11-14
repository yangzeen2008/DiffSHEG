"""CPU-only identity candidate with directory barriers and four-file batches.

The V1 compiler and field/rejection rules are retained. File observations are
reordered across a batch: declared-order error selection is not sequential or
instantaneous filesystem equivalence. Only declarations and owned threads are
reused; stat results and task results are not cached across passes. Joining and
shutdown are not interruptible deadlines or native custody/Job mechanisms.
Submit failure may leave unreturned work: its counts/completion remain unknown,
the pool is poisoned, and only the one owned shutdown closes thread custody.
"""
from concurrent.futures import ThreadPoolExecutor
import os
import threading
import weakref

from assets import development_sampling_identity_plan_v1 as baseline

original = baseline.original
SCHEMA = 'development_sampling_identity_threaded_v2'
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
        poisoned=state['poisoned'], close_required=state['close_required'],
        possible_unreturned_submissions=state['possible_unreturned_submissions'],
        final_custody_closed=state['final_custody_closed'],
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
            readiness_tasks_completed=0, shutdown_returned=False, poisoned=False,
            close_required=False, possible_unreturned_submissions=0, final_custody_closed=False)
        _pools[self] = state
        release = threading.Event()
        futures = []
        try:
            state['executor'] = ThreadPoolExecutor(max_workers=4,
                thread_name_prefix='identity-threaded-v2')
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
                state['close_required'] = True
                try:
                    state['executor'].shutdown(wait=True)
                    state['shutdown_returned'] = True
                    original._require(not any(thread.is_alive()
                        for thread in tuple(state['executor']._threads)),
                        'Owned shutdown returned with live file workers')
                    state['closed'] = True
                    state['final_custody_closed'] = True
                    state['close_required'] = False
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
            state['close_required'] = True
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
            state['final_custody_closed'] = True
            state['close_required'] = False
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


def _poison(state, partial):
    partial['file_lstat_attempted'] = partial['file_lstat_returned'] = None
    partial['drained'] = None
    with state['lock']:
        state['poisoned'] = state['close_required'] = True


def _register_future(futures, item, future, batch, partial):
    futures.append((item, future))
    batch['submitted'].append(item[0])
    partial['submitted_task_ordinals'].append(item[0])


def _finish_batch(futures, batch, partial, errors):
    batch['returned_futures_drained'] = all(future.done() for _, future in futures)
    batch['drained'] = None if batch['possibly_unreturned_task'] is not None else batch['returned_futures_drained']
    partial['returned_futures_drained'] = all(value['returned_futures_drained'] for value in partial['batches'])
    partial['drained'] = None if partial['possible_unreturned_task'] else partial['returned_futures_drained']
    if errors:
        errors.sort(key=lambda value: value[0])
        partial['primary_ordinal'] = errors[0][0]
        partial['secondary_errors'].extend(dict(ordinal=ordinal, error=_error(error))
                                            for ordinal, error in errors[1:])
    partial['failure_selection_complete'] = True
    batch['aggregation_complete'] = True


def _batch_body(state, items, lstat, partial, futures, errors, batch):
    for item in items:
        try:
            future = state['executor'].submit(_file, item, lstat)
            _register_future(futures, item, future, batch, partial)
        except BaseException as error:
            facts = dict(ordinal=item[0], error=_error(error), task_possible=True)
            batch['submission_failure'] = facts
            batch['possibly_unreturned_task'] = dict(ordinal=item[0], path=item[1], kind=item[4],
                attempted=None, returned=None, completion=None, result_counts_known=False)
            partial['possible_unreturned_task'] = True
            _poison(state, partial)
            with state['lock']:
                state['possible_unreturned_submissions'] += 1
            errors.append((item[0], error))
            break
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
    _finish_batch(futures, batch, partial, errors)
    if errors:
        raise errors[0][1]


def _batch(state, items, lstat, partial):
    futures, errors = [], []
    batch = dict(ordinals=[item[0] for item in items], submitted=[], tasks=[],
        submission_failure=None, join_errors=[], drained=False, aggregation_complete=False,
        returned_futures_drained=False, possibly_unreturned_task=None)
    partial['drained'] = partial['returned_futures_drained'] = False
    partial['failure_selection_complete'] = False
    try:
        partial['batches'].append(batch)
        _batch_body(state, items, lstat, partial, futures, errors, batch)
    except BaseException as error:
        if not batch['aggregation_complete']:
            _poison(state, partial)
            batch['drained'] = None
            batch['boundary_failure'] = _error(error)
            partial['primary_ordinal'] = None
            partial['failure_selection_complete'] = False
            try:
                for _, future in futures:
                    while not future.done():
                        try:
                            future.result()
                        except BaseException:
                            if future.done():
                                break
                batch['returned_futures_drained'] = all(future.done() for _, future in futures)
                partial['returned_futures_drained'] = all(
                    value['returned_futures_drained'] for value in partial['batches'])
            except BaseException:
                batch['returned_futures_drained'] = partial['returned_futures_drained'] = None
        raise


def check_plan(plan, *, pool):
    """Fresh observations; directory barriers and drained batches of at most four."""
    record = baseline._registered(plan)
    state = _pool(pool)
    with state['lock']:
        original._require(not state['close_attempted'] and not state['closed'], 'FilePool is closed')
        original._require(not state['poisoned'] and not state['close_required'], 'Poisoned FilePool requires owned close')
        original._require(not state['pass_active'], 'Concurrent identity passes are forbidden')
        state['pass_active'] = True
        state['passes_started'] += 1
    partial = dict(schema=SCHEMA, directory_lstat_attempted=0, directory_lstat_returned=0,
        file_lstat_attempted=0, file_lstat_returned=0, file_lstat_attempted_known=0,
        file_lstat_returned_known=0, directory_operations=[], batches=[],
        submitted_task_ordinals=[], future_results_completed=0, primary_ordinal=None,
        secondary_errors=[], drained=True, returned_futures_drained=True,
        possible_unreturned_task=False, filesystem_operation_order_unchanged=False,
        failure_selection_complete=False,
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
        speculative_later_file_observations_allowed=True, registered_future_drain_attempted=True,
        registered_future_completion='OBSERVED_DONE_OR_UNKNOWN_REQUIRES_CLOSE',
        all_returned_futures_drained_unconditionally=False,
        submit_failure_unreturned_task_execution_and_counts='UNKNOWN_EVEN_AFTER_THREAD_CLOSURE',
        submit_failure_final_custody_requires='SHUTDOWN_RETURNED_AND_NO_LIVE_THREADS',
        submit_failure_poisoned_pool=True, subsequent_pass_after_submit_failure=False,
        incomplete_batch_bookkeeping_poisoned_pool=True,
        worker_budget_callbacks=False, join_interruptible_deadline=False,
        thread_runtime_scope='EXPLICIT_OWNED_POOL', automatic_shutdown_retry=False,
        cpython_executor_private_thread_receipt=True, native_custody=False)
    return receipt
