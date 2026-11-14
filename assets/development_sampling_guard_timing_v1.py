"""Pure metadata adapter for existing guard operations, with explicit endpoints.

Every call owns a fresh bounded collector. Timing is diagnostic only: it never
adds QPC samples, retries an operation, retains operation values or certifies a
native release. The caller applies any diagnostic-health veto after its original
operation has returned. Synchronous parent and child intervals are inclusive.
"""

from assets.development_sampling_diagnostic_spans_v1 import SpanCollector

SCHEMA = 'development_sampling_guard_timing_v1'
RAW_WINDOW = 64
STAGE_IDS = (
    'worker_check_total', 'worker_qpc_before', 'worker_identity',
    'owner_process_observer', 'worker_process_observer', 'in_job',
    'singleton_total', 'singleton_budget', 'singleton_member_query',
    'singleton_wait', 'query_flags', 'worker_RSS', 'worker_export',
    'worker_qpc_after', 'worker_STOP', 'parent_check_total',
    'outer_watchdog_check_total', 'parent_cleanup_total', 'outer_cleanup_total',
)


class GuardTimingDiagnosticError(ValueError):
    pass


def _type_label(error):
    try:
        value = type(error).__name__
        return value[:160] if type(value) is str else 'UNKNOWN_EXCEPTION_TYPE'
    except BaseException:
        return 'UNKNOWN_EXCEPTION_TYPE'


def _require(value, message):
    if not value:
        raise GuardTimingDiagnosticError(message)


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', stage_ids=list(STAGE_IDS),
        raw_window=RAW_WINDOW, raw_window_is_complete_API_ledger=False,
        raw_window_order='OBSERVATION_COMPLETION_ORDER', constructor_calls_timer=False,
        fresh_span_collector_per_observation=True, critical=True,
        returned_facts_retained=False, native_handles_retained=False,
        operation_retry_allowed=False, diagnostic_failures_are_secondary=True,
        original_operation_exception_identity_preserved=True,
        failed_elapsed_is_unknown=True, same_stage_complete_elapsed_sum_only=True,
        inclusive_parent_child_intervals=True, parent_child_sums_are_additive=False,
        concurrent_observations_supported=False, execution_deadline_authority=False,
        original_QPC_samples_added=0, entry_samples_added=0, native_calls=0,
        physical_release_certified=False, production_wired=False)


class GuardTiming:
    """Caller-serial and synchronously nested; no concurrent-use authority."""
    def __init__(self, timer):
        _require(callable(timer), 'Explicit diagnostic timer callback')
        self._timer = timer
        self._stage_stats = {stage: dict(attempts=0, returned=0, completed=0,
            unknown=0, complete_elapsed_sum_ns=0) for stage in STAGE_IDS}
        self._raw_timing = []
        self._observe_attempts = 0
        self._unclassified_attempts = 0
        self._diagnostic_healthy = True
        self._first_diagnostic_failure = None
        self._diagnostic_failure_count = 0
        self._diagnostic_recording_failure_count = 0
        self._raw_rows_dropped = 0

    def _note(self, event, error, span_id, stage, *, count=1, type_label=None):
        self._diagnostic_healthy = False
        self._diagnostic_failure_count += count
        if self._first_diagnostic_failure is None:
            self._first_diagnostic_failure = dict(event=event, span_id=span_id,
                stage_id=stage if type(stage) is str and stage in STAGE_IDS else '<invalid>',
                type=_type_label(error) if type_label is None else type_label,
                diagnostic_only=True)

    def _safe_note(self, event, error, span_id, stage, *, count=1, type_label=None):
        try:
            self._note(event, error, span_id, stage, count=count, type_label=type_label)
        except BaseException:
            # A failed recorder cannot become a cause of operation suppression.
            self._diagnostic_healthy = False
            self._diagnostic_recording_failure_count += 1
            self._diagnostic_failure_count += 1

    def _begin(self, stage, parent):
        self._observe_attempts += 1
        span_id = self._observe_attempts
        valid = type(stage) is str and stage in STAGE_IDS
        if valid:
            self._stage_stats[stage]['attempts'] += 1
        else:
            self._unclassified_attempts += 1
        _require(valid and (parent is None or type(parent) is str and parent in STAGE_IDS),
            'Closed guard timing stage and parent labels')
        return dict(span_id=span_id, stage_id=stage, parent_span_id=parent,
            operation_attempted=False, operation_returned=False, failure_type=None,
            diagnostic_start_ns=None, diagnostic_end_ns=None, elapsed_ns=None,
            elapsed_ns_known=False, complete=False, diagnostic_healthy=True,
            recording_known=False)

    def _capture(self, collector, attempted, returned, failed):
        value = collector.receipt()
        _require(type(value) is dict and type(value.get('rows')) is list
            and len(value['rows']) == 1, 'One fresh collector metadata row')
        count = value.get('diagnostic_failure_count')
        _require(type(count) is int and count >= 0
            and type(value.get('metadata_recording_healthy')) is bool,
            'Known diagnostic collector counters')
        row = value['rows'][0]
        _require(type(row) is dict and row.get('operation_attempted') is attempted
            and row.get('operation_returned') is returned,
            'Collector operation facts agree with once callback')
        for key in ('complete', 'elapsed_ns_known', 'recording_known'):
            _require(type(row.get(key)) is bool, 'Exact collector metadata flags')
        start, end, elapsed = (row.get('diagnostic_start_ns'),
            row.get('diagnostic_end_ns'), row.get('elapsed_ns'))
        _require(all(item is None or type(item) is int and item >= 0
            for item in (start, end, elapsed)), 'JSON-safe endpoint metadata')
        healthy = count == 0 and value['metadata_recording_healthy'] and row['recording_known']
        if not failed and returned and healthy:
            _require(row['complete'] and row['elapsed_ns_known'],
                'Successful healthy collector supplies a complete interval')
        complete = (not failed and returned and healthy and row['complete']
            and row['elapsed_ns_known'])
        if complete:
            _require(start is not None and end is not None and end >= start
                and elapsed == end - start, 'Known complete diagnostic interval')
        else:
            _require(elapsed is None and row['elapsed_ns_known'] is False,
                'Failed or incomplete interval stays unknown')
        first_type = 'GuardTimingDiagnosticError'
        failures = value.get('diagnostic_failures')
        if count and type(failures) is list and failures:
            first = failures[0]
            if type(first) is dict and type(first.get('type')) is str:
                first_type = first['type'][:160]
        return dict(diagnostic_start_ns=start, diagnostic_end_ns=end,
            elapsed_ns=elapsed if complete else None, elapsed_ns_known=bool(complete),
            complete=bool(complete), diagnostic_healthy=bool(healthy),
            recording_known=row['recording_known']), count, first_type

    def _record(self, row):
        # Prepare replacement metadata before committing. A interrupted recorder
        # is a diagnostic failure, never permission to retry the original call.
        stats = {stage: dict(values) for stage, values in self._stage_stats.items()}
        if row['stage_id'] in stats:
            stage = stats[row['stage_id']]
            stage['returned'] += int(row['operation_returned'])
            if row['complete']:
                stage['completed'] += 1
                stage['complete_elapsed_sum_ns'] += row['elapsed_ns']
            else:
                stage['unknown'] += 1
        rows = self._raw_timing + [dict(row)]
        dropped = max(0, len(rows) - RAW_WINDOW)
        self._stage_stats = stats
        self._raw_timing = rows[-RAW_WINDOW:]
        self._raw_rows_dropped += dropped

    def observe(self, stage, parent, operation):
        """Return the original value or raise its exact error; never retry it.

        A collector or recorder fault is retained as diagnostic metadata. This
        adapter completes the original operation once before the caller can
        apply its separate diagnostic-health veto. No native gate is added.
        """
        attempted = returned = repeated = False
        facts = primary = collector = row = None
        diagnostics_before = self._diagnostic_failure_count
        span_id = None

        def original_once():
            nonlocal attempted, returned, repeated, facts, primary
            if attempted:
                repeated = True
                raise GuardTimingDiagnosticError('Diagnostic collector attempted operation replay')
            attempted = True
            try:
                facts = operation()
            except BaseException as error:
                primary = error
                raise
            returned = True
            return facts

        try:
            row = self._begin(stage, parent)
            span_id = row['span_id']
        except BaseException as error:
            self._safe_note('observation_begin', error, span_id, stage)
        try:
            collector = SpanCollector(self._timer)
        except BaseException as error:
            self._safe_note('collector_creation', error, span_id, stage)
        if collector is not None:
            try:
                collector.observe(stage, parent, original_once,
                    lambda value: None, critical=True)
            except BaseException as error:
                if primary is None or error is not primary:
                    self._safe_note('collector_observation', error, span_id, stage)
            if not attempted:
                self._safe_note('collector_missing_operation',
                    GuardTimingDiagnosticError('Collector did not invoke original operation'), span_id, stage)
        if not attempted:
            try:
                original_once()
            except BaseException:
                # The once closure owns the exact original primary object.
                pass
        if repeated:
            self._safe_note('collector_repeated_operation',
                GuardTimingDiagnosticError('Operation replay refused'), span_id, stage)
        if collector is not None:
            try:
                captured, count, first_type = self._capture(collector, attempted, returned, primary is not None)
                if row is not None:
                    row.update(captured)
                if not captured['diagnostic_healthy']:
                    self._safe_note('collector_diagnostic', None, span_id, stage,
                        count=max(1, count), type_label=first_type)
            except BaseException as error:
                self._safe_note('collector_capture', error, span_id, stage)
        if row is not None:
            try:
                row.update(operation_attempted=attempted, operation_returned=returned,
                    failure_type=None if primary is None else _type_label(primary))
                if primary is not None or self._diagnostic_failure_count != diagnostics_before:
                    row.update(complete=False, elapsed_ns=None, elapsed_ns_known=False)
                row['diagnostic_healthy'] = self._diagnostic_failure_count == diagnostics_before
                self._record(row)
            except BaseException as error:
                self._safe_note('timing_record', error, span_id, stage)
        if primary is not None:
            raise primary
        return facts

    def receipt(self):
        # All persistent values were constructed locally from closed labels,
        # exact counters, flags and endpoints. Foreign facts/errors are absent.
        return dict(schema=SCHEMA, diagnostic_healthy=self._diagnostic_healthy,
            first_diagnostic_failure=None if self._first_diagnostic_failure is None
                else dict(self._first_diagnostic_failure),
            diagnostic_failure_count=self._diagnostic_failure_count,
            diagnostic_recording_failure_count=self._diagnostic_recording_failure_count,
            observation_attempts=self._observe_attempts,
            unclassified_attempts=self._unclassified_attempts,
            stage_ids=list(STAGE_IDS), stage_stats={stage: dict(values)
                for stage, values in self._stage_stats.items()},
            raw_window=RAW_WINDOW, raw_timing=[dict(row) for row in self._raw_timing],
            raw_rows_retained=len(self._raw_timing), raw_rows_dropped=self._raw_rows_dropped,
            raw_window_is_complete_API_ledger=False,
            raw_window_order='OBSERVATION_COMPLETION_ORDER',
            returned_facts_retained=False, native_handles_retained=False,
            same_stage_complete_elapsed_sum_only=True,
            inclusive_parent_child_intervals=True, parent_child_sums_are_additive=False,
            concurrent_observations_supported=False, execution_deadline_authority=False,
            original_QPC_samples_added=0, entry_samples_added=0,
            physical_release_certified=False)
