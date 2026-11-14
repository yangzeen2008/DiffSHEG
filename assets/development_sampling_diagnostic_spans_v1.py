"""Pure, bounded diagnostic intervals with explicit caller-supplied endpoints.

There is no I/O, clock construction, native API, or execution authority here.
Critical cleanup always runs once despite timing/recording failure. Original
operation/validation exceptions win; metadata cannot certify resource release.
"""

SCHEMA = 'development_sampling_diagnostic_spans_v1'
ROW_CAP = 128
DIAGNOSTIC_FAILURE_CAP = 128


class SpanContractError(ValueError):
    pass


class SpanCapacityError(SpanContractError):
    pass


def _require(value, message):
    if not value:
        raise SpanContractError(message)


def _failure_type(error):
    try:
        value = type(error).__name__
        return value[:160] if type(value) is str else 'UNKNOWN_EXCEPTION_TYPE'
    except BaseException:
        return 'UNKNOWN_EXCEPTION_TYPE'


def _copy_metadata(value):
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is list:
        return [_copy_metadata(item) for item in value]
    if type(value) is dict:
        return {key: _copy_metadata(item) for key, item in value.items()}
    raise SpanContractError('Timing receipt contains no operation objects')


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', row_cap=ROW_CAP,
        diagnostic_failure_cap=DIAGNOSTIC_FAILURE_CAP, explicit_timer_required=True,
        constructor_calls_timer=False, receipt_contains_operation_facts=False,
        critical_operations_blocked_by_diagnostics=False,
        failed_elapsed_is_unknown=True, inclusive_parent_child_intervals=True,
        intervals_are_additive=False, execution_deadline_authority=False,
        native_calls=0, process_launches=0, actual_handles_created=False,
        entry_samples_added=0, original_QPC_samples_added=0,
        physical_release_certified=False, production_wired=False)


class SpanCollector:
    """Caller-serial or synchronously nested intervals; no thread-safety claim."""
    def __init__(self, timer):
        _require(callable(timer), 'Explicit diagnostic timer callback')
        self._timer = timer
        self._rows = []
        self._diagnostic_failures = []
        self._failed_row_ids = set()
        self._recording_rows_unknown = False
        self._span_attempts = 0
        self._operation_attempts = self._operations_returned = 0
        self._validator_attempts = self._validators_returned = 0
        self._capacity_rejections = self._dropped_critical_rows = 0
        self._diagnostic_failure_count = self._diagnostic_failures_dropped = 0
        self._recording_failure_count = 0

    def _diagnostic(self, stage, error, span_id, *, recording=False):
        # Only bounded type labels persist. Never retain a foreign exception,
        # operation value, native handle object or caller-supplied validator.
        self._diagnostic_failure_count += 1
        if recording:
            self._recording_failure_count += 1
            self._mark_failed(span_id)
        try:
            if len(self._diagnostic_failures) < DIAGNOSTIC_FAILURE_CAP:
                self._diagnostic_failures.append(dict(stage=stage, span_id=span_id,
                    type=_failure_type(error), diagnostic_only=True))
            else:
                self._diagnostic_failures_dropped += 1
        except BaseException:
            self._diagnostic_failures_dropped += 1
            self._recording_failure_count += 1
            self._mark_failed(span_id)

    def _mark_failed(self, span_id):
        try:
            if any(type(row) is dict and row.get('span_id') == span_id for row in self._rows):
                self._failed_row_ids.add(span_id)
        except BaseException:
            self._recording_rows_unknown = True

    def _note(self, stage, error, span_id, *, recording=False):
        try:
            self._diagnostic(stage, error, span_id, recording=recording)
        except BaseException:
            # Even the diagnostic recorder cannot prevent critical cleanup.
            self._recording_rows_unknown = True
            try:
                self._recording_failure_count += 1
            except BaseException:
                pass

    def _reserve(self, row):
        if len(self._rows) >= ROW_CAP:
            return False
        self._rows.append(row)
        return True

    def _update(self, row, values):
        row.update(values)

    def _safe_update(self, row, values, span_id):
        try:
            self._update(row, values)
        except BaseException as error:
            self._note('record_update', error, span_id, recording=True)

    def _attach(self, error, partial, span_id):
        # The owner of the exception owns this original-value reference. It is
        # deliberately absent from persistent collector rows and receipt().
        try:
            if not hasattr(error, 'diagnostic_span_partial'):
                error.diagnostic_span_partial = partial
            if not hasattr(error, 'diagnostic_span_partials'):
                error.diagnostic_span_partials = []
            if type(error.diagnostic_span_partials) is list and len(error.diagnostic_span_partials) < ROW_CAP:
                error.diagnostic_span_partials.append(partial)
            else:
                error.diagnostic_span_partials_truncated = True
        except BaseException as attachment_error:
            self._note('exception_partial_attachment', attachment_error, span_id, recording=True)

    def observe(self, stage, parent, operation, validate, *, critical=False):
        """Return the original value; diagnostics never retry an operation.

        Normal capacity/start failures veto before operation. For critical
        cleanup they are secondary and operation plus validator still run once.
        Validation precedes the end endpoint, including a validation veto.
        Failure of that endpoint cannot replace the original primary exception.
        """
        _require(type(critical) is bool, 'Exact critical-cleanup flag')
        _require(callable(operation), 'Explicit original operation callback')
        self._span_attempts += 1
        span_id = self._span_attempts
        diagnostics_before = self._diagnostic_failure_count
        row = dict(span_id=span_id, stage_id=stage if type(stage) is str and 0 < len(stage) <= 160 else '<invalid>',
            parent_span_id=parent if type(parent) is str and 0 < len(parent) <= 160 else None, critical=critical,
            entered=False, operation_attempted=False, operation_returned=False,
            validation_attempted=False, validation_passed=False, diagnostic_start_ns=None,
            diagnostic_end_ns=None, elapsed_ns=None, elapsed_ns_known=False,
            complete=False, failure_type=None, diagnostic_failure_count=0,
            recording_known=False, raw_operation_facts_retained=False)
        facts = None
        returned = validation_attempted = validated = attempted = False
        start = end = None
        primary = first_diagnostic = None
        recorded = False
        capacity_handled = False
        try:
            _require(type(stage) is str and 0 < len(stage) <= 160
                and (parent is None or type(parent) is str and 0 < len(parent) <= 160),
                'Bounded diagnostic stage and parent labels')
            _require(callable(validate), 'Explicit original validator callback')
        except BaseException as error:
            self._note('span_contract', error, span_id)
            first_diagnostic = error
            if not critical:
                self._attach(error, dict(row, operation_facts=None), span_id)
                raise
        try:
            recorded = self._reserve(row)
            if not recorded:
                capacity_handled = True
                error = SpanCapacityError('Bounded diagnostic row capacity exhausted')
                self._note('row_capacity', error, span_id)
                if critical:
                    self._dropped_critical_rows += 1
                    if first_diagnostic is None:
                        first_diagnostic = error
                else:
                    self._capacity_rejections += 1
                    raise error
        except BaseException as error:
            if not capacity_handled:
                self._note('record_reserve', error, span_id, recording=True)
                if critical:
                    self._dropped_critical_rows += 1
                if first_diagnostic is None:
                    first_diagnostic = error
            if not critical:
                self._attach(error, dict(row, operation_facts=None), span_id)
                raise
        try:
            value = self._timer()
            _require(type(value) is int and value >= 0, 'Known nonnegative diagnostic start endpoint')
            start = value
        except BaseException as error:
            self._note('diagnostic_start', error, span_id)
            if first_diagnostic is None:
                first_diagnostic = error
        if first_diagnostic is None or critical:
            attempted = True
            self._operation_attempts += 1
            try:
                facts = operation()
                returned = True
                self._operations_returned += 1
            except BaseException as error:
                primary = error
            if returned:
                validation_attempted = True
                self._validator_attempts += 1
                try:
                    validate(facts)
                    validated = True
                    self._validators_returned += 1
                except BaseException as error:
                    primary = error
            try:
                value = self._timer()
                _require(type(value) is int and value >= 0, 'Known nonnegative diagnostic end endpoint')
                end = value
                _require(start is not None and end >= start, 'Known nonregressing diagnostic interval')
            except BaseException as error:
                self._note('diagnostic_end', error, span_id)
                if first_diagnostic is None:
                    first_diagnostic = error
        diagnostic_count = self._diagnostic_failure_count - diagnostics_before
        complete = (primary is None and recorded and returned and validated
            and diagnostic_count == 0 and span_id not in self._failed_row_ids and not self._recording_rows_unknown)
        metadata = dict(entered=start is not None, operation_attempted=attempted,
            operation_returned=returned, validation_attempted=validation_attempted,
            validation_passed=validated, diagnostic_start_ns=start, diagnostic_end_ns=end,
            elapsed_ns=end-start if complete else None, elapsed_ns_known=bool(complete),
            complete=bool(complete), failure_type=None if primary is None else _failure_type(primary),
            diagnostic_failure_count=diagnostic_count,
            recording_known=recorded and span_id not in self._failed_row_ids and not self._recording_rows_unknown)
        self._safe_update(row, metadata, span_id)
        metadata['diagnostic_failure_count'] = self._diagnostic_failure_count - diagnostics_before
        if span_id in self._failed_row_ids or self._recording_rows_unknown:
            metadata.update(complete=False, elapsed_ns=None, elapsed_ns_known=False, recording_known=False)
        partial = dict(row, **metadata, operation_facts=facts)
        if primary is not None:
            self._attach(primary, partial, span_id)
            raise primary
        if first_diagnostic is not None and not critical:
            self._attach(first_diagnostic, partial, span_id)
            raise first_diagnostic
        return facts

    def receipt(self):
        rows = []
        for original in self._rows:
            row = _copy_metadata(original)
            if row['span_id'] in self._failed_row_ids or self._recording_rows_unknown:
                row.update(operation_attempted=None, operation_returned=None,
                    validation_attempted=None, validation_passed=None, complete=False,
                    elapsed_ns=None, elapsed_ns_known=False, recording_known=False,
                    diagnostic_failure_count=None)
            rows.append(row)
        complete = (bool(rows) and all(row['complete'] for row in rows)
            and self._diagnostic_failure_count == 0 and self._dropped_critical_rows == 0
            and self._recording_failure_count == 0 and not self._recording_rows_unknown)
        return dict(schema=SCHEMA, row_cap=ROW_CAP, recorded_rows=len(rows), rows=rows,
            span_attempts=self._span_attempts, operation_attempts=self._operation_attempts,
            operations_returned=self._operations_returned, validator_attempts=self._validator_attempts,
            validators_returned=self._validators_returned, capacity_rejections=self._capacity_rejections,
            dropped_critical_rows=self._dropped_critical_rows, diagnostic_failure_count=self._diagnostic_failure_count,
            diagnostic_failure_cap=DIAGNOSTIC_FAILURE_CAP,
            diagnostic_failures=_copy_metadata(self._diagnostic_failures),
            diagnostic_failures_dropped=self._diagnostic_failures_dropped,
            recording_failure_count=self._recording_failure_count,
            failed_row_ids_retained=len(self._failed_row_ids), recording_rows_unknown=self._recording_rows_unknown,
            diagnostic_status='COMPLETE_RECORDED_SPANS' if complete else 'INCOMPLETE_DIAGNOSTIC_SPANS',
            diagnostic_complete=bool(complete),
            metadata_recording_healthy=self._recording_failure_count == 0 and not self._recording_rows_unknown,
            raw_operation_facts_retained=False, inclusive_parent_child_intervals=True,
            intervals_are_additive=False, execution_deadline_authority=False,
            original_QPC_samples_added=0, entry_samples_added=0, physical_release_certified=False)
