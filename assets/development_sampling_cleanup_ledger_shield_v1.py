"""Unwired callback shield for the original parent cleanup function.

Only failures of its error-ledger callback are isolated. The original function
keeps ownership checks, operation order and the one shared two-second horizon.
Other exceptions escaping that function remain failures with partial evidence;
this wrapper never certifies physical release or grants execution authority.
"""

SCHEMA = 'development_sampling_cleanup_ledger_shield_v1'


class CleanupAttempt:
    """One explicit wrapper invocation; this token grants no native authority."""
    __slots__ = ('_consumed',)

    def __init__(self):
        if type(self) is not CleanupAttempt or hasattr(self, '_consumed'):
            raise ValueError('One exact cleanup attempt constructor')
        self._consumed = False

    @property
    def consumed(self):
        return self._consumed


def _error(stage, error):
    try:
        message = str(error)[:1024]
    except BaseException:
        message = '<exception message unavailable>'
    return dict(stage=stage, type=type(error).__name__, message=message)


def describe():
    return dict(schema=SCHEMA, candidate_only=True, production_wired=False,
        scope='ORIGINAL_PARENT_CLEANUP_LEDGER_CALLBACK_FAILURE_ONLY',
        original_operation_order_preserved=True, original_cleanup_horizon_renewed=False,
        escaping_nonledger_exceptions_suppressed=False, physical_release_certified=False,
        wrapper_attempts_per_token=1, reentrant_same_token_allowed=False,
        native_calls=0, process_launches=0, model_calls=0, actual_authority=False)


def cleanup_with_guarded_ledger(original_cleanup, process, job, binding, closer,
                                remember, debug_pump=None, clock=None, descriptor=None, *, attempt):
    """Run the original cleanup once; preserve ledger failures as secondary facts.

    The caller's original execution failure is left untouched. Returned original
    cleanup facts and any ledger failures still require the caller's terminal
    review; a returned dictionary is not a successful cleanup certificate.
    """
    if type(attempt) is not CleanupAttempt or attempt._consumed:
        raise ValueError('Exact unused cleanup attempt; no reentry or retry')
    attempt._consumed = True
    partial = dict(schema=SCHEMA, original_invocation_attempted=False,
        original_cleanup_returned=False, original_cleanup_facts=None,
        first_observed_cleanup_failure=None, ledger_callback_attempts=0,
        ledger_callback_returned=0, ledger_callback_failure_facts=[],
        actual_authority=False, original_cleanup_horizon_renewed=False)

    def guarded_remember(stage, error):
        partial['ledger_callback_attempts'] += 1
        if partial['first_observed_cleanup_failure'] is None:
            partial['first_observed_cleanup_failure'] = _error(stage, error)
        try:
            remember(stage, error)
        except BaseException as ledger_error:
            partial['ledger_callback_failure_facts'].append(
                _error('cleanup_failure_ledger:' + str(stage), ledger_error))
        else:
            partial['ledger_callback_returned'] += 1

    try:
        if not callable(original_cleanup) or not callable(remember):
            raise ValueError('Explicit original cleanup and ledger callbacks required')
        partial['original_invocation_attempted'] = True
        facts = original_cleanup(process, job, binding, closer, guarded_remember,
            debug_pump=debug_pump, clock=clock, descriptor=descriptor)
        partial['original_cleanup_returned'] = True
        partial['original_cleanup_facts'] = facts
        if type(facts) is not dict:
            raise ValueError('Original cleanup must return its observation dictionary')
        result = dict(facts)
        result['ledger_shield'] = dict(partial)
        result['ledger_shield_status'] = ('RETURNED_WITH_LEDGER_FAILURES'
            if partial['ledger_callback_failure_facts'] else 'RETURNED_CLEANUP_FACTS')
        return result
    except BaseException as error:
        if not hasattr(error, 'cleanup_ledger_shield_partial'):
            error.cleanup_ledger_shield_partial = partial
        raise
