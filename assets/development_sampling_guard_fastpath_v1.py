"""Explicit candidate guard components; no Job, deadline or execution authority.

Compilation retains immutable declarations only. Calls observe all identities,
the requested process and export sizes anew. These components do not replace
QPC, STOP, native owner/worker matching, Job membership, handle flags, raw SHA
custody or caps of the original supervisor. Python globals are trusted here;
the opaque plan is an interface boundary rather than a Python sandbox.
"""
from pathlib import Path
import weakref

SCHEMA = 'development_sampling_guard_fastpath_v1'
_KEY = object()
_PLANS = weakref.WeakKeyDictionary()


def _require(ok, message):
    if not ok:
        raise ValueError(message)


class GuardPlan:
    __slots__ = ('__weakref__',)

    def __new__(cls, key=None):
        _require(cls is GuardPlan and key is _KEY, 'Only explicit candidate plan compilation')
        return super().__new__(cls)


def compile_guard(source_rows, runtime_files, *, root, export_directory):
    """Pure declaration preparation; neither metadata nor process is observed."""
    from assets import development_sampling_identity_plan_v1 as identities
    _require(type(root) in (str, type(Path())), 'Plain absolute root declaration')
    _require(type(export_directory) in (str, type(Path())), 'Plain export path declaration')
    root, directory = Path(root), Path(export_directory)
    _require(root.is_absolute() and directory.is_absolute()
             and '..' not in root.parts and '..' not in directory.parts,
             'Absolute lexical paths without parent traversal')
    _require(directory != root and root in directory.parents, 'Export declaration inside explicit root')
    plan = identities.compile_plan(source_rows, runtime_files, root=root)
    result = GuardPlan(_KEY)
    _PLANS[result] = (plan, directory)
    return result


def check_components(plan, psutil, api, pid, *, handle=None):
    """Fresh candidate observations only; caller retains all original native gates."""
    _require(type(plan) is GuardPlan and plan in _PLANS, 'Exact compiled candidate guard plan')
    _require(type(pid) is int and 0 < pid <= 0xffffffff, 'Explicit positive DWORD process PID')
    from assets import development_sampling_identity_plan_v1 as identities
    from assets import development_sampling_process_observer_v1 as processes
    from assets import development_sampling_export_size_v1 as exports
    identity_plan, directory = _PLANS[plan]
    facts = dict(schema=SCHEMA, status='FAIL_CANDIDATE_COMPONENTS', identities=None,
                 process_identity=None, process_query_receipt=None, argv=None, rss_bytes=None, export_bytes=None,
                 actual_authority=False, production_wired=False,
                 raw_sha256_verified=False, qpc_or_stop_or_job_checked=False,
                 directory_policy='ONE_CALL_FIRST_USE_ONLY_NOT_STRICT_OLD_EQUIVALENCE')
    try:
        facts['identities'] = identities.check_plan(identity_plan)
        (observed, argv, rss), query_receipt = processes.observe_process_with_receipt(psutil, api, pid, handle=handle)
        facts.update(process_identity=observed, process_query_receipt=query_receipt, argv=argv, rss_bytes=rss)
        facts['export_bytes'] = exports.export_bytes(directory)
        _require(type(facts['export_bytes']) is int and facts['export_bytes'] >= 0,
                 'Nonnegative fresh export byte observation')
        facts['status'] = 'PASS_CANDIDATE_COMPONENTS_ONLY'
        return facts
    except BaseException as error:
        error.guard_fastpath_partial_receipt = facts
        raise


def describe():
    return dict(schema=SCHEMA, actual_authority=False, production_wired=False,
                persistent_observation_cache=False, declarations_compiled_only=True,
                raw_sha256_verified=False, qpc_or_stop_or_job_checked=False,
                gpu_queries=0, model_calls=0, process_launches=0,
                directory_policy_equivalent_to_old=False)
