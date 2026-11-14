"""E194 new CPU namespace correcting one harness error, with no task retry.

Frozen v1 ran 53 controls: 52 passed and one default exec lacked __file__.
Those original files and the overall FAIL remain immutable. This driver runs
only the corrected single control, then four previously unentered CPU cases.
It configures frozen CPU helpers for a new namespace, never GPU authority.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT/'logs/e194_owned_backend_cleanup_20261011_v2'
OLD = ROOT/'logs/e194_owned_backend_cleanup_20261011'
CORRECTED = 'tests.regression.development_sampling_full_backend_v3_checks'
EXPECTED_ERROR = ('test_default_import_and_cli_have_no_framework_or_file_work '
    '(tests.regression.development_sampling_full_backend_v2_checks.FullBackendChecks)')


def helpers():
    from assets import probe_development_sampling_cleanup_cpu_v1 as frozen
    frozen.OUT = OUT
    frozen.NEW = [
        'assets/probe_development_sampling_cleanup_cpu_v2.py',
        'tests/regression/development_sampling_full_backend_v3_checks.py',
        *[path for path in frozen.NEW if path not in (
            'assets/probe_development_sampling_cleanup_cpu_v2.py',
            'tests/regression/development_sampling_full_backend_v3_checks.py')]]
    frozen.TESTS = [CORRECTED]
    return frozen


def original_controls(frozen):
    value = json.loads((OLD/'control_receipt_v1.json').read_text())
    frozen.require(value['status'] == 'FAIL' and value['tests'] == 53 and value['failures'] == 0
        and value['errors'] == 1 and value['skipped'] == 0, 'Original 52 PASS/one harness ERROR must remain')
    lines = value['stdout'].splitlines()
    passed = [line[:-7] for line in lines if line.startswith('test_') and line.endswith(' ... ok')]
    errors = [line[:-10] for line in lines if line.startswith('test_') and line.endswith(' ... ERROR')]
    frozen.require(len(passed) == len(set(passed)) == 52 and errors == [EXPECTED_ERROR],
                   'Exact original successful controls and single default-harness error required')
    frozen.require('NameError: name \'__file__\' is not defined' in value['stdout'], 'Original error cause must join')
    frozen.require(not (OLD/'diagnostics_consumed_v1.json').exists()
        and not (OLD/'actual_outcome_v1.json').exists(), 'Original namespace must contain zero diagnostic dispatches')
    return value, passed


def prepare():
    frozen = helpers()
    frozen.require(not OUT.exists(), 'Fresh correction namespace only')
    value, passed = original_controls(frozen)
    baseline = json.loads((OLD/'preservation_baseline_v1.json').read_text())
    rows = {row['path']: row for row in baseline['protected_files']}
    for path in OLD.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            row = frozen.binding(path); rows[row['path']] = row
    for row in rows.values():
        frozen.require(frozen.binding(ROOT/row['path']) == row, 'Original failed attempt/history drift')
    original_protocol = json.loads((OLD/'protocol_v1.json').read_text())
    for row in original_protocol['source_bindings']+original_protocol['runtime_bindings']:
        frozen.require(frozen.binding(ROOT/row['path']) == row, 'Frozen original implementation changed')
    sources = [frozen.binding(ROOT/path) for path in frozen.NEW+frozen.FROZEN]
    OUT.mkdir()
    frozen.publish('preservation_baseline_v1.json', dict(schema='e194_correction_preservation_v1',
        protected_files=sorted(rows.values(), key=lambda row:row['path']),
        mutable_workbench_before=[frozen.binding(ROOT/path) for path in frozen.DOCS],
        formal_thesis_body=baseline['formal_thesis_body']))
    protocol = dict(original_protocol)
    protocol.update(schema='e194_cpu_cleanup_correction_protocol_v2', source_bindings=sources,
        original_overall_control_status='FAIL_ONE_HARNESS_ERROR', original_controls_passed=52,
        corrected_controls_to_run=1, original_controls_not_repeated=True,
        original_controls_binding=frozen.binding(OLD/'control_receipt_v1.json'),
        original_failed_namespace_diagnostics=0, original_passed_controls=passed)
    frozen.publish('protocol_v1.json', protocol)
    return dict(status='PREPARED_CORRECTED_HARNESS', protected_files=len(rows), source_files=len(sources))


def controls():
    frozen = helpers()
    result = frozen.controls()
    old, passed = original_controls(frozen)
    frozen.require(result['tests'] == 1 and result['status'] == 'PASS', 'Only one corrected control may run')
    union = dict(status='PASS_EFFECTIVE_53_DISTINCT_CONTROLS', original_overall_status=old['status'],
        original_controls_binding=frozen.binding(OLD/'control_receipt_v1.json'),
        original_passed_controls=passed, original_passed_count=52,
        corrected_control_binding=frozen.binding(OUT/'control_receipt_v1.json'),
        fresh_corrected_passed_count=1, effective_distinct_passed_count=53,
        prior_52_controls_rerun=False, original_failed_control_receipt_unchanged=True,
        actual_gpu_launches=0, native_dispatches=0, scientific_arrays_decoded=False)
    frozen.publish('control_union_receipt_v1.json', union)
    return dict(status=union['status'], original_passed=52, fresh_corrected=1, prior_52_rerun=False)


def run():
    frozen = helpers()
    frozen.require(frozen.load('control_union_receipt_v1.json')['status'] == 'PASS_EFFECTIVE_53_DISTINCT_CONTROLS',
                   'Original + corrected distinct control association required')
    return frozen.run()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(json.dumps(dict(status='DESCRIBE_ONLY_NO_IO', cpu_only=True,
            gpu_launches=0, optimizer_updates=0, physical_cuda_reclamation_verified=False), sort_keys=True))
        return 0
    if args not in (['--prepare'], ['--controls'], ['--run']):
        return 2
    sys.path.insert(0, str(ROOT))
    try:
        result = {'--prepare':prepare, '--controls':controls, '--run':run}[args[0]]()
        print(json.dumps(result, sort_keys=True))
        return 0
    except BaseException as error:
        if OUT.exists():
            frozen = helpers()
            name = args[0][2:]+'_failure_receipt_v1.json'
            if not (OUT/name).exists():
                frozen.publish(name, dict(status='FAIL_ORIGINAL_CORRECTION_ATTEMPT',
                    type=type(error).__name__, message=str(error)[:2048], automatic_retries=0))
        raise


if __name__ == '__main__':
    raise SystemExit(main())
