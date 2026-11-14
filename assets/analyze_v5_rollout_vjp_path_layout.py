"""JSON-only E163 failure layout triage; no raw arrays or model execution.

Groups are parameter-name prefixes, not operator identities.  The 30-second
wall budget is cooperative, checked around parsing, validation and output.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_HELPER = ROOT / 'logs/rollout_component_diagnostic_remote_20261011/summarize_component_review.py'
SUMMARY_HELPER_SHA256 = 'd21c0cdc3aa1b0b8acc5bdf5845f29afe3d1e99576bc02f3b9bbe895830d6562'
PROTOCOL_SHA256 = '2b651b181f1b9988dae8a5960345e0f7f437c9452b16325de820dc00c496101c'
MANIFEST_SHA256 = '20d78d7af9d5ba59a860822a0a31392dcbc0691aee94363f58566faff200a988'
REVIEW_SHA256 = '54893f704196a40cc7ea43eea6feef2e1b5db6fe0f86284188f3ed72e7f867f4'
LAYOUT_SHA256 = 'b8dbf7cee281baa541087caa5d47d85398bb21d676d23383c78367d7448df22e'
EXPECTED_PARAMETERS, EXPECTED_COORDINATES = 552, 156042224
EXPECTED_FAILED_COORDINATES, EXPECTED_FAILED_PARAMETERS = 154961, 416
MAX_INPUT_BYTES, MAX_OUTPUT_BYTES, MAX_WALL_SECONDS = 16 << 20, 256 << 10, 30
INTERVALS = ('combined_to_exact_sum_interval', 'fresh_to_exact_sum_interval')
PARTITIONS = ('definitely_exceeds_fresh_allowance', 'within_fresh_allowance', 'uncertain')
NAME_RE = re.compile(r'[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*\Z')
_clock = time.monotonic


class LayoutTriageError(ValueError):
    pass


def _require(condition, message):
    if not condition:
        raise LayoutTriageError(message)


class _Budget:
    def __init__(self, callback=None):
        self.started = _clock()
        self.callback = callback
        self.ticks = 0

    def check(self):
        _require(_clock() - self.started <= MAX_WALL_SECONDS,
                 'Cooperative 30-second layout budget exceeded')
        if self.callback is not None:
            self.callback()

    def tick(self):
        self.ticks += 1
        if self.ticks % 256 == 0:
            self.check()


@lru_cache(maxsize=1)
def _readonly_helper_code():
    source = SUMMARY_HELPER.read_bytes()
    _require(hashlib.sha256(source).hexdigest() == SUMMARY_HELPER_SHA256,
             'Read-only summary helper identity differs')
    return compile(source, str(SUMMARY_HELPER), 'exec')


def _summary_helper():
    spec = importlib.util.spec_from_file_location('e163_layout_readonly_summary', SUMMARY_HELPER)
    module = importlib.util.module_from_spec(spec)
    # Execute hashed bytes in a fresh private namespace for every validation.
    exec(_readonly_helper_code(), module.__dict__)
    return module


class _ValidationClock:
    def __init__(self, budget):
        self.budget = budget

    def monotonic(self):
        self.budget.check()
        return _clock()


def _finite_tree(value, budget, depth=0):
    budget.tick()
    _require(depth <= 64, 'JSON nesting exceeds 64 levels')
    if type(value) is dict:
        for key, item in value.items():
            _require(type(key) is str and len(key) <= 8192, 'Invalid JSON field')
            _finite_tree(item, budget, depth + 1)
    elif type(value) is list:
        for item in value:
            _finite_tree(item, budget, depth + 1)
    elif type(value) is float:
        _require(math.isfinite(value), 'Nonfinite JSON value')
    elif type(value) is int:
        _require(abs(value) < 10 ** 32, 'Oversized JSON integer')
    elif type(value) is str:
        _require(len(value) <= 8192, 'Oversized JSON string')
    else:
        _require(value is None or type(value) is bool, 'Non-JSON value')


def _read_review(path, budget):
    path = Path(path)
    budget.check()
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_INPUT_BYTES,
             'Review must be a regular JSON file within the 16MiB input cap')
    raw = path.read_bytes()
    _require(len(raw) <= MAX_INPUT_BYTES, 'Review grew beyond input cap')
    budget.check()

    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, 'Duplicate JSON field: ' + key)
            result[key] = value
        return result

    def nonfinite(value):
        raise LayoutTriageError('Nonfinite JSON constant: ' + value)

    def integer(value):
        _require(len(value.lstrip('-')) <= 32, 'Oversized JSON integer')
        return int(value)

    def floating(value):
        result = float(value)
        _require(math.isfinite(result), 'Nonfinite JSON number')
        return result

    try:
        review = json.loads(raw.decode('utf-8'), object_pairs_hook=unique,
                            parse_constant=nonfinite, parse_int=integer, parse_float=floating)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise LayoutTriageError('Invalid review JSON') from error
    budget.check()
    return review, hashlib.sha256(raw).hexdigest(), len(raw)


def _float32(value):
    try:
        result = struct.unpack('<f', struct.pack('<f', value))[0]
    except (OverflowError, struct.error) as error:
        raise LayoutTriageError('Failure sample arithmetic is outside finite float32') from error
    _require(math.isfinite(result), 'Failure sample arithmetic is nonfinite')
    return result


def _sample_rows(parameter, metric, coordinates, helper):
    samples, indices = [], set()
    _require(len(metric['failure_samples']) <= metric['failed_coordinates'],
             'More stored failure samples than failed coordinates')
    for sample in metric['failure_samples']:
        index = sample['flat_index']
        _require(index not in indices, 'Duplicate failure sample coordinate')
        indices.add(index)
        reference, actual = sample['reference'], sample['actual']
        _require(_float32(reference) == reference and _float32(actual) == actual,
                 'Failure sample inputs are not stored float32 values')
        difference = abs(_float32(actual - reference))
        allowance = _float32(helper.ATOL32 + _float32(helper.RTOL32 * abs(reference)))
        _require(all(type(sample.get(key)) in (int, float) and math.isfinite(sample[key])
                     for key in ('absolute_difference', 'allowed_difference')),
                 'Invalid stored failure sample difference/allowance')
        _require(sample.get('absolute_difference') == difference
                 and sample.get('allowed_difference') == allowance and difference > allowance > 0,
                 'Stored failure sample differs from the frozen reference-directed float32 gate')
        ratio = difference / allowance
        _require(math.isfinite(ratio), 'Nonfinite recorded sample violation ratio')
        samples.append({'parameter': parameter, 'flat_index': index,
                        'reference': reference, 'actual': actual,
                        'absolute_difference': difference, 'allowed_difference': allowance,
                        'recorded_sample_violation_ratio': ratio})
    return samples


def _prefixes(parameter):
    parts = parameter.split('.')
    branch = parts[0]
    if len(parts) >= 4 and parts[1] == 'temporal_decoder_blocks':
        _require(parts[2].isdigit(), 'Invalid temporal decoder block index')
        block = '.'.join(parts[:3])
        group = '.'.join(parts[:4])
    else:
        block = '.'.join(parts[:2]) if len(parts) >= 2 else branch
        group = '.'.join(parts[:3]) if len(parts) >= 3 and parts[2] not in ('weight', 'bias') else block
    return branch, block, group


def _empty_bucket():
    return {'parameters': 0, 'failed_parameters': 0, 'coordinates': 0,
            'failed_coordinates': 0, 'bitwise_different_coordinates': 0,
            'stored_failure_samples': 0, 'max_recorded_sample_violation_ratio': None,
            'intervals': {label: {key: 0 for key in PARTITIONS} for label in INTERVALS}}


def _add(bucket, row, samples):
    metric = row['comparisons']['fresh_vs_combined']
    bucket['parameters'] += 1
    bucket['failed_parameters'] += int(metric['failed_coordinates'] > 0)
    bucket['coordinates'] += row['coordinates']
    bucket['failed_coordinates'] += metric['failed_coordinates']
    bucket['bitwise_different_coordinates'] += metric['bitwise_different_coordinates']
    bucket['stored_failure_samples'] += len(samples)
    if samples:
        maximum = max(sample['recorded_sample_violation_ratio'] for sample in samples)
        previous = bucket['max_recorded_sample_violation_ratio']
        bucket['max_recorded_sample_violation_ratio'] = maximum if previous is None else max(previous, maximum)
    for label in INTERVALS:
        for key in PARTITIONS:
            bucket['intervals'][label][key] += row[label][key]


def _finish(bucket):
    count = bucket['coordinates']
    bucket['failed_coordinate_density'] = bucket['failed_coordinates'] / count if count else None
    bucket['bitwise_different_coordinate_density'] = bucket['bitwise_different_coordinates'] / count if count else None
    for interval in bucket['intervals'].values():
        _require(sum(interval.values()) == count, 'Grouped interval coverage differs')
    return bucket


def _analyze_layout(review, production, top_limit, budget):
    budget.check()
    _require(type(production) is bool and type(top_limit) is int and 1 <= top_limit <= 10,
             'Invalid production flag or rank limit')
    _finite_tree(review, budget)
    budget.check()
    helper = _summary_helper()
    # Its existing per-row clock checks also enforce this operation's shared
    # deadline.  No file, cached namespace or global time module is modified.
    helper.time = _ValidationClock(budget)
    try:
        validated = helper.summarize_review(review, production=production)
    except helper.ReviewSummaryError as error:
        raise LayoutTriageError(str(error)) from error
    budget.check()
    _require(review['observed_equivalence'] == 'FAILED', 'E163 negative-result scope differs')
    coverage = validated['coverage']
    weighted = validated['methods']['fresh_vs_combined']
    if production:
        _require(review['manifest_sha256'] == MANIFEST_SHA256
                 and coverage['parameter_count'] == EXPECTED_PARAMETERS
                 and coverage['connected_compared_coordinates'] == EXPECTED_COORDINATES
                 and weighted['failed_coordinates'] == EXPECTED_FAILED_COORDINATES
                 and weighted['numerically_failed_parameters'] == EXPECTED_FAILED_PARAMETERS
                 and coverage['topology_mismatch_parameters'] == 0
                 and coverage['connected_zero_mismatch_parameters'] == 0,
                 'E163 fixed full-layout coverage or failure totals differ')
    layout = [[entry['parameter'], entry['analysis']['parameters'][0]['coordinates']]
              for entry in review['component_analyses']]
    layout_sha = hashlib.sha256(json.dumps(layout, separators=(',', ':')).encode('utf-8')).hexdigest()
    _require(not production or layout_sha == LAYOUT_SHA256, 'Ordered parameter/coordinate layout differs')
    total, levels, ranked, sample_rank = _empty_bucket(), {key: {} for key in ('branch', 'block', 'group')}, [], []
    for entry in review['component_analyses']:
        budget.check()
        parameter, row = entry['parameter'], entry['analysis']['parameters'][0]
        _require(len(parameter) <= 256 and NAME_RE.fullmatch(parameter) is not None,
                 'Parameter name cannot be grouped safely')
        metric = row['comparisons']['fresh_vs_combined']
        _require(metric['failed_coordinates'] <= metric['bitwise_different_coordinates']
                 and metric['nonfinite_arithmetic_coordinates'] == 0,
                 'Fresh/combined failure or nonfinite count differs')
        samples = _sample_rows(parameter, metric, row['coordinates'], helper)
        _add(total, row, samples)
        prefixes = _prefixes(parameter)
        for level, prefix in zip(('branch', 'block', 'group'), prefixes):
            _add(levels[level].setdefault(prefix, _empty_bucket()), row, samples)
        item = _empty_bucket()
        _add(item, row, samples)
        ranked.append(dict(parameter=parameter, **_finish(item)))
        sample_rank.extend(samples)
    _finish(total)
    _require(total['coordinates'] == coverage['connected_compared_coordinates']
             and total['failed_coordinates'] == weighted['failed_coordinates']
             and total['failed_parameters'] == weighted['numerically_failed_parameters']
             and total['bitwise_different_coordinates'] == weighted['bitwise_different_coordinates'],
             'Layout counters disagree with independently validated review')
    for level in levels:
        levels[level] = {name: _finish(bucket) for name, bucket in sorted(levels[level].items())}
        for key in ('parameters', 'coordinates', 'failed_parameters', 'failed_coordinates',
                    'bitwise_different_coordinates', 'stored_failure_samples'):
            _require(sum(bucket[key] for bucket in levels[level].values()) == total[key],
                     'Name-prefix group counters do not conserve totals')
        for label in INTERVALS:
            for key in PARTITIONS:
                _require(sum(bucket['intervals'][label][key] for bucket in levels[level].values())
                         == validated['float64_residual_intervals'][label][key],
                         'Name-prefix interval totals disagree with review')
    failed = [item for item in ranked if item['failed_coordinates']]
    sample_rank.sort(key=lambda item: (-item['recorded_sample_violation_ratio'], item['parameter'], item['flat_index']))
    result = {'schema': 'e163_vjp_path_layout_triage_v1',
              'scope': 'ALL_552_PARAMETER_REVIEW_JSON_NAME_LAYOUT_ONLY' if production else 'SMALL_JSON_FIXTURE_LAYOUT_ONLY',
              'source_protocol_sha256': review['protocol_sha256'], 'source_manifest_sha256': review['manifest_sha256'],
              'source_parameter_coordinate_layout_sha256': layout_sha,
              'readonly_summary_helper_sha256': SUMMARY_HELPER_SHA256,
              'grouping_rule': 'branch=first token; decoder block=first 3 tokens, group=first 4; otherwise block=first 2, group=first 3 excluding weight/bias leaf',
              'totals': total, 'by_branch': levels['branch'], 'by_block': levels['block'], 'by_group': levels['group'],
              'top_parameters_by_failed_coordinates': sorted(failed, key=lambda item: (-item['failed_coordinates'], item['parameter']))[:top_limit],
              'top_parameters_by_failed_density': sorted(failed, key=lambda item: (-item['failed_coordinate_density'], item['parameter']))[:top_limit],
              'top_recorded_failure_samples_by_violation_ratio': sample_rank[:top_limit],
              'rank_limit': top_limit, 'full_layout_and_total_cross_checks_passed': True,
              'scientific_passed': False, 'accepted': False, 'optimizer_updates': 0, 'training_authorized': False,
              'quality_admission': 'NOT_EVALUATED', 'gpu_execution': False, 'raw_arrays_read': False,
              'model_or_checkpoint_deserialized': False, 'new_parameter_vjps': 0,
              'limits': {'input_bytes': MAX_INPUT_BYTES, 'output_bytes': MAX_OUTPUT_BYTES,
                         'wall_seconds': MAX_WALL_SECONDS, 'wall_enforcement': 'COOPERATIVE_CHECKS_ONLY',
                         'readonly_validation_uses_same_deadline': True},
              'limitations': [
                  'Counts and samples summarize an already independent review; no raw identity or array calculation is repeated.',
                  'Name prefixes describe parameter layout, not unique GPU operators or causal mechanisms.',
                  'Densities are coordinate fractions within groups; neither parameters nor coordinates are independent statistical samples.',
                  'Recorded failure samples are at most the stored few coordinates per parameter; their ratios are not full-coordinate maxima or unbiased samples.',
                  'Combined-to-sum, fresh-to-sum and fresh-versus-combined compare different objects; subtracting their counts cannot attribute coordinates.',
                  'The original reference-directed float32 tolerances are preserved; this triage cannot accept the run, identify a unique operator cause or authorize training.']}
    budget.check()
    return result


def analyze_layout(review, *, production=True, top_limit=10, resource_check_callback=None):
    """Aggregate validated review JSON; production=False is labelled fixture-only."""
    return _analyze_layout(review, production, top_limit, _Budget(resource_check_callback))


def _exclusive_output(result, out, budget):
    budget.check()
    try:
        payload = (json.dumps(result, indent=2, allow_nan=False) + '\n').encode('utf-8')
    except (ValueError, TypeError) as error:
        raise LayoutTriageError('Output is not finite JSON') from error
    _require(len(payload) <= MAX_OUTPUT_BYTES, 'Output exceeds 256KiB cap')
    budget.check()
    out = Path(out)
    _require(not out.exists() and not out.is_symlink(), 'Refusing to overwrite layout output')
    identity = None
    try:
        with out.open('xb') as stream:
            stat = stream.fileno()
            import os
            created = os.fstat(stat)
            identity = (created.st_dev, created.st_ino)
            for offset in range(0, len(payload), 65536):
                budget.check()
                stream.write(payload[offset:offset + 65536])
        budget.check()
    except Exception:
        if identity is not None and out.exists():
            current = out.stat()
            if (current.st_dev, current.st_ino) == identity:
                out.unlink()
        raise
    return len(payload)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    budget = _Budget()
    _require(not args.out.exists() and not args.out.is_symlink(), 'Refusing to overwrite layout output')
    review, source_sha, size = _read_review(args.review, budget)
    _require(source_sha == REVIEW_SHA256, 'Current E163 independent review content SHA differs')
    result = _analyze_layout(review, True, 10, budget)
    framework_imported = any(name == 'torch' or name.startswith('torch.') or name == 'numpy'
                             or name.startswith('numpy.') or name == 'models' or name.startswith('models.')
                             or name == 'trainers' or name.startswith('trainers.') for name in sys.modules)
    _require(not framework_imported, 'Research or array framework imported during JSON-only triage')
    result.update(source_review_sha256=source_sha, source_review_bytes=size,
                  helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  research_or_array_frameworks_imported=False,
                  elapsed_seconds_before_output=_clock() - budget.started)
    written = _exclusive_output(result, args.out, budget)
    print(json.dumps({'status': 'PASS_E163_JSON_LAYOUT_TRIAGE_ONLY', 'out': str(args.out),
                      'output_bytes': written, 'elapsed_seconds_including_output': _clock() - budget.started,
                      'parameter_count': result['totals']['parameters'], 'scientific_passed': False,
                      'optimizer_updates': 0, 'gpu_execution': False}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
