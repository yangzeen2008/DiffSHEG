"""Fail-closed deployment screening against an externally frozen policy.

No quality thresholds are supplied here. The caller must obtain the canonical
policy digest from a trusted record frozen before candidate evaluation; this
validator cannot prove when a document was authored. Hashes bind evidence, not
the scientific validity of a scorer or the independence of evaluation data.
"""
import hashlib
import json
import math
from pathlib import Path


SCHEMA_VERSION = 1
REQUIRED_MODES = frozenset(('cold_start', 'self_history'))
REQUIRED_GROUPS = frozenset(('pose', 'speed', 'jerk', 'amplitude',
                             'fingers_left', 'fingers_right', 'expression', 'diversity'))
REQUIRED_IDENTITIES = frozenset(('checkpoint', 'audio', 'statistics',
                                 'protocol', 'scoring_code', 'coverage'))
CASE_FIELDS = ('case_id', 'clip_id', 'speaker_id', 'seed', 'mode')


class DeploymentAdmissionError(ValueError):
    """Missing, malformed, stale or mismatched deployment evidence."""


def _require(ok, message):
    if not ok:
        raise DeploymentAdmissionError(message)


def canonical_json_sha256(value):
    """Digest used by the external policy freeze and the report binding."""
    try:
        payload = json.dumps(value, sort_keys=True, separators=(',', ':'),
                             ensure_ascii=False, allow_nan=False).encode('utf-8')
    except (TypeError, ValueError) as exc:
        raise DeploymentAdmissionError('Evidence must be finite JSON data') from exc
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def diagnostic_checkpoint_metadata(selection_metric=None):
    """Tag training checkpoints; MSE/PCK selection is never deployment proof."""
    _require(selection_metric is None or isinstance(selection_metric, str),
             'selection_metric must be a string or None')
    return {'schema_version': SCHEMA_VERSION, 'purpose': 'training_diagnostic',
            'deployment_status': 'NOT_EVALUATED', 'selection_metric': selection_metric}


def _digest(value, label):
    _require(isinstance(value, str) and len(value) == 64
             and all(c in '0123456789abcdef' for c in value),
             label+' must be a lowercase SHA256 digest')


def _number(value, label):
    _require((isinstance(value, int) and not isinstance(value, bool))
             or (isinstance(value, float) and math.isfinite(value)),
             label+' must be a finite number')


def _cases(rows, label):
    _require(isinstance(rows, list) and bool(rows), label+' cases must be nonempty')
    result, identities = {}, set()
    for row in rows:
        _require(isinstance(row, dict) and all(k in row for k in CASE_FIELDS),
                 label+' case metadata missing')
        for key in ('case_id', 'clip_id'):
            _require(isinstance(row[key], str) and bool(row[key].strip()),
                     label+' '+key+' must be nonempty')
        for key in ('speaker_id', 'seed'):
            _require(isinstance(row[key], int) and not isinstance(row[key], bool)
                     and row[key] >= (1 if key == 'speaker_id' else 0),
                     label+' '+key+' must be a valid integer')
        _require(isinstance(row['mode'], str) and row['mode'] in REQUIRED_MODES,
                 label+' has unknown history mode')
        identity = tuple(row[k] for k in CASE_FIELDS[1:])
        _require(row['case_id'] not in result and identity not in identities,
                 label+' contains duplicate case')
        result[row['case_id']] = row; identities.add(identity)
    return result


def _check_identities(identities, root):
    _require(isinstance(identities, dict) and set(identities) == REQUIRED_IDENTITIES,
             'All checkpoint/audio/statistics/protocol/scoring_code/coverage identities required')
    root = Path(root).resolve()
    for role, entries in identities.items():
        _require(isinstance(entries, list) and bool(entries), role+' identity must be nonempty')
        seen = set()
        for entry in entries:
            _require(isinstance(entry, dict) and set(entry) == {'path', 'sha256'},
                     role+' identity requires path and sha256')
            _require(isinstance(entry['path'], str) and bool(entry['path'].strip()),
                     role+' artifact path missing')
            _digest(entry['sha256'], role+' artifact hash')
            relative = Path(entry['path'])
            _require(not relative.is_absolute(), role+' artifact path must be relative')
            path = (root/relative).resolve()
            try:
                path.relative_to(root)
            except ValueError as exc:
                raise DeploymentAdmissionError(role+' artifact escapes artifact_root') from exc
            _require(path not in seen, role+' contains duplicate artifact')
            seen.add(path)
            _require(path.is_file(), role+' artifact missing: '+entry['path'])
            try:
                actual = file_sha256(path)
            except OSError as exc:
                raise DeploymentAdmissionError(role+' artifact unreadable') from exc
            _require(actual == entry['sha256'], role+' artifact SHA256 mismatch: '+entry['path'])


def validate_deployment_admission(policy, report, *, artifact_root, expected_policy_sha256):
    """Return PASS/REJECT manifest; malformed/stale evidence raises.

    Policy: schema_version, policy_kind='frozen_deployment_policy', identities,
    cases=[{case_id, clip_id, speaker_id (one-based), seed, mode,
            bounds={group:{metric:{min: number and/or max: number}}}}].
    Report: schema_version, report_kind='deployment_evaluation', policy_sha256,
    identical identities, cases with identical metadata and metrics={group:
    {metric: number}}. Every expected clip/speaker/seed needs both modes.
    Exact metric coverage is mandatory; every bound is inclusive without a
    hidden tolerance. Statistical units and diversity supports belong to the
    bound protocol/coverage/scoring artifacts, not to this generic validator.
    """
    _digest(expected_policy_sha256, 'Externally frozen policy hash')
    _require(isinstance(policy, dict) and isinstance(report, dict), 'Policy and report must be objects')
    policy_hash, report_hash = canonical_json_sha256(policy), canonical_json_sha256(report)
    _require(policy_hash == expected_policy_sha256, 'Policy differs from externally frozen identity')
    _require(type(policy.get('schema_version')) is int and type(report.get('schema_version')) is int
             and policy['schema_version'] == report['schema_version'] == SCHEMA_VERSION,
             'Unsupported evidence schema')
    _require(policy.get('policy_kind') == 'frozen_deployment_policy', 'Frozen deployment policy required')
    _require(report.get('report_kind') == 'deployment_evaluation',
             'Training diagnostics or generic MSE/PCK best reports are not deployment evaluation')
    _require(report.get('policy_sha256') == policy_hash, 'Report refers to a different policy')
    _require('identities' in policy and report.get('identities') == policy['identities'],
             'Report and frozen policy artifact identities differ')
    expected, actual = _cases(policy.get('cases'), 'Policy'), _cases(report.get('cases'), 'Report')
    _require(set(expected) == set(actual), 'Report case coverage differs from policy')
    pairs = {}
    for row in expected.values():
        key = (row['clip_id'], row['speaker_id'], row['seed'])
        pairs.setdefault(key, set()).add(row['mode'])
    _require(all(modes == REQUIRED_MODES for modes in pairs.values()),
             'Every clip/speaker/seed must cover cold_start and self_history')
    checks = []
    for case_id, prescribed in expected.items():
        observed = actual[case_id]
        _require(all(prescribed[k] == observed[k] for k in CASE_FIELDS),
                 'Case metadata differs: '+case_id)
        bounds, metrics = prescribed.get('bounds'), observed.get('metrics')
        _require(isinstance(bounds, dict) and set(bounds) == REQUIRED_GROUPS,
                 'All joint quality groups require explicit policy bounds: '+case_id)
        _require(isinstance(metrics, dict) and set(metrics) == REQUIRED_GROUPS,
                 'Report metric groups incomplete or unexpected: '+case_id)
        for group, rules in bounds.items():
            _require(isinstance(rules, dict) and bool(rules), 'Empty metric bounds: '+case_id+'/'+group)
            values = metrics[group]
            _require(isinstance(values, dict) and set(values) == set(rules),
                     'Metric coverage differs: '+case_id+'/'+group)
            for metric, limits in rules.items():
                label = case_id+'/'+group+'/'+str(metric)
                _require(isinstance(metric, str) and bool(metric.strip()), 'Metric name must be nonempty')
                _require(isinstance(limits, dict) and bool(limits) and set(limits) <= {'min', 'max'},
                         'Bounds must explicitly provide min and/or max: '+label)
                for value in limits.values(): _number(value, 'Bound '+label)
                _require(limits.get('min', -math.inf) <= limits.get('max', math.inf),
                         'Inverted metric bounds: '+label)
                value = values[metric]; _number(value, 'Metric '+label)
                accepted = limits.get('min', -math.inf) <= value <= limits.get('max', math.inf)
                checks.append({'case_id': case_id, 'group': group, 'metric': metric,
                               'value': value, 'bounds': dict(limits), 'pass': accepted})
    # Even a numerically failing report must have its identity checked; it must
    # never acquire a valid-looking manifest for a different checkpoint.
    _check_identities(policy['identities'], artifact_root)
    failures = [item for item in checks if not item['pass']]
    return {'schema_version': SCHEMA_VERSION, 'manifest_kind': 'deployment_admission',
            'status': 'REJECT' if failures else 'PASS', 'deployment_eligible': not failures,
            'policy_sha256': policy_hash, 'report_sha256': report_hash,
            'identities': policy['identities'], 'case_count': len(expected),
            'checks': checks, 'check_count': len(checks), 'failures': failures,
            'validator_sha256': file_sha256(__file__),
            'training_authorized': False, 'model_copied': False,
            'limits': 'Pass certifies these supplied pre-frozen bounds and bound artifacts only; no automatic training, copying or promotion.'}
