"""Strict, prospective v2 developer-feedback scoring. Never migrate v1 answers."""
from pathlib import Path
import argparse
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'logs/c010_coordination_developer_v2_20261024'
PACKAGE = 'c010-coordination-developer-v2'
CHOICES = ('A', 'B', 'tie', 'cannot_judge')
REASONS = ('no_clear_cue', 'technical', 'task', 'other')
TECHNICAL = ('load', 'decode', 'freeze', 'audio', 'display', 'other')
MOTION = ('jitter', 'jump', 'too_little_motion', 'unnatural_pose', 'occlusion', 'other')
SIDES = ('A', 'B', 'both', 'unspecified')


class InvalidResponse(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InvalidResponse(message)


def integer(value, minimum=0, maximum=None):
    return type(value) is int and value >= minimum and (maximum is None or value <= maximum)


def observation(value, categories, duration, label):
    require(isinstance(value, dict) and set(value) == {'kinds', 'notes', 'side', 'at_seconds'}, label + ': fields')
    kinds = value['kinds']
    require(isinstance(kinds, list) and all(type(k) is str and k in categories for k in kinds)
            and len(kinds) == len(set(kinds)), label + ': kinds')
    require(type(value['notes']) is str and len(value['notes']) <= 500, label + ': notes')
    require(value['side'] in SIDES, label + ': side')
    t = value['at_seconds']
    require(t is None or (type(t) in (int, float) and math.isfinite(t) and 0 <= t <= duration), label + ': time')
    require(kinds or (not value['notes'].strip() and value['side'] == 'unspecified' and t is None), label + ': choose a kind before adding details')


def validate(payload, manifest):
    require(isinstance(payload, dict), 'payload must be an object')
    fields = {'package_id', 'version', 'mode', 'protocol_sha256', 'session_id', 'data_origin', 'responses', 'client_observations'}
    require(set(payload) == fields, 'v2 payload fields only; v1 migration is not supported')
    require(payload['package_id'] == manifest['package_id'] == PACKAGE and payload['version'] == 2
            and type(payload['version']) is int and manifest['version'] == 2, 'v2 package/version mismatch')
    require(payload['mode'] == manifest['mode'] == 'developer_feedback', 'mode mismatch')
    require(payload['protocol_sha256'] == manifest['protocol_sha256'], 'protocol hash mismatch')
    require(type(payload['session_id']) is str and 0 < len(payload['session_id']) <= 200, 'session id')
    require(payload['data_origin'] in ('developer_feedback', 'synthetic_test'), 'data origin')
    public = {t['trial_id']: t for t in manifest['trials']}
    require(len(public) == len(manifest['trials']) == 12, 'expected twelve unique trials')
    logs = {}
    require(type(payload['client_observations']) is list, 'client observations list')
    for row in payload['client_observations']:
        require(isinstance(row, dict) and set(row) == {'trial_id', 'media_errors', 'full_playbacks', 'invalid_attempts'}, 'client log fields')
        tid = row['trial_id']
        require(type(tid) is str and tid in public and tid not in logs, 'unknown/duplicate client log')
        require(integer(row['media_errors']) and integer(row['full_playbacks'], maximum=3)
                and integer(row['invalid_attempts']), 'client log counts')
        logs[tid] = row
    require(type(payload['responses']) is list, 'responses list')
    responses = {}
    for row in payload['responses']:
        fields = {'trial_id', 'media_sha256', 'choice', 'cannot_judge_reason', 'full_playbacks', 'media_errors',
                  'technical_issue', 'motion_quality_observations'}
        require(isinstance(row, dict) and set(row) == fields, 'response fields; legacy display_issue is not allowed')
        tid = row['trial_id']
        require(type(tid) is str and tid in public and tid not in responses, 'unknown/duplicate trial')
        require(row['media_sha256'] == public[tid]['sha256'], 'media hash mismatch')
        require(row['choice'] in CHOICES, 'choice')
        require(integer(row['full_playbacks'], maximum=3) and integer(row['media_errors']), 'response counts')
        reason = row['cannot_judge_reason']
        require((row['choice'] == 'cannot_judge' and reason in REASONS)
                or (row['choice'] != 'cannot_judge' and reason is None), 'cannot-judge reason')
        duration = public[tid]['duration_seconds']
        observation(row['technical_issue'], TECHNICAL, duration, 'technical_issue')
        observation(row['motion_quality_observations'], MOTION, duration, 'motion_quality_observations')
        require(tid in logs, 'answered trial missing client observation')
        log = logs[tid]
        require(log['full_playbacks'] >= row['full_playbacks'] and log['media_errors'] >= row['media_errors'], 'client observation must not roll counts back')
        technical = bool(row['technical_issue']['kinds'] or log['media_errors'])
        require(reason != 'technical' or technical, 'technical cannot-judge requires explicit technical evidence')
        require(log['full_playbacks'] >= 1 or (row['choice'] == 'cannot_judge' and reason == 'technical' and technical), 'complete playback required except documented technical inability')
        responses[tid] = row
    return public, responses, logs


def score(payload, plan, manifest):
    public, responses, logs = validate(payload, manifest)
    # Finish technical classification before consulting original/swapped identity.
    invalid = []
    valid = {}
    for tid, row in responses.items():
        reasons = []
        if logs[tid]['media_errors']:
            reasons.append('client_reported_media_error')
        if row['technical_issue']['kinds']:
            reasons.append('explicit_selfreported_technical_issue')
        if reasons:
            invalid.append(dict(trial_id=tid, reasons=reasons))
        else:
            valid[tid] = row
    private = {t['trial_id']: t for t in plan['private_trials']}
    require(len(private) == 12 and private.keys() == public.keys(), 'private/public coverage')
    sources = []
    for si in range(6):
        trials = [t for t in private.values() if t['source_index'] == si]
        require(len(trials) == 2 and {t['anchor'] for t in trials} == {1, 2}
                and len({t['speaker'] for t in trials}) == 1
                and all(t['original_side'] in ('A', 'B') for t in trials), 'source/anchor mapping')
        counts = dict(original=0, swapped=0, tie=0, cannot_judge=0)
        values = []
        for t in trials:
            row = valid.get(t['trial_id'])
            if row is None:
                continue
            c = row['choice']
            if c == 'cannot_judge':
                counts['cannot_judge'] += 1
            elif c == 'tie':
                counts['tie'] += 1
                values.append(0)
            elif c == t['original_side']:
                counts['original'] += 1
                values.append(1)
            else:
                counts['swapped'] += 1
                values.append(-1)
        n = sum(counts.values())
        sources.append(dict(source_index=si, speaker=trials[0]['speaker'], expected=2,
                            submitted=sum(t['trial_id'] in responses for t in trials), technical_valid=n,
                            judgeable=len(values), choice_counts=counts,
                            cannot_judge_rate=counts['cannot_judge']/n if n else None,
                            preference_two_anchor_mean=sum(values)/2 if len(values) == 2 else None))
    speakers = []
    for speaker in range(4):
        rows = [s for s in sources if s['speaker'] == speaker]
        require(bool(rows), 'speaker coverage')
        values = [s['preference_two_anchor_mean'] for s in rows]
        speakers.append(dict(speaker=speaker, source_count=len(rows),
                             preference_mean=sum(values)/len(values) if all(v is not None for v in values) else None))
    means = [s['preference_mean'] for s in speakers]
    motion_rows = [dict(trial_id=tid, observation=r['motion_quality_observations'],
                        retained_in_preference=tid in valid) for tid, r in responses.items()
                   if r['motion_quality_observations']['kinds']]
    synthetic = payload['data_origin'] == 'synthetic_test'
    return dict(status='SYNTHETIC_TEST_ONLY' if synthetic else ('NO_SUPPLIED_CHOICES' if not responses else 'V2_DEVELOPER_FEEDBACK_DESCRIBED'),
                package_id=PACKAGE, version=2, data_origin=payload['data_origin'], session_id=payload['session_id'],
                submitted=len(responses), expected=12, missing=12-len(responses), technical_valid=len(valid),
                technically_flagged=invalid, raw_choice_counts={c: sum(r['choice'] == c for r in responses.values()) for c in CHOICES},
                valid_preference_counts={c: sum(s['choice_counts'][c] for s in sources) for c in ('original', 'swapped', 'tie', 'cannot_judge')},
                sources=sources, speakers=speakers,
                speaker_equal_preference=sum(means)/4 if all(v is not None for v in means) else None,
                motion_quality_observations=motion_rows,
                motion_kind_counts={k: sum(k in r['motion_quality_observations']['kinds'] for r in responses.values()) for k in MOTION},
                unanswered_client_observations=[row for tid, row in logs.items() if tid not in responses],
                technical_evidence='Client reports and explicit self-report only; no independent playback certification.',
                independent_browser_acceptance=False, independent_participant_data=False,
                quality_or_coordination_accepted=False, human_responses_added=0 if synthetic else len(responses),
                interpretation='Prospective developer feedback only. Motion notes never invalidate a preference. Technical flags retain raw choices. Missing/cannot-judge never become tie/zero. No v1 migration, pooled versions, naturalness scale, efficacy, causal module or training-admission claim.')


def load_package(package_root):
    manifest = json.loads((package_root/'public/trials.json').read_text('utf8'))
    path = package_root/'protocol_v2.json'
    require(hashlib.sha256(path.read_bytes()).hexdigest() == manifest['protocol_sha256'], 'package protocol binding')
    protocol = json.loads(path.read_text('utf8'))
    require(protocol['package_id'] == PACKAGE and protocol['version'] == 2, 'protocol identity')
    return protocol, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('responses', type=Path)
    parser.add_argument('--package-root', type=Path, default=DEFAULT)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        plan, manifest = load_package(args.package_root)
        result = score(json.loads(args.responses.read_text('utf-8-sig')), plan, manifest)
    except (InvalidResponse, OSError, json.JSONDecodeError) as exc:
        parser.exit(2, f'INVALID_V2_RESPONSE: {exc}\n')
    if args.output:
        with args.output.open('x', encoding='utf8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
