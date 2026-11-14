"""Post-run receipt audit, with no model, optimizer or motion scoring calls.

Preserve the original receipts. Add CPU scoring wall time to development time
and ask the unchanged frozen gate to consume the corrected timing record.
"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'logs/c010_arm_eight_update_screen_20261025/actual_run'


def read(path):
    return json.loads(Path(path).read_text('utf8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(name, value):
    with (OUT / name).open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    import psutil
    from utils import c010_arm_screen_gate as gate
    handoff = read(OUT / 'current_handoff_and_result_v1.json')
    protocol = read(OUT / 'runtime_protocol_v1.json')
    payload = read(OUT / 'gate_input_v1.json')
    receipts = [read(OUT / 'gpu_owner_receipt_v1.json')]
    if (OUT / 'score_owner_receipt_v1.json').exists():
        receipts.append(read(OUT / 'score_owner_receipt_v1.json'))
    fields = [json.loads(line) for line in (OUT / 'actual_fields.jsonl').read_text('utf8').splitlines()]
    checks = {}
    checks['contiguous_actual_field_calls'] = all(row['call'] == i for i, row in enumerate(fields, 1))
    checks['actual_field_receipt_count_matches'] = len(fields) == handoff['actual_model_calls']
    checks['all_input_bindings_unchanged'] = all(
        Path(b['path']).stat().st_size == b['bytes'] and digest(b['path']) == b['sha256']
        for b in protocol['input_bindings'])
    checks['frozen_spec_unchanged'] = digest(gate.PROTOCOL) == gate.PROTOCOL_SHA256
    root_token = read(OUT.parent / 'owner_token_v1.json')
    actual_token = read(OUT / 'owner_token_v1.json')
    checks['original_owner_clock_preserved'] = root_token['start'] == actual_token['start']
    try:
        owner_alive = psutil.Process(actual_token['pid']).create_time() == actual_token['create_time']
    except psutil.NoSuchProcess:
        owner_alive = False
    checks['owner_closed'] = not owner_alive
    checks['owned_children_closed'] = all(r['resources_closed'] and not r['remaining_PIDs'] for r in receipts)
    updates = []
    for i in range(1, 9):
        path = OUT / f'update_{i}_v1.json'
        if path.exists():
            row = read(path)
            updates.append(row)
    checks['update_receipts_match_actual_count'] = len(updates) == handoff['actual_optimizer_updates']
    checks['recorded_head_steps_changed_parameters_only'] = all(
        r['update'] == i and r['head_parameter_delta_L2'] > 0 and r['parent_parameters_updated'] == 0
        for i, r in enumerate(updates, 1))
    checks['update_sources_match_frozen_prefix'] = [r['identity']['source_speaker_id'] for r in updates] == \
        protocol['fixed_spec']['schedule']['update_source_speaker_ids'][:len(updates)]
    checks['field_owner_clock_monotonic'] = all(a['owner_elapsed'] <= b['owner_elapsed'] for a, b in zip(fields, fields[1:]))
    captures_path = OUT / 'capture_manifest_v1.json'
    if captures_path.exists():
        captures = read(captures_path)['cases']
        checks['capture_file_bindings_unchanged'] = all(
            Path(r['arrays_binding']['path']).stat().st_size == r['arrays_binding']['bytes']
            and digest(r['arrays_binding']['path']) == r['arrays_binding']['sha256'] for r in captures)
        checks['all_capture_protection_receipts_true'] = all(r['protected_values_equal'] for r in captures)
    payload['runtime']['development_seconds'] += sum(r['seconds'] for r in receipts if r['stage'] == 'score')
    files = [p for p in OUT.iterdir() if p.is_file()]
    payload['runtime']['output_bytes'] = sum(p.stat().st_size for p in files)
    payload['runtime']['log_bytes'] = sum(p.stat().st_size for p in files if p.suffix in ('.txt', '.jsonl'))
    save('gate_input_inclusive_timing_v2.json', payload)
    decision = gate.evaluate(payload, protocol['fixed_spec'])
    decision['input_sha256'] = digest(OUT / 'gate_input_inclusive_timing_v2.json')
    save('gate_result_inclusive_timing_v2.json', decision)
    articles = {
        'article/thesis_draft.md': '35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a',
        'article/experiment_results.md': 'b9f0f6141b2a0f67d5c7e5645df718cee95cb4817d47dc1fcb2e4daef7b5048f',
    }
    checks['article_files_unchanged'] = all(digest(ROOT / name) == expected for name, expected in articles.items())
    audit = dict(checks=checks, all_receipt_checks_passed=all(checks.values()),
        actual_optimizer_updates=handoff['actual_optimizer_updates'], actual_model_calls=len(fields),
        calls_by_action=dict(Counter(r['action'] for r in fields)),
        original_gate_decision=handoff['status'], inclusive_timing_gate_decision=decision['gate_decision'],
        inclusive_development_seconds=payload['runtime']['development_seconds'],
        original_owner_seconds=payload['runtime']['owner_seconds'],
        timing_correction='GPU development sampling plus measured CPU scoring process wall time; original receipts preserved',
        evaluator_model_calls=0, evaluator_optimizer_updates=0, motion_scores_recomputed=False,
        default_promotion=False, automatic_training_extension=False, queued_actions=[])
    save('completion_receipt_audit_v1.json', audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
