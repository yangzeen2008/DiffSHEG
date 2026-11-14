"""Close a failed public-weight acquisition without calling it a model test."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_jegal_native_inputs_20261102'


def read(p):
    return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p = Path(p)
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1 << 20), b''):
            h.update(b)
    return dict(path=str(p), bytes=p.stat().st_size, sha256=h.hexdigest())


def main():
    assert not (OUT / 'final_handoff_v1.json').exists()
    plan = read(OUT / 'acquisition_plan_v1.json')
    result = read(OUT / 'acquisition_result_v1.json')
    audit = read(OUT / 'independent_input_readback_v1.json')
    assert result['status'] == 'INPUT_ACQUISITION_BLOCKED_NATIVE_PANEL_NOT_RUN'
    assert result['all_samples_acquired'] and not result['all_weights_acquired']
    assert all(v == 0 for v in result['actual'].values()) and not result['native_panel_started']
    assert audit['byte_bindings_checked'] == 15 and audit['model_calls'] == audit['scientific_scores'] == 0
    for b in plan['inputs']:
        assert binding(b['path']) == b
    for r in result['results']:
        if r['status'] == 'ACQUIRED':
            assert binding(r['file']['path']) == r['file']
        else:
            assert r['received_bytes'] == 0 and r['partial_file'] is None
    ledger = next(b for b in read(ROOT / 'logs/c010_e095_own_path_20261102/final_handoff_v1.json')['artifacts']
                  if Path(b['path']).name == 'model_calls_v1.jsonl')
    assert binding(ledger['path']) == ledger
    docs = [ROOT / 'paper-workbench/records/2026-11-02-c010-jegal-native-input-block.md',
            ROOT / 'paper-workbench/C010_CURRENT.md', ROOT / 'paper-workbench/tasks.md',
            ROOT / 'paper-workbench/README.md', ROOT / 'PAPER_WORKBENCH.md']
    scripts = [ROOT / 'assets' / n for n in ('prepare_c010_jegal_native_inputs_v1.py',
               'audit_c010_jegal_native_acquisition_v1.py', Path(__file__).name)]
    artifacts = [binding(p) for p in sorted(OUT.rglob('*')) if p.is_file()]
    assert sum(x['bytes'] for x in artifacts) < 2 << 20
    h = dict(status='PUBLIC_INPUTS_VERIFIED_WEIGHT_ACCESS_BLOCKED_SCIENTIFIC_PANEL_NOT_RUN',
        client_date='2026-11-02', input_acquisition=result, independent_input_audit=audit,
        scientific_panel_status='NOT_STARTED', quality='NOT_EVALUATED', model_quality_failure=False,
        actual=result['actual'], original_science_protocol_unchanged=True,
        external_prerequisite='Reachable original model weights or a verifiable author-linked mirror',
        resume_only_unfinished_parts=['Official weight acquisition', 'Remaining isolated dependencies and bounded native inference execution'],
        do_not_repeat=['Pinned public sample download', 'Candidate/source eligibility research',
                       'Same failed endpoints without a state change', 'Old DiffSHEG interface tests'],
        no_substitute_or_random_weights=True, old_quality_STOP=True, default_changed=False,
        inputs_rechecked=plan['inputs'], source_neural_call_ledger_unchanged=ledger,
        artifacts=artifacts, scripts=[binding(p) for p in scripts], documentation=[binding(p) for p in docs],
        dependency_installs=0, background_polling=False, queued_actions=[])
    with (OUT / 'final_handoff_v1.json').open('x', encoding='utf8') as f:
        json.dump(h, f, ensure_ascii=False, indent=2, allow_nan=False)
    links = re.findall(r'\]\(([^)]+)\)', docs[0].read_text('utf8'))
    for link in links:
        if '://' not in link:
            assert (docs[0].parent / link.split('#')[0]).resolve().exists(), link
    print(json.dumps(dict(status=h['status'], model_calls=0, scores=0, updates=0,
                         report_links_checked=len(links), output_bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()),
                         handoff=str(OUT / 'final_handoff_v1.json')), ensure_ascii=False))


if __name__ == '__main__':
    main()
