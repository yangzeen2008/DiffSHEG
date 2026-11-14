"""Bind primary-source candidate selection and unexecuted science contrasts."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_jegal_condition_candidate_CPU_20261102'


def read(p):
    return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p = Path(p)
    return dict(path=str(p), bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def main():
    assert not (OUT / 'final_handoff_v1.json').exists()
    plan = read(OUT / 'source_review_plan_v1.json')
    result = read(OUT / 'candidate_source_review_v1.json')
    protocol = read(OUT / 'native_falsification_science_protocol_v1.json')
    assert all(v == 0 for v in result['actual'].values())
    assert result['old_quality_STOP'] and result['queued_actions'] == []
    assert protocol['status'] == 'SCIENTIFIC_CONTRASTS_FROZEN_NOT_EXECUTED_OR_RUNTIME_ADMITTED'
    assert len(protocol['samples']) == 2 and len(protocol['candidate_variants']) == 4
    assert protocol['outputs']['pooled_cosine_matrix_shape'] == [8, 2]
    assert protocol['no_automatic_second_stage'] and protocol['no_model_calls_queued']
    for b in plan['inputs']:
        assert binding(b['path']) == b
    ledger = next(b for b in read(ROOT / 'logs/c010_e095_own_path_20261102/final_handoff_v1.json')['artifacts']
                  if Path(b['path']).name == 'model_calls_v1.jsonl')
    assert binding(ledger['path']) == ledger
    docs = [ROOT / 'paper-workbench/records/2026-11-02-c010-jegal-condition-candidate.md',
            ROOT / 'paper-workbench/C010_CURRENT.md', ROOT / 'paper-workbench/tasks.md',
            ROOT / 'paper-workbench/README.md', ROOT / 'PAPER_WORKBENCH.md']
    artifacts = [binding(p) for p in sorted(OUT.iterdir()) if p.is_file()]
    assert sum(b['bytes'] for b in artifacts) < 1 << 20
    h = dict(status='COMPLETE_PRIMARY_SOURCE_CANDIDATE_SELECTION_NATIVE_PANEL_NOT_RUN', client_date='2026-11-02',
        candidate='JEGAL conditional auxiliary representation', repository_commit=result['repository_commit'],
        actual=result['actual'], native_panel_executed=False, weights_bytes_verified=False,
        accepted_for='One future bounded native-example conditional/activity/order falsification only',
        not_accepted_for=['DiffSHEG quality verdict', 'Amplitude/jitter teacher', 'Reward or loss',
                          'BEAT rendering adapter', 'Parameter update or training'],
        claims_and_boundaries=['Published conditional retrieval/word-spotting evidence is not current local inference evidence',
            'Natural RGB to rendered avatar transfer remains untested',
            'Few/absent gestures and rhythmic shortcuts are paper limitations, not newly measured failures',
            'Source correspondence and activity/order guards are separate roles; native passes do not certify semantics or full quality',
            'Middle hold and reverse are not universal invalid-action labels; fixed guards express the proposed use requirements'],
        science_protocol=binding(OUT / 'native_falsification_science_protocol_v1.json'),
        source_neural_call_ledger_unchanged=ledger, inputs_rechecked=plan['inputs'], artifacts=artifacts,
        scripts=[binding(ROOT / 'assets' / n) for n in ('screen_c010_jegal_condition_candidate_v1.py', Path(__file__).name)],
        documentation=[binding(p) for p in docs], primary_sources=[
            'https://arxiv.org/html/2503.22668v2',
            'https://github.com/Sindhu-Hegde/jegal/tree/4754102c1b14eced10c67132bb13b5fa35d5b6be',
            'https://github.com/Sindhu-Hegde/gestsync',
            'https://proceedings.mlr.press/v306/ji26l.html'],
        old_quality_STOP=True, default_changed=False, training_authorized_by_this_handoff=False,
        launch_protocol_created=False, queued_actions=[])
    with (OUT / 'final_handoff_v1.json').open('x', encoding='utf8') as f:
        json.dump(h, f, ensure_ascii=False, indent=2, allow_nan=False)
    links = re.findall(r'\]\(([^)]+)\)', docs[0].read_text('utf8'))
    for link in links:
        if '://' not in link:
            assert (docs[0].parent / link.split('#')[0]).resolve().exists(), link
    print(json.dumps(dict(status=h['status'], actual=h['actual'], report_links_checked=len(links),
                         output_bytes=sum(p.stat().st_size for p in OUT.iterdir()),
                         handoff=str(OUT / 'final_handoff_v1.json')), ensure_ascii=False))


if __name__ == '__main__':
    main()
