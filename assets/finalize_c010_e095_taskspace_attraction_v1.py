"""Close the saved-only task-space screen without admitting a new objective."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_e095_taskspace_attraction_CPU_20261102'


def read(p):
    return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p = Path(p)
    return dict(path=str(p), bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def main():
    assert not (OUT / 'final_handoff_v1.json').exists()
    plan = read(OUT / 'plan_v1.json')
    audit_plan = read(OUT / 'audit_plan_v1.json')
    result = read(OUT / 'screen_result_v1.json')
    audit = read(OUT / 'independent_readback_v1.json')
    assert audit['status'] == 'PASS' and audit['scalar_and_boolean_checks'] == 430
    assert not result['component_distance_decrease_is_sufficient_amplitude_protection']
    assert not result['full_distributional_objective_evaluated'] and not result['repulsion_evaluated']
    for r in (result, audit):
        assert all(v == 0 for v in r['actual'].values()) and r['old_quality_STOP']
        assert r['queued_actions'] == []
    for b in plan['inputs'] + audit_plan['inputs']:
        assert binding(b['path']) == b
    ledger = next(b for b in read(ROOT / 'logs/c010_e095_own_path_20261102/final_handoff_v1.json')['artifacts']
                  if Path(b['path']).name == 'model_calls_v1.jsonl')
    assert binding(ledger['path']) == ledger
    docs = [ROOT / 'paper-workbench/records/2026-11-02-c010-e095-taskspace-distance-screen.md',
            ROOT / 'paper-workbench/C010_CURRENT.md', ROOT / 'paper-workbench/tasks.md',
            ROOT / 'paper-workbench/README.md', ROOT / 'PAPER_WORKBENCH.md']
    scripts = [ROOT / 'assets' / p for p in ('screen_c010_e095_taskspace_attraction_v1.py',
               'audit_c010_e095_taskspace_attraction_v1.py', Path(__file__).name)]
    extra_records = [ROOT / 'paper-workbench/records' / n for n in (
        '2026-10-14-relative-activity-objective-boundary-audit.md',
        '2026-10-14-centered-motion-direction-and-amplitude-conflict.md',
        '2026-10-25-c010-real-pair-endpoint-direction-conflicts.md',
        '2026-10-25-c010-selective-repulsion-propriety-boundary.md',
        '2026-10-26-c010-E32-saved-development-ES-readout.md',
        '2026-11-02-c010-position-protection-tradeoff.md')]
    artifacts = [binding(p) for p in sorted(OUT.iterdir()) if p.is_file()]
    total = sum(b['bytes'] for b in artifacts)
    assert total < plan['output_bytes_cap']
    rows = read(OUT / 'all28_taskspace_distance_cells_v1.json')['records']
    counterexamples = [r for r in rows if r['stop']-r['start'] == 10
                      and r['old_world_amplitude_error_increased']
                      and (r['raw_attraction_decreased'] or r['centered_attraction_decreased'])]
    h = dict(status='COMPLETE_FIXED_TASKSPACE_DISTANCE_SCREEN_NO_NEW_QUALITY_OR_TRAINING_ADMISSION',
        client_date='2026-11-02', actual=result['actual'], summary=result['summary'], primary=result['primary'],
        all_native_distance_counterexamples=counterexamples,
        decision=dict(simple_raw_or_centered_distance_is_sufficient_amplitude_protection=False,
            expanded_full_state_distributional_objective_tested=False,
            expanded_full_state_distributional_objective_proven_to_fail=False,
            new_objective_quality_admitted=False,
            reason='Raw/centered geometric attraction can improve while already insufficient amplitude shrinks further. Full-state channel coverage and old repulsion alone do not establish joint benefit.',
            no_new_candidate_selected=True, no_block_weights_or_search_selected=True),
        post_screen_explanatory_addendum=True, source_neural_call_ledger_unchanged=ledger,
        inputs_rechecked=plan['inputs'], audit_inputs_rechecked=audit_plan['inputs'],
        existing_research_reconciled=[binding(p) for p in extra_records],
        scripts=[binding(p) for p in scripts], documentation=[binding(p) for p in docs],
        artifacts=artifacts, independent_audit=audit, output_bytes_before_handoff=total,
        limitations=['One exposed TRAIN case/seed, correlated windows and metrics',
                     'No full ES score without two iid same-model same-condition draws; checkpoints are not iid draws',
                     'Diagnostic fixed-root FK and one paired GT do not certify perceptual naturalness',
                     'Pointwise distance comparison is not endpoint/parameter gradient or finite optimization proof',
                     'Does not settle training sufficiency or unique objective causality'],
        next_information='Only a mechanism with a new conditional basis for meaningful variation versus jitter, joint angular/spatial effects and non-arm scope should be considered; no repeated interfaces, old ES readout, coefficient scan or automatic model probe.',
        old_quality_STOP=True, default_changed=False, training_authorized_by_this_handoff=False, queued_actions=[])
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
