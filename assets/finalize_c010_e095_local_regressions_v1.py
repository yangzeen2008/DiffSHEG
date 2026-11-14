"""Bind completed CPU local-regression geometry and its unchanged model ledger."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_e095_local_regressions_CPU_20261102'
SOURCE = ROOT / 'logs/c010_e095_own_path_20261102'


def read(p):
    return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p = Path(p)
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return dict(path=str(p), bytes=p.stat().st_size, sha256=h.hexdigest())


def main():
    assert not (OUT / 'final_handoff_v1.json').exists(), 'Exclusive closure, no retry overwrite'
    plan = read(OUT / 'plan_v1.json')
    audit_plan = read(OUT / 'audit_plan_v1.json')
    result = read(OUT / 'local_regression_result_v1.json')
    audit = read(OUT / 'independent_readback_v1.json')
    assert audit['status'] == 'PASS' and audit['scalar_checks'] == 131132
    for receipt in (result, audit):
        for key in ('new_model_calls', 'new_metric_producer_calls', 'new_sampling', 'parameter_updates'):
            assert receipt[key] == 0
        assert receipt['queued_actions'] == [] and receipt['unique_existing_label_sources'] == 1
    assert sum(result['regression_counts']['low_lr'].values()) == 53
    assert sum(result['regression_counts']['control'].values()) == 97
    for b in plan['inputs'] + audit_plan['inputs']:
        assert binding(b['path']) == {k: b[k] for k in ('path', 'bytes', 'sha256')}
    prior = read(SOURCE / 'final_handoff_v1.json')
    ledger = next(b for b in prior['artifacts'] if Path(b['path']).name == 'model_calls_v1.jsonl')
    assert binding(ledger['path']) == ledger
    rows = read(OUT / 'classified_original_regressions_v1.json')['records']
    fixed = [r for r in rows if r['model'] == 'low_lr' and r['category'] == 'face_or_fingers']
    assert len(rows) == 150 and len(fixed) == 26
    assert all(r['family'] != 'world_hand_errors' and r['metric'].split('/')[-1] in
               ('left_fingers', 'right_fingers', 'face', 'mouth_jaw', 'other_face') for r in fixed)
    primary = next(r for r in read(OUT / 'local_cells_v1.json')['records'] if
                   r['model'] == 'low_lr' and r['hand'] == 'RightHand' and r['start'] == 40 and r['stop'] == 50)
    assert primary['world_error_increased'] and not primary['angular_error_increased'] and primary['local_jerk_decreased']
    assert primary['candidate']['local_pose_MSE'] < primary['baseline']['local_pose_MSE']
    gram = [r for r in read(OUT / 'world_bone_gram_v1.json')['records'] if
            r['hand'] == 'RightHand' and r['start'] == 40 and r['stop'] == 50]
    e9 = next(r for r in gram if r['model'] == 'e9')
    low = next(r for r in gram if r['model'] == 'low_lr')
    delta = {k: low[k] - e9[k] for k in ('diagonal_energy', 'cross_energy', 'pairwise_energy')}
    assert delta['diagonal_energy'] < 0 < delta['cross_energy']
    assert abs(delta['diagonal_energy'] + delta['cross_energy'] - delta['pairwise_energy']) < 1e-9
    docs = [ROOT / 'paper-workbench/records/2026-11-02-c010-e095-local-regression-geometry.md',
            ROOT / 'paper-workbench/C010_CURRENT.md', ROOT / 'paper-workbench/tasks.md',
            ROOT / 'paper-workbench/README.md', ROOT / 'PAPER_WORKBENCH.md']
    scripts = [ROOT / 'assets' / n for n in ('analyze_c010_e095_local_regressions_v1.py',
               'audit_c010_e095_local_regressions_v1.py', Path(__file__).name)]
    metric_sources = [ROOT / 'utils/rollout_objectives.py', ROOT / 'utils/c010_arm_screen_metrics.py']
    artifacts = [binding(p) for p in sorted(OUT.iterdir()) if p.is_file()]
    total = sum(b['bytes'] for b in artifacts)
    assert total < plan['output_bytes_cap']
    handoff = dict(
        status='COMPLETE_LOCAL_REGRESSION_GEOMETRY_AND_SCOPE_INFERENCE_NOT_QUALITY_ADMISSION',
        client_date='2026-11-02', case=plan['case'], regression_counts=result['regression_counts'],
        cooccurrence=result['cooccurrence'], primary_cell=primary, primary_gram=gram, primary_energy_delta_cm2=delta,
        actual=dict(new_model_calls=0, new_metric_producer_calls=0, new_sampling=0, parameter_updates=0,
                    unique_previously_open_label_sources=1, structured_label_payload_parses=2,
                    label_byte_hash_reads_counted_separately=True, local_comparison_cells=28,
                    gram_records=56, old_regression_rows=150, old_scalar_parity_checks=226),
        ownership_constraint=dict(
            scope='Only if full low-LR output is the base, 24 arm columns may change, and all other168 local columns remain exact',
            immutable_local_regression_fields=fixed,
            conclusion='All26 local face/finger regressions remain unchanged, so that restricted combination cannot clear the full strict gate',
            basis='Direct local-channel dependence of original physical/group/amplitude and local-pose definitions; no perturbation/candidate test',
            does_not_imply='Not impossibility for another base/full model, and not a claim world hand/finger metrics are independent of arms'),
        interpretation='Local angular amplitude/pose/jerk improvements need not improve hand-space amplitude: decreased negative world-bone cross cancellation explains this exposed cell. Gram terms are not joint-causal responsibility.',
        limitations=['One exposed TRAIN source/seed, no independent confirmation or full quality gate',
                     'Native10-frame blocks differ from actual generation-window/seam supports',
                     'Fixed-zero-root and unmodeled-identity diagnostic FK, no contact/root-motion guarantee',
                     'Cooccurrence is not a necessary tradeoff; Gram is exact kinematic accounting, not training causality',
                     'Historical recovered feature field byte identity remains uncertified'],
        independent_audit=audit, source_neural_call_ledger_unchanged=ledger,
        inputs_rechecked=plan['inputs'], audit_inputs_rechecked=audit_plan['inputs'],
        metric_dependency_sources=[binding(p) for p in metric_sources], scripts=[binding(p) for p in scripts],
        artifacts=artifacts, documentation=[binding(p) for p in docs], output_bytes_before_handoff=total,
        next_information='Any new candidate must explain joint local-angular and world-trajectory effects plus non-arm baseline regressions before quality admission; old reference anchoring/compositions stay closed.',
        local_regression_localization_complete=True, full_quality_gate_evaluated=False,
        old_quality_STOP=True, default_changed=False, training_authorized_by_this_handoff=False, queued_actions=[])
    with (OUT / 'final_handoff_v1.json').open('x', encoding='utf8') as f:
        json.dump(handoff, f, ensure_ascii=False, indent=2, allow_nan=False)
    links = re.findall(r'\]\(([^)]+)\)', docs[0].read_text('utf8'))
    for link in links:
        if '://' not in link:
            assert (docs[0].parent / link.split('#')[0]).resolve().exists(), link
    print(json.dumps(dict(status=handoff['status'], new_model_calls=0, new_metric_producer_calls=0,
                         new_sampling=0, updates=0, report_links_checked=len(links),
                         output_bytes=sum(p.stat().st_size for p in OUT.iterdir() if p.is_file()),
                         handoff=str(OUT / 'final_handoff_v1.json')), ensure_ascii=False))


if __name__ == '__main__':
    main()
