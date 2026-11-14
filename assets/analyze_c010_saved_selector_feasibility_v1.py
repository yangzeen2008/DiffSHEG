"""Necessary feasibility of selecting complete saved E9/A/B trajectories.

Reads only published JSON cost rows and rule source; never imports a scorer,
model, tensor/array library, or training entry point. GT-dependent costs are
used for a post-hoc upper bound, never for a deployable selector.
"""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'logs/c010_saved_endpoint_evaluation_real_20261106_eval_v2'
OUT = ROOT / 'logs/c010_saved_selector_feasibility_CPU_20261107_v1'
RULE = ROOT / 'utils/c010_auxiliary_bundle_quality_v1.py'


def binding(path):
    raw = path.read_bytes()
    return dict(path=str(path.resolve()), bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest())


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(name, value):
    with (OUT / name).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def main():
    start = time.monotonic()
    OUT.mkdir(exist_ok=False)
    inputs = [binding(RUN / 'quality_decision/index.json'), binding(RULE)]
    save('plan_v1.json', dict(
        status='QUESTION_FIXED_BEFORE_COST_ROW_ANALYSIS',
        question='Can choosing one whole saved 60-frame E9/A/B output per source/seed meet the unchanged no-regression gate and obtain a nontrivial gain?',
        scope='Ten already exposed cases; each chosen output retains its own already generated history. No concatenation, blending, new seed, earlier endpoint or online route.',
        test='A/B is feasible for a case only if none of its 289 published physical costs exceeds paired E9. E9 equality is always feasible. Count the Cartesian product of casewise feasible sets.',
        interpretation='Only E9 feasible everywhere implies no selector on these saved outputs can add any gain, even with perfect GT access. Otherwise this necessary test alone does not establish a qualifying selector.',
        unchanged_inputs=inputs,
        no_model_no_array_no_scorer=True))
    index = read(RUN / 'quality_decision/index.json')
    assert index['decision'] == 'NO_QUALIFIED_RECIPE_THIS_PANEL'
    assert index['motion_measurements_recomputed'] is False
    groups = {}
    total_counts = {}
    for label, arm in [('A_vs_E9', 'A_nine'), ('B_vs_E9', 'B_four')]:
        comp = index['comparisons'][label]
        assert comp['baseline_track'] == 'E9' and comp['candidate_track'] == arm
        rows = []
        for receipt in comp['all_cost_differences']['parts']:
            path = Path(receipt['path'])
            # Every analysis read must be within this already published run.
            assert path.resolve().parent == (RUN / 'quality_decision').resolve()
            assert binding(path) == receipt
            inputs.append(receipt)
            rows.extend(read(path))
        assert len(rows) == comp['all_cost_differences']['length'] == 2890
        mapped = {}
        for row in rows:
            key = (row['clip'], row['seed'], row['metric'])
            assert key not in mapped
            assert all(type(row[k]) in (int, float) and math.isfinite(row[k])
                       for k in ('baseline', 'candidate', 'delta'))
            assert row['delta'] == row['candidate'] - row['baseline']
            assert row['metric'].startswith(('native173/', 'segment_errors/', 'world_hand_errors/'))
            mapped[key] = row
        total_counts[arm] = dict(total=len(rows),
            regressions=sum(r['candidate'] > r['baseline'] for r in rows),
            improvements=sum(r['candidate'] < r['baseline'] for r in rows),
            equal=sum(r['candidate'] == r['baseline'] for r in rows))
        assert total_counts[arm]['regressions'] == comp['regressions']['length']
        groups[arm] = mapped
    assert groups['A_nine'].keys() == groups['B_four'].keys()
    cases = defaultdict(list)
    for key, row in groups['A_nine'].items():
        assert row['baseline'] == groups['B_four'][key]['baseline']
        cases[key[:2]].append(key)
    assert len(cases) == 10
    assert len({key[0] for key in cases}) == 5
    assert {key[1] for key in cases} == {1234, 4321}
    results = []
    assignments = 1
    for (clip, seed), keys in sorted(cases.items()):
        assert len(keys) == 289
        allowed = ['E9']
        arms = {}
        for arm in ('A_nine', 'B_four'):
            rows = [groups[arm][k] for k in keys]
            regressions = sorted((r for r in rows if r['candidate'] > r['baseline']),
                                 key=lambda r: r['metric'])
            if not regressions:
                allowed.append(arm)
            arms[arm] = dict(costs=289, regressions=len(regressions),
                improvements=sum(r['candidate'] < r['baseline'] for r in rows),
                no_regression_feasible=not regressions,
                # One reproducible witness suffices to exclude a whole output.
                exclusion_witness=regressions[0] if regressions else None,
                by_profile={p:sum(r['metric'].startswith(p+'/') for r in regressions)
                            for p in ('native173', 'segment_errors', 'world_hand_errors')})
        assignments *= len(allowed)
        results.append(dict(clip=clip, seed=seed, feasible_whole_outputs=allowed, arms=arms))
    only_baseline = all(r['feasible_whole_outputs'] == ['E9'] for r in results)
    result = dict(status='POSTHOC_SAVED_COST_FEASIBILITY_NOT_NEW_QUALITY_EVALUATION',
        candidate_trajectories=30, case_count=10, coordinates_per_case=289,
        rows_read=5780, total_counts=total_counts, cases=results,
        possible_whole_output_assignments=3**10,
        assignments_meeting_all_strict_cost_constraints=assignments,
        nonbaseline_assignments_meeting_all_strict_cost_constraints=assignments-1,
        baseline_only_in_every_case=only_baseline,
        full_gate_feasible_nontrivial_selector=False if only_baseline else 'NOT_ESTABLISHED',
        reason='The sole cost-feasible assignment is unchanged E9, whose gain over itself is exactly zero.'
               if only_baseline else 'Some nonbaseline output survives necessary costs; no gain aggregation is evaluated here.',
        independently_confirmed=False,
        naturalness='NOT_MEASURED',
        decision='CLOSE_SELECTOR_SEARCH_FOR_THIS_SAVED_POOL' if only_baseline else 'NECESSARY_TEST_INCONCLUSIVE',
        limits=['GT-dependent post-hoc upper bound, not a deployment policy.',
                'Does not rule out new trajectories, continuous corrections or different candidate sets.',
                'Joint/time splicing and switching online history change the trajectory; old cost rows cannot certify them.',
                'No relaxed tolerance, averaged-away regression, new holdout or population conclusion.'])
    save('feasibility_result_v1.json', result)
    unchanged = all(binding(Path(r['path'])) == r for r in inputs)
    assert unchanged
    save('completion_v1.json', dict(status='COMPLETE', elapsed_seconds=time.monotonic()-start,
        input_bindings=inputs, inputs_unchanged=unchanged,
        output_bindings=[binding(OUT/'plan_v1.json'), binding(OUT/'feasibility_result_v1.json')],
        analysis_script=binding(Path(__file__)),
        model_calls=0, updates=0, new_generation=0, new_motion_measurements=0,
        new_quality_evaluator_calls=0, arrays_or_weights_loaded=0, background_queue=[]))
    print(json.dumps(dict(status=result['status'], case_regressions=[
        dict(clip=r['clip'],seed=r['seed'], A=r['arms']['A_nine']['regressions'],
             B=r['arms']['B_four']['regressions'], feasible=r['feasible_whole_outputs']) for r in results],
        possible_assignments=3**10, cost_feasible_assignments=assignments,
        decision=result['decision'], inputs_unchanged=unchanged),ensure_ascii=False))


if __name__ == '__main__':
    main()
