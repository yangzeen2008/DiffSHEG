"""Publish existing evidence for the independent v3 discussion; no scoring.

Only Python standard-library JSON/CSV/text IO. No checkpoints, arrays, model
imports, training, new trajectory measurement, or evaluator invocation.
"""
import csv
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_results_discussion_v3_CPU_20261107'
RECORDS = ROOT / 'paper-workbench/records'
DRAFT = RECORDS / '2026-11-07-c010-results-discussion-draft-v3.md'
SUMMARY = ROOT / 'logs/c010_saved_endpoint_evaluation_launch_20261106_eval_v2/panel_summary_v1.json'
CONSUMPTION = SUMMARY.parent / 'activation_consumption_v1.json'
SELECTOR = ROOT / 'logs/c010_saved_selector_feasibility_CPU_20261107_v1/feasibility_result_v1.json'


def bind(path):
    raw = path.read_bytes()
    return dict(path=str(path.resolve()), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(name, value):
    with (OUT/name).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def main():
    OUT.mkdir(exist_ok=False)
    record_names = [
        '2026-11-02-c010-feedback-results-discussion-draft-v2.md',
        '2026-11-02-c010-feedback-correction-evidence-review.md',
        '2026-11-02-c010-original-target-identification-feasibility.md',
        '2026-11-07-c010-fixed-pair-complete-panel-result.md',
        '2026-11-07-c010-A-source-local-residual-atlas.md',
        '2026-11-07-c010-correction-signal-eligibility.md',
        '2026-11-07-c010-full-hand-trajectory-signal-screen.md',
        '2026-11-07-c010-saved-selector-feasibility-bound.md']
    source_paths = [SUMMARY, CONSUMPTION, SELECTOR,
                    SELECTOR.parent/'completion_v1.json'] + [RECORDS/n for n in record_names]
    sources = [bind(p) for p in source_paths]
    s = read(SUMMARY)
    c = read(CONSUMPTION)
    assert bind(SUMMARY) == c['summary_binding']
    for declared in s['input_bindings']:
        assert bind(Path(declared['path'])) == declared
        sources.append(declared)
    q = read(SELECTOR)
    prior = read(SELECTOR.parent/'completion_v1.json')
    assert bind(SELECTOR) in prior['output_bindings']
    assert s['numerical_decision'] == 'NO_QUALIFIED_RECIPE_THIS_PANEL'
    assert s['source_count'] == 5 and s['seed_cases'] == 10
    assert q['baseline_only_in_every_case'] is True
    assert q['assignments_meeting_all_strict_cost_constraints'] == 1
    text = DRAFT.read_text(encoding='utf-8')
    a, b = [s['comparisons'][name] for name in ('A_vs_E9','B_vs_E9')]
    labels = ['左臂段内jerk', '左臂幅度绝对误差', '右臂段内jerk',
              '右臂幅度绝对误差', '双臂姿态RMS误差']
    rows = []
    assert len(a['benefit_checks']) == len(b['benefit_checks']) == 5
    for label, av, bv in zip(labels,a['benefit_checks'],b['benefit_checks']):
        assert av['metric'] == bv['metric']
        table_row = '| %s | %.2f%% | %.2f%% |' % (
            label, 100*av['reduction'], 100*bv['reduction'])
        assert table_row in text, table_row
        for arm, value in [('A_nine',av),('B_four',bv)]:
            rows.append(dict(track=arm,label=label,metric=value['metric'],
                             baseline=value['baseline'],candidate=value['candidate'],
                             saved_reduction=value['reduction'],passed=value['passed']))
    with (OUT/'core_benefits_from_saved_summary_v1.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    cost_rows = []
    for comparison, label in [('A_vs_E9','A相对E9'),('B_vs_E9','B相对E9'),('B_vs_A','B相对A')]:
        values=s['comparisons'][comparison]
        assert '| %s | %d | %d | %d |' % (label,values['improvements'],values['regressions'],values['equal']) in text
        cost_rows.append(dict(comparison=comparison,improvements=values['improvements'],
                             regressions=values['regressions'],equal=values['equal'],total=values['cost_rows']))
    with (OUT/'cost_directions_from_saved_summary_v1.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(cost_rows[0]));writer.writeheader();writer.writerows(cost_rows)
    claims = [
        dict(id='V3-D1', finding='A improves all five aggregate cores over E9 on this fixed panel.',
             source=str(SUMMARY),scope='Matched755-update continuation, exposed five recordings/four identities, two seeds.',
             prohibited_inference='Full joint repair, sufficient training, population or independent confirmation.'),
        dict(id='V3-D2', finding='Deleting the five gesture auxiliary terms has no incremental support here.',
             source=str(SUMMARY),scope='Whole five-term bundle at this budget; B is worse on all five aggregate cores.',
             prohibited_inference='Each individual term is necessary or every alternative weight/budget must fail.'),
        dict(id='V3-D3', finding='Both saved recipes fail unchanged all-cost no-regression gate.',
             source=str(SUMMARY),scope='A1047/B1081 regressions among2890 correlated coordinates per comparison.',
             prohibited_inference='No quality gains, statistical failure probability, runtime technical failure.'),
        dict(id='V3-D4', finding='Only all-E9 is cost-feasible when selecting complete saved outputs per case.',
             source=str(SELECTOR),scope='These30 saved60-frame trajectories, arbitrary GT-aware chooser, unchanged strict gate.',
             prohibited_inference='No possible new trajectory, continuous correction or online policy can work.'),
        dict(id='V3-D5', finding='Training sufficiency and population objective bias remain unidentified.',
             source=str(RECORDS/record_names[2]),scope='Finite observed risks and endpoints do not supply the missing Bayes-reference certificate.',
             prohibited_inference='FM inherently jitters, original objective is proven correct or wrong at full convergence.'),
        dict(id='V3-D6', finding='No new executable correction proposal is admitted by this publication.',
             source=str(RECORDS/record_names[1]),scope='Existing failed routes remain closed; new signal must provide actionable inference-available information.',
             prohibited_inference='Writing/provenance work is a new experiment or improved model.')]
    save('claims_and_scope_v1.json',dict(status='WRITING_ONLY_NO_NEW_FORMAL_PROJECT_CLAIM',claims=claims))
    links=[]
    for target in re.findall(r'\]\(([^)]+)\)',text):
        if '://' in target: continue
        path=(DRAFT.parent/target.split('#')[0]).resolve()
        # This receipt is written below, after its link has been checked.
        assert path.exists() or path == OUT/'publication_receipt_v1.json', str(path)
        links.append(str(path))
    assert all(bind(Path(row['path']))==row for row in sources)
    save('source_bindings_v1.json',dict(sources=sources,old_v2_unchanged=True))
    outputs=[DRAFT,Path(__file__),OUT/'core_benefits_from_saved_summary_v1.csv',
             OUT/'cost_directions_from_saved_summary_v1.csv',OUT/'claims_and_scope_v1.json',
             OUT/'source_bindings_v1.json']
    save('publication_receipt_v1.json',dict(status='COMPLETE_EVIDENCE_PUBLICATION_NOT_NEW_EXPERIMENT',
        source_bindings=sources,sources_unchanged=True,output_bindings=[bind(p) for p in outputs],
        verified_core_display_rows=5,exported_core_rows=10,verified_cost_display_rows=3,
        local_links=len(links),formal_novelty_claim_modified=False,frozen_thesis_modified=False,
        model_calls=0,parameter_updates=0,new_generation=0,new_motion_measurements=0,
        new_quality_evaluator_calls=0,arrays_or_weights_loaded=0,background_queue=[]))
    print(json.dumps(dict(status='COMPLETE_EVIDENCE_PUBLICATION_NOT_NEW_EXPERIMENT',
        source_files=len(sources),core_rows=10,cost_rows=3,scoped_claims=6,local_links=len(links),
        old_v2_unchanged=True,model_calls=0,updates=0,new_scores=0),ensure_ascii=False))


if __name__ == '__main__':
    main()
