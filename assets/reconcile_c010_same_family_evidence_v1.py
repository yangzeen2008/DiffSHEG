"""Reconcile saved scalar evidence; no model, array, target or checkpoint APIs."""
from pathlib import Path
from decimal import Decimal
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import bounded_json, file_binding, require

OUT = ROOT / 'logs/c010_same_family_evidence_reconciliation_CPU_20261026'
JSONS = {
    'ce8': 'logs/c010_ce2_fixed_single_attempt_20261024T212119Z/completed_result_interpretation_v1.json',
    'ce_strength': 'logs/c010_ce2_intervention_strength_20261025/analysis_result_v1.json',
    'c32_operation': 'logs/c010_C32_resource_ready_20261025T043205Z/actual_run/calibration_decision_v1.json',
    'c32_quality': 'logs/c010_C32_quality_real_20261025T044640Z/final_handoff_v1.json',
    'uw_learning': 'logs/c010_x2_learning_real_20261025T095851Z/actual_run/CPU_readback_v1.json',
    'uw_quality': 'logs/c010_cache_completion_v4_real_20261025T135818Z/CPU_result_audit_v5.json',
    'w544_learning': 'logs/c010_W32_plus512_pinned_real_20261025T175845Z/report_metrics_v1.json',
    'w544_quality': 'logs/c010_W544_quality_real_20261025T181929Z/report_metrics_v1.json',
    'previous': 'logs/c010_three_direction_guard_review_CPU_20261026/final_handoff_v1.json',
}
RECORDS = [
    '2026-10-25-c010-e095-fixed-risk-discrimination-result.md',
    '2026-10-25-c010-original-objective-head-control.md',
    '2026-10-25-c010-ce2-completed-inconclusive-result.md',
    '2026-10-25-c010-ce2-intervention-strength-audit.md',
    '2026-10-25-c010-c32-real-calibration-result.md',
    '2026-10-25-c010-c32-zero-update-quality.md',
    '2026-10-25-c010-whitened-finite-learning-design.md',
    '2026-10-25-c010-x2-real-learning-and-quality-throughput-stop.md',
    '2026-10-25-c010-cache31-plus1-completion-v4.md',
    '2026-10-26-c010-pinned-W32-plus512-actual-run.md',
    '2026-10-26-c010-W544-fixed16-actual-quality.md',
    '2026-10-26-c010-branch-intervention-v3-actual-run.md',
]


def main():
    start = time.monotonic()
    require(not OUT.exists(), 'Exclusive reconciliation directory')
    paths = [ROOT / n for n in JSONS.values()]
    paths += [ROOT / 'paper-workbench/records' / n for n in RECORDS]
    paths += [ROOT / 'logs/c010_three_direction_guard_review_CPU_20261026/disabled_next_evidence_reconciliation_v1.json', Path(__file__)]
    bindings = [file_binding(p) for p in paths]
    require(all(b['bytes'] <= 8 << 20 for b in bindings), 'Bounded saved metadata only')
    OUT.mkdir()
    bounded_json(OUT / 'frozen_inputs_v1.json', dict(inputs=bindings, CPU_seconds_cap=180,
        mode='Saved Markdown and bounded JSON only; no binding recursion into payloads.'))
    d = {k: json.loads((ROOT / p).read_text(encoding='utf8')) for k, p in JSONS.items()}
    checks = []

    def check(ok, label):
        require(ok, label)
        checks.append(label)

    check(d['ce8']['updates_by_recipe'] == {'C_original_full_nine_term': 8, 'E_complete_self_history_full_ES': 8}, 'Actual C8 and E8 remain matched eight-update comparison')
    check(d['ce8']['control_sources_passing'] == 1 and not d['ce8']['control_optimized'], 'C8 original manipulation gate insufficient')
    check(d['ce_strength']['actual_initial_heads_equal'], 'Saved audit confirms identical old-head initialization')
    for r in d['c32_operation']['checks']:
        drop = Decimal(str(r['baseline'])) - Decimal(str(r['candidate']))
        threshold = Decimal('0.00001') + Decimal('0.0001') * Decimal(str(r['baseline']))
        check(drop > threshold and r['passed'], 'C32 original fixed source gate ' + str(r['source_index']))
    check(d['c32_operation']['control_optimized'] and len(d['c32_operation']['checks']) == 4, 'C32 operation passes four sources')
    check(d['c32_quality']['endpoint_update'] == 32 and d['c32_quality']['quality_decision'] == 'REGRESSION_STOP', 'Later C32 quality supersedes its old not-evaluated stage')
    check(d['c32_quality']['actual_generation_fields'] == 25600 and d['c32_quality']['resources_closed'], 'Saved C32 complete quality support')
    check(d['uw_learning']['terminal_kind'] == 'PAIR_OPTIMIZATION_PASS' and d['uw_learning']['finite_step_receipts'] == 64, 'U32/W32 both actual learning endpoints')
    check(d['uw_quality']['quality_metrics_complete'] and d['uw_quality']['decision'] == 'NO_MATCHED_JOINT_SUPPORT_STOP', 'Completed recovered U/W quality supersedes early throughput STOP only for same endpoints')
    check(d['uw_quality']['original_attempt_publication_failed'] and d['uw_quality']['original_completion_still_absent'], 'Retain U/W original publication failure')
    check(all(x['passed'] for x in d['w544_learning']['source_total_loss']), 'W32 to W544 original operation gate passes four sources')
    check(d['w544_quality']['interpretation'] == 'WEAK_EFFECT_FAILURE_INCONCLUSIVE', 'W544 quality does not establish strong deployment correction')
    check(not d['w544_quality']['strength']['both_arms_meet_necessary_floor'], 'W544 both-arm necessary strength criterion not met')
    c = 'C_original_full_nine_term'
    e = 'E_complete_self_history_full_ES'
    rows = [dict(id='C8', family='old34392_head', parent='E9 plus identical zero-output head', base='shared_CE0',
        supervision='original_nine_noisy_GT_bridge', updates=8, original_operation_passed=1, original_operation_total=4,
        quality=d['ce8']['core'][c]['gate_decision'], core_percent_change=d['ce8']['core'][c]['core_percent_change'],
        normalized_output_response_median_percent=d['ce_strength']['response_summary'][c]['response_percent_min_median_max'][1]),
        dict(id='E8', family='old34392_head', parent='E9 plus identical zero-output head', base='shared_CE0',
        supervision='complete_own_history_endpoint_ES', updates=8, original_operation_passed=None,
        operation_note='Original loss gate is the C manipulation check,not an E gate. Saved ES monitor is not uniformly improved across all four sources.',
        quality=d['ce8']['core'][e]['gate_decision'], core_percent_change=d['ce8']['core'][e]['core_percent_change'],
        normalized_output_response_median_percent=d['ce_strength']['response_summary'][e]['response_percent_min_median_max'][1]),
        dict(id='C32', family='old34392_head', parent='same E9/head/schedule as C8;record reports exact step8 identity', base='shared_CE0',
        supervision='original_nine_noisy_GT_bridge', updates=32, original_operation_passed=4, original_operation_total=4,
        quality=d['c32_quality']['quality_decision'], core_percent_change=d['c32_quality']['core_changes'],
        normalized_output_response_median_percent=None, output_response_note='Saved record median0.489455%;scalar definition differs from physical jerk rho.'),
        dict(id='U32', family='new3096_split_adapter_identity_root', parent='frozen E9 plus frozen C32', base='C32_plus_zeroV',
        supervision='original_nine_noisy_GT_bridge', updates=32, original_operation_passed=4, original_operation_total=4,
        quality=d['uw_quality']['numerical_gates']['fresh_unwhitened'], core_percent_change=d['uw_quality']['core_checks']['fresh_unwhitened']),
        dict(id='W32', family='new3096_split_adapter_symmetric_root', parent='frozen E9 plus frozen C32', base='C32_plus_zeroV',
        supervision='original_nine_noisy_GT_bridge', updates=32, original_operation_passed=4, original_operation_total=4,
        quality=d['uw_quality']['numerical_gates']['fresh_symmetric_whitened'], core_percent_change=d['uw_quality']['core_checks']['fresh_symmetric_whitened']),
        dict(id='W544', family='new3096_split_adapter_symmetric_root', parent='actual W32 parameters and own Adam at32', base='W32',
        supervision='original_nine_noisy_GT_bridge', updates=512, absolute_endpoint=544, original_operation_passed=4, original_operation_total=4,
        quality=d['w544_quality']['numerical_gate'], core_percent_change=d['w544_quality']['comparisons']['E9']['core'],
        jerk_correction_rho=d['w544_quality']['strength'])]
    # Normalize existing scalar displays only; do not compute any physical metric.
    for row in rows:
        cells = []
        for x in row.pop('core_percent_change'):
            pct = x.get('percent_change', x.get('change_percent'))
            if pct is None:
                pct = -100 * x['reduction']
            if 'baseline' in x:
                calc = 100 * (Decimal(str(x['candidate'])) / Decimal(str(x['baseline'])) - 1)
                check(abs(calc - Decimal(str(pct))) < Decimal('1e-10'), row['id'] + ' saved scalar change ' + x['metric'])
            cells.append(dict(metric=x['metric'],change_percent=pct))
        row['core_changes_percent_lower_is_better'] = cells
        check(len(cells) == 5, row['id'] + ' all five original core coordinates retained')
    edges = [dict(pair=['C8','E8'],changed='supervision formula plus history/input path',same_trainable_family=True,
        matched_updates=True,matched_parent=True,interpretation='Existing matched finite comparison;weak effects and C operation1/4 prevent decisive causal exclusion.'),
        dict(pair=['C8','C32'],changed='original-objective update budget8 to32',same_trainable_family=True,
        matched_updates=False,matched_parent=True,interpretation='Original control manipulation repaired;deployment quality still STOP. No E32 comparator in the reviewed registry.'),
        dict(pair=['U32','W32'],changed='parameter geometry and calibrated step scale',same_trainable_family='same capacity/features,different coordinates',
        matched_updates=True,matched_parent=True,interpretation='Both use original objective;not C-versus-E supervision comparison.'),
        dict(pair=['W32','W544'],changed='512 additional original-objective updates with own restored Adam',same_trainable_family=True,
        matched_updates=False,matched_parent='continuation,not parallel reset',interpretation='Same-family optimization extension;not an ES-supervised branch.'),
        dict(pair=['C32','E8'],changed='supervision AND budget',same_trainable_family=True,
        matched_updates=False,matched_parent=True,interpretation='Cannot promote to matched-budget target-causality comparison.'),
        dict(pair=['E8','W544'],changed='family,base point,geometry,budget AND objective/context',same_trainable_family=False,
        matched_updates=False,matched_parent=False,interpretation='Cannot patch missing adequate E comparison with W544.')]
    bounded_json(OUT / 'same_family_evidence_table_v1.json', dict(rows=rows,comparison_edges=edges,
        original_network_E095=dict(family='original_network',comparison='E9 versus two E14 original-objective continuations',additional_updates=755,
        evidence_level='Bound Markdown result record,not raw re-audit',finding='Fixed train/dev original risk decreased without joint quality;no alternate objective branch.'),
        metrics_note='Normalized output response percent,original risk percent and SO3 jerk correction rho have different definitions;no shared strength cutoff introduced.'))
    decision = dict(status='CAUSAL_COMPARISON_GAP_IDENTIFIED_NO_TRAINING_READONLY_RECONCILIATION_CLOSED',
        strongest_existing='Original risk improvement does not guarantee joint deployment benefit,including same34392 C32 and same3096 W32-toW544 evidence.',
        missing='Adequately manipulated same-family same-parent original-objective versus own-history supervision comparison. E8 exists but weak;reviewed registry contains no completed E32 quality chain.',
        absence_scope='Scoped C010 record catalog plus named saved results,not exhaustive filesystem absence or impossibility.',
        factors_not_isolated=['training amount and optimizer trajectory','trainable representation and residual transfer','loss formula versus history/context distribution','multiple physical quality requirements'],
        future_discriminating_comparison='If learning is reconsidered,complete a prespecified same-family supervision comparison with both-arm intervention checks and original joint quality,using C32 lineage where actually compatible;not simply repeat8 steps or append original W training.',
        update_count32_is_sufficient=False,physical_strength5percent_is_sufficient=False,
        C32_is_unconditional_dropin_control=False,reason='A future design must bind parent,initialization,draw schedule,training support,optimizer and budget;formula and context remain a combined intervention unless separated.',
        next_under_current_constraint='No new experiment queued. Preserve table and explicitly report the causal limit;do not create another readiness/interface/gradient loop.',
        training_admitted=False,queued_GPU=False,original_gates_unchanged=True,queued_actions=[])
    bounded_json(OUT / 'causal_gap_decision_v1.json', decision)
    for b in bindings:
        check(file_binding(b['path']) == b, 'Frozen input unchanged ' + Path(b['path']).name)
    check('torch' not in sys.modules and 'numpy' not in sys.modules, 'No model or array library imported')
    check(time.monotonic()-start < 180, 'Bounded CPU analysis')
    bounded_json(OUT / 'CPU_result_v1.json', dict(status='SAVED_SCALAR_FAMILY_RECONCILIATION_PASS', checks=len(checks),
        check_labels=checks,CPU_seconds=time.monotonic()-start,new_model_calls=0,new_sampling=0,AD=0,updates=0,
        checkpoint_reads=0,target_payload_reads=0,motion_or_normal_array_reads=0,queued_actions=[]))
    print(json.dumps(dict(status=decision['status'],rows=len(rows),comparisons=len(edges),checks=len(checks))))


if __name__ == '__main__':
    main()
