"""Strict native finite acceptance; the local derivative model cannot accept a point."""
import math


def evaluate(np, torch, bank, points, reference, requirements, floors, intervals,
             contract, coverage, budget, require):
    from assets.fixed_point_gate_e342_v1 import evaluate as original_evaluate
    require(set(points) == {'anchor_E346', 'fixed_candidate', 'baseline_B1'}, 'Exact three real outputs')
    result = original_evaluate(np, torch, bank,
        dict(anchor_theta1=points['anchor_E346'], fixed_candidate=points['fixed_candidate'], baseline_B1=points['baseline_B1']),
        reference, requirements, floors, intervals, budget, require)
    for key in ('metrics', 'profiles'):
        result[key]['anchor_E346'] = result[key].pop('anchor_theta1')
    for row in result['independent_amplitude_checks']:
        if row['point'] == 'anchor_theta1':
            row['point'] = 'anchor_E346'
    native, anchor = result['profiles']['fixed_candidate'], result['profiles']['anchor_E346']
    caps = {r['metric']: r['required_maximum'] for r in result['all173_dual_reference_metric_rows']}
    known = {r['metric']: r for r in coverage['rows']}
    require(len(known) == 173 and set(native) == set(anchor) == set(known) == set(caps)
            and all(math.isfinite(x) for profile in result['profiles'].values() for x in profile.values()),
            'All173 complete finite profiles; no missing native scalar')
    require(all(anchor[k] == r['current_value'] and caps[k] == r['original_cap']
                and r['current_passed'] == (anchor[k] <= caps[k]) for k, r in known.items()),
            'Exact immutable E346 baseline values and original dual-reference caps')
    canonical = []
    for row in contract['actual_acceptance']['canonical42_native_predicates']:
        key, cap = row['metric'], row['strict_dual_reference_cap']
        require(row['scientific_tolerance'] == 0 and caps[key] == cap, 'Unchanged strict canonical42 native cap')
        canonical.append(dict(region=row['region'], metric=key, value=native[key],
            required_maximum=cap, excess=native[key] - cap, passed=bool(native[key] <= cap)))
    require(len(canonical) == len({r['region'] for r in canonical}) == 42,
            'All42 original regions use direct native absolute amplitude error')
    # The older squared-energy intervals have rounded endpoints and are B1-only;
    # preserve them as diagnostics, never use them to accept or reject this point.
    result['legacy_B1_rounded_energy_interval_rows_diagnostic_only'] = result.pop('all42_region_rows')
    result['legacy_B1_rounded_energy_intervals_passed_diagnostic_only'] = result['passed_original42_regions']
    result['all42_region_rows'] = canonical
    result['passed_original42_regions'] = sum(r['passed'] for r in canonical)
    changes = []
    for key in sorted(native):
        changes.append(dict(metric=key, E346_value=anchor[key], actual_candidate_value=native[key],
            original_cap=caps[key], was_passing=known[key]['current_passed'], actual_passed=native[key] <= caps[key],
            actual_change=native[key] - anchor[key], worsened=native[key] > anchor[key],
            new_failure=known[key]['current_passed'] and native[key] > caps[key],
            derivative_available=known[key]['parameter_gradient_at_E346_available']))
    passing = [r for r in changes if r['was_passing']]
    require(len(passing) == 147 and sum(not r['was_passing'] for r in changes) == 26,
            'All147 previously passing guards and26 failed targets evaluated')
    result['all173_actual_changes_from_E346'] = changes
    result['all147_current_passing_guard_changes'] = passing
    result['every_numeric_worsening_even_below_cap'] = [r for r in passing if r['worsened']]
    result['new_failed_previously_passing_guards'] = [r for r in passing if r['new_failure']]
    accepted = (result['passed_original173_metrics'] == 173 and result['passed_original42_regions'] == 42
        and result['passed_lower_floors'] == 1440 and result['existential_upper_guard_passed']
        and result['physical_min_branch']['native_min_error_gate']
        and not result['new_failed_previously_passing_guards'])
    result.update(status='PASS_FIXED_POINT_FULL_NATIVE_CPU_REVIEW', full_finite_gate_accepted=bool(accepted),
        canonical42_use_exact_native_absolute_errors=True, scientific_tolerance=0,
        all147_current_passing_metrics_evaluated=True, finite_response_estimate_used_for_acceptance=False,
        quality='LOCAL_GATE_PASS_REQUIRES_INDEPENDENT_CONFIRMATION' if accepted else 'LOCAL_REGRESSION_STOP',
        training_authorized=False, checkpoint_promotion_authorized=False, sealed_holdout_read=False)
    budget()
    return result
