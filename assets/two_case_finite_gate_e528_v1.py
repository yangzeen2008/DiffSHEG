"""Value-only conjunction of frozen per-case gates; no fitting or model calls."""
from decimal import Decimal
from fractions import Fraction as F
import math


def require(value, message):
    if not value: raise ValueError(message)


def number(value):
    require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value),
            'Finite actual saved scalar, not bool or guessed value')
    return F(value)


def evaluate_case(case, native_values, primitive_values):
    guards = case['native173']; primitives = case['physical_primitives']
    require(len(guards) == 173 and len({r['metric'] for r in guards}) == 173
        and set(native_values) == {r['metric'] for r in guards}, 'Every original173 native scalar')
    require(len(primitives) == len(primitive_values) == 5985
        and [r['index'] for r in primitives] == list(range(5985)), 'All5985 original primitive positions')
    require(case['scientific_tolerance'] == 0, 'No scientific tolerance relaxation')
    native = [dict(metric=r['metric'], value=native_values[r['metric']], cap=r['cap'],
        passed=number(native_values[r['metric']]) <= number(r['cap'])) for r in guards]
    native_by_key = {r['metric']: r for r in native}
    values = list(map(number, primitive_values)); failures = []
    for v, row in zip(values, primitives):
        for side, excess in ((2*row['index'], v-F(Decimal(row['upper_exact']))),
                             (2*row['index']+1, F(Decimal(row['lower_exact']))-v)):
            if excess > 0: failures.append(dict(original_side_index=side, key=row['key'], excess=float(excess)))
    canonical = case['canonical42']; floor_links = case['floor1440']; obligations = case['OR7']
    require(len(canonical) == 42 and len(floor_links) == 1440 and len(obligations) == 7,
            'Every original42/1440/7 obligation')
    require(len({r['region'] for r in canonical}) == 42 and all(r['metric'] in native_by_key for r in canonical),
            'Original canonical aliases with unique regions')
    regions = [dict(region=r['region'], metric=r['metric'], passed=native_by_key[r['metric']]['passed']) for r in canonical]
    floors = [dict(primitive_index=r['primitive_index'], passed=values[r['primitive_index']] >= number(r['original_floor']['required_raw_floor']))
              for r in floor_links]
    groups = []
    for group in obligations:
        require(group['operator'] in ('some_cell_ge', 'some_cell_le'), 'Explicit original OR operator')
        threshold = F(Decimal(group['bound_exact'])); indices = group['candidate_primitive_indices']
        require(indices and len(set(indices)) == len(indices) and all(i in range(5985) for i in indices), 'Exact original OR supports')
        count = sum(values[i] >= threshold if group['operator'] == 'some_cell_ge' else values[i] <= threshold for i in indices)
        groups.append(dict(metric=group['metric'], operator=group['operator'], candidate_count=len(indices),
                           satisfying_count=count, passed=count > 0, witness_selected=False))
    require(sum(r['candidate_count'] for r in groups) == 13680, 'All13680 OR alternatives checked')
    passed = all(r['passed'] for r in native+regions+floors+groups) and not failures
    return dict(case_id=case['case_id'], all_guards_passed=passed, passed_native173=sum(r['passed'] for r in native),
        passed_canonical42=sum(r['passed'] for r in regions), passed_floor1440=sum(r['passed'] for r in floors),
        failed_native_metrics=[r['metric'] for r in native if not r['passed']],
        failed_physical_sides=failures, OR_groups=groups, all173_native_rows=native,
        direct_native_and_exact_physical_both_required=True)


def evaluate_joint(contract, observations):
    require(contract['schema'] == 'E528_TWO_DEVELOPMENT_CASE_FINITE_CONJUNCTION_V1'
        and contract['acceptance_rule'] == 'EVERY_FIXED_CASE_EVERY_ORIGINAL_GATE', 'Fixed conjunction schema')
    cases = contract['cases']; ids = {r['case_id'] for r in cases}
    require(len(cases) == len(ids) == 2 and not (set(observations)-ids), 'Exactly two named cases, no replacement case')
    missing = sorted(ids-set(observations))
    if missing:
        return dict(status='INCOMPLETE_NO_ADMISSION', joint_passed=False, missing_cases=missing, cases=[])
    results = []
    for case in cases:
        seen = observations[case['case_id']]
        require(seen['point_state_hash'] == contract['fixed_diagnostic_point_state_hash'], 'Same frozen diagnostic E521 state')
        require(seen['native_values_binding'] == case['saved_native_values_binding']
            and seen['primitive_values_binding'] == case['saved_primitive_values_binding'], 'Exact frozen saved observations')
        results.append(evaluate_case(case, seen['native_values'], seen['primitive_values']))
    return dict(status='COMPLETE_TWO_CASE_SAVED_VALUE_REVIEW', joint_passed=all(r['all_guards_passed'] for r in results),
        missing_cases=[], cases=results, pooled_score_used=False, per_case_scientific_tolerance=0,
        joint_linear_feasibility='UNKNOWN_NO_COMMON_ANCHOR_RESPONSE_MATRIX', training_admitted=False)
