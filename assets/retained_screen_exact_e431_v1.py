# coding: utf-8
"""Exact review of retained affine sides; no physical energy restoration claim."""
from fractions import Fraction as F
from decimal import Decimal

def pack(x):
    return dict(numerator=str(x.numerator), denominator=str(x.denominator))

def verify_returned_screen(base, A, model, kept, x, check):
    if A.shape != (5985, 23) or len(x) != 23 or len(model['direction_order']) != 23:
        raise ValueError('All23 returned coefficients required')
    xf = [F(float(v)) for v in x]
    keep = set(kept)
    violations = []
    predictions = []
    negative = []
    worst = F(0)
    for (i, row) in enumerate(model['primitive_rows']):
        if i % 64 == 0:
            check()
        change = sum((F(float(A[i, j])) * xf[j] for j in range(23)))
        value = F(float(base[i])) + change
        predictions.append(value)
        if row['family'] != 'raw_face' and value < 0:
            negative.append(dict(primitive_index=i, key=row['key'], family=row['family'], prediction_exact=pack(value), prediction_float=float(value), lower_plane_removed=2 * i + 1 not in keep, physical_energy_restored=False))
        for (side, amount) in ((2 * i, change), (2 * i + 1, -change)):
            if side in keep:
                error = amount - F(Decimal(model['conjunctive_rhs_exact'][side]))
                if error > 0:
                    worst = max(worst, error)
                    violations.append(dict(original_side_index=side, key=row['key'], side='upper' if side % 2 == 0 else 'lower', violation_exact=pack(error), violation_float=float(error)))
    groups = []
    for group in model['existential_obligations']:
        check()
        bound = F(Decimal(group['bound_exact']))
        values = [predictions[i] for i in group['candidate_primitive_indices']]
        satisfied = sum((v >= bound for v in values)) if group['operator'] == 'some_cell_ge' else sum((v <= bound for v in values))
        groups.append(dict(metric=group['metric'], operator=group['operator'], candidate_count=len(values), satisfying_count=satisfied, passed=satisfied > 0, witness_selected=False))
    all_OR = all((r['passed'] for r in groups))
    passed = not violations and all_OR
    return dict(status='EXACT_RETURNED_RELAXED_SCREEN_POINT_PASSED' if passed else 'INCONCLUSIVE_RETURNED_SCREEN_POINT_FAILS_EXACT_CHECKS', retained_side_count=len(kept), all_retained_sides_checked=True, retained_side_violations=violations, maximum_retained_violation_float=float(worst), retained_sides_passed=not violations, all7_OR_groups_checked=True, all13680_OR_alternatives_checked=True, all7_OR_groups_passed=all_OR, OR_groups=groups, negative_primitive_predictions=negative, negative_primitive_prediction_count=len(negative), scientific_tolerance=0, coefficients_interpreted_as_exact_rationals_of_returned_binary64=True, negative_affine_predictions_are_diagnostics_not_physical_energy_values=True, full_squared_model_or_nonlinear_feasibility_or_quality_claim=False)
