"""Exact small-support proof multipliers for saved affine inequalities."""
from fractions import Fraction as F


def require(test, message):
    if not test:
        raise ValueError(message)


def refine_weights(rows):
    require(bool(rows), 'Nonempty support')
    dimensions = len(rows[0]['slack_derivatives_exact'])
    count = len(rows)
    require(dimensions in (2, 3, 4, 5) and count <= dimensions+1, 'Bounded proof support')
    require(all(len(r['slack_derivatives_exact']) == dimensions for r in rows), 'Same measured columns')
    matrix = [[F(r['slack_derivatives_exact'][j]) for r in rows]+[F(0)] for j in range(dimensions)]
    matrix.append([F(1)]*count+[F(1)])
    rank = 0; pivots = []
    for column in range(count):
        pivot = next((i for i in range(rank, len(matrix)) if matrix[i][column]), None)
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        divisor = matrix[rank][column]
        matrix[rank] = [x/divisor for x in matrix[rank]]
        for i in range(len(matrix)):
            if i != rank:
                multiple = matrix[i][column]
                matrix[i] = [x-multiple*y for x, y in zip(matrix[i], matrix[rank])]
        pivots.append(column); rank += 1
    require(not any(not any(r[:-1]) and r[-1] for r in matrix), 'Exact multiplier equations inconsistent')
    require(rank == count, 'Unique proof weights required')
    weights = [F(0)]*count
    for i, column in enumerate(pivots):
        weights[column] = matrix[i][-1]
    return weights


def verify_obstruction(rows, weights):
    require(bool(rows), 'Nonempty actual support')
    dimensions = len(rows[0]['slack_derivatives_exact'])
    require(dimensions in (2, 3, 4, 5) and 0 < len(rows) == len(weights) <= dimensions+1, 'Proof support cardinality')
    require(all(len(r['slack_derivatives_exact']) == dimensions for r in rows), 'Same measured columns')
    weights = list(map(F, weights))
    require(all(w >= 0 for w in weights) and sum(weights) == 1, 'Nonnegative exact normalized weights')
    residuals = [sum(w*F(r['slack_derivatives_exact'][j]) for w, r in zip(weights, rows)) for j in range(dimensions)]
    constant = sum(w*F(r['constant_exact']) for w, r in zip(weights, rows))
    require(residuals == [F(0)]*dimensions and constant < 0, 'Exact zero column residuals and negative constant required')
    return dict(proof_weights_exact=list(map(str, weights)), column_residuals_exact=list(map(str, residuals)),
        weighted_constant_exact=str(constant), row_ids=[r['row_id'] for r in rows],
        conclusion='FROZEN_SAVED_{}_COLUMN_NECESSARY_CONJUNCTION_INFEASIBLE'.format({2:'TWO',3:'THREE',4:'FOUR',5:'FIVE'}[dimensions]),
        all_OR_extensions_excluded_for_this_frozen_model=True, parameter_coefficients_computed=False,
        true_network_derivative_error_not_bounded=True, finite_or_full_parameter_space_infeasibility_not_claimed=True)
