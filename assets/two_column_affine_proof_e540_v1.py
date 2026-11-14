"""Exact admission of a necessary-conjunction obstruction, never parameter fitting."""
from fractions import Fraction as F


def require(value,message):
    if not value:raise ValueError(message)


def refine_weights(rows):
    require(0<len(rows)<=3,'At most3 proof-support rows for two coordinates')
    count=len(rows)
    matrix=[[F(r['slack_derivatives_exact'][j]) for r in rows]+[F(0)] for j in range(2)]
    matrix.append([F(1)]*count+[F(1)]);rank=0;pivots=[]
    for column in range(count):
        pivot=next((i for i in range(rank,3) if matrix[i][column]),None)
        if pivot is None:continue
        matrix[rank],matrix[pivot]=matrix[pivot],matrix[rank]
        v=matrix[rank][column];matrix[rank]=[x/v for x in matrix[rank]]
        for i in range(3):
            if i!=rank:
                v=matrix[i][column];matrix[i]=[x-v*y for x,y in zip(matrix[i],matrix[rank])]
        pivots.append(column);rank+=1
    require(not any(not any(r[:-1]) and r[-1] for r in matrix),'Exact consistent multiplier equations')
    require(rank==count,'Unique proof weights on the proposed support')
    weights=[F(0)]*count
    for i,column in enumerate(pivots):weights[column]=matrix[i][-1]
    return weights


def verify_obstruction(rows,weights):
    weights=list(map(F,weights))
    require(0<len(rows)==len(weights)<=3,'Two-column support cardinality')
    require(all(x>=0 for x in weights) and sum(weights)==1,'Nonnegative proof weights summing exactly to1')
    residuals=[sum(w*F(r['slack_derivatives_exact'][j]) for w,r in zip(weights,rows)) for j in range(2)]
    constant=sum(w*F(r['constant_exact']) for w,r in zip(weights,rows))
    require(residuals==[F(0),F(0)] and constant<0,'Exact zero column residual and strictly negative weighted current slack')
    return dict(proof_weights_exact=list(map(str,weights)),column_residuals_exact=list(map(str,residuals)),
        weighted_constant_exact=str(constant),row_ids=[r['row_id'] for r in rows],
        conclusion='FROZEN_SAVED_TWO_COLUMN_NECESSARY_CONJUNCTION_INFEASIBLE',
        all_OR_extensions_excluded_for_this_frozen_model=True,parameter_coefficients_computed=False,
        true_network_derivative_error_not_bounded=True,finite_or_full_parameter_space_infeasibility_not_claimed=True)
