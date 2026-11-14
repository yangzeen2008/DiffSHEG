"""Exact saved-vector Gram and existence test; no new direction or point."""
from fractions import Fraction as F
import math
import numpy as np
from utils.c010_es_owned_process import require


def analyze(gradients):
    g=np.asarray(gradients)
    require(g.ndim==2 and g.shape[0]==4 and np.isfinite(g).all(),'Four complete saved parameter gradients')
    vectors=[[F.from_float(float(v)) for v in row] for row in g]
    gram=[[F(0) for _ in range(4)] for _ in range(4)]
    for i in range(4):
        for j in range(i+1):gram[i][j]=gram[j][i]=sum((a*b for a,b in zip(vectors[i],vectors[j])),F(0))
    require(all(gram[i][i]>0 for i in range(4)),'Nonzero saved gradients')
    mean_norm2=sum((x for row in gram for x in row),F(0))/16
    require(mean_norm2>=0,'Exact mean gradient norm')
    # Exact LDL pivots certify independence of the four saved binary vectors.
    # Positive definite Gram implies a strict common range descent exists in
    # their span. It does not construct it or assert a quality-safe direction.
    work=[row[:] for row in gram];pivots=[];positive=True
    for k in range(4):
        pivot=work[k][k];pivots.append(pivot)
        if pivot<=0:positive=False;break
        for i in range(k+1,4):
            for j in range(k+1,4):work[i][j]-=work[i][k]*work[k][j]/pivot
    row_sums=[sum(row,F(0)) for row in gram]
    mean_slopes=[-float(x)/(4*math.sqrt(float(mean_norm2))) for x in row_sums] if mean_norm2>0 else [0.]*4
    return dict(status='FOUR_SAVED_RANGE_GRADIENT_GEOMETRY_COMPLETE',coordinates=int(g.shape[1]),
        Gram_exact=[[str(x) for x in row] for row in gram],Gram=[[float(x) for x in row] for row in gram],
        cosine=[[float(gram[i][j])/math.sqrt(float(gram[i][i])*float(gram[j][j])) for j in range(4)] for i in range(4)],
        gradient_norms=[math.sqrt(float(gram[i][i])) for i in range(4)],
        equal_source_mean_squared_norm_exact=str(mean_norm2),equal_source_mean_unit_direction_slopes=mean_slopes,
        equal_source_mean_pairing_numerators_exact=[str(-x/4) for x in row_sums],
        equal_source_mean_improves_all_four=all(x>0 for x in row_sums) and mean_norm2>0,
        exact_LDL_pivots=[str(x) for x in pivots],saved_Gram_positive_definite=positive,
        common_strict_range_descent=('EXISTS_IN_SAVED_VECTOR_LINEAR_MODEL' if positive else 'UNKNOWN_NO_FULL_RANK_CERTIFICATE'),
        proof_scope='Exact rational inner products of saved binary gradient coordinates; no bound on true-network derivative errors or finite nonlinear response.',
        other_quality_constraints_feasible='UNKNOWN',new_parameter_direction_saved=False,new_parameter_point=False,training_admitted=False)
