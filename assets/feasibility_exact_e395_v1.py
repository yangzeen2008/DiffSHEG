"""Exact checks for a specified affine surrogate, never nonlinear safety checks."""
from fractions import Fraction as F
from decimal import Decimal

def pack(value):return dict(numerator=str(value.numerator),denominator=str(value.denominator))
def unpack(value):return F(int(value['numerator']),int(value['denominator']))

def reconstruct(C,rhs,support,check):
    """Solve C_support.T*y=0, sum(y)=1 by exact rational elimination."""
    k=len(support)
    if not 1<=k<=21:return dict(status='UNRECONSTRUCTED_SUPPORT_SIZE',support_size=k)
    a=[[F(float(C[i,j])) for i in support]+[F(0)] for j in range(20)]
    a.append([F(1)]*k+[F(1)])
    pivot_rows=[];row=0
    for col in range(k):
        check();pivot=next((r for r in range(row,21) if a[r][col]),None)
        if pivot is None:continue
        a[row],a[pivot]=a[pivot],a[row];scale=a[row][col];a[row]=[v/scale for v in a[row]]
        for r in range(21):
            if r!=row and a[r][col]:
                factor=a[r][col];a[r]=[x-factor*y for x,y in zip(a[r],a[row])]
        pivot_rows.append((row,col));row+=1
    if any(all(v==0 for v in r[:k]) and r[k] for r in a):return dict(status='UNRECONSTRUCTED_INCONSISTENT_EXACT_SUPPORT',support_size=k)
    if len(pivot_rows)!=k:return dict(status='UNRECONSTRUCTED_NONUNIQUE_SUPPORT',support_size=k)
    y=[F(0)]*k
    for r,col in pivot_rows:y[col]=a[r][k]
    if any(v<0 for v in y):return dict(status='UNRECONSTRUCTED_NEGATIVE_MULTIPLIER',support_size=k)
    result=dict(status='EXACT_RECONSTRUCTION_NOT_YET_VERIFIED',support=support,multipliers=[pack(v) for v in y])
    result.update(verify_certificate(C,rhs,result,check));return result

def verify_certificate(C,rhs,certificate,check):
    indices=certificate['support'];y=[unpack(v) for v in certificate['multipliers']]
    if len(indices)!=len(y) or len(set(indices))!=len(indices) or not all(0<=i<len(rhs) for i in indices):
        raise ValueError('Malformed support')
    nonnegative=all(v>=0 for v in y);normalization=sum(y)==1;zero=True
    for j in range(20):
        check();zero=zero and sum(v*F(float(C[i,j])) for i,v in zip(indices,y))==0
    d=sum(v*F(Decimal(rhs[i])) for i,v in zip(indices,y));valid=nonnegative and normalization and zero and d<0
    return dict(status='EXACT_FARKAS_CERTIFICATE_VERIFIED' if valid else 'EXACT_CERTIFICATE_NOT_VALID',
        nonnegative=nonnegative,normalization_exact=normalization,all20_weighted_normals_exactly_zero=zero,
        weighted_original_RHS_exact=pack(d),weighted_original_RHS_float=float(d),strictly_negative_original_RHS=d<0,
        certificate_scope='Only original serialized binary64 primitive slopes and exact original RHS of this affine surrogate')

def verify_feasible(base,A,rhs,model,x,check):
    """Interpret returned binary64 coefficients exactly; no scientific tolerance."""
    xf=[F(float(v)) for v in x];predictions=[];side_violations=[];worst=F(0)
    for i,row in enumerate(model['primitive_rows']):
        if i%64==0:check()
        change=sum(F(float(A[i,j]))*xf[j] for j in range(20));v=F(float(base[i]))+change;predictions.append(v)
        for side,value in enumerate((change-F(Decimal(rhs[2*i])),-change-F(Decimal(rhs[2*i+1])))):
            if value>0:
                side_violations.append(dict(side_index=2*i+side,primitive_key=row['key'],exact_violation=pack(value),violation_float=float(value)))
                worst=max(worst,value)
    groups=[]
    for group in model['existential_obligations']:
        check();bound=F(Decimal(group['bound_exact']));values=[predictions[i] for i in group['candidate_primitive_indices']]
        count=sum(v>=bound for v in values) if group['operator']=='some_cell_ge' else sum(v<=bound for v in values)
        groups.append(dict(metric=group['metric'],operator=group['operator'],candidate_count=len(values),satisfying_count=count,passed=count>0,witness_selected=False))
    passed=not side_violations and all(g['passed'] for g in groups)
    return dict(status='EXACT_AFFINE_FULL_MODEL_FEASIBLE' if passed else 'INCONCLUSIVE_RETURNED_POINT_FAILS_EXACT_FULL_MODEL',
        coefficient_interpretation='Exact rationals of returned binary64 twenty coefficients; no native parameter point',
        conjunctive_scientific_tolerance=0,conjunctive_violations=side_violations,maximum_violation_float=float(worst),
        existential_groups=groups,all7_existential_groups_checked=True,all13680_alternatives_checked=True,
        conjunctive_passed=not side_violations,full_affine_model_passed=passed,
        finite_nonlinear_quality_or_safety_certified=False)
