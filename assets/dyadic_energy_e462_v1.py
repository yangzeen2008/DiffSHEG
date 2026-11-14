# coding: utf-8
"""Independent exact integer re-evaluation of serialized binary64 residuals."""
from fractions import Fraction
import math


def dyadic_ratio(value):
    if isinstance(value,Fraction):n,d=value.numerator,value.denominator
    else:
        v=float(value)
        if not math.isfinite(v):raise RuntimeError('Finite serialized binary64 value')
        n,d=v.as_integer_ratio()
    e=d.bit_length()-1
    if d!=1<<e:raise RuntimeError('Exact dyadic denominator required')
    return n,e


def recompute(model,A,rows,factors,coefficients,centered,check,require):
    """Accumulate integers on one power-of-two lattice, reduce once per energy.

    Every finite binary64 has denominator at most2**1074. If all coefficient
    denominators divide2**q, every product and base is exactly on2**-(1074+q).
    Centered coefficient differences are exact rational differences, never a
    rounded Float64 subtraction. No old energies, slacks or solver caches enter.
    """
    require(len(coefficients)==23,'Only fixed original23 coefficients')
    coefficients_exact=[Fraction(float(v)) for v in coefficients]
    delta=[v-Fraction(float(w)) for v,w in zip(coefficients_exact,centered['center_coefficients'])]
    x=[dyadic_ratio(v) for v in coefficients_exact];dx=[dyadic_ratio(v) for v in delta]
    q=max(e for n,e in x+dx);E=1074+q;denominator=1<<E
    lookup={r['primitive_index']:r for r in rows};values=[];factor_coordinates=0;factor_rows=0;matrix_products=0
    def scaled_dot(base,row,coordinates):
        n,e=dyadic_ratio(base);total=n<<(E-e)
        for j,(xn,xe) in enumerate(coordinates):
            if xn:
                an,ae=dyadic_ratio(row[j]);shift=E-xe-ae
                require(shift>=0,'Universal dyadic lattice covers every original product')
                total+=(an*xn)<<shift
        return total
    for i,row in enumerate(model['primitive_rows']):
        if i%16==0:check()
        if i in lookup:
            if i==44:a=centered['center_residual'];J=centered['current_residual_jacobian'];coordinates=dx
            else:a=factors[f'anchor_residual_{i}'];J=factors[f'residual_jacobian_{i}'];coordinates=x
            total=0
            for k,base in enumerate(a):
                if k%256==0:check()
                residual=scaled_dot(base,J[k],coordinates);total+=residual*residual
            n=lookup[i]['normalization_denominator'];require(isinstance(n,int) and n>0,'Original integer normalization')
            value=Fraction(total,(denominator*denominator)*n)
            factor_coordinates+=len(a);factor_rows+=1;matrix_products+=len(a)*sum(v!=0 for v,e in coordinates)
        else:value=Fraction(scaled_dot(row['base'],A[i],x),denominator)
        values.append(value)
    require(len(values)==5985 and factor_rows==83 and factor_coordinates==321198,'Full independent5985/83/321198 coverage')
    return values,dict(method='Exact integer power-of-two lattice from binary64 as_integer_ratio; one Fraction reduction per final energy',binary64_denominator_exponent_bound=1074,coefficient_denominator_exponent=q,lattice_denominator_exponent=E,primitive_values=len(values),factor_rows=factor_rows,factor_residual_coordinates=factor_coordinates,factor_coefficient_products=matrix_products,centered_row=44,centered_differences_exact=True,rounded_intercept_used=False,old_energies_or_slacks_used=False)
