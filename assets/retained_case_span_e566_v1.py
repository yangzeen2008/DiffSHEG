"""Rational span bounds for one retained case covector; no vector construction."""
from fractions import Fraction as F


def prove(old_span,gram,third,shared,reference,need):
    need(old_span['only_saved_binary_vectors_and_declared_stable_arithmetic_enclosures']
        and shared['full_SHAs_verified'] and not shared['prefix_only'] and shared['original_handles_closed']
        and reference['full_raw_SHA_and_named_verified'] and not reference['prefix_only'] and reference['original_handle_closed'], 'Only admitted complete stored arithmetic evidence')
    N=reference['coordinates'];need(N==shared['coordinates']==third['coordinates']==156042224,'Same canonical parameter coordinates')
    n=F(reference['normalizer']);u=F(1,2**53);eta=F(1,2**1075)
    norm_h_upper=F(reference['rounded_source_sum_squared_norm'])+F(reference['source_sum_norm_arithmetic_allowance'])
    need(n>0 and reference['direction_sign']==-1 and norm_h_upper/n**2<4,'Actual fourth vector is rounded negative shared sum divided by frozen n; ratio norm<2')
    need(F(gram['products'][0])+F(gram['arithmetic_allowances'][0])<4
        and F(gram['products'][2])+F(gram['arithmetic_allowances'][2])<4
        and F(third['rounded_direction_squared_norm'])+F(third['norm_arithmetic_allowance'])<4,'Each old direction norm<2')
    # d3=RN(-h/n), x=-h/n. Per-coordinate |d3-x|<=u|x|+eta.
    # ||d3-x||<=2u+N*eta and ||di||<2 bound each new off-diagonal.
    rounding=2*u+N*eta
    off=[(abs(F(shared['products']['rounded_sum_d'+str(j)]))+F(shared['arithmetic_allowances']['rounded_sum_d'+str(j)]))/n+2*rounding for j in range(3)]
    rows=[F(x)-d for x,d in zip(old_span['three_Gram_Gershgorin_row_lower_exact'],off)]
    rows.append(F(reference['rounded_direction_squared_norm'])-F(reference['norm_arithmetic_allowance'])-sum(off,F(0)))
    eigen_lower=min(rows);need(eigen_lower>0,'Strict positive full four-column Gram eigenvalue lower bound')
    norm=F(shared['products']['Scott_norm2']);norm_error=F(shared['arithmetic_allowances']['Scott_norm2'])
    lower=norm-norm_error;upper=norm+norm_error
    products=[F(shared['products']['Scott_d'+str(j)]) for j in range(3)]+[F(reference['case_adjoints'][0])]
    errors=[F(shared['arithmetic_allowances']['Scott_d'+str(j)]) for j in range(3)]+[F(reference['case_arithmetic_allowances'][0])]
    pair_bounds=[abs(x)+b for x,b in zip(products,errors)];projection=sum((b*b for b in pair_bounds),F(0))/eigen_lower
    outside=lower-projection;fraction=1-projection/lower
    need(lower>0 and outside>0 and 0<fraction<=1,'Retained actual Scott map has resolved component outside all four current directions')
    return dict(status='RETAINED_SCOTT_COVECTOR_HAS_COMPONENT_OUTSIDE_CURRENT_FOUR_DIRECTION_SPAN',
        coordinates=N,source_definition='Original E557 same-E521 weighted native4 Scott map, retained separately before shared sum. Not new mixed5 gradient.',
        four_Gram_Gershgorin_row_lower_exact=list(map(str,rows)),four_Gram_minimum_eigenvalue_lower_exact=str(eigen_lower),four_Gram_minimum_eigenvalue_lower=float(eigen_lower),
        fourth_rounding_error_norm_upper_exact=str(rounding),old_direction_norm_upper_used=2,exact_ratio_squared_norm_upper=str(norm_h_upper/n**2),
        fourth_cross_inner_product_absolute_upper_exact=list(map(str,off)),fourth_cross_inner_product_absolute_upper=list(map(float,off)),
        retained_case_squared_norm_lower_exact=str(lower),retained_case_squared_norm_upper_exact=str(upper),
        actual_four_pairings_exact=list(map(str,products)),actual_four_pairing_allowances_exact=list(map(str,errors)),
        inside_span_squared_norm_upper_exact=str(projection),inside_span_squared_norm_upper=float(projection),
        outside_span_squared_norm_lower_exact=str(outside),outside_span_squared_norm_lower=float(outside),
        outside_span_squared_norm_fraction_lower_exact=str(fraction),outside_span_squared_norm_fraction_lower=float(fraction),
        method='For stored D, Gram lambda_min>=L>0 and ||P_span gScott||^2<=sum(abs(stored_dot)+arithmetic_error)^2/L. No inverse, coefficient solve or residual vector.',
        only_saved_vectors_and_declared_arithmetic_bounds=True,true_network_derivative_error_not_certified=True,
        new_mixed5_functional_response_on_retained_map_unknown=True,response_column_independence_or_joint_feasibility_not_implied=True,
        no_new_map_read_or_scan=True,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,new_solver_calls=0,new_GPU_calls=0,new_AD_calls=0)
