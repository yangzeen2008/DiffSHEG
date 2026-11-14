"""Scalar rational span bounds from admitted Gram/dot and rounding enclosures."""
from fractions import Fraction as F


def require(value,message):
    if not value:raise ValueError(message)


def prove(gram,old_gradient,third,shared,seed):
    require(gram['full_raw_named_and_normalized_SHAs_verified'] and gram['original_handles_closed'], 'Original full two-direction Gram')
    require(old_gradient['full_SHAs_verified'] and not old_gradient['prefix_only'] and old_gradient['original_handles_closed'], 'Full prior gradient/direction products')
    require(third['full_raw_SHA_and_named_verified'] and not third['prefix_only'] and third['original_handle_closed'], 'Full rounded third-direction reference')
    require(shared['full_SHAs_verified'] and not shared['prefix_only'] and shared['original_handles_closed'], 'Full two-new-map/three-old-map shared review')
    require(gram['coordinates']==third['coordinates']==shared['coordinates']==156042224, 'Same156042224 parameter coordinates')
    a,b,c=map(F,gram['products']);ea,eb,ec=map(F,gram['arithmetic_allowances'])
    n=F(third['normalizer']);N=third['coordinates'];u=F(1,2**53);eta=F(1,2**1075)
    require(n>0 and third['direction_sign']==-1, 'Unary minus then division by the fixed positive Float64 normalizer')
    old_norm_upper=F(old_gradient['products'][2])+F(old_gradient['arithmetic_allowances'][2])
    require(old_norm_upper/n**2<4 and a+ea<4 and c+ec<4, 'Exact norm upper bounds below2 permit square-root-free Cauchy bounds')
    # For exact x=-g/n and stored d2=RN(x), |d2_i-x_i| <= u|x_i|+eta.
    # ||x||<2 and sqrt(N)<=N imply ||d2-x|| <= 2u+N*eta.
    error_norm_upper=2*u+N*eta
    off02=(abs(F(old_gradient['products'][0]))+F(old_gradient['arithmetic_allowances'][0]))/n+2*error_norm_upper
    off12=(abs(F(old_gradient['products'][1]))+F(old_gradient['arithmetic_allowances'][1]))/n+2*error_norm_upper
    d=F(third['rounded_direction_squared_norm']);ed=F(third['norm_arithmetic_allowance'])
    off01=abs(b)+eb
    rows=[a-ea-off01-off02,c-ec-off01-off12,d-ed-off02-off12]
    eigen_lower=min(rows);require(eigen_lower>0, 'Positive three-direction Gershgorin eigenvalue lower bound')
    products=shared['products'];allowances=shared['arithmetic_allowances']
    norm_lower=F(products['rounded_sum_norm2'])-F(allowances['rounded_sum_norm2'])
    require(norm_lower>0, 'Rounded shared covector norm is resolved positive')
    inner_bounds=[abs(F(products['rounded_sum_d'+str(j)]))+F(allowances['rounded_sum_d'+str(j)]) for j in range(3)]
    projection_upper=sum((x*x for x in inner_bounds),F(0))/eigen_lower
    outside_lower=norm_lower-projection_upper;require(outside_lower>0, 'Strict positive saved shared-vector component outside three-direction span')
    budgets=[F(r['numeric_limit']) for r in seed['combined_JVP_pairs']]
    sensitivity=sum(((x+budget)**2 for x,budget in zip(inner_bounds,budgets)),F(0))/eigen_lower
    case_sum=F(products['Scott_norm2'])+F(products['Wayne_norm2'])
    case_error=F(allowances['Scott_norm2'])+F(allowances['Wayne_norm2'])
    cross=F(products['cross']);cross_error=F(allowances['cross'])
    require(case_sum>case_error and cross+cross_error<0,'Actual cross-case inner product strictly negative in saved arithmetic enclosure')
    cancellation_lower=-2*(cross+cross_error)/(case_sum+case_error)
    cancellation_upper=-2*(cross-cross_error)/(case_sum-case_error)
    require(0<cancellation_lower<=cancellation_upper<1,'Partial cross-case cancellation, not complete disappearance')
    return dict(status='SAVED_FLOAT64_SHARED_COVECTOR_HAS_COMPONENT_OUTSIDE_THREE_DIRECTION_SPAN',
        division_rounding=dict(unit_roundoff_exact=str(u),half_smallest_subnormal_exact=str(eta),coordinates=N,
            coordinate_bound='abs(RN(-g_i/n)+g_i/n) <= u*abs(g_i/n)+eta; finite binary64 round-to-nearest division.',
            exact_ratio_squared_norm_upper=str(old_norm_upper/n**2),ratio_norm_upper_used=2,first_two_direction_norm_upper_used=2,
            Euclidean_rounding_error_upper_exact=str(error_norm_upper),
            derivation='sqrt(N)*eta <= N*eta; Cauchy gives abs(di dot (d2+g/n)) <=2*(2*u+N*eta).'),
        third_cross_inner_product_absolute_upper_exact=[str(off02),str(off12)],
        third_cross_inner_product_absolute_upper=[float(off02),float(off12)],
        three_Gram_Gershgorin_row_lower_exact=list(map(str,rows)),three_Gram_minimum_eigenvalue_lower_exact=str(eigen_lower),
        three_Gram_minimum_eigenvalue_lower=float(eigen_lower),
        shared_covector_definition='The actual common-coordinate Float64 sum of the two admitted native4 maps; no combined map exported.',
        rounded_shared_covector_squared_norm_lower_exact=str(norm_lower),rounded_shared_covector_squared_norm_lower=float(norm_lower),
        shared_three_inner_product_absolute_upper_exact=list(map(str,inner_bounds)),
        inside_span_squared_norm_upper_exact=str(projection_upper),inside_span_squared_norm_upper=float(projection_upper),
        inside_span_squared_norm_fraction_upper_exact=str(projection_upper/norm_lower),inside_span_squared_norm_fraction_upper=float(projection_upper/norm_lower),
        outside_span_squared_norm_lower_exact=str(outside_lower),outside_span_squared_norm_lower=float(outside_lower),
        outside_span_squared_norm_fraction_lower_exact=str(1-projection_upper/norm_lower),
        partial_cancellation_norm_fraction_interval_exact=[str(cancellation_lower),str(cancellation_upper)],
        partial_cancellation_norm_fraction_interval=[float(cancellation_lower),float(cancellation_upper)],
        sensitivity_if_only_shared_pairings_widened_by_inherited_numeric_limits=dict(
            inside_squared_norm_fraction_upper_exact=str(sensitivity/norm_lower),inside_squared_norm_fraction_upper=float(sensitivity/norm_lower),
            not_a_true_network_derivative_error_enclosure=True),
        method='For the three stored direction columns D, lambda_min(D^TD)>0 and ||P_span h||^2 <= ||D^T h||^2/lambda_min. No inverse, coefficient solve or residual-vector materialization.',
        only_saved_binary_vectors_and_declared_stable_arithmetic_enclosures=True,true_network_derivative_error_not_bounded=True,
        individual_native_improvement_or_joint_protection_not_implied=True,finite_quality_and_joint_feasibility_unknown=True,
        new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0)
