# coding: utf-8
"""Residual factors for existing output tangents; no optimizer or point builder."""
import math

def face_linear(np,tangent,bank):
    values=[tangent[0,:,141:]*bank['face_std']]
    for unused in range(3):values.append(np.diff(values[-1],axis=0)/(1/15))
    return dict(face=values)

def select_residual(np,row,native,first,linear,groups,faces,masks):
    from assets.proxy_curvature_e435_v1 import residuals
    a,unused,d,n=residuals(np,row,native.get(row['lineage'].get('native')),first,first,linear,groups,faces,masks)
    return a.reshape(-1).copy(),d.reshape(-1).copy(),n

def energy(v,n):return math.fsum(float(x)*float(x) for x in v)/n
def slope(a,d,n):return 2*math.fsum(float(x)*float(y) for x,y in zip(a,d))/n

def build_diagnostic_model(np,base,factors,n):
    """Future execution only. Factors define a PSD Gram in exact real arithmetic.

    The serialized Float64 Gram below is a rounded diagnostic; no exact PSD or
    exact original face-polynomial coefficient claim is made for those bits.
    """
    matrix=np.stack(factors,axis=1)
    linear=np.asarray([slope(base,matrix[:,j],n) for j in range(23)],dtype=np.float64)
    gram=(matrix.T@matrix)/n
    return dict(anchor_residual=base,residual_jacobian=matrix,constant=energy(base,n),linear=linear,gram_float64_diagnostic=gram)

def symbolic_face_contract(row,guard):
    """Exact REAL operator definition; Float64 factor evaluation is separate."""
    if row['family']=='MSE':
        order=dict(reconstruction=0,velocity=1,acceleration=2,jerk=3)[guard['component'].split('_',1)[1]]
        operator=dict(kind='face_component_MSE',derivative_order=order,committed_endpoints=guard['committed_endpoints'],channel_indices=guard['group_indices'],raw_residual='D_dt^order((anchor_normalized_face-GT_normalized_face)*face_std)',direction_residual='D_dt^order(JVP_normalized_face_j*face_std)',dt_exact_binary64_hex=float(1/15).hex())
    else:
        kind,group,span=row['key'].split('/');start,stop=map(int,span.split(':'))
        operator=dict(kind='centered_face_variance',group=group,span=[start,stop],raw_residual='C_span(anchor_normalized_face*face_std+face_mean)',direction_residual='C_span(JVP_normalized_face_j*face_std)',centering='Subtract per-channel exact real mean over this original span')
    return dict(primitive_index=row['index'],key=row['key'],operator=operator,polynomial='E(c)=dot(r0+sum_j c_j*r_j,r0+sum_j c_j*r_j)/N',constant='dot(r0,r0)/N',linear_coefficient_j='2*dot(r0,r_j)/N',Gram_coefficient_ij='dot(r_i,r_j)/N',exact_real_Gram_PSD_by_factor_identity=True,serialized_float_factors_and_Gram_have_rounding=True,not_a_parameter_to_output_polynomial=True)
