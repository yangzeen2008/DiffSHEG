"""Exact serialized certificate projections from an actual physical JVP report.

No framework, network, gradient generation, solver, or parameter map access.
The numerical envelope is an inherited agreement test, not an interval proof
for a real-valued derivative and not a finite-step safety guarantee.
"""
from fractions import Fraction as F
import math

def unpack(v):return F(int(v['numerator']),int(v['denominator']))
def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator))

def selected_slopes(report,packet,require):
    require(len(report['native_rows'])==173 and len(report['canonical42'])==42 and len(report['peak_transitions'])==2773 and len(report['raw_face_coordinates'])==3060 and len(report['original1440_floors'])==1440 and len(report['existential_obligations'])==7,'Complete actual physical protection report, no selected-metric-only column')
    native={r['metric']:r for r in report['native_rows']};transitions={(r['frame_to'],r['joint_index']):r for r in report['peak_transitions']};values=[]
    for term in packet['primitive_terms']:
        if term['family']=='MSE':value=native[term['key']]['plus_unit_direction_derivative']
        elif term['family']=='amplitude_energy':value=report['amplitude_energy_primitives'][term['key']]['slope']
        else:
            require(term['family']=='transition_energy','Only declared physical primitive families')
            lineage=term['physical_primitive_lineage'];value=transitions[(lineage['frame_to'],lineage['joint_index'])]['energy_plus_derivative']
        require(math.isfinite(value),'Actual finite physical primitive slope');values.append(value)
    return values

def evaluate(report,packet,certificate,model,numeric,require):
    """Return both exact-weight and machine-weight projections of actual slopes.

    On a future new column, the original certificate ceases to be a certificate
    of that serialized affine matrix if its weighted new entry is nonzero.
    This never implies feasibility: another nonnegative certificate may exist.
    """
    values=selected_slopes(report,packet,require);exact=F(0);machine=F(0);rhs=F(0);rounding=F(0);envelope=0.;terms=[]
    require(len(values)==len(certificate['multipliers'])==21,'Exactly frozen21 certificate terms')
    for term,y_raw,side,value in zip(packet['primitive_terms'],certificate['multipliers'],certificate['original_side_indices'],values):
        y=unpack(y_raw);sign=1 if side%2==0 else -1;coefficient=F(term['actual_signed_Float64_scalar_coefficient']);s=F(value)
        require(y>=0 and side==term['original_side_index'] and sign==term['sign'] and term['primitive_index']==side//2 and y==unpack(term['exact_certificate_multiplier']),'Original nonnegative certificate side, index, sign and multiplier')
        row=model['primitive_rows'][side//2];require(row['key']==term['key'] and row['family']==term['family'],'Original primitive identity')
        actual_rhs=(F(row['upper_exact'])-F(row['base'])) if sign==1 else (F(row['base'])-F(row['lower_exact']))
        require(actual_rhs==F(model['conjunctive_rhs_exact'][side]),'Side sign checked against original upper/lower bounds')
        exact+=y*sign*s;machine+=coefficient*s;rhs+=y*actual_rhs;rounding+=(coefficient-sign*y)*s
        slope_limit=numeric['slope_abs']+numeric['slope_rel']*abs(value);envelope+=float(y)*slope_limit
        terms.append(dict(original_side_index=side,key=row['key'],actual_primitive_slope=value,exact_multiplier=y_raw,side_sign=sign,original_numeric_slope_limit=slope_limit))
    require(sum((unpack(y) for y in certificate['multipliers']),F(0))==1 and rhs==unpack(certificate['weighted_original_RHS_exact'])<0,'Original normalized multipliers and strictly negative RHS')
    require(machine-exact==rounding,'Exact machine coefficient difference accounted for, not zero-filled')
    return dict(exact_certificate_new_entry=pack(exact),actual_machine_coefficient_new_entry=pack(machine),coefficient_rounding_contribution=pack(rounding),original_weighted_rhs=pack(rhs),
        exact_entry_float=float(exact),actual_machine_entry_float=float(machine),inherited_numeric_agreement_envelope=envelope,
        original_certificate_still_annihilates_this_serialized_column=exact==0,
        negative_at_inherited_numeric_agreement_limits=float(exact)+envelope<0,
        envelope_is_not_verified_real_derivative_interval=True,nonzero_new_entry_does_not_prove_feasibility=True,
        terms=terms)
