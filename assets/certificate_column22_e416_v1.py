"""Frozen22-term certificate arithmetic on real saved physical responses only."""
from fractions import Fraction as F
import math
from assets.certificate_new_column_e403_v1 import selected_slopes,pack,unpack

def evaluate(report,packet,certificate,model,numeric,require):
    values=selected_slopes(report,packet,require);exact=F(0);machine=F(0);rhs=F(0);rounding=F(0);envelope=0.;terms=[]
    require(len(values)==len(certificate['multipliers'])==22,'Exactly frozen22 certificate terms')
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
    return dict(exact_certificate_new_entry=pack(exact),actual_machine_coefficient_new_entry=pack(machine),coefficient_rounding_contribution=pack(rounding),original_weighted_rhs=pack(rhs),exact_entry_float=float(exact),actual_machine_entry_float=float(machine),inherited_numeric_agreement_envelope=envelope,
        original_certificate_still_annihilates_this_serialized_column=exact==0,negative_at_inherited_numeric_agreement_limits=float(exact)+envelope<0,envelope_is_not_verified_real_derivative_interval=True,nonzero_new_entry_does_not_prove_feasibility=True,terms=terms)
