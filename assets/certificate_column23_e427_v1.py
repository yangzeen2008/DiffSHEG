"""Frozen23-term projections on genuine complete physical response reports."""
from fractions import Fraction as F
import math
from assets.certificate_new_column_e403_v1 import selected_slopes as selected_nonraw,pack,unpack

def selected_slopes(report,packet,require):
    terms=packet['primitive_terms']
    nonraw=iter(selected_nonraw(report,dict(primitive_terms=[t for t in terms if t['family']!='raw_face']),require))
    faces={(r['frame'],r['channel_index']):r for r in report['raw_face_coordinates']};values=[]
    require(len(faces)==3060,'All distinct actual raw-face coordinates')
    for t in terms:
        if t['family']=='raw_face':
            line=t['physical_primitive_lineage'];r=faces[(line['frame'],line['channel_index'])]
            value=r['raw_coordinate_plus_derivative']
            require(t['key']=='raw_face/%d/%d'%(r['frame'],r['channel_index']) and r['raw_coordinate_minus_derivative']==-value and r['lower_slack_plus_derivative']==value and r['upper_slack_plus_derivative']==-value,'Actual raw coordinate and both bound-side slopes, no min/abs proxy')
        else:value=next(nonraw)
        require(math.isfinite(value),'Finite actual selected physical derivative');values.append(value)
    require(len(values)==23,'Exactly23 selected real primitive slopes')
    return values

def evaluate(report,packet,certificate,model,numeric,require):
    values=selected_slopes(report,packet,require);exact=machine=rhs=rounding=F(0);envelope=0.;terms=[]
    require(len(packet['primitive_terms'])==len(certificate['multipliers'])==len(certificate['original_side_indices'])==23,'Original23 certificate dimensions')
    for t,y_raw,side,value in zip(packet['primitive_terms'],certificate['multipliers'],certificate['original_side_indices'],values):
        y=unpack(y_raw);sign=1 if side%2==0 else -1;coefficient=F(t['actual_signed_Float64_scalar_coefficient']);s=F(value);row=model['primitive_rows'][side//2]
        require(y>0 and side==t['original_side_index'] and t['primitive_index']==side//2 and sign==t['sign'] and y==unpack(t['exact_certificate_multiplier']) and row['key']==t['key'] and row['family']==t['family'],'Exact original index, family, nonnegative weight and side sign')
        bound=F(row['upper_exact'])-F(row['base']) if sign==1 else F(row['base'])-F(row['lower_exact'])
        require(bound==F(model['conjunctive_rhs_exact'][side]),'Original physical bound/RHS unchanged')
        exact+=y*sign*s;machine+=coefficient*s;rhs+=y*bound;rounding+=(coefficient-sign*y)*s
        limit=numeric['slope_abs']+numeric['slope_rel']*abs(value);envelope+=float(y)*limit
        terms.append(dict(original_side_index=side,key=row['key'],family=row['family'],actual_primitive_slope=value,exact_multiplier=y_raw,side_sign=sign,original_numeric_slope_limit=limit))
    require(sum((unpack(y) for y in certificate['multipliers']),F(0))==1 and rhs==unpack(certificate['weighted_original_RHS_exact'])<0 and machine-exact==rounding,'Normalized original certificate/RHS and machine rounding retained')
    return dict(exact_certificate_new_entry=pack(exact),actual_machine_coefficient_new_entry=pack(machine),coefficient_rounding_contribution=pack(rounding),original_weighted_rhs=pack(rhs),exact_entry_float=float(exact),actual_machine_entry_float=float(machine),inherited_numeric_agreement_envelope=envelope,original_certificate_still_annihilates_this_serialized_column=exact==0,envelope_is_not_verified_real_derivative_interval=True,nonzero_new_entry_does_not_prove_feasibility=True,terms=terms)
