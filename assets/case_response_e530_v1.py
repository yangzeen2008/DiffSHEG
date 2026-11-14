"""Case-local saved JVP response review, without old-anchor slope expectations."""
from decimal import Decimal
from fractions import Fraction as F
import math


def review(np,torch,captured,bank,case,topology,context,rules,saved_native,saved_values,budget,require):
    from scipy.spatial.transform import Rotation
    from assets.saved_direction_protection_e383_v2 import torch_geometry,scipy_geometry,compare_geometry
    from assets.current_point_response_e474_v1 import current_slopes,primitive_column
    from assets.cross_clip_contract_e523_v1 import profile_output
    from assets.two_case_finite_gate_e528_v1 import evaluate_case
    y=captured['primal_committed'];v=captured['tangent_committed']
    native=profile_output(np,torch,y,bank,budget,require)[1]
    require(native==saved_native,'Every original case native value exactly preserved')
    require(len(saved_values)==5985 and len(case['physical_primitives'])==5985,'Complete case-local physical topology')
    truth=bank['gt_normalized'][:,:60].astype(np.float64)
    first=torch_geometry(np,torch,y,v,truth,bank,budget,require)
    second=scipy_geometry(np,Rotation,y,v,truth,bank,budget,require)
    geometry=compare_geometry(np,first,second,rules,budget,require)
    one,current=current_slopes(np,first,context,require)
    two,unused=current_slopes(np,second,context,require)
    near=lambda x,w,a,r:math.isfinite(x) and abs(x-w)<=rules[a]+rules[r]*abs(w)
    guards={r['metric']:r for r in case['native173']};native_rows=[]
    for row in context['native_guard_rows']:
        budget();key=row['metric'];dp,dm=one['slopes'][key];ip,im=two['slopes'][key]
        require(row['original_native_cap']==guards[key]['cap'],'No cross-case cap transfer')
        require(near(one['values'][key],native[key],'value_abs','value_rel')
            and near(two['values'][key],native[key],'value_abs','value_rel'),'Both expressions reproduce saved native value')
        require(near(dp,ip,'slope_abs','slope_rel') and near(dm,im,'slope_abs','slope_rel'),'Both native orientations agree independently')
        native_rows.append(dict(metric=key,value=native[key],cap=guards[key]['cap'],passed=native[key]<=guards[key]['cap'],
            plus_derivative=dp,minus_derivative=dm,independent_plus=ip,independent_minus=im,branch=one['branches'][key]))
    require(len(native_rows)==173 and {r['metric'] for r in native_rows}==set(guards),'All173 case-local responses')
    values,derivatives=primitive_column(np,one,topology,require)
    independent_values,independent_derivatives=primitive_column(np,two,topology,require)
    primitive_rows=[];sides=[]
    for i,(row,saved) in enumerate(zip(case['physical_primitives'],saved_values)):
        if i%128==0:budget()
        require(row['index']==i and row['key']==topology['primitive_rows'][i]['key'],'Exact physical index and key')
        require(near(values[i],saved,'value_abs','value_rel') and near(independent_values[i],saved,'value_abs','value_rel')
            and near(derivatives[i],independent_derivatives[i],'slope_abs','slope_rel'),'All5985 physical values and slopes independently agree')
        d=derivatives[i]
        primitive_rows.append(dict(index=i,key=row['key'],value=saved,formula_value=values[i],
            plus_derivative=d,minus_derivative=-d,independent_plus=independent_derivatives[i]))
        for side,sign,bound in ((2*i,1,row['upper_exact']),(2*i+1,-1,row['lower_exact'])):
            slack=sign*(F(Decimal(bound))-F(saved))
            sides.append(dict(original_side_index=side,key=row['key'],current_exact_slack=str(slack),
                failed=slack<0,plus_slack_derivative=-sign*d,minus_slack_derivative=sign*d))
    groups=[];alternatives=[]
    for group in case['OR7']:
        bound=F(Decimal(group['bound_exact']));le=group['operator']=='some_cell_le';count=0
        for i in group['candidate_primitive_indices']:
            slack=bound-F(saved_values[i]) if le else F(saved_values[i])-bound;count+=slack>=0;d=derivatives[i]
            alternatives.append(dict(metric=group['metric'],primitive_index=i,exact_slack=str(slack),satisfied=slack>=0,
                plus_slack_derivative=-d if le else d,minus_slack_derivative=d if le else -d))
        groups.append(dict(metric=group['metric'],operator=group['operator'],candidate_count=len(group['candidate_primitive_indices']),
            satisfying_count=count,passed=count>0,witness_selected=False))
    actual=evaluate_case(case,native,saved_values)
    failed=[dict(original_side_index=r['original_side_index'],key=r['key'],excess=float(-F(r['current_exact_slack']))) for r in sides if r['failed']]
    require(failed==actual['failed_physical_sides'] and groups==actual['OR_groups']
        and len(sides)==11970 and len(alternatives)==13680,'Complete original actual scientific decisions unchanged')
    budget()
    return dict(status='COMPLETE_ONE_CASE_SAME_POINT_DIRECTION00_RESPONSE',case_id=case['case_id'],
        native_rows=native_rows,primitive_rows=primitive_rows,physical_sides=sides,OR_groups=groups,OR_alternatives=alternatives,
        geometry_checks=geometry,current_branch_context=current,
        actual_case_decision={k:actual[k] for k in ('all_guards_passed','passed_native173','passed_canonical42','passed_floor1440','failed_physical_sides')},
        numeric_rules_unchanged=True,scientific_tolerance=0,no_old_anchor_slope_used_as_expectation=True,
        new_parameter_AD_calls=0,CPU_output_geometry_dual_levels=1,optimizer_updates=0,
        independent_output_geometry_is_not_an_independent_network_parameter_VJP=True,
        one_column_does_not_establish_joint_feasibility=True)
