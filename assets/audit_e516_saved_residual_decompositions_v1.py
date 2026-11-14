"""Independent exact side-slack readback and integer-dyadic square identities."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e516_saved_correction_residuals_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
from assets.audit_e273_single_real_field_precision_v1 import not_live


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    for b in plan['input_bindings']:p.verify(b)
    for key in ('residual_binding','decomposition_binding','feature_binding'):p.verify(result[key])
    diagnosis=p.read(result['residual_binding']['path']);decomp=p.read(result['decomposition_binding']['path'])
    model=p.read(plan['model_binding']['path']);original=p.read(plan['original_execution_plan_binding']['path'])
    base=p.read(original['E470_details_binding']['path']);actual=p.read(plan['actual_details_binding']['path'])
    registry=p.read(original['current_registry_binding']['path']);scalars=p.read(original['correction_coefficient_binding']['path'])
    a=[F(x) for x in scalars['exact_serialized_coefficients']];h=hashlib.sha256();failed=[];passed=0
    for i,definition in enumerate(model['primitive_rows']):
        b=F(base['all5985_actual_values'][i]['value']);v=F(actual['all5985_actual_values'][i]['value'])
        predicted=b+sum(F(x)*y for x,y in zip(registry['primitive_plus_response_rows'][i],a))
        for offset,sign,name in ((0,1,'upper_exact'),(1,-1,'lower_exact')):
            side=2*i+offset;bound=F(Decimal(definition[name]));s0=sign*(bound-b);sp=sign*(bound-predicted);s1=sign*(bound-v)
            error=sp-s1;h.update(('{}|{}|{}|{}|{}\n'.format(side,s0,sp,s1,error)).encode('ascii'))
            p.c.require(sp>0,'Every unchanged serialized-model side strictly positive')
            if s1<0:
                row=next(r for r in diagnosis['failures'] if r['original_side_index']==side)
                p.c.require(F(row['exact_E470_slack'])==s0 and F(row['exact_predicted_slack'])==sp
                            and F(row['exact_actual_slack'])==s1 and F(row['exact_adverse_slack_error'])==error
                            and F(row['exact_error_over_predicted_margin'])==error/sp>1
                            and F(row['exact_realized_improvement_fraction'])==(s1-s0)/(sp-s0)
                            and s0<s1<0,'Every failed side independently improved but missed the original bound')
                failed.append(side)
            else:passed+=1
    p.c.require(failed==[19,25,228,262] and passed==11966 and h.hexdigest()==diagnosis['exact_check_sha256'],
                'All11970 original exact residual records independently recomputed')
    ranked=sorted(diagnosis['failures'],key=lambda r:F(r['exact_adverse_slack_error'])/F(r['exact_predicted_slack']),reverse=True)
    p.c.require(ranked==diagnosis['ranked_by_adverse_error_over_predicted_margin'],'Dimensionless ranking, no mixed-unit raw-error ranking')
    saved=arrays(result['feature_binding']['path']);checks=[]
    rules=p.read(plan['numeric_binding']['path'])
    for row in decomp['rows']:
        side=row['original_side_index'];key=str(side);one=saved['E470_side_'+key];two=saved['E515_side_'+key]
        p.c.require(one[0]==two[0]==(row['feature_coordinates'],) and one[2]==two[2]=='<f8',
                    'Existing two-output physical features have complete matching Double layouts')
        x=[F(v) for v in one[1]];z=[F(v) for v in two[1]]
        D=max(v.denominator for v in x+z)
        p.c.require(all(D%v.denominator==0 for v in x+z),'All stored Double feature denominators divide a common power of two')
        X=[v.numerator*(D//v.denominator) for v in x];Z=[v.numerator*(D//v.denominator) for v in z]
        denom=row['mean_denominator']*D*D
        v0=F(sum(t*t for t in X),denom);v1=F(sum(t*t for t in Z),denom)
        linear=F(2*sum(u*(v-u) for u,v in zip(X,Z)),denom)
        square=F(sum((v-u)**2 for u,v in zip(X,Z)),denom)
        target=next(r for r in diagnosis['failures'] if r['original_side_index']==side)
        predicted=F(target['exact_predicted_primitive_change']);defect=linear-predicted
        numeric=(F(target['E515_value'])-v1)-(F(target['E470_value'])-v0)
        residual=F(target['E515_value'])-F(target['E470_value'])-predicted
        expected={'exact_feature_E470_value':v0,'exact_feature_E515_value':v1,
            'exact_actual_feature_linear_change':linear,'exact_nonnegative_feature_square_term':square,
            'exact_stored_parameter_linear_prediction':predicted,'exact_feature_linear_response_defect':defect,
            'exact_numerical_feature_reconstruction_term':numeric,'exact_total_primitive_prediction_residual':residual}
        p.c.require(all(F(row[k])==v for k,v in expected.items()) and v1-v0==linear+square
                    and residual==square+defect+numeric and square>=0,'Integer-dyadic independent exact square decomposition')
        for value,want in ((v0,target['E470_value']),(v1,target['E515_value'])):
            p.c.require(abs(float(value)-want)<=rules['value_abs']+rules['value_rel']*abs(want),
                        'Original numerical identity limits unchanged, no scientific tolerance added')
        orientation=-1 if side%2 else 1
        adverse=F(target['exact_adverse_slack_error'])
        p.c.require(orientation*residual==adverse,'Feature decomposition exactly explains the observed signed slack error')
        checks.append(dict(original_side_index=side,exact_identity_passed=True,
            common_dyadic_denominator_bits=D.bit_length(),feature_coordinates=len(x),
            adverse_square_term=float(orientation*square),adverse_linear_defect=float(orientation*defect),
            adverse_numeric_term=float(orientation*numeric),adverse_error=float(adverse),
            square_fraction_of_adverse_error=float(orientation*square/adverse),
            linear_defect_fraction_of_adverse_error=float(orientation*defect/adverse),
            fractions_are_algebraic_not_causal_network_attributions=True))
    p.c.require(len(checks)==4,'All four existing saved-feature decompositions checked')
    profile=actual['native']['profiles']['fixed_candidate'];caps={r['metric']:r['original_native_cap'] for r in model['native173_original_direct_guards']}
    p.c.require(sum(profile[k]<=v for k,v in caps.items())==169 and not actual['E470_newly_failed_metrics']
                and len(actual['E470_resolved_failed_metrics'])==6,'Original169 gain, six resolutions and no new failures retained')
    out=p.read(p.NS+'/CPU_owned_outcome_v1.json');p.c.require(not out['errors'] and out['resources_closed'] and p.closed(out['owned_cleanup']),'Original CPU resources closed')
    proc=out['owned_cleanup']['popen_close']['original_process']
    fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    for row in original['sources']+original['protected']+original['small_inputs']:p.c.verify(row)
    p.save('independent_saved_residual_readback_v1.json',dict(
        status='PASS_ALL11970_EXACT_RESIDUALS_AND_FOUR_INTEGER_DYADIC_SQUARE_IDENTITIES',
        original_sides=11970,passed_original_sides=11966,failed_sides=failed,
        dimensionless_priority=[r['original_side_index'] for r in ranked],four_failed_sides_all_improved=True,
        decomposition_checks=checks,independent_algorithm='Integer common dyadic denominators, exact dot/square numerators, exact original side arithmetic',
        parameter_rounding_and_network_nonlinearity_disentangled=False,network_Hessian_identified=False,
        output_feature_roundoff_diagnostic_not_scientific_allowance=True,
        actual_quality='169/173_40/42_1440/1440_7/7_OR_NOT_FULLY_ACCEPTED',
        original_sources_model_trainer_manuscript_and_fixed_inputs_preserved=True,original_CPU_exit_fact=fact,
        new_GPU_calls=0,new_model_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_points=0,new_output_points=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_INDEPENDENT_E516',dimensionless_priority=[r['original_side_index'] for r in ranked],checks=checks,exit_fact=fact)))


if __name__=='__main__':main()
