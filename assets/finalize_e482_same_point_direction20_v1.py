"""Framework-free independent readback of one actual same-point JVP acquisition."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import json,math,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e482_same_point_direction20_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
from assets.finalize_e431_screen23_v1 import closed
c=p.c


def bound(b):c.require(c.snapshot(b['path'])['binding']==b,'Actual frozen artifact '+b['path'])


def main():
    c.framework_free();out=p.load('actual_outcome_v1.json');plan=p.load('execution_plan_v1.json')
    phases=[]
    for key in ('GPU_phase_binding','CPU_phase_binding'):
        b=out.get(key)
        if b:
            bound(b);phase=p.read(b['path']);c.require(phase['resources_closed'] and closed(phase['owned_cleanup']),'Every original actual phase native resource closed');phases.append(phase)
    if out['errors']:
        p.save('independent_actual_stop_readback_v1.json',dict(status='CONFIRMED_ACTUAL_STOP_NO_RETRY_NO_ADMISSION',
            actual_outcome_binding=c.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],
            errors=out['errors'],closed_actual_phases=len(phases),current_direction_admitted=False,
            new_unique_parameter_points=0,optimizer_updates=0))
        print('CONFIRMED_ACTUAL_STOP_NO_RETRY_NO_ADMISSION');return
    c.require(out['status']=='COMPLETE_ONE_SAME_POINT_JVP_AND_CURRENT_CPU_REVIEW' and len(phases)==2,'Actual full pipeline completed')
    gpu=p.load('GPU_worker_result_v1.json');review=p.load('CPU_review_v1.json')
    for key in ('raw_binding','capture_binding','construction_binding','direction_binding'):bound(gpu[key])
    for key in ('raw_binding','details_binding'):bound(review[key])
    c.require(review['raw_binding']==gpu['raw_binding'] and review['current_direction_admitted']
              and not review['actual_point_passed'] and gpu['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800)
              and gpu['source_probe_restored'] and gpu['temporary_point_unchanged'] and gpu['all13_actual_E470_arrays_exact'],
              'Actual single full JVP and source restoration; same point still rejected')
    design=p.read('logs/e481_existing_direction20_preparation_20261020/one_same_point_direction20_JVP_design_v1.json')
    bound(design['fixed_parameter_construction_binding']);bound(design['fixed_primal_reference_binding'])
    construction=p.read(gpu['construction_binding']['path']);direction=p.read(gpu['direction_binding']['path'])
    c.require(construction==p.read(design['fixed_parameter_construction_binding']['path'])
              and direction['normalized_named_digest']==design['normalized_direction_named_digest']
              and direction['existing_direction_index']==20 and direction['raw_normalization_sign']==-1 and direction['full_SHA_verified'],
              'Same exact existing E470 parameter bytes and original direction20')
    raw=arrays(gpu['raw_binding']['path']);reference=arrays(design['fixed_primal_reference_binding']['path'])
    c.require(len(raw)==22 and len(reference)==13,'All actual22 capture and13 reference arrays')
    for key,(shape,values,dtype) in reference.items():
        name=key[len('fixed_candidate_'):];actual=raw['primal_'+name]
        c.require(actual[0]==shape and actual[2]==dtype and actual[1].tobytes()==values.tobytes(),'Every actual current primal byte read back')
    for i in range(4):
        mask=raw['primal_mask_'+str(i)][1]
        for side in ('primal_','tangent_'):
            win=raw[side+'window_'+str(i)][1];pre=raw[side+'prefix_'+str(i)][1]
            c.require(all(win[k]==pre[k] for k,m in enumerate(mask) if m),'All current primal/tangent known masks')
            if i:c.require(pre[:20*192].tobytes()==raw[side+'window_'+str(i-1)][1][10*192:30*192].tobytes(),'All three actual prefix tangent recurrences')
    for side in ('primal_','tangent_'):
        chunks=[raw[side+'window_0'][1][:30*192].tobytes()]+[raw[side+'window_'+str(i)][1][20*192:30*192].tobytes() for i in (1,2,3)]
        c.require(b''.join(chunks)==raw[side+'committed'][1].tobytes(),'Exact unique60-frame primal/tangent stitching')
    c.require(not any(raw['tangent_prefix_0'][1]),'Only the original initial empty history has zero tangent')
    details=p.read(review['details_binding']['path']);saved=p.read(plan['current_details_binding']['path'])
    physical=p.read(plan['physical_plan_binding']['path']);model=p.read(physical['inputs']['model']['binding']['path'])
    old=arrays(physical['inputs']['arrays']['binding']['path']);rules=p.read(plan['response_numeric_binding']['path'])
    c.require(len(details['native_rows'])==173 and len(details['primitive_rows'])==5985
              and len(details['physical_sides'])==11970 and len(details['OR_alternatives'])==13680,'All current response/guard rows present')
    drifts=[]
    for i,(row,guard) in enumerate(zip(details['native_rows'],model['native173_original_direct_guards'])):
        key=guard['metric'];d=row['plus_derivative'];old_row=old['native_plus'][1][i*23:(i+1)*23]
        expected=old_row[20];norm=math.sqrt(math.fsum(v*v for v in old_row))
        c.require(row['metric']==key and row['current_E470_value']==saved['native']['profiles']['fixed_candidate'][key]
                  and row['original_cap']==guard['original_native_cap'] and row['old_E346_plus']==expected
                  and row['current_minus_old']==d-expected and row['current_passed']==(row['current_E470_value']<=guard['original_native_cap']),
                  'Every current native value/cap/old-column drift read back')
        for a,b in ((d,row['independent_plus']),(row['minus_derivative'],row['independent_minus'])):
            c.require(abs(a-b)<=rules['slope_abs']+rules['slope_rel']*abs(b),'Original independent current derivative arithmetic limit')
        drifts.append(dict(metric=key,old_E346_plus=expected,current_E470_plus=d,current_minus_old=d-expected,
                           absolute_relative_change=abs(d-expected)/abs(expected) if expected else None,
                           change_over_original23_projected_row_norm=abs(d-expected)/norm,
                           actual_failed=not row['current_passed'],current_minus=row['minus_derivative'],branch=row['branch']))
    for i,(row,guard,saved_value) in enumerate(zip(details['primitive_rows'],model['primitive_rows'],saved['all5985_actual_values'])):
        c.require(row['index']==i and row['key']==guard['key'] and row['value']==saved_value['value'],'Every primitive current base remains fixed')
        for offset,sign,bound_name in ((0,1,'upper_exact'),(1,-1,'lower_exact')):
            side=details['physical_sides'][2*i+offset];slack=sign*(F(Decimal(guard[bound_name]))-F(row['value']))
            c.require(side['original_side_index']==2*i+offset and F(side['current_exact_slack'])==slack
                      and side['failed']==(slack<0) and side['plus_slack_derivative']==-sign*row['plus_derivative'],
                      'Every original exact side and current derivative identity')
    cursor=0
    for group in model['existential_obligations']:
        for i in group['candidate_primitive_indices']:
            row=details['OR_alternatives'][cursor];cursor+=1
            v=F(saved['all5985_actual_values'][i]['value']);b=F(Decimal(group['bound_exact']));le=group['operator']=='some_cell_le'
            slack=b-v if le else v-b;d=details['primitive_rows'][i]['plus_derivative']
            c.require(row['primitive_index']==i and row['metric']==group['metric'] and F(row['exact_slack'])==slack
                      and row['satisfied']==(slack>=0) and row['plus_slack_derivative']==(-d if le else d),
                      'Every original OR alternative/slack/current derivative')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:c.verify(row)
    db=p.save('all173_actual_direction20_derivative_drift_v1.json',dict(rows=drifts,
        largest_dimensionless_changes=sorted(drifts,key=lambda r:r['change_over_original23_projected_row_norm'],reverse=True)[:12],
        derivative_units_are_metric_per_existing_direction=True,one_column_not_full23_matrix=True,
        dimensionless_scale_is_not_parameter_distance=True,parameter_VJP_adjoint_consistency_measured=False))
    result=dict(status='PASS_E482_REAL_SAME_POINT_DIRECTION20_AND_INDEPENDENT_CURRENT_RESPONSE_READBACK',
                actual_outcome_binding=c.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],derivative_drift_binding=db,
                actual_primal_arrays_exact=13,actual_tangent_arrays=9,generated_history_tangent_recurrences=3,
                actual_field_counts=gpu['actual_counts'],current_native_responses=173,current_primitive_responses=5985,
                original_exact_sides=11970,original_OR_alternatives=13680,current_direction_admitted=True,
                actual_point_passed=False,same_point_quality='163/173_UNCHANGED_REJECTED',
                actual_original_GPU_and_CPU_processes_Jobs_handles_closed=True,
                parameter_VJP_adjoint_consistency_measured=False,updated_full23_matrix_available=False,
                new_unique_parameter_points=0,new_gradient_directions=0,new_parameter_JVPs=1,optimizer_updates=0)
    p.save('independent_actual_current_point_response_readback_v1.json',result);print(json.dumps(result))


if __name__=='__main__':main()
