"""Join two actual current-point columns; no solve, step or parameter change."""
from pathlib import Path
from fractions import Fraction as F
import json,math,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e477_same_point_direction21_v1 as p
c=p.c
OLD='logs/e475_same_point_direction06_20261020'


def read(path):return json.loads((ROOT/path).read_bytes())


def verify(b):c.require(c.snapshot(b['path'])['binding']==b,'Bound actual paired-column artifact')


def main():
    c.framework_free();current=p.load('independent_actual_current_point_response_readback_v1.json')
    previous=read(OLD+'/independent_actual_current_point_response_readback_v1.json')
    c.require(current['current_direction_admitted'] and previous['current_direction_admitted']
              and not current['actual_point_passed'] and not previous['actual_point_passed'],
              'Both actual columns independently admitted, same point still rejected')
    results=[];bindings=[]
    for ns in (OLD,p.NS):
        cpu=read(ns+'/CPU_review_v1.json');gpu=read(ns+'/GPU_worker_result_v1.json')
        for b in (cpu['details_binding'],gpu['construction_binding'],gpu['direction_binding']):verify(b);bindings.append(b)
        construction=read(gpu['construction_binding']['path'])
        results.append((read(cpu['details_binding']['path']),gpu,construction))
    (one,g1,made1),(two,g2,made2)=results
    c.require(made1==made2 and g1['temporary_point_hash']==g2['temporary_point_hash']
              and g1['source_probe_restored'] and g2['source_probe_restored'],
              'Exactly the same fixed temporary parameter point and both source restorations')
    d6=read(g1['direction_binding']['path']);d21=read(g2['direction_binding']['path'])
    c.require(d6['existing_direction_index']==6 and d21['existing_direction_index']==21
              and d6['sign']==d21['sign']==1 and d21['raw_normalization_sign']==-1,
              'Same positive column orientations, original direction21 raw sign negative')
    native=[];primitives=[];nplus=[];nminus=[];plus=[];failed=[]
    for a,b in zip(one['native_rows'],two['native_rows']):
        c.require(a['metric']==b['metric'] and a['current_E470_value']==b['current_E470_value']
                  and a['original_cap']==b['original_cap'] and a['current_passed']==b['current_passed'],
                  'All paired native values/caps/decisions refer to one actual point')
        nplus.append([a['plus_derivative'],b['plus_derivative']]);nminus.append([a['minus_derivative'],b['minus_derivative']])
        row=dict(metric=a['metric'],current_value=a['current_E470_value'],original_cap=a['original_cap'],
                 current_passed=a['current_passed'],direction06_plus=a['plus_derivative'],direction21_plus=b['plus_derivative'],
                 direction06_minus=a['minus_derivative'],direction21_minus=b['minus_derivative'],
                 old_E346_direction21_plus=b['old_E346_plus'],
                 current21_minus_old=b['current_minus_old'],current_branch06=a['branch'],current_branch21=b['branch'])
        native.append(row)
    for a,b in zip(one['primitive_rows'],two['primitive_rows']):
        c.require(a['index']==b['index'] and a['key']==b['key'] and a['value']==b['value'],'All paired5985 primitive identities/current values')
        plus.append([a['plus_derivative'],b['plus_derivative']])
        primitives.append(dict(index=a['index'],key=a['key'],current_value=a['value'],
                               direction06_plus=a['plus_derivative'],direction21_plus=b['plus_derivative']))
    for a,b in zip(one['physical_sides'],two['physical_sides']):
        c.require(a['original_side_index']==b['original_side_index'] and a['key']==b['key']
                  and a['current_exact_slack']==b['current_exact_slack'] and a['failed']==b['failed'],
                  'Both current columns preserve all original physical decisions')
        if a['failed']:
            failed.append(dict(original_side_index=a['original_side_index'],key=a['key'],
                               current_exact_slack=a['current_exact_slack'],
                               direction06_plus_slack=a['plus_slack_derivative'],direction21_plus_slack=b['plus_slack_derivative']))
    c.require(one['OR_groups']==two['OR_groups'] and len(native)==173 and len(primitives)==5985 and len(failed)==11,
              'All same-point original coverage retained')
    mouth=next(r for r in failed if r['original_side_index']==19)
    finger=next(r for r in failed if r['original_side_index']==262)
    a,b=F(mouth['direction06_plus_slack']),F(mouth['direction21_plus_slack'])
    c1,d=F(finger['direction06_plus_slack']),F(finger['direction21_plus_slack'])
    determinant=a*d-b*c1
    normalized_cosine=float(a*c1+b*d)/(math.hypot(float(a),float(b))*math.hypot(float(c1),float(d)))
    pair=dict(mouth_lower=mouth,right_finger_pose_upper=finger,
              exact_stored_Float64_response_determinant=str(determinant),determinant_float=float(determinant),
              nonzero_determinant=determinant!=0,row_cosine=normalized_cosine,
              interpretation='Nonzero determinant is independence of these two rows in the two measured coefficient coordinates. It is not joint feasibility with all guards, a full parameter Gram certificate or a finite-step safety statement.',
              no_coefficients_or_step_selected=True,new_solver_calls=0)
    points=dict(actual_point='same immutable E470 construction',temporary_point_hash=g1['temporary_point_hash'],
                candidate_parameter_named_digest=made1['candidate_parameter_named_digest'],
                existing_direction_indices=[6,21],current_column_count=2,original_direction_count=23,
                original_remaining21_columns_are_not_current_columns=True,
                full23_current_response_available=False,parameter_VJP_adjoint_consistency_measured=False)
    registry=p.save('admitted_same_E470_current_columns06_21_v1.json',dict(status='TWO_ACTUAL_SAME_POINT_CURRENT_COLUMNS_NO_MIXED_ANCHOR_MATRIX',
        point=points,input_bindings=bindings,native_metric_order=[r['metric'] for r in native],
        native_plus_response_rows=nplus,native_minus_response_rows=nminus,
        primitive_order=[r['key'] for r in primitives],primitive_plus_response_rows=plus,
        new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    nb=p.save('all173_current_columns06_21_and_old21_comparison_v1.json',dict(rows=native,point=points))
    fb=p.save('all11_failed_sides_current_columns06_21_v1.json',dict(rows=failed,witness_pair=pair))
    result=dict(status='COMPLETE_TWO_ACTUAL_CURRENT_COLUMNS_AND_WITNESS_PAIR_COMPARISON',registry_binding=registry,
                native_comparison_binding=nb,failed_side_comparison_binding=fb,witness_pair=pair,
                same_point_quality='163/173_UNCHANGED_REJECTED',new_unique_parameter_points=0,
                new_gradient_directions=0,new_solver_calls=0,optimizer_updates=0)
    p.save('paired_current_response_result_v1.json',result)
    print(json.dumps(dict(status=result['status'],witness_pair=pair)))
    for r in native:
        if not r['current_passed']:print(json.dumps(r))


if __name__=='__main__':main()
