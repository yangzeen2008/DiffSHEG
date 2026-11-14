"""Trace the shared circuit side to the actual native face minimum and channel."""
from pathlib import Path
from fractions import Fraction as F
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e483_four_current_column_feasibility_v1 as p


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    for b in plan['input_bindings']:p.verify(b)
    cert=p.read(result['certificate_binding']['path']);registry=p.read(plan['registry_binding']['path']);model=p.read(plan['model_binding']['path'])
    data=p.read(plan['current_details_bindings'][-1]['path'])
    circuits=cert['all_obstructing_five_side_certificates'];common=set.intersection(*(set(c['original_side_indices']) for c in circuits))
    p.c.require(common=={8627},'Exactly one original side shared by all33 enumerated five-side certificates')
    side=8627;primitive_index=side//2;definition=model['primitive_rows'][primitive_index];actual=data['primitive_rows'][primitive_index]
    key='face_range_absolute_error/other_face/min'
    native_index=next(i for i,r in enumerate(model['native173_original_direct_guards']) if r['metric']==key)
    guard=model['native173_original_direct_guards'][native_index];native=data['native_rows'][native_index]
    p.c.require(definition['key']=='raw_face/27/11' and definition['lineage']['channel_name']=='eyeLookDownRight'
                and any(r['native_parent']==key and r['raw_bound']==guard['raw_lower_bound'] for r in definition['lineage']['lower_lineage']), 'Original bound has native other_face/min lineage')
    cells=[]
    for d,a in zip(model['primitive_rows'],data['primitive_rows']):
        if d['family']=='raw_face' and d['lineage']['channel_index'] in guard['group_indices']:
            cells.append((a['value'],d['lineage']['frame'],d['lineage']['channel_index']))
    minimum=min(x[0] for x in cells);active=[(f,c) for v,f,c in cells if v==minimum]
    p.c.require(active==[(27,11)] and minimum==actual['value']
                and abs(minimum-guard['target_extreme'])==native['current_E470_value']
                and native['current_E470_value']>guard['original_native_cap']
                and native['branch']['unique_active'] and native['branch']['active_cells']==[dict(frame=27,channel_index=11)],
                'Actual current group minimum, original native failure and unique active coordinate reproduced')
    p.c.require(registry['native_plus_response_rows'][native_index]==[-v for v in registry['primitive_plus_response_rows'][primitive_index]],
                'All four current native minimum derivatives equal the negative active raw-coordinate derivatives')
    p.save('shared_native_face_minimum_lineage_readback_v1.json',dict(
        status='PASS_ALL33_CIRCUITS_SHARE_ACTUAL_NATIVE_FACE_MINIMUM_SIDE',
        certificate_binding=result['certificate_binding'],shared_original_side_index=side,primitive_index=primitive_index,
        raw_key=definition['key'],channel_name=definition['lineage']['channel_name'],frame_index_zero_based=27,channel_index_zero_based=11,
        current_raw_value=minimum,original_raw_lower_bound=guard['raw_lower_bound'],native_metric=key,
        current_native_value=native['current_E470_value'],original_native_cap=guard['original_native_cap'],
        native_excess=native['current_E470_value']-guard['original_native_cap'],unique_current_active_cell=True,
        native_derivatives_by_current_columns_06_21_09_20=registry['native_plus_response_rows'][native_index],
        original_lower_lineage=definition['lineage']['lower_lineage'],circuits_audited=len(circuits),
        claim_only_about_enumerated_failed_side_circuits_not_unique_global_obstruction=True,
        removing_shared_guard_not_authorized_and_not_proven_to_make_model_feasible=True,
        new_GPU_calls=0,new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_SHARED_NATIVE_FACE_MINIMUM_LINEAGE',channel=definition['lineage']['channel_name'],
        native_excess=native['current_E470_value']-guard['original_native_cap'],shared_by_circuits=len(circuits))))


if __name__=='__main__':main()
