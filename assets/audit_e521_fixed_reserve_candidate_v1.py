"""Independent saved-output/gate readback for one actual fixed network point."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import json,math,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e521_fixed_reserve_candidate_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/audit_e521_fixed_reserve_candidate_v1.py'


def binding(b):
    c.require(c.snapshot(b['path'])['binding']==b,'Durable actual artifact SHA')


def main():
    c.framework_free();plan=p.load('execution_plan_v1.json');out=p.load('actual_outcome_v1.json')
    c.require(out['status']=='COMPLETE_ONE_REAL_PARAMETER_POINT_AND_ORIGINAL_CPU_REVIEW'
              and not out['errors'] and out['owner_seconds']<2100,'Completed original owner and complete real GPU plus CPU review')
    for label in ('GPU','CPU'):
        phase=p.load(label+'_owned_phase_outcome_v1.json')
        c.require(not phase['errors'] and phase['resources_closed'] and closed(phase['owned_cleanup']),
                  'Every original phase process/Job/physical handle closed')
        env=p.load(label+'_environment_before_framework_v1.json')
        contract=p.read(plan['worker_environment_contract_binding']['path'])
        c.require(env['environment']==contract['expected_'+label] and not env['frameworks_imported'],
                  'Actual original environment recorded before framework import in both phases')
    gpu=p.load('GPU_worker_result_v1.json');review=p.load('CPU_review_v1.json')
    for key in ('raw_binding','capture_binding','construction_binding'):binding(gpu[key])
    binding(review['details_binding']);binding(review['raw_binding'])
    c.require(gpu['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800)
              and gpu['source_probe_restored'] and gpu['original_parameter_buffer_objects_and_versions_restored']
              and gpu['execution_state_hash_restored'] and gpu['state_hash_before']==gpu['state_hash_after']
              and gpu['new_parameter_points']==1 and gpu['new_VJP_calls']==gpu['new_JVP_calls']==gpu['optimizer_updates']==gpu['source_model_updates']==0,
              'One full original fixed-point rollout, zero updates/AD and complete source restoration')
    made=p.read(gpu['construction_binding']['path']);baseline=p.read(plan['E470_construction_binding']['path'])
    scalars=p.read(plan['correction_coefficient_binding']['path'])
    c.require(made['base_E470_parameter_named_digest']==baseline['candidate_parameter_named_digest']
              and made['serialized_coefficient_bytes_hex']==scalars['coefficient_bytes_hex']
              and made['existing_direction_indices']==scalars['current_existing_direction_indices']
              and made['candidate_parameter_named_digest']!=made['base_E470_parameter_named_digest']
              and made['changed_parameter_coordinates']>0
              and made['all13_raw_SHAs_and_named_and_normalized_digests_verified']
              and made['all_correction_map_handles_closed'] and made['original_B1_buffers']==8
              and made['new_unique_parameter_points']==1 and made['optimizer_updates']==0,
              'One actual corrected point from exact E470 bytes and unchanged thirteen serialized coefficients')
    raw=arrays(gpu['raw_binding']['path']);physical=p.read(plan['physical_plan_binding']['path'])
    anchor_all=arrays(physical['inputs']['anchor_raw']['binding']['path'])
    anchor={k:v for k,v in anchor_all.items() if k.startswith('fixed_candidate_')}
    c.require(len(raw)==13 and set(raw)==set(anchor),'All original13 durable arrays')
    for key,v in raw.items():c.require(v[0]==anchor[key][0] and v[2]==anchor[key][2],'Every original saved array shape/dtype')
    for i in range(4):
        win=raw['fixed_candidate_window_'+str(i)][1];pre=raw['fixed_candidate_prefix_'+str(i)][1];mask=raw['fixed_candidate_mask_'+str(i)][1]
        c.require(mask.tobytes()==anchor['fixed_candidate_mask_'+str(i)][1].tobytes()
                  and all(win[k]==pre[k] for k,m in enumerate(mask) if m),'Original fixed masks and actual generated known values')
        if i:
            previous=raw['fixed_candidate_window_'+str(i-1)][1]
            c.require(pre[:20*192].tobytes()==previous[10*192:30*192].tobytes(),'All3 exact generated-history recurrences')
        else:c.require(not any(pre) and not any(mask),'Original empty initial history')
    committed=raw['fixed_candidate_committed'][1]
    chunks=[raw['fixed_candidate_window_0'][1][:30*192].tobytes()]+[raw['fixed_candidate_window_'+str(i)][1][20*192:30*192].tobytes() for i in range(1,4)]
    c.require(raw['fixed_candidate_committed'][0]==(1,60,192) and b''.join(chunks)==committed.tobytes(),'All11520 unique committed coordinates and exact original stitching')
    details=p.read(review['details_binding']['path']);native=details['native'];physical_gates=details['physical']
    model=p.read(physical['inputs']['model']['binding']['path']);rows=details['all5985_actual_values']
    c.require(len(rows)==5985 and all(x['index']==i and x['key']==model['primitive_rows'][i]['key'] for i,x in enumerate(rows)),
              'All original physical primitive identities and values')
    values=[F(x['value']) for x in rows];fail=[]
    for i,row in enumerate(model['primitive_rows']):
        for side,excess in [(2*i,values[i]-F(D(row['upper_exact']))),(2*i+1,F(D(row['lower_exact']))-values[i])]:
            if excess>0:fail.append(dict(original_side_index=side,key=row['key'],excess=float(excess)))
    groups=[]
    for g in model['existential_obligations']:
        bound=F(D(g['bound_exact']));xs=[values[i] for i in g['candidate_primitive_indices']]
        count=sum(x>=bound for x in xs) if g['operator']=='some_cell_ge' else sum(x<=bound for x in xs)
        groups.append(dict(metric=g['metric'],operator=g['operator'],candidate_count=len(xs),satisfying_count=count,passed=count>0,witness_selected=False))
    c.require(fail==physical_gates['failed_physical_sides'] and groups==physical_gates['OR_groups']
              and physical_gates['original_physical_sides_checked']==11970
              and sum(x['candidate_count'] for x in groups)==13680,'Independent exact original11970 sides and7 OR groups/all13680 alternatives')
    metric_rows=native['all173_dual_reference_metric_rows'];region_rows=native['all42_region_rows'];floor_rows=native['full1440_floor_records']
    caps={x['metric']:x['original_native_cap'] for x in model['native173_original_direct_guards']}
    c.require(len(metric_rows)==173 and len(region_rows)==42 and len(floor_rows)==1440
              and set(caps)=={x['metric'] for x in metric_rows},'Complete original native guards')
    decisions={}
    for row in metric_rows:
        key=row['metric'];ok=row['value']<=caps[key]
        c.require(row['value']==native['profiles']['fixed_candidate'][key] and row['required_maximum']==caps[key]
                  and row['passed']==ok,'Every original native scalar and unchanged cap/decision')
        decisions[key]=ok
    canonical=0
    for row,g in zip(region_rows,model['canonical42_original_direct_guards']):
        c.require(row['metric']==g['metric'] and row['region']==g['region'] and row['passed']==decisions[g['metric']],
                  'Every original canonical region identity and native decision')
        canonical+=row['passed']
    floors=sum(values[g['primitive_index']]>=F(g['original_floor']['required_raw_floor']) for g in model['original1440_floor_links'])
    c.require(floors==sum(not x['current_lower_violation'] for x in floor_rows)==native['passed_lower_floors']==review['passed_floor1440']
              and canonical==native['passed_original42_regions']==review['passed_canonical42']
              and sum(decisions.values())==native['passed_original173_metrics']==review['passed_native173'],
              'All original173/42/1440 counts independently read back')
    changes=native['all173_actual_changes_from_E346'];resolved=[];kept=[];new_failures=[];all_worsened=[]
    for row in changes:
        key=row['metric'];base=native['profiles']['anchor_E346'][key];value=native['profiles']['fixed_candidate'][key]
        c.require(row['E346_value']==base and row['actual_candidate_value']==value and row['original_cap']==caps[key]
                  and row['was_passing']==(base<=caps[key]) and row['actual_passed']==decisions[key]
                  and row['actual_change']==value-base and row['worsened']==(value>base)
                  and row['new_failure']==(base<=caps[key] and not decisions[key]),'All173 gains and numerical regressions, unchanged original anchor')
        if not row['was_passing'] and row['actual_passed']:resolved.append(row)
        if row['was_passing'] and row['actual_passed']:kept.append(row)
        if row['new_failure']:new_failures.append(row)
        if row['worsened']:all_worsened.append(row)
    c.require(len(changes)==173 and sum(x['was_passing'] for x in changes)==147,
              'All147 originally passing guards and26 failed targets retained')
    c.require(native['scientific_tolerance']==0 and not native['training_authorized']
              and not native['checkpoint_promotion_authorized'] and not native['sealed_holdout_read'],
              'Zero scientific tolerance and no training/promotion/holdout')
    passed=bool(native['full_finite_gate_accepted'] and not fail and all(x['passed'] for x in groups))
    c.require(passed==details['actual_point_all_original_gates_passed']==review['actual_point_passed']==out['actual_point_passed'],
              'Scientific acceptance separate from complete execution')
    baseline_details=p.read(plan['E470_details_binding']['path'])
    baseline_profile=baseline_details['native']['profiles']['fixed_candidate']
    base_changes=details['all173_actual_changes_from_E470']
    resolved470=[];new470=[];kept470=[];worsened470=[]
    c.require(len(base_changes)==173 and len({r['metric'] for r in base_changes})==173,'Every E470 native metric compared once')
    for row in base_changes:
        key=row['metric'];old=baseline_profile[key];v=native['profiles']['fixed_candidate'][key];cap=caps[key]
        c.require(row['E470_value']==old and row['actual_value']==v and row['original_cap']==cap
                  and row['E470_passed']==(old<=cap) and row['actual_passed']==(v<=cap)
                  and row['change']==v-old and row['worsened']==(v>old)
                  and row['newly_failed']==(old<=cap<v) and row['resolved']==(old>cap>=v),
                  'Independent all173 actual E470 gains and regressions, unchanged caps')
        if row['resolved']:resolved470.append(row)
        if row['newly_failed']:new470.append(row)
        if row['E470_passed'] and row['actual_passed']:kept470.append(row)
        if row['worsened']:worsened470.append(row)
    c.require(sum(r['E470_passed'] for r in base_changes)==163
              and details['E470_resolved_failed_metrics']==resolved470
              and details['E470_newly_failed_metrics']==new470
              and details['all173_numeric_worsenings_from_E470']==worsened470,
              'Preserved every E470 gain, new failure and numeric worsening')
    reference515=p.read(plan['E515_details_binding']['path'])['native']['profiles']['fixed_candidate']
    changes515=details['all173_actual_changes_from_E515'];resolved515=[];new515=[];kept515=[];worsened515=[]
    c.require(len(changes515)==173 and {r['metric'] for r in changes515}==set(caps),'All173 E515 comparisons present once')
    for row in changes515:
        key=row['metric'];old=reference515[key];value=native['profiles']['fixed_candidate'][key];cap=caps[key]
        c.require(row==dict(metric=key,E515_value=old,actual_value=value,original_cap=cap,
            E515_passed=old<=cap,actual_passed=value<=cap,change=value-old,worsened=value>old,
            newly_failed=old<=cap<value,resolved=old>cap>=value),'Independent complete E515 gains and regressions')
        if old>cap>=value:resolved515.append(row)
        if old<=cap<value:new515.append(row)
        if old<=cap and value<=cap:kept515.append(row)
        if value>old:worsened515.append(row)
    c.require(sum(reference515[k]<=caps[k] for k in caps)==169
        and details['E515_resolved_failed_metrics']==resolved515 and details['E515_newly_failed_metrics']==new515
        and details['E515_original169_passed_metrics_retained']==kept515
        and details['all173_numeric_worsenings_from_E515']==worsened515,'All169 prior passes and four failed targets fully retained as comparisons')
    registry=p.read(plan['current_registry_binding']['path']);coeff=[F(x) for x in scalars['exact_serialized_coefficients']]
    comparisons=details['all5985_actual_vs_serialized_current_affine']
    c.require(len(comparisons)==5985,'Every current-affine diagnostic retained')
    for i,(row,primitive) in enumerate(zip(comparisons,model['primitive_rows'])):
        base=baseline_details['all5985_actual_values'][i]['value']
        prediction=F(base)+sum(F(v)*a for v,a in zip(registry['primitive_plus_response_rows'][i],coeff))
        c.require(row['index']==i and row['key']==primitive['key'] and row['actual_value']==rows[i]['value']
                  and row['E470_value']==base and row['serialized_current_affine_prediction_float']==float(prediction)
                  and row['actual_minus_affine_float']==float(values[i]-prediction),
                  'Independent all5985 actual/current-affine diagnostics, no old E463 proxy')
    baseline_raw=arrays(plan['E470_output_binding']['path'])['fixed_candidate_committed'][1]
    coordinate_changes=[float(x)-float(y) for x,y in zip(committed,baseline_raw)]
    maximum_change=max(map(abs,coordinate_changes))
    c.require(maximum_change==details['actual_E470_output_displacement']['maximum_absolute_coordinate_difference'],
              'Actual E470 displacement independently read back, not surrogate error')
    from assets.audit_e273_single_real_field_precision_v1 import not_live
    exits=[]
    for label in ('GPU','CPU'):
        phase=p.load(label+'_owned_phase_outcome_v1.json');proc=phase['owned_cleanup']['popen_close']['original_process']
        exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    for row in plan['sources']+plan['protected']+plan['small_inputs']:c.verify(row)
    record=p.save('independent_serialized_output_and_original_gates_readback_v1.json',dict(
        status='COMPLETE_INDEPENDENT_REAL_CORRECTED_POINT_AND_ALL_ORIGINAL_GATES',raw_binding=gpu['raw_binding'],
        details_binding=review['details_binding'],constructed_parameter_digest=made['candidate_parameter_named_digest'],
        original_E470_parameter_digest=made['base_E470_parameter_named_digest'],
        serialized_correction_coefficient_bytes_hex=made['serialized_coefficient_bytes_hex'],
        all13_shapes_masks_and_history_checked=True,committed_coordinates_checked=11520,
        original_physical_sides_checked=11970,all_failed_physical_sides=fail,OR_groups=groups,OR_alternatives=13680,
        all173_original_native_decisions=decisions,passed_native173=sum(decisions.values()),passed_canonical42=canonical,
        passed_floor1440=floors,actual_point_passed=passed,full_execution_complete=True,
        original_failed26_targets_resolved=resolved,original147_passing_guards_retained=kept,
        new_failed_original_passing_guards=new_failures,all173_actual_changes_from_E346=changes,
        all173_numeric_worsenings_from_E346=all_worsened,
        all173_actual_changes_from_E470=base_changes,E470_resolved_failed_metrics=resolved470,
        E470_original163_passed_metrics_retained=kept470,E470_newly_failed_metrics=new470,
        all173_numeric_worsenings_from_E470=worsened470,
        all173_actual_changes_from_E515=changes515,E515_resolved_failed_metrics=resolved515,E515_newly_failed_metrics=new515,
        E515_original169_passed_metrics_retained=kept515,all173_numeric_worsenings_from_E515=worsened515,
        actual_E470_maximum_output_coordinate_change=maximum_change,
        maximum_absolute_primitive_affine_residual=max(abs(r['actual_minus_affine_float']) for r in comparisons),
        includes_parameter_rounding_and_network_nonlinearity=True,not_pure_network_Hessian=True,
        original_process_exit_facts=exits,original_sources_model_trainer_manuscript_and_inputs_preserved=True,
        scientific_tolerance=0,new_unique_parameter_points=1,new_VJP_calls=0,new_JVP_calls=0,optimizer_updates=0,
        training_authorized=False,checkpoint_promotion_authorized=False))
    print(json.dumps(dict(status='PASS_E521_INDEPENDENT_ACTUAL_READBACK',actual_point_passed=passed,
        passed_native173=sum(decisions.values()),passed_canonical42=canonical,passed_floor1440=floors,
        failed_physical_sides=len(fail),E470_resolved=len(resolved470),E470_new_failed=len(new470),receipt=record)))


if __name__=='__main__':main()
