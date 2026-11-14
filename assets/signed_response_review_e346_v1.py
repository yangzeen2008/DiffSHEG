"""Evaluate the predeclared signed-response scenario on the actual fixed point."""
def assess(np,gate,witness,contract,floors,previous_gate,older):
    from assets.saved_response_attribution_e343_v1 import amplitude,direct
    from assets.experimental_rollout_pair_quality_v1 import profile
    if witness['gamma']!=.5 or len(witness['rows'])!=55 or len(contract['rows'])!=52:raise ValueError('Fixed E345 scenario, no residual refit')
    records=[];native=gate['metrics'];cells={(x['frame'],x['channel_index']):x for x in gate['full1440_floor_records']}
    for i,row in enumerate(witness['rows']):
        key=row['label']
        if i<52:
            original=contract['rows'][i]
            if original['metric']!=key:raise ValueError('Exact original52 order')
            if key.startswith('amplitude_absolute_error/'):
                anchor=amplitude(native['anchor_theta1'],key)**2;actual=amplitude(native['fixed_candidate'],key)**2
            else:anchor=direct(native['anchor_theta1'],key);actual=direct(native['fixed_candidate'],key)
            passed=next(x['passed'] for x in gate['all173_dual_reference_metric_rows'] if x['metric']==key)
        else:
            cell=floors['currently_violating_cells'][i-52];anchor=cell['anchor_value'];actual=cells[cell['frame'],cell['channel_index']]['anchor_value'];passed=actual>=floors['required_raw_floor']
        change=actual-anchor;prediction=row['model_change'];innovation=change-prediction;padding=row['innovation_padding'];linear_error=change-row['linear_change'];calibration=row['signed_calibration_residual']
        records.append(dict(label=key,actual_scalar=actual,anchor_scalar=anchor,actual_change=change,predicted_model_change=prediction,model_innovation=innovation,predeclared_padding=padding,innovation_inside_fixed_band=bool(abs(innovation)<=padding),actual_minus_original_linear=linear_error,old_calibration_residual=calibration,old_residual_sign_retained=bool(linear_error*calibration>=0),native_metric_or_physical_floor_passed=bool(passed),absolute_model_error=abs(innovation),absolute_original_linear_error=abs(linear_error),signed_model_closer_than_original_linear=bool(abs(innovation)<abs(linear_error))))
    current={x['metric'] for x in gate['failed_original_metrics']};previous={x['metric'] for x in previous_gate['failed_original_metrics']};oldprofile=profile(older['metrics']['restored_proposed_point']);caps={x['metric']:x['required_maximum'] for x in gate['all173_dual_reference_metric_rows']};old={k for k,x in oldprofile.items() if x>caps[k]}
    if len(previous)!=57 or len(old)!=44:raise ValueError('Unchanged strict reference failure sets')
    represented={r['label'] for r in records[:52]};aliases={'face_range_absolute_error/face/min','face_range_absolute_error/other_face/min'};partition=dict(represented52=sorted(current&represented),local_min_aliases2=sorted(current&aliases),remaining119=sorted(current-represented-aliases))
    canonical=[x['metric'] for x in contract['rows'] if x['metric'].split('/')[-1] in ('left_arm','left_fingers','right_arm','right_fingers','mouth_jaw','other_face') and x['metric'].startswith('amplitude_absolute_error/')]
    if len(canonical)!=42 or sum(map(len,partition.values()))!=len(current):raise ValueError('Strict42 scope and full disjoint original173 failure partition')
    blocker=next(x for x in records if x['label']=='amplitude_absolute_error/block/0:10/gesture_pairwise_rms_radians/left_fingers')
    return dict(status='COMPLETE_FIXED_SIGNED_RESPONSE_REAL_POINT_REVIEW',rows=records,original_metric_rows=52,additional_physical_floor_rows=3,innovation_fraction=.5,innovation_bands_passed=sum(x['innovation_inside_fixed_band'] for x in records),all55_innovation_bands_passed=all(x['innovation_inside_fixed_band'] for x in records),signed_model_closer_rows=sum(x['signed_model_closer_than_original_linear'] for x in records),old_residual_sign_retained_rows=sum(x['old_residual_sign_retained'] for x in records),left_finger_bottleneck=blocker,failed_original_metric_partition=partition,failed_original173_metrics=len(current),previous_E342_failed_metrics=len(previous),older_E326_failed_metrics=len(old),vs_E342_repaired=sorted(previous-current),vs_E342_newly_failed=sorted(current-previous),vs_E326_repaired=sorted(old-current),vs_E326_newly_failed=sorted(current-old),strict_dual_reference_canonical42_passed=sum(gate['profiles']['fixed_candidate'][key]<=caps[key] for key in canonical),legacy_B1_only42_passed=gate['passed_original42_regions'],full_native_quality_accepted=gate['full_finite_gate_accepted'],model_falsified_at_this_point=not all(x['innovation_inside_fixed_band'] for x in records),one_development_point_not_generalization=True,thresholds_changed=False,residuals_refitted=False,new_QP_solves=0,new_parameter_VJPs=0,new_updates=0,training_authorized=False)
