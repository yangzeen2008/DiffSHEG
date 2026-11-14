"""Strict local finite-output gate; parameter derivatives are never admission."""
import math

def assess(native,requirements,floors,intervals,current_rows):
    def need(ok,message):
        if not ok:raise ValueError(message)
    def finite(value):return type(value) in (int,float) and math.isfinite(value)
    try:
        caps={r['metric']:r for r in requirements['requirements']};need(len(caps)==len(requirements['requirements'])==173,'Exactly173 immutable caps')
        for r in caps.values():need(r['scientific_tolerance']==0 and r['required_maximum']==min(r['original_B1_value'],r['original_CFM_value']) and finite(r['required_maximum']),'Original finite strict dual caps')
        rows=native['all173_dual_reference_metric_rows'];need(len(rows)==173 and len({r['metric'] for r in rows})==173 and {r['metric'] for r in rows}==set(caps),'Complete exact native metric set')
        failed=[];values={}
        for r in rows:
            need(finite(r['value']) and r['value']>=0 and r['required_maximum']==caps[r['metric']]['required_maximum'],'Native metric finite and cap unchanged')
            passed=r['value']<=r['required_maximum'];need(type(r['passed']) is bool and passed==r['passed'],'Native predicate matches strict comparison');values[r['metric']]=r['value']
            if not passed:failed.append(r['metric'])
        current={r['metric']:r for r in current_rows};need(set(current)==set(caps) and len(current_rows)==173,'Complete fixed E346 comparison')
        for key,r in current.items():need(finite(r['current_value']) and r['original_cap']==caps[key]['required_maximum'] and r['current_passed']==(r['current_value']<=r['original_cap']),'Fixed current native cap predicate unchanged')
        original={ (r['frame'],r['channel_index']):r for r in floors['all_lower_floor_records']};cells=native['full1440_floor_records'];need(len(original)==len(cells)==1440 and len({(r['frame'],r['channel_index']) for r in cells})==1440,'Every physical floor cell exactly once')
        low=[];raw_values=[]
        for r in cells:
            key=(r['frame'],r['channel_index']);need(key in original and r['channel_name']==original[key]['channel_name'] and r['required_raw_floor']==floors['required_raw_floor'] and finite(r['anchor_value']),'Original physical cell identity, value and floor')
            raw_values.append(r['anchor_value'])
            if r['anchor_value']<floors['required_raw_floor']:low.append(key)
        upper=any(v<=floors['required_minimum_upper'] for v in raw_values)
        regions=native['all42_region_rows'];need(len(regions)==42 and len({r['region'] for r in regions})==42 and {r['region'] for r in regions}==set(intervals['intervals']),'All original42 activity interval guards')
        bad_regions=[]
        for r in regions:
            bound=intervals['intervals'][r['region']];need(finite(r['actual_energy']) and r['actual_energy']>=0 and r['required_lower_energy']==bound['lower_energy'] and r['required_upper_energy']==bound['upper_energy'],'Finite native energy and unchanged original interval')
            if not bound['lower_energy']<=r['actual_energy']<=bound['upper_energy']:bad_regions.append(r['region'])
        accepted=not failed and not low and upper and not bad_regions
        need(type(native['full_finite_gate_accepted']) is bool and native['full_finite_gate_accepted']==accepted,'Independent predicates agree with original full gate')
        protected={k for k,r in current.items() if r['current_passed']};new_failed=sorted(set(failed)&protected)
        return dict(status='LOCAL_GATE_PASS_REQUIRES_INDEPENDENT_CONFIRMATION' if accepted else 'LOCAL_REGRESSION_STOP',evidence_complete=True,full_local_gate_accepted=accepted,passed_original173=173-len(failed),failed_original_metrics=sorted(failed),passed_physical_floors=1440-len(low),violating_physical_cells=low,existential_upper_pass=upper,passed_original42=42-len(bad_regions),failed_activity_regions=sorted(bad_regions),previously_passing_metrics_protected_by_actual_evaluation=sorted(protected),newly_failed_previous_passes=new_failed,values_worsened_vs_E346=[dict(metric=k,current=current[k]['current_value'],candidate=v,delta=v-current[k]['current_value']) for k,v in sorted(values.items()) if v>current[k]['current_value']],no_new_failed_thresholds=len(new_failed)==0,diagnostic_no_new_failed_thresholds_is_not_quality_admission=True,derivative_availability_not_used_for_finite_acceptance=True,pre_evaluation_safety_guarantee=False,training_authorized=False)
    except (ValueError,KeyError,TypeError,OverflowError) as exc:
        return dict(status='INCOMPLETE_EVIDENCE_STOP',evidence_complete=False,full_local_gate_accepted=False,error_type=type(exc).__name__,error=str(exc),training_authorized=False)
