"""Original E470-based evaluator plus full E515 comparison, no guard changes."""


def review(*,E515_details,**kwargs):
    from assets.review_e514_fixed_correction_output_v1 import review as original_review
    result=original_review(**kwargs);require=kwargs['require']
    prior=E515_details['native']['profiles']['fixed_candidate']
    current=result['native']['profiles']['fixed_candidate']
    caps={g['metric']:g['original_native_cap'] for g in kwargs['model']['native173_original_direct_guards']}
    rows=[]
    for key in sorted(caps):
        old=prior[key];v=current[key];cap=caps[key]
        rows.append(dict(metric=key,E515_value=old,actual_value=v,original_cap=cap,
            E515_passed=old<=cap,actual_passed=v<=cap,change=v-old,worsened=v>old,
            newly_failed=old<=cap<v,resolved=old>cap>=v))
    require(len(rows)==173 and sum(r['E515_passed'] for r in rows)==169,
            'Preserve all169 passing E515 metrics and all four failed targets in comparison')
    result.update(all173_actual_changes_from_E515=rows,
        E515_resolved_failed_metrics=[r for r in rows if r['resolved']],
        E515_newly_failed_metrics=[r for r in rows if r['newly_failed']],
        E515_original169_passed_metrics_retained=[r for r in rows if r['E515_passed'] and r['actual_passed']],
        all173_numeric_worsenings_from_E515=[r for r in rows if r['worsened']],
        E515_is_comparison_not_parameter_start=True)
    return result
