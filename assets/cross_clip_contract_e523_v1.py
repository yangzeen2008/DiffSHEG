"""Explicit input/score separation and case-local guards from paired references."""
from decimal import Decimal,localcontext
import copy,math


def adapt(np,bank,case,require):
    i=case['source_index']
    require(i in range(4) and case['window_indices']==[0,1,2,3]
        and case['score_relative_frames']==[0,60] and not case['GT_prefixes_authorized'],
        'Fixed first-four-window cold case, no GT history')
    generation={k:bank[k][i:i+1,:4].copy() for k in ('audio','mel','hubert','speaker')}
    for k in ('aa_mean','aa_std','face_mean','face_std'):generation[k]=bank[k].copy()
    scoring={k:bank[k].copy() for k in ('aa_mean','aa_std','face_mean','face_std')}
    scoring['gt_normalized']=bank['target_joined'][i:i+1,:64].copy()
    require(scoring['gt_normalized'].shape==(1,64,192)
        and all(not any(x in key for x in ('target','gt','truth')) for key in generation),
        'Generation view contains no GT, separate64 visible-frame scoring view')
    routed=copy.deepcopy(case);routed['source_index']=0
    return generation,scoring,routed


def profile_output(np,torch,output,scoring,budget,require):
    from utils.rollout_objectives import compute_rollout_objectives
    from assets.experimental_rollout_pair_quality_v1 import profile
    require(output.shape==(1,60,192) and output.dtype==np.float64 and np.isfinite(output).all(),
        'Actual committed60-frame Double output for scoring only')
    with torch.no_grad():
        metrics=compute_rollout_objectives(torch.from_numpy(output),torch.from_numpy(scoring['gt_normalized'][:,:60].astype(np.float64)),
            unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,
            mean_axis_angle=scoring['aa_mean'],std_axis_angle=scoring['aa_std'],
            face_mean=scoring['face_mean'],face_std=scoring['face_std'])['metrics']
    native=profile(metrics);require(len(native)==173,'Every same native173 metric present');budget()
    return metrics,native


def compile_contract(template,B1_metrics,CFM_metrics,require):
    from assets.experimental_rollout_pair_quality_v1 import profile,compare_case
    compare_case(B1_metrics,CFM_metrics)  # Also checks all paired GT supports.
    B1=profile(B1_metrics);CFM=profile(CFM_metrics);caps={k:min(B1[k],CFM[k]) for k in B1}
    require(len(caps)==173 and set(caps)=={r['metric'] for r in template['native173_original_direct_guards']},
        'New paired173 caps with original metric membership')
    D=Decimal.from_float
    def face_bound(metric,operator):
        if metric=='existing_other_face_existential_upper':metric='face_range_absolute_error/other_face/min'
        _,group,edge=metric.split('/');target=B1_metrics['face_range']['target'][group][edge];cap=caps[metric]
        # Preserve actual binary64 raw-face bound construction, as in original guards.
        return target-cap if operator in ('all_ge','some_cell_ge') else target+cap
    primitives=[]
    with localcontext() as context:
        context.prec=240
        for row in template['primitive_rows']:
            family=row['family'];line=copy.deepcopy(row['lineage'])
            if family=='MSE':
                lo=Decimal(0);hi=D(caps[row['key']]);line=dict(native=row['key'],original_cap=caps[row['key']],retained_local_upper=None)
            elif family=='amplitude_energy':
                metric=line['native'];_,kind,span,amplitude,group=metric.split('/')
                target=B1_metrics['full_unit_amplitude']['target'] if kind=='full' else next(
                    r for r in B1_metrics['amplitude']['target'] if span=='{}:{}'.format(r['start'],r['stop']))
                value=D(target[amplitude][group]);cap=D(caps[metric]);lo=max(Decimal(0),value-cap)**2;hi=(value+cap)**2
                line=dict(native=metric,direct_native_finite_gate_mandatory=True)
            elif family=='transition_energy':
                cap=min(caps[k] for k in line['native_parent_metrics']);lo=Decimal(0);hi=D(cap)**2;line['effective_native_angle_cap']=cap
            else:
                require(family=='raw_face','Same four physical primitive families')
                parents={r['native_parent'] for r in line['lower_lineage']+line['upper_lineage'] if r['native_parent'].startswith('face_range_absolute_error/')}
                lowers=[face_bound(k,'all_ge') for k in parents if k.endswith('/min')]
                uppers=[face_bound(k,'all_le') for k in parents if k.endswith('/max')]
                require(lowers and uppers,'Every raw coordinate has original range-parent coverage')
                low=max(lowers);high=min(uppers);lo=D(low);hi=D(high)
                line['effective_raw_lower']=low;line['effective_raw_upper']=high
                line['lower_lineage']=[dict(native_parent=k,raw_bound=face_bound(k,'all_ge')) for k in sorted(parents) if k.endswith('/min')]
                line['upper_lineage']=[dict(native_parent=k,raw_bound=face_bound(k,'all_le')) for k in sorted(parents) if k.endswith('/max')]
            primitives.append(dict(index=row['index'],key=row['key'],family=family,lineage=line,lower_exact=str(lo),upper_exact=str(hi)))
    obligations=[]
    for r in template['existential_obligations']:
        obligations.append(dict(metric=r['metric'],operator=r['operator'],bound_exact=str(D(face_bound(r['metric'],r['operator']))),
            candidate_primitive_indices=r['candidate_primitive_indices'][:],future_witness_selected=False))
    floors=[]
    floor=face_bound('face_range_absolute_error/other_face/min','all_ge')
    for link in template['original1440_floor_links']:
        original=link['original_floor'];floors.append(dict(primitive_index=link['primitive_index'],original_floor=dict(
            frame=original['frame'],channel_index=original['channel_index'],channel_name=original['channel_name'],required_raw_floor=floor)))
    canonical=[dict(region=r['region'],metric=r['metric'],strict_dual_reference_cap=caps[r['metric']],scientific_tolerance=0)
        for r in template['canonical42_original_direct_guards']]
    require(len(primitives)==5985 and len(floors)==1440 and len(canonical)==42 and len(obligations)==7,
        'Full case-local physical topology')
    return dict(status='CASE_LOCAL_PAIRED_REFERENCE_CONTRACT_NATIVE_FINITE_REVIEW_MANDATORY',
        primitive_rows=primitives,existential_obligations=obligations,original1440_floor_links=floors,
        canonical42_original_direct_guards=canonical,native173_original_direct_guards=[dict(metric=k,original_native_cap=caps[k]) for k in sorted(caps)],
        strict_paired_reference_profiles=dict(unmoved_B1=B1,original_CFM_fixed_point=CFM),scientific_tolerance=0,
        current_Scott_bounds_copied=False,old_two_Scott_local_prediction_caps_transferred=False,
        derivative_responses_transferred=False,physical_bounds_do_not_replace_direct_native_acceptance=True,
        binary64_boundary_equivalence_not_certified=True)


def review_output(np,torch,output,scoring,contract,budget,require):
    from assets.saved_output_proxy_e433_v1 import primitive_values,review_primitive_values
    metrics,native=profile_output(np,torch,output,scoring,budget,require)
    caps={r['metric']:r['original_native_cap'] for r in contract['native173_original_direct_guards']}
    rows=[dict(metric=k,value=native[k],cap=caps[k],passed=native[k]<=caps[k]) for k in sorted(caps)]
    values=primitive_values(np,torch,output,scoring,contract,native,budget,require);physical=review_primitive_values(values,contract)
    canonical=[dict(region=r['region'],metric=r['metric'],passed=native[r['metric']]<=r['strict_dual_reference_cap']) for r in contract['canonical42_original_direct_guards']]
    from fractions import Fraction as F
    floors=sum(F(values[r['primitive_index']])>=F(r['original_floor']['required_raw_floor']) for r in contract['original1440_floor_links'])
    passed=all(r['passed'] for r in rows) and all(r['passed'] for r in canonical) and floors==1440 and not physical['failed_physical_sides'] and physical['all_OR_passed']
    return dict(native_profile=native,all173_native_rows=rows,passed_native173=sum(r['passed'] for r in rows),
        canonical42_rows=canonical,passed_canonical42=sum(r['passed'] for r in canonical),passed_floor1440=floors,
        physical=physical,primitive_values=values,all_guards_passed=bool(passed),scientific_tolerance=0,
        direct_native_acceptance_mandatory=True,physical_and_native_both_required=True)
