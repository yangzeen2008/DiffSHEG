"""Prospective output constraints and algebraic response bookkeeping, never a solver."""
from fractions import Fraction
from decimal import Decimal, localcontext
import collections
import math


def compile_contract(np, torch, bank, points, gate, requirements, finite, coverage, manifest, floors, budget, need):
    from utils.rollout_objectives import (compute_rollout_objectives, _physical, _groups, _temporal,
        rollout_support, CANONICAL_SPINE_NECK_141_JOINTS)
    from utils.deployment_contract import FACIAL_CHANNELS
    from assets.experimental_rollout_pair_quality_v1 import profile
    caps={r['metric']:r for r in requirements['requirements']}
    old={r['metric']:r for r in coverage['rows']}
    need(len(caps)==len(old)==173 and set(caps)==set(old),'All173 original caps/coverage')
    for key,r in caps.items():
        need(r['scientific_tolerance']==0 and r['required_maximum']==min(r['original_B1_value'],r['original_CFM_value'])==old[key]['original_cap'],'Exact original dual-reference caps')
    gestures,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS)
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    truth=torch.from_numpy(bank['gt_normalized'][0,:60][None].astype(np.float64));physical={};native={};metric_tree={}
    with torch.no_grad():
        physical['GT']=_physical(truth,**stats)
        for label,raw in points.items():
            budget();tensor=torch.from_numpy(raw)
            m=compute_rollout_objectives(tensor,truth,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats)['metrics']
            metric_tree[label]=m;native[label]=profile(m);physical[label]=_physical(tensor,**stats)
            need(native[label]==gate['profiles'][label],'All173 real saved native values reproduced exactly')
    anchor=metric_tree['anchor_E346']; families=collections.Counter(k.split('/')[0] for k in caps)
    need(dict(families)==dict(component_mse=96,amplitude_absolute_error=56,max_adjacent_angle_radians=15,face_range_absolute_error=6),'Complete native family partition')
    derivatives={r['metric'] for r in coverage['rows'] if r['parameter_gradient_at_E346_available']}
    basis_metrics=manifest['current28_metrics'][:20]
    need(len(derivatives)==28 and derivatives==set(manifest['current28_metrics']) and len(basis_metrics)==20 and len(manifest['current20_maps'])==20,'Current28 from20 same-anchor directions')
    native_rows=[];mse_rows=[];amplitude_rows=[];peak_rows=[];range_rows=[]
    mse_basis=[];energy_basis=[]
    for key in sorted(caps):
        budget();parts=key.split('/');cap=caps[key]['required_maximum']
        common=dict(metric=key,original_native_cap=cap,scientific_tolerance=0,E346_value=old[key]['current_value'],
            currently_passed=old[key]['current_passed'],current_parameter_derivative_available=key in derivatives,
            proposal_required_native_upper=cap,final_acceptance_predicate='original native scalar <= original dual cap',
            no_prediction_or_output_bound_replaces_finite_acceptance=True)
        if parts[0]=='component_mse':
            _,component,scope,group=parts;order={'pose':0,'reconstruction':0,'velocity':1,'acceleration':2,'jerk':3}[component.split('_',1)[1]]
            support=rollout_support('cold_start',order);endpoints=support['endpoints'][support['masks'][scope]].tolist()
            ids=list(faces[group] if component.startswith('face_') else gestures[group])
            if scope=='full':
                n=len(endpoints);terms=[]
                for local in ('seam','interior'):
                    count=int(support['masks'][local].sum());f=Fraction(count,n)
                    terms.append(dict(metric=f'component_mse/{component}/{local}/{group}',weight_numerator=f.numerator,weight_denominator=f.denominator))
            else:
                terms=[dict(metric=key,weight_numerator=1,weight_denominator=1)];mse_basis.append(key)
            row=dict(common,kind='native_component_MSE',component=component,support=scope,group=group,
                committed_endpoints=endpoints,stencils=[list(range(t-order,t+1)) for t in endpoints],group_indices=ids,
                expression='mean squared SO3-log pose/body-temporal vector norm' if component.startswith('gesture_') else 'mean squared raw facial reconstruction/temporal component',
                exact_same_anchor_support_terms=terms)
            mse_rows.append(row)
        elif parts[0]=='amplitude_absolute_error':
            _,scope,span,kind,group=parts;start,stop=map(int,span.split(':'))
            section=anchor['full_unit_amplitude'] if scope=='full' else anchor['amplitude']
            pred=section['prediction'] if scope=='full' else section['prediction'][start//10]
            target=section['target'] if scope=='full' else section['target'][start//10]
            A,T=pred[kind][group],target[kind][group];sign=1 if A>T else (-1 if A<T else 0)
            need(abs(A-T)==old[key]['current_value'] and A>0,'Exact positive E346 amplitude branch')
            if kind=='face_temporal_std_coefficients' and group=='face':
                terms=[dict(energy_key=f'{kind}/{g}/{span}',weight_numerator=len(faces[g]),weight_denominator=51) for g in ('mouth_jaw','other_face')]
            else:
                label=f'{kind}/{group}/{span}';terms=[dict(energy_key=label,weight_numerator=1,weight_denominator=1)];energy_basis.append(label)
            with localcontext() as ctx:
                ctx.prec=60;lo=max(Decimal(0),Decimal.from_float(T)-Decimal.from_float(cap));hi=Decimal.from_float(T)+Decimal.from_float(cap)
            row=dict(common,kind='native_absolute_amplitude_error',group=group,amplitude_kind=kind,span=[start,stop],current_amplitude=A,target_amplitude=T,
                original_native_expression='abs(A(y)-A_GT)',raw_amplitude_expression='sqrt(mean squared ordered-pair SO3 distances)' if kind.startswith('gesture') else 'sqrt(mean raw facial temporal variance)',
                exact_real_lower_amplitude=str(lo),exact_real_upper_amplitude=str(hi),
                finite_gate_uses_direct_native_absolute_error_not_rounded_energy_interval=True,
                current_abs_sign=sign,current_native_chain_per_energy=sign/(2*A),exact_same_span_energy_terms=terms,
                native_absolute_error_nondifferentiable_at_equal_target=sign==0)
            amplitude_rows.append(row)
        elif parts[0]=='max_adjacent_angle_radians':
            _,scope,group=parts;support=rollout_support('cold_start',1);endpoints=support['endpoints'][support['masks'][scope]].tolist()
            row=dict(common,kind='native_maximum_adjacent_angle',scope=scope,group=group,committed_endpoints=endpoints,group_indices=list(gestures[group]),
                exact_real_predicate='every included transition geodesic angle <= cap',
                local_smooth_expression='sum(square(Log(R[t-1,j]^T R[t,j]))) <= cap^2',
                every_transition_required_not_only_current_argmax=True)
            peak_rows.append(row)
        else:
            _,group,extreme=parts;ids=list(faces[group]);T=float(physical['GT'][1][0,:,ids].min() if extreme=='min' else physical['GT'][1][0,:,ids].max())
            # Arithmetic bounds retain their origin; native Float64 abs-error remains authoritative.
            low=T-cap;high=T+cap
            row=dict(common,kind='native_absolute_face_extreme_error',group=group,extreme=extreme,target_extreme=T,
                raw_lower_bound=low,raw_upper_bound=high,group_indices=ids,
                exact_real_predicate='all cells >= target-cap AND some cell <= target+cap' if extreme=='min' else 'all cells <= target+cap AND some cell >= target-cap',
                existential_witness_not_selected_or_frozen=True)
            range_rows.append(row)
        native_rows.append(row)
    need(len(mse_basis)==64 and len(energy_basis)==49,'64 seam/interior MSE and49 nonaggregate amplitude energy primitives')
    # Bookkeeping identities are algebra, not new parameter derivatives.
    mse_checks=[];energy_checks=[]
    for label in points:
        for row in mse_rows:
            total=math.fsum(float(Fraction(t['weight_numerator'],t['weight_denominator']))*native[label][t['metric']] for t in row['exact_same_anchor_support_terms'])
            error=abs(total-native[label][row['metric']]);need(error<=max(1e-12,abs(total)*1e-12),'Exact support identity at both saved real points')
            mse_checks.append(dict(point=label,metric=row['metric'],absolute_error=error))
        for row in amplitude_rows:
            kind,group=row['amplitude_kind'],row['group'];start,stop=row['span'];m=metric_tree[label]
            part=m['full_unit_amplitude']['prediction'] if (start,stop)==(0,60) else m['amplitude']['prediction'][start//10]
            target=part[kind][group]**2
            if group=='face':
                recovered=math.fsum(len(faces[g])/51*part[kind][g]**2 for g in ('mouth_jaw','other_face'))
                error=abs(target-recovered);need(error<=max(1e-15,abs(target)*1e-12),'Disjoint face mean-square amplitude identity, not average native errors')
                energy_checks.append(dict(point=label,span=row['span'],absolute_error=error))
    peak_atoms=[]
    for t in range(1,60):
        for j in range(47):
            owners=[r for r in peak_rows if t in r['committed_endpoints'] and j in r['group_indices']]
            need(owners,'Every physical rotation transition covered')
            peak_atoms.append(dict(frame_from=t-1,frame_to=t,joint_index=j,joint_name=CANONICAL_SPINE_NECK_141_JOINTS[j],
                effective_native_angle_cap=min(r['original_native_cap'] for r in owners),native_parent_metrics=[r['metric'] for r in owners]))
    face_atoms=[]
    for t in range(60):
        for ch in range(51):
            owners=[r for r in range_rows if ch in r['group_indices']]
            lowers=[dict(native_parent=r['metric'],raw_bound=r['raw_lower_bound']) for r in owners if r['extreme']=='min']
            uppers=[dict(native_parent=r['metric'],raw_bound=r['raw_upper_bound']) for r in owners if r['extreme']=='max']
            if ch in faces['other_face']:lowers.append(dict(native_parent='existing1440_physical_lower_floor',raw_bound=floors['required_raw_floor']))
            face_atoms.append(dict(frame=t,channel_index=ch,channel_name=FACIAL_CHANNELS[ch],normalized_output_index=t*192+141+ch,
                raw_expression_mean=float(bank['face_mean'][ch]),raw_expression_scale=float(bank['face_std'][ch]),
                effective_raw_lower=max(r['raw_bound'] for r in lowers),effective_raw_upper=min(r['raw_bound'] for r in uppers),lower_lineage=lowers,upper_lineage=uppers))
    need(len(peak_atoms)==2773 and len(face_atoms)==3060 and all(r['effective_raw_lower']<=r['effective_raw_upper'] for r in face_atoms),'All2773 transitions and3060 two-sided raw face coordinates')
    existentials=[dict(metric=r['metric'],group=r['group'],indices=r['group_indices'],operator='some_cell_le' if r['extreme']=='min' else 'some_cell_ge',
        bound=r['raw_upper_bound'] if r['extreme']=='min' else r['raw_lower_bound']) for r in range_rows]
    existentials.append(dict(metric='existing_other_face_existential_upper',group='other_face',indices=list(faces['other_face']),operator='some_cell_le',bound=floors['required_minimum_upper']))
    # Replay structural guards on existing outputs, never on a new/perturbed point.
    replays=[];active_peaks=[];active_ranges=[]
    for label in points:
        budget();ang=torch.linalg.vector_norm(_temporal(*physical[label],1/15)[0][0],dim=-1)[0].numpy()*(1/15)
        rawface=physical[label][1][0].numpy();peak_bad=[];range_bad=[]
        for r in peak_rows:
            block=ang[np.array(r['committed_endpoints'])-1][:,r['group_indices']];value=float(block.max())
            need(value==native[label][r['metric']],'Exact actual geodesic peak parity')
            if value>r['original_native_cap']:peak_bad.append(r['metric'])
            if label=='anchor_E346':
                cells=np.argwhere(block==value);pairs=[dict(frame_to=r['committed_endpoints'][int(i)],joint_index=r['group_indices'][int(j)]) for i,j in cells]
                active_peaks.append(dict(metric=r['metric'],active_cells=pairs,unique_active=len(pairs)==1))
        for r in range_rows:
            part=rawface[:,r['group_indices']];value=float(part.min() if r['extreme']=='min' else part.max())
            passed=abs(value-r['target_extreme'])<=r['original_native_cap'];decomposed=bool(np.all(part>=r['raw_lower_bound']) and np.any(part<=r['raw_upper_bound'])) if r['extreme']=='min' else bool(np.all(part<=r['raw_upper_bound']) and np.any(part>=r['raw_lower_bound']))
            need(passed==(native[label][r['metric']]<=r['original_native_cap'])==decomposed,'Native AND/OR range parity on actual two snapshots')
            if not passed:range_bad.append(r['metric'])
            if label=='anchor_E346':
                cells=np.argwhere(part==value);pairs=[dict(frame=int(i),channel_index=r['group_indices'][int(j)]) for i,j in cells]
                active_ranges.append(dict(metric=r['metric'],active_cells=pairs,unique_active=len(pairs)==1,native_abs_branch_nonzero=value!=r['target_extreme']))
        atom_bad=[r for r in peak_atoms if ang[r['frame_to']-1,r['joint_index']]>r['effective_native_angle_cap']]
        low_bad=[r for r in face_atoms if rawface[r['frame'],r['channel_index']]<r['effective_raw_lower']]
        upper_bad=[r for r in face_atoms if rawface[r['frame'],r['channel_index']]>r['effective_raw_upper']]
        missing_witness=[r['metric'] for r in existentials if not (np.any(rawface[:,r['indices']]<=r['bound']) if r['operator']=='some_cell_le' else np.any(rawface[:,r['indices']]>=r['bound']))]
        replays.append(dict(point=label,failed_peak_native_metrics=peak_bad,failed_range_native_metrics=range_bad,
            violated_peak_atoms=atom_bad,violated_face_lower_atoms=low_bad,violated_face_upper_atoms=upper_bad,failed_existential_obligations=missing_witness,
            all173_values_exactly_reproduced=True))
    known_mse={k for k in basis_metrics if k.startswith('component_mse/')}
    need(len(known_mse)==19 and known_mse<=set(mse_basis),'Existing19 direct component maps are canonical same-anchor supports')
    missing_mse=sorted(set(mse_basis)-known_mse)
    known_energy='gesture_pairwise_rms_radians/right_fingers/0:10'
    need(known_energy in energy_basis and basis_metrics[0]=='amplitude_absolute_error/block/0:10/gesture_pairwise_rms_radians/right_fingers','One existing amplitude map is the corresponding physical energy covector')
    missing_energy=sorted(set(energy_basis)-{known_energy})
    peak_keys={(r['active_cells'][0]['frame_to'],r['active_cells'][0]['joint_index']) for r in active_peaks if r['unique_active']}
    range_keys={(r['active_cells'][0]['frame'],r['active_cells'][0]['channel_index']) for r in active_ranges if r['unique_active']}
    all_unique=all(r['unique_active'] for r in active_peaks+active_ranges) and all(r['native_abs_branch_nonzero'] for r in active_ranges)
    native_local_missing=len(missing_mse)+len(missing_energy)+len(peak_keys)+len(range_keys)
    N=156042224;bytes_per_map=N*8
    cost=dict(status='CPU_ALGEBRAIC_COST_DIMENSIONS_NOT_GPU_EXECUTION_BUDGET',parameter_coordinates=N,output_coordinates=11520,
        bytes_per_full_Float64_parameter_map=bytes_per_map,current_basis_directions=20,
        native_current_coverage=28,native_missing_current_derivatives=145,
        naive_native_VJPs=145,naive_native_full_exports_bytes=145*bytes_per_map,
        sufficient_local_native_basis=dict(MSE_seam_interior_total=64,MSE_direct_existing=19,MSE_direct_missing=45,
            amplitude_energy_total=49,amplitude_energy_existing=1,amplitude_energy_missing=48,
            native_peak_metrics=15,unique_current_peak_cells=len(peak_keys),native_range_metrics=6,unique_current_extreme_cells=len(range_keys),
            all_active_extrema_unique_and_abs_sign_nonzero=all_unique,conditional_additional_VJPs=native_local_missing,
            conditional_full_export_bytes=native_local_missing*bytes_per_map,
            caveat='Only current active native derivatives; not all2773 transition/6120 face inequalities, not a finite-step or branch-switch guarantee. Sufficient bookkeeping, no minimum-cost/rank claim.'),
        full_atomic_forward_response=dict(peak_energy_primitives=2773,raw_face_coordinate_primitives=3060,
            total_component_energy_peak_face_primitives=64+49+2773+3060,
            additional_primitive_reverse_VJPs=64+49+2773+3060-20,
            additional_full_map_exports_bytes=(64+49+2773+3060-20)*bytes_per_map),
        restricted20_direction_output_JVP_option=dict(complete_output_JVPs=20,output_response_Float64_bytes=20*11520*8,
            existing_parameter_direction_input_bytes=20*bytes_per_map,new_full_parameter_gradient_exports_required=0,
            nominal_field_calls_if_one_single_forward_AD_pass_per_direction=20*800,
            real_model_JVP_executor_implemented=False,real_complete_reference_JVP_support_verified=False,runtime_or_peak_memory_measured=False,
            existing_VJP_timings_are_not_JVP_estimates=True,all_existing28_adjoint_consistency_checks_required=True,
            response_only_in_current20_span_not_full_parameter_jacobian=True,full_output_parameter_jacobian_bytes=11520*bytes_per_map,
            new_GPU_execution_authorized=False),
        no_route_selected_no_batch_size_or_runtime_fixed=True,missing_MSE_primitive_metrics=missing_mse,missing_amplitude_energy_primitives=missing_energy)
    contract=dict(status='CPU_PROSPECTIVE_COMPLETE_OUTPUT_PROTECTION_EXPRESSIONS_NOT_SOLVED_OR_STARTABLE',anchor_hash=manifest['current_gradient_anchor_hash'],
        rejected_case_used_for_diagnosis_not_anchor_or_threshold_selection=True,native_guard_rows=native_rows,
        canonical42_direct_native_predicates=finite['actual_acceptance']['canonical42_native_predicates'],
        all173_native_caps_mandatory=True,all147_previously_passing_caps_preserved=True,
        existing_two_measured_passing_no_worsening_targets_retained=[dict(metric=k,local_prediction_upper=old[k]['current_value'],actual_scientific_cap=old[k]['original_cap']) for k in derivatives if old[k]['current_passed']],
        conjunctive_peak_transition_rows=peak_atoms,conjunctive_raw_face_coordinate_rows=face_atoms,
        raw_face_lower_and_upper_inequality_count=6120,original1440_other_face_floor_records=floors['all_lower_floor_records'],
        existential_range_obligations=existentials,existential_witnesses_not_automatically_selected=True,
        MSE_same_anchor_basis=mse_basis,amplitude_energy_same_anchor_basis=energy_basis,
        amplitude_native_errors_never_recovered_as_weighted_means=True,
        structural_real_arithmetic_equivalences_not_a_replacement_for_Float64_native_finite_gates=True,
        local_linear_constraints_have_no_certified_finite_remainder_or_safe_parameter_radius=True,
        no_new_margin_or_loss_weight_or_coefficients_selected=True,no_posthoc_fit_of_E376_residuals=True,
        missing_response_coefficients_are_unknown_never_zero_filled=True,
        final_admission_still_all173_canonical42_original1440_and_upper_and_independent_confirmation=True,
        new_GPU_authorized=False,new_parameter_point_authorized=False,new_solve_authorized=False,training_authorized=False)
    replay=dict(status='PASS_COMPLETE_OUTPUT_EXPRESSIONS_ON_TWO_SAVED_REAL_CASES',cases=replays,
        MSE_identity_checks=mse_checks,face_energy_identity_checks=energy_checks,
        peak_active_aliases_at_E346=active_peaks,range_active_aliases_at_E346=active_ranges,
        no_synthetic_callbacks_or_new_model_points=True,quality='LOCAL_REGRESSION_STOP')
    return contract,cost,replay
