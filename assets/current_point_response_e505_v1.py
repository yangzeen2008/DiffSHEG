"""Saved-output current-point expressions; no model or execution on import."""
import copy
import math
from decimal import Decimal
from fractions import Fraction


def support_masks(np, contract, require):
    result = {i: {} for i in range(4)}
    for row in contract['native_guard_rows']:
        if row['kind'] != 'native_component_MSE':
            continue
        component, region = row['component'], row['support']
        order = {'pose': 0, 'reconstruction': 0, 'velocity': 1, 'acceleration': 2, 'jerk': 3}[component.split('_', 1)[1]]
        mask = np.zeros(60-order, dtype=np.bool_)
        mask[np.asarray(row['committed_endpoints'])-order] = True
        if region in result[order]:
            require(np.array_equal(result[order][region], mask), 'All original support endpoints consistent')
        result[order][region] = mask
    require(all(set(v) == {'full', 'interior', 'seam'} for v in result.values()), 'All original temporal support masks')
    return result


def context_from_energies(contract, energies, require):
    """Only refresh local amplitude and abs sign; original caps/targets unchanged."""
    context = copy.deepcopy(contract)
    for row in context['native_guard_rows']:
        if row['kind'] == 'native_absolute_amplitude_error':
            key = f'{row["amplitude_kind"]}/{row["group"]}/{row["span"][0]}:{row["span"][1]}'
            energy = energies[key]
            require(math.isfinite(energy) and energy > 0, 'Current positive amplitude branch; zero norm needs separate review')
            row['current_amplitude'] = math.sqrt(energy)
            difference = row['current_amplitude']-row['target_amplitude']
            row['current_abs_sign'] = 1 if difference > 0 else -1 if difference < 0 else 0
    for old, new in zip(contract['native_guard_rows'], context['native_guard_rows']):
        require({k: v for k, v in old.items() if k not in ('current_amplitude', 'current_abs_sign')}
                == {k: v for k, v in new.items() if k not in ('current_amplitude', 'current_abs_sign')},
                'Only local branch fields refreshed, never original acceptance bounds')
    return context


def current_slopes(np, core, contract, require):
    from assets.saved_direction_protection_e383_v2 import slopes
    energies = {}
    for row in contract['native_guard_rows']:
        if row['kind'] != 'native_absolute_amplitude_error':
            continue
        start, stop = row['span']; kind = row['amplitude_kind']; group = row['group']
        if kind.startswith('gesture'):
            ids = next(r['group_indices'] for r in contract['native_guard_rows']
                       if r['metric'] == f'component_mse/gesture_pose/full/{group}')
            w = core['pairs'][f'{start}:{stop}'][0][..., ids, :]
            energy = float(np.square(w).sum(-1).mean())
        else:
            ids = next(r['group_indices'] for r in contract['native_guard_rows']
                       if r['metric'] == f'component_mse/face_reconstruction/full/{group}')
            face = core['face'][0][start:stop, ids]
            energy = float(np.square(face-face.mean(axis=0, keepdims=True)).mean())
        energies[f'{kind}/{group}/{start}:{stop}'] = energy
    context = context_from_energies(contract, energies, require)
    result = slopes(np, core, context, support_masks(np, contract, require), require)
    return result, context


def primitive_column(np, expressions, model, require):
    values = []; derivatives = []
    for row in model['primitive_rows']:
        line = row['lineage']; family = row['family']
        if family == 'MSE':
            value = expressions['values'][row['key']]; derivative = expressions['slopes'][row['key']][0]
        elif family == 'amplitude_energy':
            entry = expressions['energy_primitives'][row['key']]; value = entry['value']; derivative = entry['slope']
        elif family == 'transition_energy':
            i, j = line['frame_to']-1, line['joint_index']
            value = float(expressions['transition_energy'][i, j]); derivative = float(expressions['transition_energy_slope'][i, j])
        else:
            require(family == 'raw_face', 'Only original primitive families')
            i, j = line['frame'], line['channel_index']
            value = float(expressions['raw_face'][i, j]); derivative = float(expressions['raw_face_slope'][i, j])
        require(math.isfinite(value) and math.isfinite(derivative), 'Every current saved primitive/derivative finite')
        values.append(value); derivatives.append(derivative)
    require(len(values) == len(derivatives) == 5985, 'Complete current primitive column')
    return values, derivatives


def review(np, torch, captured, bank, model, rules, saved_details, old_native, old_primitive,
           budget, require):
    """One CPU output-geometry AD plus independent analytic SO3, no parameter AD."""
    from scipy.spatial.transform import Rotation
    from assets.saved_direction_protection_e383_v2 import torch_geometry, scipy_geometry, compare_geometry
    from assets.experimental_rollout_pair_quality_v1 import profile
    from utils.rollout_objectives import compute_rollout_objectives
    y = captured['primal_committed']; tangent = captured['tangent_committed']
    truth = bank['gt_normalized'][0, :60][None].astype(np.float64)
    stats = dict(mean_axis_angle=bank['aa_mean'], std_axis_angle=bank['aa_std'],
                 face_mean=bank['face_mean'], face_std=bank['face_std'])
    with torch.no_grad():
        native = profile(compute_rollout_objectives(torch.from_numpy(y), torch.from_numpy(truth),
                         unit_kind='cold_start', dt=1/15, amplitude_block_frames=10, **stats)['metrics'])
    require(native == saved_details['native']['profiles']['fixed_candidate'], 'Exact same actual E470173 native values')
    contract = dict(native_guard_rows=model['native173_original_direct_guards'])
    first = torch_geometry(np, torch, y, tangent, truth, bank, budget, require)
    second = scipy_geometry(np, Rotation, y, tangent, truth, bank, budget, require)
    geometry = compare_geometry(np, first, second, rules, budget, require)
    one, context = current_slopes(np, first, contract, require)
    two, unused = current_slopes(np, second, contract, require)
    near = lambda x, v, a, r: math.isfinite(x) and abs(x-v) <= rules[a]+rules[r]*abs(v)
    native_rows = []
    for i, guard in enumerate(model['native173_original_direct_guards']):
        budget(); key = guard['metric']; value = native[key]
        dp, dm = one['slopes'][key]; ip, im = two['slopes'][key]
        require(near(one['values'][key], value, 'value_abs', 'value_rel'), 'Current physical expression reproduces native value')
        require(near(dp, ip, 'slope_abs', 'slope_rel') and near(dm, im, 'slope_abs', 'slope_rel'), 'Both current orientations independently agree')
        old = float(old_native[i, 16])
        native_rows.append(dict(metric=key, original_cap=guard['original_native_cap'], E346_value=guard['E346_value'],
                                current_E470_value=value, current_passed=value <= guard['original_native_cap'],
                                plus_derivative=dp, minus_derivative=dm, independent_plus=ip, independent_minus=im,
                                old_E346_plus=old, current_minus_old=dp-old, branch=one['branches'][key],
                                old_adjoint_not_used_as_current_expectation=True))
    values, derivatives = primitive_column(np, one, model, require)
    iv, iderivatives = primitive_column(np, two, model, require)
    primitive_rows = []; sides = []; failed = []; F = Fraction
    for i, (row, saved) in enumerate(zip(model['primitive_rows'], saved_details['all5985_actual_values'])):
        if i % 128 == 0: budget()
        require(row['key'] == saved['key'] and saved['index'] == i, 'Same fixed current primitive identities')
        require(near(values[i], saved['value'], 'value_abs', 'value_rel')
                and near(values[i], iv[i], 'value_abs', 'value_rel')
                and near(derivatives[i], iderivatives[i], 'slope_abs', 'slope_rel'), 'All current primitive values/slopes independently checked')
        d = derivatives[i]; value = saved['value']
        primitive_rows.append(dict(index=i, key=row['key'], value=value, formula_value=values[i],
                                   plus_derivative=d, minus_derivative=-d, independent_plus=iderivatives[i],
                                   old_E346_plus=float(old_primitive[i, 16]), current_minus_old=d-float(old_primitive[i, 16])))
        for side, sign, bound in ((2*i, 1, row['upper_exact']), (2*i+1, -1, row['lower_exact'])):
            slack = sign*(F(Decimal(bound))-F(value))
            sides.append(dict(original_side_index=side, key=row['key'], current_exact_slack=str(slack),
                              failed=slack < 0, plus_slack_derivative=-sign*d, minus_slack_derivative=sign*d))
            if slack < 0: failed.append(dict(original_side_index=side, key=row['key'], excess=float(-slack)))
    require(failed == saved_details['physical']['failed_physical_sides'], 'Original11970 physical decisions unchanged by derivative acquisition')
    groups = []; alternatives = []
    for group in model['existential_obligations']:
        bound = F(Decimal(group['bound_exact'])); le = group['operator'] == 'some_cell_le'; satisfied = 0
        for i in group['candidate_primitive_indices']:
            value = F(saved_details['all5985_actual_values'][i]['value']); slack = bound-value if le else value-bound
            satisfied += slack >= 0; d = derivatives[i]
            alternatives.append(dict(metric=group['metric'], primitive_index=i, exact_slack=str(slack),
                                     satisfied=slack >= 0, plus_slack_derivative=-d if le else d,
                                     minus_slack_derivative=d if le else -d))
        groups.append(dict(metric=group['metric'], operator=group['operator'], candidate_count=len(group['candidate_primitive_indices']),
                           satisfying_count=int(satisfied), passed=satisfied > 0, witness_selected=False))
    require(groups == saved_details['physical']['OR_groups'] and len(alternatives) == 13680, 'All original existential alternatives/decisions retained')
    require(len(native_rows) == 173 and len(sides) == 11970 and sum(r['current_passed'] for r in native_rows) == 163,
            'Complete unchanged current point, one new direction response only')
    return dict(status='COMPLETE_SAME_E470_POINT_CURRENT_DIRECTION16_CPU_RESPONSE_REVIEW',
                native_rows=native_rows, primitive_rows=primitive_rows, physical_sides=sides,
                OR_groups=groups, OR_alternatives=alternatives, geometry_checks=geometry,
                current_branch_context=context, one_column_not_full_parameter_gradients=True,
                same_point_quality='163/173_UNCHANGED_REJECTED', scientific_tolerance=0,
                parameter_AD_calls=0, CPU_output_geometry_dual_levels=1, optimizer_updates=0)
