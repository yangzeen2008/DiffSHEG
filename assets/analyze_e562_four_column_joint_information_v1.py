"""Reconstruct measured four-column obligations and design one CPU proof check.

Saved JSON only. No solver, parameter map, coefficients, step or new model call.
"""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from collections import Counter
import json, os, sys, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e

NS = 'logs/e562_four_column_joint_information_20261020'
PREV = 'logs/e561_shared_gradient_two_case_response_20261020'
SOURCE = 'assets/analyze_e562_four_column_joint_information_v1.py'
PROOF = 'logs/e553_three_column_necessary_obstruction_20261020/exact_necessary_conjunction_obstruction_v1.json'


def save(name, value):
    e.budget()
    raw = (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':'))+'\n').encode('utf8')
    e.require(len(raw) < 32 << 20, 'Bounded JSON artifact')
    with (ROOT/NS/name).open('xb') as f:
        f.write(raw); f.flush(); os.fsync(f.fileno())
    return e.binding(NS+'/'+name)


def branch_identity(row):
    return {k: v for k, v in row['branch'].items() if k != 'energy_slope'}


def determinant4(a):
    from itertools import permutations
    total=F(0)
    for p in permutations(range(4)):
        inversions=sum(p[i]>p[j] for i in range(4) for j in range(i+1,4))
        term=F(-1 if inversions%2 else 1)
        for i in range(4):term*=a[i][p[i]]
        total+=term
    return total


def sign_counts(rows):
    counts = Counter()
    for row in rows:
        s = F(row['constant_exact']); d = F(row['slack_derivatives_exact'][3])
        state = 'failed' if s < 0 else 'boundary' if s == 0 else 'positive_slack'
        trend = 'improves' if d > 0 else 'erodes' if d < 0 else 'unchanged'
        counts[state+'/'+trend] += 1
    return dict(counts)


def main():
    def audit(event, args):
        e.require(event not in ('subprocess.Popen', 'socket.__new__'), 'No child, solver or network')
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in
                      ('.bin', '.npz', '.npy', '.tar', '.pt', '.pth'), 'Saved JSON/source only')
    sys.addaudithook(audit)
    scope_path = PREV+'/next_CPU_four_column_information_or_stop_scope_v1.json'
    scope = e.read(scope_path)
    e.require(all(scope[k] == 0 for k in ('new_GPU_calls', 'new_AD_calls', 'new_coefficients',
        'new_parameter_directions', 'new_parameter_points', 'new_solver_calls', 'optimizer_updates')), 'CPU information scope')
    inputs = [e.binding(scope_path), e.binding(SOURCE), e.binding('assets/derive_e562_four_column_information_v1.py'),
        e.binding('assets/analyze_e552_three_column_joint_information_v1.py'), e.binding('assets/analyze_e535_saved_two_case_direction00_v1.py')] + scope['input_bindings']
    plan = e.read(PREV+'/execution_plan_v1.json')
    inputs += [plan['joint_contract_binding'], plan['response_numeric_binding'], e.binding(PROOF)]
    for b in inputs: e.check(b)
    outcome = e.read(PREV+'/actual_outcome_v1.json')
    registry = e.read(PREV+'/saved_four_column_two_case_response_registry_v1.json')
    contract = e.read(plan['joint_contract_binding']['path'])
    rules = e.read(plan['response_numeric_binding']['path']); proof = e.read(PROOF)
    e.require(registry['fixed_point_state_hash'] == contract['fixed_diagnostic_point_state_hash']
        and registry['status']=='COMPLETE_SAME_E521_TWO_CASE_FOUR_COLUMN_REGISTRY' and registry['old_columns_unchanged']
        and registry['no_old_anchor_slopes_transferred'], 'All actual same-E521 columns')
    e.require(len(registry['cases']) == len(contract['cases']) == 2, 'Two original cases')
    e.require(not outcome.get('errors'), 'No E561 execution errors')
    (ROOT/NS).mkdir(exist_ok=False)
    rows = []; aliases = []; groups = []; summaries = []; local_rows = []; floor_failures = []
    native_tables = []; labels = None

    def append(ci, kind, index, slack, slopes, **metadata):
        e.require(len(slopes) == 4, 'Exactly four measured columns')
        r = dict(row_id=f'case{ci}/{kind}/{index:05d}', case_index=ci, kind=kind,
                 constant_exact=str(slack), slack_derivatives_exact=list(map(str, slopes)), **metadata)
        rows.append(r); return r

    for ci, (case, entry) in enumerate(zip(contract['cases'], registry['cases'])):
        e.require(case['case_id'] == entry['case_id'] and case['scientific_tolerance'] == 0, 'Original case and zero tolerance')
        current_labels = [x['column'] for x in entry['columns']]
        if labels is None: labels = current_labels
        e.require(labels == current_labels and len(labels) == 4, 'Shared four coordinate identities')
        raw = []
        for col in entry['columns']:
            b = col['response_binding']; e.check(b); inputs.append(b); raw.append(e.read(b['path']))
        e.require(all(r['case_id'] == case['case_id'] and r['actual_case_decision'] == raw[0]['actual_case_decision'] for r in raw), 'Same original case decisions')
        native = [{r['metric']: r for r in x['native_rows']} for x in raw]
        caps = {r['metric']: r['cap'] for r in case['native173']}
        e.require(all(set(n) == set(caps) and len(n) == 173 for n in native), 'All native identities')
        before = len(rows); nt = {}; native_information = []
        for index, guard in enumerate(case['native173']):
            key = guard['metric']; rr = [n[key] for n in native]; branch = branch_identity(rr[0])
            e.require(not branch.get('at_abs_kink', False) and branch.get('unique_active', True), 'Observed smooth unique current branch')
            for r in rr:
                e.require(branch_identity(r) == branch and r['value'] == rr[0]['value'] and r['cap'] == guard['cap'], 'Same native values, own caps and active branches')
                e.require(r['minus_derivative'] == -r['plus_derivative'] and r['independent_minus'] == -r['independent_plus'], 'Observed branch antisymmetry')
                e.screened(r['plus_derivative'], r['independent_plus'], rules)
            slack = F(guard['cap'])-F(rr[0]['value'])
            e.require(all(r['passed'] == (slack >= 0) for r in rr), 'Exact native baseline decision')
            row = append(ci, 'native', index, slack, [-F(r['plus_derivative']) for r in rr], metric=key, current_branch=branch)
            nt[key] = row
            native_information.append(dict(metric=key, value=rr[0]['value'], cap=guard['cap'],
                exact_slack=str(slack), native_plus_derivatives=[r['plus_derivative'] for r in rr],
                independent_native_plus_derivatives=[r['independent_plus'] for r in rr]))
        native_tables.append(nt)
        for region in case['canonical42']:
            aliases.append(dict(case_index=ci, region=region['region'], metric=region['metric'], alias_of_row_id=nt[region['metric']]['row_id']))
        primitives = raw[0]['primitive_rows']; primitive_slopes = []
        e.require(all(len(x['primitive_rows']) == 5985 and len(x['physical_sides']) == 11970 for x in raw), 'All primitive and side counts')
        for i, physical in enumerate(case['physical_primitives']):
            if i % 128 == 0: e.budget()
            rr = [x['primitive_rows'][i] for x in raw]; p = rr[0]; slope = []
            for r in rr:
                e.require(r['index'] == physical['index'] == i and r['key'] == physical['key'] and r['value'] == p['value'], 'Same physical identities and values')
                e.require(r['minus_derivative'] == -r['plus_derivative'], 'Primitive antisymmetry')
                e.screened(r['plus_derivative'], r['independent_plus'], rules); slope.append(F(r['plus_derivative']))
            primitive_slopes.append(slope)
            for offset, sign, slack in ((0, -1, F(Decimal(physical['upper_exact']))-F(p['value'])),
                                        (1, 1, F(p['value'])-F(Decimal(physical['lower_exact'])))):
                side = 2*i+offset
                for x, d in zip(raw, slope):
                    s = x['physical_sides'][side]
                    e.require(s['original_side_index'] == side and s['key'] == p['key'] and F(s['current_exact_slack']) == slack
                        and s['failed'] == (slack < 0) and F(s['plus_slack_derivative']) == sign*d
                        and F(s['minus_slack_derivative']) == -sign*d, 'Every exact physical side and response')
                append(ci, 'physical', side, slack, [sign*d for d in slope], primitive_index=i, primitive_key=p['key'], original_side_index=side)
        for index, link in enumerate(case['floor1440']):
            i = link['primitive_index']; slack = F(primitives[i]['value'])-F(link['original_floor']['required_raw_floor'])
            r = append(ci, 'floor', index, slack, primitive_slopes[i], primitive_index=i, original_floor=link['original_floor'])
            if slack < 0: floor_failures.append(r)
        for index, local in enumerate(case['local_caps']):
            key = local['metric']; value = native[0][key]['value']
            e.require(local['actual_scientific_cap'] == caps[key], 'Own scientific and stricter local caps separated')
            r = append(ci, 'stricter_local', index, F(local['local_prediction_upper'])-F(value),
                       list(map(F, nt[key]['slack_derivatives_exact'])), metric=key, original_local_cap=local['local_prediction_upper'])
            local_rows.append(r)
        position = 0; case_or = []
        e.require(all(len(x['OR_alternatives']) == 13680 and len(x['OR_groups']) == 7 for x in raw), 'All original OR entries')
        for gi, group in enumerate(case['OR7']):
            alternatives = []; le = group['operator'] == 'some_cell_le'
            e.require(group['operator'] in ('some_cell_le', 'some_cell_ge'), 'Original OR sense')
            bound = F(Decimal(group['bound_exact'])); sign = -1 if le else 1
            for i in group['candidate_primitive_indices']:
                slack = bound-F(primitives[i]['value']) if le else F(primitives[i]['value'])-bound
                slopes = [sign*d for d in primitive_slopes[i]]
                for x, d in zip(raw, slopes):
                    a = x['OR_alternatives'][position]
                    e.require(a['metric'] == group['metric'] and a['primitive_index'] == i and F(a['exact_slack']) == slack
                        and a['satisfied'] == (slack >= 0) and F(a['plus_slack_derivative']) == d
                        and F(a['minus_slack_derivative']) == -d, 'Every OR alternative exact margin and signed column')
                position += 1
                alternatives.append(dict(primitive_index=i, constant_exact=str(slack), slack_derivatives_exact=list(map(str, slopes))))
            satisfying = sum(F(a['constant_exact']) >= 0 for a in alternatives)
            for x in raw:
                g = x['OR_groups'][gi]
                e.require(g['metric'] == group['metric'] and g['candidate_count'] == len(alternatives)
                    and g['satisfying_count'] == satisfying and g['passed'] == (satisfying > 0) and not g['witness_selected'], 'Original whole OR decision')
            groups.append(dict(group_id=f'case{ci}/OR/{gi}', case_index=ci, metric=group['metric'],
                original_operator=group['operator'], alternatives=alternatives, witness_selected=False))
            case_or.append(dict(metric=group['metric'], alternatives=len(alternatives), current_satisfying_count=satisfying,
                all_alternative_new_column_sign_counts=sign_counts(alternatives), witness_selected=False))
        e.require(position == 13680, 'No OR support removed')
        current = rows[before:]; by_kind = {kind: [r for r in current if r['kind'] == kind] for kind in ('native', 'physical', 'floor', 'stricter_local')}
        negative = dict(Counter(r['kind'] for r in current if F(r['constant_exact']) < 0))
        e.require(negative == ({'native': 98, 'physical': 100, 'floor': 1} if ci else {}), 'Original exact failures unchanged')
        failed_unrepaired = [r['row_id'] for r in current if F(r['constant_exact']) < 0 and F(r['slack_derivatives_exact'][3]) <= 0]
        boundary_eroded = [r['row_id'] for r in current if F(r['constant_exact']) == 0 and F(r['slack_derivatives_exact'][3]) < 0]
        summaries.append(dict(case_id=case['case_id'], conjunction_rows=len(current), per_kind=dict(Counter(r['kind'] for r in current)),
            negative_constants_by_kind=negative, new_column_slack_signs_by_kind={k: sign_counts(v) for k, v in by_kind.items()},
            new_positive_ray_cannot_repair_rows=failed_unrepaired, new_positive_ray_boundary_eroded_rows=boundary_eroded,
            all_OR_groups=case_or, observed_smooth_unique_native_branches=173, baseline_native_passed=raw[0]['actual_case_decision']['passed_native173']))
        save(('Scott' if ci == 0 else 'Wayne')+'_four_column_native_information_v1.json',
             dict(case_id=case['case_id'], columns=labels, source_response_bindings=[x['response_binding'] for x in entry['columns']], native_rows=native_information))
        del raw, native

    e.require(len(rows) == 27168 and len(aliases) == 84 and len(groups) == 14
        and sum(len(g['alternatives']) for g in groups) == 27360 and len(local_rows) == 2 and len(floor_failures) == 1, 'Full original obligations')
    e.require(len({r['row_id'] for r in rows}) == len(rows), 'Unique original AND identities')
    lookup = {r['row_id']: r for r in rows}; support = [lookup[k] for k in proof['row_ids']]
    for old, new in zip(proof['support_rows'], support):
        e.require(old['constant_exact'] == new['constant_exact'] and old['slack_derivatives_exact'] == new['slack_derivatives_exact'][:3]
            and old['metric'] == new['metric'], 'Original exact obstruction support preserved')
    weights = list(map(F, proof['proof_weights_exact']))
    residuals = [sum(w*F(r['slack_derivatives_exact'][j]) for w, r in zip(weights, support)) for j in range(4)]
    constant = sum(w*F(r['constant_exact']) for w, r in zip(weights, support))
    e.require(residuals[:3] == [F(0), F(0), F(0)] and residuals[3] > 0 and str(constant) == proof['weighted_constant_exact'], 'Old proof no longer annihilates new column')
    det = determinant4([list(map(F, r['slack_derivatives_exact'])) for r in support])
    e.require(det != 0, 'Actual four saved native rows witness four response columns')
    measured=e.read(PREV+'/actual_shared_direction_response_information_v1.json')
    e.require(F(measured['old_exact_weights_new_column_projection_exact'])==residuals[3]
        and all(F(r['slack_derivatives_exact'][3])>0 for r in support),'All four original support metrics decrease in the new saved column')
    bank = save('exact_four_column_full_first_order_contract_v1.json', dict(schema='E562_TWO_CASE_THREE_MEASURED_COLUMN_LOCAL_MODEL_V1',
        fixed_point_state_hash=registry['fixed_point_state_hash'], columns=labels,
        coordinate_meaning='Abstract measured-direction coordinates only; no values fitted or selected.',
        row_convention='constant + sum_j(slack_derivative_j * abstract_coordinate_j) >= 0',
        conjunction_rows=rows, canonical_aliases=aliases, OR_groups=groups,
        full_formula='AND(all conjunction rows) AND AND_over_groups(OR(all original alternatives))',
        scientific_tolerance=0, no_OR_witness_selected=True, current_native_branches_only=True,
        finite_step_branch_stability_unknown=True, true_network_derivative_error_not_certified=True,
        obligations_overlap_and_are_not_independent_samples=True))
    review = save('four_column_joint_information_review_v1.json', dict(status='COMPLETE_E562_SAVED_FOUR_COLUMN_INFORMATION',
        exact_contract_binding=bank, case_summaries=summaries, all_stricter_local_rows=local_rows, original_failed_floor_rows=floor_failures,
        all_four_original_support_native_slopes_negative=True,
        original_own_and_combined_adjoints=measured['own_case_adjoints']+[measured['combined_adjoint']],
        old_exact_proof_projection=dict(original_proof_binding=e.binding(PROOF), support_rows=support,
            exact_weights=proof['proof_weights_exact'], exact_residuals=list(map(str, residuals)),
            new_column_projection_float=float(residuals[3]), exact_weighted_constant=str(constant),
            saved_four_row_determinant_exact=str(det), saved_four_row_determinant_float=float(det),
            exact_saved_response_rank_four=True, old_three_column_obstruction_still_valid=True,
            old_proof_does_not_prove_four_column_obstruction=True, does_not_prove_joint_feasibility=True),
        joint_feasibility='NOT_SOLVED', parameter_coefficients_selected=False, finite_quality_unchanged=True,
        true_network_derivative_error_not_certified=True, new_GPU_calls=0, new_AD_calls=0, new_solver_calls=0,
        new_parameter_directions=0, new_parameter_points=0, new_coefficients=0, optimizer_updates=0))
    protocol = save('next_one_CPU_four_column_obstruction_design_v1.json', dict(status='DESIGNED_NOT_EXECUTED',
        exact_contract_binding=bank, review_binding=review,
        purpose='Test whether all27168 necessary AND rows already contradict each other in exactly the four measured columns.',
        maximum_solver_calls=1, solver_seconds=20, owner_seconds=120, worker_RSS_bytes=2 << 30,
        discovery_variables='Nonnegative proof multipliers only, never correction coordinates.',
        discovery_equalities='Four weighted saved derivative columns zero and sum multipliers one.',
        discovery_objective='Minimize weighted current slack using positive numerical row/column scaling only.',
        exact_admission='At most5 proposed support rows; solve exact original unscaled multiplier equations. Require nonnegative weights summing exactly to1, all4 residuals exactly0 and negative constant. Reject nonunique/inconsistent support.',
        OR_handling='All14 groups/all27360 alternatives retained. An exact AND contradiction excludes all OR extensions in this saved local model; otherwise UNDECIDED.',
        numerical_failure='No negative exact certificate, excessive support, budget or worker error => UNDECIDED; no retry/fallback and never claim feasibility.',
        execution_preparation='Bind actual isolated owned CPU worker, original STOP/deadline/Job/handle cleanup and installed solver/version before one solver call.',
        no_parameter_coefficient_fitting=True, no_step_selection=True, no_new_model_calls=True,
        scientific_tolerance=0, network_error_or_finite_step_or_full_parameter_claim=False,
        new_solver_calls=0, automatic_retries=0))
    save('next_CPU_four_column_proof_execution_scope_v1.json', dict(status='CPU_ONLY_PREPARE_AND_IF_PREFLIGHT_PASSES_EXECUTE_ONE_PROOF_CHECK',
        input_bindings=[bank, review, protocol]+inputs,
        scope='Prepare and verify an isolated owned CPU worker and exact up-to5-row multiplier validator for this frozen full four-column contract. If preflight passes, execute exactly one bounded necessary-conjunction proof discovery and independent exact readback. No correction coefficient fitting, parameter direction/point, step radius, GPU/AD, training, other case, retry or fallback. Preserve all OR support; only exact saved-model obstruction or UNDECIDED.',
        maximum_solver_calls=1, new_GPU_calls=0, new_parameter_points=0, new_parameter_directions=0, new_coefficients=0, optimizer_updates=0))
    for b in inputs: e.check(b)
    save('CPU_completion_v1.json', dict(status='COMPLETE_E562_FOUR_COLUMN_JOINT_INFORMATION_AND_DESIGN', input_bindings=inputs,
        review_binding=review, contract_binding=bank, protocol_binding=protocol, CPU_seconds=time.monotonic()-e.BEGAN,
        CPU_peak_RSS_bytes=e.PEAK, framework_imported=False, parameter_material_read=False,
        new_GPU_calls=0, new_AD_calls=0, new_solver_calls=0, new_parameter_directions=0,
        new_parameter_points=0, new_coefficients=0, optimizer_updates=0))
    print(json.dumps(dict(status='COMPLETE_E562_CPU_ANALYSIS', AND_rows=len(rows), OR_alternatives=27360,
        saved_response_rank=4, new_column_old_proof_projection=float(residuals[3]), CPU_seconds=time.monotonic()-e.BEGAN)))


if __name__ == '__main__': main()
