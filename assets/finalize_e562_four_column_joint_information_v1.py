"""Independent full saved-row readback and operational publication of E562."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from itertools import permutations
from collections import Counter
import json, subprocess, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import analyze_e562_four_column_joint_information_v1 as a
e = a.e; NS = a.NS
SOURCE = 'assets/finalize_e562_four_column_joint_information_v1.py'
DOCS = ['PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md',
        'paper-workbench/experiments.md', 'paper-workbench/DASHBOARD.md']


def det(matrix):
    total = F(0)
    for p in permutations(range(4)):
        inversions = sum(p[i] > p[j] for i in range(4) for j in range(i+1, 4))
        value = F(-1 if inversions % 2 else 1)
        for i in range(4): value *= matrix[i][p[i]]
        total += value
    return total


def main():
    complete = e.read(NS+'/CPU_completion_v1.json')
    for b in complete['input_bindings']+[complete['contract_binding'], complete['review_binding'], complete['protocol_binding']]: e.check(b)
    e.require(complete['CPU_seconds'] < 90 and complete['CPU_peak_RSS_bytes'] < 2 << 30
        and not complete['framework_imported'] and not complete['parameter_material_read'], 'Actual bounded JSON-only analysis')
    for key in ('new_GPU_calls', 'new_AD_calls', 'new_solver_calls', 'new_parameter_directions',
                'new_parameter_points', 'new_coefficients', 'optimizer_updates'):
        e.require(complete[key] == 0, 'Actual zero new execution '+key)
    prior = e.read(a.PREV+'/post_delivery_check_v1.json')
    for b in prior['bindings']:
        if b['path'].startswith(a.PREV+'/') and Path(b['path']).suffix=='.json': e.check(b)
    registry = e.read(a.PREV+'/saved_four_column_two_case_response_registry_v1.json')
    plan = e.read(a.PREV+'/execution_plan_v1.json'); contract = e.read(plan['joint_contract_binding']['path'])
    bank = e.read(complete['contract_binding']['path']); review = e.read(complete['review_binding']['path'])
    proof = e.read(a.PROOF); e.check(proof['contract_binding'])
    old = e.read(proof['contract_binding']['path'])
    e.require(len(bank['conjunction_rows']) == len(old['conjunction_rows']) == 27168
        and bank['fixed_point_state_hash'] == old['fixed_point_state_hash'] == registry['fixed_point_state_hash'], 'Same exact original anchor and row count')
    for r, previous in zip(bank['conjunction_rows'], old['conjunction_rows']):
        e.require(r['row_id'] == previous['row_id'] and r['constant_exact'] == previous['constant_exact']
            and r['slack_derivatives_exact'][:3] == previous['slack_derivatives_exact'], 'Every old AND row and column unchanged')
    e.require(bank['canonical_aliases'] == old['canonical_aliases'], 'All84 canonical aliases unchanged')
    rows = {r['row_id']: r for r in bank['conjunction_rows']}; matrices = {}; counts = []
    for ci, (case, entry, recorded) in enumerate(zip(contract['cases'], registry['cases'], review['case_summaries'])):
        raw = []
        for c in entry['columns']:
            e.check(c['response_binding']); raw.append(e.read(c['response_binding']['path']))
        native = [{r['metric']: r for r in x['native_rows']} for x in raw]
        e.require(all(x['case_id'] == case['case_id'] for x in raw), 'Actual per-case identity')
        for r in bank['conjunction_rows']:
            if r['case_index'] != ci: continue
            expected = []
            for column, n in zip(raw, native):
                kind = r['kind']
                if kind in ('native', 'stricter_local'):
                    value = n[r['metric']]['value']; slope = -F(n[r['metric']]['plus_derivative'])
                    cap = n[r['metric']]['cap'] if kind == 'native' else r['original_local_cap']
                    constant = F(cap)-F(value)
                else:
                    i = r['primitive_index']; p = column['primitive_rows'][i]; value = F(p['value'])
                    slope = F(p['plus_derivative'])
                    if kind == 'floor': constant = value-F(r['original_floor']['required_raw_floor'])
                    else:
                        upper = r['original_side_index'] % 2 == 0; physical = case['physical_primitives'][i]
                        constant = F(Decimal(physical['upper_exact']))-value if upper else value-F(Decimal(physical['lower_exact']))
                        if upper: slope = -slope
                e.require(F(r['constant_exact']) == constant, 'Independent current margin')
                expected.append(str(slope))
            e.require(r['slack_derivatives_exact'] == expected, 'Every actual three-column row derivative')
        groups = [g for g in bank['OR_groups'] if g['case_index'] == ci]
        previous_groups = [g for g in old['OR_groups'] if g['case_index'] == ci]
        for g, previous, original in zip(groups, previous_groups, case['OR7']):
            e.require(g['group_id'] == previous['group_id'] and g['metric'] == previous['metric'] == original['metric']
                and g['original_operator'] == original['operator'] and not g['witness_selected'], 'Every original OR group')
            e.require([r['primitive_index'] for r in g['alternatives']] == original['candidate_primitive_indices'], 'All OR candidates in original order')
            sign = -1 if original['operator'] == 'some_cell_le' else 1; bound = F(Decimal(original['bound_exact']))
            for r, prev in zip(g['alternatives'], previous['alternatives']):
                e.require(r['constant_exact'] == prev['constant_exact'] and r['slack_derivatives_exact'][:3] == prev['slack_derivatives_exact'], 'Every old OR row and columns unchanged')
                for j, column in enumerate(raw):
                    p = column['primitive_rows'][r['primitive_index']]
                    constant = bound-F(p['value']) if sign < 0 else F(p['value'])-bound
                    e.require(F(r['constant_exact']) == constant and F(r['slack_derivatives_exact'][j]) == sign*F(p['plus_derivative']), 'Every original OR margin and measured column')
        case_rows = [r for r in rows.values() if r['case_index'] == ci]
        for kind, signs in recorded['new_column_slack_signs_by_kind'].items():
            recalculated = Counter()
            for r in case_rows:
                if r['kind'] != kind: continue
                s, d = F(r['constant_exact']), F(r['slack_derivatives_exact'][3])
                recalculated[('failed' if s < 0 else 'boundary' if s == 0 else 'positive_slack')+'/'+
                             ('improves' if d > 0 else 'erodes' if d < 0 else 'unchanged')] += 1
            e.require(dict(recalculated) == signs, 'Independent reported trend counts')
        e.require(len(groups) == 7 and sum(len(g['alternatives']) for g in groups) == 13680, 'Complete OR support')
        counts.append(dict(case_id=case['case_id'], AND_rows=len(case_rows), native_passed=raw[0]['actual_case_decision']['passed_native173'],
            all_current_OR_groups_passed=all(any(F(r['constant_exact']) >= 0 for r in g['alternatives']) for g in groups)))
        for r in proof['support_rows']:
            if r['case_index']==ci:matrices[r['row_id']]=[-F(n[r['metric']]['independent_plus']) for n in native]
        del raw, native
    projection = review['old_exact_proof_projection']; support = [rows[k] for k in proof['row_ids']]
    weights = list(map(F, proof['proof_weights_exact']))
    residual = [sum(w*F(r['slack_derivatives_exact'][j]) for w, r in zip(weights, support)) for j in range(4)]
    actual_det = det([list(map(F, r['slack_derivatives_exact'])) for r in support]); independent_det = det([matrices[k] for k in proof['row_ids']])
    e.require(list(map(str, residual)) == projection['exact_residuals'] and residual[:3] == [F(0), F(0), F(0)]
        and residual[3] > 0 and str(actual_det) == projection['saved_four_row_determinant_exact']
        and actual_det != 0 and independent_det != 0, 'Independent exact proof projection and response rank4')
    e.require(counts[0]['native_passed'] == 173 and counts[1]['native_passed'] == 75
        and all(c['all_current_OR_groups_passed'] for c in counts), 'Original quality and OR decisions')
    next_scope = e.read(NS+'/next_CPU_four_column_proof_execution_scope_v1.json')
    e.require(next_scope['maximum_solver_calls'] == 1 and next_scope['new_coefficients'] == 0, 'One proof-only next scope')
    independent = a.save('independent_full_four_column_readback_v1.json', dict(status='PASS_E562_FULL_ORIGINAL_FOUR_COLUMN_READBACK',
        contract_binding=complete['contract_binding'], case_counts=counts, AND_rows=27168, canonical_aliases=84,
        OR_groups=14, OR_alternatives=27360, old_three_column_AND_and_OR_rows_exactly_preserved=True,
        every_actual_four_column_derivative_read_back=True, old_proof_column_residuals_exact=list(map(str, residual)),
        saved_four_row_determinant_exact=str(actual_det), independent_formula_four_row_determinant_exact=str(independent_det),
        joint_feasibility='NOT_SOLVED', true_network_error_not_bounded=True))

    from assets.publish_e562_four_column_information_v1 import publish
    publish(a,complete,review,bank,independent,actual_det,independent_det)


if __name__=='__main__':main()
