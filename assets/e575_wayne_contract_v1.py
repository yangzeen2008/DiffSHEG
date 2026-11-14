"""Unchanged original case-1 selection; no threshold, fit, or new derivative."""
from copy import deepcopy

CASE_ID = '1_wayne_0_89_89/144123/cold_start_first60'


def select_wayne(full, binding):
    selected = deepcopy(full)
    selected['schema'] = 'E575_WAYNE_ONLY_FIVE_COLUMN_NECESSARY_RELAXATION_V1'
    positions = [i for i, r in enumerate(full['conjunction_rows']) if r['case_index'] == 1]
    for key in ('conjunction_rows', 'canonical_aliases', 'OR_groups'):
        selected[key] = [deepcopy(r) for r in full[key] if r['case_index'] == 1]
    selected['selection_lineage'] = dict(full_joint_contract_binding=binding,
        original_case_index=1, expected_case_id=CASE_ID, original_conjunction_positions=positions,
        original_OR_group_positions=[i for i, r in enumerate(full['OR_groups']) if r['case_index'] == 1],
        original_alias_positions=[i for i, r in enumerate(full['canonical_aliases']) if r['case_index'] == 1],
        original_row_ids_not_renumbered=True, original_values_not_changed=True,
        Scott_rows_not_in_Wayne_problem=True,
        question='Necessary relaxation with arbitrary Wayne-only coordinates, not a deployable policy or shared two-case solve.')
    verify_selection(selected, full, binding)
    return selected


def verify_selection(selected, full, binding):
    assert len(full['conjunction_rows']) == 27168 and len(full['canonical_aliases']) == 84
    assert len(full['OR_groups']) == 14 and sum(len(g['alternatives']) for g in full['OR_groups']) == 27360
    assert selected['selection_lineage']['full_joint_contract_binding'] == binding
    assert selected['selection_lineage']['expected_case_id'] == CASE_ID
    for key, count in (('conjunction_rows', 13583), ('canonical_aliases', 42), ('OR_groups', 7)):
        assert len(selected[key]) == count
        assert selected[key] == [r for r in full[key] if r['case_index'] == 1]
    assert sum(len(g['alternatives']) for g in selected['OR_groups']) == 13680
    assert selected['selection_lineage']['original_conjunction_positions'] == [
        i for i, r in enumerate(full['conjunction_rows']) if r['case_index'] == 1]
    for key, value in full.items():
        if key not in ('schema', 'conjunction_rows', 'canonical_aliases', 'OR_groups'):
            assert selected[key] == value
    assert all(r['case_index'] == 1 and r['row_id'].startswith('case1/') for r in selected['conjunction_rows'])
    assert all(g['witness_selected'] is False for g in selected['OR_groups'])


def require_wayne_support(rows, full):
    originals = {r['row_id']: r for r in full['conjunction_rows'] if r['case_index'] == 1}
    if not rows or any(r['case_index'] != 1 or originals.get(r['row_id']) != r for r in rows):
        raise ValueError('Every proof row must be one unchanged original Wayne row')
