"""Derive one case-selected executor from the already exercised E571 lifecycle."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'assets/execute_e571_five_column_obstruction_v1.py'
TARGET = 'assets/execute_e575_wayne_obstruction_v1.py'


def executor():
    text = (ROOT/SOURCE).read_text('utf8')
    changes = [
        ("NS='logs/e571_five_column_necessary_obstruction_20261020'", "NS='logs/e575_wayne_necessary_obstruction_20261020'"),
        ("PREP='logs/e571_five_column_proof_preflight_20261020'", "PREP='logs/e575_wayne_proof_preflight_20261020'"),
        ("SOURCE='assets/execute_e571_five_column_obstruction_v1.py'", "SOURCE='"+TARGET+"'"),
        ('E571_NONCE', 'E575_NONCE'),
        ("    c.require(len(rows)==27168 and len(bank['OR_groups'])==14 and sum(len(g['alternatives']) for g in bank['OR_groups'])==27360,'All necessary rows and full OR contract preserved')",
         "    from assets.e575_wayne_contract_v1 import verify_selection\n    original_binding=plan['original_full_contract_binding'];check(original_binding)\n    verify_selection(bank,read(original_binding['path']),original_binding)\n    c.require(len(rows)==13583 and len(bank['OR_groups'])==7 and sum(len(g['alternatives']) for g in bank['OR_groups'])==13680,'All unchanged Wayne necessary rows and OR alternatives preserved')"),
        ("contract_binding=plan['exact_contract_binding'],support_indices=support,support_rows=[rows[i] for i in support],**certificate)",
         "contract_binding=plan['exact_contract_binding'],original_full_contract_binding=original_binding,\n            original_case_index=1,original_joint_support_indices=[bank['selection_lineage']['original_conjunction_positions'][i] for i in support],\n            support_indices=support,support_rows=[rows[i] for i in support],**certificate)"),
    ]
    for old, new in changes:
        if old == 'E571_NONCE':
            assert text.count(old) == 3
        else:
            assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


if __name__ == '__main__':
    with (ROOT/TARGET).open('x', encoding='utf8', newline='\n') as f:
        f.write(executor())
