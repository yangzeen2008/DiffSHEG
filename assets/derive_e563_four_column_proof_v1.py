"""Extend admitted proof-only ownership and exact algebra to four measured columns."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
VERIFIER='assets/four_column_affine_proof_e563_v1.py'
EXECUTOR='assets/execute_e563_four_column_obstruction_v1.py'
PREPARER='assets/prepare_e563_four_column_obstruction_v1.py'


def verifier():
    s=(ROOT/'assets/three_column_affine_proof_e553_v1.py').read_text('utf8')
    s=s.replace('dimensions in (2, 3)','dimensions in (2, 3, 4)')
    s=s.replace("'THREE' if dimensions == 3 else 'TWO'","{2:'TWO',3:'THREE',4:'FOUR'}[dimensions]")
    return s


def executor():
    s=(ROOT/'assets/execute_e553_three_column_obstruction_v1.py').read_text('utf8')
    for a,b in (
        ('three_column_affine_proof_e553','four_column_affine_proof_e563'),
        ('e553_three_column_necessary_obstruction','e563_four_column_necessary_obstruction'),
        ('e553_three_column_proof_preflight','e563_four_column_proof_preflight'),
        ('execute_e553_three_column_obstruction','execute_e563_four_column_obstruction'),('E553_','E563_'),
        ("['existing_direction0','existing_direction1','current_Wayne_native3_negative_gradient']","['existing_direction0','existing_direction1','current_Wayne_native3_negative_gradient','current_shared_native4_negative_rounded_sum_gradient']"),
        ('len(row[\'slack_derivatives_exact\'])==3','len(row[\'slack_derivatives_exact\'])==4'),
        ('Exactly frozen three measured column identities','Exactly frozen four measured column identities'),
        ('Exactly three measured coordinates','Exactly four measured coordinates'),
        ('rhs=np.asarray([0.,0.,0.,1.])','rhs=np.asarray([0.,0.,0.,0.,1.])'),
        ('at most4 rows','at most5 rows'),('0<len(support)<=4','0<len(support)<=5'),
        ('EXACT_SAVED_LOCAL_THREE_COLUMN_OBSTRUCTION','EXACT_SAVED_LOCAL_FOUR_COLUMN_OBSTRUCTION')):s=s.replace(a,b)
    return s


def preparer():
    s=(ROOT/'assets/prepare_e553_three_column_obstruction_v1.py').read_text('utf8')
    for a,b in (
        ('execute_e553_three_column_obstruction','execute_e563_four_column_obstruction'),
        ('three_column_affine_proof_e553','four_column_affine_proof_e563'),
        ('prepare_e553_three_column_obstruction','prepare_e563_four_column_obstruction'),
        ('e552_three_column_joint_information','e562_four_column_joint_information'),
        ('next_CPU_three_column_proof_execution_scope','next_CPU_four_column_proof_execution_scope'),
        ('logs/e541_two_column_necessary_obstruction_20261020','logs/e553_three_column_necessary_obstruction_20261020'),
        ('Full unchanged three-column contract','Full unchanged four-column contract'),
        ('actual two-column proof','actual three-column proof'),
        ('actual_three_row_rank3_support_has_no_annihilating_weights','actual_four_row_rank4_support_has_no_annihilating_weights'),
        ('range(3)','range(4)'),('all three columns','all four columns'),
        ('Three weighted derivative columns zero','Four weighted derivative columns zero'),
        ('exactly3 measured columns','exactly4 measured columns'),
        ('abs(g1),abs(g2)','abs(g1),abs(g2),abs(g3)'),
        ('maximum4 rows','maximum5 rows'),('all3 residuals','all4 residuals'),
        ('READY_ONE_THREE_COLUMN_CPU_PROOF_CHECK','READY_ONE_FOUR_COLUMN_CPU_PROOF_CHECK'),
        ('PASS_E553','PASS_E563'),('READY_ONE_E553','READY_ONE_E563'),
        ('old_actual_two_column_proof_reproduced','old_actual_three_column_proof_reproduced'),
        ('actual_complementary_three_column_weights','actual_complementary_four_column_weights'),
        ('maximum_support_rows=4','maximum_support_rows=5')):s=s.replace(a,b)
    s=s.replace("source_paths = [SOURCE, p.SOURCE, VERIFIER,", "source_paths = [SOURCE, p.SOURCE, VERIFIER, 'assets/derive_e563_four_column_proof_v1.py',\n        'assets/execute_e553_three_column_obstruction_v1.py','assets/prepare_e553_three_column_obstruction_v1.py',\n        'assets/three_column_affine_proof_e553_v1.py',")
    s=s.replace("protocol.update(equalities=", "protocol.update(variables='Nonnegative proof multipliers, never four correction coordinates.',equalities=")
    return s


if __name__=='__main__':
    for path,text in ((VERIFIER,verifier()),(EXECUTOR,executor()),(PREPARER,preparer())):
        compile(text,path,'exec')
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
