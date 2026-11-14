"""Extend admitted proof-only CPU algebra/ownership to five saved columns."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
VERIFIER='assets/five_column_affine_proof_e571_v1.py'
EXECUTOR='assets/execute_e571_five_column_obstruction_v1.py'
PREPARER='assets/prepare_e571_five_column_obstruction_v1.py'


def verifier():
    text=(ROOT/'assets/four_column_affine_proof_e563_v1.py').read_text('utf8')
    text=text.replace('dimensions in (2, 3, 4)','dimensions in (2, 3, 4, 5)')
    text=text.replace("{2:'TWO',3:'THREE',4:'FOUR'}","{2:'TWO',3:'THREE',4:'FOUR',5:'FIVE'}")
    return text


def executor():
    text=(ROOT/'assets/execute_e563_four_column_obstruction_v1.py').read_text('utf8')
    for old,new in [('four_column_affine_proof_e563','five_column_affine_proof_e571'),
        ('e563_four_column_necessary_obstruction','e571_five_column_necessary_obstruction'),('e563_four_column_proof_preflight','e571_five_column_proof_preflight'),
        ('execute_e563_four_column_obstruction','execute_e571_five_column_obstruction'),('E563_','E571_'),
        ("'current_shared_native4_negative_rounded_sum_gradient']","'current_shared_native4_negative_rounded_sum_gradient','current_retained_Scott_native4_negative_gradient']"),
        ("len(row['slack_derivatives_exact'])==4","len(row['slack_derivatives_exact'])==5"),('frozen four measured','frozen five measured'),('Exactly four measured','Exactly five measured'),
        ('rhs=np.asarray([0.,0.,0.,0.,1.])','rhs=np.asarray([0.,0.,0.,0.,0.,1.])'),('at most5 rows','at most6 rows'),('0<len(support)<=5','0<len(support)<=6'),
        ('EXACT_SAVED_LOCAL_FOUR_COLUMN_OBSTRUCTION','EXACT_SAVED_LOCAL_FIVE_COLUMN_OBSTRUCTION')]:text=text.replace(old,new)
    return text


def preparer():
    text=(ROOT/'assets/prepare_e563_four_column_obstruction_v1.py').read_text('utf8')
    for old,new in [('execute_e563_four_column_obstruction','execute_e571_five_column_obstruction'),('four_column_affine_proof_e563','five_column_affine_proof_e571'),
        ('prepare_e563_four_column_obstruction','prepare_e571_five_column_obstruction'),('e562_four_column_joint_information','e570_five_column_joint_information'),
        ('next_CPU_four_column_proof_execution_scope','next_CPU_five_column_proof_execution_scope'),
        ('logs/e553_three_column_necessary_obstruction_20261020','logs/e563_four_column_necessary_obstruction_20261020'),
        ('Full unchanged four-column contract','Full unchanged five-column contract'),('actual three-column proof','actual four-column proof'),
        ('actual_four_row_rank4_support_has_no_annihilating_weights','actual_five_row_rank5_support_has_no_annihilating_weights'),
        ('range(4)','range(5)'),('all four columns','all five columns'),('never four correction','never five correction'),('Four weighted derivative','Five weighted derivative'),
        ('exactly4 measured','exactly5 measured'),('abs(g2),abs(g3)','abs(g2),abs(g3),abs(g4)'),('maximum5 rows','maximum6 rows'),('all4 residuals','all5 residuals'),
        ('READY_ONE_FOUR_COLUMN_CPU_PROOF_CHECK','READY_ONE_FIVE_COLUMN_CPU_PROOF_CHECK'),('PASS_E563','PASS_E571'),('READY_ONE_E563','READY_ONE_E571'),
        ('old_actual_three_column_proof_reproduced','old_actual_four_column_proof_reproduced'),('actual_complementary_four_column_weights','actual_complementary_five_column_weights'),
        ('maximum_support_rows=5','maximum_support_rows=6')]:text=text.replace(old,new)
    text=text.replace("'assets/derive_e563_four_column_proof_v1.py',", "'assets/derive_e571_five_column_proof_v1.py','assets/derive_e563_four_column_proof_v1.py',")
    return text


if __name__=='__main__':
    files=[(VERIFIER,verifier()),(EXECUTOR,executor()),(PREPARER,preparer())]
    for path,text in files:
        compile(text,path,'exec');assert not (ROOT/path).exists(),'Fresh source '+path
    for path,text in files:
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
