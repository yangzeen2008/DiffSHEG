"""Derive the unchanged full-obligation reconstruction for four measured columns."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def analysis():
    s=(ROOT/'assets/analyze_e552_three_column_joint_information_v1.py').read_text('utf8')
    for a,b in (
        ('e552_three_column_joint_information','e562_four_column_joint_information'),
        ('e551_current_gradient_two_case_response','e561_shared_gradient_two_case_response'),
        ('e541_two_column_necessary_obstruction','e553_three_column_necessary_obstruction'),
        ('next_CPU_three_column_information_or_stop_scope','next_CPU_four_column_information_or_stop_scope'),
        ('saved_three_column_two_case_response_registry','saved_four_column_two_case_response_registry'),
        ('three_column','four_column'),('THREE_COLUMN','FOUR_COLUMN'),('E552','E562'),('E551','E561'),
        ('saved_three_row','saved_four_row'),('rank_three','rank_four'),
        ("['slack_derivatives_exact'][2]","['slack_derivatives_exact'][3]"),
        ('len(slopes) == 3','len(slopes) == 4'),('len(labels) == 3','len(labels) == 4'),
        ('new_column_old_proof_projection','new_column_old_proof_projection')):s=s.replace(a,b)
    start=s.index('def determinant3(a):');end=s.index('\n\ndef sign_counts',start)
    s=s[:start]+'''def determinant4(a):
    from itertools import permutations
    total=F(0)
    for p in permutations(range(4)):
        inversions=sum(p[i]>p[j] for i in range(4) for j in range(i+1,4))
        term=F(-1 if inversions%2 else 1)
        for i in range(4):term*=a[i][p[i]]
        total+=term
    return total
''' +s[end:]
    s=s.replace("registry['new_response_column_measured_in_both_cases']", "registry['status']=='COMPLETE_SAME_E521_TWO_CASE_FOUR_COLUMN_REGISTRY'")
    s=s.replace("registry['no_old_anchor_derivatives_transferred']","registry['no_old_anchor_slopes_transferred']")
    s=s.replace("new['slack_derivatives_exact'][:2]","new['slack_derivatives_exact'][:3]")
    s=s.replace('for j in range(3)','for j in range(4)').replace('residuals[:2] == [F(0), F(0)]','residuals[:3] == [F(0), F(0), F(0)]').replace('residuals[2]','residuals[3]')
    s=s.replace('determinant3(','determinant4(').replace('old_two_column_obstruction_still_valid','old_three_column_obstruction_still_valid')
    s=s.replace('Exactly three measured columns','Exactly four measured columns').replace('Shared three coordinate identities','Shared four coordinate identities')
    s=s.replace('Actual three saved native rows witness three response columns','Actual four saved native rows witness four response columns')
    s=s.replace('saved_response_rank=3','saved_response_rank=4')
    s=s.replace('all27168 necessary AND rows already contradict each other in exactly the three measured columns','all27168 necessary AND rows already contradict each other in exactly the four measured columns')
    s=s.replace('Three weighted saved derivative columns zero','Four weighted saved derivative columns zero')
    s=s.replace('At most4 proposed support rows','At most5 proposed support rows').replace('all3 residuals exactly0','all4 residuals exactly0')
    s=s.replace('exact up-to4-row multiplier validator','exact up-to5-row multiplier validator').replace('full three-column contract','full four-column contract')
    s=s.replace('three-column obligations','four-column obligations')
    s=s.replace('e553_four_column_necessary_obstruction','e553_three_column_necessary_obstruction')
    s=s.replace("inputs = [e.binding(scope_path), e.binding(SOURCE)]", "inputs = [e.binding(scope_path), e.binding(SOURCE), e.binding('assets/derive_e562_four_column_information_v1.py'),\n        e.binding('assets/analyze_e552_three_column_joint_information_v1.py'), e.binding('assets/analyze_e535_saved_two_case_direction00_v1.py')]")
    # Bind the original stable adjoints/measurement summary explicitly in the review.
    marker="    bank = save('exact_four_column_full_first_order_contract_v1.json'"
    insertion="""    measured=e.read(PREV+'/actual_shared_direction_response_information_v1.json')
    e.require(F(measured['old_exact_weights_new_column_projection_exact'])==residuals[3]
        and all(F(r['slack_derivatives_exact'][3])>0 for r in support),'All four original support metrics decrease in the new saved column')
"""
    assert marker in s;s=s.replace(marker,insertion+marker)
    s=s.replace("old_exact_proof_projection=dict(","all_four_original_support_native_slopes_negative=True,\n        original_own_and_combined_adjoints=measured['own_case_adjoints']+[measured['combined_adjoint']],\n        old_exact_proof_projection=dict(")
    return s


def independent_core():
    s=(ROOT/'assets/finalize_e552_three_column_joint_information_v1.py').read_text('utf8')
    s=s[:s.index("    lines = ['# E552")]
    for a,b in (
        ('e552_three_column_joint_information','e562_four_column_joint_information'),
        ('three_column','four_column'),('THREE_COLUMN','FOUR_COLUMN'),('E552','E562'),
        ('saved_three_row','saved_four_row'),('independent_formula_three_row','independent_formula_four_row'),
        ('old_two_column_AND_and_OR_rows','old_three_column_AND_and_OR_rows'),
        ("['slack_derivatives_exact'][2]","['slack_derivatives_exact'][3]"),
        ('[:2]','[:3]'),('range(3)','range(4)'),('residual[:2] == [F(0), F(0)]','residual[:3] == [F(0), F(0), F(0)]'),
        ('residual[2]','residual[3]'),('response rank3','response rank4')):s=s.replace(a,b)
    # The preceding [:2] replacement already changes the residual expression.
    s=s.replace('residual[:3] == [F(0), F(0)]','residual[:3] == [F(0), F(0), F(0)]')
    s=s.replace('range(i+1, 3)','range(i+1, 4)')
    s=s.replace("if b['path'].startswith(a.PREV+'/'): e.check(b)","if b['path'].startswith(a.PREV+'/') and Path(b['path']).suffix=='.json': e.check(b)")
    s=s.replace('matrices = []; counts = []','matrices = {}; counts = []')
    before="""        if ci == 1:
            matrices = [[-F(n[r['metric']]['independent_plus']) for n in native] for r in proof['support_rows']]"""
    after="""        for r in proof['support_rows']:
            if r['case_index']==ci:matrices[r['row_id']]=[-F(n[r['metric']]['independent_plus']) for n in native]"""
    assert before in s;s=s.replace(before,after)
    s=s.replace('independent_det = det(matrices)',"independent_det = det([matrices[k] for k in proof['row_ids']])")
    return s


if __name__=='__main__':
    text=analysis();compile(text,'assets/analyze_e562_four_column_joint_information_v1.py','exec')
    with (ROOT/'assets/analyze_e562_four_column_joint_information_v1.py').open('x',encoding='utf8',newline='\n') as f:f.write(text)
