"""Create fresh second-batch routing; preserve every frozen prior execution source."""
from pathlib import Path
import ast,json
ROOT=Path(__file__).absolute().parents[1]


def main():
    pairs=[('assets/probe_e384_direction_v1.py','assets/probe_e386_direction_v1.py'),
        ('assets/audit_e384_direction_v1.py','assets/audit_e386_direction_v1.py'),
        ('assets/start_e384_direction_v1.py','assets/start_e386_direction_v1.py'),
        ('logs/run_e384_direction_pipeline_20261018_v1.py','logs/run_e386_direction_pipeline_20261018_v1.py'),
        ('assets/column_protection_e384_v1.py','assets/column_protection_e386_v1.py'),
        ('assets/batch_e384_remaining_directions_v1.py','assets/batch_e386_second_directions_v1.py')]
    for source,target in pairs:
        text=(ROOT/source).read_text('utf8').replace('e384','e386').replace('E384','E386')
        text=text.replace('one_direction_data_e386_v1','one_direction_data_e384_v1')
        text=text.replace('e386_remaining_direction_batch_20261018','e386_second_direction_batch_20261018')
        text=text.replace('batch_e386_remaining_directions_v1','batch_e386_second_directions_v1')
        if 'probe_e384' in source:
            text=text.replace("('1','2','3','4','5')","('6','7','8','9','10')").replace('in (1,2,3,4,5)','in (6,7,8,9,10)')
            text=text.replace('first-batch indices1..5','second-batch indices6..10')
        if 'audit_e384' in source:
            text=text.replace("manifest['current20_maps'][0]['binding']==material['direction']['binding']","manifest['current20_maps'][protocol['direction_index']]['binding']==material['direction']['binding']")
            text=text.replace('independently reproduces H00','independently reproduces selected Gram diagonal')
        if 'batch_e384' in source:
            text=text.replace('First five remaining directions','Second five original-order directions')
            text=text.replace('INDICES=(1,2,3,4,5)','INDICES=(6,7,8,9,10)').replace('DIRECTIONS_01_05','DIRECTIONS_06_10')
            text=text.replace('first-five','second-five').replace('first five','second five').replace('first-batch','second-batch')
            text=text.replace('FIRST5','SECOND5').replace('REMAINING19_NO_GPU_AUTHORITY','REMAINING14_NO_GPU_AUTHORITY')
            text=text.replace("selection=protocol['selected_directions'][idx-1]","selection=protocol['selected_directions'][idx-INDICES[0]]")
            text=text.replace("'PREPARED_FIRST_BATCH_ONLY' if n==0 else 'REGISTERED_NOT_IMPLEMENTED_OR_AUTHORIZED'",
                "'COMPLETED_PREVIOUS_BATCH' if n==0 else 'PREPARED_SECOND_BATCH_ONLY' if n==1 else 'REGISTERED_NOT_IMPLEMENTED_OR_AUTHORIZED'")
            insert="""    prior_path='logs/e384_remaining_direction_batch_20261018/actual_execution_result_20261018_v1.json'
    prior=p.read(prior_path)
    p.require(prior['status']=='PASS_E385_FIVE_REAL_DIRECTIONS_AND_FULL_PROTECTION_ADMITTED'
        and prior['accepted_new_direction_indices']==[1,2,3,4,5] and prior['current_projected_direction_coverage']=='6/20'
        and prior['remaining_unknown_columns']==14 and not prior['actual_batch_errors'] and not prior['root_errors'],
        'Accepted closed first batch, not a stale or incomplete prefix')
    delivery=p.read('logs/e384_remaining_direction_batch_20261018/actual_execution_post_delivery_checks_v1.json')
    p.require(delivery['actual_summary_binding']==p.snapshot(prior_path)['binding'], 'First-batch independent admission receipt')
    p.require(p.snapshot(prior['native_projected_matrix_binding']['path'])['binding']==prior['native_projected_matrix_binding'],
        'Original accepted six-column matrix unchanged')
"""
            text=text.replace("    manifest_path=next(",insert+"    manifest_path=next(")
            text=text.replace("'protection_numeric_plan':'logs/e383_saved_direction_protection_20261018_v2/CPU_plan_v1.json'",
                "'protection_numeric_plan':'logs/e383_saved_direction_protection_20261018_v2/CPU_plan_v1.json',\n        'prior_batch_result':prior_path,\n        'prior_projected_columns':prior['native_projected_matrix_binding']['path'],\n        'prior_batch_admission':'logs/e384_remaining_direction_batch_20261018/actual_execution_post_delivery_checks_v1.json'")
            text=text.replace("        accepted_initial_direction_index=0,direction_indices=list(INDICES),selected_directions=selected,",
                "        accepted_initial_direction_index=0,accepted_previous_direction_indices=list(range(6)),\n        original_direction_order_start_index=6,current_projected_direction_coverage='6/20',remaining_unknown_columns=14,\n        prior_batch_binding=p.snapshot(prior_path)['binding'],prior_native_projected_matrix_binding=prior['native_projected_matrix_binding'],\n        observed_previous_batch_seconds=prior['batch_total_seconds'],\n        observed_previous_column_seconds=[r['whole_column_seconds'] for r in prior['accepted_columns']],\n        previous_batch_observations_not_second_batch_guarantee=True,\n        direction_indices=list(INDICES),selected_directions=selected,")
            # Use the same indexed reader on all five actual accepted captures, never synthesize second-batch outputs.
            insert2="""    prior_actual=get('prior_batch_result');accepted_reader_checks=[]
    for admitted in prior_actual['accepted_columns']:
        budget();i=admitted['index'];cp=p.read('logs/e384_remaining_direction_batch_20261018/direction_'+str(i).zfill(2)+'/protocol_v1.json')
        p.require(p.snapshot(admitted['capture_binding']['path'],budget)['binding']==admitted['capture_binding'], 'Prior accepted real capture SHA')
        with np.load(ROOT/admitted['capture_binding']['path'],allow_pickle=False) as z:old_capture={k:z[k].copy() for k in z.files}
        r=review_capture(np,old_capture,archive,normals,spec,cp,budget,p.require,direction_index=i)
        p.require(r['adjoints_passed']==28 and r['primal_arrays_exact']==13 and r['internal_history_tangents_checked']==3, 'Original five actual captures remain correctly indexed')
        accepted_reader_checks.append(dict(index=i,adjoints_passed=28,primal_arrays_exact=13,internal_history_tangents_checked=3))
"""
            text=text.replace('    ast_rows=[]\n',insert2+'    ast_rows=[]\n')
            text=text.replace('        future_indexed_output_columns_observed=0,extended_protection_hook_source_bindings_reviewed=True,',
                '        future_indexed_output_columns_observed=0,accepted_first_batch_indexed_reader_checks=accepted_reader_checks,extended_protection_hook_source_bindings_reviewed=True,')
        if 'batch_e384' in source:
            text=text.replace("p.START,p.COORD,'assets/one_direction_data_e384_v1.py'", "p.START,p.COORD,'assets/prepare_e386_second_direction_sources_v1.py','assets/one_direction_data_e384_v1.py'")
            text=text.replace('using the already accepted actual index0 capture only.', 'using accepted actual captures0 through5.')
            text=text.replace('generalized_reader_reproduces_actual_index0_only=', 'generalized_reader_reproduces_actual_index0=')
        ast.parse(text)
        with (ROOT/target).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    print(json.dumps(dict(status='FRESH_E386_ROUTING_SOURCES_CREATED_CPU_ONLY',files=[t for _,t in pairs])))


if __name__=='__main__':main()
