"""Fresh third-batch routing from the accepted E386 v2 sources; CPU only."""
from pathlib import Path
import ast,json
ROOT=Path(__file__).absolute().parents[1]


def main():
    pairs=[('assets/probe_e386_direction_v2.py','assets/probe_e389_direction_v1.py'),
        ('assets/audit_e386_direction_v2.py','assets/audit_e389_direction_v1.py'),
        ('assets/start_e386_direction_v2.py','assets/start_e389_direction_v1.py'),
        ('logs/run_e386_direction_pipeline_20261018_v2.py','logs/run_e389_direction_pipeline_20261018_v1.py'),
        ('assets/column_protection_e386_v2.py','assets/column_protection_e389_v1.py'),
        ('assets/batch_e386_second_directions_v2.py','assets/batch_e389_third_directions_v1.py')]
    for source,target in pairs:
        text=(ROOT/source).read_text('utf8')
        for old,new in pairs:text=text.replace(old,new).replace(Path(old).stem,Path(new).stem)
        text=text.replace('E386','E389').replace('SECOND5','THIRD5').replace('second-five','third-five')
        text=text.replace("BATCH_NS='logs/e386_second_direction_batch_20261018_v2'","BATCH_NS='logs/e389_third_direction_batch_20261018'")
        if source.startswith('assets/probe_'):
            text=text.replace("('6','7','8','9','10')","('11','12','13','14','15')").replace('in (6,7,8,9,10)','in (11,12,13,14,15)')
            text=text.replace('second-batch indices6..10','third-batch indices11..15')
        if source.startswith('assets/batch_'):
            text=text.replace('Second five original-order','Third five original-order').replace('second-batch preparation','third-batch preparation')
            text=text.replace('INDICES=(6,7,8,9,10)','INDICES=(11,12,13,14,15)').replace('DIRECTIONS_06_10','DIRECTIONS_11_15')
            text=text.replace("prior_path='logs/e384_remaining_direction_batch_20261018/actual_execution_result_20261018_v1.json'", "prior_path='logs/e386_second_direction_batch_20261018_v2/actual_execution_result_20261018_v1.json'")
            text=text.replace("prior['status']=='PASS_E385_FIVE_REAL_DIRECTIONS_AND_FULL_PROTECTION_ADMITTED'","prior['status']=='PASS_E388_FIVE_REAL_DIRECTIONS_AND_FULL_PROTECTION_ADMITTED'")
            text=text.replace("prior['accepted_new_direction_indices']==[1,2,3,4,5]", "prior['accepted_new_direction_indices']==[6,7,8,9,10]")
            text=text.replace("prior['current_projected_direction_coverage']=='6/20'", "prior['current_projected_direction_coverage']=='11/20'").replace("prior['remaining_unknown_columns']==14", "prior['remaining_unknown_columns']==9")
            text=text.replace('Accepted closed first batch','Accepted closed second batch').replace('First-batch independent admission','Second-batch independent admission').replace('Original accepted six-column','Original accepted eleven-column')
            text=text.replace("'logs/e384_remaining_direction_batch_20261018/actual_execution_post_delivery_checks_v1.json'", "'logs/e386_second_direction_batch_20261018_v2/actual_execution_post_delivery_checks_v1.json'")
            text=text.replace("SOURCE.replace('batch_e389_third_directions_v1.py','prepare_e387_resource_observation_v1.py')", "'assets/prepare_e387_resource_observation_v1.py','assets/prepare_e389_third_direction_sources_v1.py'")
            text=text.replace('CPU_PREPARED_THIRD5_OF_REMAINING14','CPU_PREPARED_THIRD5_OF_REMAINING9')
            text=text.replace('accepted_previous_direction_indices=list(range(6))','accepted_previous_direction_indices=list(range(11))')
            text=text.replace("original_direction_order_start_index=6,current_projected_direction_coverage='6/20',remaining_unknown_columns=14", "original_direction_order_start_index=11,current_projected_direction_coverage='11/20',remaining_unknown_columns=9")
            text=text.replace('previous_batch_observations_not_second_batch_guarantee','previous_batch_observations_not_third_batch_guarantee')
            text=text.replace("'COMPLETED_PREVIOUS_BATCH' if n==0 else 'PREPARED_SECOND_BATCH_ONLY' if n==1", "'COMPLETED_PREVIOUS_BATCH' if n<2 else 'PREPARED_THIRD_BATCH_ONLY' if n==2")
            text=text.replace('second five selected real maps','third five selected real maps').replace('using accepted actual captures0 through5.','using accepted actual capture0 and previous batch captures6 through10; verify every admitted original projected-column report SHA.')
            text=text.replace("cp=p.read('logs/e384_remaining_direction_batch_20261018/direction_'", "cp=p.read('logs/e386_second_direction_batch_20261018_v2/direction_'")
            text=text.replace('Original five actual captures remain correctly indexed','Previous second-batch actual captures remain correctly indexed')
            text=text.replace('accepted_first_batch_indexed_reader_checks','accepted_previous_batch_indexed_reader_checks')
            insert="""    prior_matrix=get('prior_projected_columns')
    p.require(prior_matrix['direction_indices']==list(range(11)), 'All eleven accepted original indices retained')
    prior_report_checks=[]
    for column in prior_matrix['original_column_reports']:
        budget();bound=column['binding']
        p.require(p.snapshot(bound['path'],budget)['binding']==bound,'Original accepted protection-column full SHA')
        old_report=p.read(bound['path'])
        p.require([r['metric'] for r in old_report['native_rows']]==prior_matrix['metric_order']
            and len(old_report['native_rows'])==173,'Exact native metric order in each prior admitted report')
        prior_report_checks.append(dict(index=column['index'],binding=bound))
"""
            text=text.replace('    ast_rows=[]\n',insert+'    ast_rows=[]\n')
            text=text.replace('future_indexed_output_columns_observed=0,accepted_previous_batch_indexed_reader_checks=accepted_reader_checks,', 'future_indexed_output_columns_observed=0,accepted_prior11_report_checks=prior_report_checks,accepted_previous_batch_indexed_reader_checks=accepted_reader_checks,')
        ast.parse(text)
        with (ROOT/target).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    print(json.dumps(dict(status='E389_THIRD_BATCH_ROUTING_CREATED_CPU_ONLY',files=[new for _,new in pairs])))


if __name__=='__main__':main()
