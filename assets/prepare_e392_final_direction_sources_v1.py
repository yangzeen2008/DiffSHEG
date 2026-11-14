"""Prepare only the final four immutable directions from the accepted third batch."""
from pathlib import Path
import ast,json
ROOT=Path(__file__).absolute().parents[1]


def main():
    pairs=[('assets/probe_e389_direction_v2.py','assets/probe_e392_direction_v1.py'),
        ('assets/audit_e389_direction_v2.py','assets/audit_e392_direction_v1.py'),
        ('assets/start_e389_direction_v2.py','assets/start_e392_direction_v1.py'),
        ('logs/run_e389_direction_pipeline_20261018_v2.py','logs/run_e392_direction_pipeline_20261018_v1.py'),
        ('assets/column_protection_e389_v2.py','assets/column_protection_e392_v1.py'),
        ('assets/batch_e389_third_directions_v2.py','assets/batch_e392_final_directions_v1.py')]
    for source,target in pairs:
        text=(ROOT/source).read_text('utf8')
        for old,new in pairs:text=text.replace(old,new).replace(Path(old).stem,Path(new).stem)
        text=text.replace('E389','E392').replace('third-five','final-four').replace('THIRD5','FINAL4')
        text=text.replace("BATCH_NS='logs/e389_third_direction_batch_20261018_v2'","BATCH_NS='logs/e392_final_direction_batch_20261018'")
        if source.startswith('assets/probe_'):
            text=text.replace("('11','12','13','14','15')","('16','17','18','19')").replace('in (11,12,13,14,15)','in (16,17,18,19)')
            text=text.replace('third-batch indices11..15','final-batch indices16..19')
        if source.startswith('assets/batch_'):
            text=text.replace('Third five original-order','Final four original-order').replace('All five model','All four model').replace('Fresh third-batch','Fresh final-batch')
            text=text.replace('INDICES=(11,12,13,14,15)','INDICES=(16,17,18,19)').replace('DIRECTIONS_11_15','DIRECTIONS_16_19')
            text=text.replace("prior_path='logs/e386_second_direction_batch_20261018_v2/actual_execution_result_20261018_v1.json'", "prior_path='logs/e389_third_direction_batch_20261018_v2/actual_execution_result_20261018_v1.json'")
            text=text.replace("prior['status']=='PASS_E388_FIVE_REAL_DIRECTIONS_AND_FULL_PROTECTION_ADMITTED'", "prior['status']=='PASS_E391_FIVE_REAL_DIRECTIONS_AND_FULL_PROTECTION_ADMITTED'")
            text=text.replace("prior['accepted_new_direction_indices']==[6,7,8,9,10]", "prior['accepted_new_direction_indices']==[11,12,13,14,15]")
            text=text.replace("prior['current_projected_direction_coverage']=='11/20'", "prior['current_projected_direction_coverage']=='16/20'").replace("prior['remaining_unknown_columns']==9", "prior['remaining_unknown_columns']==4")
            text=text.replace('Accepted closed second batch','Accepted closed third batch').replace('Second-batch independent admission','Third-batch independent admission').replace('Original accepted eleven-column','Original accepted sixteen-column')
            text=text.replace("'logs/e386_second_direction_batch_20261018_v2/actual_execution_post_delivery_checks_v1.json'", "'logs/e389_third_direction_batch_20261018_v2/actual_execution_post_delivery_checks_v1.json'")
            text=text.replace("'assets/prepare_e390_third_cache_sources_v1.py'", "'assets/prepare_e390_third_cache_sources_v1.py','assets/prepare_e392_final_direction_sources_v1.py'")
            text=text.replace('CPU_PREPARED_FINAL4_OF_REMAINING9','CPU_PREPARED_FINAL4_OF_REMAINING4')
            text=text.replace('accepted_previous_direction_indices=list(range(11))','accepted_previous_direction_indices=list(range(16))')
            text=text.replace("original_direction_order_start_index=11,current_projected_direction_coverage='11/20',remaining_unknown_columns=9", "original_direction_order_start_index=16,current_projected_direction_coverage='16/20',remaining_unknown_columns=4")
            text=text.replace('previous_batch_observations_not_third_batch_guarantee','previous_batch_observations_not_final_batch_guarantee')
            text=text.replace("'COMPLETED_PREVIOUS_BATCH' if n<2 else 'PREPARED_THIRD_BATCH_ONLY' if n==2 else 'REGISTERED_NOT_IMPLEMENTED_OR_AUTHORIZED'", "'COMPLETED_PREVIOUS_BATCH' if n<3 else 'PREPARED_FINAL_BATCH_ONLY'")
            text=text.replace('total_complete_model_trajectories=5','total_complete_model_trajectories=4').replace('maximum_total_fields_per_network=4000','maximum_total_fields_per_network=3200')
            text=text.replace('=5*','=4*').replace('len(completed)==5','len(completed)==4').replace('maximum_total_network_fields=4000','maximum_total_network_fields=3200')
            text=text.replace('PASS_E392_FIVE_REAL_DIRECTIONS','PASS_E392_FOUR_REAL_DIRECTIONS').replace('Actual five-column batch','Actual four-column batch')
            text=text.replace('third five selected real maps','final four selected real maps').replace('previous batch captures6 through10','previous batch captures11 through15')
            text=text.replace("cp=p.read('logs/e386_second_direction_batch_20261018_v2/direction_'", "cp=p.read('logs/e389_third_direction_batch_20261018_v2/direction_'")
            text=text.replace('Previous second-batch actual captures','Previous third-batch actual captures')
            text=text.replace("prior_matrix['direction_indices']==list(range(11))", "prior_matrix['direction_indices']==list(range(16))").replace('All eleven accepted original indices','All sixteen accepted original indices')
            text=text.replace('accepted_prior11_report_checks','accepted_prior16_report_checks')
            text=text.replace('Real third-five inputs','Real final-four inputs')
        ast.parse(text)
        with (ROOT/target).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    print(json.dumps(dict(status='E392_FINAL4_ROUTING_CREATED_CPU_ONLY',files=[new for _,new in pairs])))


if __name__=='__main__':main()
