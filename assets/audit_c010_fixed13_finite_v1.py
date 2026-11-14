"""Native exit, independent four-source gates and known13 finite responses."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_c010_fixed13_finite_v1 as R
from utils.c010_es_owned_process import require,bounded_json,file_binding,Identity,WindowsJob


def main(root):
    root=Path(root).resolve();a=root/'actual_run';p=R.load(root/'enabled_protocol_v1.json')
    token=R.read(a/'owner_token_v1.json');receipt=R.read(a/'worker_owner_receipt_v1.json');life=R.read(a/'lifecycle_v1.json')
    completion=R.read(a/'completion_v1.json');w=R.read(a/'worker_result_v1.json');r=R.read(a/'CPU_readback_v1.json')
    require(life['failure'] is None and life['resources_closed'] and completion['resources_closed'] and not life['remaining_job_PIDs'],'Complete owned lifecycle')
    alive={name:Identity(**ident).alive() for name,ident in [('owner',token['owner']),('worker',receipt['child'])]}
    require(not any(alive.values()) and receipt['return_code']==0,'Exact original owner/worker exited')
    try:job=WindowsJob(token['job_name'],open_existing=True)
    except ValueError as exc:require(str(exc).endswith(': 2'),'Owned Job absent')
    else:job.close();raise ValueError('Owned Job still exists')
    require(w['actual_fields']==6400 and len(w['cases'])==w['saved_baselines_reused']==4 and w['AD']==w['committed_updates']==w['target_archive_parses']==0
        and w['all_original_states_unchanged'] and w['all_point_copies_unchanged'],'Exact four immutable new candidates')
    for b in p['source_bindings']:require(file_binding(b['path'])==b,'Frozen sources intact')
    barrier=R.read(a/'cache_target_barrier_v1.json');require(barrier['new_fields']==6400 and barrier['cached_TRAIN_target_archive_parses']==0,'Whole cohort before target parsing')
    gate=R.read(p['rule_binding']['path'])['numeric_gate'];passed=0;summary=[]
    for i,result in enumerate(r['source_results']):
        require(result['identity']==p['cohort'][i]['identity'],'No source selection or reorder')
        changes={k:result['metrics']['plus'][k]-base for k,base in result['metrics']['baseline'].items()}
        taus={k:gate['tau_absolute']+gate['tau_relative']*abs(base) for k,base in result['metrics']['baseline'].items()}
        bad=[dict(start=row['start'],stop=row['stop'],group=row['group'],change=row['absolute_GT_errors_radians']['plus']-row['absolute_GT_errors_radians']['baseline'])
            for row in result['native_rows'] if row['absolute_GT_errors_radians']['plus']>row['absolute_GT_errors_radians']['baseline']]
        metric_bad=[k for k in changes if changes[k]>taus[k]];ok=changes['range'] < -taus['range'] and not metric_bad and not bad;passed+=ok
        require(ok==(result['decision']['status']=='FIXED_DIRECTION_PAIR_SUPPORTED') and len(result['native_rows'])==14,'Independent original scalar gate')
        cache=R.read(a/f'cache_target_read_{i:02d}.json');require(cache['identity']==result['identity'] and cache['ordinal']==i+1 and cache['new_fields_before_read']==6400,'Four unique late cache reads')
        summary.append(dict(identity=result['identity'],passed=ok,metric_changes=changes,metric_regressions=metric_bad,native_regressions=bad,
            all_five_strictly_decrease=all(v<0 for v in changes.values())))
    require(passed==r['passed_source_count'] and r['cached_TRAIN_target_archive_parses']==4 and r['new_direct_label_payload_reads']==0,'Exact four-source and cache counts')
    predictions=R.read(p['preparation_binding']['path'])['predicted_plus_changes'];require(len(predictions)==13,'Exactly13 preregistered responses');known=[]
    for row in predictions:
        result=next(case for case in r['source_results'] if case['identity']==row['identity'])
        if row['kind']=='native_amplitude':
            start,stop=row['span'];matches=[x for x in result['native_rows'] if x['start']==start and x['stop']==stop and x['group']==row['side']]
            require(len(matches)==1,'One exact source/side/span for each native prediction');observed=matches[0]['plus_error_change']
        else:
            require(row['kind']=='core' and row['metric'] in result['metrics']['baseline'],'Original core prediction identity')
            observed=result['metrics']['plus'][row['metric']]-result['metrics']['baseline'][row['metric']]
        predicted=row['predicted_plus_change']
        known.append(dict(name=row['name'],predicted=predicted,observed=observed,actual_decrease=observed<0,
            relative_prediction_error=abs(observed-predicted)/abs(predicted),description='Descriptive single-radius response, not an added acceptance gate'))
    bounded_json(root/'native_exit_audit_v1.json',dict(status='COMMON_FINITE_COMPLETE_NATIVE_EXIT_AND_SOURCES_PASS',resources_closed=True,
        original_process_identities_alive=alive,kernel_job_open_error=2,fields=6400,AD=0,committed_updates=0,frozen_source_count=len(p['source_bindings']),
        source_bindings=[file_binding(a/n) for n in ('owner_token_v1.json','worker_owner_receipt_v1.json','lifecycle_v1.json','completion_v1.json')]))
    bounded_json(root/'independent_quality_and_known_response_v1.json',dict(status='INDEPENDENT_FOUR_SOURCE_FINITE_READBACK_COMPLETE',
        passed_source_count=passed,source_count=4,all_sources_required=True,source_summary=summary,
        thirteen_known_responses=known,thirteen_known_actual_decrease_count=sum(row['actual_decrease'] for row in known),
        new_model_calls=0,new_AD=0,new_target_or_label_payload_reads=0,committed_updates=0,training_admitted=False,
        source_bindings=[file_binding(__file__),file_binding(a/'CPU_readback_v1.json'),file_binding(a/'cache_target_barrier_v1.json'),p['preparation_binding']]))
    print(dict(status=r['status'],passed_sources=passed,known_actual_decreases=sum(x['actual_decrease'] for x in known),
        native_bad_counts=[len(x['native_regressions']) for x in summary],resources_closed=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);main(parser.parse_args().root)
