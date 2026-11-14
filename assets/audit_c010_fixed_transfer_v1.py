"""Read complete paired transfer evidence; no raw label or model re-evaluation."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_c010_transfer_v1 as R
from utils.c010_es_owned_process import require,bounded_json,file_binding,Identity,WindowsJob


def main(root):
    root=Path(root).resolve();a=root/'actual_run';p=R.load(root/'enabled_protocol_v1.json')
    token=R.read(a/'owner_token_v1.json');receipt=R.read(a/'worker_owner_receipt_v1.json');life=R.read(a/'lifecycle_v1.json')
    completion=R.read(a/'completion_v1.json');w=R.read(a/'worker_result_v1.json');score=R.read(a/'CPU_readback_v1.json')
    require(life['failure'] is None and life['resources_closed'] and completion['resources_closed'] and not life['remaining_job_PIDs'],'Full owned lifecycle complete')
    alive={k:Identity(**v).alive() for k,v in [('owner',token['owner']),('worker',receipt['child'])]}
    require(not any(alive.values()) and receipt['return_code']==0,'Exact owner/worker exited')
    try:job=WindowsJob(token['job_name'],open_existing=True)
    except ValueError as exc:require(str(exc).endswith(': 2'),'Owned Job absent')
    else:job.close();raise ValueError('Owned Job still exists')
    require(w['actual_fields']==9600 and len(w['cases'])==6 and w['AD']==w['committed_updates']==w['label_payload_reads']==0
        and w['all_original_states_unchanged'] and w['all_point_copies_unchanged'],'Exact six-case immutable completion')
    for b in p['source_bindings']:require(file_binding(b['path'])==b,'All frozen source bytes preserved')
    barrier=R.read(a/'label_barrier_v1.json');require(barrier['fields']==9600 and barrier['opened_TRAIN_label_payload_reads']==0,'All-case late label barrier')
    expected_pass=0;summary=[]
    for i,result in enumerate(score['source_results']):
        require(result['identity']==p['cohort'][i]['identity'],'No source selection or reorder')
        decision=result['decision'];metrics=result['metrics'];native=result['native_rows'];gate=R.read(p['rule_binding']['path'])['numeric_gate']
        changes={k:metrics['plus'][k]-base for k,base in metrics['baseline'].items()}
        taus={k:gate['tau_absolute']+gate['tau_relative']*abs(base) for k,base in metrics['baseline'].items()}
        costs=[k for k in changes if changes[k]>taus[k]]
        bad=[(r['start'],r['stop'],r['group']) for r in native if r['absolute_GT_errors_radians']['plus']>r['absolute_GT_errors_radians']['baseline']]
        passed=changes['range'] < -taus['range'] and not costs and not bad;expected_pass+=passed
        require((decision['status']=='FIXED_DIRECTION_PAIR_SUPPORTED')==passed and len(native)==14,'Independent per-source gate calculation')
        receipt=R.read(a/f'label_read_{i:02d}.json')
        require(receipt['ordinal']==i+1 and receipt['identity']==result['identity'] and receipt['actual_fields_before_read']==9600,'Unique late source label receipt')
        summary.append(dict(identity=result['identity'],passed=passed,metric_changes=changes,metric_regressions=costs,native_regression_coordinates=bad,
            native_regression_count=len(bad),all_five_strictly_decrease=all(v<0 for v in changes.values())))
    require(expected_pass==score['passed_source_count'] and score['opened_TRAIN_label_payload_reads']==3
        and score['development_label_payload_reads']==score['sealed_label_payload_reads']==0,'Exact scoring and split counts')
    bounded_json(root/'native_exit_audit_v1.json',dict(status='FIXED_TRANSFER_COMPLETE_NATIVE_EXIT_AND_SOURCES_PASS',resources_closed=True,
        original_process_identities_alive=alive,kernel_job_open_error=2,fields=9600,AD=0,committed_updates=0,frozen_source_count=len(p['source_bindings']),
        source_bindings=[file_binding(a/n) for n in ('owner_token_v1.json','worker_owner_receipt_v1.json','lifecycle_v1.json','completion_v1.json')]))
    bounded_json(root/'independent_transfer_gate_v1.json',dict(status='INDEPENDENT_FIXED_TRANSFER_GATE_READBACK_COMPLETE',passed_source_count=expected_pass,source_count=3,
        all_sources_required=True,source_summary=summary,new_model_calls=0,new_AD=0,new_label_payload_reads=0,committed_updates=0,
        source_bindings=[file_binding(__file__),file_binding(a/'CPU_readback_v1.json'),file_binding(a/'label_barrier_v1.json'),p['rule_binding']]))
    print(dict(status=score['status'],passed_source_count=expected_pass,resources_closed=True,sources=[dict(clip=x['identity']['clip'],passed=x['passed'],native_regressions=x['native_regression_count']) for x in summary]))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);main(parser.parse_args().root)
