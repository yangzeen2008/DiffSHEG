"""Audit one completed finite attempt and summarize boundary errors without new GT."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_c010_interior_finite_v1 as R
from utils.c010_es_owned_process import require,bounded_json,file_binding,Identity,WindowsJob


def main(root):
    root=Path(root).resolve();a=root/'actual_run';p=R.load(root/'enabled_protocol_v1.json')
    token=R.read(a/'owner_token_v1.json');receipt=R.read(a/'worker_owner_receipt_v1.json')
    completion=R.read(a/'completion_v1.json');w=R.read(a/'worker_result_v1.json');life=R.read(a/'lifecycle_v1.json')
    require(life['failure'] is None and life['resources_closed'] and completion['resources_closed'] and not life['remaining_job_PIDs'],'Complete lifecycle')
    alive={name:Identity(**ident).alive() for name,ident in [('owner',token['owner']),('worker',receipt['child'])]}
    require(not any(alive.values()) and receipt['return_code']==0,'Original owner/worker identities exited')
    try:job=WindowsJob(token['job_name'],open_existing=True)
    except ValueError as exc:
        require(str(exc).endswith(': 2'),'Owned Job absent with ERROR_FILE_NOT_FOUND');error=2
    else:job.close();raise ValueError('Owned Job still exists')
    require(w['actual_fields']==4800 and w['AD']==w['optimizer_instances']==w['committed_updates']==0
        and w['all_original_states_unchanged'] and w['all_point_copies_unchanged'],'Three graph-free immutable cases')
    for b in p['source_bindings']:require(file_binding(b['path'])==b,'Frozen source intact')
    bounded_json(root/'native_exit_audit_v1.json',dict(status='INTERIOR_FINITE_COMPLETE_NATIVE_EXIT_AND_SOURCES_PASS',resources_closed=True,
        original_process_identities_alive=alive,kernel_job_open_error=error,fields=4800,AD=0,committed_updates=0,
        frozen_source_count=len(p['source_bindings']),source_bindings=[file_binding(a/n) for n in ('owner_token_v1.json','worker_owner_receipt_v1.json','lifecycle_v1.json','completion_v1.json')]))
    core=R.read(a/'CPU_readback_v1.json');native=R.read(a/'native_amplitude_readback_v1.json');combined=R.read(a/'combined_readback_v1.json')
    metrics=core['point_metrics'];effect={}
    for name in metrics['baseline']:
        base=metrics['baseline'][name];change=metrics['plus'][name]-base
        effect[name]=dict(baseline=base,plus=metrics['plus'][name],change=change,reduction_percent=-100*change/base)
    # Even/odd decomposition of already observed errors at the one fixed radius.
    # No new direction, radius, smoothing, tolerance or gradient is selected.
    rows=[]
    for row in native['rows']:
        e=row['absolute_GT_errors_radians'];change=e['plus']-e['baseline']
        rows.append(dict(group=row['group'],start=row['start'],stop=row['stop'],baseline_error=e['baseline'],plus_error=e['plus'],minus_error=e['minus'],
            plus_error_change=change,relative_error_change_percent=100*change/e['baseline'] if e['baseline'] else None,
            odd_error_part=(e['plus']-e['minus'])/2,even_error_part=(e['plus']+e['minus'])/2-e['baseline'],
            amplitude_radians=row['amplitude_radians']))
    payload=dict(status=combined['status'],core_five_status=combined['core_five_status'],native14_status=combined['native14_status'],
        regressions=combined['regressions'],metric_effects=effect,native_rows=rows,read_only_error_decomposition=True,
        decomposition_is_not_exact_curvature_or_rounding_error_bound=True,new_model_calls=0,new_AD=0,new_target_archive_parses=0,committed_updates=0,
        full_quality_evaluated=False,training_admitted=False,default_promotion=False,source_bindings=[file_binding(__file__)]+[file_binding(a/n) for n in ('CPU_readback_v1.json','native_amplitude_readback_v1.json','combined_readback_v1.json')])
    bounded_json(root/'effect_and_boundary_readback_v1.json',payload)
    print(dict(status=payload['status'],regressions=payload['regressions'],resources_closed=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);main(parser.parse_args().root)
