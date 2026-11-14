"""Read only the completed U half of the failed first real split pair.

This is an independent partial-artifact audit, never a replacement completion
receipt, a full-pair PASS, a quality result or a retry entry point.
"""
import argparse
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils import c010_split_learning_contract_v1 as L
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity


def main(root):
    root=Path(root).resolve();run=root/'actual_run';out=root/'independent_partial_CPU_readback_v1'
    start=time.monotonic();p=L.load(root/'enabled_protocol_v1.json');L.sources(p)
    w=L.read(run/'worker_result_v1.json');life=L.read(run/'lifecycle_v1.json');token=L.read(run/'owner_token_v1.json')
    require(w['origin']=='prospective_learning' and w['protocol_sha256']==L.digest(p)
        and w['attempt_nonce']==token['nonce']==life['attempt_nonce'],'Exact actual attempt identity')
    require(w['failure']['message']=='Dataset package must be fresh'
        and w['failure']['task']['index']==48 and w['failure']['task']['scheme']==L.SCHEMES[1]
        and w['fields']==384 and w['updates']==w['VJPs']==32
        and w['scheme_updates']=={L.SCHEMES[0]:32,L.SCHEMES[1]:0}
        and w['optimizer_instances']==1 and w['pending_update'] is None
        and w['optimizer_step_outcome_unknown'] is False,'Specific preserved incomplete pair, no ambiguous update')
    require(life['resources_closed'] and not life['remaining_job_PIDs']
        and not (run/'completion_v1.json').exists() and not (run/'CPU_readback_v1.json').exists(),'Failed original owner remains failed and closed')
    child=L.read(run/'worker_owner_receipt_v1.json')
    require(child['return_code']==1 and not Identity(**child['child']).alive(),'Original failed child exited')
    require(not Identity(**token['owner']).alive(),'Original owner exited')
    rows=w['snapshots'];traces=w['traces'];scheme=L.SCHEMES[0]
    require(len(rows)==33 and len(traces)==32 and set(w['lineages'])=={scheme}
        and w['parents_verified_schemes']==[scheme],'Only completed U artifacts')
    for row in rows:
        require(Path(row['binding']['path']).resolve()==run/scheme/f'step_{row["step"]:03d}.pt','Owned U snapshot')
    for row in traces:
        require(Path(row['binding']['path']).resolve()==run/scheme/f'gradient_{row["step"]:03d}.npz','Owned U gradient trace')
    bindings=[file_binding(root/'enabled_protocol_v1.json')]+[file_binding(run/f) for f in
        ('worker_result_v1.json','lifecycle_v1.json','owner_token_v1.json','worker_owner_receipt_v1.json')]
    bindings += [r['binding'] for r in rows+traces]+[w['observations_binding']]
    for b in bindings:require(file_binding(b['path'])==b,'Preserved original artifact bytes')
    out.mkdir(exist_ok=False)
    os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
    import psutil
    import torch
    from utils.c010_split_V_optimizer_v1 import audit_scheme
    torch.set_num_threads(1);peak=[0]
    def check():
        peak[0]=max(peak[0],psutil.Process().memory_info().rss)
        require(time.monotonic()-start<60 and peak[0]<(1<<30),'Independent partial CPU audit budget')
    audit=audit_scheme(rows,traces,scheme,p['design']['optimizer']['LR_fixed_for_each_scheme'][scheme],w['lineages'][scheme],check)
    require(audit['origin']=='prospective_learning' and audit['independent_Adam_steps']==32,'Actual U readback only')
    checks=[]
    for source in range(4):
        initial=[r for r in w['monitors'] if r['scheme']=='shared_zero' and r['step']==0 and r['source_index']==source]
        final=[r for r in w['monitors'] if r['scheme']==scheme and r['step']==32 and r['source_index']==source]
        require(len(initial)==len(final)==1,'Unique completed U monitor pair')
        a,b=initial[0]['values']['final_loss'],final[0]['values']['final_loss'];threshold=1e-5+1e-4*a
        require(math.isfinite(a) and math.isfinite(b),'Finite original monitors')
        checks.append(dict(source_index=source,baseline=a,final=b,absolute_decrease=a-b,
            relative_decrease_percent=100*(a-b)/a,required_strict_decrease=threshold,passed=a-b>threshold))
    require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No GPU or parent model imported')
    for b in bindings:require(file_binding(b['path'])==b,'Original artifacts unchanged by audit')
    L.sources(p);check()
    result=dict(schema='c010_split_partial_CPU_readback_v1',status='COMPLETED_U_ARTIFACT_READBACK_PASS_INCOMPLETE_PAIR_REMAINS_STOP',
        U_snapshot_and_Adam_readback=audit,U_original_operation_checks=checks,U_operation_gate_pass=all(r['passed'] for r in checks),
        original_learning_attempt_failed=True,full_pair_complete=False,original_CPU_scorer_not_relabelled=True,
        quality_evaluated=False,quality_start_permitted=False,actual_new_neural_forwards=0,actual_new_AD=0,
        actual_new_optimizer_instances=0,actual_new_updates=0,actual_new_sampling=0,actual_new_label_payload_reads=0,
        elapsed_seconds=time.monotonic()-start,sampled_peak_RSS_bytes=peak[0],source_and_input_bindings=bindings,
        script_binding=file_binding(__file__),automatic_retry=False,queued_actions=[])
    bounded_json(out/'partial_readback_v1.json',result)
    print(dict(status=result['status'],U_operation_gate_pass=result['U_operation_gate_pass'],checks=checks,
        maximum_relative_Adam_error=audit['maximum_relative_L2_error'],elapsed_seconds=result['elapsed_seconds']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    main(parser.parse_args().root)
