"""Bounded CPU-only rescoring after a missing _costs argument, no GPU retry."""
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity


def main():
    os.environ['CUDA_VISIBLE_DEVICES']='-1';start=time.monotonic()
    import psutil
    out=ROOT/'logs/c010_E32_history_base_quality_20261026';actual=out/'actual_run';root=out/'CPU_recovery_v1'
    read=lambda p:json.loads(Path(p).read_text('utf8'))
    p=read(out/'enabled_protocol_v1.json');g=read(actual/'generation_result_v1.json');life=read(actual/'lifecycle_v1.json')
    require(not root.exists() and life['resources_closed'] and not life['remaining_job_PIDs'],'Exclusive CPU recovery and empty original process tree')
    require(g['failure'] is None and g['fields']==2400 and g['first_window_byte_equal'] and g['states_unchanged'],'Successful frozen actual capture')
    for kind,code in [('worker',0),('scorer',1)]:
        r=read(actual/(kind+'_owner_receipt_v1.json'));require(r['return_code']==code and not r['kernel_job_remaining'] and not Identity(**r['child']).alive(),'Original identities gone')
    error=(actual/'scorer_stderr.txt').read_text('utf8')
    require("TypeError: _costs() missing 2 required positional arguments: 'from_name' and 'to_name'" in error,'Exact scorer call error')
    require(read(actual/'label_read_v1.json')['payload_reads']==1,'Preserve first label parse count')
    for b in p['input_bindings']+[g['capture_binding']]:require(file_binding(b['path'])==b,'Original immutable source/capture')
    v1=ROOT/'utils/c010_reference_history_base_quality_v1.py';v2=ROOT/'utils/c010_reference_history_base_quality_v2.py'
    expected=v1.read_text('utf8').replace('reg,diff=_costs(rows)',"reg,diff=_costs(rows,'baseline','candidate')").replace(
        'One exposed case: original physical metrics and unchanged strict cost gate.','CPU recovery v2: correct _costs call only; original math/gates unchanged.')
    require(expected==v2.read_text('utf8'),'Only missing arguments/header changed; no metric/gate changes')
    root.mkdir(exist_ok=False)
    bounded_json(root/'recovery_plan_v1.json',dict(status='ADDITIONAL_CPU_ONLY_ANALYSIS_OF_SAME_SAVED_CAPTURE',new_model_calls=0,AD=0,updates=0,
        unique_exposed_labels=1,prior_label_payload_reads=1,additional_label_payload_reads=1,total_label_payload_reads=2,
        original_owner_succeeded=False,original_failure_retained=True,CPU_seconds_cap=120,RSS_bytes_cap=2<<30,
        bindings=[file_binding(v1),file_binding(v2),file_binding(Path(__file__)),file_binding(actual/'generation_result_v1.json'),file_binding(actual/'scorer_stderr.txt')]))
    bounded_json(root/'generation_result_v1.json',g)
    peak=[0]
    def check():
        peak[0]=max(peak[0],psutil.Process().memory_info().rss)
        require(time.monotonic()-start<120 and peak[0]<2<<30,'CPU recovery time/memory bound')
    from utils.c010_reference_history_base_quality_v2 import score
    result=score(p,root,check);check()
    import torch
    require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'Dedicated CPU scorer only')
    for b in p['input_bindings']:require(file_binding(b['path'])==b,'Original sources retained after recovery')
    bound=[file_binding(root/n) for n in ('recovery_plan_v1.json','generation_result_v1.json','label_read_v1.json','metrics_v1.json','quality_result_v1.json')]
    bound += [file_binding(actual/n) for n in ('lifecycle_v1.json','worker_owner_receipt_v1.json','scorer_owner_receipt_v1.json','label_read_v1.json')]
    bounded_json(root/'completion_v1.json',dict(status='SAVED_NEW_FIELD_QUALITY_RECOVERED_CPU_ONLY',resources_closed=True,original_owner_succeeded=False,
        fields=2400,new_model_calls=0,AD=0,updates=0,label_reads_total=2,unique_labels=1,additional_CPU_label_reads=1,
        CPU_seconds=time.monotonic()-start,peak_RSS_bytes=peak[0],decision=result['decision'],bindings=bound,queued_actions=[]))
    print(json.dumps(dict(status='CPU_QUALITY_RECOVERY_COMPLETE',decision=result['decision'],total_label_payload_reads=2,CPU_seconds=time.monotonic()-start)))


if __name__=='__main__':main()
