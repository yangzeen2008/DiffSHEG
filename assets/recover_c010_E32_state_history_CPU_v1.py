"""Postprocess saved successful fields after a missing receipt-key CPU stop."""
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity


def main():
    import numpy as np
    start=time.monotonic();out=ROOT/'logs/c010_E32_state_history_20261026';actual=out/'actual_run';root=out/'CPU_recovery_v1'
    read=lambda p:json.loads(Path(p).read_text('utf8'))
    require(not root.exists(),'Exclusive CPU recovery; never rerun the worker')
    p=read(out/'enabled_protocol_v1.json');g=read(actual/'generation_result_v1.json');life=read(actual/'lifecycle_v1.json')
    require(life['resources_closed'] and not life['remaining_job_PIDs'] and life['failure']==dict(type='ValueError',message='Owned scorer exited with 1'),'Exact closed original CPU failure')
    require(g['failure'] is None and g['fields']==3200 and g['arrays_equal_to_original']==34 and g['states_unchanged'] and g['label_payload_reads']==0,'Successful zero-update worker')
    require('old_trace_arrays_equal' not in g and 'cross_fields' not in g,'Exact missing receipt keys')
    for kind,code in [('worker',0),('scorer',1)]:
        e=read(actual/(kind+'_owner_receipt_v1.json'))
        require(e['return_code']==code and not e['kernel_job_remaining'] and not Identity(**e['child']).alive(),'Exact original identities exited')
    error=(actual/'scorer_stderr.txt').read_text('utf8')
    require("KeyError: 'old_trace_arrays_equal'" in error,'Failure was metadata admission, before CPU arrays')
    for b in p['input_bindings']+[g['trace_binding']]:require(file_binding(b['path'])==b,'Frozen inputs and worker bytes')
    count=0
    with np.load(p['case']['arrays_binding']['path'],allow_pickle=False) as a,np.load(actual/'capture/capture_arrays_v1.npz',allow_pickle=False) as b:
        require(set(a.files)==set(b.files) and len(a.files)==34,'Exact raw captures')
        for name in a.files:require(a[name].dtype==b[name].dtype and a[name].shape==b[name].shape and a[name].tobytes()==b[name].tobytes(),'34 original arrays byte equal: '+name)
    with np.load(ROOT/'logs/c010_E32_stage_trace_20261026/actual_run/trace_arrays_v1.npz',allow_pickle=False) as old,np.load(g['trace_binding']['path'],allow_pickle=False) as new:
        require(len(old.files)==8,'Eight old trace arrays')
        for name in old.files:
            require(old[name].dtype==new[name].dtype and old[name].shape==new[name].shape and old[name].tobytes()==new[name].tobytes(),'Old trace byte parity: '+name);count+=1
        require(new['field_CR'].shape==new['field_RC'].shape==(4,50,4,34,24),'800 saved fields per cross corner')
    # A successful worker/export already asserted 800/800 original and 1600/1600
    # cross returned/attempted. This is recorded as reconstructed metadata,
    # not a new runtime journal or a replacement of the failed original receipt.
    root.mkdir(exist_ok=False)
    corrected=dict(g,schema='POSTHOC_CPU_RECONSTRUCTED_FIELD_RECEIPT_V1',returned_parent_fields=1600,
        cross_fields=1600,attempted_cross_fields=1600,old_trace_arrays_equal=count,
        metadata_reconstruction_basis='Successful immutable worker/export assertions plus complete cross arrays and CPU byte comparison; no new runtime journal.',
        original_receipt_binding=file_binding(actual/'generation_result_v1.json'))
    bounded_json(root/'generation_result_v1.json',corrected)
    from utils.c010_E32_state_history_observer_v1 import analyze
    def check():require(time.monotonic()-start<120,'CPU recovery wall bound')
    r=analyze(p,root,check);check()
    require('torch' not in sys.modules,'CPU-only recovery without model/framework import')
    bound=[file_binding(root/n) for n in ('generation_result_v1.json','stage_analysis_v1.json','derived_integrals_v1.npz')]
    bound += [file_binding(actual/n) for n in ('generation_result_v1.json','lifecycle_v1.json','worker_owner_receipt_v1.json','scorer_owner_receipt_v1.json','scorer_stderr.txt')]
    bound.append(file_binding(Path(__file__)))
    bounded_json(root/'completion_v1.json',dict(status='SAVED_3200_FIELDS_CPU_ACCOUNTING_RECOVERED_AFTER_METADATA_STOP',
        original_owner_succeeded=False,original_CPU_failure_preserved=True,resources_closed=True,fields=3200,
        new_model_fields=0,AD=0,updates=0,labels=0,CPU_seconds=time.monotonic()-start,bindings=bound,queued_actions=[]))
    print(json.dumps(dict(status=r['status'],original_capture_arrays_byte_equal=34,old_trace_arrays_byte_equal=count,CPU_seconds=time.monotonic()-start)))


if __name__=='__main__':main()
