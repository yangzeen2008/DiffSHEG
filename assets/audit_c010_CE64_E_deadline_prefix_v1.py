"""Read a deadline-stopped E prefix; no new model, labels, AD or updates."""
import argparse
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_ce64_recovery_v1 as R
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-root',type=Path,required=True)
    folder=parser.parse_args().run_root.resolve(strict=True);root=folder/'actual_run';out=folder/'deadline_prefix_CPU_audit_v1'
    require(not out.exists(),'One closed deadline prefix audit')
    p=R.load(folder/'enabled_protocol_v1.json');R.sources(p)
    token=R.read(root/'owner_token_v1.json');life=R.read(root/'lifecycle_v1.json');receipt=R.read(root/'worker_owner_receipt_v1.json')
    require(life['failure']==dict(type='ValueError',message='Absolute production deadline')
        and life['resources_closed'] and not life['remaining_job_PIDs'] and not receipt['kernel_job_remaining']
        and not Identity(**token['owner']).alive() and not Identity(**receipt['child']).alive(),
        'Deadline-ended exact original owner and worker must be gone')
    require(not (root/'completion_v1.json').exists() and not (root/'scorer_release_v1.json').exists()
        and not list(root.glob('label_*.json')),'No final quality or development label stage')
    steps=[];active=None;last=None;ES_reads=0;partial=False
    with (root/'progress_v1.jsonl').open('rb') as stream:
        for line in stream:
            if not line.endswith(b'\n'):partial=True;break
            row=json.loads(line)
            if row['event']=='task_begin':active=row['task']
            if row['event']=='ES_label_return':ES_reads+=1
            if all(k in row for k in ('fields','updates','AD_completed','absolute_steps')):last=row
            if row['event']=='task_complete' and active and active['kind'] in ('restore','snapshot'):
                require(active['family']=='E' and row['completed_tasks'][-1]==active['index']
                    and row['absolute_steps']['E']==active['step'],'Completed E checkpoint task only')
                steps.append(active['step'])
    require(steps and steps==list(range(32,steps[-1]+1)) and 32<steps[-1]<64,'Contiguous saved partial E range')
    end=steps[-1];require(last['absolute_steps']['C']==64 and last['updates']==end-32,
        'Completed returned updates agree with complete saved prefix')
    bindings=[file_binding(root/n) for n in ('owner_token_v1.json','lifecycle_v1.json','worker_owner_receipt_v1.json',
        'progress_v1.jsonl','E/restoration_v1.json')]
    bindings += [file_binding(root/'E'/('head_Adam_step_'+str(k)+'.pt')) for k in steps]
    bindings += [file_binding(root/'E'/('gradient_step_'+str(k)+'.pt')) for k in range(33,end+1)]
    bindings += [file_binding(folder/'enabled_protocol_v1.json'),file_binding(ROOT/'utils/c010_ce64_score_v2.py'),file_binding(Path(__file__))]
    out.mkdir(exist_ok=False)
    bounded_json(out/'plan_v1.json',dict(status='CLOSED_REAL_E_PREFIX_NUMERIC_AUDIT_ONLY',bindings=bindings,
        initial_step=32,last_completed_snapshot_step=end,CPU_seconds=60,RSS_bytes=2<<30,new_AD=0,new_updates=0,
        development_label_parses=0,original_worker_final_manifest_present=(root/'generation_result_v1.json').exists(),
        index_origin='Reconstructed from completed snapshot tasks, not a surviving final worker manifest',quality='NOT_EVALUATED'))
    os.environ['CUDA_VISIBLE_DEVICES']='-1';start=time.monotonic()
    import numpy as np
    import psutil
    import torch
    from utils import c010_ce64_score_v2 as native
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    torch.set_num_threads(1);torch.set_grad_enabled(False);peak=[0]
    def check():
        peak[0]=max(peak[0],psutil.Process().memory_info().rss)
        require(time.monotonic()-start<60 and peak[0]<2<<30,'Prefix CPU60s/2GiB bound')
    snapshots=[]
    for k in steps:
        check();path=root/'E'/('head_Adam_step_'+str(k)+'.pt');b=file_binding(path)
        raw=path.read_bytes();require(len(raw)==b['bytes']<2<<20 and hashlib.sha256(raw).hexdigest()==b['sha256'],'Hash and parse same bounded checkpoint bytes')
        bundle=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
        s=dict(step=k,head_sha256=_tree_hash(bundle['head']),binding=b,Adam_empty=False)
        R.validate_bundle(bundle,s,p['optimizer'],step=k);snapshots.append(s)
    traces=[dict(step=k,binding=file_binding(root/'E'/('gradient_step_'+str(k)+'.pt'))) for k in range(33,end+1)]
    index=dict(origin='POSTSTOP_DERIVED_INDEX_FROM_COMPLETE_TASKS',snapshots=snapshots,gradient_traces=traces,
        expected_head_hash_origin='Calculated here from saved bytes; not a final worker manifest claim')
    bounded_json(out/'derived_saved_index_v1.json',index)
    source_path=ROOT/'utils/c010_ce64_score_v2.py';source=source_path.read_text('utf8')
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='audit_family')
    text=ast.get_source_segment(source,node);adapted=text
    edits=[('list(range(32,65))','list(range(32,'+str(end+1)+'))'),
        ('list(range(33,65))','list(range(33,'+str(end+1)+'))')]
    for old,new in edits:
        require(adapted.count(old)==1,'Only two prefix upper-bound expressions')
        adapted=adapted.replace(old,new)
    restored=adapted
    for old,new in reversed(edits):restored=restored.replace(new,old)
    require(restored==text,'Adam math, absolute exponents, initial32, gradient index and tolerances unchanged')
    namespace=dict(native.__dict__);exec(compile(adapted,'<actual_closed_E_prefix_numeric_reader>','exec'),namespace)
    failure=None;numeric=None
    try:numeric=namespace['audit_family'](p,root/'E','E',index,check)
    except Exception as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    require(not torch.cuda.is_initialized() and not torch.is_grad_enabled()
        and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'CPU reader only')
    for b in bindings:require(file_binding(b['path'])==b,'All original and run files preserved')
    check()
    result=dict(status='DEADLINE_STOPPED_ACTUAL_E_PREFIX_ADAM_PASS_NOT_QUALITY' if failure is None else 'DEADLINE_STOPPED_E_PREFIX_NUMERIC_REJECTED',
        failure=failure,accepted_reuse=failure is None,initial_absolute_step=32,last_saved_absolute_step=end,
        returned_and_saved_new_updates=end-32,numeric_blocks=None if numeric is None else numeric['block_steps'],
        maximum_original_gate_relative_error=None if numeric is None else numeric['maximum_unchanged_gate_relative_error'],
        native_complete_snapshots=len(steps),native_gradient_traces=len(traces),reader_schedule_edits=edits,
        original_worker_final_manifest_present=(root/'generation_result_v1.json').exists(),
        checkpoint_index_reconstructed_after_stop=True,last_ledger_checkpoint=last,partial_journal_tail=partial,
        original_training_ES_label_returns=ES_reads,unrecorded_extra_field_attempts='UNKNOWN_NOT_INFERRED',
        C_absolute_step=64,C_readonly=True,quality='NOT_EVALUATED',new_AD=0,new_optimizer_steps=0,new_sampling=0,
        development_label_parses=0,resources_closed=True,automatic_retry=False,queued_actions=[],
        CPU_seconds=time.monotonic()-start,peak_RSS_bytes=peak[0],
        bindings=[file_binding(out/'plan_v1.json'),file_binding(out/'derived_saved_index_v1.json'),file_binding(Path(__file__))])
    bounded_json(out/'result_v1.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('bindings','last_ledger_checkpoint','reader_schedule_edits')},ensure_ascii=False))
    if failure is not None:raise SystemExit(1)


if __name__=='__main__':main()
