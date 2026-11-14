"""Lossless actual-buffer pooling, preserving failed v1 and fixed budgets."""
from pathlib import Path
import json,math,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import experimental_rollout_pair_executor_v1 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
SOURCE='assets/experimental_rollout_pair_executor_v1.py'
TARGET='assets/experimental_rollout_pair_executor_v2.py'
OUT=ROOT/'logs/e286_buffer_export_revision_20261014'

def main():
    outcome=json.loads((ROOT/'logs/e286_pair_executor_validation_20261014/actual_outcome_v1.json').read_bytes())
    p.require(outcome['status']=='FAIL_REAL_PAIR_VALIDATION' and outcome['optimizer_updates']==0 and outcome['owned_cleanup']['job_empty'] and outcome['owned_cleanup']['job_close']['closed'],'Preserved failed zero-update run and released Job')
    process=outcome['owned_cleanup']['popen_close']['original_process']
    exited=not_live(dict(pid=process['pid'],native_birth_100ns=process['native_create_time_100ns']))
    protocol=json.loads((ROOT/'logs/e286_pair_executor_validation_20261014/protocol_v1.json').read_bytes())
    row=next(s for s in protocol['sources'] if s['binding']['path']==SOURCE);p.verify(row)
    p.require('RuntimeError: Raw data reserve' in (ROOT/'logs/e286_pair_executor_validation_20261014/stderr.txt').read_text(encoding='utf8'),'Actual export estimate failure')
    source=(ROOT/SOURCE).read_text(encoding='utf8');target=source
    changes=[("SOURCE='assets/experimental_rollout_pair_executor_v1.py'","SOURCE='assets/experimental_rollout_pair_executor_v2.py'"),('logs/e286_pair_executor_validation_20261014','logs/e286_pair_executor_validation_20261014_r2'),('logs/e286_local_pair_trial_20261014','logs/e286_local_pair_trial_20261014_r2'),("optimizer_updates=(result or {}).get('optimizer_updates',0)","optimizer_updates=(result or {}).get('optimizer_updates',0 if mode=='validation' else None)"),('arrays={};records=[];initials=[];counts=', 'arrays={};buffer_pool={};buffer_layout_mapping=[];records=[];initials=[];counts='),("for n,v in values.items():arrays[stage+'_'+tag+'_'+n]=v.detach().cpu().numpy().copy()", "for n,v in values.items():\n                    budget();a=v.detach().cpu().numpy().copy();sig=(str(a.dtype),tuple(a.shape),hashlib.sha256(memoryview(a).cast('B')).hexdigest())\n                    key=buffer_pool.get(sig)\n                    if key is None:\n                        key='buffer_value_'+str(len(buffer_pool));buffer_pool[sig]=key;arrays[key]=a\n                    else:require(arrays[key].tobytes()==a.tobytes(),'All pooled actual buffer bytes identical')\n                    buffer_layout_mapping.append(dict(stage=stage,tag=tag,name=n,array_key=key));del a"),('raw_array_count=len(arrays),quality_comparisons=', 'raw_array_count=len(arrays),buffer_layout_mapping=buffer_layout_mapping,buffer_unique_array_count=len(buffer_pool),quality_comparisons=')]
    for old,new in changes:
        count=target.count(old);p.require(count==(3 if old=='logs/e286_pair_executor_validation_20261014' else 1),'Exact storage/accounting-only replacement '+old)
        target=target.replace(old,new)
    marker="    if mode=='trial':\n        validated="
    p.require(target.count(marker)==1,'Protected prior failure entry')
    target=target.replace(marker,"    protected.append(snapshot('assets/experimental_rollout_pair_executor_v1.py'))\n    protected.extend(snapshot(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/'logs/e286_pair_executor_validation_20261014').iterdir()) if x.is_file())\n    protected.extend(snapshot(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/'logs/e286_buffer_export_revision_20261014').iterdir()) if x.is_file())\n"+marker,1)
    compile(target,TARGET,'exec',dont_inherit=True)
    p.require(not (ROOT/TARGET).exists() and not OUT.exists(),'Fresh r2 source/revision record')
    with (ROOT/TARGET).open('x',encoding='utf8',newline='\n') as f:f.write(target)
    # Create the CPU review against real existing buffer payloads, no models.
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    old=json.loads((ROOT/'logs/e284_original_two_fresh_branch_cold_reference_20261014/worker_cold_result.json').read_bytes())
    layout=old['buffer_layout'];naive=8*sum(math.prod(x['shape'])*8 for x in layout)
    with np.load(ROOT/old['raw_binding']['path'],allow_pickle=False) as z:
        arrays={};pool={};mapped=[]
        for i in range(8):
            for row in layout:
                a=z['buffer_B0_'+row['name']].copy();sig=(str(a.dtype),tuple(a.shape),__import__('hashlib').sha256(memoryview(a).cast('B')).hexdigest())
                key=pool.get(sig)
                if key is None:key=str(len(pool));pool[sig]=key;arrays[key]=a
                else:p.require(arrays[key].tobytes()==a.tobytes(),'Existing real buffer pool exact')
                mapped.append((key,row['name']))
        p.require(len(mapped)==64 and all(arrays[key].tobytes()==z['buffer_B0_'+name].tobytes() for key,name in mapped),'All64 existing raw payloads recoverable without duplicate arrays')
    OUT.mkdir();review=dict(status='AUTHOR_READY_R2_LOSSLESS_ACTUAL_BUFFER_POOL',failed_outcome_binding=p.snapshot('logs/e286_pair_executor_validation_20261014/actual_outcome_v1.json')['binding'],failed_source_binding=p.snapshot(SOURCE)['binding'],new_source_binding=p.snapshot(TARGET)['binding'],failure='Naive repeated PE arrays exceeded24MiB uncompressed reserve after calculation; complete worker result/raw not saved, overallFAIL',old_failed_worker_exit_observation=exited,observed_real_buffer_naive_repeated_bytes=naive,existing_buffer_pool_unique_arrays=len(pool),existing_buffer_pool_unique_bytes=sum(a.nbytes for a in arrays.values()),original_uncompressed_raw_cap_bytes=24<<20,original_actual_output_cap_bytes=32<<20,budgets_and_numerics_unchanged=True,default_precision_changed=False,models_initialized=0,optimizer_updates=0,trial_failure_missing_result_update_count='UNKNOWN/null rather than false zero',training_authorized=False,independent_review=False)
    with (OUT/'revision_CPU_review_v1.json').open('x',encoding='utf8') as f:json.dump(review,f,ensure_ascii=False,sort_keys=True,separators=(',',':'));f.write('\n')
    print(json.dumps(dict(status=review['status'],binding=p.snapshot('logs/e286_buffer_export_revision_20261014/revision_CPU_review_v1.json')['binding'],naive_bytes=naive,pooled_bytes=review['existing_buffer_pool_unique_bytes']),ensure_ascii=False))

if __name__=='__main__':main()
