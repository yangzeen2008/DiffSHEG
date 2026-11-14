"""Keep tested v1 immutable; bind a trial-only reporting correction in v2.

On worker failure during a real trial, updates may already have happened.
Missing completion evidence must be UNKNOWN, never default zero. The actual
training/initialization/kernel code stays byte-identical to tested v1.
"""
from pathlib import Path
import hashlib,json,sys,difflib
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import experimental_rollout_pair_executor_v1 as p
SOURCE='assets/experimental_rollout_pair_executor_v1.py'
TARGET='assets/experimental_rollout_pair_executor_v2.py'
OUT=ROOT/'logs/e286_pair_trial_handoff_20261014'

def main():
    review=json.loads((ROOT/'logs/e286_pair_executor_validation_20261014/author_review_v1.json').read_bytes())
    require=p.require
    require(review['status']=='AUTHOR_REVIEW_REAL_PAIR_EXECUTOR_ZERO_UPDATE_COMPLETE','Actual validation and CPU author review complete')
    protocol=json.loads((ROOT/'logs/e286_pair_executor_validation_20261014/protocol_v1.json').read_bytes())
    original=next(s for s in protocol['sources'] if s['binding']['path']==SOURCE)
    p.verify(original);require(not (ROOT/TARGET).exists() and not OUT.exists(),'Fresh reviewed reporting revision')
    source=(ROOT/SOURCE).read_text(encoding='utf8')
    changes=[("SOURCE='assets/experimental_rollout_pair_executor_v1.py'","SOURCE='assets/experimental_rollout_pair_executor_v2.py'"),('logs/e286_local_pair_trial_20261014','logs/e286_local_pair_trial_20261014_v2'),("optimizer_updates=(result or {}).get('optimizer_updates',0)","optimizer_updates=(result or {}).get('optimizer_updates',0 if mode=='validation' else None)")]
    target=source
    for old,new in changes:require(target.count(old)==1,'Exact narrow reporting correction');target=target.replace(old,new,1)
    require(target[target.index('def worker(mode):'):]==source[source.index('def worker(mode):'):],'Actual model/Adam/kernel/step/B1/evaluation body byte-identical')
    compile(target,TARGET,'exec',dont_inherit=True)
    with (ROOT/TARGET).open('x',encoding='utf8',newline='\n') as f:f.write(target)
    OUT.mkdir()
    delta=dict(status='AUTHOR_SOURCE_DELTA_REVIEW_COMPLETE_NO_NEW_GPU',validated_source_binding=original['binding'],new_source_binding=p.snapshot(TARGET)['binding'],validated_author_review_binding=p.snapshot('logs/e286_pair_executor_validation_20261014/author_review_v1.json')['binding'],scope='Only SOURCE path, fresh trial namespace and unknown update count if real trial worker fails without completion; worker body identical. Actual optimizer.step remains unexecuted.',diff='\n'.join(difflib.unified_diff(source.splitlines(),target.splitlines(),fromfile=SOURCE,tofile=TARGET,lineterm='')),worker_body_byte_identical=True,new_source_GPU_executed=False,optimizer_updates=0,training_authorized=False,independent_review=False)
    with (OUT/'source_delta_review_v1.json').open('x',encoding='utf8') as f:json.dump(delta,f,ensure_ascii=False,sort_keys=True,separators=(',',':'));f.write('\n')
    print(json.dumps(dict(status=delta['status'],new_source_binding=delta['new_source_binding'],delta_binding=p.snapshot('logs/e286_pair_trial_handoff_20261014/source_delta_review_v1.json')['binding']),ensure_ascii=False))

if __name__=='__main__':main()
