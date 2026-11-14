"""Create a same-order, second-seed replica without changing the worker."""
from pathlib import Path
import ast
ROOT=Path(__file__).absolute().parents[1]
PREPARE='''def prepare():
    import subprocess
    framework_free();require(not OUT.exists(),'Fresh second-seed open-val namespace');old=snapshot(PREVIOUS);require(old['binding']['sha256']==PREVIOUS_SHA,'Pinned completed E260 pair')
    final=json.loads((ROOT/PREVIOUS).read_bytes());require(final['fresh_original50_reference_created'] and final['complete_own_history_expression_bitwise_preserved'],'Completed first functional pair')
    prior=json.loads((ROOT/'logs/e260_open_val_sampling_20261013/protocol_v1.json').read_bytes());design=json.loads((ROOT/'logs/e260_open_val_sampling_20261013/next_second_seed_design_v1.json').read_bytes())
    require(design['seed']==244123 and design['order']==['reference','candidate'] and not design['GT_prefix'] and not design['candidate_implementation_changed'] and not design['clip_or_metric_selection_changed'],'Fixed same-order second-seed design')
    verify(design['prototype_snapshot']);require(design['bank_binding']==next(x['binding'] for x in prior['materials'] if x['role']=='bank') and design['clips']==prior['clips'],'Identical bank and clips')
    baseline=json.loads((ROOT/'logs/e260_open_val_sampling_20261013/preservation_v1.json').read_bytes());rows={x['binding']['path']:x for x in baseline['protected']+final['source_snapshots']}
    record=next(x for x in final['documentation_bindings'] if x['path'].endswith('/2026-10-13-open-validation-branch-cost-quality.md'))
    for b in final['artifact_bindings']+[old['binding'],record,final['formal_thesis_body']]:
        x=snapshot(b['path']);require(x['binding']==b,'Unchanged prior complete evidence');rows[b['path']]=x
    for x in rows.values():verify(x)
    materials=copy.deepcopy(prior['materials'])
    for x in materials:verify(dict(binding=x['binding'],identity=x['identity']))
    sources={x['binding']['path']:x for x in prior['sources']}
    for path in (SOURCE,'assets/prepare_e261_open_val_second_seed_v1.py','assets/score_e261_open_val_second_seed_v1.py','assets/audit_e261_open_val_second_seed_v1.py'):sources[path]=snapshot(path)
    sources=[sources[k] for k in sorted(sources)];require(len(sources)<=128 and sum(x['binding']['bytes'] for x in sources)<=16<<20,'Original source caps')
    for x in sources:verify(x);compile((ROOT/x['binding']['path']).read_bytes(),x['binding']['path'],'exec',dont_inherit=True)
    def worker_AST(path):return ast.dump(next(n for n in ast.parse((ROOT/path).read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='worker'),include_attributes=False)
    require(worker_AST('assets/probe_e260_open_val_sampling_v1.py')==worker_AST(SOURCE),'Entire generation worker AST unchanged')
    command=['nvidia-smi','--query-gpu=uuid,name,memory.free,memory.total,utilization.gpu','--format=csv,noheader,nounits'];observed=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    require(observed.returncode==0,'Current physical target inventory');gpu=[x.strip() for x in observed.stdout.decode('utf8').strip().split(',')]
    require(len(gpu)==5 and gpu[0]==UUID and gpu[1]==GPU_NAME and int(gpu[2])>=8192,'Bound target and8GiB current free memory')
    OUT.mkdir();save('preservation_v1.json',dict(protected=[rows[k] for k in sorted(rows)],previous=old['binding']))
    p=copy.deepcopy(prior);p.update(schema='E261_SAME_ORDER_SECOND_SEED_OPEN_VAL_V1',previous=old['binding'],sources=sources,materials=materials,seed=244123,worker_AST_identical=True,second_seed_same_order=True,bootstrap_admission=old['binding'],bootstrap_reason='Same reviewed bank, complete first functional pair; identical worker, new244123 seed and fresh50 reference first',preflight_GPU=dict(command=command,stdout=observed.stdout.decode('utf8'),stderr=observed.stderr.decode('utf8'),returncode=observed.returncode))
    print(json.dumps(dict(status='PREPARED_SECOND_SEED_OPEN_VAL_PAIR',binding=save('protocol_v1.json',p),protected_files=len(rows))))
'''
def publish(path,text):
    target=ROOT/path;assert not target.exists();compile(text,path,'exec',dont_inherit=True)
    with target.open('xb') as f:f.write(text.encode('utf8'))
def main():
    text=(ROOT/'assets/probe_e260_open_val_sampling_v1.py').read_text('utf8')
    text=text.replace("SOURCE='assets/probe_e260_open_val_sampling_v1.py'","SOURCE='assets/probe_e261_open_val_second_seed_v1.py'").replace("NS='logs/e260_open_val_sampling_20261013'","NS='logs/e261_open_val_second_seed_20261013'")
    text=text.replace("PREVIOUS='logs/e259_open_val_bank_r2_20261013/final_receipt_v1.json'","PREVIOUS='logs/e260_open_val_sampling_20261013/final_receipt_v1.json'").replace("PREVIOUS_SHA='b1d53722e57c01eb0e43b9886bec04c1400a0adf638b0886ecf4beb507903563'","PREVIOUS_SHA='c43566a9d3b74694e79c1d6b29923f11a7cfb96fe04041bbedd783f4424ee050'").replace('SEED=144123','SEED=244123')
    tree=ast.parse(text);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='prepare');lines=text.splitlines(True);text=''.join(lines[:node.lineno-1])+PREPARE+'\n'+''.join(lines[node.end_lineno:])
    text=text.replace("p['seed']==144123","p['seed']==244123")
    old=ast.parse((ROOT/'assets/probe_e260_open_val_sampling_v1.py').read_bytes());new=ast.parse(text);worker=lambda t:next(x for x in t.body if isinstance(x,ast.FunctionDef) and x.name=='worker')
    assert ast.dump(worker(old),include_attributes=False)==ast.dump(worker(new),include_attributes=False)
    publish('assets/probe_e261_open_val_second_seed_v1.py',text)
    scorer=(ROOT/'assets/score_e260_open_val_sampling_v1.py').read_text('utf8').replace('logs/e260_open_val_sampling_20261013','logs/e261_open_val_second_seed_20261013').replace('assets/score_e260_open_val_sampling_v1.py','assets/score_e261_open_val_second_seed_v1.py')
    publish('assets/score_e261_open_val_second_seed_v1.py',scorer)
    audit=(ROOT/'assets/audit_e260_open_val_sampling_v1.py').read_text('utf8').replace('assets/probe_e260_open_val_sampling_v1.py','assets/probe_e261_open_val_second_seed_v1.py').replace('assets/audit_e260_open_val_sampling_v1.py','assets/audit_e261_open_val_second_seed_v1.py')
    publish('assets/audit_e261_open_val_second_seed_v1.py',audit)
    print('Created second-seed wrapper; entire generation worker AST unchanged')
if __name__=='__main__':main()
