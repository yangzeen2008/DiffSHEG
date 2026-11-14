# -*- coding: utf-8 -*-
"""Create a fresh-val wrapper around the unchanged E257 sampling core."""
from pathlib import Path
import ast
ROOT=Path(__file__).absolute().parents[1]
NEW_PREPARE='''def prepare():
    import subprocess
    framework_free();require(not OUT.exists(),'Fresh open-val sampling namespace');old=snapshot(PREVIOUS);require(old['binding']['sha256']==PREVIOUS_SHA,'Pinned complete E259 bank archive')
    final=json.loads((ROOT/PREVIOUS).read_bytes());require(final['validation_bank_prepared'] and not final['real_val_reference_generated'],'Completed CPU inputs, no previous val reference')
    prior=json.loads((ROOT/'logs/e257_second_seed_20261013/protocol_v1.json').read_bytes());design=json.loads((ROOT/'logs/e259_open_val_bank_r2_20261013/next_open_val_sampling_design_v1.json').read_bytes())
    require(design['seed']==144123 and design['order']==['reference','candidate'] and not design['GT_prefix'] and not design['candidate']['parameters_or_implementation_retuned'],'Fixed open-development plan')
    verify(design['candidate']['prototype_snapshot'])
    baseline=json.loads((ROOT/'logs/e259_open_val_bank_r2_20261013/preservation_v1.json').read_bytes());rows={x['binding']['path']:x for x in baseline['protected']+final['source_snapshots']}
    record=next(x for x in final['documentation_bindings'] if x['path'].endswith('/2026-10-13-open-validation-condition-bank.md'))
    for b in final['artifact_bindings']+[old['binding'],record,final['formal_thesis_body']]:
        x=snapshot(b['path']);require(x['binding']==b,'Prior bank/archive evidence');rows[b['path']]=x
    for x in rows.values():verify(x)
    review=json.loads((ROOT/design['bank_review_binding']['path']).read_bytes());require(review['status']=='PASS_AUTHOR_PUBLISHED_OPEN_VAL_BANK_REVIEW' and review['blocking_findings']==[] and review['bank_binding']==design['bank_binding'],'Actual reviewed bank join')
    require(snapshot(design['bank_review_binding']['path'])['binding']==design['bank_review_binding'] and snapshot(design['bank_binding']['path'])['binding']==design['bank_binding'],'Frozen bank bytes')
    materials=copy.deepcopy(prior['materials'])
    for item in materials:
        if item['role'] in ('bank','card'):
            path=design['bank_binding']['path'] if item['role']=='bank' else 'bvh_output/root_motion_validation/open_val_condition_bank_cpu_r2/bank/data_card.json'
            item.update(snapshot(path))
        verify(dict(binding=item['binding'],identity=item['identity']))
    sources={x['binding']['path']:x for x in prior['sources']}
    for path in (SOURCE,'assets/prepare_e260_open_val_sampling_v1.py','assets/score_e260_open_val_sampling_v1.py','assets/audit_e260_open_val_sampling_v1.py'):sources[path]=snapshot(path)
    sources=[sources[k] for k in sorted(sources)];require(len(sources)<=128 and sum(x['binding']['bytes'] for x in sources)<=16<<20,'Original source caps')
    for x in sources:verify(x);compile((ROOT/x['binding']['path']).read_bytes(),x['binding']['path'],'exec',dont_inherit=True)
    require(sampling_core_AST('assets/probe_e257_second_seed_v1.py')==sampling_core_AST(SOURCE),'Actual context/RNG/noise/model sampling and cost core unchanged')
    command=['nvidia-smi','--query-gpu=uuid,name,memory.free,memory.total,utilization.gpu','--format=csv,noheader,nounits'];observed=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    require(observed.returncode==0,'Current target inventory');gpu=[x.strip() for x in observed.stdout.decode('utf8').strip().split(',')]
    require(len(gpu)==5 and gpu[0]==UUID and gpu[1]==GPU_NAME and int(gpu[2])>=8192,'Bound target and8GiB current free memory')
    OUT.mkdir();save('preservation_v1.json',dict(protected=[rows[k] for k in sorted(rows)],previous=old['binding']))
    p=copy.deepcopy(prior);p.update(schema='E260_FRESH_OPEN_VAL_OWN_HISTORY_BRANCH_V1',previous=old['binding'],sources=sources,materials=materials,history_inputs={},clips=design['clips'],clip_metadata=design['clip_metadata'],order=['reference','candidate'],seed=144123,second_seed_reversed_order=False,worker_AST_identical=False,sampling_core_AST_identical=True,reference_all_windows_bitwise_required=False,fresh_reference_before_candidate=True,reference_handoff_required=True,old_train_replay_used=False,bootstrap_admission=old['binding'],bootstrap_reason='Reviewed new CPU val bank; unchanged prototype and E257 sampling core; fresh50 reference first',parent_case_scope='before Popen through process signal, checked physical handle close and result read/validation; excludes reference handoff publication, next-case work and final shared Job close',preflight_GPU=dict(command=command,stdout=observed.stdout.decode('utf8'),stderr=observed.stderr.decode('utf8'),returncode=observed.returncode),quality='PENDING_OPEN_DEVELOPMENT_DESCRIPTIVE_SCORE')
    print(json.dumps(dict(status='PREPARED_FRESH_OPEN_VAL_PAIR',binding=save('protocol_v1.json',p),protected_files=len(rows))))
'''
NEW_CHECK='''def check_sources(p):
    for x in p['sources']:verify(x)
    require(p['order']==['reference','candidate'] and p['seed']==144123 and p['windows']==16 and p['sampling_core_AST_identical'] and not p['candidate_code_changed'] and p['history_inputs']=={} and p['fresh_reference_before_candidate'] and not p['old_train_replay_used'],'Frozen fresh open-val pair')
    require(p['cases']['reference']['expected_counts']==dict(joint=3200,audio=3200,expression=3200,gesture=3200) and p['cases']['candidate']['expected_counts']==dict(joint=0,audio=3216,expression=3216,gesture=1600),'Original actual head counts')
'''
EXTRA='''def sampling_core_AST(path):
    tree=ast.parse((ROOT/path).read_bytes());worker=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='worker')
    loop=next(n for n in worker.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='wi')
    end=next(i for i,n in enumerate(loop.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='generated' for t in n.targets))
    return ast.dump(ast.Module(body=loop.body[:end],type_ignores=[]),include_attributes=False)

def checked_handoff(p,check=lambda:None):
    row=snapshot(NS+'/reference_handoff_v1.json',check);h=load('reference_handoff_v1.json')
    require(h['status']=='PASS_FRESH_OPEN_VAL_REFERENCE_HANDOFF' and h['seed']==p['seed'] and h['clips']==p['clips'] and h['protocol_binding']==snapshot(NS+'/protocol_v1.json',check)['binding'],'Exact frozen fresh reference context')
    require(h['bank_binding']==next(x['binding'] for x in p['materials'] if x['role']=='bank'),'New bank reference custody')
    require(h['physical_Popen_close']['physical_handle_closed'] and h['physical_Popen_close']['primary_failure'] is None and len(h['physical_Popen_close']['calls'])==8,'Original baseline physical close before handoff')
    for key in ('output_snapshot','committed_snapshot','worker_result_snapshot'):verify(h[key],check)
    return row,h
'''
def function(text,name,replacement):
    tree=ast.parse(text);node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name);lines=text.splitlines(True)
    return ''.join(lines[:node.lineno-1])+replacement+'\n'+''.join(lines[node.end_lineno:])
def replace(text,old,new):
    assert text.count(old)==1,(old,text.count(old));return text.replace(old,new)
def publish(path,text):
    target=ROOT/path;assert not target.exists();compile(text,path,'exec',dont_inherit=True)
    with target.open('xb') as f:f.write(text.encode('utf8'))
def main():
    text=(ROOT/'assets/probe_e257_second_seed_v1.py').read_text('utf8')
    text=text.replace('assets/probe_e257_second_seed_v1.py','assets/probe_e260_open_val_sampling_v1.py').replace("NS='logs/e257_second_seed_20261013'","NS='logs/e260_open_val_sampling_20261013'")
    text=replace(text,"PREVIOUS='logs/e256_own_history_branch_20261013/final_receipt_v1.json'","PREVIOUS='logs/e259_open_val_bank_r2_20261013/final_receipt_v1.json'")
    text=replace(text,"PREVIOUS_SHA='cde16b25f92ac7d968d39249a241dfd0c9386c13805bc87593d29ac77499c8e4'","PREVIOUS_SHA='b1d53722e57c01eb0e43b9886bec04c1400a0adf638b0886ecf4beb507903563'")
    text=replace(text,'SEED=244123','SEED=144123');text=function(text,'prepare',NEW_PREPARE);text=function(text,'check_sources',NEW_CHECK+EXTRA)
    text=replace(text,"            require(p['bootstrap_admission']['sha256']==PREVIOUS_SHA,'Prior functional admission before reversed-order sampling')","            require(p['bootstrap_admission']['sha256']==PREVIOUS_SHA,'Reviewed fixed new bank before sampling')\n            handoff_binding=None\n            if variant=='candidate':\n                require(len(results)==1 and results[0]['fresh_original50_reference_created'],'Completed new original50 before candidate')\n                handoff_snapshot,handoff=checked_handoff(p,budget);handoff_binding=handoff_snapshot['binding']\n                require(handoff['parent_pid']==os.getpid() and handoff['parent_native_birth_100ns']==birth,'Original same-owner reference custody')")
    text=replace(text,"nonce=nonce,variant=variant,command=command,protocol_binding=snapshot(NS+'/protocol_v1.json')['binding']))","nonce=nonce,variant=variant,command=command,reference_handoff_binding=handoff_binding,protocol_binding=snapshot(NS+'/protocol_v1.json')['binding']))")
    text=replace(text,"                case_end=clock.sample();qpc.require_domain(descriptor,case_end)","                require(result['model_hash_before']==result['model_hash_after']==p['encoder_sha256'] and result['optimizer_updates']==0 and not result['parameter_gradients_present'],'Actual unchanged complete encoder')\n                for key in ('output_binding','committed_binding'):require(snapshot(result[key]['path'],budget)['binding']==result[key],'Original generated bytes before custody')\n                require(close['physical_handle_closed'] and close['primary_failure'] is None and len(close['calls'])==8,'Physical original process closure')\n                case_end=clock.sample();qpc.require_domain(descriptor,case_end)")
    text=replace(text,"result['parent_case_scope']='before Popen through original process signal and checked physical handle close; excludes result read/next-case work and final shared Job close'","result['parent_case_scope']=p['parent_case_scope']")
    text=replace(text,"                result['parent_popen_close']=close;result['parent_process_signal_wait']=signal;results.append(result)","                result['parent_popen_close']=close;result['parent_process_signal_wait']=signal;results.append(result)\n                if variant=='reference':\n                    require(result['fresh_original50_reference_created'] and not result['original_full_chain_bitwise_replayed'],'New original50, no train replay claim')\n                    save('reference_handoff_v1.json',dict(status='PASS_FRESH_OPEN_VAL_REFERENCE_HANDOFF',seed=p['seed'],clips=p['clips'],parent_pid=os.getpid(),parent_native_birth_100ns=birth,protocol_binding=snapshot(NS+'/protocol_v1.json')['binding'],bank_binding=next(x['binding'] for x in p['materials'] if x['role']=='bank'),output_snapshot=snapshot(result['output_binding']['path'],budget),committed_snapshot=snapshot(result['committed_binding']['path'],budget),worker_result_snapshot=snapshot(NS+'/worker_reference_result.json',budget),physical_Popen_close=close,reference_parent_case_end_sample=case_end))")
    text=replace(text,"    old=np.load(ROOT/p['history_inputs']['50']['binding']['path'],allow_pickle=False)","    old=None\n    if variant=='candidate':\n        handoff_snapshot,handoff=checked_handoff(p,budget);require(handoff_snapshot['binding']==request['reference_handoff_binding'],'Original handoff bound into actual request')\n        require(handoff['parent_pid']==request['parent_pid'] and handoff['parent_native_birth_100ns']==request['owner_native_birth_100ns'],'Same actual parent reference custody')\n        old=np.load(ROOT/handoff['output_snapshot']['binding']['path'],allow_pickle=False);require(old.shape==(4,16,34,192) and old.dtype==np.float32,'Exact fresh reference dimensions')")
    text=replace(text,"        if variant=='reference':require(np.array_equal(generated,old[:,wi]),'Original E251 full window bitwise replay')\n        else:require(np.array_equal(generated[:,:,141:],old[:,wi,:,141:]),'Own-history expression equals original50 at every window')","        if variant=='candidate':require(np.array_equal(generated[:,:,141:],old[:,wi,:,141:]),'Own-history expression equals fresh new original50 at every window')")
    text=replace(text,"original_full_chain_bitwise_replayed=variant=='reference',expression_all_windows_bitwise_preserved=True,","original_full_chain_bitwise_replayed=False,fresh_original50_reference_created=variant=='reference',expression_all_windows_bitwise_preserved=variant=='candidate',")
    publish('assets/probe_e260_open_val_sampling_v1.py',text)
    scorer=(ROOT/'assets/score_e257_second_seed_v1.py').read_text('utf8').replace('logs/e257_second_seed_20261013','logs/e260_open_val_sampling_20261013').replace('assets/score_e257_second_seed_v1.py','assets/score_e260_open_val_sampling_v1.py').replace("'Frozen reversed order'","'Frozen fresh reference-first order'").replace('<=32<<20','<=8<<20')
    publish('assets/score_e260_open_val_sampling_v1.py',scorer)
    audit=(ROOT/'assets/audit_e257_second_seed_v1.py').read_text('utf8').replace('assets/probe_e257_second_seed_v1.py','assets/probe_e260_open_val_sampling_v1.py').replace('assets/audit_e257_second_seed_v1.py','assets/audit_e260_open_val_sampling_v1.py').replace('244123+wi',"p['seed']+wi")
    old="    original=np.load(ROOT/p['history_inputs']['50']['binding']['path'],allow_pickle=False);assert np.array_equal(windows['reference'],original) and np.array_equal(windows['candidate'][...,141:],original[...,141:])"
    audit=replace(audit,old,"    handoff_snapshot,handoff=r.checked_handoff(p);original=np.load(ROOT/handoff['output_snapshot']['binding']['path'],allow_pickle=False)\n    assert np.array_equal(windows['reference'],original) and np.array_equal(windows['candidate'][...,141:],original[...,141:])\n    assert a['results'][0]['fresh_original50_reference_created'] and not any(x['original_full_chain_bitwise_replayed'] for x in a['results'])\n    assert r.load('request_candidate.json')['reference_handoff_binding']==handoff_snapshot['binding']")
    audit=replace(audit,"    clarification=r.load('timing_scope_clarification_v1.json');r.verify(clarification['source_snapshot']);assert not clarification['tick_arithmetic_changed']\n    assert [x['variant'] for x in a['results']]==['candidate','reference']","    assert [x['variant'] for x in a['results']]==['reference','candidate']\n    assert all(x['parent_case_scope']==p['parent_case_scope'] for x in a['results'])")
    start=audit.index("    old=ast.parse(");end=audit.index("    baseline=r.load('preservation_v1.json')",start)
    audit=audit[:start]+"    assert r.sampling_core_AST('assets/probe_e257_second_seed_v1.py')==r.sampling_core_AST('assets/probe_e260_open_val_sampling_v1.py')\n"+audit[end:]
    audit=audit.replace("generation_worker_AST_unchanged=True,timing_scope_clarification_binding=r.snapshot(r.NS+'/timing_scope_clarification_v1.json')['binding'],original16_window_replay=True,","sampling_core_AST_unchanged=True,reference_handoff_binding=handoff_snapshot['binding'],fresh_original50_reference_created=True,old_train_replay_used=False,")
    publish('assets/audit_e260_open_val_sampling_v1.py',audit)
    print('Created fresh50 custody wrapper, same sampling core and scoring formulas')
if __name__=='__main__':main()
