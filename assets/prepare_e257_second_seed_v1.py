"""Keep E256 worker/candidate intact, reverse order and add parent case endpoints."""
from pathlib import Path
import ast
ROOT=Path(__file__).absolute().parents[1]
def function(text,name,body):
    n=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name);lines=text.splitlines(keepends=True);lines[n.lineno-1:n.end_lineno]=[body+'\n'];return ''.join(lines)
def main():
    original=(ROOT/'assets/probe_e256_own_history_branch_v1.py').read_text('utf8');text=original
    text=text.replace('assets/probe_e256_own_history_branch_v1.py','assets/probe_e257_second_seed_v1.py').replace("NS='logs/e256_own_history_branch_20261013'","NS='logs/e257_second_seed_20261013'")
    text=text.replace("PREVIOUS='logs/e255_branch_prototype_20261013/final_receipt_v1.json'","PREVIOUS='logs/e256_own_history_branch_20261013/final_receipt_v1.json'").replace("PREVIOUS_SHA='0db5794a8c42be285b7a977442d79a4ad5dc636b98c091cf8992111c6a8d6016'","PREVIOUS_SHA='cde16b25f92ac7d968d39249a241dfd0c9386c13805bc87593d29ac77499c8e4'")
    text=text.replace('SEED=144123','SEED=244123').replace("'assets/prepare_e256_own_history_branch_v1.py','assets/score_e256_own_history_branch_v1.py'","'assets/prepare_e257_second_seed_v1.py','assets/score_e257_second_seed_v1.py'")
    text=function(text,'prepare','''def prepare():
    framework_free();require(not OUT.exists(),'Fresh reversed second-seed namespace');old=snapshot(PREVIOUS);require(old['binding']['sha256']==PREVIOUS_SHA,'Pinned complete E256 archive')
    final=json.loads((ROOT/PREVIOUS).read_bytes());require(final['runtime_result']=='PASS_STANDALONE_OWN_HISTORY_BRANCH_PAIR' and final['complete_own_history_expression_bitwise_preserved'],'Existing functional admission of unchanged candidate')
    baseline=json.loads((ROOT/'logs/e256_own_history_branch_20261013/preservation_v1.json').read_bytes());rows={row['binding']['path']:row for row in baseline['protected']+final['source_snapshots']}
    record=next(b for b in final['documentation_bindings'] if b['path'].endswith('/2026-10-13-branch-own-history-cost-quality.md'))
    for b in final['artifact_bindings']+[old['binding'],record,final['formal_thesis_body']]:
        row=snapshot(b['path']);require(row['binding']==b,'Original prior evidence');rows[b['path']]=row
    for row in rows.values():verify(row)
    prior=json.loads((ROOT/'logs/e256_own_history_branch_20261013/protocol_v1.json').read_bytes());design=json.loads((ROOT/'logs/e256_own_history_branch_20261013/next_second_seed_design_v1.json').read_bytes())
    require(design['seed']==244123 and design['order']==['candidate','reference'] and not design['candidate_implementation_changed'],'Original second-seed reverse-order design')
    materials=prior['materials'];histories=dict(prior['history_inputs']);histories['50']=snapshot(design['reference_path'])
    e251=json.loads((ROOT/'logs/e251_self_history_quality_20261013/actual_outcome_v1.json').read_bytes());binding=next(x['output_binding'] for x in e251['results'] if x['seed']==244123 and x['steps']==50);require(histories['50']['binding']==binding,'Original second-seed full50 output')
    for row in materials+list(histories.values()):verify(dict(binding=row['binding'],identity=row['identity']))
    sources={row['binding']['path']:row for row in prior['sources']}
    for path in HELPERS:sources[path]=snapshot(path)
    sources=[sources[k] for k in sorted(sources)];require(len(sources)<=128 and sum(x['binding']['bytes'] for x in sources)<=16<<20,'Original source cap')
    for row in sources:verify(row);compile((ROOT/row['binding']['path']).read_bytes(),str(ROOT/row['binding']['path']),'exec',dont_inherit=True)
    old_tree=ast.parse((ROOT/'assets/probe_e256_own_history_branch_v1.py').read_bytes());new_tree=ast.parse((ROOT/SOURCE).read_bytes())
    node=lambda t:next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='worker')
    require(ast.dump(node(old_tree),include_attributes=False)==ast.dump(node(new_tree),include_attributes=False),'Actual generation worker implementation unchanged')
    OUT.mkdir();save('preservation_v1.json',dict(protected=[rows[k] for k in sorted(rows)],previous=old['binding']))
    p=copy.deepcopy(prior);p.update(schema='E257_REVERSED_SECOND_SEED_OWN_HISTORY_BRANCH_V1',sources=sources,materials=materials,history_inputs=histories,previous=old['binding'],order=['candidate','reference'],seed=244123,second_seed_reversed_order=True,parent_case_endpoints=True,
        candidate_code_changed=False,worker_AST_identical=True,bootstrap_admission=old['binding'],bootstrap_reason='E256 complete original replay and candidate exact expression already verified; fresh baseline may follow candidate')
    print(json.dumps(dict(status='PREPARED_REVERSED_SECOND_SEED',binding=save('protocol_v1.json',p),protected_files=len(rows))))''')
    text=function(text,'check_sources','''def check_sources(p):
    for row in p['sources']:verify(row)
    require(p['order']==['candidate','reference'] and p['seed']==244123 and p['windows']==16 and p['worker_AST_identical'] and not p['candidate_code_changed'] and p['cases']['reference']['expected_counts']==dict(joint=3200,audio=3200,expression=3200,gesture=3200) and p['cases']['candidate']['expected_counts']==dict(joint=0,audio=3216,expression=3216,gesture=1600),'Frozen unchanged second-seed reversed pair')''')
    text=text.replace("            if variant=='candidate':require(len(results)==1 and results[0]['original_full_chain_bitwise_replayed'],'Original chain before candidate')", "            require(p['bootstrap_admission']['sha256']==PREVIOUS_SHA,'Prior functional admission before reversed-order sampling')")
    text=text.replace("                result['parent_popen_close']=close;result['parent_process_signal_wait']=signal;results.append(result)","                case_end=clock.sample();qpc.require_domain(descriptor,case_end)\n                result['parent_case_start_sample']=case_start;result['parent_case_end_sample']=case_end;result['parent_case_ticks']=case_end['tick']-case_start['tick'];result['parent_case_seconds']=result['parent_case_ticks']/descriptor['frequency_hz'];result['parent_case_scope']='before Popen through original process signal and checked physical handle close; excludes result read/next-case work and final shared Job close'\n                result['parent_popen_close']=close;result['parent_process_signal_wait']=signal;results.append(result)")
    target=ROOT/'assets/probe_e257_second_seed_v1.py';assert not target.exists();compile(text,str(target),'exec',dont_inherit=True)
    assert ast.dump(next(n for n in ast.parse(original).body if isinstance(n,ast.FunctionDef) and n.name=='worker'),include_attributes=False)==ast.dump(next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='worker'),include_attributes=False)
    with target.open('xb') as f:f.write(text.encode('utf8'))
    quality=(ROOT/'assets/score_e256_own_history_branch_v1.py').read_text('utf8').replace('logs/e256_own_history_branch_20261013','logs/e257_second_seed_20261013').replace('assets/score_e256_own_history_branch_v1.py','assets/score_e257_second_seed_v1.py')
    quality=quality.replace("reference,candidate=actual['results'];require(reference['variant']=='reference' and candidate['variant']=='candidate','Frozen order')", "require([x['variant'] for x in actual['results']]==p['order'],'Frozen reversed order');reference=next(x for x in actual['results'] if x['variant']=='reference');candidate=next(x for x in actual['results'] if x['variant']=='candidate')")
    quality=quality.replace('GT_reused_across_seeds=True','GT_reused_across_seeds=False,GT_reused_across_variants=True')
    qt=ROOT/'assets/score_e257_second_seed_v1.py';assert not qt.exists();compile(quality,str(qt),'exec',dont_inherit=True)
    with qt.open('xb') as f:f.write(quality.encode('utf8'))
    print('Created reversed parent timing harness and scorer; generation worker AST unchanged')
if __name__=='__main__':main()
