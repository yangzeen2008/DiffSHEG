# -*- coding: utf-8 -*-
"""Close real branch prototype evidence; no standalone speedup or chain claim."""
from pathlib import Path
import base64,hashlib,importlib.util,json,re,subprocess
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e255_runner',ROOT/'assets/probe_e255_branch_prototype_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
NS=r.NS;OUT=r.OUT;RECORD='paper-workbench/records/2026-10-13-expression50-gesture25-prototype.md'
DOCS=(RECORD,'paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/decisions.md','paper-workbench/records/README.md','paper-workbench/DASHBOARD.md','PROGRESS.md','PAPER_WORKBENCH.md')
def bind(path):return r.snapshot(path)['binding']
def main():
    r.framework_free();p=r.load('protocol_v1.json');r.check_sources(p);audit=r.load('actual_self_review_v1.json');q=r.load('prototype_quality_v1.json');baseline=r.load('preservation_v1.json');actuals={mode:r.load(f'actual_{mode}_v1.json') for mode in ('cpu','gpu')}
    assert audit['status']=='PASS_AUTHOR_REAL_BRANCH_PROTOTYPE_AUDIT' and audit['blocking_findings']==[] and not audit['independent_review'] and audit['CPU_before_GPU_verified']
    assert q['status']=='COMPLETE_SINGLE_WINDOW_BRANCH_PROTOTYPE_SCORE' and len(q['case_rows'])==8 and q['original_expression_bitwise_preserved'] and not q['full_chain_quality_evaluated'] and not q['standalone_candidate_wall_cost_measured']
    for row in baseline['protected']+p['sources']+list(p['history_inputs'].values())+[audit['source_snapshot']]:r.verify(row)
    pids=[]
    for mode,a in actuals.items():
        assert a['status']=='PASS_BRANCH_PROTOTYPE_'+mode.upper() and a['errors']==[] and len(a['results'])==1
        profile=p['profiles'][mode];result=a['results'][0];assert result['actual_counts']==profile['expected_counts'] and result['model_hash_before']==result['model_hash_after']==p['encoder_sha256'] and result['optimizer_updates']==0 and not result['parameter_gradients_present']
        assert result['bitwise_equal_grid'] and result['bitwise_original_expression_in_candidate'] and result['full_all50_equivalence']==(mode=='gpu') and result['CUDA_context_initialized']==(mode=='gpu')
        assert a['outer_elapsed_seconds']<profile['owner_seconds'] and a['peak_tree_rss_bytes']<p['host_rss_bytes']
        close=result['parent_popen_close'];assert close['physical_handle_closed'] and close['primary_failure'] is None
        cleanup=a['owned_cleanup'];assert cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['job_close']['return_value']==1 and cleanup['failure_facts']==[]
        for b in result['bindings'].values():assert bind(b['path'])==b
        pids += [a['parent_pid'],result['pid']]
    assert actuals['gpu']['results'][0]['whole_worker_cuda_peaks']['allocated']<p['cuda_allocated_bytes']
    assert all(isinstance(x,int) and x>0 for x in pids)
    command='$taskIds=@('+','.join(str(x) for x in pids)+'); $found=@(Get-CimInstance Win32_Process | Where-Object {$_.ProcessId -in $taskIds} | Select-Object ProcessId,Name); ConvertTo-Json -InputObject $found -Compress'
    live=subprocess.run(['powershell','-NoProfile','-Command',command],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30);assert live.returncode==0 and json.loads(live.stdout)==[]
    process=r.save('process_exit_observation_v1.json',dict(query='CIM original CPU/GPU parent and worker IDs',pids=pids,matching_live_processes=[],returncode=live.returncode,stdout_base64=base64.b64encode(live.stdout).decode('ascii'),stderr_base64=base64.b64encode(live.stderr).decode('ascii'),stdout_sha256=hashlib.sha256(live.stdout).hexdigest(),stderr_sha256=hashlib.sha256(live.stderr).hexdigest(),supplements_original_handle_and_Job_proof=True))
    thesis=bind('article/thesis_draft.md');assert thesis['bytes']==88504 and thesis['sha256']=='35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a'
    cli_path='logs/e255_workbench_cli_raw_20261013.json';cli=json.loads((ROOT/cli_path).read_bytes());assert [x['exit_code'] for x in cli]==[0,0,1]
    assert '27 open / 226 done' in cli[1]['stdout_text'] and 'broken links     : 0' in cli[1]['stdout_text'] and 'manuscript flags : 0' in cli[1]['stdout_text']
    assert cli[2]['stdout_text'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks']
    for item in cli:
        assert item['attempts']==1
        for kind in ('stdout','stderr'):
            raw=base64.b64decode(item[kind+'_base64'],validate=True);assert len(raw)==item[kind+'_bytes'] and hashlib.sha256(raw).hexdigest()==item[kind+'_sha256']
    design=r.load('next_own_history_design_v1.json');assert not design['authority_issued'] and not design['execution_ready'] and design['windows']==16 and design['expected_counts']['candidate']==dict(joint=0,audio=3216,expression=3216,gesture=1600)
    dash=ROOT/'paper-workbench/DASHBOARD.md';text=dash.read_text('utf8');next_='冻结原50与表情50/姿态25候选的16窗完整自身历史公平成本/质量对照，各新进程且不共享缓存；仅设计，默认50、训练NO_GO。'
    text=re.sub(r'(?m)^1\. .*$', '1. '+next_,text,count=1);i=text.index('\n')+1
    text=text[:i]+'\n> **当前E255真实分支原型**：全50步逐位回放，四片单窗候选表情逐位保持；姿态调用200→100，表情/音频201次。尚未测独立成本或完整自身历史链，不宣称加速准入。见[R097](records/2026-10-13-expression50-gesture25-prototype.md)。\n'+text[i:];dash.write_bytes(text.encode('utf8'))
    with (ROOT/RECORD).open('ab') as f:f.write('\n\n工作台update/status/check --strict各一次，退出码0/0/1；27开放/226完成、正文标记0、断链0。strict仅现有缺致谢与开放任务；原stdout/stderr、Base64与SHA保留。1759份旧原件raw SHA/id5保持、八份最终文档绑定，作者自检非独立评审。CIM核对两parent和两worker均无存活进程，补充原物理Popen/Job关闭证据。\n'.encode('utf8'))
    docs=[bind(path) for path in DOCS]
    wb=r.save('workbench_check_v1.json',dict(commands=cli,command_evidence_binding=bind(cli_path),documentation_bindings=docs,independent_review=False))
    docreview=r.save('documentation_self_review_v1.json',dict(status='PASS_REAL_BRANCH_PROTOTYPE_DOCUMENTATION',author_is_reviewer=True,independent_review=False,blocking_findings=[],documentation_bindings=docs,CPU_actual_binding=bind(NS+'/actual_cpu_v1.json'),GPU_actual_binding=bind(NS+'/actual_gpu_v1.json'),quality_binding=bind(NS+'/prototype_quality_v1.json'),workbench_binding=wb,process_exit_binding=process,CPU_partial_and_GPU_full_replay_distinguished=True,no_standalone_speedup_claim=True,no_complete_history_quality_claim=True,no_novelty_claim=True,formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO'))
    names={'preservation_v1.json','protocol_v1.json','prototype_quality_v1.json','actual_self_review_v1.json','next_own_history_design_v1.json','process_exit_observation_v1.json','workbench_check_v1.json','documentation_self_review_v1.json'}
    for mode in ('cpu','gpu'):names|={f'actual_{mode}_v1.json',f'run_consumed_{mode}_v1.json',f'request_{mode}.json',f'worker_{mode}_result.json',f'worker_{mode}_stdout.txt',f'worker_{mode}_stderr.txt',f'reference_{mode}.npy',f'equal_{mode}.npy',f'candidate_{mode}.npy'}
    assert len(names)==26 and {x.name for x in OUT.iterdir()}==names
    extra=['assets/audit_e255_branch_prototype_v1.py','assets/document_e255_branch_prototype_v1.py','assets/finalize_e255_branch_prototype_v1.py']
    for path in extra:compile((ROOT/path).read_bytes(),str(ROOT/path),'exec',dont_inherit=True)
    final=r.save('final_receipt_v1.json',dict(status='COMPLETE_REAL_BRANCH_PROTOTYPE_REPLAY_ARCHIVE',CPU_runtime_result=actuals['cpu']['status'],GPU_runtime_result=actuals['gpu']['status'],quality_result=q['status'],archive_complete=True,artifact_bindings=[bind(x.relative_to(ROOT).as_posix()) for x in sorted(OUT.iterdir())],documentation_bindings=docs,source_snapshots=p['sources']+[r.snapshot(path) for path in extra],previous=p['previous'],protected_files=len(baseline['protected']),protected_raw_and_id5_unchanged=True,formal_thesis_body=thesis,independent_review=False,real_head_calls=dict(CPU=54,GPU=1302),joint_forward_calls=dict(CPU=8,GPU=200),optimizer_updates=0,training_authorized=False,quality='EVALUATED_OPEN_DEVELOPMENT_ONLY',formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO',default_solver='RK4/50',full_all50_replay_verified=True,candidate_single_window_expression_preserved=True,standalone_cost_and_full_chain_pending=True,next_design_only=True,documentation_review_binding=docreview))
    assert {x.name for x in OUT.iterdir()}==names|{'final_receipt_v1.json'}
    print(json.dumps(dict(status='COMPLETE_REAL_BRANCH_PROTOTYPE_REPLAY_ARCHIVE',final_binding=final,members=len(names)+1,protected_files=len(baseline['protected']))))
if __name__=='__main__':main()
