# -*- coding: utf-8 -*-
"""Close the bounded real local-history intervention, preserving prior evidence."""
from pathlib import Path
import base64,hashlib,importlib.util,json,re,subprocess
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e253_runner',ROOT/'assets/probe_e253_cross_history_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
NS=r.NS;OUT=r.OUT;RECORD='paper-workbench/records/2026-10-13-local-cross-history.md'
DOCS=(RECORD,'paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/decisions.md','paper-workbench/records/README.md','paper-workbench/DASHBOARD.md','PROGRESS.md','PAPER_WORKBENCH.md')
def bind(path):return r.snapshot(path)['binding']
def main():
    r.framework_free();p=r.load('protocol_v1.json');a=r.load('actual_outcome_v1.json');q=r.load('cross_history_metrics_v1.json');audit=r.load('actual_self_review_v1.json');baseline=r.load('preservation_v1.json')
    assert a['status']=='PASS_CROSS_HISTORY_GENERATION' and a['errors']==[] and a['field_calls']==600 and len(a['results'])==4
    assert audit['status']=='PASS_AUTHOR_REAL_CROSS_HISTORY_EVIDENCE_AUDIT' and audit['blocking_findings']==[] and not audit['independent_review']
    assert audit['actual_binding']==bind(NS+'/actual_outcome_v1.json') and audit['quality_binding']==bind(NS+'/cross_history_metrics_v1.json')
    assert q['status']=='COMPLETE_LOCAL_CROSS_HISTORY_DESCRIPTIVE_SCORE' and len(q['cell_rows'])==16 and len(q['contrast_rows'])==8 and q['all_four_clips_retained'] and q['diagonal_scores_replayed']
    assert a['outer_elapsed_seconds']<p['owner_seconds'] and a['peak_tree_rss_bytes']<p['host_rss_bytes'] and p['owner_seconds']==180 and p['worker_seconds']==60 and p['watchdog_seconds']==75 and p['cleanup_seconds']==2
    for row in baseline['protected']+p['sources']+list(p['history_inputs'].values())+[audit['source_snapshot']]:r.verify(row)
    for result in a['results']:
        assert result['model_hash_before']==result['model_hash_after']==p['encoder_sha256'] and result['optimizer_updates']==0 and not result['parameter_gradients_present']
        assert bind(result['output_binding']['path'])==result['output_binding'] and result['whole_worker_cuda_peaks']['cuda_allocated_bytes']<p['cuda_allocated_bytes']
        assert result['parent_popen_close']['physical_handle_closed'] and result['parent_popen_close']['primary_failure'] is None
    assert all(x['diagonal_bitwise_verified'] for x in a['results'][:2])
    cleanup=a['owned_cleanup'];assert cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['job_close']['return_value']==1 and cleanup['failure_facts']==[]
    thesis=bind('article/thesis_draft.md');assert thesis['bytes']==88504 and thesis['sha256']=='35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a'
    pids=[a['parent_pid']]+[x['pid'] for x in a['results']];assert all(isinstance(x,int) and x>0 for x in pids)
    command='$taskIds=@('+','.join(str(x) for x in pids)+'); $found=@(Get-CimInstance Win32_Process | Where-Object {$_.ProcessId -in $taskIds} | Select-Object ProcessId,Name); ConvertTo-Json -InputObject $found -Compress'
    live=subprocess.run(['powershell','-NoProfile','-Command',command],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
    assert live.returncode==0 and json.loads(live.stdout)==[]
    process=r.save('process_exit_observation_v1.json',dict(query='current CIM Win32_Process selected parent and worker IDs',pids=pids,matching_live_processes=[],returncode=live.returncode,stdout_base64=base64.b64encode(live.stdout).decode('ascii'),stderr_base64=base64.b64encode(live.stderr).decode('ascii'),stdout_sha256=hashlib.sha256(live.stdout).hexdigest(),stderr_sha256=hashlib.sha256(live.stderr).hexdigest(),PID_query_supplements_original_physical_handle_and_Job_proof=True))
    cli_path='logs/e253_workbench_cli_raw_20261013.json';cli=json.loads((ROOT/cli_path).read_bytes());assert [x['exit_code'] for x in cli]==[0,0,1]
    assert '27 open / 224 done' in cli[1]['stdout_text'] and 'broken links     : 0' in cli[1]['stdout_text'] and 'manuscript flags : 0' in cli[1]['stdout_text']
    assert cli[2]['stdout_text'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks']
    for item in cli:
        assert item['attempts']==1
        for kind in ('stdout','stderr'):
            raw=base64.b64decode(item[kind+'_base64'],validate=True);assert len(raw)==item[kind+'_bytes'] and hashlib.sha256(raw).hexdigest()==item[kind+'_sha256']
    design=r.load('next_modality_history_design_v1.json');assert design['expected_field_calls']==400 and not design['authority_issued'] and not design['execution_ready']
    dash=ROOT/'paper-workbench/DASHBOARD.md';text=dash.read_text('utf8');next_='固定25步拆分姿态/表情历史的2×2局部诊断，先逐位复现联合历史角点；仅拟议，默认50、训练NO_GO。'
    text=re.sub(r'(?m)^1\. .*$', '1. '+next_,text,count=1);i=text.index('\n')+1
    text=text[:i]+'\n> **当前E253真实局部干预**：600次场调用/更新0，两个对角逐位复现。Solomon 25/H50嘴RMSE0.13283，50/H25仍0.16329；所选窗口主要跟随输入历史，未推广整链。见[R095](records/2026-10-13-local-cross-history.md)。\n'+text[i:];dash.write_bytes(text.encode('utf8'))
    with (ROOT/RECORD).open('ab') as f:f.write('\n\n工作台update/status/check --strict各一次，退出码0/0/1；27开放/224完成、正文标记0、断链0。strict仅现有缺致谢与开放任务；原stdout/stderr、Base64与SHA保留。1675份历史原件raw SHA/id5不变、八份最终文档绑定，作者自检非独立评审；原物理资源关闭证据与当前CIM进程退出观测一并归档。\n'.encode('utf8'))
    docs=[bind(path) for path in DOCS]
    wb=r.save('workbench_check_v1.json',dict(commands=cli,command_evidence_binding=bind(cli_path),documentation_bindings=docs,independent_review=False))
    docreview=r.save('documentation_self_review_v1.json',dict(status='PASS_LOCAL_HISTORY_INTERVENTION_DOCUMENTATION',author_is_reviewer=True,independent_review=False,blocking_findings=[],documentation_bindings=docs,actual_binding=bind(NS+'/actual_outcome_v1.json'),quality_binding=bind(NS+'/cross_history_metrics_v1.json'),workbench_binding=wb,process_exit_binding=process,local_joint_history_intervention_only=True,whole_chain_causal_claim_made=False,formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO'))
    names={'preservation_v1.json','protocol_v1.json','run_consumed_v1.json','actual_outcome_v1.json','cross_history_metrics_v1.json','actual_self_review_v1.json','next_modality_history_design_v1.json','process_exit_observation_v1.json','workbench_check_v1.json','documentation_self_review_v1.json'}
    for label in ('50_50','25_25','25_50','50_25'):
        names|={f'request_{label}.json',f'worker_{label}_result.json',f'worker_{label}_stdout.txt',f'worker_{label}_stderr.txt',f'cell_observation_{label}.json',f'generated_{label}.npy'}
    assert len(names)==34 and {x.name for x in OUT.iterdir()}==names
    extra=['assets/audit_e253_cross_history_v1.py','assets/document_e253_cross_history_v1.py','assets/finalize_e253_cross_history_v1.py']
    for path in extra:compile((ROOT/path).read_bytes(),str(ROOT/path),'exec',dont_inherit=True)
    final=r.save('final_receipt_v1.json',dict(status='COMPLETE_REAL_LOCAL_CROSS_HISTORY_ARCHIVE',runtime_result=a['status'],quality_result=q['status'],archive_complete=True,actual_binding=bind(NS+'/actual_outcome_v1.json'),quality_binding=bind(NS+'/cross_history_metrics_v1.json'),actual_self_review_binding=bind(NS+'/actual_self_review_v1.json'),documentation_self_review_binding=docreview,artifact_bindings=[bind(x.relative_to(ROOT).as_posix()) for x in sorted(OUT.iterdir())],documentation_bindings=docs,source_snapshots=p['sources']+[r.snapshot(path) for path in extra],previous=p['previous'],protected_files=len(baseline['protected']),protected_raw_and_id5_unchanged=True,formal_thesis_body=thesis,independent_review=False,actual_field_calls=600,optimizer_updates=0,training_authorized=False,quality='EVALUATED_OPEN_DEVELOPMENT_ONLY',formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO',default_solver='RK4/50',next_design_only=True))
    assert {x.name for x in OUT.iterdir()}==names|{'final_receipt_v1.json'}
    print(json.dumps(dict(status='COMPLETE_REAL_LOCAL_CROSS_HISTORY_ARCHIVE',final_binding=final,members=len(names)+1,protected_files=len(baseline['protected']))))
if __name__=='__main__':main()
