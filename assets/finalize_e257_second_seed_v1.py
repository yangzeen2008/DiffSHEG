# -*- coding: utf-8 -*-
"""Close the second-seed replication archive without running a model."""
from pathlib import Path
import base64,hashlib,importlib.util,json,re,subprocess
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e257_runner',ROOT/'assets/probe_e257_second_seed_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
NS=r.NS;OUT=r.OUT;RECORD='paper-workbench/records/2026-10-13-branch-second-seed-replication.md'
DOCS=(RECORD,'paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/decisions.md','paper-workbench/records/README.md','paper-workbench/DASHBOARD.md','PROGRESS.md','PAPER_WORKBENCH.md')
def bind(path):return r.snapshot(path)['binding']
def main():
    r.framework_free();p=r.load('protocol_v1.json');r.check_sources(p)
    a=r.load('actual_outcome_v1.json');q=r.load('quality_metrics_v1.json');audit=r.load('actual_self_review_v1.json');baseline=r.load('preservation_v1.json')
    s=r.load('two_seed_summary_v1.json');inventory=r.load('open_validation_input_inventory_v1.json');clarification=r.load('timing_scope_clarification_v1.json')
    assert a['status']=='PASS_STANDALONE_OWN_HISTORY_BRANCH_PAIR' and a['errors']==[] and a['actual_counts']==dict(joint=3200,audio=6416,expression=6416,gesture=4800)
    assert len(baseline['protected'])==1829 and [x['variant'] for x in a['results']]==['candidate','reference']
    assert audit['status']=='PASS_AUTHOR_COMPLETE_BRANCH_PAIR_AUDIT' and audit['blocking_findings']==[] and not audit['independent_review'] and len(audit['alternative_formula_rows'])==30
    assert audit['parent_case_endpoints_verified'] and audit['generation_worker_AST_unchanged'] and audit['original16_window_replay'] and audit['complete_candidate_expression_bitwise_preserved']
    assert audit['actual_binding']==bind(NS+'/actual_outcome_v1.json') and audit['quality_binding']==bind(NS+'/quality_metrics_v1.json') and audit['timing_scope_clarification_binding']==bind(NS+'/timing_scope_clarification_v1.json')
    assert q['status']=='COMPLETE_DEVELOPMENT_DESCRIPTIVE_QUALITY_SCORE' and len(q['case_rows'])==24 and len(q['aggregate_rows'])==6 and q['complete_expression_bitwise_equal']
    assert q['support']['seeds']==1 and q['support']['GT_reused_across_variants'] and not q['support']['GT_reused_across_seeds']
    for row in baseline['protected']+p['sources']+list(p['history_inputs'].values())+[audit['source_snapshot'],s['source_snapshot'],inventory['source_snapshot'],clarification['source_snapshot']]+s['input_snapshots']+inventory['input_snapshots']:r.verify(row)
    assert not clarification['tick_arithmetic_changed']
    assert s['status']=='COMPLETE_TWO_SEED_REVERSED_ORDER_SYNTHESIS' and s['retained_case_row_count']==48 and len(s['aggregate_rows'])==6 and s['complete_expression_bitwise_preserved_both_seeds']
    assert s['seed_and_order_changed_together'] and s['no_order_bias_elimination_claim'] and s['no_confidence_interval'] and s['support']['seeds']==2 and s['support']['unique_GT_frames']==720
    assert s['figure_binding']==bind(NS+'/paired_cost_quality_v1.png')
    for row in s['case_row_references']:
        assert row['row_indices']==list(range(24)) and row['quality_binding']==bind(row['quality_binding']['path'])
    assert inventory['train_clip_count']==416 and inventory['val_clip_count']==52 and inventory['train_val_clip_id_overlap']==[] and inventory['val_audio_sample_count']==4609 and inventory['stats_manifest_file_hashes_equal']
    assert not any(inventory[k] for k in ('cache_arrays_decoded','generated_or_sealed_outputs_read','raw_GT_decoded','per_clip_source_and_alignment_audit_complete','validation_bank_prepared'))
    assert a['outer_elapsed_seconds']<p['owner_seconds'] and a['peak_tree_rss_bytes']<p['host_rss_bytes']
    results={x['variant']:x for x in a['results']};assert results['reference']['original_full_chain_bitwise_replayed'] and all(x['expression_all_windows_bitwise_preserved'] for x in a['results'])
    pids=[a['parent_pid']];descriptor=a['owner_descriptor']
    for x in a['results']:
        assert x['completed_windows']==16 and x['actual_counts']==p['cases'][x['variant']]['expected_counts'] and x['model_hash_before']==x['model_hash_after']==p['encoder_sha256'] and x['optimizer_updates']==0 and not x['parameter_gradients_present']
        assert x['sampling_ticks']==sum(row['sampling_ticks'] for row in x['window_intervals']) and x['whole_worker_cuda_peaks']['allocated']<p['cuda_allocated_bytes']
        assert x['parent_popen_close']['physical_handle_closed'] and x['parent_popen_close']['primary_failure'] is None and len(x['parent_popen_close']['calls'])==8
        st,en=x['parent_case_start_sample'],x['parent_case_end_sample']
        assert st['tick']<x['chain_start_sample']['tick']<x['chain_end_sample']['tick']<en['tick']<descriptor['owner_deadline_tick']
        assert x['parent_case_ticks']==en['tick']-st['tick'] and x['parent_case_seconds']==x['parent_case_ticks']/descriptor['frequency_hz']
        assert all(st[k]==en[k]==descriptor[k] for k in ('backend','host_id','boot_id','frequency_hz')) and st==r.load('request_'+x['variant']+'.json')['case_start_sample']
        for key in ('output_binding','committed_binding'):assert bind(x[key]['path'])==x[key]
        pids.append(x['pid'])
    assert a['results'][0]['parent_case_end_sample']['tick']<a['results'][1]['parent_case_start_sample']['tick']
    cleanup=a['owned_cleanup'];assert cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['job_close']['return_value']==1 and cleanup['failure_facts']==[]
    assert all(isinstance(x,int) and x>0 for x in pids)
    command='$taskIds=@('+','.join(str(x) for x in pids)+'); $found=@(Get-CimInstance Win32_Process | Where-Object {$_.ProcessId -in $taskIds} | Select-Object ProcessId,Name); ConvertTo-Json -InputObject $found -Compress'
    live=subprocess.run(['powershell','-NoProfile','-Command',command],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30);assert live.returncode==0 and json.loads(live.stdout)==[]
    process=r.save('process_exit_observation_v1.json',dict(query='CIM original parent and two worker IDs',pids=pids,matching_live_processes=[],returncode=live.returncode,stdout_base64=base64.b64encode(live.stdout).decode('ascii'),stderr_base64=base64.b64encode(live.stderr).decode('ascii'),stdout_sha256=hashlib.sha256(live.stdout).hexdigest(),stderr_sha256=hashlib.sha256(live.stderr).hexdigest(),supplements_original_handle_and_Job_proof=True))
    thesis=bind('article/thesis_draft.md');assert thesis['bytes']==88504 and thesis['sha256']=='35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a'
    cli_path='logs/e257_workbench_cli_raw_20261013.json';cli=json.loads((ROOT/cli_path).read_bytes());assert [x['exit_code'] for x in cli]==[0,0,1]
    assert '27 open / 228 done' in cli[1]['stdout_text'] and 'broken links     : 0' in cli[1]['stdout_text'] and 'manuscript flags : 0' in cli[1]['stdout_text']
    assert cli[2]['stdout_text'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks']
    for item in cli:
        assert item['attempts']==1
        for kind in ('stdout','stderr'):
            raw=base64.b64decode(item[kind+'_base64'],validate=True);assert len(raw)==item[kind+'_bytes'] and hashlib.sha256(raw).hexdigest()==item[kind+'_sha256'] and raw.decode('utf8','replace')==item[kind+'_text']
    design=r.load('next_open_val_input_audit_v1.json');assert design['status']=='PROPOSED_CPU_OPEN_VAL_INPUT_AUDIT' and design['input_inventory_binding']==bind(NS+'/open_validation_input_inventory_v1.json') and not design['validation_bank_prepared'] and not design['GPU_execution_ready'] and not design['authority_issued']
    reference,candidate=results['reference'],results['candidate'];ratio=reference['sampling_seconds']/candidate['sampling_seconds'];saving=100*(1-candidate['sampling_seconds']/reference['sampling_seconds']);parent_saving=100*(1-candidate['parent_case_seconds']/reference['parent_case_seconds'])
    dash=ROOT/'paper-workbench/DASHBOARD.md';text=dash.read_text('utf8');next_='CPU核对开放val输入来源、缓存身份与原BVH/face/audio时间对齐，以及此前val选模历史，再冻结开发评价协议；未准备val bank/未启动val GPU，默认50/训练NO_GO。'
    text=re.sub(r'(?m)^1\. .*$', '1. '+next_,text,count=1);i=text.index('\n')+1
    text=text[:i]+f'\n> **当前E257第二种子反向顺序复现**：采样101.17→76.20秒（减少{saving:.2f}%），parent case116.94→92.06秒（减少{parent_saving:.2f}%）；两种子完整表情逐位保持，合并手臂误差+0.158%。四条已见train片段、种子/顺序共同变化，无CI/正式非劣；下一项开放val输入审查。见[R099](records/2026-10-13-branch-second-seed-replication.md)。\n'+text[i:];dash.write_bytes(text.encode('utf8'))
    with (ROOT/RECORD).open('ab') as f:f.write('\n\n工作台update/status/check --strict各一次，退出码0/0/1；27开放/228完成、正文标记0、断链0。strict仅现有缺致谢与开放任务；原stdout/stderr、Base64与SHA保留。1829份旧原件raw SHA/id5保持，八份最终文档绑定，作者自检非独立评审。CIM核对parent与两worker均无存活进程，补充原物理Popen/Job关闭证据。\n'.encode('utf8'))
    docs=[bind(path) for path in DOCS]
    wb=r.save('workbench_check_v1.json',dict(commands=cli,command_evidence_binding=bind(cli_path),documentation_bindings=docs,independent_review=False))
    docreview=r.save('documentation_self_review_v1.json',dict(status='PASS_SECOND_SEED_REPLICATION_DOCUMENTATION',author_is_reviewer=True,independent_review=False,blocking_findings=[],documentation_bindings=docs,actual_binding=bind(NS+'/actual_outcome_v1.json'),quality_binding=bind(NS+'/quality_metrics_v1.json'),two_seed_summary_binding=bind(NS+'/two_seed_summary_v1.json'),workbench_binding=wb,process_exit_binding=process,seed_and_order_changed_together_disclosed=True,cache_in_sampler_timing=True,parent_case_includes_result_read_validation=True,no_first_seed_parent_cost_constructed=True,formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO'))
    names={'preservation_v1.json','protocol_v1.json','run_consumed_v1.json','actual_outcome_v1.json','timing_scope_clarification_v1.json','quality_metrics_v1.json','actual_self_review_v1.json','paired_cost_quality_v1.png','two_seed_summary_v1.json','open_validation_input_inventory_v1.json','next_open_val_input_audit_v1.json','process_exit_observation_v1.json','workbench_check_v1.json','documentation_self_review_v1.json'}
    for variant in ('reference','candidate'):names|={f'request_{variant}.json',f'worker_{variant}_result.json',f'worker_{variant}_stdout.txt',f'worker_{variant}_stderr.txt',f'generated_{variant}.npy',f'committed_{variant}.npy',f'windows_{variant}.jsonl'}
    assert len(names)==28 and {x.name for x in OUT.iterdir()}==names
    extra=['assets/prepare_e257_audit_v1.py','assets/audit_e257_second_seed_v1.py','assets/summarize_e257_two_seed_v1.py','assets/inventory_e257_validation_inputs_v1.py','assets/document_e257_second_seed_v1.py','assets/finalize_e257_second_seed_v1.py']
    for path in extra:compile((ROOT/path).read_bytes(),str(ROOT/path),'exec',dont_inherit=True)
    final=r.save('final_receipt_v1.json',dict(status='COMPLETE_SECOND_SEED_BRANCH_REPLICATION_ARCHIVE',runtime_result=a['status'],quality_result=q['status'],archive_complete=True,artifact_bindings=[bind(x.relative_to(ROOT).as_posix()) for x in sorted(OUT.iterdir())],documentation_bindings=docs,source_snapshots=p['sources']+[r.snapshot(path) for path in extra],previous=p['previous'],protected_files=len(baseline['protected']),protected_raw_and_id5_unchanged=True,formal_thesis_body=thesis,independent_review=False,actual_counts=a['actual_counts'],real_head_calls_this_pair=17632,optimizer_updates=0,training_authorized=False,complete_own_history_expression_bitwise_preserved_both_seeds=True,observed_sampling_reference_over_candidate=ratio,observed_sampling_cost_reduction_percent=saving,observed_parent_case_cost_reduction_percent=parent_saving,parent_case_scope_clarification_binding=bind(NS+'/timing_scope_clarification_v1.json'),two_seed_summary_binding=bind(NS+'/two_seed_summary_v1.json'),quality='EVALUATED_OPEN_DEVELOPMENT_ONLY',formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO',default_solver='RK4/50',next_CPU_input_audit_design_only=True,validation_bank_prepared=False,documentation_review_binding=docreview))
    assert {x.name for x in OUT.iterdir()}==names|{'final_receipt_v1.json'}
    print(json.dumps(dict(status='COMPLETE_SECOND_SEED_BRANCH_REPLICATION_ARCHIVE',final_binding=final,members=len(names)+1,protected_files=len(baseline['protected']),raw_export_bytes=r.export_bytes())))
if __name__=='__main__':main()
