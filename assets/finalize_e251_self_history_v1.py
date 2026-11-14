"""Offline evidence closure for the completed own-history development experiment."""
from pathlib import Path
import ast,base64,hashlib,json,re
ROOT=Path(__file__).absolute().parents[1];NS='logs/e251_self_history_quality_20261013';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-13-e9-self-history-quality.md'
DOCS=(RECORD,'paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/decisions.md','paper-workbench/records/README.md','paper-workbench/DASHBOARD.md','PROGRESS.md','PAPER_WORKBENCH.md')
def bind(path):
    p=Path(path);p=p if p.is_absolute() else ROOT/p;raw=p.read_bytes()
    label=p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)
    return dict(path=label,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def save(name,value):
    with (OUT/name).open('xb') as f:f.write((json.dumps(value,sort_keys=True,separators=(',',':'))+'\n').encode('utf8'))
    return bind(NS+'/'+name)
def main():
    a=json.loads((OUT/'actual_outcome_v1.json').read_bytes());p=json.loads((OUT/'protocol_v1.json').read_bytes());q=json.loads((OUT/'quality_metrics_v1.json').read_bytes());v=json.loads((OUT/'quality_algebra_review_v1.json').read_bytes())
    assert a['status']=='PASS_COMPLETE_SELF_HISTORY_GENERATION' and a['errors']==[] and a['field_calls']==9600 and len(a['results'])==4
    assert a['optimizer_updates']==0 and a['training_authorized'] is False
    assert q['status']=='COMPLETE_DEVELOPMENT_DESCRIPTIVE_QUALITY_SCORE' and len(q['case_rows'])==48 and len(q['aggregate_rows'])==6
    assert q['generation_actual_binding']==bind(NS+'/actual_outcome_v1.json') and q['protocol_binding']==bind(NS+'/protocol_v1.json')
    assert q['commit_assembly_and_history_verified'] and q['per_window_rng_pairs_verified']
    assert v['status']=='PASS_ALTERNATE_FORMULA_RAW_QUALITY_AUDIT' and v['quality_binding']==bind(NS+'/quality_metrics_v1.json') and len(v['audited_rows'])==54 and v['independent_review'] is False
    assert q['formal_margin']=='NOT_SET' and q['formal_noninferiority'] is False and q['training_admission']=='NO_GO'
    cases=p['cases'];assert [(r['steps'],r['seed']) for r in a['results']]==[(c['steps'],c['seed']) for c in cases]
    for r in a['results']:
        assert r['completed_windows']==16 and r['actual_field_calls']==4*r['steps']*16 and r['model_hash_before']==r['model_hash_after']==p['encoder_sha256']
        intervals=r['window_intervals'];assert len(intervals)==16 and sum(i['sampling_ticks'] for i in intervals)/a['owner_descriptor']['frequency_hz']==r['sampling_seconds']
        request=json.loads((OUT/f"request_{r['steps']}_{r['seed']}.json").read_bytes())
        for wi,i in enumerate(intervals):
            assert i['window_index']==wi and i['seed']==r['seed']+wi and i['actual_field_calls']==4*r['steps']
            start,end=i['start_sample'],i['end_sample'];assert start['tick']<end['tick']<request['case_deadline_tick']
            assert all(start[k]==end[k]==a['owner_descriptor'][k] for k in ('backend','host_id','boot_id','frequency_hz'))
            assert end['tick']-start['tick']==i['sampling_ticks']
        close=r['parent_popen_close'];assert close['status']=='ORIGINAL_POPEN_PHYSICAL_HANDLE_CLOSED' and close['physical_handle_closed'] and close['primary_failure'] is None
        assert close['original_process']['pid']==r['pid'] and close['original_process']['returncode']==0 and len(close['calls'])==8
        assert close['calls'][3]['return_value']==0 and close['calls'][6]['return_value'] is True and close['calls'][7]['return_value']==0 and close['calls'][7]['last_error']==6
        for b,shape in ((r['output_binding'],(4,16,34,192)),(r['committed_binding'],(4,180,192))):
            assert bind(b['path'])==b;raw=(ROOT/b['path']).read_bytes();assert raw[:8]==b'\x93NUMPY\x01\x00'
            length=int.from_bytes(raw[8:10],'little');header=ast.literal_eval(raw[10:10+length].decode('ascii'));assert header==dict(descr='<f4',fortran_order=False,shape=shape)
    c=a['owned_cleanup'];assert c['job_empty'] and c['job_close']['closed'] and c['job_close']['return_value']==1 and c['failure_facts']==[]
    baseline=json.loads((OUT/'preservation_v1.json').read_bytes())
    for row in baseline['protected']+p['sources']:
        b=row['binding'];assert bind(b['path'])==b;info=(ROOT/b['path']).stat()
        assert dict(device=info.st_dev,inode=info.st_ino,size=info.st_size,mtime_ns=info.st_mtime_ns,ctime_ns=info.st_ctime_ns)==row['identity']
    thesis=bind('article/thesis_draft.md');assert thesis['bytes']==88504 and thesis['sha256']=='35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a'
    cli=json.loads((ROOT/'logs/e251_workbench_cli_raw_20261013.json').read_bytes());assert [r['exit_code'] for r in cli]==[0,0,1]
    for row in cli:
        assert row['attempts']==1
        for kind in ('stdout','stderr'):
            raw=base64.b64decode(row[kind+'_base64'],validate=True);assert len(raw)==row[kind+'_bytes'] and hashlib.sha256(raw).hexdigest()==row[kind+'_sha256']
    dash=ROOT/'paper-workbench/DASHBOARD.md';text=dash.read_text('utf8');next_='定位保存的Solomon自身历史配对退化并做动作/表情预览；25步有约2.05倍效率收益但有局部代价，保留50步默认、训练NO_GO。'
    text=re.sub(r'(?m)^1\. .*$', '1. '+next_,text,count=1);index=text.index('\n')+1
    text=text[:index]+'\n> **当前E251实测**：完整自身历史生成和开发集质量评分完成；合并手臂+0.66%、嘴/颌+1.10%，Solomon单例嘴/颌+16.37%。见[R093](records/2026-10-13-e9-self-history-quality.md)。\n'+text[index:];dash.write_bytes(text.encode('utf8'))
    with (ROOT/RECORD).open('ab') as f:f.write('\n\n工作台update/status/check --strict各一次，退出码0/0/1；27开放/222完成、正文标记0、断链0。strict仅现有缺致谢与开放任务；原stdout/stderr、Base64与SHA保留。生成器未改，总览下一项按当前逐片退化证据校正；八份最终文档绑定，作者自检明确非独立评审，正式正文保持原SHA。\n'.encode('utf8'))
    ab=bind(NS+'/actual_outcome_v1.json');pb=bind(NS+'/protocol_v1.json');qb=bind(NS+'/quality_metrics_v1.json');docs=[bind(path) for path in DOCS]
    review=save('actual_self_review_v1.json',dict(status='PASS_COMPLETE_GENERATION_AND_DESCRIPTIVE_QUALITY_EVIDENCE',author_is_reviewer=True,independent_review=False,
        blocking_findings=[],actual_binding=ab,protocol_binding=pb,quality_binding=qb,alternate_formula_binding=bind(NS+'/quality_algebra_review_v1.json'),
        original_popen_close_ledgers_verified=True,job_empty_and_checked_close_verified=True,original_qpc_sums_recomputed=True,paired_rng_and_own_history_verified=True,
        scientific_acceptance_margin_set=False,quality='EVALUATED_OPEN_DEVELOPMENT_ONLY',full_gradient_scientific_completions='0/2',training_admission='NO_GO'))
    wb=save('workbench_check_v1.json',dict(commands=cli,command_evidence_binding=bind('logs/e251_workbench_cli_raw_20261013.json'),documentation_bindings=docs,independent_review=False))
    docreview=save('documentation_self_review_v1.json',dict(status='PASS_DOCUMENTED_SELF_HISTORY_DEVELOPMENT_BOUNDARY',author_is_reviewer=True,independent_review=False,blocking_findings=[],documentation_bindings=docs,actual_binding=ab,quality_binding=qb,workbench_binding=wb))
    names={path.name for path in OUT.iterdir()};assert len(names)==37 and 'final_receipt_v1.json' not in names
    final=save('final_receipt_v1.json',dict(status='COMPLETE_SELF_HISTORY_DEVELOPMENT_COMPARISON_ARCHIVE',runtime_result=a['status'],quality_result=q['status'],archive_complete=True,
        actual_binding=ab,protocol_binding=pb,quality_binding=qb,actual_self_review_binding=review,documentation_self_review_binding=docreview,
        artifact_bindings=[bind(path.relative_to(ROOT).as_posix()) for path in sorted(OUT.iterdir())],documentation_bindings=docs,source_snapshots=p['sources'],
        protected_files=len(baseline['protected']),protected_raw_and_id5_unchanged=True,formal_thesis_body=thesis,independent_review=False,
        full_self_history_generation_complete=True,quality='EVALUATED_OPEN_DEVELOPMENT_ONLY',formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO'))
    assert {path.name for path in OUT.iterdir()}==names|{'final_receipt_v1.json'}
    print(json.dumps(dict(status='COMPLETE_SELF_HISTORY_DEVELOPMENT_COMPARISON_ARCHIVE',final_binding=final,members=len(names)+1,protected_files=len(baseline['protected']))))
if __name__=='__main__':main()
