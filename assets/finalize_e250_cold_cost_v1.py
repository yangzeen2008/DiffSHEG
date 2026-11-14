"""Offline saved-result audit/archive; no Torch, CUDA or process launch."""
from pathlib import Path
import ast,base64,hashlib,json,math,re,struct,sys
ROOT=Path(__file__).absolute().parents[1];NS='logs/e250_cold_sampling_cost_20261013';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-13-e9-cold-sampling-cost.md'
DOCS=(RECORD,'paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/decisions.md','paper-workbench/records/README.md','paper-workbench/DASHBOARD.md','PROGRESS.md','PAPER_WORKBENCH.md')
def bind(path):
    raw=(ROOT/path).read_bytes();return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def save(name,value):
    with (OUT/name).open('xb') as f:f.write((json.dumps(value,sort_keys=True,separators=(',',':'))+'\n').encode('utf8'))
    return bind(NS+'/'+name)
def main():
    actual=json.loads((OUT/'actual_outcome_v1.json').read_bytes());p=json.loads((OUT/'protocol_v1.json').read_bytes())
    assert actual['status']=='PASS_COLD_SINGLE_WINDOW_COST_PAIR' and actual['errors']==[] and actual['field_calls']==300
    assert actual['optimizer_updates']==0 and actual['training_authorized'] is False
    assert [r['steps'] for r in actual['results']]==[50,25]
    assert [r['actual_field_calls'] for r in actual['results']]==[200,100]
    descriptor=actual['owner_descriptor'];npy=[]
    for row in actual['results']:
        start,end=row['start_sample'],row['end_sample']
        assert all(start[k]==end[k]==descriptor[k] for k in ('backend','host_id','boot_id','frequency_hz'))
        assert descriptor['owner_start_tick']<=start['tick']<end['tick']<descriptor['owner_deadline_tick']
        assert end['tick']-start['tick']==row['sampling_ticks']
        assert row['sampling_seconds']==row['sampling_ticks']/end['frequency_hz']
        assert row['model_hash_before']==row['model_hash_after']==p['encoder_sha256']
        close=row['parent_popen_close'];assert close['status']=='ORIGINAL_POPEN_PHYSICAL_HANDLE_CLOSED' and close['physical_handle_closed'] and close['primary_failure'] is None
        assert close['original_process']['pid']==row['pid'] and close['original_process']['returncode']==0
        calls=close['calls'];assert len(calls)==8 and calls[3]['return_value']==0 and calls[6]['return_value'] is True and calls[7]['return_value']==0 and calls[7]['last_error']==6
        assert row['parent_process_signal_wait']['return_value']==0 and row['parent_process_signal_wait']['deadline_renewed'] is False
        b=row['output_binding'];assert bind(b['path'])==b
        raw=(ROOT/b['path']).read_bytes();assert raw[:8]==b'\x93NUMPY\x01\x00'
        length=int.from_bytes(raw[8:10],'little');header=ast.literal_eval(raw[10:10+length].decode('ascii'))
        assert header==dict(descr='<f4',fortran_order=False,shape=(4,34,192)) and len(raw)-(10+length)==4*34*192*4
        assert all(math.isfinite(value) for (value,) in struct.iter_unpack('<f',raw[10+length:]))
        npy.append(dict(binding=b,header=header,all_finite=True))
    c=actual['owned_cleanup'];assert c['job_empty'] and c['job_close']['closed'] and c['job_close']['return_value']==1 and c['failure_facts']==[]
    assert actual['observed_50_over_25_ratio']==actual['results'][0]['sampling_seconds']/actual['results'][1]['sampling_seconds']
    baseline=json.loads((OUT/'preservation_v1.json').read_bytes())
    for row in baseline['protected']+p['sources']:
        b=row['binding'];assert bind(b['path'])==b
        info=(ROOT/b['path']).stat();assert dict(device=info.st_dev,inode=info.st_ino,size=info.st_size,mtime_ns=info.st_mtime_ns,ctime_ns=info.st_ctime_ns)==row['identity']
    thesis=bind('article/thesis_draft.md');assert thesis['bytes']==88504 and thesis['sha256']=='35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a'
    cli=json.loads((ROOT/'logs/e250_workbench_cli_raw_20261013.json').read_bytes());assert [r['exit_code'] for r in cli]==[0,0,1]
    for r in cli:
        for kind in ('stdout','stderr'):
            raw=base64.b64decode(r[kind+'_base64'],validate=True);assert len(raw)==r[kind+'_bytes'] and hashlib.sha256(raw).hexdigest()==r[kind+'_sha256']
        assert r['attempts']==1
    dash=ROOT/'paper-workbench/DASHBOARD.md';text=dash.read_text('utf8')
    line='冻结完整自身历史25/50链与联合质量评价；当前单窗口成本6.69/3.25秒，质量未评估、完整梯度0/2、训练NO_GO。'
    text=re.sub(r'(?m)^1\. .*$', '1. '+line,text,count=1)
    index=text.index('\n')+1;text=text[:index]+'\n> **当前实测 E250**：真实冷窗口25/50成本PASS，300次forward、零更新、所属关闭通过。见[R092](records/2026-10-13-e9-cold-sampling-cost.md)。\n'+text[index:]
    dash.write_bytes(text.encode('utf8'))
    with (ROOT/RECORD).open('ab') as f:f.write('\n\n工作台update/status/check --strict各一次，退出码0/0/1；27开放/221完成、正文标记0、断链0。strict仅缺致谢与现有开放任务；原stdout/stderr及SHA已保留。生成器未改，总览下一项按当前成本证据校正，八份文档最终绑定；正式正文保持原SHA。\n'.encode('utf8'))
    ab=bind(NS+'/actual_outcome_v1.json');pb=bind(NS+'/protocol_v1.json');docs=[bind(path) for path in DOCS]
    review=save('actual_self_review_v1.json',dict(status=actual['status'],review_kind='AUTHOR_SELF_REVIEW_SAVED_RAW_GPU_RESULTS',author_is_reviewer=True,independent_review=False,
        actual_binding=ab,protocol_binding=pb,blocking_findings=[],qpc_intervals_recomputed=True,actual_field_counts_verified=True,npy_headers_and_finiteness_verified=npy,
        original_popen_close_ledgers_verified=True,job_empty_and_checked_close_verified=True,thesis_unchanged=True,protected_files=len(baseline['protected'])))
    wb=save('workbench_check_v1.json',dict(commands=cli,command_evidence_binding=bind('logs/e250_workbench_cli_raw_20261013.json'),documentation_bindings=docs,independent_review=False))
    docreview=save('documentation_self_review_v1.json',dict(status='PASS_DOCUMENTED_COLD_COST_BOUNDARY',author_is_reviewer=True,independent_review=False,blocking_findings=[],documentation_bindings=docs,workbench_binding=wb,actual_binding=ab))
    names={path.name for path in OUT.iterdir()};assert len(names)==17 and 'final_receipt_v1.json' not in names
    final=save('final_receipt_v1.json',dict(status='COMPLETE_COLD_SINGLE_WINDOW_COST_ARCHIVE',runtime_result=actual['status'],archive_complete=True,actual_binding=ab,protocol_binding=pb,
        artifact_bindings=[bind(path.relative_to(ROOT).as_posix()) for path in sorted(OUT.iterdir())],documentation_bindings=docs,
        actual_self_review_binding=review,documentation_self_review_binding=docreview,source_snapshots=p['sources'],
        protected_files=len(baseline['protected']),protected_raw_and_id5_unchanged=True,formal_thesis_body=thesis,independent_review=False,
        cost_measurement_complete=True,quality='NOT_EVALUATED',formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO'))
    assert {path.name for path in OUT.iterdir()}==names|{'final_receipt_v1.json'}
    print(json.dumps(dict(status='COMPLETE_COLD_SINGLE_WINDOW_COST_ARCHIVE',runtime_result=actual['status'],final_binding=final,members=len(names)+1,protected_files=len(baseline['protected']))))
if __name__=='__main__':main()
