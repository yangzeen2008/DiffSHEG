# -*- coding: utf-8 -*-
"""Close CPU localization evidence and preserve prior source/experiment files."""
from pathlib import Path
import ast,base64,hashlib,importlib.util,json,re
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e252_cpu',ROOT/'assets/analyze_e252_solomon_drift_v1.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
NS=c.NS;OUT=c.OUT;RECORD='paper-workbench/records/2026-10-13-solomon-drift-preview.md'
DOCS=(RECORD,'paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/decisions.md','paper-workbench/records/README.md','paper-workbench/DASHBOARD.md','PROGRESS.md','PAPER_WORKBENCH.md')
def bind(path):return c.snapshot(path)['binding']
def main():
    p=json.loads((OUT/'protocol_v1.json').read_bytes());d=json.loads((OUT/'drift_metrics_v1.json').read_bytes());a=json.loads((OUT/'drift_self_review_v1.json').read_bytes())
    v=[json.loads((OUT/f'render_receipt_v{i}.json').read_bytes()) for i in (1,2)]
    baseline=json.loads((OUT/'preservation_v1.json').read_bytes());layout=json.loads((OUT/'preview_layout_v2.json').read_bytes())
    for row in baseline['protected']+p['sources']+p['inputs']+[layout['source_snapshot'],a['source_snapshot']]:c.verify(row)
    assert len(baseline['protected'])==1644 and len(d['case_rows'])==8 and len(d['commit_block_rows'])==128 and len(d['channel_rows'])==408 and len(d['joint_rows'])==376 and len(d['per_frame_rows'])==1440 and len(d['history_rows'])==128
    assert d['exact_SSE_decomposition_verified'] and d['formal_margin']=='NOT_SET' and d['training_admission']=='NO_GO'
    assert a['status']=='PASS_AUTHOR_SIGNED_SSE_AND_PREVIOUS_SCORE_AUDIT' and not a['independent_review'] and len(a['rows'])==8
    assert a['protocol_binding']==bind(NS+'/protocol_v1.json') and a['drift_binding']==bind(NS+'/drift_metrics_v1.json')
    for receipt in v:
        assert receipt['status']=='COMPLETE_ORIGINAL_BVH_CPU_PREVIEW' and receipt['full_video_audio_decode_passed'] and receipt['video_frame_count']==180 and receipt['video_fps']==15
        assert receipt['protocol_binding']==bind(NS+'/protocol_v1.json') and receipt['drift_binding']==bind(NS+'/drift_metrics_v1.json')
        for b in receipt['artifact_bindings']:assert bind(b['path'])==b
        assert receipt['elapsed_seconds']<p['render_seconds'] and receipt['peak_rss_bytes']<p['host_rss_bytes']
    assert d['elapsed_seconds']<p['analysis_seconds'] and d['peak_rss_bytes']<p['host_rss_bytes']
    assert d['elapsed_seconds']+sum(r['elapsed_seconds'] for r in v)+a['elapsed_seconds']<180
    thesis=bind('article/thesis_draft.md');assert thesis['bytes']==88504 and thesis['sha256']=='35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a'
    cli_path='logs/e252_workbench_cli_raw_20261013.json';cli=json.loads((ROOT/cli_path).read_bytes());assert [r['exit_code'] for r in cli]==[0,0,1]
    assert '27 open / 223 done' in cli[1]['stdout_text'] and 'broken links     : 0' in cli[1]['stdout_text'] and 'manuscript flags : 0' in cli[1]['stdout_text']
    assert cli[2]['stdout_text'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks']
    for r in cli:
        assert r['attempts']==1
        for kind in ('stdout','stderr'):
            raw=base64.b64decode(r[kind+'_base64'],validate=True);assert len(raw)==r[kind+'_bytes'] and hashlib.sha256(raw).hexdigest()==r[kind+'_sha256']
    plan=json.loads((OUT/'next_cross_history_design_v1.json').read_bytes());assert plan['window_index']==7 and plan['seed']==144130 and plan['expected_field_calls']==600 and not plan['authority_issued'] and not plan['execution_ready']
    dash=ROOT/'paper-workbench/DASHBOARD.md';text=dash.read_text('utf8');next_='准备window7/seed144130的2×2历史交换，先逐位重现50/50与25/25对角格再解释步数/历史效应；仅拟议，默认50、训练NO_GO。'
    text=re.sub(r'(?m)^1\. .*$', '1. '+next_,text,count=1);i=text.index('\n')+1
    text=text[:i]+'\n> **当前E252 CPU实测**：Solomon第90–99帧贡献31.60%嘴/颌净新增SSE；下唇/微笑四通道93.87%，12秒真实骨架/原音频预览已完成。全8配对保留，尚未证明根因。见[R094](records/2026-10-13-solomon-drift-preview.md)。\n'+text[i:];dash.write_bytes(text.encode('utf8'))
    with (ROOT/RECORD).open('ab') as f:f.write('\n\n工作台update/status/check --strict各一次，退出码0/0/1；27开放/223完成、正文标记0、断链0。strict仅现有缺致谢与开放任务；原stdout/stderr、Base64与SHA保留。历史1644份原件raw SHA/id5不变，八份最终文档绑定，作者自检非独立评审。\n'.encode('utf8'))
    docs=[bind(path) for path in DOCS]
    wb=c.save('workbench_check_v1.json',dict(commands=cli,command_evidence_binding=bind(cli_path),documentation_bindings=docs,independent_review=False))
    review=c.save('documentation_self_review_v1.json',dict(status='PASS_EXPLORATORY_LOCALIZATION_AND_PREVIEW_DOCUMENTATION',author_is_reviewer=True,independent_review=False,blocking_findings=[],documentation_bindings=docs,drift_binding=bind(NS+'/drift_metrics_v1.json'),render_binding=bind(NS+'/render_receipt_v2.json'),workbench_binding=wb,causal_claim_made=False,scientific_acceptance_margin_set=False,full_gradient_scientific_completions='0/2',training_admission='NO_GO'))
    names={'preservation_v1.json','protocol_v1.json','drift_metrics_v1.json','next_cross_history_design_v1.json','preview_layout_v2.json','drift_self_review_v1.json','workbench_check_v1.json','documentation_self_review_v1.json'}
    for version in (1,2):names|={f'preview_{kind}_v{version}.png' for kind in ('cold','peak','last')};names|={f'preview_silent_v{version}.mp4',f'solomon_gt_50_25_v{version}.mp4',f'drift_timeline_v{version}.png',f'render_receipt_v{version}.json'}
    assert {path.name for path in OUT.iterdir()}==names and len(names)==22
    extra=['assets/render_e252_solomon_preview_v2.py','assets/audit_e252_drift_v1.py','assets/document_e252_drift_v1.py','assets/finalize_e252_drift_v1.py']
    for path in extra:compile((ROOT/path).read_bytes(),str(ROOT/path),'exec',dont_inherit=True)
    final=c.save('final_receipt_v1.json',dict(status='COMPLETE_CPU_DRIFT_AND_ORIGINAL_BVH_PREVIEW_ARCHIVE',archive_complete=True,analysis_result=d['status'],preview_result=v[1]['status'],artifact_bindings=[bind(x.relative_to(ROOT).as_posix()) for x in sorted(OUT.iterdir())],documentation_bindings=docs,source_snapshots=p['sources']+[c.snapshot(x) for x in extra],previous=p['previous'],protected_files=len(baseline['protected']),protected_raw_and_id5_unchanged=True,formal_thesis_body=thesis,review_binding=review,model_calls=0,cuda_calls=0,optimizer_updates=0,training_authorized=False,independent_review=False,quality='EVALUATED_OPEN_DEVELOPMENT_ONLY',formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO',default_solver='RK4/50',next_design_only=True))
    assert {path.name for path in OUT.iterdir()}==names|{'final_receipt_v1.json'}
    print(json.dumps(dict(status='COMPLETE_CPU_DRIFT_AND_ORIGINAL_BVH_PREVIEW_ARCHIVE',final_binding=final,members=len(names)+1,protected_files=len(baseline['protected']))))
if __name__=='__main__':main()
