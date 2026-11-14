# -*- coding: utf-8 -*-
"""Document and close the bounded E258 input audit, without model execution."""
from pathlib import Path
import base64,hashlib,importlib.util,json,re,subprocess,sys
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e258_input_auditor',ROOT/'assets/audit_e258_open_validation_inputs_v1.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
r=a.r;OUT=a.OUT;NS=a.NS
RECORD='paper-workbench/records/2026-10-13-open-validation-input-alignment.md'
DOCS=(RECORD,'paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/decisions.md','paper-workbench/records/README.md','paper-workbench/DASHBOARD.md','PROGRESS.md','PAPER_WORKBENCH.md')
def bind(path):return r.snapshot(path)['binding']
def after_title(path,text):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n')+1;p.write_bytes(raw[:i]+b'\n'+text.encode('utf8')+b'\n'+raw[i:].lstrip(b'\r\n'))
def table(path,rows):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n',raw.index(b'|---'))+1;p.write_bytes(raw[:i]+rows.encode('utf8')+raw[i:])
def document():
    p=a.read(NS+'/protocol_v1.json');q=a.read(NS+'/input_audit_v1.json');receipt=a.read(NS+'/parent_receipt_v1.json')
    assert q['status']=='PASS_SELECTED_OPEN_VAL_SOURCE_ALIGNMENT' and q['blocking_findings']==[] and receipt['returncode']==0 and not receipt['timed_out']
    stats=''.join(f"| {x['clip']} | {x['window_indices'][0]}–{x['window_indices'][-1]} | {x['maximum_rotation_source_error_deg']:.10f} | {x['maximum_face_source_abs_error']:.10g} | {max(x['audio_source_max_abs_errors']):.1f} |\n" for x in q['clip_audits'])
    brief='开放val输入审查通过：52片/4609窗来源侧车与当前清单、构建日志一致；避开已知诊断与封存确认链所在整片，四说话人64窗和原BVH/表情/WAV对齐。104处旧源路径缺失保留，未伪造补齐；仅所选64窗等价、非独立测试，默认50/训练NO_GO。'
    body=f'''# 开放验证输入来源、片段隔离与真实时间对齐

日期：2026-10-13；E-258；D-211；R-2026-10-13-100。

{brief}

## 对论文实验的实际作用

E257分支采样收益只覆盖四条已见train片段。本轮把下一项评价移向不同的val片段，先确认音频、姿态和表情输入对应同一原始时间区间，从而避免用错配GT判断“表情保持/姿态成本”的收益。没有读取任何候选输出或采样模型，本轮自身不产生泛化、质量改善或采样成本结果。

## 当前缓存身份与窗口来源

当前train416片、val52片，片段ID无交集；四个说话人被两集合复用，未核同录音会话独立性。val motion cache为95337d7cf22c4b16b4a7c3906ad40658，HuBERT源motion ID一致；34帧窗、stride10、姿态/表情15 FPS、音频16kHz、principal_quaternion_w_nonnegative_v1、canonical141布局保持。train/val四份实际旋转/表情统计文件逐项raw SHA相同，旋转统计ID与原manifest算法吻合，没有从val重新估计归一化。

本轮重新核对52条时间轴记录、[历史来源侧车](2026-09-25-val-source-index-map.json)及原cache构建日志：顺序和每片窗数完全一致，先截到完整秒再切窗合计4609，原日志排除0窗。侧车所绑定的motion/temporal/build log三个SHA仍吻合。没有重新解码全4609行，历史4557重叠边证明属于旧审查；本轮当前数组核验仅限新选64行。LMDB只读打开，文件五项身份及选定payload哈希保留，未重新计算整个数据库SHA，不能外推全部缓存当前内容都已复核。

## 选片规则与验证暴露边界

只读[原确认链协议](2026-09-25-v5-independent-holdout-selection.md)、[主比较边界](2026-09-25-main-evaluation-manifest-readiness.md)及源码的固定索引；未打开封存生成结果。既往诊断起点0/500/1000/1500/2000/2500/3000/3500/4000及封存确认起点250/1267/2260/3250，每条20窗映射到源片后共排除14条整片；跨边界的旧范围会排除两片，不只排除重叠窗口。

对每位说话人选择侧车顺序中第一条剩余且能覆盖[100,284)源帧的片段；固定从其第10个局部窗口开始连续16窗。没有读取动作自然度、模型分数或按照某片表现更换来源。选择规则、完整排除名单、片段、64个索引与输入SHA在解码之前已冻结。

这些片段只相对已明确登记的链和当前train片段分离。本轮并未穷举整个项目所有val使用记录，也没有审计E9 checkpoint是否曾依据val指标选模；**不能叫从未观察过、独立测试或未见说话人**。今后只作开放开发评价，冻结后不按候选分数换片；没有消耗R016一次性确认输出。

## 缺失旧路径与当前真实对齐

52片的时间轴清单仍引用旧beat_4english_15_141/val下的facial52 JSON和wave16k NPY，本地共104处路径缺失。原始BVH路径仍存在；所选四片原始表情JSON与单声道16kHz WAV也可用。没有把原文件改名成旧缓存、重建清单、复制到旧路径或伪造历史文件SHA。

只对所选四片，以原BVH120 FPS完整行数/头信息和canonical228→141通道读[100,284)对应184行，按原rint时间抽样；表情严格核51通道顺序、原帧数与60 FPS时间戳，使用原np.interp到15 FPS；音频按floor((100+10×wi)×16000/15)裁36266样点，与当前缓存逐窗比较。缓存normalized姿态按原train统计0.01 std floor还原，再用原SO(3)相对四元数角检验；表情按原mean/std还原，未设置新floor或clipping。

| 片段 | val缓存索引（含端点） | 最大旋转来源误差° | 最大表情来源绝对差 | 最大原WAV裁剪差 |
|---|---|---:|---:|---:|
{stats}

四片全64窗口相邻24帧姿态/表情重叠逐位一致，60条相邻音频裁剪重叠也逐位一致；64份原HuBERT均为有限float32[113,1024]并保存文件字节SHA。没有重新编码HuBERT、检查点或模型。容差沿用E175：旋转1e-4°、表情1e-6、音频1e-7，没有因为val结果修改。

当前来源核验覆盖736个唯一GT帧（四片×184，包括4帧lookahead），不是736个独立样本；未来每方法真实提交链应仍为四片×180=720帧。104条历史路径的字节身份仍不可恢复；64行与当前原始来源的数值等价不等于历史整个预处理产物已逐字节重建。历史motion manifest没有producer-time facial_stats_id，本轮实际所选行的反归一化等价也不能补造该字段。

## 执行、证据与下一项

本轮一个CPU worker、一次执行、无自动重试；耗时{q['elapsed_seconds']:.3f}秒、观测RSS峰值{q['cooperative_peak_rss_bytes']}字节，在60秒/1GiB/4MiB输出上限内。父进程returncode0，无超时、stderr为空，subprocess.run已等待直接worker退出。CPU RSS为检查点采样峰值，不宣称连续全树监控或GPU Job证明。

下一项是为这四片准备新的CPU condition bank，保留原统计、原Mel和HuBERT crop、说话人、GT独立评分域，以及真实生成自己的20帧历史。旧train bank/preparer和GPU协议保持冻结；不得直接把旧train硬编码路径换成val后沿用旧准入。先验证新bank，再单独冻结相同候选/参考、种子、成本区间与评价公式；当前bank尚未准备、GPU执行尚未准入。

默认RK4/50，模型/CUDA调用0、优化器更新0，完整梯度科学完成0/2、训练NO_GO。作者自检，independent_review=false，正式论文正文未改。

原件：[冻结CPU协议](../../{NS}/protocol_v1.json)、[64行真实来源核验](../../{NS}/input_audit_v1.json)、[父进程退出回执](../../{NS}/parent_receipt_v1.json)、[下一项CPU bank设计](../../{NS}/next_cpu_condition_bank_v1.json)。
'''
    target=ROOT/RECORD;assert not target.exists();target.write_bytes(body.encode('utf8'))
    after_title('paper-workbench/tasks.md','> **2026-10-13 E258开放val输入审查**：'+brief+'见[R100](records/2026-10-13-open-validation-input-alignment.md)。\n\n- [x] P1 核对52片来源索引、104个旧路径缺失、已知链所在14整片隔离、四说话人64行原BVH/表情/WAV及统计/HuBERT输入；未读模型输出，下一项CPU bank。')
    table('paper-workbench/experiments.md','| E-258 | 开放val输入真实来源审查 | CPU一次；固定选片/16窗/原stats；已知诊断及确认链按整片排除 | 52片4609窗来源元数据一致；64行和原BVH/face/WAV对齐，音频差0；104个旧路径缺失保留 | [R100](records/2026-10-13-open-validation-input-alignment.md)、[audit](../'+NS+'/input_audit_v1.json) | 仅所选64行数值等价，历史暴露未穷举，非独立测试 | 审查完成；下一项新CPU val bank，默认50/训练NO_GO |\n')
    table('paper-workbench/records/README.md','| R-2026-10-13-100 | 2026-10-13 | [开放val输入来源与时间对齐](2026-10-13-open-validation-input-alignment.md) | E-258；D-211 | 52片元数据和64行真实源对齐；仅开发评价、作者自检 |\n')
    after_title('paper-workbench/decisions.md','## 2026-10-13 D-211：按已冻结来源准备开放val CPU bank\n\n'+brief+' 四片只作开放开发评价，不声称独立测试；保留旧路径缺失与未穷尽暴露边界。下一项新CPU condition bank，不修改旧train bank/preparer或默认模型；本轮不运行GPU、梯度或训练。见[R100](records/2026-10-13-open-validation-input-alignment.md)。\n')
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md'):after_title(path,'> **2026-10-13 E258开放val输入审查**：'+brief+'见[当前记录]('+RECORD+')。')
    plan=dict(status='PROPOSED_CPU_OPEN_VAL_CONDITION_BANK',input_audit_binding=bind(NS+'/input_audit_v1.json'),protocol_binding=bind(NS+'/protocol_v1.json'),clips=p['clips'],selection_rule_changed=False,known_reserved_source_clips_excluded=True,scope='new CPU bank from frozen64 rows and64 existing HuBERT crops; no learned encoder/checkpoint or generated/sealed output',requirements=['same original train rotation/face normalization and canonical141/51 channels','original cached Mel/audio and exact CPU existing resize_hubert_tokens; no learned reencoding','bound original official statistics for inference domain conversion as in E175','independent target and physicalGT arrays; no GT known prefixes in future generation','validate64 rows and60 adjacent overlaps; frozen raw-source audit and stableLMDB identity','new output namespace and new downstream GPU protocol; preserve originaltrainbank/source'],validation_bank_prepared=False,GPU_execution_ready=False,authority_issued=False,model_calls=0,cuda_calls=0,optimizer_updates=0,formal_margin='NOT_SET',training_admission='NO_GO',independent_test_claim=False)
    a.write('next_cpu_condition_bank_v1.json',plan);print(json.dumps(dict(status='DOCUMENTED_E258_INPUT_AUDIT',record=RECORD)))
def workbench():
    target=ROOT/'logs/e258_workbench_cli_raw_20261013.json';assert not target.exists();rows=[]
    for args in (['update'],['status'],['check','--strict']):
        command=[sys.executable,'-I','-S','-B','-X','utf8','paper-workbench/tools/workbench.py']+args;result=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30);row=dict(attempts=1,command=command,exit_code=result.returncode)
        for kind,raw in (('stdout',result.stdout),('stderr',result.stderr)):row.update({kind+'_base64':base64.b64encode(raw).decode('ascii'),kind+'_bytes':len(raw),kind+'_sha256':hashlib.sha256(raw).hexdigest(),kind+'_text':raw.decode('utf8','replace')})
        rows.append(row)
    with target.open('xb') as f:f.write((json.dumps(rows,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode('utf8'))
    print(json.dumps(dict(exit_codes=[x['exit_code'] for x in rows],status_output=rows[1]['stdout_text'],check_output=rows[2]['stdout_text']),ensure_ascii=False))
def finalize():
    r.framework_free();p=a.read(NS+'/protocol_v1.json');q=a.read(NS+'/input_audit_v1.json');parent=a.read(NS+'/parent_receipt_v1.json');preserved=a.read(NS+'/preservation_v1.json')
    assert p['previous']['sha256']==a.PREVIOUS_SHA and bind(a.PREVIOUS)==p['previous'] and len(preserved['protected'])==1868
    for x in preserved['protected']+p['sources']+p['input_snapshots']+[q['source_snapshot']]:r.verify(x)
    assert q['status']=='PASS_SELECTED_OPEN_VAL_SOURCE_ALIGNMENT' and q['blocking_findings']==[] and q['protocol_binding']==bind(NS+'/protocol_v1.json') and parent['returncode']==0 and not parent['timed_out'] and parent['attempts']==1 and parent['elapsed_seconds']<60
    assert parent['stdout_binding']==bind(NS+'/worker_stdout.txt') and parent['stderr_binding']==bind(NS+'/worker_stderr.txt') and parent['stderr_binding']['bytes']==0
    assert q['selected_clips']==4 and q['selected_rows']==len(q['selected_cache_entries'])==64 and len(q['index_rows'])==52 and q['selected_raw_GT_unique_frames']==736 and q['legacy_missing_path_count']==104 and not q['full_database_sha256_verified'] and q['lmdb_identity_unchanged']
    motion=a.read(a.BASE+'/val/bvh_rot_cache_len34_stride10/motion_manifest.json');audio=a.read(a.BASE+'/val/aud_feat_cache/hubert_large_ls960_ft/manifest.json')
    assert motion['cache_version']==4 and audio['cache_version']==3 and audio['source_motion_cache_version']==4 and motion['axis_angle_std_floor']==.01 and motion['pose_rep']=='bvh_rot'
    assert r.identity(r.plain(ROOT/p['lmdb_path']))==p['lmdb_identity'] and q['elapsed_seconds']<60 and q['cooperative_peak_rss_bytes']<1<<30
    assert all(not q[k] for k in ('validation_bank_prepared','GPU_execution_ready','checkpoint_decoded','generated_or_sealed_outputs_read','never_seen_or_independent_test_claim')) and q['model_calls']==q['cuda_calls']==q['optimizer_updates']==0 and not q['independent_review']
    indexrows={x['clip']:x for x in q['index_rows']};chosen={x['clip']:x for x in p['clips']};entry_ids=[x['index'] for x in q['selected_cache_entries']]
    assert len(set(entry_ids))==64 and len(p['excluded_entire_source_clips'])==14 and set(chosen).isdisjoint(p['excluded_entire_source_clips'])
    for row in q['clip_audits']:
        clip=chosen[row['clip']];assert row['window_indices']==clip['window_indices']==list(range(indexrows[row['clip']]['first_index']+10,indexrows[row['clip']]['first_index']+26))
        assert row['motion_alignment']['source_fps']==120 and row['raw_face_fps']==60
        assert all(bind(b['path'])==b for b in row['raw_source_bindings'].values())
        assert row['maximum_rotation_source_error_deg']<=p['tolerances']['rotation_deg'] and row['maximum_face_source_abs_error']<=p['tolerances']['face_abs'] and all(x==0 for x in row['audio_source_max_abs_errors'])
        assert row['normalized_target_24_frame_overlap_bitwise'] and len(row['audio_adjacent_overlap_bitwise'])==15 and all(row['audio_adjacent_overlap_bitwise'])
        for reserved in p['known_reserved_starts']+p['known_exposed_starts']:assert not (clip['start']<reserved+20 and reserved<clip['start']+clip['count'])
    for row in q['stats_bindings']:assert bind(row['train']['path'])==row['train'] and bind(row['val']['path'])==row['val'] and row['train']['sha256']==row['val']['sha256']
    plan=a.read(NS+'/next_cpu_condition_bank_v1.json');assert plan['clips']==p['clips'] and not plan['authority_issued'] and not plan['validation_bank_prepared'] and not plan['GPU_execution_ready']
    thesis=bind('article/thesis_draft.md');assert thesis['bytes']==88504 and thesis['sha256']=='35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a'
    cli_path='logs/e258_workbench_cli_raw_20261013.json';cli=a.read(cli_path);assert [x['exit_code'] for x in cli]==[0,0,1]
    assert '27 open / 229 done' in cli[1]['stdout_text'] and 'manuscript flags : 0' in cli[1]['stdout_text'] and 'broken links     : 0' in cli[1]['stdout_text']
    assert cli[2]['stdout_text'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks']
    for item in cli:
        assert item['attempts']==1
        for kind in ('stdout','stderr'):
            raw=base64.b64decode(item[kind+'_base64'],validate=True);assert len(raw)==item[kind+'_bytes'] and hashlib.sha256(raw).hexdigest()==item[kind+'_sha256'] and raw.decode('utf8','replace')==item[kind+'_text']
    dash=ROOT/'paper-workbench/DASHBOARD.md';text=dash.read_text('utf8');text=re.sub(r'(?m)^1\. .*$', '1. 准备新的开放val CPU condition bank：固定四片64行/原统计/Mel/HuBERT/原GT，复核后另冻GPU评价；旧train协议保持，默认50/训练NO_GO。',text,count=1);i=text.index('\n')+1
    text=text[:i]+'\n> **当前E258开放val输入审查**：52片4609窗元数据核对、四片64行真实BVH/表情/WAV对齐通过；104处旧路径缺失保留，已知链所在14整片排除。仅所选行来源等价，非独立测试，尚无val bank/GPU结果。见[R100](records/2026-10-13-open-validation-input-alignment.md)。\n'+text[i:];dash.write_bytes(text.encode('utf8'))
    with (ROOT/RECORD).open('ab') as f:f.write('\n\n工作台update/status/check --strict各一次，退出码0/0/1；27开放/229完成、正文标记0、断链0。strict仅现有缺致谢与开放任务；CLI原stdout/stderr、Base64和SHA保留。1868份旧原件SHA/id5保持、正式正文未改；八份最终文档绑定，作者自检非独立复核。\n'.encode('utf8'))
    docs=[bind(path) for path in DOCS];wb=a.write('workbench_check_v1.json',dict(commands=cli,command_evidence_binding=bind(cli_path),documentation_bindings=docs,independent_review=False))
    review=a.write('author_self_review_v1.json',dict(status='PASS_BOUNDED_SELECTED_INPUT_AUDIT_ARCHIVE',blocking_findings=[],author_is_reviewer=True,independent_review=False,source_snapshot=r.snapshot('assets/document_e258_open_validation_inputs_v1.py'),actual_binding=bind(NS+'/input_audit_v1.json'),parent_receipt_binding=bind(NS+'/parent_receipt_v1.json'),workbench_binding=wb,documentation_bindings=docs,protected_files=1868,protected_raw_and_id5_unchanged=True,formal_thesis_body=thesis,known_reserved_and_exposed_clips_excluded=True,complete_project_exposure_claim=False,missing104_historical_paths_disclosed=True,current64_entries_raw_media_equivalence_only=True,no_full_current_database_SHA_claim=True,no_independent_test_claim=True,no_generated_outputs_consumed=True,formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO'))
    names={'preservation_v1.json','protocol_v1.json','run_consumed_v1.json','input_audit_v1.json','parent_receipt_v1.json','worker_stdout.txt','worker_stderr.txt','next_cpu_condition_bank_v1.json','workbench_check_v1.json','author_self_review_v1.json'}
    assert {x.name for x in OUT.iterdir()}==names
    final=a.write('final_receipt_v1.json',dict(status='COMPLETE_OPEN_VAL_SELECTED_INPUT_AUDIT_ARCHIVE',artifact_bindings=[bind(x.relative_to(ROOT).as_posix()) for x in sorted(OUT.iterdir())],documentation_bindings=docs,source_snapshots=p['sources']+[r.snapshot('assets/document_e258_open_validation_inputs_v1.py')],previous=p['previous'],protected_files=1868,protected_raw_and_id5_unchanged=True,formal_thesis_body=thesis,author_self_review_binding=review,independent_review=False,selected_rows=64,selected_clips=4,known_reserved_source_clips_excluded=True,legacy_missing_paths=104,missing_historical_files_restored=False,source_alignment_status=q['status'],validation_bank_prepared=False,GPU_execution_ready=False,model_calls=0,cuda_calls=0,optimizer_updates=0,training_authorized=False,default_solver='RK4/50',quality='NOT_EVALUATED_THIS_TURN',formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO'))
    assert {x.name for x in OUT.iterdir()}==names|{'final_receipt_v1.json'}
    print(json.dumps(dict(status='COMPLETE_OPEN_VAL_SELECTED_INPUT_AUDIT_ARCHIVE',binding=final,members=len(names)+1,protected_files=1868)))
if __name__=='__main__':
    if sys.argv[1:]==['--document']:document()
    elif sys.argv[1:]==['--workbench']:workbench()
    elif sys.argv[1:]==['--finalize']:finalize()
    else:raise ValueError('Explicit document, workbench or finalize mode required')
