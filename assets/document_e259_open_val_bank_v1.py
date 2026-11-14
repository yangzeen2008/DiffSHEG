# -*- coding: utf-8 -*-
"""Record and close the actual E259 CPU bank and retained launch failure."""
from pathlib import Path
import base64,hashlib,importlib.util,json,re,subprocess,sys
ROOT=Path(__file__).absolute().parents[1]
s=importlib.util.spec_from_file_location('e259_bank_preparer',ROOT/'assets/prepare_e259_open_val_bank_r2.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
r=m.r;NS=m.NS;OUT=m.OUT;B=m.BANK_REL
RECORD='paper-workbench/records/2026-10-13-open-validation-condition-bank.md'
DOCS=(RECORD,'paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/decisions.md','paper-workbench/records/README.md','paper-workbench/DASHBOARD.md','PROGRESS.md','PAPER_WORKBENCH.md')
def bind(path):return r.snapshot(path)['binding']
def after_title(path,text):
    target=ROOT/path;raw=target.read_bytes();i=raw.index(b'\n')+1;target.write_bytes(raw[:i]+b'\n'+text.encode('utf8')+b'\n'+raw[i:].lstrip(b'\r\n'))
def table(path,rows):
    target=ROOT/path;raw=target.read_bytes();i=raw.index(b'\n',raw.index(b'|---'))+1;target.write_bytes(raw[:i]+rows.encode('utf8')+raw[i:])
def document():
    p=m.load(NS+'/protocol_v1.json');review=m.load(NS+'/bank_author_review_v1.json');card=m.load(B+'/bank/data_card.json');receipt=m.load(B+'/supervisor_receipt.json')
    assert review['status']=='PASS_AUTHOR_PUBLISHED_OPEN_VAL_BANK_REVIEW' and receipt['completed'] and receipt['cleanup_verified']
    rows=''.join(f"| {x['clip']} | {x['window_indices'][0]}–{x['window_indices'][-1]} | {x['source_start_frame15']}–283 | 180 |\n" for x in p['clips'])
    specs=''.join(f"| {key} | {x['dtype']} | {str(x['shape'])} |\n" for key,x in card['array_audit']['arrays'].items())
    brief='开放val CPU条件包完成：四片64窗、16字段写盘逐位回读通过，原cache行与八项统计复核通过；独立SO3公式确认最大来源误差0.00000382°。约16.38MB、8.16秒、进程树约649MiB，所属资源回收；未运行模型评价，默认50/训练NO_GO。'
    body=f'''# 开放验证集CPU条件数据包与真实采样比较设计

日期：2026-10-13；E-259；D-212；R-2026-10-13-101。

{brief}

## 对论文实验的推进

延续[E258输入审查](2026-10-13-open-validation-input-alignment.md)，本轮将固定的训练片段之外四条val来源整理成与原E175 bank相同的16字段输入接口，为下一轮“原RK4/50与表情50/姿态25”真实自身历史比较准备了实际数据。现在可以在相同条件与物理GT上比较，仍未生成val预测、计算候选质量或证明泛化收益。

## 固定来源与字段

| 片段 | val窗口索引（含端点） | 可见15 FPS源帧（含端点） | 未来提交帧数 |
|---|---|---|---:|
{rows}

选片和索引完全沿用E258冻结规则：排除既往诊断/封存确认链所在14条整片，每位说话人按来源侧车顺序取第一条剩余合格片。没有根据模型质量换片，未消费封存输出。四个说话人在train中出现；未穷举全项目验证暴露，也未核E9是否曾依据val指标选模。它们是开放开发评价片段，不能叫独立测试或未见说话人。

| 字段 | dtype | shape |
|---|---|---|
{specs}

序列条件包含原cached Mel、原始audio裁剪、原人物ID，以及64份既有HuBERT[113,1024]经原utils.audio_conditioning.resize_hubert_tokens在CPU线性align_corners=True插值至34帧的结果；没有重跑学习音频编码器或更换插值函数。Mel/HuBERT来自独立裁剪，不把重叠区特征不同误判成不连续。

当前train旋转/表情统计和原官方推理统计都保留；八项统计数组与冻结旧train bank逐位相等，没有用val估计新均值/std。axis-angle有效std floor保持0.01，face无新floor/clipping。normalized target及原BVH/表情物理GT是独立字段，只供核验/评分；未来模型首窗应使用零条件，后窗只能用各自生成的20帧历史，GT前缀未获使用。

## 实际数组与来源复核

新文件为[inputs.npz](../../{B}/bank/inputs.npz)，{card['bank_binding']['bytes']}字节，SHA256 {card['bank_binding']['sha256']}。16字段全部有限且满足原核心shape/dtype契约，序列/人物/统计顺序一致。保存后逐项回读与内存16字段逐位相等；第二个作者复核进程重新读发布包，对64个当前LMDB payload SHA与E258冻结SHA连接，并逐位比较audio/Mel/speaker/target，核64个已插值HuBERT输出的roundtrip SHA。

60条相邻window的24帧normalized target及原audio overlap逐位保持。GT可见域四片×184=736帧包含4帧lookahead；未来提交域仍为四片×180=720帧。原GT没有回填为生成历史，未把重叠帧当独立样本。

原相对四元数2atan2 SO(3)核验最大来源差{card['array_audit']['physical_gt']['maximum_rotation_error_deg']:.12g}°；另用SciPy relative Rotation magnitude对全部34592个关节旋转复算，得到{review['alternative_maximum_rotation_error_deg']:.12g}°，两公式差小于1e-10°。37536个表情系数最大差{review['maximum_face_abs_error']:.12g}，原音频裁剪差均0。沿用1e-4°/1e-6/1e-7容差，没有为val放宽。

LMDB只读、原五项文件身份与事务号不变，未重算整个数据库SHA。本轮仍只证明所选64行与原始来源数值等价；104条历史旧路径缺失没有重建或改清单，旧producer-time facial统计身份未补造。

## 启动身份问题与保留原件

第一次CPU准备在数据解码之前因直接父PID断言失败；[失败父回执](../../logs/e259_open_val_bank_20261013/actual_parent_outcome_v1.json)和原源码、stderr、监督器回执保留，原目录没有bank产物，资源cleanup=true。一次无模型小进程[启动链观测](../../logs/e259_python_start_chain_observation_v1.json)确认Windows venv Python先启动redirector，再启动实际解释器，实际worker直接父PID因此不是监督器。

修正版在全新输出目录验证redirector exe、PID/出生时间顺序及上一层原监督器PID，仍由冻结原Windows suspended Job监督全部所属进程。没有改原监督器、数据装配、输入索引、资源上限或数值容差。原失败不是GPU/质量失败，成功也不抹去失败记录。

首次作者复核误把进程ledger限制为恰好两项而拒绝；实际监督器记录四个所属进程，全部已回收，原合同允许记录有界后代。保留[原复核源码](../../assets/review_e259_open_val_bank_initial.py)和[说明](../../{NS}/review_attempt1_v1.json)，修正为连接必需redirector/worker身份并核对完整ledger退出；没有重新生成bank或改变资源/科学要求。

## 资源与下一项

修正版实际准备一次，监督器计时{receipt['elapsed_seconds_before_terminal_seal']:.3f}秒，进程树观测RSS峰值{receipt['process_tree_peak_rss_bytes']}字节，在60秒/1GiB/32MiB预算内；包含已保留stdout/stderr与终态回执的输出{receipt['encoded_total_bytes_with_receipt']}字节。RSS为parent轮询和worker检查点观测，不是OS硬分配限制。receipt returncode0、owned running/zombie/native member均0、cleanup_errors空。stderr只有既有MMCV版本警告，原件保留。CPU作者回读用时{review['elapsed_seconds']:.3f}秒，不导入Torch、不调用模型。

下一轮设计：冻结同一E9 checkpoint与分支原型，在这份新bank上先生成新原50基线，再候选表情50/姿态25，seed144123、四片batch4×16窗×180提交帧；两个新GPU进程、独立自身历史、每窗配对随机流、缓存建立/统计/释放计入成本，报告采样与parent case QPC区间及180/30/150帧全质量。新val没有E251 replay原件，不能拿旧train输出当新val原50，不能沿用原original_full_chain_bitwise_replayed=true字段；基线实际保存、进程关闭、原件绑定之后才交给候选逐窗表情比对。无GT前缀、后处理、默认切换或按结果换片。

计划预计子模块调用17632（joint计数不重复加总），原600秒parent/240秒worker/270秒watchdog/4GiB树RSS/2GiB CUDA/8MiB输出+1MiB预留，实际执行前须另有新材料/源码/基线交接协议。当前只有设计，GPU_execution_ready=false、runtime_implementation_ready=false，未运行GPU。没有正式非劣门限或CI，四片/一种子只作开发描述，不能自动推广新默认。

默认RK4/50、模型/CUDA调用0、优化器更新0、梯度科学完成0/2、训练NO_GO。作者自检，independent_review=false，正式论文正文未改，1895份旧原件SHA/id5保持。

原件：[CPU准备协议](../../{NS}/protocol_v1.json)、[数据卡](../../{B}/bank/data_card.json)、[所属资源监督回执](../../{B}/supervisor_receipt.json)、[作者发布包复核](../../{NS}/bank_author_review_v1.json)、[下一轮val对照设计](../../{NS}/next_open_val_sampling_design_v1.json)。
'''
    target=ROOT/RECORD;assert not target.exists();target.write_bytes(body.encode('utf8'))
    after_title('paper-workbench/tasks.md','> **2026-10-13 E259开放val CPU bank**：'+brief+'见[R101](records/2026-10-13-open-validation-condition-bank.md)。\n\n- [x] P1 准备固定四片64窗新val CPU输入包，修正venv启动身份连接，完成16字段写盘回读、64行cache来源及另一SO3公式复核；冻结下一轮新val原50/分支候选设计，未运行GPU。')
    table('paper-workbench/experiments.md','| E-259 | 开放val CPU条件包 | 四片64窗；原E175核心/监督器/CPU插值；原失败保留、新目录修身份链 | 16字段写盘及来源回读PASS；16.38MB/8.16秒/约649MiB；另一SO3公式一致，资源清空 | [R101](records/2026-10-13-open-validation-condition-bank.md)、[bank](../'+B+'/bank/inputs.npz) | 非独立测试；只准备数据，未生成新val预测或质量结果 | CPU bank完成；下一轮先新原50基线再分支候选，默认50/训练NO_GO |\n')
    table('paper-workbench/records/README.md','| R-2026-10-13-101 | 2026-10-13 | [开放val CPU条件包与采样设计](2026-10-13-open-validation-condition-bank.md) | E-259；D-212 | 16字段实际发布与来源复核；启动失败保留，作者自检 |\n')
    after_title('paper-workbench/decisions.md','## 2026-10-13 D-212：固定新val bank，准备新原50与分支采样比较\n\n'+brief+' 下一轮必须新建val原50基线与交接，不拿E251 train replay代替；候选固定、自身历史/同随机流/无GT前缀或后处理，成本与全质量同时报告。当前仅CPU数据与设计，不宣称泛化/非劣或训练准入。见[R101](records/2026-10-13-open-validation-condition-bank.md)。\n')
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md'):after_title(path,'> **2026-10-13 E259开放val CPU bank**：'+brief+'见[当前记录]('+RECORD+')。')
    prior=m.load('logs/e257_second_seed_20261013/protocol_v1.json')
    design=dict(status='PROPOSED_FIXED_OPEN_VAL_OWN_HISTORY_BRANCH_PAIR',bank_binding=card['bank_binding'],bank_review_binding=bind(NS+'/bank_author_review_v1.json'),clips=[x['clip'] for x in p['clips']],clip_metadata=p['clips'],seed=144123,order=['reference','candidate'],reference=dict(solver='RK4/50',fresh_open_val_reference_required=True,old_train_replay_allowed=False,old_original_replay_field_allowed=False),candidate=dict(expression_steps=50,gesture_steps=25,prototype_snapshot=r.snapshot('assets/directed_branch_rk4_prototype_v1.py'),parameters_or_implementation_retuned=False),functional_gate='fresh50 saved bytes and original physical process close bound before candidate; compare every expression window and allown20-frame prefixes',reference_handoff_implementation_pending=True,GT_prefix=False,postprocessing=False,cache_build_and_release_in_sampling_cost=True,parent_case_scope='before Popen through process signal and checked handle close plus result read/validation; excludes final shared Job close',quality_scopes=['complete180','cold30','continuation150'],formal_margin='NOT_SET',confidence_interval=False,expected_counts=prior['cases'],real_head_calls_planned=17632,caps=dict(parent_seconds=600,worker_seconds=240,watchdog_seconds=270,host_rss_bytes=4<<30,cuda_allocated_bytes=2<<30,raw_export_bytes=8<<20,reserve_bytes=1<<20),GPU_execution_ready=False,runtime_implementation_ready=False,authority_issued=False,optimizer_updates=0,training_admission='NO_GO',independent_test_claim=False)
    m.write('next_open_val_sampling_design_v1.json',design);print(json.dumps(dict(status='DOCUMENTED_E259_CPU_BANK',record=RECORD)))
def workbench():
    target=ROOT/'logs/e259_workbench_cli_raw_20261013.json';assert not target.exists();rows=[]
    for args in (['update'],['status'],['check','--strict']):
        command=[sys.executable,'-I','-S','-B','-X','utf8','paper-workbench/tools/workbench.py']+args;result=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30);row=dict(attempts=1,command=command,exit_code=result.returncode)
        for kind,raw in (('stdout',result.stdout),('stderr',result.stderr)):row.update({kind+'_base64':base64.b64encode(raw).decode('ascii'),kind+'_bytes':len(raw),kind+'_sha256':hashlib.sha256(raw).hexdigest(),kind+'_text':raw.decode('utf8','replace')})
        rows.append(row)
    with target.open('xb') as f:f.write((json.dumps(rows,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode('utf8'))
    print(json.dumps(dict(exit_codes=[x['exit_code'] for x in rows],status_output=rows[1]['stdout_text'],check_output=rows[2]['stdout_text']),ensure_ascii=False))
def finalize():
    r.framework_free();p=m.load(NS+'/protocol_v1.json');review=m.load(NS+'/bank_author_review_v1.json');receipt=m.load(B+'/supervisor_receipt.json');preserved=m.load(NS+'/preservation_v1.json');card=m.load(B+'/bank/data_card.json')
    assert len(preserved['protected'])==1895 and bind(m.PREVIOUS)==p['previous'] and p['previous']['sha256']==m.PREVIOUS_SHA
    for x in preserved['protected']+p['sources']+p['inputs']+[review['source_snapshot'],review['initial_review_source_snapshot']]:r.verify(x)
    assert receipt['completed'] and receipt['cleanup_verified'] and not receipt['cleanup_errors'] and not receipt['remaining_running'] and not receipt['remaining_zombie'] and receipt['native_owned_members_after_cleanup']==0 and receipt['worker_returncode']==0 and receipt['launch_count']==1 and receipt['automatic_retries']==0 and receipt['stop_reason'] is None
    assert receipt['elapsed_seconds_before_terminal_seal']<60 and receipt['process_tree_peak_rss_bytes']<1<<30 and receipt['encoded_total_bytes_with_receipt']<32<<20
    assert review['status']=='PASS_AUTHOR_PUBLISHED_OPEN_VAL_BANK_REVIEW' and review['blocking_findings']==[] and not review['independent_review'] and review['published16_fields_validated'] and len(review['all64_cache_row_comparisons'])==64 and review['all8_stats_bitwise_equal_original_train_bank']
    assert review['owned_process_ledger_count']==len(receipt['owned_identities'])==4 and review['supervisor_redirector_worker_identity_join_verified'] and review['bank_binding']==card['bank_binding']==bind(B+'/bank/inputs.npz')
    assert review['data_card_binding']==bind(B+'/bank/data_card.json') and review['supervisor_binding']==bind(B+'/supervisor_receipt.json') and card['input_snapshots']==p['inputs'] and card['source_snapshots']==p['sources'] and card['clips']==p['clips']
    assert card['serialized16_fields_bitwise_equal'] and card['GT_arrays_for_scoring_only'] and not card['GT_prefixes_authorized_for_generation'] and not card['GPU_execution_ready'] and card['model_calls']==card['cuda_calls']==card['optimizer_updates']==0
    failed=m.load('logs/e259_open_val_bank_20261013/actual_parent_outcome_v1.json');assert not failed['completed'] and failed['cleanup_verified'] and failed['worker_returncode']==1
    assert {x.name for x in (ROOT/'bvh_output/root_motion_validation/open_val_condition_bank_cpu_v1').iterdir()}=={'worker_stdout.log','worker_stderr.log','supervisor_receipt.json'}
    pids=[receipt['owner']['pid']]+[x['pid'] for x in receipt['owned_identities']];assert all(isinstance(x,int) and x>0 for x in pids)
    command='$taskIds=@('+','.join(str(x) for x in pids)+'); $found=@(Get-CimInstance Win32_Process | Where-Object {$_.ProcessId -in $taskIds} | Select-Object ProcessId,Name); ConvertTo-Json -InputObject $found -Compress'
    live=subprocess.run(['powershell','-NoProfile','-Command',command],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30);assert live.returncode==0 and json.loads(live.stdout)==[]
    exit_binding=m.write('process_exit_observation_v1.json',dict(pids=pids,matching_live_processes=[],returncode=live.returncode,stdout_base64=base64.b64encode(live.stdout).decode('ascii'),stderr_base64=base64.b64encode(live.stderr).decode('ascii'),supplements_original_supervisor_cleanup=True))
    design=m.load(NS+'/next_open_val_sampling_design_v1.json');assert design['seed']==144123 and design['order']==['reference','candidate'] and design['bank_binding']==card['bank_binding'] and not design['GT_prefix'] and not design['runtime_implementation_ready'] and not design['authority_issued'] and not design['GPU_execution_ready'] and not design['reference']['old_train_replay_allowed']
    thesis=bind('article/thesis_draft.md');assert thesis['bytes']==88504 and thesis['sha256']=='35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a'
    cli_path='logs/e259_workbench_cli_raw_20261013.json';cli=m.load(cli_path);assert [x['exit_code'] for x in cli]==[0,0,1]
    assert '27 open / 230 done' in cli[1]['stdout_text'] and 'manuscript flags : 0' in cli[1]['stdout_text'] and 'broken links     : 0' in cli[1]['stdout_text'] and cli[2]['stdout_text'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks']
    for row in cli:
        assert row['attempts']==1
        for kind in ('stdout','stderr'):
            raw=base64.b64decode(row[kind+'_base64'],validate=True);assert len(raw)==row[kind+'_bytes'] and hashlib.sha256(raw).hexdigest()==row[kind+'_sha256'] and raw.decode('utf8','replace')==row[kind+'_text']
    dash=ROOT/'paper-workbench/DASHBOARD.md';text=dash.read_text('utf8');text=re.sub(r'(?m)^1\. .*$', '1. 基于新开放val bank实现并冻结原50新基线与分支候选交接，真实自身历史/成本及全质量对照；不沿用train replay，不用GT前缀，默认50/训练NO_GO。',text,count=1);i=text.index('\n')+1
    text=text[:i]+'\n> **当前E259开放val CPU bank已完成**：四片64窗、16字段写盘回读和来源复核PASS；16.38MB、8.16秒、约649MiB，所属进程已回收。下一项新val原50基线/分支候选，当前仅数据准备，无新val质量结果。见[R101](records/2026-10-13-open-validation-condition-bank.md)。\n'+text[i:];dash.write_bytes(text.encode('utf8'))
    with (ROOT/RECORD).open('ab') as f:f.write('\n\n工作台update/status/check --strict各一次，退出码0/0/1；27开放/230完成、正文标记0、断链0。strict仅现有缺致谢与开放任务；CLI原件保留。1895份旧原件SHA/id5保持；CIM补充核对原监督器及四个所属进程均已退出。正式正文未改，八份最终文档绑定，作者自检非独立评审。\n'.encode('utf8'))
    docs=[bind(path) for path in DOCS];wb=m.write('workbench_check_v1.json',dict(commands=cli,command_evidence_binding=bind(cli_path),documentation_bindings=docs,independent_review=False))
    docreview=m.write('documentation_author_review_v1.json',dict(status='PASS_OPEN_VAL_CPU_BANK_DOCUMENTATION',author_is_reviewer=True,independent_review=False,blocking_findings=[],documentation_bindings=docs,workbench_binding=wb,process_exit_binding=exit_binding,bank_review_binding=bind(NS+'/bank_author_review_v1.json'),failed_first_preparation_retained=True,initial_author_review_rejection_retained=True,four_owned_processes_all_cleaned=True,no_new_model_quality_claim=True,no_independent_test_claim=True,GPU_execution_ready=False,validation_bank_prepared=True,formal_margin='NOT_SET',training_admission='NO_GO'))
    names={'preservation_v1.json','protocol_v1.json','run_consumed_v1.json','actual_parent_outcome_v1.json','review_attempt1_v1.json','bank_author_review_v1.json','next_open_val_sampling_design_v1.json','process_exit_observation_v1.json','workbench_check_v1.json','documentation_author_review_v1.json'}
    banknames={'bank/inputs.npz','bank/data_card.json','bank/completion.json','worker_stdout.log','worker_stderr.log','supervisor_receipt.json'}
    assert {x.name for x in OUT.iterdir()}==names and {x.relative_to(ROOT/B).as_posix() for x in (ROOT/B).rglob('*') if x.is_file()}==banknames
    extra=['assets/review_e259_open_val_bank_initial.py','assets/review_e259_open_val_bank_v1.py','assets/document_e259_open_val_bank_v1.py']
    for path in extra:compile((ROOT/path).read_bytes(),path,'exec',dont_inherit=True)
    final=m.write('final_receipt_v1.json',dict(status='COMPLETE_OPEN_VAL_CPU_CONDITION_BANK_ARCHIVE',artifact_bindings=[bind(x.relative_to(ROOT).as_posix()) for x in sorted(OUT.iterdir())]+[bind(B+'/'+path) for path in sorted(banknames)],documentation_bindings=docs,source_snapshots=p['sources']+[r.snapshot(path) for path in extra],previous=p['previous'],protected_files=1895,protected_raw_and_id5_unchanged=True,formal_thesis_body=thesis,author_documentation_review_binding=docreview,independent_review=False,bank_binding=card['bank_binding'],selected_clips=4,selected_cache_rows=64,serialized_fields=16,validation_bank_prepared=True,GPU_execution_ready=False,real_val_reference_generated=False,GT_prefix_authorized=False,failed_first_preparation_retained=True,model_calls=0,cuda_calls=0,optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED_THIS_TURN',default_solver='RK4/50',formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO'))
    assert {x.name for x in OUT.iterdir()}==names|{'final_receipt_v1.json'}
    print(json.dumps(dict(status='COMPLETE_OPEN_VAL_CPU_CONDITION_BANK_ARCHIVE',final_binding=final,log_members=len(names)+1,bank_members=len(banknames),protected_files=1895)))
if __name__=='__main__':
    if sys.argv[1:]==['--document']:document()
    elif sys.argv[1:]==['--workbench']:workbench()
    elif sys.argv[1:]==['--finalize']:finalize()
    else:raise ValueError('Explicit document, workbench or finalize mode required')
