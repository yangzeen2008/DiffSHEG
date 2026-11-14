# -*- coding: utf-8 -*-
"""Publish the all8 preview index, qualified diagnosis and archive closure."""
from pathlib import Path
import base64,hashlib,importlib.util,json,re,subprocess,sys
ROOT=Path(__file__).absolute().parents[1]
s=importlib.util.spec_from_file_location('e262_cpu_analysis',ROOT/'assets/analyze_e262_open_val_residuals_v1.py');c=importlib.util.module_from_spec(s);s.loader.exec_module(c)
NS=c.NS;OUT=c.OUT;RECORD='paper-workbench/records/2026-10-13-open-validation-residuals-and-previews.md'
DOCS=(RECORD,'paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/decisions.md','paper-workbench/records/README.md','paper-workbench/DASHBOARD.md','PROGRESS.md','PAPER_WORKBENCH.md')
def bind(path):return c.r.snapshot(path)['binding']
def after_title(path,text):
    target=ROOT/path;raw=target.read_bytes();i=raw.index(b'\n')+1;target.write_bytes(raw[:i]+b'\n'+text.encode('utf8')+b'\n'+raw[i:].lstrip(b'\r\n'))
def table(path,rows):
    target=ROOT/path;raw=target.read_bytes();i=raw.index(b'\n',raw.index(b'|---'))+1;target.write_bytes(raw[:i]+rows.encode('utf8')+raw[i:])
def document():
    p=c.load(NS+'/protocol_v1.json');d=c.load(NS+'/residual_metrics_v1.json');render=c.load(NS+'/render_receipt_v1.json');review=c.load(NS+'/residual_author_audit_v1.json');w=review['weighted_all8_metrics']
    assert review['status']=='PASS_AUTHOR_ALL8_RESIDUAL_AND_PREVIEW_AUDIT' and render['all8_pairs_retained']
    brief='新val残余诊断与全部8组12秒骨架/原音频预览完成：原50首帧手臂GT差35.47°、各自首帧相对轨迹差44.37°；原50/分支手臂差仅0.90°。接缝邻域占25.42% jerk位置，原50手臂/手指能量占42.66%/35.73%；只作观察，未证根因，默认50/训练NO_GO。'
    energy=''.join(f"| {g} | {100*w[g]['GT']['seam_energy_fraction']:.4f}% | {100*w[g]['reference']['seam_energy_fraction']:.4f}% | {100*w[g]['candidate']['seam_energy_fraction']:.4f}% |\n" for g in ('arm','finger'))
    videos=''.join(f"| {x['clip']} | {x['seed']} | [GT / 原50 / 分支，12秒](../../{x['video_binding']['path']}) | [第90帧](../../{x['poster_binding']['path']}) |\n" for x in render['preview_rows'])
    case_table=''.join(f"| {x['clip']} | {x['seed']} | {x['groups']['arm']['reference']['first_frame_pose_RMS_deg']:.3f} | {x['groups']['arm']['reference']['relative_to_own_first_frame_motion_RMS_error_deg']:.3f} | {x['groups']['arm']['reference_amplitude_over_GT']:.3f}→{x['groups']['arm']['candidate_amplitude_over_GT']:.3f} |\n" for x in d['case_rows'])
    ranks=review['posthoc_ranked_residual_cases'];arm=ranks[0];finger=ranks[1]
    body=f'''# 全部开放验证样本的残余动作诊断与真实骨架音频预览

日期：2026-10-13；E-262；D-215；R-2026-10-13-104。

{brief}

## 从成本结果回到具体动作

延续[E261两种子成本/质量](2026-10-13-open-validation-two-seed-replication.md)，本轮只读取四条val×两个种子既有原50/分支输出，没有重跑模型或选新候选。完整保留8对、128提交块、376关节行、1440逐帧行及128历史前缀行；32个scalar math.fsum/旧评分检查及另48个相对四元数jerk能量检查通过。

原50与分支之间手臂RMS差{review['pooled_reference_candidate_gap_RMS_deg']['arm']:.6f}°、手指差{review['pooled_reference_candidate_gap_RMS_deg']['finger']:.6f}°，而原50对当前GT联合误差约38.015°/21.494°。固定第90帧的全部样本骨架也显示两种方法接近、与GT存在明显姿态差异。这表明许多观察到的GT偏差在原50中已存在，不能全部归咎于分支加速；它不是损失来源比例或因果分解。

这里的GT误差、幅度和jerk是具体轨迹的对齐/运动描述，不是人的自然度或感知评分；当前预览没有盲评，不把与某条GT不同自动判定成所有合理生成都失败。尤其首帧相对运动与绝对姿态误差不能相加、相减来解释总误差。

## 起始姿态与相对动作轨迹都有差异

原50联合首帧手臂GT差{w['arm']['reference']['first_frame_pose_RMS_deg']:.6f}°，分支{w['arm']['candidate']['first_frame_pose_RMS_deg']:.6f}°。分别以各自首帧为原点，比较GT和预测的相对SO(3)动作轨迹，原50手臂RMS差{w['arm']['reference']['relative_to_own_first_motion_RMS_error_deg']:.6f}°，分支{w['arm']['candidate']['relative_to_own_first_motion_RMS_error_deg']:.6f}°；手指对应{w['finger']['reference']['relative_to_own_first_motion_RMS_error_deg']:.6f}°/{w['finger']['candidate']['relative_to_own_first_motion_RMS_error_deg']:.6f}°。

相对动作定义为R(0)^−1R(t)之间的SO(3)距离，不是用坐标减法“扣除姿态偏置”，也不是将误差拆成两个独立成分。初始姿态差与相对轨迹差并存，不能假定仅改一个固定初始姿态就能修复整条动作。

| 片段 | 种子 | 原50首帧手臂GT差° | 原50相对起点轨迹差° | 手臂幅度/GT 原50→分支 |
|---|---:|---:|---:|---|
{case_table}

例如Wayne在第一种子约0.372→0.374，第二种子约1.359→1.360；不能把整体“少动”描述成对所有片段/种子都成立。全部不同方向案例保留，不根据这轮结果重定阈值或挑表现好的片段。

## 接缝附近较集中的jerk仍只是观察

完整180帧有179个相对旋转增量、177个二阶速度差分jerk stencil；15个提交跨边界edge分别为29/39/…/169。每个stencil支持原帧i..i+3，包含任一提交edge即标为接缝邻域，共45/177={100*review['seam_stencil_fraction']:.4f}%位置。分子/分母为原局部旋转增量jerk平方总和，跨全部8对按真实能量加权，不平均各片比例。

| 区域 | GT接缝邻域能量占比 | 原50占比 | 分支占比 |
|---|---:|---:|---:|
{energy}

原50和候选在接缝邻域的能量较GT更集中，手指尤其明显，但多数能量仍在这些邻域之外。不能据此证明提交接缝造成全部抖动，也不能断言加平滑便解决训练、条件或轨迹问题。jerk依然是局部旋转增量有限差分代理，非协变导数。

另一作者复核从相邻quaternion的显式相对乘积、principal旋转向量及math.fsum重算48个区域/方法/片段/种子的能量和RMS，与原SciPy结果一致；SSE按逐帧/不等长提交块/全部关节的正负和守恒。没有将30帧冷块和10帧延续块的RMSE直接相加。

## 分支新增误差的具体位置

按看过结果后的探索排序，Solomon seed244123的手臂净新增SSE为{arm['signed_pose_SSE_delta']:.6f}deg²，占**正新增案例SSE之和**的{100*arm['share_of_positive_case_SSE']:.3f}%，不是占所有净误差或全部绝对误差的比例。RArm1（原RightForeArm）净新增53292.786592deg²高于该例净总量38405.644039，因为其他关节存在负贡献，均保留。

较大的块包括frame150–159（clip10.000–10.667秒、原音频16.667–17.333秒），手臂RMS38.6455→39.8276°、净新增7421.018602deg²；frame140–149和120–129也保留。不能据此把这些片段/关节删掉、只展示最好时刻或用val选择新的采样参数。

手指正新增主要来自Wayne seed244123，占正新增案例之和{100*finger['share_of_positive_case_SSE']:.3f}%，较大的关节为LHandR2/RHandM2/LHandM2，较大块为frame60–69/70–79/50–59。完整376关节、128块及1440帧的正负值存于原件；排序是探索性定位，不是已预注册检验或原因确认。

## 可直接观看的全部8组预览

| 片段 | 种子 | 带原音频视频 | 固定中点截图 |
|---|---:|---|---|
{videos}

![第一种子四片、同一第90帧的原骨架对照](../../{NS}/contact_seed144123_v1.png)

![第二种子四片、同一第90帧的原骨架对照](../../{NS}/contact_seed244123_v1.png)

![全部八组的完整手臂误差轨迹](../../{NS}/all8_arm_error_timeline_v1.png)

所有视频都使用原BVH层级、offset和228通道顺序，原120FPS BVH按rint((100..279)/15×120)采180行；GT旋转与原BVH最大差{max(x['GT_BVH_alignment_max_deg'] for x in render['preview_rows']):.12g}°，0.001°只作数值来源容差。统一固定原首个对齐帧的根、腿及未建模关节，只替换实际141模型旋转；不是完整走位/全身真实性评价。每片跨两种子和三方法共享相机范围，不通过重新缩放掩盖幅度变化。骨架与原系数均不平滑/限速/clipping。

原WAV从100/15秒截12秒，8视频均由ffprobe计帧180、15FPS、12秒，并用ffmpeg完整音视频解码通过。表达面板固定jawOpen/mouthSmileLeft/mouthLowerDownLeft/browInnerUp四通道，不按质量挑通道；显示原系数而非面网格/口型感知验证。固定第90帧用于截图，不按峰值或最佳表现选帧，视频保留全部180帧。

作者查看了两个全片contact sheets、全8组误差图及Solomon中点完整面板；8个视频通过完整解码，但未声称逐一人工看完或完成感知验收。表情原50/候选在整个输出及前缀逐位相同的事实保持。

## 执行与下一项

分析{d['elapsed_seconds']:.3f}秒；渲染全部8视频/8截图/2 contact sheets/完整误差图{render['elapsed_seconds']:.3f}秒，观测峰值RSS{render['peak_rss_bytes']}字节；原30秒分析/180秒render/2GiB RSS/32MiB输出预算保持。时间/RSS是观测检查，未宣称OS硬保证。ffmpeg/ffprobe路径、二进制SHA/id5及源码/输入身份前后核验；所有原8组输出及1992份旧原件保持。

下一项先在CPU核对固定E9训练↔推理契约：音频/人物、旋转统计、CFM预测目标、冷首窗与已知20帧前缀mask、free commit/lookahead支持及buffer/梯度生命周期。以冻结训练来源bank为后续真实零更新前向/梯度或历史干预的准备，不用这些val分数调参数；契约核对本身不能证明质量原因。没有直接训练、优化器step、读取封存输出或把GT历史当正式推理条件。

当前下一项仅设计，未执行新的模型检查。默认RK4/50，CPU模型/CUDA调用0、更新0，梯度科学完成0/2、训练NO_GO，formal_margin=NOT_SET；作者自检independent_review=false，正式论文正文未改。

原件：[冻结CPU协议](../../{NS}/protocol_v1.json)、[完整逐帧/块/关节诊断](../../{NS}/residual_metrics_v1.json)、[全部预览与解码回执](../../{NS}/render_receipt_v1.json)、[另一公式与标量复算](../../{NS}/residual_author_audit_v1.json)、[下一项训练/推理契约设计](../../{NS}/next_training_inference_contract_design_v1.json)。
'''
    target=ROOT/RECORD;assert not target.exists();target.write_bytes(body.encode('utf8'))
    after_title('paper-workbench/tasks.md','> **2026-10-13 E262全样本动作诊断/预览**：'+brief+'见[R104](records/2026-10-13-open-validation-residuals-and-previews.md)。\n\n- [x] P1 完成8对/128块/376关节/1440帧、初姿态和相对动作/接缝能量诊断，8组原骨架/音频视频及完整解码，标量与另一quaternion复核；不调候选或val阈值。')
    table('paper-workbench/experiments.md','| E-262 | 全部新val残余动作诊断/预览 | CPU既有四片×两种子；原BVH/音频、全帧保留、无推理 | 8组12秒视频/来源解码PASS；原50首帧35.47°、相对动作44.37°，分支差0.90°；接缝邻域约25%位置含原50约43%/36% arm/finger jerk能量 | [R104](records/2026-10-13-open-validation-residuals-and-previews.md)、[audit](../'+NS+'/residual_author_audit_v1.json) | 仅探索描述与GT对齐，非因果/自然度评分；全部正负误差保留 | 诊断与预览完成，下一项训练/推理源码契约核对，默认50/训练NO_GO |\n')
    table('paper-workbench/records/README.md','| R-2026-10-13-104 | 2026-10-13 | [全样本残余诊断与8组骨架音频预览](2026-10-13-open-validation-residuals-and-previews.md) | E-262；D-215 | 误差具体到起始姿态/轨迹/接缝/关节，全样本展示，作者自检 |\n')
    after_title('paper-workbench/decisions.md','## 2026-10-13 D-215：不以接缝平滑或val调参代替训练/推理契约检查\n\n'+brief+' 原50和分支均有GT差异；这些量不替代自然度评分。先CPU核原E9目标/音频/归一化/冷前缀与已知20帧mask和梯度/buffer契约，再准备固定train来源的真实零更新检查。没有根因确认或训练准入，见[R104](records/2026-10-13-open-validation-residuals-and-previews.md)。\n')
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md'):after_title(path,'> **2026-10-13 E262全样本动作诊断/预览**：'+brief+'见[当前记录]('+RECORD+')。')
    config='bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1/config.json';trainbank='bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/inputs.npz'
    sources=[c.r.snapshot(x) for x in ('models/flow_matching.py','models/transformer.py','trainers/ddpm_beat_trainer.py','utils/prefix_conditioning.py','utils/rotation_contract.py','utils/audio_conditioning.py','datasets/beat.py','assets/probe_e261_open_val_second_seed_v1.py')]
    plan=dict(status='PROPOSED_CPU_TRAINING_INFERENCE_CONTRACT_AUDIT',diagnosis_binding=bind(NS+'/residual_author_audit_v1.json'),config_snapshot=c.r.snapshot(config),fixed_train_bank_binding=bind(trainbank),source_snapshots=sources,checks=['CFM prediction target versus RK4 sampling field and normalization identity','audio/Mel/HuBERT/person conditioning and actual shape/channel contracts','cold zero context versus training-known20-frame prefix masks and probability','free10-frame commit and4-frame lookahead objective support','parameter/buffer and gradient lifecycle for future true zero-update check'],val_scores_must_not_select_parameters_or_thresholds=True,model_calls=0,cuda_calls=0,optimizer_updates=0,checkpoint_deserialization_required=False,runtime_implementation_ready=False,execution_ready=False,authority_issued=False,training_authorized=False,sealed_generated_outputs_read=False,formal_margin='NOT_SET',training_admission='NO_GO')
    c.save('next_training_inference_contract_design_v1.json',plan);print(json.dumps(dict(status='DOCUMENTED_E262_ALL8_DIAGNOSIS_PREVIEWS',brief=brief),ensure_ascii=False))
def workbench():
    target=ROOT/'logs/e262_workbench_cli_raw_20261013.json';assert not target.exists();rows=[]
    for args in (['update'],['status'],['check','--strict']):
        command=[sys.executable,'-I','-S','-B','-X','utf8','paper-workbench/tools/workbench.py']+args;result=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30);row=dict(attempts=1,command=command,exit_code=result.returncode)
        for kind,raw in (('stdout',result.stdout),('stderr',result.stderr)):row.update({kind+'_base64':base64.b64encode(raw).decode('ascii'),kind+'_bytes':len(raw),kind+'_sha256':hashlib.sha256(raw).hexdigest(),kind+'_text':raw.decode('utf8','replace')})
        rows.append(row)
    with target.open('xb') as f:f.write((json.dumps(rows,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode('utf8'))
    print(json.dumps(dict(exit_codes=[x['exit_code'] for x in rows],status_output=rows[1]['stdout_text'],check_output=rows[2]['stdout_text']),ensure_ascii=False))
def finalize():
    c.r.framework_free();p=c.load(NS+'/protocol_v1.json');d=c.load(NS+'/residual_metrics_v1.json');render=c.load(NS+'/render_receipt_v1.json');review=c.load(NS+'/residual_author_audit_v1.json');old=c.load(NS+'/preservation_v1.json')
    assert len(old['protected'])==1992
    for x in old['protected']+p['inputs']+p['sources']+list(p['tools'].values())+[review['source_snapshot']]:c.r.verify(x)
    assert d['status']=='COMPLETE_ALL8_OPEN_VAL_RESIDUAL_DIAGNOSIS' and len(d['case_rows'])==8 and len(d['commit_block_rows'])==128 and len(d['joint_rows'])==376 and len(d['per_frame_rows'])==1440 and len(d['prefix_gap_rows'])==128 and len(d['math_fsum_and_previous_score_checks'])==32
    assert review['status']=='PASS_AUTHOR_ALL8_RESIDUAL_AND_PREVIEW_AUDIT' and not review['blocking_findings'] and not review['independent_review'] and len(review['independent_quaternion_scalar_energy_checks'])==48 and review['diagnosis_binding']==bind(NS+'/residual_metrics_v1.json') and review['render_binding']==bind(NS+'/render_receipt_v1.json')
    assert render['status']=='COMPLETE_ALL8_ORIGINAL_BVH_AUDIO_PREVIEWS' and len(render['preview_rows'])==8 and len(render['contact_sheet_bindings'])==2 and render['all8_pairs_retained'] and render['frame_selection_fixed_at90_not_quality_ranked'] and render['elapsed_seconds']<180 and render['peak_rss_bytes']<2<<30
    for row in render['preview_rows']:
        assert row['full_audio_video_decode_passed'] and row['video_frames']==180 and row['fps']==15 and row['GT_BVH_alignment_max_deg']<.001 and row['audio_start_seconds']==100/15 and row['same_camera_across_methods_and_seeds']
        for key in ('video_binding','silent_binding','poster_binding'):assert bind(row[key]['path'])==row[key]
    assert not any(x['model_calls'] or x['cuda_calls'] or x['optimizer_updates'] for x in (d,render,review))
    plan=c.load(NS+'/next_training_inference_contract_design_v1.json');assert plan['model_calls']==plan['cuda_calls']==plan['optimizer_updates']==0 and not plan['authority_issued'] and not plan['execution_ready'] and not plan['training_authorized']
    for x in plan['source_snapshots']+[plan['config_snapshot']]:c.r.verify(x)
    thesis=bind('article/thesis_draft.md');assert thesis['bytes']==88504 and thesis['sha256']=='35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a'
    cli_path='logs/e262_workbench_cli_raw_20261013.json';cli=json.loads((ROOT/cli_path).read_bytes());assert [x['exit_code'] for x in cli]==[0,0,1] and '27 open / 233 done' in cli[1]['stdout_text'] and 'manuscript flags : 0' in cli[1]['stdout_text'] and 'broken links     : 0' in cli[1]['stdout_text'] and cli[2]['stdout_text'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks']
    for row in cli:
        for kind in ('stdout','stderr'):
            raw=base64.b64decode(row[kind+'_base64'],validate=True);assert len(raw)==row[kind+'_bytes'] and hashlib.sha256(raw).hexdigest()==row[kind+'_sha256'] and raw.decode('utf8','replace')==row[kind+'_text']
    dash=ROOT/'paper-workbench/DASHBOARD.md';text=dash.read_text('utf8');text=re.sub(r'(?m)^1\. .*$', '1. CPU核对固定E9训练↔推理目标/归一化/音频/冷与已知20帧mask/commit-lookahead及buffer梯度契约，为固定train零更新检查准备；不根据val调参。',text,count=1);i=text.index('\n')+1
    text=text[:i]+'\n> **当前E262全部8组诊断/骨架原音频预览完成**：原50首帧GT差35.47°、相对动作差44.37°，分支手臂差仅0.90°；约25%接缝邻域含原50约43%/36% arm/finger jerk能量。观察非根因/感知评分，下一项训练推理契约核对；默认50/训练NO_GO。见[R104](records/2026-10-13-open-validation-residuals-and-previews.md)。\n'+text[i:];dash.write_bytes(text.encode('utf8'))
    with (ROOT/RECORD).open('ab') as f:f.write('\n\n工作台update/status/check --strict各一次，退出码0/0/1；27开放/233完成、正文标记0、断链0。strict仅现有缺致谢与开放任务；CLI原件保留。1992份旧原件SHA/id5不变、正式正文未改，八份最终文档绑定，作者自检非独立评审。\n'.encode('utf8'))
    docs=[bind(path) for path in DOCS];wb=c.save('workbench_check_v1.json',dict(commands=cli,command_evidence_binding=bind(cli_path),documentation_bindings=docs,independent_review=False))
    docreview=c.save('documentation_self_review_v1.json',dict(status='PASS_ALL8_CPU_DIAGNOSIS_PREVIEW_DOCUMENTATION',author_is_reviewer=True,independent_review=False,blocking_findings=[],documentation_bindings=docs,workbench_binding=wb,actual_audit_binding=bind(NS+'/residual_author_audit_v1.json'),all8_media_links_present=True,all_sample_and_signed_errors_retained=True,GT_fidelity_not_perception_boundary_disclosed=True,no_additive_pose_motion_decomposition_claim=True,positive_case_SSE_denominator_disclosed=True,all8_video_manual_watching_not_claimed=True,OS_hard_limit_not_claimed=True,formal_margin='NOT_SET',training_admission='NO_GO'))
    names={'preservation_v1.json','protocol_v1.json','residual_metrics_v1.json','render_receipt_v1.json','residual_author_audit_v1.json','next_training_inference_contract_design_v1.json','workbench_check_v1.json','documentation_self_review_v1.json','contact_seed144123_v1.png','contact_seed244123_v1.png','all8_arm_error_timeline_v1.png'}
    for clip in p['clips']:
        for pair in p['pairs']:
            name=clip.split('_')[1]+'_'+str(pair['seed']);names|={name+'_mid_v1.png',name+'_silent_v1.mp4',name+'_gt50branch_v1.mp4'}
    assert len(names)==35 and {x.name for x in OUT.iterdir()}==names
    extra=['assets/audit_e262_open_val_residuals_v1.py','assets/document_e262_open_val_residuals_v1.py']
    for path in extra:compile((ROOT/path).read_bytes(),path,'exec',dont_inherit=True)
    final=c.save('final_receipt_v1.json',dict(status='COMPLETE_ALL8_OPEN_VAL_CPU_DIAGNOSIS_PREVIEW_ARCHIVE',artifact_bindings=[bind(x.relative_to(ROOT).as_posix()) for x in sorted(OUT.iterdir())],documentation_bindings=docs,source_snapshots=p['sources']+[c.r.snapshot(path) for path in extra],previous=p['previous'],protected_files=1992,protected_raw_and_id5_unchanged=True,formal_thesis_body=thesis,documentation_review_binding=docreview,independent_review=False,all8_saved_pairs_retained=True,video_previews=8,video_frames_each=180,video_audio_full_decode_passed=True,model_calls=0,cuda_calls=0,optimizer_updates=0,training_authorized=False,default_solver='RK4/50',quality='EXPLORATORY_SAVED_OUTPUT_GT_FIDELITY_DIAGNOSIS_ONLY',formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO',next_CPU_contract_audit_design_only=True))
    assert {x.name for x in OUT.iterdir()}==names|{'final_receipt_v1.json'}
    print(json.dumps(dict(status='COMPLETE_ALL8_OPEN_VAL_CPU_DIAGNOSIS_PREVIEW_ARCHIVE',binding=final,members=len(names)+1,protected_files=1992,encoded_output_bytes=c.export_bytes())))
if __name__=='__main__':
    if sys.argv[1:]==['--document']:document()
    elif sys.argv[1:]==['--workbench']:workbench()
    elif sys.argv[1:]==['--finalize']:finalize()
    else:raise ValueError('Explicit document, workbench or finalize mode required')
