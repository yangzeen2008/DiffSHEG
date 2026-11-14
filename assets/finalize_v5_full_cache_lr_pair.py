"""Document completed E094 from verified, saved outputs; no GPU/model execution."""
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/full_cache_lr_pair_v1'
RECORD=ROOT/'paper-workbench/records/2026-09-25-v5-full-cache-lr-transfer.md'


def read(name):return json.loads((OUT/name).read_text(encoding='utf-8-sig'))
def write(name,value):(OUT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')


def main():
    summary,report,verify=read('summary.json'),read('report.json'),read('verification.json')
    assert verify['status']=='PASS' and read('ground_truth_contract.json')['status']=='PASS'
    contract=read('analysis_contract.json')
    assert all(hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==v for k,v in contract['source_hashes'].items())
    assert read('visual_metadata.json')['full_decode']=='PASS'
    models=summary['models']
    def value(label,mode,key):return models[label][mode]['global'][key]
    columns=[('e4','teacher'),('control','teacher'),('low_lr','teacher'),
             ('e4','rolling'),('control','rolling'),('low_lr','rolling')]
    rows=[]
    for key,name,places in (
        ('arm_jerk_ratio','手臂段内jerk/GT',3),('arm_pose_rms_deg','手臂姿态RMS/°',3),
        ('finger_pose_rms_deg','手指姿态RMS/°',3),('finger_jerk_ratio','手指段内jerk/GT',3),
        ('arm_speed_ratio','手臂速度/GT',3),('arm_excursion_ratio','窗口手臂幅度/GT',3),
        ('boundary_arm_jerk_ratio','条件边界手臂jerk/GT',3),('stitched_arm_jerk_ratio','拼接整链手臂jerk/GT',3),
        ('face_rmse','全脸系数RMSE',5),('mouth_jaw_rmse','嘴/颌系数RMSE',5),('jaw_open_rmse','jawOpen RMSE',5)):
        rows.append('| '+name+' | '+' | '.join(f'{value(a,b,key):.{places}f}' for a,b in columns)+' |')
    per_chain=[]
    for teacher,rolling in zip(summary['paired_low_lr_vs_control']['teacher']['chains'],summary['paired_low_lr_vs_control']['rolling']['chains']):
        per_chain.append(f"| {teacher['start']} | {teacher['arm_jerk_change_percent']:+.2f}% | {rolling['arm_jerk_change_percent']:+.2f}% | {rolling['pose_error_change_percent']:+.2f}% | {rolling['face_error_change_percent']:+.2f}% |")
    decreases={label:100*(1-value(label,'rolling','arm_jerk_ratio')/value('e4','rolling','arm_jerk_ratio')) for label in ('control','low_lr')}
    original=RECORD.read_text(encoding='utf-8')
    old='用户在R-091提出的具体迁移对照后要求“好继续推进”，本轮执行E-094。**两组5轮训练均完成并保存Adam1510步终点，正在进行零更新纯输出评估；尚无终点质量结论。**'
    new='用户在R-091提出的具体迁移对照后要求“好继续推进”，本轮完成E-094。**完整数据继续训练确实降低了纯输出抖动，但低LR没有全面优于同预算原LR：自身历史手臂jerk为1.595对1.414×GT，幅度则保留95.7%对80.6%，两者姿态误差仍约31°。本轮不晋升任何模型或修改默认。**'
    assert old in original
    original=original.replace(old,new,1)
    section=f'''

## 完整终点结果

三份模型×两种历史×原100窗均完成。下表为相同物理支持上的全局RMS/比例，不是五条链比例的简单均值；不能直接与E-092/093“两条已见片段×两种子均值”拼接比较。段内指标只取每窗20–29帧，条件边界排除每链无条件首窗。每种条件共1000提交帧，五条链来自四位说话人、五段源片。

| 指标 | E4真实历史 | 原LR真实历史 | 低LR真实历史 | E4自身历史 | 原LR自身历史 | 低LR自身历史 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

相对E4，自身历史手臂段内jerk在原LR下降{decreases['control']:.2f}%，低LR下降{decreases['low_lr']:.2f}%。这表明同一架构、正式数据和零后处理生成仍能通过继续训练明显降低该指标；原E4只有5轮，不能当作充分收敛或架构能力上限。

但原LR更低的jerk同时伴随速度只有GT的88.2%、窗口幅度80.6%。低LR速度接近GT的100%、幅度95.7%，手指jerk和全脸系数误差也略好；相对原LR，其自身历史手臂jerk反而高12.76%、条件边界jerk高24.60%，全关节旋转MSE高2.84%、手指姿态RMS高4.01%。真实历史手臂姿态误差也高4.50%。因此不存在各项指标都更好的赢家，不能把低LR从两片段能力实验直接推广成正式训练最优方案。

两组自身历史姿态误差仍31.59°/31.24°，远高于各自真实历史的19.37°/20.24°；表情系数RMSE仍0.1261/0.1248。偏差没有随jerk同幅度下降。这里只是与单条GT的保真诊断，不是自然度、语义匹配或音唇同步的替代评价，也没有使用旧能力门槛认证正式可用质量。

![正式全数据LR配对结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/full_cache_lr_pair_v1/full_cache_lr_comparison.png)

## 逐链差异：低LR相对原LR

百分比为相同链/条件下的相对变化，负数表示该误差或jerk变低。全部五条链均列出，不选择好看的片段。低LR自身历史的手臂jerk在4/5链更高；表情虽全局略好，链1000和3000仍分别恶化9.89%和13.52%。

| 起点 | 真实历史手臂jerk | 自身历史手臂jerk | 自身历史手臂姿态RMS | 自身历史全脸RMSE |
|---|---:|---:|---:|---:|
{chr(10).join(per_chain)}

## 事后幅度背景检查

看到jerk与幅度的取舍后，另外从已保存指标计算了描述项`(J/V)/(J_GT/V_GT)`，等于`jerk_ratio/speed_ratio`，未修改输出、阈值或主终点。原LR/低LR真实历史为1.6934/1.6965，自身历史为1.6033/1.5952；低LR相对变化仅+0.18%/−0.50%。两者原始jerk差异伴随相近比例的速度差异，提示幅度背景必须同时看。

这是**事后描述项，不是预注册准入门槛**。全局J/V接近并不能证明全部差异只是等比例缩放、频谱完全相同，或感知质量相等。它支持避免只按原始jerk选模型，不能替代逐链/逐关节和视觉验证。[算术与限制](../../bvh_output/root_motion_validation/principal_v5_temporalA/full_cache_lr_pair_v1/amplitude_context.json)。

## 执行与独立核验

主运行{report['elapsed_seconds']:.2f}秒（约48分钟），其中两组训练635.40/676.27秒；E4、原LR、低LR各两种历史评估分别{report['evaluation']['e4']['seconds']:.2f}/{report['evaluation']['control']['seconds']:.2f}/{report['evaluation']['low_lr']['seconds']:.2f}秒。峰值CUDA分配7285.72MiB，均在冻结上限内。未出现运行STOP、重试、缩批、改变训练量或预算扩展。

6项已有累积尾批/时序支持检查通过；新增指标的同值输入和已知0.03表情偏移两项合成检查通过。离线分析器的第一次导入因旧能力脚本替换`datasets`包导致`ShowDataset`不可见；在任何质量输出产生前修正了分析器导入顺序并通过两项合成检查，未改训练/采样源码或重启实验。随后冻结分析实现SHA，与最终执行一致。

独立CPU核验通过：两组各1505条训练记录、755次新增Adam更新、5次完整排列和192,340次样本访问；最终模型/Adam hash和1510步计数；原配置数值差异仅LR；58项运行源码和缓存统计绑定；600窗输出、30组链/历史/模型指标复算，以及全部时间/显存预算。两组首步损失和裁剪梯度都与丢弃smoke逐值一致。R-016/017/052预留候选链未读取。

本轮原始GT与旧100窗归档交叉核验：表情和音频逐值相同，最大旋转差0.000183°，在0.001°容差内。E4与两个终点均按同一当前源码重新生成，未声称当前源码等于历史训练指纹，或batch5新随机流等于旧串行归档。

[同音频四栏视频](../../bvh_output/root_motion_validation/principal_v5_temporalA/full_cache_lr_pair_v1/val_chain0_comparison.mp4)固定选择链0，展示GT、E4、原LR、低LR的自身历史结果，200提交帧/15FPS。GT对原BVH最大误差0.0000103°；完整解码与0/5/10秒代表帧检查通过，图表标签完整。根与下半身固定、无脸模、无后处理，有标签诊断视频不作为盲评或自然度认证。

## 判断与下一阶段

这轮证据不支持“底层完全学不会”：同一架构的全数据续训已使纯输出jerk显著降低；结合上一轮已见能力实验，不能将早期模型或一次LR迁移的结果写成原理不可能。但它也否定“统一降低LR就能解决”的简单推广。当前尚需区分收敛阶段、幅度保留、滚动姿态偏差及手指/表情取舍，不能只追求一个抖动数字。

下一项优先问题是**降LR的时机**：若继续有界训练，拟以本轮原LR E9权重和完整Adam1510步为共同起点，保持正式数据/损失/前缀策略，再比较维持LR与延后降LR的固定短预算终点，查看是否能同时保住幅度与降低jerk。两组必须同批次/随机流，训练前重新冻结范围和预算；原100窗仍只作为已知开发回归，预留确认链不用于选参数。本轮未启动该实验，没有扩展至20/500轮或修改生产默认。

## 完整产物

- [运行报告与两份checkpoint身份](../../bvh_output/root_motion_validation/principal_v5_temporalA/full_cache_lr_pair_v1/report.json)
- [所有指标与逐链差异](../../bvh_output/root_motion_validation/principal_v5_temporalA/full_cache_lr_pair_v1/summary.json)
- [独立CPU核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/full_cache_lr_pair_v1/verification.json)
- [与原100窗GT的物理/表情/音频对齐](../../bvh_output/root_motion_validation/principal_v5_temporalA/full_cache_lr_pair_v1/ground_truth_contract.json)
- [分析实现冻结](../../bvh_output/root_motion_validation/principal_v5_temporalA/full_cache_lr_pair_v1/analysis_contract.json)
- [视觉源绑定](../../bvh_output/root_motion_validation/principal_v5_temporalA/full_cache_lr_pair_v1/visual_metadata.json)
- [原LR E9](../../checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar) / [低LR E9](../../checkpoints/beat/beat_FM_aa_principal_v5_full_lr_low_lr_v1/model/ckpt_e009.tar)
'''
    assert '## 完整终点结果' not in original
    RECORD.write_text(original+section,encoding='utf-8')
    short='**E-094完成：全数据续训降低抖动，低LR不是全面赢家**。同E4/Adam755，两组各5轮；自身历史手臂jerk从2.840降至原LR1.414/低LR1.595×GT，幅度却为80.6%/95.7%，姿态仍31.59°/31.24°。低LR手指jerk和全脸误差略好，但边界jerk高24.6%、全关节旋转MSE高2.84%。48分钟完成，600窗/30组复算通过，图和视频已核验；原100窗是已知回归，未改默认或读取预留确认链。下一步优先检验降LR时机，未启动追加训练。'
    for path,marker,link in (
        (ROOT/'PROGRESS.md','> **E-094进行中：','paper-workbench/records/2026-09-25-v5-full-cache-lr-transfer.md'),
        (ROOT/'paper-workbench/tasks.md','> **E-094正在执行**：','records/2026-09-25-v5-full-cache-lr-transfer.md')):
        text=path.read_text(encoding='utf-8');lines=text.splitlines()
        matching=[i for i,line in enumerate(lines) if line.startswith(marker)];assert len(matching)==1
        lines[matching[0]]='> '+short+f'见[完整配对结果]({link})。'
        path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text(encoding='utf-8');lines=text.splitlines()
    i=next(i for i,line in enumerate(lines) if line.startswith('| E-094 |'))
    lines[i]='| E-094 | v5正式全数据LR迁移配对 | E4/Adam755；LR2e-4与2e-5各5轮；全38,468窗/原batch256/前缀；原100窗双历史 | 自身历史jerk2.840→1.414/1.595×GT，幅度80.6%/95.7%，姿态31.59°/31.24°；低LR有细节收益但边界更差；48分钟完成，600窗/30组核验通过 | [图、视频、逐链与完整证据](records/2026-09-25-v5-full-cache-lr-transfer.md) | 已知回归显示训练收益与幅度/抖动取舍；非独立泛化/质量认证 | **完成；低LR未全面胜出，不改默认** |'
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    path=ROOT/'paper-workbench/tasks.md';text=path.read_text(encoding='utf-8')
    marker='- [x] E-093固定低LR'
    index=text.index(marker)
    text=text[:index]+'- [x] E-094正式全数据LR迁移完成：两组各5轮/755更新，完整Adam与600窗输出核验；jerk降低但幅度/保真存在取舍，低LR未全面胜出，不改默认。图与视频见[结果](records/2026-09-25-v5-full-cache-lr-transfer.md)。\n'+text[index:]
    path.write_text(text,encoding='utf-8')
    write('visual_review.json',{'status':'PASS','reviewed':['full_cache_lr_comparison.png','video_frame_000.png','video_frame_075.png','video_frame_150.png'],
        'layout':'Labels readable, four matched panels, consistent framing, no clipping; full video decode passed.',
        'quality_claim':'Diagnostic rendering QA only; no blind motion/face naturalness claim.'})
    write('completion.json',{'status':'COMPLETE_VERIFIED_NOT_PRODUCTION','local_time':time.strftime('%Y-%m-%d %H:%M:%S'),
        'main_run_seconds':report['elapsed_seconds'],'extra_training_after_frozen_endpoints':False,
        'training_source_count':58,'analysis_source_contract_match':True,'verification':'PASS','visual_qa':'PASS',
        'conclusion':'Both continuations lower jerk relative to E4; lower LR preserves more excursion but does not dominate original LR. Rolling fidelity unresolved.',
        'record':str(RECORD)})
    write('status.json',{'stage':'COMPLETE_VERIFIED_NOT_PRODUCTION','main_run_seconds':report['elapsed_seconds'],
                         'verification':'PASS','visual_qa':'PASS','active_training_or_sampling':False})
    print(str(RECORD))


if __name__=='__main__':main()
