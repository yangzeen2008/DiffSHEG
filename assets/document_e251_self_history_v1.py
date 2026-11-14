"""Write current full-chain development evidence without editing the thesis body."""
from pathlib import Path
import json
ROOT=Path(__file__).absolute().parents[1];NS='logs/e251_self_history_quality_20261013';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-13-e9-self-history-quality.md'
def after_title(path,text):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n')+1;p.write_bytes(raw[:i]+b'\n'+text.encode('utf8')+b'\n'+raw[i:].lstrip(b'\r\n'))
def table(path,rows):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n',raw.index(b'|---'))+1;p.write_bytes(raw[:i]+rows.encode('utf8')+raw[i:])
def main():
    a=json.loads((OUT/'actual_outcome_v1.json').read_bytes());q=json.loads((OUT/'quality_metrics_v1.json').read_bytes());v=json.loads((OUT/'quality_algebra_review_v1.json').read_bytes())
    assert a['status']=='PASS_COMPLETE_SELF_HISTORY_GENERATION' and q['status']=='COMPLETE_DEVELOPMENT_DESCRIPTIVE_QUALITY_SCORE' and v['status']=='PASS_ALTERNATE_FORMULA_RAW_QUALITY_AUDIT'
    stats={(r['steps'],r['scope']):r['statistics'] for r in q['aggregate_rows']}
    complete50,complete25=stats[(50,'complete180')],stats[(25,'complete180')]
    def percent(x,y):return 100*(y/x-1)
    arm_change=percent(complete50['pose']['arm']['pose_rms_deg'],complete25['pose']['arm']['pose_rms_deg'])
    mouth_change=percent(complete50['face']['mouth_jaw']['rmse'],complete25['face']['mouth_jaw']['rmse'])
    brief=f'完整自身历史对照已实测：25步比50步约快2.04–2.05倍；合并手臂误差+{arm_change:.2f}%、嘴/颌误差+{mouth_change:.2f}%；Solomon单例嘴/颌+16.37%。保留50步默认，训练NO_GO。'
    p=ROOT/RECORD;assert not p.exists()
    timing=''
    for seed in (144123,244123):
        r50=next(r for r in a['results'] if r['seed']==seed and r['steps']==50);r25=next(r for r in a['results'] if r['seed']==seed and r['steps']==25)
        timing+=f"| {seed} | {r50['sampling_seconds']:.7f} | {r25['sampling_seconds']:.7f} | {a['paired_50_over_25_ratios'][str(seed)]:.6f} |\n"
    metrics=[('手臂姿态RMS误差°','pose','arm','pose_rms_deg'),('手指姿态RMS误差°','pose','finger','pose_rms_deg'),('嘴/颌原系数RMSE','face','mouth_jaw','rmse'),('手臂最大相邻转角°','pose','arm','step_max_deg'),('手臂提交接缝最大转角°','pose','arm','seam_step_max_deg'),('手臂速度/GT','pose','arm','speed_over_gt'),('手臂幅度/GT','pose','arm','amplitude_over_gt'),('手指jerk代理/GT','pose','finger','jerk_over_gt')]
    rows=''
    for title,section,group,key in metrics:
        x,y=complete50[section][group][key],complete25[section][group][key]
        rows+=f'| {title} | {x:.8f} | {y:.8f} | {percent(x,y):+.3f}% |\n'
    body=f'''# E9完整自身历史链的25/50步效率与质量权衡

日期：2026-10-13；E-251；D-204；R-2026-10-13-093。

{brief} 真实生成PASS_COMPLETE_SELF_HISTORY_GENERATION，质量评分COMPLETE_DEVELOPMENT_DESCRIPTIVE_QUALITY_SCORE。quality=EVALUATED_OPEN_DEVELOPMENT_ONLY、formal margin=NOT_SET、完整梯度0/2，未改变默认推理、参数或正式论文正文。

## 冻结设计与完整生成

固定原E9 checkpoint、原开放条件bank和四条train片：Wayne 1_wayne_0_114_114、Scott 2_scott_0_104_104、Solomon 3_solomon_0_81_81、Lawrence 4_lawrence_0_87_87；两个种子144123/244123。按50-A→25-A→25-B→50-B四个新CUDA进程执行，种子规则seed_base+window_index，每对应窗口的实际CUDA RNG state SHA相同。次序有所平衡，但两个种子不是大量独立计时重复，不提供置信区间。

每个batch4链16窗，窗口float32[4,34,192]。首窗提交[0:30]，后窗提交[20:30]；下一窗只使用自身上一窗[10:30]的20帧历史，硬inpaint前缀逐位一致；每链提交180帧，4帧lookahead未提交。生成器只解码Mel/HuBERT、speaker和统计量，GT数组只在生成完成后的CPU评分解码，不用GT prefix。首种子两步数的首窗与E250既有冷输出逐位相同。不同求解器各自滚动自己的历史，未复用50步历史给25步。

实际64个batch窗口：两条50步batch链共6400次forward，两条25步共3200，合计{a['field_calls']}。对应每步数8条clip×seed序列、1440帧槽；唯一GT为4片×180=720帧，跨种子复用。重叠窗口、帧槽及关节槽不当作独立样本。

## 完整链采样成本

| 种子 | 50步采样秒数 | 25步采样秒数 | 50/25比值 |
|---:|---:|---:|---:|
{timing}
每条链的采样秒数由16个同步sampler原QPC整数区间相加，包含首窗cold kernel和实际forward observer预算开销，条件准备/设种子/D2H/保存/状态检查在区间外。另保存完整chain wall区间：首种子50/25为95.4821194/46.8067583秒，第二种子为95.1184658/46.4424283秒。没有额外预热场调用。

整体包含启动、原材料SHA、加载、64窗口、生成导出、状态复核和回收，{a['outer_elapsed_seconds']:.3f}秒；原owner900/worker240/watchdog270/cleanup2秒未扩展。树RSS峰值{a['peak_tree_rss_bytes']}字节，CUDA allocated峰值675012096字节、reserved681574400字节；原RSS4GiB、CUDA2GiB、raw32MiB+reserve1MiB保持。四Popen及最终Job的原物理关闭检查通过、成员为空、cleanup无错误。参数/buffer完整encoder SHA前后不变，requires_grad=false、grad=None、更新0。

## 完整180帧的联合质量描述

| 指标 | 50步 | 25步 | 相对50步变化 |
|---|---:|---:|---:|
{rows}
手臂PCK严格<0.5rad为0.68246528→0.68142361；没有为本轮新定非劣容差。姿态为SO(3)主测地角，表情按原系数评价；动作幅度和速度一并报告。25步手臂幅度没有下降，不能将其较小的最大转角解释成全面的连续性优势：提交接缝最大转角反而略高，手指jerk代理也增加。jerk是局部相邻旋转增量的有限差分描述，不是协变几何导数。

冷启动30帧与后续150帧单独保留。后续150帧手臂RMS为32.94417763→33.19630329°，嘴/颌RMSE为0.08172494→0.08312071。所有48个clip×seed×steps×scope单例行、6个合并行、左右手指/上脸/嘴颌/jawOpen/眉、原范围越界和分母完整保存，不只选合并均值。

## 不能被合并均值掩盖的例外

Solomon、seed144123、完整180帧：手臂误差29.61174967→31.01244495°（+4.73%），嘴/颌RMSE0.06579094→0.07656079（+16.37%），手指jerk代理+11.16%。其冷30帧嘴/颌误差仅+2.14%，后续150帧0.06303581→0.07589792（+20.40%）。这提示该配对在自身历史继续生成时差异扩大；不是因果证明，也不从该例选择训练lambda或平滑参数。该单例完整保留，不删除后重算总体。

## 复算、论文用途与下一项

复用已冻结区域指标公式；另从原始生成数组用直接rotvec→quaternion点积角和Python math.fsum复算54行手臂RMS/PCK及嘴/颌RMSE，数值及计数一致。这是作者的第二种公式核对，independent_review=false，不冒称独立评审。历史1600份原件raw/id5不变。

可用于论文的有限叙述：在四条已见训练片、两种子、完整自身历史的开发实验中，RK4/25将采样耗时降至RK4/50的约一半，合并姿态和表情误差略增，并存在明显逐片例外。因此是效率—质量权衡的描述性证据，不能写成无损加速、总体非劣、泛化或方法整体优越性。没有匹配官方模型训练预算，也没有正式holdout评价。

保留默认50步；25步继续作为效率候选。下一项针对已保存Solomon配对检查误差扩散位置与动作/表情预览，再决定正式独立验证设计；不通过排除异常片、美化后处理或修改本轮容差取得准入。合并反向完整梯度逐参数等价仍0/2，旧失败和训练NO_GO保持。

原件：[冻结协议](../../{NS}/protocol_v1.json)、[生成实际结果](../../{NS}/actual_outcome_v1.json)、[全部质量统计](../../{NS}/quality_metrics_v1.json)、[第二公式复算](../../{NS}/quality_algebra_review_v1.json)。所有窗口、提交链、每窗随机流/实际计数/QPC区间和四进程关闭原件在相同目录保留。
'''
    p.write_bytes(body.encode('utf8'))
    after_title('paper-workbench/tasks.md','> **2026-10-13 最新实测 E251**：'+brief+'见[R093](records/2026-10-13-e9-self-history-quality.md)。\n\n- [x] P1 完成四个新GPU进程的完整自身历史25/50链、9600次真实场调用、180/30/150帧联合评分及逐片例外复算；默认50保持，非劣/训练未准入。')
    table('paper-workbench/experiments.md','| E-251 | E9完整自身历史25/50链 | 四train片/两种子/16窗/180提交帧，9600实际forward；零更新 | 完整链约2.04–2.05倍成本差；合并手臂+0.66%、嘴/颌+1.10%；Solomon单例嘴/颌+16.37%；关闭通过 | [R093](records/2026-10-13-e9-self-history-quality.md)、[quality](../'+NS+'/quality_metrics_v1.json) | 开发集效率—质量权衡；非无损/非劣/泛化 | 生成与描述评分完整；默认50，训练NO_GO |\n')
    table('paper-workbench/records/README.md','| R-2026-10-13-093 | 2026-10-13 | [E9完整自身历史效率与质量](2026-10-13-e9-self-history-quality.md) | E-251；D-204 | 完整生成/描述评分，明显Solomon例外；默认50/训练NO_GO，作者自检 |\n')
    after_title('paper-workbench/decisions.md','## 2026-10-13 D-204：25步作为效率候选，保留50步默认与完整逐片例外\n\n'+brief+' 完整链自身历史与每窗随机流已核验；不能从合并小变化宣称总体非劣。Solomon后续150帧嘴/颌+20.40%，下一项检查保存配对的差异扩散与可视预览，不筛掉例外或改容差。quality为开放开发集描述评价；完整梯度0/2、正式非劣门限未设。见[R093](records/2026-10-13-e9-self-history-quality.md)。\n')
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md'):after_title(path,'> **2026-10-13 最新实测 E251**：'+brief+'见[当前记录]('+RECORD+')。')
    print(json.dumps(dict(status='DOCUMENTED_E251_DEVELOPMENT_TRADEOFF',brief=brief),ensure_ascii=False))
if __name__=='__main__':main()
