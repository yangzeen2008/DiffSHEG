# -*- coding: utf-8 -*-
"""Write the E096 workbench record from verified saved-output statistics."""
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_face_bias_v1'
RECORD = ROOT/'paper-workbench/records/2026-09-25-v5-facial-bias-localization.md'


def read(name):
    return json.loads((OUT/name).read_text(encoding='utf-8'))


def main():
    s, p, v = read('summary.json'), read('protocol.json'), read('verification.json')
    assert v['status'] == 'PASS' and not RECORD.exists()
    assert read('visual_review.json')['status'] == 'PASS'
    for rel, expected in p['input_hashes'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest() == expected
    names = {'brow':'眉毛','cheek':'脸颊','blink':'眨眼','gaze':'视线','eyelid_squint_wide':'眯眼/睁眼','jaw':'颌部','mouth':'嘴部','nose':'鼻部'}
    region_rows = []
    for c in s['comparisons']['rolling']['groups']:
        g = c['group']
        co, lo = [s['models'][label]['rolling']['groups'][g] for label in ('control','low_lr')]
        region_rows.append(f"| {names[g]} | {c['coefficient_count']} | {co['rmse']:.5f} | {lo['rmse']:.5f} | {c['share_of_net_delta']*100:+.2f}% |")
    chain_rows = []
    net = s['comparisons']['rolling']['low_lr_minus_control_mse']
    for ci, start in enumerate((0,1000,2000,3000,4000)):
        co, lo = [s['models'][label]['rolling']['chains'][ci] for label in ('control','low_lr')]
        change = lo['global']['mse']-co['global']['mse']
        chain_rows.append(f"| {start} | {co['groups']['brow']['rmse']:.4f} → {lo['groups']['brow']['rmse']:.4f} | {co['groups']['blink']['rmse']:.4f} → {lo['groups']['blink']['rmse']:.4f} | {100*change/5/net:.2f}% |")
    coefficient_rows = []
    for c in s['comparisons']['rolling']['coefficients'][:5]:
        coefficient_rows.append(f"| {c['index']} | {c['name']} | {c['share_of_net_delta']*100:.2f}% |")
    global_rows = []
    for label, title in [('e9','起点E9'),('control','E14维持LR'),('low_lr','E14降低LR')]:
        for mode, mt in [('teacher','真实历史'),('rolling','自身历史')]:
            d = s['models'][label][mode]['global']
            global_rows.append(f"| {title} | {mt} | {d['rmse']:.5f} | {d['mean_bias_mse']*1000:.4f} | {d['amplitude_mismatch_mse']*1000:.4f} | {d['temporal_mismatch_mse']*1000:.4f} |")
    text = f'''# R-2026-09-25-094：E-095表情退步的部位与偏差定位

用户要求“好继续推进”，本轮完成E-096：只读取E-095已有输出与对应五段原始GT，没有训练、模型推理、后处理修正或独立留出评估。

**自身历史下，降低LR相对维持LR的全脸净MSE增量，74.41%来自眉毛、16.41%来自眨眼、12.85%来自眯眼/睁眼。按误差形式分解，72.56%来自每条链的均值偏差，28.92%来自变化幅度不匹配，剩余时变项抵消1.48%。**主要线索是部分片段的持续抬眉偏高和眨眼幅度，而非一个可统一解释全脸退步的jerk数字。

## 数据与系数顺序核验

五段原始JSON的51个名称、顺序与维度全部一致。嘴/颌仍为22–48；其余24维明确对应眉毛5、脸颊3、眨眼2、视线8、眯眼/睁眼4、鼻部2。没有发现上一轮分组错位。

首次准备时，旧manifest指向的中间facial52 JSON已不存在，尚未建立协议或计算输出指标；没有把缺失文件当作已验证副本。随后改为绑定实际存在的原始60FPS JSON，按源码中的真实时间戳插值规则重建15FPS目标。全部100窗×34帧×51维与缓存反归一化目标核对，最大绝对差{max(x['max_absolute_coefficient_error'] for x in s['source_checks']):.3g}。历史中间文件缺失状态逐段写入协议；当前原始文件与已保存GT的一致性得到验证，不声称恢复了缺失中间文件的历史hash。

只读取起点0/1000/2000/3000/4000的五条已知链及其源片；源片范围也核对与预留候选起点250/1267/2260/3250不相交。五段来自四位说话人，独立运行的生成链不等于独立受试者。原100窗和本轮分区均属于开发阶段的事后描述，不是新的独立确认。

## 误差如何拆分

每条链保留200提交帧（20窗×10帧），在物理表情系数空间逐维计算。令预测和GT的链内均值为μp/μg，标准差为σp/σg，协方差为cov，则：

`MSE = (μp−μg)² + (σp−σg)² + 2(σpσg−cov)`。

第一项是链内均值偏差，第二项是变化幅度不匹配，第三项是剩余的时变差异。第三项可包含不同步、相位、形状或随机性差异，不能由这个恒等式单独归因。按链/系数先算平方量，再等权汇总；不同片段的正负偏差不会被简单平均抵消。没有用GT均值修改任何输出。

| 模型 | 历史 | 全脸RMSE | 均值偏差MSE×1000 | 幅度不匹配MSE×1000 | 剩余时变MSE×1000 |
|---|---|---:|---:|---:|---:|
{chr(10).join(global_rows)}

真实历史下，低LR相对对照的净MSE增量约78.57%来自剩余时变项，20.39%来自幅度，均值仅1.04%。自身历史下则主要变成均值和幅度问题。这是两种条件下的分布差异；由于原teacher/rolling同时改变手势和表情历史，尚不能区分是眉毛自身回灌、其他模态影响、初始化还是其他因素。

## 部位与具体系数

下面的“贡献”是部位净MSE变化乘其维数/51，再除以全脸净MSE变化。正数为退步，负数为改善，正项之和可超过100%；不能把它误写为每个部位的误差百分比。

| 部位 | 维数 | 原LR自身历史RMSE | 低LR自身历史RMSE | 对全脸净增量的贡献 |
|---|---:|---:|---:|---:|
{chr(10).join(region_rows)}

五维眉毛中，`browOuterUpRight`、`browOuterUpLeft`、`browInnerUp`三项合计贡献67.54%的全脸净MSE增量。加上左右眨眼，前五项共贡献83.95%。这是按结果排序的诊断线索；所有51项都保存在JSON和CSV，没有仅保留变差项目。

| 0起始索引 | 名称 | 对全脸净MSE增量的贡献 |
|---|---|---:|
{chr(10).join(coefficient_rows)}

自身历史的眉毛组变化标准差/GT，原LR为1.457、低LR为1.706；眨眼为1.057、2.045。真实历史时低LR眉毛约1.067、眨眼约1.521。眉毛的均值偏差MSE在低LR真实历史为0.0000966，自身历史为0.03842；同一模型在真实历史下可以维持更接近GT的均值，但这不是自身历史单因素干预的因果证明。

![部位误差与偏差分解](../../bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_face_bias_v1/region_error_decomposition.png)

图的两个面板纵轴范围不同，请按刻度比较；都表示对全脸MSE差值的加权贡献。

## 五条链的分布

| 起点 | 眉毛RMSE：原LR→低LR | 眨眼RMSE：原LR→低LR | 对全脸总增量的贡献 |
|---|---:|---:|---:|
{chr(10).join(chain_rows)}

退步并非每条链的眉毛都更差：0与2000的眉毛反而略好。3000单链贡献约66.48%的全脸净增量，1000约16.16%；3000的眨眼RMSE从0.0856到0.2593尤其明显，说明不能只拿五链均值推广。

具体持续偏差也不是抽象统计：链1000右外眉上抬系数的GT均值0.02297，原LR自身历史0.26328，低LR自身历史0.46371；低LR真实历史仅0.03459。链3000分别为GT0.09733、原LR自身历史0.38114、低LR自身历史0.45678、低LR真实历史0.11416。正偏差支持这些片段存在持续抬眉偏高；其他片段可为负偏差，不应统一加减一个常数。

## 本轮判断与下一项实验

本轮排除了本批输出的系数顺序错位，并把全脸退步缩小为可检查的眉眼问题。现有结果不足以证明“只需平滑”、全部由学习率本身造成，或底层联合生成原理失效。全部结论仍是相对单条GT的系数保真，不能代替自然度、眨眼合理性或音唇同步评价。

下一项适合做**固定模型、固定噪声、固定音频的历史来源单因素重放**：先逐值重现归档输出；每个被测窗口独立使用归档前缀，保持原有手势历史及其余脸部历史不变，分别仅替换眉毛历史、仅替换眨眼历史、同时替换两者为对应GT历史，与原自身历史比较。此阶段不把干预输出再回灌下一窗，避免改变其他历史条件。记录新提交区的均值、幅度、姿态/表情联动及成本，先确认是否有可重复的敏感性，再考虑训练策略。GT历史仅作诊断，不是可部署修复；不能用本轮每链GT偏差直接校正推理。本轮没有启动该重放，也没有混接模型、修改权重或默认推理。

## 核验与产物

5项合成检查覆盖同值、常数偏移、倍幅、反号与常数GT；1530个链/模型/历史/系数的分解恒等式通过，分组51维互斥且完备。六份数组复现E-095全脸指标，输入和源码hash前后不变；CPU分析耗时{v['seconds']:.3f}秒，零模型调用/零更新。图表文字、正负堆叠与单位已检查。

- [分析协议、51维顺序和源文件hash](../../bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_face_bias_v1/protocol.json)
- [完整分区、每维、每链与双历史结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_face_bias_v1/summary.json)
- [逐系数CSV](../../bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_face_bias_v1/coefficients.csv)
- [核验回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_face_bias_v1/verification.json) / [合成检查](../../bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_face_bias_v1/checks.json)
- [可重算分析脚本](../../assets/analyze_v5_late_lr_face_bias.py)
- [上一轮训练与连续生成结果](2026-09-25-v5-late-lr-intervention.md)
'''
    RECORD.write_text(text, encoding='utf-8')
    short = '**E-096完成：表情退步集中于眉眼的均值与幅度**。五段51维顺序及3400帧原始GT对齐通过；自身历史净MSE增量74.41%来自眉毛、16.41%来自眨眼，72.56%为均值偏差。链3000贡献66.48%，不是各链一致退步；低LR在GT历史下偏置很小。1530项分解核验通过，零训练/推理；下一项优先固定其他历史的眉毛/眨眼来源重放，尚未执行。'
    for path, link in [(ROOT/'PROGRESS.md','paper-workbench/records/2026-09-25-v5-facial-bias-localization.md'), (ROOT/'paper-workbench/tasks.md','records/2026-09-25-v5-facial-bias-localization.md')]:
        current = path.read_text(encoding='utf-8')
        marker = '> **E-095完成'
        assert marker in current and '> **E-096完成' not in current
        at = current.index(marker)
        current = current[:at]+'> '+short+f'见[完整定位]({link})。\n\n'+current[at:]
        path.write_text(current, encoding='utf-8')
    path = ROOT/'paper-workbench/experiments.md'
    current = path.read_text(encoding='utf-8'); at = current.index('| E-095 |')
    current = current[:at]+'| E-096 | E-095表情分区与均值/幅度定位 | 六份已保存输出；51维顺序及原始GT核验；每链200提交帧，无模型调用 | 净MSE增量眉毛74.41%、眨眼16.41%；均值项72.56%；链3000贡献66.48%；1530项恒等式通过 | [分区图、逐链与完整数据](records/2026-09-25-v5-facial-bias-localization.md) | 事后描述、已知回归；非历史回灌因果证明或感知评价 | **完成；眉眼历史单因素重放待验证** |\n'+current[at:]
    path.write_text(current, encoding='utf-8')
    path = ROOT/'paper-workbench/tasks.md'; current = path.read_text(encoding='utf-8')
    at = current.index('- [x] E-095同E9')
    current = current[:at]+'- [x] E-096完成已有输出的表情误差定位：原始51维/3400帧对齐，眉毛与眨眼主导净增量、均值偏差主导其形式；1530项分解通过，未调用模型或修改默认。[记录](records/2026-09-25-v5-facial-bias-localization.md)。\n'+current[at:]
    path.write_text(current, encoding='utf-8')
    completion = {'status':'COMPLETE_VERIFIED_NOT_PRODUCTION','local_time':time.strftime('%Y-%m-%d %H:%M:%S'),
        'verification':'PASS','visual_qa':'PASS','model_calls':0,'parameter_updates':0,'default_changed':False,
        'record':str(RECORD),'next':'Single-factor brow/blink history replay, not started.'}
    (OUT/'completion.json').write_text(json.dumps(completion, ensure_ascii=False, indent=2), encoding='utf-8')
    print(str(RECORD))


if __name__ == '__main__':
    main()
