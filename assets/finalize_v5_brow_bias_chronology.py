# -*- coding: utf-8 -*-
"""Publish the completed E101 chronology without altering the sampled evidence."""
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_chronology_v1'
RECORD = ROOT / 'paper-workbench/records/2026-09-25-v5-brow-bias-chronology.md'


def read(name):
    return json.loads((OUT / name).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    assert not RECORD.exists() and not (OUT / 'completion.json').exists()
    s, p, v = (read(n) for n in ('summary.json', 'protocol.json', 'verification.json'))
    assert v['status'] == 'PASS' and read('visual_review.json')['status'] == 'PASS'
    for rel, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT / rel) == expected, rel
    rows = []
    projection_rows = []
    for c in s['chains']:
        values = [c['phases'][name]['mean_bias_rms'] for name in ('initial', 'early', 'middle', 'late')]
        rows.append(f"| {c['start']} | " + ' | '.join(f'{x:.4f}' for x in values) + f" | {c['late_to_initial_bias_rms_ratio']:.2f}× | {c['peak_bias_offset']} | {c['rising_bias_transitions_out_of19']}/19 |")
        projection_rows.append(f"| {c['start']} | {c['descriptive_projection_new_on_history']:.3f} | {c['descriptive_cosine_new_and_history']:.3f} | {c['energy_identity']['cross_term']:.5f} | {c['new_output_level_change_rms']:.4f} | {c['true_level_change_rms']:.4f} |")
    text = f'''# R-2026-09-25-099：眉毛偏移的起点与滚动轨迹

用户在E-100之后要求“好继续推进”，本轮完成E-101。**四段既有训练输出表现为两种轨迹：两条首窗均值偏差小、后段更大；另两条首窗偏差大、后段减轻。没有一条链单调增长，不能归结为统一的历史正反馈放大。** 全部80窗复用，零新网络调用、零参数更新；本轮只做描述性定位与源码入口核对，没有修复后模型结果。

## 同一口径下的时间轨迹

每窗仅用新提交的20–29帧计算五维眉毛的物理系数均值偏差，不把复制的历史混入新输出。窗口偏移0为无历史首窗，1–4为前段，5–9为中段，10–19为后段；这些阶段在本轮计算前已写入协议。阶段值是这些窗均值误差的RMS，**后段不是最后一窗**。不同链各19次增长比较只作描述，不当作独立样本检验。

| 训练起点 | 首窗 | 前段1–4 | 中段5–9 | 后段10–19 | 后段/首窗 | 峰值窗口偏移 | 偏差上升的相邻转移 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

6100与14100的首窗均值偏差分别为0.0240、0.0181，后段为0.2406、0.2949；22100与35100则从0.5396、0.2494降至后段0.2005、0.1230。小首窗偏差不能保证后续稳定，大首窗偏差也不必持续增加。因此不能用汇总均值下降宣称四条链改善，也不能仅凭首窗均值偏差小就认定后续安全。本轮没有做首窗干预，不能证明首窗校准必定有效或必定无效。

14100在首次滚动窗口的20帧输入历史均值偏差只有**0.00934**，新生成10帧却达到**0.19782**。这说明该处的大新段偏差不能仅由“输入历史均值已经很大”描述；但它没有排除历史形状误差、音频内容变化、采样随机性和模型条件响应等因素，不是对任一因素的因果归因。

![四段逐窗偏移](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_chronology_v1/bias_chronology.png)

合并四条链，首窗均值偏差RMS为{s['pooled_phases']['initial']['mean_bias_rms']:.4f}，后段为{s['pooled_phases']['late']['mean_bias_rms']:.4f}，会掩盖两条增长链。首窗/后段的均值项分别占提交误差能量的{s['pooled_phases']['initial']['mean_error_energy_fraction']*100:.2f}%/{s['pooled_phases']['late']['mean_error_energy_fraction']*100:.2f}%。这里的分解描述相对GT的系数误差；恒定均值偏差本身不产生jerk，不能把它直接写成“抖动解释率”。0.03线只沿用E-100工程参考，既不是感知阈值，也不等于完整提交RMSE通过。

## 排除复制结构造成的假反馈证据

记新10帧的均值误差为`b_k`，输入20帧均值误差为`h_k`。由于步长10、历史20且输出前缀逐值复制，`h_k=(b_(k-2)+b_(k-1))/2`（k≥2）；k=1则由无历史首窗10–19帧误差与首窗提交误差各占一半。这是数据拼接恒等式，高历史自相关本来就会发生，不能直接称为模型记忆、反馈系数或不稳定特征根。

另记预测新段相对预测历史的均值变化为`q_k`，对应真值变化为`a_k`。则`b_k=h_k+(q_k-a_k)`。我们记录实际新变化与真实变化，避免把真值的表情起落算成模型绝对漂移。该残差不是统计学独立创新，也没有因果含义。误差能量恒等式含交叉项：`E[b²]=E[h²]+2E[h·(q-a)]+E[(q-a)²]`，不能将三个项当作互不重叠的正贡献比例。

| 起点 | 新段偏差在历史偏差上的总体投影 | 总体方向余弦 | 能量交叉项 | 预测均值变化RMS | 真值均值变化RMS |
|---|---:|---:|---:|---:|---:|
{chr(10).join(projection_rows)}

四条链的总体投影均小于1、交叉项均为负；而两条链后段误差仍变大。这不支持用一个“固定大于1的增益不断放大原偏移”的简单模型概括轨迹。投影是沿既有轨迹的描述量，**不是干预测得的闭环增益**，小于1同样不能证明系统稳定。

## 源码入口与修复约束

当前历史至少通过两条路径进入表情主干，并继续影响手势：

1. [FM采样](../../models/flow_matching.py#L247)每个RK4子步把已知区替换成`(1-t)·history+t·fixed_noise`，随后状态进入[动作输入嵌入](../../models/transformer.py#L577)。历史均值在这条路径随`1-t`进入；不能误写成所有ODE时刻都直接使用干净历史。
2. 同时，[显式前缀嵌入](../../models/transformer.py#L578)把干净历史及mask编码并加到隐藏状态。只把这个嵌入中的历史去均值，状态路径依然含有原均值；不能声称已消除历史基线依赖。
3. [表情到手势条件](../../models/transformer.py#L796)使用端点表情估计，已知区再替换成供应历史。`detach`阻止该条件的反向梯度，不阻止前向数值影响。表情机制改动仍需核对手势质量，不能仅看眉毛指标。

这几条路径是源码事实；本轮没有测各路径的因果贡献。直接在现有检查点外面减均值也会改变它熟悉的输入分布，且不解决正确绝对表情水平从何而来，暂不把它接入生产推理。

## 下一步：先检验每窗基线是否可预测

E-100否决了“保留大历史偏移再短窗渐回”的固定候选；E-101进一步说明仅凭首窗均值偏差不能判断后续轨迹，首窗校准是否足够仍须干预验证。下一机制应同时覆盖无历史初始化和后续每窗更新，而不是假设所有错误只来自递增历史。

具体下一项是**仅用可用音频特征和说话人信息，检查五维眉毛平均水平的可预测性**：在训练开发数据中按完整clip分组，冻结一个小型基线预测器，与说话人常量及当前模型比较；拟合片段和检查片段分开，保留真实水平变化与逐片结果，不动预留确认链。该检查通过后才考虑“基线与变化形状分开”的模型设计，并核对上面两条历史入口、首窗无历史路径、训练与推理标签一致性以及对手势条件的影响。当前还没有证明音频足以确定眉毛基线；若独立片段不优于简单基线，不以继续加层或长期训练掩盖失败。

这是一项待执行方案，本轮没有拟合基线头、更新权重、改变推理或训练默认，也没有启动GPU工作。GT均值只用于离线评价，不能作为未来可部署推理的输入。数据只有四段训练链、每段一条种子轨迹；没有做自然度、情绪、音唇同步或泛化认证。

## 核验与产物

三个解析构造检查通过；80窗有限、76份历史逐值复制；GT眉毛重叠误差为0；E-100均值残差复算误差为0；均值转移和历史复制恒等式最大误差均为2.22e-16。72项源码及输入身份检查通过，CPU分析{v['cpu_seconds']:.3f}秒，未加载模型或检查点。图表已实际查看，坐标、图例及首窗标记可读；这些是数值核验通过，不是新机制质量通过。

- [协议与指标定义](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_chronology_v1/protocol.json)
- [四链80窗完整指标](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_chronology_v1/summary.json)
- [可复算分解数组](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_chronology_v1/bias_components.npz)
- [数值核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_chronology_v1/verification.json) / [图表核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_chronology_v1/visual_review.json)
- [分析源码](../../assets/analyze_v5_brow_bias_chronology.py) / [本轮源码快照](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_chronology_v1/analysis_source.zip)
- [完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_chronology_v1/completion.json)
'''
    RECORD.write_text(text, encoding='utf-8')
    short = '**E-101完成：眉毛偏移存在两种轨迹**。两链首窗小而后段大，另两链首窗大而后段减轻；无单调增长链。80窗复用、复制/转移恒等式和72项源码核验通过，零新推理/训练。下一项先检验音频与说话人能否预测每窗眉毛基线，尚未拟合。'
    for path, link in [(ROOT / 'PROGRESS.md', 'paper-workbench/records/2026-09-25-v5-brow-bias-chronology.md'), (ROOT / 'paper-workbench/tasks.md', 'records/2026-09-25-v5-brow-bias-chronology.md')]:
        old = path.read_text(encoding='utf-8')
        assert '> **E-101' not in old
        index = old.index('> **E-100完成')
        path.write_text(old[:index] + '> ' + short + f'见[轨迹、边界与下一步]({link})。\n\n' + old[index:], encoding='utf-8')
    path = ROOT / 'paper-workbench/tasks.md'
    old = path.read_text(encoding='utf-8'); index = old.index('## 已完成') + len('## 已完成')
    path.write_text(old[:index] + '\n\n- [x] E-101完成既有80窗眉毛偏移轨迹定位：区分首窗大偏差与后续新偏差，排除复制结构被误当反馈增益；72源码/数值核验，零新模型调用或更新。[记录](records/2026-09-25-v5-brow-bias-chronology.md)。' + old[index:], encoding='utf-8')
    path = ROOT / 'paper-workbench/experiments.md'
    old = path.read_text(encoding='utf-8'); index = old.index('| E-100 |')
    row = '| E-101 | 眉毛均值偏移起点与滚动轨迹 | 复用E100四条train链80窗；独立新10帧与历史20帧分解 | 两链后段更大、两链首窗更大；无单调增长，历史复制和转移恒等式核验通过 | [逐窗曲线、源码入口与下一步](records/2026-09-25-v5-brow-bias-chronology.md) | 已知训练轨迹描述，非因果增益、抖动解释率或修复效果 | **完成；零新推理/更新** |\n'
    path.write_text(old[:index] + row + old[index:], encoding='utf-8')
    path = ROOT / 'paper-workbench/records/README.md'
    old = path.read_text(encoding='utf-8'); index = old.index('| R-2026-09-25-098 |')
    row = '| R-2026-09-25-099 | 2026-09-25 | [眉毛偏移的起点与滚动轨迹](2026-09-25-v5-brow-bias-chronology.md) | E-101、E-100、用户继续授权 | 80窗复用：首窗大偏差与后续新偏差并存，无单调增长；72源码核验，零新推理/更新 |\n'
    path.write_text(old[:index] + row + old[index:], encoding='utf-8')
    completion = {'status': 'COMPLETE_VERIFIED_DESCRIPTIVE', 'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                  'reused_windows': 80, 'new_network_calls': 0, 'parameter_updates': 0, 'source_count': 72,
                  'visual_review': 'PASS', 'training_started': False, 'default_changed': False,
                  'summary_sha256': digest(OUT / 'summary.json'), 'verification_sha256': digest(OUT / 'verification.json'),
                  'record_sha256': digest(RECORD), 'record': str(RECORD)}
    write('completion.json', completion)
    write('status.json', {'stage': completion['status'], 'new_network_calls': 0, 'parameter_updates': 0, 'completion': 'completion.json'})
    print(json.dumps(completion, ensure_ascii=False))


if __name__ == '__main__':
    main()
