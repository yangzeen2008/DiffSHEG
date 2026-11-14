# -*- coding: utf-8 -*-
"""Publish CPU feasibility evidence and next measurement priority, not manuscript."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e480_three_current_column_feasibility_20261020'


def main():
    def read(name):return json.loads((ROOT/NS/name).read_bytes())
    result=read('CPU_result_v1.json');audit=read('independent_exact_obstruction_readback_v1.json')
    outcome=read('CPU_owned_outcome_v1.json');cert=read('exact_four_failed_sides_three_current_columns_obstruction_v1.json')
    selected=cert['selected_certificate'];selection=read('remaining20_old_projection_measurement_selection_v1.json')
    assert not outcome['errors'] and audit['claim_limited_to_stored_three_column_affine_model']
    report=f'''# E480：三方向联合保护分析完成，暂不构造修正点

第9方向的实测确实提供了新信息。但把其他失败保护项加入后，当前第6、21、9三个方向的一阶模型仍不能同时满足全部原保护条件。本轮只用现有数据做 CPU 分析，没有启动 GPU、模型、求解器或训练，也没有生成参数点。

## 找到了什么冲突

选定四项原始保护：

| 原保护侧 | 当前失败内容 | 非负证明乘子（近似显示） |
|---|---|---:|
| 19 | 10–20帧嘴部能量低于原下限 | {selected['multiplier_floats'][0]:.12g} |
| 25 | 10–20帧左臂能量低于原下限 | {selected['multiplier_floats'][1]:.12g} |
| 69 | 40–50帧其他面部组能量低于原下限 | {selected['multiplier_floats'][2]:.12g} |
| 258 | 左指内部姿态误差超过原上限 | {selected['multiplier_floats'][3]:.12g} |

四个乘子均非负、精确相加为1。它们对当前三列的加权导数精确为 **[0,0,0]**，但对当前基准余量的加权和为 **{selected['weighted_base_slack_float']:.15g} < 0**。

若存在一个三方向修正，使这四项线性余量都不小于0，那么用同样的非负乘子加权后也应不小于0；实际加权余量不随这三个系数变化，并且为负，产生矛盾。因此，仅这四项必要条件已经排除了保存的三列仿射模型的可行性。添加其他原保护、任何 OR 选择或系数半径，都不能让这个必要子集变得可行。

这是线性模型的精确算术证明，不是“求解器没找到”。证明乘子不是损失权重、修正系数或质量评分；其加权余量大小也不用于比较模型质量。

## 实际检查与独立复核

- 从原始上下界重建并核对11970条物理保护侧，保留173项指标的原上限及两种方向导数；13680个 OR 备选逐项读回，未选择新见证。
- 在11个当前失败侧中枚举全部330个四侧组合，发现54组精确冲突证书。按预先固定的字典序选择第一组 `[19,25,69,258]`，没有按“最好看”的余量挑选。
- 独立审查器从当前三列矩阵重新构造失败侧，以另一种六项行列式展开重算全部330组，并复核54组乘子、零残差和负基准余量。
- 这些54组证据来自同一个当前点及同一组三列导数，不是54次独立实验。
- CPU计算{result['CPU_seconds']:.3f}秒，原生守护全程{outcome['owner_seconds']:.3f}秒，峰值{outcome['peak_RSS_bytes']/(1<<20):.2f} MiB。原CPU进程出生时间、退出状态、Job及物理句柄均已复核关闭。

## 决策与下一步

不在当前三列模型上选择修正系数或生成候选点。继续补充当前点的方向信息更有依据。

对这组新冲突的旧锚点投影排序，尚未实测的20个既有方向中，第20方向的绝对投影最大，值为 `{selection['selected_old_projection']['old_anchor_weighted_slack_slope']:.15g}`。它是此前已生成的负组合参数梯度方向，原始归一化符号−1，已有方向朝向+1；不是新生成梯度。旧投影只用于安排测量，不能视为第20方向在当前点有效。

已固定下一阶段的[CPU准备范围](next_CPU_existing_direction_preparation_scope_v1.json)：先核对第20方向、原始符号和真实历史数据回放，再冻结独立的一次当前点 JVP。当前第20列仍未知，本轮未启动后续 GPU 任务；既有时间授权保留，无需重新询问分钟数。

## 结论边界

上述无解结论只针对保存的 Float64 三列一阶仿射模型，未认证真实网络导数误差界，不代表真实非线性网络全局或有限步无解。原质量仍为 **163/173、38/42区域、1439/1440下限、7/7 OR**；11个失败侧和全部增益/退化记录保留。本轮无新的质量改善，未改默认推理或检查点，未读取 sealed holdout，未写论文正文。

证据：[CPU结果](CPU_result_v1.json)、[精确四侧证书及全部54组](exact_four_failed_sides_three_current_columns_obstruction_v1.json)、[独立重算](independent_exact_obstruction_readback_v1.json)、[旧投影优先级](remaining20_old_projection_measurement_selection_v1.json)、[原生资源清理](CPU_owned_outcome_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    notice=('> **2026-10-20 E480当前三方向联合保护CPU分析完成**：全部原11970侧/173指标/13680 OR读回；11失败侧的330个四侧组合中54组精确冲突，独立重算通过。'
        '选定嘴部/左臂/其他面部能量与左指姿态四侧，三列加权导数精确[0,0,0]、基准余量−2.53968e−6，故存储的三列仿射模型不可行，暂不构造修正点。'
        '仅CPU约0.984秒、资源闭；非真实网络全局无解，真实163/173不变。下一CPU准备已有第20方向，无GPU/新点/求解/训练。见[精确冲突与下一步]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E480当前三方向联合保护CPU分析完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-480 |' not in raw
    nl='\r\n' if b'\r\n' in raw else '\n'
    row='| E-480 | E470当前三列[6,21,9]的联合原保护可行性CPU分析 | 全11970侧/173/13680 OR读回，精确枚举330个四侧组合 | 54组精确冲突证书，三列残差0/0/0；独立全部重算通过，CPU0.984秒、资源闭 | [三列局部不可行证明](../'+NS+'/result_summary_zh.md) | 只限保存的仿射模型；非真实全局无解，163/173不变 | 暂不构造点；下一CPU准备既有第20方向，无GPU/求解/训练 |'
    raw=raw.replace(b'| E-479 |',(row+nl).encode('utf8')+b'| E-479 |',1);path.write_bytes(raw)
    print('Published E480 exact CPU obstruction and next existing20 priority')


if __name__=='__main__':main()
