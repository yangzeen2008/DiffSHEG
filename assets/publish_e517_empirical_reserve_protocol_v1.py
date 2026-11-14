# -*- coding: utf-8 -*-
"""Publish exact reserve preparation without implying a solved candidate."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e517_empirical_reserve_protocol_20261020'


def main():
    read=lambda n:json.loads((ROOT/NS/n).read_bytes())
    result=read('CPU_preparation_result_v1.json');audit=read('independent_empirical_reserve_preflight_v1.json')
    sides=json.loads((ROOT/result['side_reserve_binding']['path']).read_bytes())
    ors=json.loads((ROOT/result['OR_reserve_binding']['path']).read_bytes())
    out=read('CPU_owned_outcome_v1.json');plan=read('independently_admitted_one_reserve_screen_plan_v1.json')
    assert audit['ready_for_one_CPU_screen'] and not out['errors'] and result['new_solver_calls']==0
    assert not (ROOT/'logs/e518_empirical_reserve_screen_20261020').exists()
    report='''# E517：逐原侧经验误差储备和单次CPU检查协议已准备

已把E516的方案落实为 **11970个原合取侧和13680个OR备选各自的精确经验储备**，并完成独立复核。下一次单次CPU检查的源码、输入、数值协议、停止与资源清理机制均已固定，尚未执行新的求解或生成新系数。

实际结果仍为 **169/173、40/42、1440/1440、7/7 OR**，未产生新点或质量改善。

## 储备定义与完整覆盖

对每个原侧，固定上一实际修正所用系数a，取其E470十三列预测余量ŝ和已观测E515实际余量s₁，定义：

`r = max(0, ŝ − s₁)`。

未来待检查的预测约束是 `s₀ + G·x ≥ r`，其中s₀、G仍来自E470，r只来自已保存的E515观测。它是一套**额外收紧的经验预测模型**；实际验收的原科学上限和容差不变，不能把这套模型混称为原始模型。

完整残差已经包括E516的平方项、特征线性响应偏差及数值重建差，没有再单独加入平方项。11970侧中5985侧r>0，其余储备为0；各侧保留原单位，没有将不同量纲误差加总。

| 原物理量族 | 储备为正的侧数 |
|---|---:|
'''
    for name,count in sides['positive_reserves_by_family'].items():report+='| {} | {} |\n'.format(name,count)
    report+='''
独立程序从“实际物理量减预测物理量”的另一种符号表达重建每个储备、原始余量及收紧余量，逐项一致。既有系数在新预测约束下的余量精确等于 `min(ŝ,s₁)`，因此仍只有 **19、25、228、262** 四侧失败，没有人为增加一次真实实验结果。

## OR处理

对OR的每个备选也独立计算同一规则的储备，保留全部备选，而非只固定一个旧见证。既有系数可满足的新OR备选是原预测与实际同时满足的备选；7组仍均存在此类备选。

| 原OR组 | 既有固定系数满足收紧条件的备选数 | 原备选数 |
|---|---:|---:|
'''
    for group in ors['groups']:
        report+='| {} | {} | {} |\n'.format(group['metric'],group['existing_fixed_witness_reserved_satisfying_count'],group['candidate_count'])
    report+='''
这只是对既有系数的准备复核，不是为未来系数选择优化见证，也没有证明未来收紧模型可行。

## 下一次CPU检查已固定

执行器为 `assets/execute_e518_empirical_reserve_screen_v1.py --run`，本轮只生成、编译和复核源码，未调用它。

- 最多一次HiGHS双单纯形LP，仅搜索非负证明乘子，不使用参数坐标变量，也不生成新修正系数。
- 使用13个E470实测列和全部11970个收紧原侧；原行缩放保持 `max(1,|原E470余量|,max|G|)`，不会按新增储备重新缩放。
- 固定SciPy1.13.1及原linprog/HiGHS文件哈希；数值发现上限20秒/10000迭代、原始和对偶容差1e−9。CPU工作上限90秒、守护110秒、主存1 GiB，支持STOP，单次执行且不自动重试。
- 若数值搜索暴露最多14项的负支持，使用原未缩放精确分数复核非负乘子、归一化、13列精确零残差及严格负的收紧基准余量。
- 精确负证明只能排除这套经验储备13列模型及其OR扩展；不能排除已知可行的原始13列模型，更不能证明真实网络无解。源码要求原始加权余量仍为正、加储备后才为负，防止混淆。
- 没有严格负的精确证明时，结果保持未决，不能仅凭数值正值声称可行或自动生成参数系数。之后仍须独立审核。

## 科学边界与主线

一个观测点的残差不是另一个系数向量上的严格误差界。储备不认证网络非线性、参数舍入、任何有限步或跨样本安全。E470十三列不是E515当前导数。已有E515的169项通过、6项改善及全部数值退化继续可见，目标仍是保留全部原保护，而非只修剩余四项。

下一阶段只执行这一次已准备的CPU条件模型检查；不自动启动GPU、测量新梯度、选择步长、生成第二参数/输出点或训练。用户既有时间授权不需要重新询问。

## 资源与证据

'''
    report+=f'''准备CPU工作{result['CPU_seconds']:.3f}秒，守护全程{out['owner_seconds']:.3f}秒，峰值主存{out['peak_RSS_bytes']/(1<<20):.2f} MiB。原CPU进程、Job和物理句柄已独立核验关闭。本轮0次求解、0个新系数、0次GPU/模型/AD、0个参数/输出点、0次训练更新；没有修改论文正文、默认推理、检查点或读取sealed holdout。

证据：[全部11970侧储备](all11970_original_side_empirical_reserves_v1.json)、[全部13680 OR备选储备](all13680_OR_alternative_empirical_reserves_v1.json)、[独立原式复核](independent_empirical_reserve_preflight_v1.json)、[固定单次CPU协议](independently_admitted_one_reserve_screen_plan_v1.json)、[下一CPU执行范围](next_one_CPU_empirical_reserve_screen_scope_v1.json)、[CPU资源清理](CPU_owned_outcome_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    notice=('> **2026-10-20 E517逐原侧经验储备协议准备完成**：11970侧/13680 OR备选精确储备与独立复核通过，5985侧储备为正；'
        '完整残差只用一次、原科学上限及原行缩放不变。既有系数收紧后仍只失败四侧，7组OR有共同满足备选。'
        'E518单次CPU证明乘子检查源码/运行时/90秒工作110秒守护/停止清理已固定但未执行；仅条件经验模型结论，非原模型或网络无解。'
        '本轮全CPU资源闭，0求解/新系数/新点/训练，真实169/173不变。'
        '见[经验储备与单次CPU检查边界]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E517逐原侧经验储备协议准备完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-517 |' not in raw and raw.count(b'| E-516 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-517 | 逐原侧经验储备协议CPU准备 | 11970侧、13680 OR备选，原式独立复核与固定运行时 | 5985正储备，旧系数仍失败四侧，7组OR通过；单次CPU检查未运行 | '
        '[储备与协议](../'+NS+'/result_summary_zh.md) | 单点经验量非误差上界，169/173不变 | 资源闭，0求解/新点；下一E518条件CPU检查 |')
    path.write_bytes(raw.replace(b'| E-516 |',(row+nl).encode('utf8')+b'| E-516 |',1))
    print('Published E517 exact observed reserves and unexecuted conditional CPU screen')


if __name__=='__main__':main()
