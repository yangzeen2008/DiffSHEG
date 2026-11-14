# -*- coding: utf-8 -*-
"""Publish CPU preparation and the measured resource block; no manuscript edits."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e478_existing_direction09_preparation_20261020'
NOTICE=('> **2026-10-20 E478第9方向CPU准备完成，E479尚未启动**：真实历史JVP的173/5985解析回放通过，2.296秒、峰值约423.5MiB，原CPU进程/Job/句柄已闭。'
        '独立读回确认原方向索引9、正归一化/正朝向及原单例门槛；空闲显存9521/10240MiB，差719MiB，主存19.04GiB已达标，GPU执行例未消耗。'
        '当前实测仍仅6/21两列，真实质量163/173不变，无新点/求解/训练；资源达标后直接执行已固定E479，无需再次时间授权。见[准备及资源证据]({link})。')


def main():
    prep=ROOT/NS
    audit=json.loads((prep/'independent_direction09_preflight_readback_v1.json').read_bytes())
    assert not audit['actual_case_consumed'] and audit['CPU_native_resources_closed']
    report='''# E478：第9方向准备完成，当前等待空闲显存

本轮完成已有第9方向在同一 E470 参数点的 JVP 执行准备，未启动 GPU。E479 执行入口已冻结；它在资源检查阶段返回，实际执行目录、模型和单次任务均未创建或消耗。

## 已完成的实测

- 用第9方向原始已保存 JVP 做独立 SciPy 解析回放，全部173项有符号指标导数、5985项物理量导数通过原数值标准；最大绝对差均为 `1.4901161193847656e-08`。
- CPU 回放2.296秒、峰值444030976字节（423.5 MiB）；原进程PID及出生时间复核确认退出，Job 和物理句柄已关闭。未初始化 CUDA、调用模型或做参数微分。
- 独立读取源码AST，确认两处模块的六个实际列索引表达式均选第9列；原始归一化符号和已有方向朝向均为+1，归一化命名摘要与原目录一致。
- 同一 E470 构造、原始输出、保护文件以及原执行预算绑定保留。历史方向捕获只用于回放，不拼接为当前点导数。

## 当前卡点

启动检查记录：RTX 4070 SUPER 空闲显存 **9521 MiB**，原门槛 **10240 MiB**，不足 **719 MiB**；主存可用20443623424字节（19.04 GiB），超过16 GiB门槛；磁盘空间达标。

该检查未启动 GPU worker，不消耗单例。本轮自己的 CPU 资源已经释放；没有结束其他程序，也没有改变原资源门槛。该快照会变化，下次执行入口会重新检查。

## 为什么继续测第9方向

目前真正来自当前点的列只有第6和第21方向。二列模型中，嘴部能量下限、右指姿态上限和左指 jerk 上限存在已核验的精确局部一阶阻碍。

第9方向是其余既有方向中，对该阻碍的**旧锚点投影绝对值最大**的一列，旧投影约为−45.106806。这个值只解释选择顺序，不能当作当前点效果。当前第9列仍未知；测到非零加权响应也只意味着旧二列证书不能直接覆盖三列，并不等于所有原界可修复。

真实质量仍为163/173、38/42区域；本轮无质量改善结论、无修正点、求解或训练，也未获得完整23列当前矩阵。

## 直接续接

现有时间授权继续有效，无需重新询问分钟数。资源达标后直接执行：

```powershell
.venv/Scripts/python.exe -B -X utf8 assets/execute_e479_same_point_direction09_v1.py --run
```

只执行同一 E470 点、已有第9方向的一次 JVP，并在同一预算内完成当前173/5985导数、11970物理侧及13680 OR备选复核和资源清理。不生成参数点或新方向，不自动重试，不训练。成功后独立读取结果并与已实测第6/21列比较。

证据：[独立准备读回](independent_direction09_preflight_readback_v1.json)、[CPU回放](CPU_real_analytic_replay_v1.json)、[CPU清理](CPU_owned_outcome_v1.json)、[已冻结执行范围](next_one_same_point_JVP_execution_scope_v1.json)。
'''
    with (prep/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E478第9方向CPU准备完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n'
        link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(NOTICE.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-478 |' not in raw
    nl='\r\n' if b'\r\n' in raw else '\n'
    rows=[
        '| E-479 | 同一E470点/已有第9方向JVP（已准备待执行） | 原10240MiB显存/16GiB主存门槛，单次JVP及当前全量CPU复核 | 资源检查显存9521MiB，差719MiB；GPU/模型未启动，执行例未消耗 | [准备及资源快照](../'+NS+'/result_summary_zh.md) | 当前第9列未知；不作为质量或方向效果证据 | 资源达标后直接执行，无需再次时间授权 |',
        '| E-478 | 第9方向同点JVP执行器CPU准备及独立读回 | 原目录raw/+1朝向、真实旧方向解析回放，六处源码列索引读回 | 173/5985通过，2.296秒、423.5MiB，CPU原生资源闭 | [CPU实测与资源检查](../'+NS+'/result_summary_zh.md) | CPU准备不是当前导数；真实163/173不变 | 已完成，E479因空闲显存未达原门槛尚未启动 |']
    raw=raw.replace(b'| E-477 |',(nl.join(rows)+nl).encode('utf8')+b'| E-477 |',1);path.write_bytes(raw)
    print('Published E478 complete / E479 unconsumed resource block')


if __name__=='__main__':main()
