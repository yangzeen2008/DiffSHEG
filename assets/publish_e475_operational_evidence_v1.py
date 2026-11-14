# -*- coding: utf-8 -*-
"""Publish operational records only; never edit model or manuscript sources."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e475_same_point_direction06_20261020'
NOTICE=('> **2026-10-20 E475真实同点第6方向JVP与当前CPU复核完成**：总248.687秒、每网络800场；'
        '13原始数组与E470逐字节同，9切向量/三处历史递推及173/5985/11970/13680完整复核，源状态及原生资源恢复关闭。'
        '右手指内部姿态方向敏感度11.344→8.591（下降24.3%，非质量提升）；嘴部与手指失败侧存在该方向局部符号冲突。'
        '真实163/173不变，无新点/求解/训练；下一CPU准备已有第21互补方向。见[真实导数与后续依据]({link})。')


def main():
    paths=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md']
    assert all('E475真实同点第6方向JVP与当前CPU复核完成' not in (ROOT/p).read_text('utf8') for p in paths[:3])
    assert b'| E-475 |' not in (ROOT/paths[3]).read_bytes()
    for file in paths[:3]:
        p=ROOT/file;raw=p.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
        link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        insert=(NOTICE.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=insert+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+insert+raw[i:]
        p.write_bytes(raw)
    p=ROOT/paths[3];raw=p.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    rows=[
        '| E-475 | 同一E470真实点/已有第6方向的一次JVP | 原参数与方向SHA、13原始/9切向量、当前173/5985及全部原界 | 实测248.687秒，全部CPU及独立读回通过、资源闭；右手指内部姿态敏感度下降24.3%；该轴局部修复符号冲突 | [真实导数、冲突与全部记录](../'+NS+'/result_summary_zh.md) | 同一点163/173不变；仅一列当前响应，无参数VJP伴随或完整23列结论 | 下一CPU准备原第21方向互补复核，无新点/求解/训练 |',
        '| E-474 | 守护同点JVP与当前点CPU导数复核接线 | 保留E470构造/环境/门槛；按当前幅度及极值分支计算 | 真实旧JVP173/5985解析回放通过，CPU无模型/AD、资源闭；执行器冻结 | [接线与真实CPU回放](../logs/e474_current_jvp_pipeline_20261020/result_summary_zh.md) | CPU准备本身不代表当前导数；实际采集另记E475 | E475独立一次执行已完成，原界不变 |']
    raw=raw.replace(b'| E-473 |',(nl.join(rows)+nl).encode('utf8')+b'| E-473 |',1);p.write_bytes(raw)
    print('E474/E475 operational evidence published')


if __name__=='__main__':main()
