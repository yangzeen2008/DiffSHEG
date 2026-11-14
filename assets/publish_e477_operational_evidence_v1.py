# -*- coding: utf-8 -*-
"""Publish completed E476/E477 operational evidence without editing manuscript."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e477_same_point_direction21_20261020'
NOTICE=('> **2026-10-20 E477第21方向真实同点JVP及两列精确局部阻碍完成**：总429.219秒，原参数/13原始数组不变，当前173/5985及全部11970侧/13680 OR核验、资源闭。'
        '第21方向改善嘴部和右指局部响应但恶化左指jerk；嘴部下限/右指姿态/左指jerk三侧形成精确二列一阶不可行证书，两列残差均0、加权余量-0.004251817。'
        '真实163/173不变，非全局非线性无解；无新点/求解/训练。下一CPU准备原第9方向当前复核。见[实际导数与精确阻碍]({link})。')


def main():
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        p=ROOT/file;raw=p.read_bytes();assert 'E477第21方向真实同点JVP及两列精确局部阻碍完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(NOTICE.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        p.write_bytes(raw)
    p=ROOT/'paper-workbench/experiments.md';raw=p.read_bytes();assert b'| E-477 |' not in raw
    nl='\r\n' if b'\r\n' in raw else '\n'
    rows=[
        '| E-477 | 同一E470点/已有第21方向JVP与当前两列比较 | 负原始归一化/正已有朝向，13原始+9切向量，173/5985及全部原界 | 实测429.219秒、资源闭；三失败侧精确二列局部不可行证书，残差0/0 | [真实互补响应与三侧证书](../'+NS+'/result_summary_zh.md) | 真实163/173不变；非全局非线性无解，不混用旧23列 | 下一CPU准备原第9方向当前复核；无新点/求解/训练 |',
        '| E-476 | 第21方向符号与同点JVP流水线CPU准备 | raw符号-1与已有方向朝向+1分开核对，历史真实21列解析回放 | 原173/5985回放通过，CPU2.344秒、资源闭；E475源码保留 | [符号、绑定及CPU证据](../logs/e476_complementary_direction21_20261020/result_summary_zh.md) | CPU准备不是当前导数；实际采集另记E477 | E477独立单次实际执行已完成 |']
    raw=raw.replace(b'| E-475 |',(nl.join(rows)+nl).encode('utf8')+b'| E-475 |',1);p.write_bytes(raw)
    print('E476/E477 operational evidence published')


if __name__=='__main__':main()
