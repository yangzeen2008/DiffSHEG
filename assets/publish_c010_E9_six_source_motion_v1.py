# -*- coding: utf-8 -*-
"""Publish six-source checks and retained limitations; no baseline promotion."""
from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_E9_six_source_motion_20261021';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-21-c010-E9-six-source-motion.md'


def bind(p):
    path=ROOT/p;h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())


def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    r=json.loads((OUT/'result_v1.json').read_text('utf8'));assert r['source_count']==6 and r['previous_Lawrence108_descriptor_replay_error']==0
    for b in r['input_bindings']+[r['output_binding']]:assert bind(b['path'])==b
    starts=np.arange(58);seam=np.array([any(a<b<=a+2 for b in (30,40,50)) for a in starts]);assert seam.sum()==6
    boundary=[]
    with np.load(OUT/'trajectories_v1.npz',allow_pickle=False) as z:
        for s in range(6):
            for j,joint in enumerate(('Head','LeftHand','RightHand')):
                gt=np.diff(z[f's{s}_GT_None'][:,j],n=2,axis=0)*15**2
                pred=np.array([np.diff(z[f's{s}_E9_{seed}'][:,j],n=2,axis=0)*15**2 for seed in (144123,244123)])
                ge=np.sum(gt**2,axis=-1);pe=np.sum(pred**2,axis=-1)
                boundary.append(dict(source_index=s,clip=r['per_source'][s]['clip'],joint=joint,seam_stencils=6,total_stencils=58,
                    E9_seam_acceleration_energy_fraction=float(pe[:,seam].sum()/pe.sum()),
                    GT_seam_acceleration_energy_fraction=float(ge[seam].sum()/ge.sum()),
                    E9_interior_acceleration_RMS=float(np.sqrt(pe[:,~seam].mean())),GT_interior_acceleration_RMS=float(np.sqrt(ge[~seam].mean())),
                    interior_acceleration_GT_ratio=float(np.sqrt(pe[:,~seam].mean()/ge[~seam].mean()))))
    save('boundary_acceleration_readback_v1.json',dict(status='DESCRIPTIVE_CROSSING_STENCIL_DECOMPOSITION',trajectory_binding=r['output_binding'],
        rule='Acceleration stencil[i,i+1,i+2] crosses a committed seam b when i<b<=i+2; b=30,40,50. Six of58 stencils; no derivative across sources or seeds.',
        rows=boundary,causal_attribution=False,source_binding=bind('assets/publish_c010_E9_six_source_motion_v1.py')))
    sources=r['per_source'];labels=[x['clip'].split('_')[1]+' '+x['clip'].split('_')[-1] for x in sources];x=np.arange(6)
    plot=OUT/'six_source_continuity_amplitude_v1.png';assert not plot.exists()
    fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True)
    for joint,color in [('LeftHand','#2f72a7'),('RightHand','#a75935')]:
        vals=[s['joints'][joint]['step_GT_ratio'] for s in sources];axes[0].plot(x,vals,marker='o',color=color,label=joint)
    axes[0].axhline(1,color='#444444',ls='--',lw=1);axes[0].set_ylabel('Median frame step / GT');axes[0].legend();axes[0].grid(alpha=.2)
    vals=[s['amplitude_GT_ratio'] for s in sources];axes[1].bar(x,vals,color=['#d78a39' if v<.8 or v>1.2 else '#577f77' for v in vals])
    for i,v in enumerate(vals):axes[1].text(i,v+.03,f'{v:.2f}',ha='center',fontsize=10)
    axes[1].axhline(1,color='#444444',ls='--',lw=1);axes[1].set_ylabel('Local rotation amplitude / GT');axes[1].set_xticks(x,labels);axes[1].set_ylim(0,max(vals)+.25);axes[1].grid(axis='y',alpha=.2)
    fig.suptitle('Existing E9: fixed first60 frames of all six exposed sources\nTwo generation seeds within source; lower temporal motion alone is not quality acceptance',fontsize=12)
    fig.tight_layout(rect=(0,.045,1,1));fig.text(.08,.014,'4 speakers / 1 trained checkpoint; no new generation. Bar colors only highlight ratios outside0.8-1.2 for reading, not a quality gate.',fontsize=9)
    fig.savefig(plot,dpi=150);plt.close(fig)
    table=['| 源片 | 左手典型步幅/GT | 右手典型步幅/GT | 整体局部动作幅度/GT |','| --- | ---: | ---: | ---: |']
    for s in sources:table.append(f"| {s['clip']} | {s['joints']['LeftHand']['step_GT_ratio']:.2f} | {s['joints']['RightHand']['step_GT_ratio']:.2f} | {s['amplitude_GT_ratio']:.2f} |")
    text='''# C-010：已有E9六源固定前60帧的连续性与幅度复核

**当前已公开E9六源不是单个“好看样例”，其帧间运动总体远低于前轮随机初态240步短训的量级；但六源仍存在残余抖动，两源明显少动，不能把E9升格为已通过质量验收的成熟基线。**

固定使用全部六个已公开开发片段，各自100–159物理帧/60帧、seed144123/244123、RK4/50。E172原batch4与E169原batch2保持各自顺序、种子和输出；均为同一E9 encoder身份。两NPZ的真实SHA/形状/完整自身历史核验通过，逐源BVH只用于层级，原文件SHA保持；未调用网络或加载权重。所有源保留，没有依据结果选帧或排除异常源。

## 发现及例外

'''+ '\n'.join(table)+'''

每条先取59步中位数，再在同源内平均两个种子。整体动作幅度取相对每条首帧的47关节SO(3)角RMS，种子按平方量池化后除同段GT；它不是手部活动量或语义质量的替代。两种子不是两个独立源，六源嵌套四位说话者。

![连续性与动作幅度](../../logs/c010_E9_six_source_motion_20261021/six_source_continuity_amplitude_v1.png)

按源等权，E9头部/左手/右手典型帧间位移为0.66/2.31/2.54厘米，同段GT为0.34/1.18/1.31厘米。右手有一个源低于GT，但整体幅度仍需要单独查看。此前短训八源约12.7–12.9厘米来自另一组片段；仅Lawrence108是直接同源交集，不能把两个队列总体差值当成训练效果。

Scott101和Solomon57的整体幅度仅为GT的0.42/0.69倍，双手帧间跳变却仍高于GT，说明“少动”与“抖动”可以同时发生。Lawrence108幅度约1.46倍，不能把它在上轮的“不近乎静止”推广成六源均幅度合格。旧E9六源双手加速度RMS分别约为各自GT的1.73–4.94倍，残余动态问题仍然存在。

## 接缝与段内分别查看

按加速度三帧stencil是否跨30/40/50提交边界划分，接缝附近仅占58个加速度位置中的6个。它们占旧E9左手加速度能量约13%–51%、右手约19%–49%；该能量占比是位置分类，不是因果贡献比例。

去掉这6个位置后，双手段内加速度RMS仍约为各自GT的1.39–4.61倍；所以只加接缝过渡不会消除全部抖动。没有将差分跨源或跨种子拼起来，也没有为了作图修改输出。[逐源接缝/段内收据](../../logs/c010_E9_six_source_motion_20261021/boundary_acceleration_readback_v1.json)。

## 主线推进边界

这轮确认两件事：当前240步短训素材的极端跳变并非人物播放器的必然结果；已有E9能提供更连贯的诊断材料，但基础质量尚有明显限制。E9不是新方法结果，不推翻E580/E583的PILOT_NOT_PROMISING；低时间导数也不能代替幅度、保真度或人的可读性检查。

下一项回到C-010的具体问题，只做CPU方案：用已有E9六源/两种子固定“原配脸部—手势”与“跨种子交换手势”的对照清单，验证两侧边际材料保持、时间/音频相同、左右分配和源片聚合。所有六源及其少动/残余抖动备注保留；这是与原三配方48题分开的可读性方案，尚不招募、不评分、不渲染整批，不把材料质量或协调收益记为通过。

- [六源全部逐段指标、旋转与保真度](../../logs/c010_E9_six_source_motion_20261021/result_v1.json)
- [18条源骨架轨迹](../../logs/c010_E9_six_source_motion_20261021/trajectories_v1.npz)
- [单源人物诊断视频](2026-10-21-c010-E9-zero-character-preview.md)
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    notice='> **2026-10-21 C-010旧E9六源连续性复核完成**：固定前60帧/两种子，双手典型步幅按源等权约2.31/2.54厘米，但Scott101/Solomon57幅度仅GT的42%/69%，段内残余抖动也在；不判基线合格。下一只CPU固定独立的E9原配/交换配对可读性方案。见[六源与例外]({link})。'
    old='- 当前唯一下一项为CPU复核旧E9六个已公开源各固定前60帧：保留两个种子、同段GT、全部源，检查连续性/幅度与保真度；不选更好片段、不新增生成、GPU、训练、人物整批渲染或人评。'
    new='- [x] `P1` 旧E9六源固定前60帧/两种子完成同尺度连续性、幅度、保真度和接缝/段内复核；保留两个少动源及全源残余抖动，不判基线合格。[六源与例外](records/2026-10-21-c010-E9-six-source-motion.md)。\n- 当前唯一下一项为CPU固定独立的既有E9六源原配/跨种子交换手势可读性方案：边际保持、相同时间/音频、左右分配、源片聚合及逐源质量备注；不混入原48题、不招募/评分、新生成、GPU、训练或整批渲染。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        p=ROOT/name;raw=p.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n';line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        if name=='paper-workbench/tasks.md':
            assert raw.count(old.encode())==1;raw=raw.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        p.write_bytes(raw)
    save('current_handoff_and_result_v1.json',dict(status='SIX_SOURCE_E9_CONTINUITY_CHECK_COMPLETE_QUALITY_LIMITS_RETAINED',
        result_binding=bind(NS+'/result_v1.json'),record_binding=bind(RECORD),plot_binding=bind(NS+'/six_source_continuity_amplitude_v1.png'),
        boundary_readback_binding=bind(NS+'/boundary_acceleration_readback_v1.json'),publisher_binding=bind('assets/publish_c010_E9_six_source_motion_v1.py'),
        sources=6,speakers=4,generation_seeds=2,amplitude_below_GT_sources=['2_scott_0_101_101','3_solomon_0_57_57','2_scott_0_26_26'],
        clearly_low_amplitude_examples=['2_scott_0_101_101','3_solomon_0_57_57'],quality_accepted=False,human_study_ready=False,
        new_model_calls=0,new_updates=0,render_calls=0,ratings=0,manuscript_edited=False,
        next_task='CPU only: independent existing-E9 original-vs-cross-seed pairing/readability plan, all six sources and quality caveats retained.'))
    for b in r['input_bindings']:assert bind(b['path'])==b
    print('PUBLISHED SIX_SOURCE_E9_CONTINUITY_CHECK_COMPLETE_QUALITY_LIMITS_RETAINED')


if __name__=='__main__':main()
