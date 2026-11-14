# -*- coding: utf-8 -*-
"""Publish existing-output motion diagnosis and retain the negative quality boundary."""
from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_all_existing_temporal_motion_20261021';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-21-c010-all-existing-motion-quality.md'


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    f=ROOT/p
    return dict(path=p,bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())


def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    r=read(NS+'/result_v1.json');assert r['generated_trajectories']==48 and r['source_count']==8
    for b in r['input_bindings']:assert bind(b['path'])==b
    # Inspect only small launch/source/receipt files; do not load or hash the 629MB weights.
    token=read('logs/e580_matched_recipe_pilot_retry1_20261020/run_consumed_v1.json')
    assert bind(token['plan_binding']['path'])==token['plan_binding']
    plan=read(token['plan_binding']['path']);worker=next(b for b in plan['source_bindings'] if b['path']=='assets/e580_paired_recipe_gpu_worker_v2.py')
    assert bind(worker['path'])==worker
    code=(ROOT/worker['path']).read_text('utf8')
    assert "seed(2468)\n    model = UniDiffuser" in code and 'initial = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}' in code
    assert "resume=False" in code and "No raw arrays, LMDB or old weights" in code
    gpu=read('logs/e580_matched_recipe_pilot_retry1_20261020/GPU_result_v1.json')
    assert all(a['initial_hash']==gpu['common_initial_hash'] and a['updates']==240 for a in gpu['arms'])
    learning=read('logs/e585_saved_learning_budget_20261021/learning_budget_qualification_v1.json')
    save('common_initialization_context_v1.json',dict(launch_plan_binding=token['plan_binding'],executed_worker_binding=worker,
        GPU_result_binding=bind('logs/e580_matched_recipe_pilot_retry1_20261020/GPU_result_v1.json'),
        learning_budget_binding=bind('logs/e585_saved_learning_budget_20261021/learning_budget_qualification_v1.json'),
        common_initial_tensor_hash=gpu['common_initial_hash'],fresh_UniDiffuser_initialization_seed=2468,
        resume=False,old_checkpoint_load_in_worker=False,updates_per_arm=240,weight_files_loaded_in_this_audit=False,
        interpretation='Existing pilot materials do not establish mature generator quality; undertraining is a candidate explanation, not established as the sole cause.'))
    recipes=('x0','velocity','zero');joints=('Head','LeftHand','RightHand')
    labels=[]
    for s in range(8):
        clip=next(x['clip'] for x in r['trajectory_labels'] if x['source_index']==s)
        bits=clip.split('_');labels.append(bits[1]+' '+bits[-1])
    plot=OUT/'source_motion_ratios_v1.png';assert not plot.exists()
    fig,axes=plt.subplots(1,3,figsize=(11,6.7),sharey=True)
    for ax,joint in zip(axes,joints):
        vals=np.array([[next(x['median_step_gt_ratio'] for x in r['per_source_seed_mean'] if x['recipe']==recipe and x['source_index']==s and x['joint']==joint) for recipe in recipes] for s in range(8)])
        im=ax.imshow(vals,cmap='YlOrRd',norm=LogNorm(vmin=1,vmax=40),aspect='auto')
        for (y,x),v in np.ndenumerate(vals):ax.text(x,y,f'{v:.1f}',ha='center',va='center',fontsize=10,color='white' if v>15 else '#222222')
        ax.set_xticks(range(3),recipes);ax.set_yticks(range(8),labels);ax.set_title(joint)
    fig.suptitle('Existing pilot: median frame-step distance / same-source reference\nTwo generation seeds averaged within each source and recipe',fontsize=12)
    fig.subplots_adjust(left=.14,right=.88,bottom=.12,top=.86,wspace=.12)
    fig.colorbar(im,ax=list(axes),fraction=.035,pad=.025,label='Ratio (log color scale; descriptive only)')
    fig.text(.14,.035,'8 exposed clips / 4 speakers / 1 training initialization; fixed-root source skeleton at 15fps.',fontsize=10)
    fig.savefig(plot,dpi=150);plt.close(fig)
    rows=['| 配方 | 头部典型帧间位移 | 左手典型帧间位移 | 右手典型帧间位移 |', '| --- | ---: | ---: | ---: |']
    ref=[next(x for x in r['source_equal_summary'] if x['joint']==j)['reference_source_equal_mean']['median_step_m']*100 for j in joints]
    rows.append('| 同段GT参考 | '+' | '.join(f'{v:.2f}厘米' for v in ref)+' |')
    for recipe in recipes:
        vals=[next(x for x in r['source_equal_summary'] if x['joint']==j and x['recipe']==recipe)['generated_source_equal_mean']['median_step_m']*100 for j in joints]
        rows.append('| '+recipe+' | '+' | '.join(f'{v:.2f}厘米' for v in vals)+' |')
    above={};off={};reverse={}
    for j in joints:
        gen=[x for x in r['position_metrics'] if x['recipe']!='GT' and x['joint']==j]
        refs={x['source_index']:x for x in r['position_metrics'] if x['recipe']=='GT' and x['joint']==j}
        above[j]=sum(x['median_step_m']>refs[x['source_index']]['median_step_m'] for x in gen)
        off[j]=sum(x['off_seam_max_step_m']==x['max_step_m'] for x in gen)
        reverse[j]=[min(x['reversals_over_90deg_both_steps_over_1cm'] for x in gen),max(x['reversals_over_90deg_both_steps_over_1cm'] for x in gen)]
    assert all(v==48 for v in above.values())
    text='''# C-010：已有48条生成动作的跨源时间连续性检查

**当前三种配方在八个已暴露源、两个生成种子的48条动作中，头部及双手的典型帧间位移全部高于同段GT。频繁折返跨配方出现，内部帧同样存在；当前材料的基础动作质量问题先于配对协调性预试。没有修复或新增训练。**

'''+ '\n'.join(rows)+'''

这里的“典型帧间位移”先取每段59步的中位数，再在同源同配方内平均两个生成种子，最后八源等权。GT为八源对应中位数的等权均值，和单例值不应混用。它们均来自15fps、固定根位置、未建模局部旋转恒等的同一源骨架FK；没有替换人物素材、平滑、降速或完整GT根移动。

![八源各配方帧间位移相对同段GT](../../logs/c010_all_existing_temporal_motion_20261021/source_motion_ratios_v1.png)

所有48条动作的头/左手/右手帧间中位位移分别均超过各自同段GT。相邻连续位移反向超过90度且两步均超过1厘米的计数：头部36–49/58，左手39–50/58，右手38–54/58。这是描述性折返检查；GT有更多小于1厘米的步，必须同时读取eligible_pairs，不能将这一计数当成已验证的人体自然性阈值或正式显著性检验。

三配方的去接缝手部帧间位移等权均值约12.61–12.85厘米，与保留接缝的12.66–12.85厘米接近。排除30→31、40→41、50→51三处拼接后，43/48条头部、41/48条左手、40/48条右手仍保留各自原最大跳变。因此仅修拼接不能解决当前共性问题。

48条捕获反归一化、局部轴角合成为全局旋转后，与已冻结显示四元数矩阵最大差小于1.45e-15；复算前轮首例六组关节诊断误差为0。旋转差使用SO(3)最短旋转角，避免轴角跨分支伪跳变。观察到的头动包含脊柱/颈部祖先运动，Head局部并非新建模自由度。

## 共同初态与可解释边界

同时回读了实际E580启动方案绑定的GPU执行源码和GPU结果：seed2468后新建UniDiffuser，直接保存其初始state_dict，resume=False，执行器禁止读取旧权重；两臂各从此共同随机初态完成240步。E583的zero臂使用已记录的相同初态。此前E585已明确只保存首训练batch的0/240探针，最后一轮主损失仍在下降，未建立收敛或240步足够的结论。

这些是配方短筛输出，不是已经通过自然动作质量验收的成熟生成器。基础学习不足是需要核查的解释，尚不能把它定为唯一原因；也不能仅凭三配方表现相近，断言某条件公式完全无效或不存在共同采样错误。[共同初态证据](../../logs/c010_all_existing_temporal_motion_20261021/common_initialization_context_v1.json)。本轮只检查小型源码/JSON，不加载629MB权重或模型。

8源嵌套在4位说话者、1个训练初态；2个生成种子不是独立源，48条动作不是48个独立实验。既有173项评分、E580/E583的PILOT_NOT_PROMISING和默认推理不变；本次检查不构成新的协调性收益、泛化、收敛或修复证据。

## 下一项

只做CPU共同生成链路核对：核实当前短筛的初始化与学习预算、FM积分方向/终点导出、反归一化和提交帧次序，列出已有基线材料的可比性与缺口。优先确认基础动作质量问题的可操作原因，再考虑人物材料扩量。不开新GPU、不加载网络、不训练、不读holdout、不扩其余47对人物渲染或招募。

- [全部逐段指标、局部/全局角步长与输入绑定](../../logs/c010_all_existing_temporal_motion_20261021/result_v1.json)
- [56条原始骨架轨迹及标签顺序](../../logs/c010_all_existing_temporal_motion_20261021/source_trajectories_v1.npz)（8条GT＋48条生成；标签见result）
- [CPU执行源码](../../assets/diagnose_c010_all_existing_motion_v1.py)
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    notice='> **2026-10-21 C-010已有48动作连续性核验**：三配方/八源/两种子的头和双手帧间位移全部高于同段GT，内部帧同样跳变；手部典型步幅约12.7–12.9厘米、GT约1.7–1.8厘米。仅短筛240步素材，未修复；下一只CPU核对共同生成链路与基线可比性。见[检查与分源图]({link})。'
    old='- 当前唯一下一项为CPU复核已有三配方×八已暴露源×两个生成种子的48条手势：同段GT对比、局部/全局旋转及接缝内外描述；不生成新输出、不读holdout、不平滑/降速原素材、不扩47对人物渲染、不招募或训练。'
    new='- [x] `P1` 已有三配方/八源/两生成种子的48条手势完成同段GT、SO(3)角差、接缝内外CPU检查；时间连续性问题跨配方/跨源存在，未修复。[检查与分源图](records/2026-10-21-c010-all-existing-motion-quality.md)。\n- 当前唯一下一项为CPU核对共同生成链路及已有基线可比性：随机初态/学习预算、FM积分方向和终点导出、反归一化与提交帧序；不加载网络、不生成新输出、不读holdout、不扩人物渲染、招募或训练。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        p=ROOT/name;raw=p.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n';line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        if name=='paper-workbench/tasks.md':
            assert raw.count(old.encode())==1;raw=raw.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        p.write_bytes(raw)
    save('current_handoff_and_result_v1.json',dict(status='EXISTING48_COMMON_TEMPORAL_QUALITY_ISSUE_OPEN',
        result_binding=bind(NS+'/result_v1.json'),record_binding=bind(RECORD),plot_binding=bind(NS+'/source_motion_ratios_v1.png'),
        publisher_binding=bind('assets/publish_c010_all_existing_motion_v1.py'),initialization_context_binding=bind(NS+'/common_initialization_context_v1.json'),
        all48_median_steps_above_same_source_GT=above,max_jump_outside_seams_counts=off,generated_trajectories=48,exposed_sources=8,speakers=4,
        human_study_ready=False,quality_fixed=False,new_model_calls=0,new_updates=0,render_calls=0,ratings=0,manuscript_edited=False,
        next_task='CPU common generation-contract and existing-baseline comparability audit only; no model loading or generation.'))
    print('PUBLISHED EXISTING48_COMMON_TEMPORAL_QUALITY_ISSUE_OPEN')


if __name__=='__main__':main()
