# -*- coding: utf-8 -*-
"""Publish the single-source existing-output quality contrast, not a causal effect."""
from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_existing_E9_motion_comparison_20261021';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-21-c010-existing-E9-motion-comparison.md'


def bind(p):
    f=ROOT/p
    return dict(path=p,bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())


def save(n,obj):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    r=json.loads((OUT/'result_v1.json').read_text('utf8'));assert r['status']=='COMPLETE_ONE_SOURCE_EXISTING_E9_MOTION_COMPARISON'
    for b in r['input_bindings']+[r['identity_binding'],r['output_binding']]:assert bind(b['path'])==b
    groups=('GT','E9_existing','x0','velocity','zero');names={'GT':'GT','E9_existing':'Existing E9','x0':'Pilot x0','velocity':'Pilot velocity','zero':'Pilot zero'}
    colors={'GT':'#222222','E9_existing':'#2374ab','x0':'#db783b','velocity':'#539450','zero':'#a95f91'}
    plot=OUT/'same_source_frame_steps_v1.png';assert not plot.exists()
    with np.load(OUT/'trajectories_v1.npz',allow_pickle=False) as z:
        fig,axes=plt.subplots(3,1,figsize=(11,8.5),sharex=True)
        for j,(ax,joint) in enumerate(zip(axes,('Head','LeftHand','RightHand'))):
            for group in groups:
                labels=[l['label'] for l in r['trajectory_labels'] if l['group']==group]
                steps=np.array([np.linalg.norm(np.diff(z[l][:,j],axis=0),axis=1)*100 for l in labels])
                ax.plot(np.arange(1,60)/15,steps.mean(axis=0),label=names[group],color=colors[group],lw=1.9 if group in ('GT','E9_existing') else 1.1,alpha=.95 if group in ('GT','E9_existing') else .65)
            for seam in (2,40/15,50/15):ax.axvline(seam,color='#777777',ls=':',alpha=.5)
            ax.set_ylabel(joint+'\nstep (cm)');ax.grid(alpha=.15)
        axes[0].legend(ncol=5,fontsize=8);axes[-1].set_xlabel('Time (s), original 15fps samples')
        fig.suptitle('Lawrence108: same physical frames100-159, existing outputs only\nFrame-step mean over two generation seeds; dotted lines mark committed-window seams',fontsize=11)
        fig.tight_layout(rect=(0,.035,1,1));fig.text(.08,.014,'One source; E9 batch2 vs pilot batch8. Nominal seeds do not establish matched initial noise. No naturalness verdict.',fontsize=9)
        fig.savefig(plot,dpi=150);plt.close(fig)
    def desc(g,j):return next(x['mean_of_sequence_descriptors'] for x in r['descriptor_group_summary'] if x['group']==g and x['joint']==j)
    def fid(g):return next(x for x in r['pooled_fidelity_and_amplitude'] if x['group']==g)
    gt_amp=fid('GT')['local_rotation_amplitude_RMS_from_first_frame_degrees']
    table=['| 输出 | 头部典型步幅 | 左手典型步幅 | 右手典型步幅 |','| --- | ---: | ---: | ---: |']
    for g in groups:table.append('| '+names[g]+' | '+' | '.join(f"{desc(g,j)['median_step_m']*100:.2f}厘米" for j in ('Head','LeftHand','RightHand'))+' |')
    fidelity=['| 输出 | 全47关节旋转误差RMS | 表情RMSE（原系数） | 相对首帧动作幅度/GT |','| --- | ---: | ---: | ---: |']
    for g in groups[1:]:
        f=fid(g);fidelity.append(f"| {names[g]} | {f['pose_rotation_RMS_degrees']:.2f}度 | {f['face_RMSE_original_coefficients']:.5f} | {f['local_rotation_amplitude_RMS_from_first_frame_degrees']/gt_amp:.2f} |")
    text='''# C-010：同段已有E9输出与当前三组短训的动作连续性对照

**Lawrence108同一60帧上，已有E9的手部典型帧间位移约2.18/2.56厘米，当前三组约13.2–14.4厘米；E9仍保持明显运动和较大的动作幅度，并非几乎静止。已有输出中确实存在更连贯的基础动作，但E9相对GT仍有额外抖动，尚不判自然度或人评材料合格。**

## 输入核验先于指标解释

两份旧NPZ、当前生成/评分银行和六份捕获SHA开始/结束核验保持。原141 BVH通道、51脸通道顺序一致；同段前四Mel/HuBERT/说话者窗口逐元素完全相等，缓存索引为28776–28779，物理帧100–159。

均值与脸部统计量逐元素相同。旧银行的轴角std已保存0.01下限、当前评分银行保存原std，所以原std数组不完全相等；按原生产约定使用下限后完全相等。不能把这个已存在的存储差异误报为归一化Bug。旧物理GT与当前GT最大旋转差约0.00000271度，脸部最大差约1.41e-8，均小于预先固定的身份容差；这些不是质量阈值。[输入身份收据](../../logs/c010_existing_E9_motion_comparison_20261021/input_identity_v1.json)。

旧归档只以step_50进行质量分析，2种子×2源×16窗的自身历史精确保持；只取源位置1的前四窗，拼接0:30＋20:30＋20:30＋20:30。当前取源位置6的原60提交帧。参考、旧E9和当前三组均在同一个固定根位置的原始源骨架上求FK，未加平滑、限速、降速或人物显示变换。

## 同段动作描述

'''+ '\n'.join(table)+'''

表中先取每条60帧序列59步的中位数，再平均两个生成种子；GT只有同一条参考序列。不能将这里的单源值混成上一轮八源等权结果。

![同段帧间位移](../../logs/c010_existing_E9_motion_comparison_20261021/same_source_frame_steps_v1.png)

相邻两步均超过1厘米、方向反转超过90度时，旧E9左/右手平均10.5/15次（共58组），当前三组约42.5–45.5次。候选步长度数量不同，eligible_pairs全部保留，不把这一计数当成通过自然度的阈值。旧E9双手加速度RMS约8.32/9.57m/s²，GT约2.79/3.04，当前三组约61.7–65.5：旧E9改善很大，但仍未接近真实参考的全部动态特征。

## 同时检查少动与失真

'''+ '\n'.join(fidelity)+'''

幅度采用每条序列相对其首帧的局部SO(3)最短旋转角，47关节/60帧的RMS；两个种子按平方量池化，参考幅度约11.51度。旧E9的幅度约16.77度/GT的1.46倍，双手总路程约1.56/1.83米、GT约1.20/1.53米。因此本例连续性改善没有伴随近乎静止；但幅度过冲及语义偏差仍可能存在。旋转误差和脸部RMSE只描述本例与同段GT的接近程度，不代表随机手势只有一个正确答案或协调性已证。

旧E9与当前三组的训练历史、batch2/8、来源批位置1/6及可能的历史条件语义不同；相同名义种子144123/244123不是相同噪声张量的配对证明。本例不能用于归因“多训多少步就必然修复”、判定某公式收益或推广到其他源片。E9是已有质量参照，不是本次新算法的结果；原E580/E583负结论保持。

## 下一项

制作一次同段已有E9与当前zero的4秒人物诊断预览，固定取名义种子列表第一项144123，明确标记“既有E9参照/当前240步zero”，不按哪边更好看挑种子。两边使用原声音、统一镜头/灯光/材质，先检查全帧几何可见性，再只用CPU完成一次渲染和编码。该显示仅检查基础动作可读性，不作为协调性盲评或因果对照；不调用模型、不训练、不扩其余47对、不评分或改默认。

- [全部数字、幅度/保真度与输入绑定](../../logs/c010_existing_E9_motion_comparison_20261021/result_v1.json)
- [九条源骨架轨迹](../../logs/c010_existing_E9_motion_comparison_20261021/trajectories_v1.npz)
- [CPU执行源码](../../assets/compare_c010_existing_E9_motion_v1.py)
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    old_plan=json.loads((ROOT/'logs/c010_existing_baseline_support_retry1_20261021/selected_existing_E9_comparison_plan_v1.json').read_text('utf8'))
    save('next_single_preview_plan_v1.json',dict(status='ONE_CPU_EXISTING_OUTPUT_DIAGNOSTIC_PREVIEW',clip=r['clip'],source_index=6,physical_frame_range=[100,160],frames=60,fps=15,
        comparison_result_binding=bind(NS+'/result_v1.json'),identity_binding=r['identity_binding'],seed=144123,
        seed_selection_rule='First entry in the frozen seed list, not selected by individual quality.',
        left=dict(label='Current zero / 240 updates',recipe='zero',seed=144123),right=dict(label='Existing E9 reference',seed=144123),
        raw_existing_input_plan_binding=bind('logs/c010_existing_baseline_support_retry1_20261021/selected_existing_E9_comparison_plan_v1.json'),
        scene_binding=json.loads((ROOT/'logs/c010_all_pair_layout_audit_retry1_20261021/integration_plan_v1.json').read_text('utf8'))['scene_binding'],
        camera_binding=bind('logs/c010_all_pair_layout_audit_retry1_20261021/actual_shared_camera_projection_v1.json'),
        PCM_binding=next(x['PCM_binding'] for x in json.loads((ROOT/'logs/c010_remaining_sources_audio_20261021/all_eight_source_audio_manifest_v1.json').read_text('utf8'))['sources'] if x['source_index']==6),
        display_contract='Same retarget and face transfer as existing preview; both motion and face from own generated seed. No new smoothing, head cap, time scaling or reference substitution.',
        geometry_gate='Check both sides all60 frames under common fixed cameras before first render; stop before rendering if clipping or source identity check fails.',
        rendering='One CPU-only side-by-side body/face diagnostic video, 240 images, original4 seconds; shared cameras, material and relative lights.',
        purpose='Basic motion readability; not coordination blind rating, training efficacy or matched-noise comparison.',
        CPU_wall_seconds=1200,RSS_limit_bytes=3<<30,new_model_calls=0,new_updates=0,GPU=False,human_ratings=False,automatic_other_trial_batches=False))
    notice='> **2026-10-21 C-010同段旧E9质量对照完成**：输入/Mel/HuBERT/有效统计量及GT身份通过；旧E9双手典型步幅约2.18/2.56厘米，当前短训约13.2–14.4厘米，且E9仍有GT约1.46倍动作幅度。仅单源描述、非因果或自然度通过；下一一次CPU同段人物诊断预览。见[检查与曲线]({link})。'
    old='- 当前唯一下一项为CPU复核冻结的Lawrence108已有E9输出：先验SHA/统计量/Mel-HuBERT/GT身份，再在同一源骨架60帧比较头手连续性和SO(3)步长；仅复用已公开开发输出，不新增生成/GPU/模型加载/训练/人物渲染或人评。'
    new='- [x] `P1` 完成Lawrence108已有E9输出与三配方/GT同段身份和源骨架连续性对照；E9明显较连贯且未近乎静止，仍未判自然度合格。[检查与曲线](records/2026-10-21-c010-existing-E9-motion-comparison.md)。\n- 当前唯一下一项为一次CPU同段人物诊断预览：Lawrence108/先验seed144123，既有E9参照与当前zero，原4秒声音、共同镜头/灯光/材质，先全帧几何检查再渲染编码；不调用模型、训练、扩其余47对、评分或改默认。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        p=ROOT/name;raw=p.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n';line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        if name=='paper-workbench/tasks.md':
            assert raw.count(old.encode())==1;raw=raw.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        p.write_bytes(raw)
    save('current_handoff_and_result_v1.json',dict(status='ONE_SOURCE_E9_CONTINUITY_BETTER_THAN_CURRENT_PILOTS_QUALITY_NOT_ACCEPTED',
         result_binding=bind(NS+'/result_v1.json'),record_binding=bind(RECORD),plot_binding=bind(NS+'/same_source_frame_steps_v1.png'),
         publisher_binding=bind('assets/publish_c010_existing_E9_motion_v1.py'),next_preview_plan_binding=bind(NS+'/next_single_preview_plan_v1.json'),
         source_count=1,matched_noise=False,training_causality_established=False,quality_fixed=False,human_study_ready=False,
         new_model_calls=0,new_updates=0,render_calls=0,ratings=0,manuscript_edited=False,
         next_task='One CPU existing E9 vs current zero same-source character diagnostic preview; no model calls or training.'))
    for b in r['input_bindings']:assert bind(b['path'])==b
    print('PUBLISHED ONE_SOURCE_E9_CONTINUITY_BETTER_THAN_CURRENT_PILOTS_QUALITY_NOT_ACCEPTED')


if __name__=='__main__':main()
