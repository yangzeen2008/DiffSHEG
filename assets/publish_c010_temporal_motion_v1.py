# -*- coding: utf-8 -*-
"""Publish the completed one-trial CPU attribution without claiming a repair."""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
NS = 'logs/c010_temporal_motion_attribution_20261021'
OUT = ROOT / NS
RECORD = 'paper-workbench/records/2026-10-21-c010-temporal-motion-attribution.md'


def bind(path):
    p = ROOT/path
    return dict(path=path, bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def main():
    r = json.loads((OUT/'result_v1.json').read_text('utf8'))
    assert r['status'] == 'PASS_EXISTING_DATA_ATTRIBUTION'
    for b in r['input_bindings'] + [r['output_binding']]:
        assert bind(b['path']) == b
    plot = OUT/'frame_steps_v1.png'; assert not plot.exists()
    with np.load(OUT/'trajectories_v1.npz', allow_pickle=False) as z:
        fig, axes = plt.subplots(3,1, figsize=(10,8), sharex=True)
        for ax, name in zip(axes, ('Head','LeftHand','RightHand')):
            for label, title, color in [('reference_GT','Same-source GT','#333333'),('left','Generated A','#cc6633'),('right','Generated B','#3377bb')]:
                step = np.linalg.norm(np.diff(z[label+'_'+name],axis=0),axis=1)*100
                ax.plot(np.arange(1,60)/15,step,label=title,color=color,linewidth=1.5)
            for seam in (30/15,40/15,50/15):ax.axvline(seam,color='#999999',linestyle=':',alpha=.6)
            ax.set_ylabel(name+'\nstep (cm)');ax.grid(alpha=.2)
        axes[0].legend(ncol=3,fontsize=9);axes[-1].set_xlabel('Time (s), original 15fps samples')
        fig.suptitle('Existing first trial: frame steps before avatar retargeting\nIdentical fixed-root source skeleton; dotted lines mark committed-window seams',fontsize=11)
        fig.tight_layout();fig.savefig(plot,dpi=150);plt.close(fig)
    text = '''# C-010：当前单例的抖动在重定向前已存在

**同一原始骨架、同一段参考动作的CPU对比表明：当前首个zero配方试次的两个生成手势，在显示重定向之前已存在连续的大幅跳变和频繁折返。显示端的头/手位移总体较小，不能把观察到的抖动归因于播放器或重定向放大。尚未修复生成动作。**

用户对本地播放器提出“人物动作巨快，是抖动还是快”的问题后，先复核已有编码为60帧/15fps/4秒，再对原始骨架和已真实渲染的头/手轨迹作对应诊断。只使用当前已暴露首源、zero配方、两个既有生成种子与已核验同段GT；无模型调用、GPU、训练、额外人物渲染或人评。

| 原始骨架，同样15fps | 同段真实参考GT | 生成A | 生成B |
| --- | ---: | ---: | ---: |
| 头部帧间位移中位数 | 0.23厘米 | 6.30厘米 | 6.46厘米 |
| 左手帧间位移中位数 | 1.06厘米 | 11.08厘米 | 10.69厘米 |
| 右手帧间位移中位数 | 0.85厘米 | 12.36厘米 | 11.90厘米 |
| 左手连续位移反向超过90度 | 1/58 | 46/58 | 43/58 |
| 右手连续位移反向超过90度 | 1/58 | 43/58 | 54/58 |

反向计数还要求连续两步均超过1厘米：GT左/右手满足长度条件的候选分别24/22组，两个生成样例均58组。它是本次描述性检查，不是经验证的自然性评分阈值，不能把GT头部0次计数理解为头部完全静止。

![原始骨架帧间位移曲线](../../logs/c010_temporal_motion_attribution_20261021/frame_steps_v1.png)

三处拼接分别为30→31、40→41、50→51帧；最大的头/手跳变均出现在拼接之外，去掉三处后中位数也基本保持，因此只处理窗口接缝不足以解决这个样例。两生成样例原始骨架头部全局角步长中位数12.30/15.39度，参考0.68度；上臂局部角步长中位数约16.58–18.53度，参考0.75–0.84度。使用SO(3)旋转差，避免把轴角表示跨分支误认为运动跳变。

Head节点不在47个建模局部旋转节点内，本诊断中其局部旋转恒等；可见头动来自脊柱/颈部等祖先的合成。此处不能据此建议新增一个“头部局部损失”作为已定位修复。未建模节点对GT和生成均固定为恒等，根也同样固定，故这里比较的是同一诊断骨架，不是包含完整根移动的原始录制。

由捕获重新反归一化、局部旋转合成为全局旋转后，与冻结显示输入四元数的旋转矩阵最大差分别1.11e-15/1.22e-15，输入SHA结束复核保持。显示骨架的头/手典型位移约为原始骨架的78%–86%；骨长/段数不同，该比值不能当成因果贡献比例。源骨架已有抖动，不代表所有重定向细节均已排除。

## 主线决定与边界

协调性预试当前先解决材料可读性问题，暂不扩其余47对人物渲染或启动招募。下一项只在CPU把同一套描述性检查扩到已有三配方×八已暴露源×两个生成种子，比较同段参考、全局/局部旋转和接缝内外，判断是否为跨源共性；不生成新输出、不读holdout、不平滑或降速原材料、不训练。

本地开发者播放器已建包并实际播放，但完整DEBUG导出和浏览器验收尚未完成；不能登记为人评工具已验收，也不能把用户本次肉眼反馈作为受控人评数据。旧协议和旧素材均保留。本记录替代执行队列的优先级，不改变E580/E583原PILOT_NOT_PROMISING结论或论文正文。

- [完整数字与输入绑定](../../logs/c010_temporal_motion_attribution_20261021/result_v1.json)
- [原始轨迹数组](../../logs/c010_temporal_motion_attribution_20261021/trajectories_v1.npz)
- [CPU执行源码](../../assets/diagnose_c010_temporal_motion_v1.py)
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    notice = '> **2026-10-21 C-010抖动来源单例核验**：当前首源zero两样例在原始骨架上已频繁折返，手部典型帧间位移10.7–12.4厘米，同段GT约0.85–1.06厘米；显示位移较小，最大跳变也在接缝外。未修复、无人评，下一仅CPU复核已有48手势的跨源情况。见[检查与曲线]({link})。'
    old = '- 当前唯一下一项为CPU用现有完整单例制作本地开发者演练包：中性footer、同步播放器、四选项/无法判断原因、完整播放后开放回答；浏览器实查，任何导出明确DEBUG不进入人评。不招募、不评分、不扩47对渲染或训练。'
    new = '- [x] `P1` 当前首例两生成手势与同段GT在相同原始骨架/15fps上完成逐帧CPU诊断，确认抖动在显示前已存在且不限于接缝；未修复。[检查与曲线](records/2026-10-21-c010-temporal-motion-attribution.md)。\n- 本地开发者演练包已建并实际播放，DEBUG导出/浏览器完整验收尚未完成；因用户观察到明显抖动，先处理材料可读性问题，不记为人评工具已验收。\n- 当前唯一下一项为CPU复核已有三配方×八已暴露源×两个生成种子的48条手势：同段GT对比、局部/全局旋转及接缝内外描述；不生成新输出、不读holdout、不平滑/降速原素材、不扩47对人物渲染、不招募或训练。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        p=ROOT/name;raw=p.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        if name=='paper-workbench/tasks.md':
            assert raw.count(old.encode())==1
            raw=raw.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        p.write_bytes(raw)
    with (OUT/'current_handoff_and_result_v1.json').open('x',encoding='utf8') as f:
        json.dump(dict(status='ONE_TRIAL_SOURCE_JITTER_CONFIRMED_NOT_REPAIRED',
             result_binding=bind(NS+'/result_v1.json'),record_binding=bind(RECORD),
             plot_binding=bind(NS+'/frame_steps_v1.png'),publisher_binding=bind('assets/publish_c010_temporal_motion_v1.py'),
             quality_issue_open=True,human_study_ready=False,player_full_acceptance_complete=False,
             new_model_calls=0,new_updates=0,render_calls=0,ratings=0,
             next_task='CPU only: descriptive existing 48 gesture trajectories versus eight exposed source references; no new output or training.'),f,ensure_ascii=False,indent=2)
    print('PUBLISHED ONE_TRIAL_SOURCE_JITTER_CONFIRMED_NOT_REPAIRED')


if __name__=='__main__':main()
