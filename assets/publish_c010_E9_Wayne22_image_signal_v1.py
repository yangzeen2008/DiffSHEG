# -*- coding: utf-8 -*-
"""Publish measured image responses and freeze a same-gesture expression preview."""
from pathlib import Path
import hashlib,json
import psutil

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_Wayne22_image_signal_20261021';OUT=ROOT/NS
BASES=('logs/c010_E9_Wayne22_pair_preview_20261021','logs/c010_E9_Wayne22_E2_pair_preview_20261021')
RECORD='paper-workbench/records/2026-10-21-c010-E9-Wayne22-image-signal.md'


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    f=ROOT/p;h=hashlib.sha256()
    with f.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())


def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    r=read(NS+'/result_v1.json');review=read(NS+'/independent_readback_and_plots_v1.json')
    visual=read(NS+'/agent_plot_review_v1.json');process=read(NS+'/decoder_process_exit_v1.json')
    h=read(BASES[1]+'/current_handoff_and_result_v1.json');protected=h['protected_bindings']
    for b in r['input_bindings']+[r['plan_binding'],r['arrays_binding'],review['result_binding'],review['source_binding']]+review['plot_bindings']+protected:
        assert bind(b['path'])==b,b['path']
    assert visual['both_plots_inspected'] and not visual['coordination_or_perceptibility_accepted']
    assert r['all60_frames_retained'] and r['decoded_video_frames']==120 and process['returncodes']==[0,0]
    for pid,birth in zip(process['pids'],process['births']):
        assert not psutil.pid_exists(pid) or psutil.Process(pid).create_time()!=birth
    enc=[read(n+'/encoding_and_decode_receipt_v1.json') for n in BASES]
    same_gesture=[]
    for gi,side in enumerate(('left','right')):
        streams=[]
        for ei,(n,e) in enumerate(zip(BASES,enc)):
            frames=[]
            for frame in range(1,61):
                path=n+'/frames/'+f'{side}_face_{frame:03}.png'
                bound=next(b for b in e['source_frame_bindings'] if b['path']==path)
                assert bind(path)==bound
                frames.append(bound)
            streams.append(dict(expression_index=ei+1,expression_seed=(144123,244123)[ei],frames=frames))
        same_gesture.append(dict(gesture_index=gi+1,gesture_seed=(144123,244123)[gi],streams=streams))
    first_plan=read(BASES[0]+'/render_plan_v1.json')
    save('next_same_gesture_expression_preview_plan_v1.json',dict(status='FIXED_EXISTING_PNG_PREVIEW_INPUTS_NOT_ENCODED',
        source='1_wayne_0_22_22',source_count=1,physical_frame_interval=[100,160],frames=60,fps=15,duration_seconds=4,
        pairs=same_gesture,PCM_binding=first_plan['PCM_binding'],native_face_resolution=[480,480],
        same_head_body_pose_within_each_pair=True,head_and_hand_identity_binding=h['four_composition_binding'],
        selection='Both gestures from the already fixed2x2; all60 frames, no new model output or frame selection.',
        layout='E1 and E2 native480px views side by side; labels outside image windows; no smoothing, crop tracking, resizing or playback-rate change.',
        master='FFV1 Matroska in an RGB-capable pixel format plus original PCM; verify every decoded RGB frame and PCM payload bitwise against the unscaled layout/input.',
        viewing_copy='H.264 MP4, same original15fps and shared AAC input, higher quality than priorCRF18; report actual decoded-vs-raw expression response and encoding residual.',
        pending=['Check local encoder/pixel-format capabilities, then encode only these two same-gesture pairs.',
                 'Inspect all-frame sheets and representative decoded images; no human score or coordination acceptance.'],
        original_source_PNGs_unchanged=True,render_calls=0,new_model_calls=0,new_updates=0,ratings=0,human_study_ready=False))
    table=['| 固定窗口 | 原图：只换表情 | 原图：只换手势 | 成片：只换表情 | 编码对表情差分的残差 |',
           '| --- | ---: | ---: | ---: | ---: |']
    names={'body_full':'全身480×600','face_view_full':'全脸视图480×480','near_face_fixed':'近脸固定256×256'}
    for s in r['summary']:
        table.append(f"| {names[s['region']]} | {s['raw_expression']['pooled_RMSE_RGB8']:.3f} | {s['raw_gesture']['pooled_RMSE_RGB8']:.3f} | {s['decoded_expression']['pooled_RMSE_RGB8']:.3f} | {s['codec_contrast_residual_expression']['pooled_RMSE_RGB8']:.3f} |")
    text='''# C-010：Wayne22四组合的表情/手势图像响应

**真实表情输入变化已进入原始人物图，主要出现在眼、口、下颌附近；换手势带来的整体图像变化更大，但包含头部位移、轮廓和遮挡，不能当成表情被遮蔽或协调性不佳的证明。成片压缩也会改变细微差分。**

本轮只CPU读取既有480张原始PNG和两段视频的120个解码帧；没有渲染、模型计算或训练。分析前固定全部60帧、三个窗口、例图帧1/30/60及差异图色阶0–32，没有按结果挑片。两个表情锚点/两个身体种子仍只是一份开发源。

## 数值和解释

表内均为RGB显示8bit数值差RMSE，范围单位0–255；先在相同时刻比较两个表情或两个手势，再对两对差分与60帧等权池化。不是速度、抖动、光学流、感知距离或协调性分数。

'''+ '\n'.join(table)+'''

近脸窗口固定为脸部480×480图中的[x112:368,y80:336]，没有追踪头部、对齐或头部掩膜；取自先前已查看的头部位置，部分背景/颈部仍在内，不能保证完整头部覆盖。全脸视图还包含肩、手和背景，全身视图还包含固定腿和背景，窗口面积会影响数字。

近脸原图中只换表情为3.553、只换手势为62.482，数值比约17.6。两种输入变化的强度和单位没有校准，头姿移动本身就会产生大片轮廓差，因此不能解读为“人看手势的权重是表情17.6倍”或“表情看不见”。

成片近脸的表情差分为3.744，较原图增加约5.4%；编码对表情差分的残差RMS为1.452。残差不是与信号正交的噪声，不能平方相减或估计信噪比，也不能把增加当作表情增强。全身视图的微小表情响应受编码影响更明显。人物渲染共用随机种子，但没有额外独立噪声控制；低采样、去噪等响应随几何变化也包含在差分里。

![固定原图和差异图](../../logs/c010_E9_Wayne22_image_signal_20261021/fixed_near_face_difference_examples_v1.png)

差异图是放大的伪彩显示，色阶在32处饱和；示例手势差异约43%–47%像素达到此上限，表情约0.18%–0.44%，不能按色块直接比较人的注意力。原图列可见局部眼、口形态响应，而非整个脸“没有变化”。

![全部60帧同时间对照](../../logs/c010_E9_Wayne22_image_signal_20261021/all60_fixed_window_contrasts_v1.png)

曲线是在同一时间戳跨组合比较，不是相邻帧的时间差分。第30帧由独立程序重新解码并用float64复算全部区域/配对，误差最大约2.82e-6个RGB8数值，低于接线容差2e-5；它不是质量门槛。两张图已查看，原图与两段视频SHA保持。

## 主线下一步

当前材料已经能分离“换表情”和“换手势”的呈现响应，但没有人的可读性或配合偏好证据。下一只复用现有PNG做两个固定手势的E1/E2原速脸部对照：头姿/身体保持一致，不让手势差异混入表情检查；保留逐帧RGB和PCM可核验的无损母版，再生成播放副本并复核编码残差。所有帧和两份手势都保留，不新增人物渲染或其他源。

本轮约24.7秒，主进程记录峰值约143MiB，两解码子进程合计峰值约245MiB，均已回收。论文正文/旧48题协议不变；E9质量未通过，E580/E583仍为PILOT_NOT_PROMISING。

- [全帧数值、原图和视频输入绑定](../../logs/c010_E9_Wayne22_image_signal_20261021/result_v1.json)
- [分析前冻结的窗口与解释限制](../../logs/c010_E9_Wayne22_image_signal_20261021/plan_v1.json)
- [独立解码、float64复核及图表绑定](../../logs/c010_E9_Wayne22_image_signal_20261021/independent_readback_and_plots_v1.json)
- [下一固定手势对照的240张PNG输入清单](../../logs/c010_E9_Wayne22_image_signal_20261021/next_same_gesture_expression_preview_plan_v1.json)
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    old='- 当前唯一下一项为CPU分析Wayne22既有四组合的固定渲染窗口：分别核对只换表情/只换手势时的图像变化与脸部/身体信号，生成静态诊断图；不把像素差当协调性收益，不新增人物渲染、其他源、模型生成、GPU、训练、招募或评分。'
    new='- [x] `P1` Wayne22既有480张PNG/120解码帧完成固定窗口的表情/手势图像响应与编码残差复核、float64独立读回和静态图查看；不把像素差判为协调性。[数值与图](records/2026-10-21-c010-E9-Wayne22-image-signal.md)。\n- 当前唯一下一项为仅复用既有PNG制作Wayne22两组固定手势的E1/E2原速脸部对照：保持同头姿/身体、同音频，验证逐帧RGB/PCM无损母版及播放副本编码残差；不新增人物渲染、其他源、模型生成、GPU、训练、招募或评分。'
    assert (ROOT/'paper-workbench/tasks.md').read_text('utf8').count(old)==1
    notice='> **2026-10-21 C-010四组合图像响应完成**：只换表情的局部响应主要在眼/口，固定近脸原图差异RMS3.55、换手势62.48；后者含头姿位移，不能判遮蔽/协调。压缩会改变细微差分。下一复用PNG做同手势E1/E2对照及无损母版。见[数值与原图]({link})。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        p=ROOT/name;data=p.read_bytes();nl=b'\r\n' if b'\r\n' in data else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':data=line+data
        else:
            cut=data.index(nl)+len(nl);data=data[:cut]+nl+line+data[cut:]
        if name=='paper-workbench/tasks.md':data=data.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        p.write_bytes(data)
    for b in protected:assert bind(b['path'])==b
    save('current_handoff_and_result_v1.json',dict(status='EXISTING_WAYNE22_IMAGE_RESPONSE_AND_CODEC_READBACK_COMPLETE',
        result_binding=bind(NS+'/result_v1.json'),independent_binding=bind(NS+'/independent_readback_and_plots_v1.json'),
        plot_bindings=review['plot_bindings'],visual_binding=bind(NS+'/agent_plot_review_v1.json'),
        record_binding=bind(RECORD),publisher_binding=bind('assets/publish_c010_E9_Wayne22_image_signal_v1.py'),
        next_plan_binding=bind(NS+'/next_same_gesture_expression_preview_plan_v1.json'),protected_bindings=protected,
        sources=1,raw_images=480,decoded_frames=120,new_model_calls=0,new_updates=0,render_calls=0,ratings=0,
        human_study_ready=False,perceptibility_or_coordination_accepted=False,
        next_task='Existing PNGs only: two same-gesture E1/E2 native-face previews, bit-exact RGB/PCM master and decoded viewing-copy residual check.'))
    print('PUBLISHED EXISTING_WAYNE22_IMAGE_RESPONSE_AND_CODEC_READBACK_COMPLETE')


if __name__=='__main__':main()
