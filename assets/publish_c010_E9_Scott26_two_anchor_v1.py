# -*- coding: utf-8 -*-
"""Publish verified Scott26 CPU diagnostics; no manuscript or model changes."""
from pathlib import Path
import hashlib,json,psutil
ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_Scott26_two_anchor_20261021';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-21-c010-E9-Scott26-two-anchor.md'

def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    f=ROOT/p;h=hashlib.sha256()
    with f.open('rb') as stream:
        for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())
def gone(p,b):return not psutil.pid_exists(p) or psutil.Process(p).create_time()!=b
def save(n,d):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)

def main():
    result=read(NS+'/four_composition_readback_v1.json');render=read(NS+'/render_stage_complete_v1.json')
    visual=read(NS+'/agent_visual_review_v1.json');identity=read(NS+'/input_identity_v1.json')
    prior=read('logs/c010_E9_Lawrence6_two_anchor_20261021/current_handoff_and_result_v1.json')
    assert (prior['cumulative_pairing_sources'],prior['cumulative_pairing_trials'])==(4,8)
    assert identity['source_index']==4 and identity['clip']=='2_scott_0_26_26'
    assert identity['historical_group']=='E149' and identity['historical_batch_position']==identity['audio_bank_index']==0 and identity['archive_shape']==[2,2,16,34,192]
    sources=read('logs/c010_E9_pairing_readability_20261021/private_components_and_answers_v1.json')['sources'][:5]
    assert len({s['source_id'] for s in sources})==5 and len({s['speaker'] for s in sources})==4
    assert sources[4]['speaker']==sources[1]['speaker'] and sources[4]['clip']==identity['clip']
    assert result['all120_master_frames_and_PCM_bitwise_equal'] and result['original_and_swapped_component_marginals_exact']
    assert result['two_decoded_AAC_audio_payloads_bitwise_equal'] and render['images']==480
    assert visual['all8_sheets_both_decoded_stills_and_four_composition_chart_inspected'] and not visual['human_readability_or_coordination_accepted']
    bindings=identity['input_bindings']+result['input_bindings']+prior['protected_bindings']
    bindings += visual['reviewed_image_bindings']+[result['chart_binding']]
    media=[];processes=[]
    for anchor in ('anchor_E1','anchor_E2'):
        n=NS+'/'+anchor
        p=read(n+'/CPU_process_exit_v1.json');assert p['returncode']==0 and p['process_exited_and_reaped'] and gone(p['pid'],p['birth']);processes.append(p)
        row=dict(anchor=anchor)
        for mode,name in [('view','encoding_and_decode_receipt_v1.json'),('master','lossless_encoding_and_decode_receipt_v1.json')]:
            e=read(n+'/'+name);bindings+=[bind(n+'/'+name),e['source_binding'],e['video_binding']]
            assert e['encoder_returncode']==0 and e['encoder_exited_and_reaped'] and gone(e['encoder_pid'],e['encoder_birth'])
            processes.append(dict(pid=e['encoder_pid'],birth=e['encoder_birth'],returncode=0,exited_and_reaped=True))
            if mode=='master':
                d=e['lossless_decode_process'];assert d['returncode']==0 and d['exited_and_reaped'] and gone(d['pid'],d['birth']);processes.append(d)
            row[mode]=e['video_binding']
        media.append(row)
    unique={b['path']:b for b in bindings}
    for b in unique.values():assert bind(b['path'])==b,b['path']
    old='- 当前唯一下一项为按固定源顺序准备Scott26的两锚点CPU人物诊断：固定本源层级/已有输出/声音，共同视图及可核验编码，保留原幅度及残余抖动；先只这一源，不扩最后一源、新模型生成、GPU、训练、招募或评分。'
    assert (ROOT/'paper-workbench/tasks.md').read_text('utf8').count(old)==1
    links='\n'.join(f"- {r['anchor']}：[原速有声MP4](../../{r['view']['path']})、[无损RGB/PCM母版](../../{r['master']['path']})" for r in media)
    q=identity['quality_notes']
    text=f'''# C-010：Scott26两锚点原配／交换人物诊断

**第五固定源Scott26的两段4秒对照和无损母版已完成。480张CPU人物图组成四个E/G组合；原配与交换使用完全相同的组件及次数，未挑选更好看的片段。**

{links}

- [四组合第30帧图](../../{NS}/four_compositions_frame30_v1.png)
- [真实四组合、轨迹和媒体核验](../../{NS}/four_composition_readback_v1.json)
- [原始归档、骨架和音频身份核验](../../{NS}/input_identity_v1.json)
- [静态视觉检查范围](../../{NS}/agent_visual_review_v1.json)

## 固定输入与组合

固定源2_scott_0_26_26，源序号4；使用已有E9两种子144123和244123的第100–159帧，60帧/15fps/原速4秒。原配侧依预先规则交替：E1组A为E1/G1原配、B为E1/G2交换；E2组A为E2/G1交换、B为E2/G2原配。图表按行E1/E2、列G1/G2排列，因此原配仍在对角线上。这里的手势组件包含头、躯干、双臂、手和手指。

本源为E149两条批次中的第0条，step_50形状为2×2×16×34×192，使用本组归一化银行及第0条音频缓存。没有套用前四源E148银行或全局片段索引4。原始归档反标准化后的轴角和表情与冻结数组逐元素相同，实际BVH层级与SHA核对一致。源FK重放世界旋转与冻结四元数的最大矩阵误差为{max(identity['FK_matrix_errors']):.3g}。原音频前四个缓存窗口逐元素一致；裁出同一64000点、16kHz单声道PCM，两段声画均从0开始。

## 显示与实际核验

两组使用同一人物、灯光、材质、相机和渲染种子，CPU四线程、身体4采样／脸部8采样；身体480×600与脸部480×480原生图无缩放拼入1920×800画布。既有表情clip/eyeWide映射、固定根腿和低采样灰色诊断人物均保留，未加平滑、放大动作或改速。

同一锚点两侧表情完全相同；跨锚点同侧动作四元数逐元素相同，实际渲染头和双手轨迹最大误差为0。四个组合各一次，原配与交换的原表情、显示表情和身体组件SHA及计数完全相同；这不代表像素边际相同，头姿和遮挡会影响脸部画面。

两份FFV1/bgr0母版解码的120个整帧RGB SHA分别与拼版输入完全一致，480个源PNG窗口在编码前逐像素一致，两份PCM均与原128000字节音频相同。MP4为H.264/CRF18/yuv420p与AAC有损副本；两份实际AAC解码音轨彼此相同，含填充{result['decoded_audio_samples']}点，不能称其与原PCM无损一致。两种格式均完整解码、60帧/15fps/4秒通过。

八张全帧表覆盖全部480张原图，两张完整解码第30帧与四组合图已查看；可核对人物完整、帧序、A/B条件和局部表情响应。静态图检查不等于完整动态人类观看、听感或口型同步验收；未进行可读性、自然度或协调偏好评分。

## 原幅度、残余抖动与主线边界

此前本源原骨架诊断的整体动作幅度约GT的{q['amplitude_GT_ratio']:.3f}倍；左右手逐帧步长分别约GT的{q['hand_step_GT_ratios']['LeftHand']:.2f}/{q['hand_step_GT_ratios']['RightHand']:.2f}倍，加速度约{q['hand_acceleration_GT_ratios']['LeftHand']:.2f}/{q['hand_acceleration_GT_ratios']['RightHand']:.2f}倍，非拼接内段仍约{q['hand_interior_acceleration_GT_ratios']['LeftHand']:.2f}/{q['hand_interior_acceleration_GT_ratios']['RightHand']:.2f}倍。整体幅度接近GT，局部仍有快速波动；播放原速并不消除模型抖动。以上为此前同源已冻结数值，不是新渲染重新估计。

六个固定开发源现完成前五源的原配／交换人物材料，共10/12锚点题、20/24组合，覆盖5个片段、4位说话人。Scott26与Scott101来自同一说话人，须按片段／说话人层级处理，不能把两种子、帧、组件或评分者当新增独立源。材料只是使C-010“相同组件边际下比较原配与交换”的问题可实际观看，尚未证明协调收益，也未达到招募条件。

本轮两组CPU渲染共{render['seconds']:.1f}秒，单个Blender进程峰值最高{max(p['peak_RSS_bytes'] for p in render['results'])/2**20:.1f}MiB，所属渲染、编码和解码进程均已退出。Matroska音频时长按实际PCM样本长度核对，渲染及编码输入SHA保持。无模型生成、GPU或参数更新；论文正文、旧48题协议、旧E9未验收和E580/E583的PILOT_NOT_PROMISING保持。

下一只按固定顺序准备第六源Lawrence108的两锚点CPU人物诊断，核对其E149批次索引1，保留原幅度和残余抖动；不自动追加生成、训练、招募或评分。
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    notice='> **2026-10-21 C-010第五源Scott26交付**：两锚点原速对照、480张CPU人物图及120帧无损RGB/PCM母版完成，组件次数/轨迹/音轨一致；保留约0.98倍GT原幅度及残余抖动。当前5/6源、10/12题，无协调评分；下一只第六源Lawrence108。见[视频与证据]({link})。'
    new='- [x] `P1` Scott26两锚点原配／交换CPU人物材料交付：核对E149批次0及对应银行，480张图、120母版帧及原PCM逐字节核验，固定组件边际/轨迹/实际音轨一致，全帧表已查看；保留原幅度与抖动，无评分。[视频与证据](records/2026-10-21-c010-E9-Scott26-two-anchor.md)。\n- 当前唯一下一项为按固定源顺序准备Lawrence108的两锚点CPU人物诊断：核对E149批次1及对应银行，固定本源层级/已有输出/声音，共同视图及可核验编码，保留原幅度及残余抖动；先只最后这一源，不追加新模型生成、GPU、训练、招募或评分。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        p=ROOT/name;data=p.read_bytes();nl=b'\r\n' if b'\r\n' in data else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':data=line+data
        else:
            cut=data.index(nl)+len(nl);data=data[:cut]+nl+line+data[cut:]
        if name=='paper-workbench/tasks.md':data=data.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        p.write_bytes(data)
    for b in prior['protected_bindings']:assert bind(b['path'])==b
    save('current_handoff_and_result_v1.json',dict(status='SCOTT26_TWO_ANCHORS_RENDER_AND_LOSSLESS_MEDIA_COMPLETE',media=media,
        record_binding=bind(RECORD),verification_binding=bind(NS+'/four_composition_readback_v1.json'),visual_binding=bind(NS+'/agent_visual_review_v1.json'),
        publisher_binding=bind('assets/publish_c010_E9_Scott26_two_anchor_v1.py'),protected_bindings=prior['protected_bindings'],
        verified_input_bindings=list(unique.values()),processes=processes,source_count_this_step=1,cumulative_pairing_sources=5,cumulative_pairing_trials=10,cumulative_speakers=4,
        images=480,master_frames=120,new_model_calls=0,new_updates=0,ratings=0,quality_accepted=False,human_study_ready=False,
        next_task='Only last fixed source Lawrence108 two-anchor CPU diagnostics; verify E149 batch index1 and bank, retain original amplitude and jitter, no new generation or training.'))
    print('PUBLISHED SCOTT26_TWO_ANCHORS_RENDER_AND_LOSSLESS_MEDIA_COMPLETE')

if __name__=='__main__':main()
