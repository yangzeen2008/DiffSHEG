# -*- coding: utf-8 -*-
"""Publish the complete single-source2x2 diagnostic; human judgments remain absent."""
from pathlib import Path
import hashlib,json
import psutil

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_Wayne22_E2_pair_preview_20261021'
OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-21-c010-E9-Wayne22-four-compositions.md'
OLD='logs/c010_E9_Wayne22_pair_preview_20261021'


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    path=Path(p)
    if not path.is_absolute():path=ROOT/path
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())


def main():
    plan=read(NS+'/render_plan_v1.json');render=read(NS+'/render_receipt_v1.json')
    process=read(NS+'/CPU_process_exit_v1.json');encoded=read(NS+'/encoding_and_decode_receipt_v1.json')
    four=read(NS+'/four_composition_readback_v1.json');visual=read(NS+'/agent_visual_review_v1.json')
    assert render['status']=='COMPLETE_EXISTING_E9_WAYNE22_E2_PAIR_240_IMAGES'
    assert process['returncode']==0 and process['process_exited_and_reaped'] and render['rendered_images']==240
    assert four['original_and_swapped_component_marginals_exact'] and four['two_decoded_AAC_audio_payloads_bitwise_equal']
    assert visual['all240_images_represented_in_inspected_sheets'] and visual['decoded_frame30_inspected'] and visual['four_composition_chart_inspected']
    assert not visual['coordination_preference_assessed'] and not visual['human_readability_accepted']
    protected=read(OLD+'/current_handoff_and_result_v1.json')['protected_bindings']
    for b in plan['input_bindings']+[plan['payload_binding']]+encoded['source_frame_bindings']+[encoded['video_binding'],four['chart_binding']]+four['input_bindings']+protected:
        assert bind(b['path'])==b,b['path']
    assert not psutil.pid_exists(process['pid']) or psutil.Process(process['pid']).create_time()!=process['birth']
    old='- 当前唯一下一项为同一Wayne22的反锚点E2单例CPU诊断：固定表情244123，原配身体244123与交换身体144123，保持本片时间/声音/相机/灯光，核对两锚点四组合边际并回收资源；不扩其余五源、新模型生成、GPU、训练、招募或评分。'
    assert (ROOT/'paper-workbench/tasks.md').read_text('utf8').count(old)==1
    old_video=read(OLD+'/encoding_and_decode_receipt_v1.json')['video_binding']
    text=f'''# C-010：Wayne22两锚点、四组合人物诊断完成

**第二份表情锚点E2已完成原速4秒有声视频。与已有E1一起，E1/G1、E1/G2、E2/G1、E2/G2四种组合各出现一次；原配条件从E1的A侧换到E2的B侧。组件及次数一致已从真实数组和成片复核，尚无人的协调性结果。**

- [E1视频：A原配，B交换](../../{old_video['path']})
- [E2视频：A交换，B原配](../../{encoded['video_binding']['path']})
- [第30帧四组合并排图](../../{NS}/four_compositions_frame30_v1.png)

| 表情锚点 | A侧，身体G1/144123 | B侧，身体G2/244123 |
| --- | --- | --- |
| E1/144123 | 原配E1/G1 | 交换E1/G2 |
| E2/244123 | 交换E2/G1 | 原配E2/G2 |

两题只覆盖同一开发源Wayne22第100–159物理帧，均60帧/15fps/4秒。每题内部原始表情和施加后的表情逐元素一致，跨题每侧身体全局四元数逐元素一致；两份表情确实不同。逐份组件SHA及使用次数证明原配/交换条件的边际参数完全保持，不声称光栅图像边际相同。

## 实际执行与检查

第二锚点真实CPU渲染240张身体/脸部图；事前120姿态/240投影通过。场景、材质、相机、三盏灯、渲染随机种子及显示映射与E1一致，无平滑或速度变化。两锚点同侧每帧的头/左右手骨骼位置读回误差低于1e-12米，改变表情没有引入额外身体轨迹变化；这种接线一致不代表动作质量合格。

两段视频实际AAC解码内容逐字节相等，共{four['decoded_audio_samples']}个浮点采样。它证明两段使用相同解码声音，AAC仍有损且带尾填充，不等同于原始64000点PCM。两段均完成完整音视频解码。

四份全帧表、完整分辨率的解码第30帧及四组合图已经查看。接受图像完整、共同取景和组合身份；没有完整动态人类观看、听感/口型判断或协调性偏好评分。四组合图的身体为排版缩小，脸部保持原480像素，未改变任一视频。

第二锚点渲染{process['elapsed_seconds']:.2f}秒，记录峰值RSS {process['peak_RSS_bytes']/2**20:.1f}MiB，编码{encoded['elapsed_seconds']:.2f}秒，所属进程均已退出回收。无新模型生成、GPU或训练；未渲染其余五源，未招募或评分，论文正文和旧48题协议SHA不变。

## 目前能回答什么

已得到可具体检查的一源完整交叉：同一手势可以分别配E1/E2，同一表情可以分别配G1/G2。两个相反锚点能在设计上平衡稳定的单一手势/左右偏好；这不是实际人评偏差已被消除的证据，也不能把两个锚点当两个独立源。

下一只CPU读取这四种实际渲染的固定窗口，分别检查“只换表情”和“只换手势”时的图像变化、脸部与身体信号，形成静态诊断图。此举用于检查素材可读性线索，不把像素差或图像交互项充当模型协调性指标，不新增模型输出或其他源视频。

旧E9少动/残余抖动和灰色诊断角色的限制保持，人评未就绪，E580/E583仍为PILOT_NOT_PROMISING。

- [真实四组合、轨迹、音轨复核](../../{NS}/four_composition_readback_v1.json)
- [E2渲染计划](../../{NS}/render_plan_v1.json)
- [E2音视频编码和解码收据](../../{NS}/encoding_and_decode_receipt_v1.json)
- [逐图查看的范围与限制](../../{NS}/agent_visual_review_v1.json)
- [后台资源回收](../../{NS}/CPU_process_exit_v1.json)
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    notice='> **2026-10-21 C-010首源四组合视频齐备**：Wayne22第二锚点E2完成240张CPU图及4秒有声视频，与E1组成完整2×2；同手势轨迹、原配/交换组件次数和实际解码音轨一致。仍无协调性评分；下一只CPU分离四组合中表情/手势的图像变化。见[两片与四组合图]({link})。'
    new='- [x] `P1` Wayne22第二锚点E2完成CPU视频及两锚点四组合实测复核：同手势轨迹、边际材料次数、实际解码音轨一致，240张新图及四组合图已查看；不判协调收益。[两片与四组合图](records/2026-10-21-c010-E9-Wayne22-four-compositions.md)。\n- 当前唯一下一项为CPU分析Wayne22既有四组合的固定渲染窗口：分别核对只换表情/只换手势时的图像变化与脸部/身体信号，生成静态诊断图；不把像素差当协调性收益，不新增人物渲染、其他源、模型生成、GPU、训练、招募或评分。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;data=path.read_bytes();nl=b'\r\n' if b'\r\n' in data else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':data=line+data
        else:
            cut=data.index(nl)+len(nl);data=data[:cut]+nl+line+data[cut:]
        if name=='paper-workbench/tasks.md':
            assert data.count(old.encode())==1;data=data.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        path.write_bytes(data)
    for b in protected:assert bind(b['path'])==b
    handoff=dict(status='WAYNE22_TWO_ANCHOR_FOUR_COMPOSITION_CHARACTER_DIAGNOSTIC_COMPLETE',
        E1_video_binding=old_video,E2_video_binding=encoded['video_binding'],chart_binding=four['chart_binding'],
        record_binding=bind(RECORD),render_plan_binding=bind(NS+'/render_plan_v1.json'),
        render_binding=bind(NS+'/render_receipt_v1.json'),encoding_binding=bind(NS+'/encoding_and_decode_receipt_v1.json'),
        four_composition_binding=bind(NS+'/four_composition_readback_v1.json'),process_binding=bind(NS+'/CPU_process_exit_v1.json'),
        visual_binding=bind(NS+'/agent_visual_review_v1.json'),publisher_binding=bind('assets/publish_c010_E9_Wayne22_E2_pair_preview_v1.py'),
        protected_bindings=protected,sources=1,anchors=2,compositions=4,independent_sources=1,
        new_rendered_images=240,new_model_calls=0,new_updates=0,ratings=0,human_study_ready=False,quality_accepted=False,
        next_task='CPU only: fixed rendered-window expression-only versus gesture-only differences and diagnostic visualization, no new rendering or coordination metric claim.')
    with (OUT/'current_handoff_and_result_v1.json').open('x',encoding='utf8') as f:json.dump(handoff,f,ensure_ascii=False,indent=2,allow_nan=False)
    print('PUBLISHED WAYNE22_TWO_ANCHOR_FOUR_COMPOSITION_CHARACTER_DIAGNOSTIC_COMPLETE')


if __name__=='__main__':main()
