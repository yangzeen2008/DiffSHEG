# -*- coding: utf-8 -*-
"""Independent CPU readback, freeze Wayne22 inputs, and publish numeric limits."""
from pathlib import Path
import hashlib
import json
import time
import wave

import numpy as np
import psutil
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_display_transfer_20261021'
OUT=ROOT/NS
PAIR='logs/c010_E9_pairing_readability_20261021'
RECORD='paper-workbench/records/2026-10-21-c010-E9-display-transfer.md'


def read(p):
    return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    path=Path(p)
    if not path.is_absolute():path=ROOT/path
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())


def save(name,obj):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    start=time.monotonic()
    cpu=read(NS+'/CPU_transfer_and_audio_v1.json')
    geometry=read(NS+'/actual_geometry_verification_v1.json')
    plan=read(NS+'/geometry_plan_v1.json')
    process=read(NS+'/CPU_process_exit_v1.json')
    paired=read(PAIR+'/private_components_and_answers_v1.json')
    protocol=read(PAIR+'/protocol_v1.json')
    protected=read(PAIR+'/current_handoff_and_result_v1.json')['protected_bindings']
    old='- 当前唯一下一项为CPU核对旧E9全部24组合的既有人物映射/表情限幅前后差异及同源音频裁剪契约，固定首源Wayne22/首锚点的单例原配/交换诊断输入；不改生成参数、不启动人物整批渲染、GPU、训练、招募或评分。'
    assert (ROOT/'paper-workbench/tasks.md').read_text('utf8').count(old)==1
    for b in cpu['input_bindings']+protected+[plan['payload_binding']]:assert bind(b['path'])==b
    assert geometry['status']=='COMPLETE_ACTUAL_GEOMETRY_NO_RENDER'
    assert (geometry['poses'],geometry['projections'],len(geometry['rows']),len(geometry['mesh_contrasts']))==(1440,2880,24,12)
    assert process['returncode']==0 and process['stop_reason'] is None and process['process_exited_and_reaped']
    assert not psutil.pid_exists(process['pid']) or psutil.Process(process['pid']).create_time()!=process['birth']
    assert not any((p.info['name'] or '').lower()=='blender.exe' for p in psutil.process_iter(['name']))
    assert set(r['composition_id'] for r in geometry['rows'])==set(c['composition_id'] for c in paired['compositions'])
    assert all(r['frames']==60 for r in geometry['rows'])
    assert geometry['render_calls']==0 and not geometry['scene_saved'] and not geometry['visual_review_completed']
    readback=[];head_hand=[]
    with np.load(ROOT/plan['payload_binding']['path'],allow_pickle=False) as z, np.load(ROOT/protocol['payload_binding']['path'],allow_pickle=False) as original:
        quats=z['quaternions'].copy();raw=z['raw_faces'].copy();display=z['display_faces'].copy()
        # Independent scalar application of the actual frozen channel rules.
        scalar=np.array([[[min(max(v,0)*.25,.20) if j in (20,21) else min(max(v,0),1)
                           for j,v in enumerate(frame)] for frame in sequence] for sequence in raw])
        assert np.array_equal(scalar,display)
        for i,c in enumerate(paired['components']):
            assert np.array_equal(original[c['expression_id']+'_raw'],raw[i])
        for t in paired['trials']:
            a=next(c for c in plan['compositions'] if c['composition_id']==t['A'])
            b=next(c for c in plan['compositions'] if c['composition_id']==t['B'])
            assert a['source_index']==b['source_index']==t['source_index']
            assert a['face_index']==b['face_index'] and a['body_index']!=b['body_index']
            assert np.array_equal(display[a['face_index']],display[b['face_index']])
            assert not np.array_equal(quats[a['body_index']],quats[b['body_index']])
            readback.append(dict(trial_id=t['trial_id'],same_applied_expression=True,different_body_rotations=True))
        for s,source in enumerate(plan['sources']):
            index={node['name']:i for i,node in enumerate(source['nodes'])}
            q0=np.roll(quats[2*s],-1,axis=-1);q1=np.roll(quats[2*s+1],-1,axis=-1)
            measures={}
            for name in ('Head','LeftHand','RightHand'):
                angle=np.rad2deg((Rotation.from_quat(q0[:,index[name]]).inv()*Rotation.from_quat(q1[:,index[name]])).magnitude())
                measures[name]=dict(RMS_degrees=float(np.sqrt(np.mean(angle**2))),max_degrees=float(angle.max()))
            head_hand.append(dict(source_index=s,clip=source['clip'],between_body_seeds_global_rotation=measures,
                right_multiplication_by_fixed_alignment_preserves_relative_angles=True))
        first=next(t for t in paired['trials'] if t['source_index']==0 and t['anchor_seed']==144123)
        assert first['clip']=='1_wayne_0_22_22' and first['original_side']=='A'
        c0=next(c for c in plan['compositions'] if c['composition_id']==first['A'])
        c1=next(c for c in plan['compositions'] if c['composition_id']==first['B'])
        assert c0['condition']=='original' and c1['condition']=='swapped' and c0['face_index']==c1['face_index']==0
        preview_quats=np.stack([quats[c0['body_index']],quats[c1['body_index']]])
        preview_raw=np.stack([raw[0],raw[0]])
        preview_display=np.stack([display[0],display[0]])
        assert np.array_equal(preview_raw[0],preview_raw[1]) and np.array_equal(preview_display[0],preview_display[1])
        with (OUT/'Wayne22_original_swapped_preview_inputs_v1.npz').open('xb') as f:
            np.savez(f,quaternions=preview_quats,raw_faces=preview_raw,display_faces=preview_display)
    with np.load(OUT/'Wayne22_original_swapped_preview_inputs_v1.npz',allow_pickle=False) as z:
        assert np.array_equal(z['quaternions'],preview_quats) and np.array_equal(z['raw_faces'],preview_raw) and np.array_equal(z['display_faces'],preview_display)
    for row in cpu['audio_rows']:
        with wave.open(str(ROOT/row['source_binding']['path']),'rb') as w:
            w.setpos(106666);cut=w.readframes(64000)
        assert len(cut)==128000 and hashlib.sha256(cut).hexdigest()==row['crop_payload_SHA256']
        assert len(row['first_four_cached_windows'])==4 and all(w['bitwise_equal'] for w in row['first_four_cached_windows'])
        if 'export_binding' in row:
            assert bind(row['export_binding']['path'])==row['export_binding']
            with wave.open(str(ROOT/row['export_binding']['path']),'rb') as w:
                assert (w.getnchannels(),w.getframerate(),w.getsampwidth(),w.getnframes())==(1,16000,2,64000)
                assert w.readframes(64000)==cut
    first_source=plan['sources'][0]
    save('Wayne22_original_swapped_preview_plan_v1.json',dict(status='FIXED_INPUTS_CPU_PREVIEW_PENDING',
        source=first_source,clip=first['clip'],trial_id=first['trial_id'],frames=60,fps=15,duration_seconds=4,
        selection='First source and first anchor fixed in prior protocol, not selected by these display results.',
        A=dict(condition='original',expression_seed=144123,gesture_seed=144123,composition_id=first['A']),
        B=dict(condition='swapped',expression_seed=144123,gesture_seed=244123,composition_id=first['B']),
        payload_binding=bind(NS+'/Wayne22_original_swapped_preview_inputs_v1.npz'),
        PCM_binding=cpu['audio_rows'][0]['export_binding'],scene_binding=plan['scene_binding'],camera_binding=plan['camera_binding'],
        channel_binding=plan['channel_binding'],mapping_helper_binding=plan['mapping_helper_binding'],
        display_transfer=dict(face_clip=[0,1],eyeWide_scale=.25,eyeWide_max=.20,head_scale=1,head_cap=None,smoothing=False),
        pending_executor_requirement='New renderer must use this source hierarchy. Existing E9-vs-zero worker hardcodes Lawrence108 and cannot be invoked for Wayne22.',
        required_QA='All60 frames, both common body/face cameras, shared lights/material, original speed, full audio/video decoding and visual review before any material-readability claim.',
        CPU_only=True,render_started=False,human_study_ready=False,new_model_calls=0,new_updates=0,ratings=0))
    save('independent_readback_v1.json',dict(status='PASS_SCALAR_TRANSFER_AUDIO_AND_TRIAL_READBACK',
        verifier_binding=bind('assets/finalize_c010_E9_display_transfer_v1.py'),
        CPU_result_binding=bind(NS+'/CPU_transfer_and_audio_v1.json'),
        geometry_binding=bind(NS+'/actual_geometry_verification_v1.json'),
        process_binding=bind(NS+'/CPU_process_exit_v1.json'),trial_checks=readback,
        same_expression_different_body_preserved_all12=True,between_body_seed_rotation_metrics=head_hand,
        scalar_transfer_bitwise_equal=True,all_six_audio_payload_SHA_replayed=True,
        single_audio_export_byte_exact=True,single_preview_NPZ_roundtrip_bitwise_equal=True,
        elapsed_seconds=time.monotonic()-start))
    table=['| 源片 | 限幅后两种子表情系数差异保留 | 同身体下表情变化的头部投影RMS/像素 |',
           '| --- | ---: | ---: |']
    for s,r in enumerate(cpu['seed_contrasts']):
        m=[m['projected_head_vertex_displacement_RMS_pixels'] for m in geometry['mesh_contrasts'] if m['source_index']==s]
        table.append(f"| {r['clip']} | {100*r['coefficient_difference_retention']:.2f}% | {min(m):.3f}–{max(m):.3f} |")
    text='''# C-010：旧E9配对素材的人物映射、限幅与音频检查

**24组合/1440姿态的实际人物几何检查完成。现有限幅保留约94%–99.5%的两种子表情系数差异，未把对照压成相同参数；但脸部网格投影差异较小，人的可读性仍需真实单例视频判断。**

沿上一轮六源/12题的冻结组合，CPU重放既有表情传递、身体全局旋转和统一音频契约，没有新模型输出、平滑或参数修改。后台Blender5.2.2只测量几何，不渲染、不保存场景；任务约9.3秒、记录峰值约308MiB，进程已回收。

## 映射与数值差异

51表情通道按源索引逐项匹配ARKIT通道表。人物沿用clip[0,1]，eyeWideLeft/Right缩放0.25后封顶0.20；12份表情共有36720个值，其中3673个小于0、0个大于1，4887个值在传递后改变。这个计数包括眼部缩放，不是丢失率。

'''+'\n'.join(table)+'''

“保留”是限幅后/前的两种子51维差值RMSE比，不能解释为可见信息百分比或质量分。每个源都没有整条通道或整帧的两种子差异被完全压为零。

像素量来自同一身体种子下分别施加两份表情：对2299个头部ROI顶点，在固定480×480脸部相机平面投影后计算位移RMS。每源两个身体种子各算一次。它是几何投影，未考虑光照、纹理、光栅、遮挡和局部高敏感区域，不能用1像素自行设定感知通过/失败门槛。

本轮12题每题两侧仍保持同一份表情，只换身体：从真实输入重新核对，施加后的表情逐元素一致，身体全局旋转不同。表中两份表情差异是对两个锚点的诊断，不是每题A/B表情不同。

身体使用43个目标骨骼。按原BVH的通道索引解码47个建模关节，短名RArm/LHand等与实际RightArm/LeftHand存在别名，不能按字符串相等来判映射失败。40个建模关节直接映射；Neck1及双手Ring/Pinky/Index基部共7个通过子关节全局旋转传递；Spine1、Spine3、Head这3个未直接建模节点仍在全局链中。47个均能到达映射目标，不等同于47关节结构完整复刻。

实际后台检查全部24组合、每组60帧，共1440次蒙皮网格求值及2880次相机包围盒投影。43个目标旋转误差最大低于既定0.003弧度接线容差，51键写入误差约2.98e-8；身体与脸部视图的所有边界余量均大于0.05，头部ROI包围盒最小约191像素高。头部朝向余弦只是粗略代理，没有做遮挡或可见性通过判定。原场景SHA不变，未完成任何新人物图像的目检。

## 音频与固定下一单例

六份源WAV预定前四个缓存音频窗逐元素相等；固定第106666:170666采样，64000点/4秒，逐源PCM内容SHA读回一致。不搜索偏移、不重采样、不改音量；这验证来源和时段，不验证人的口型同步感。

只导出了预先固定的首源Wayne22这一个4秒PCM，读回与原始WAV字节完全相同，并固定一次原配/交换预览输入：表情锚点144123，A身体144123、B身体244123；两侧原始及施加表情均完全相同，60帧/15fps不变。输入NPZ已逐元素回读。

下一项是这一例的CPU人物诊断视频及全帧/声音解码目检；不渲染其余11题。旧E9-vs-zero执行器写死Lawrence108层级，不能直接套用Wayne22；新执行器必须显式读取已固定的Wayne22源节点，复核几何后才渲染。

本轮只是接线、数值传递及几何范围完成。旧E9少动/残余抖动备注、人评未就绪和E580/E583的PILOT_NOT_PROMISING均保持；未评分、未招募、未启动GPU/训练、未改论文正文或旧48题协议。

- [传递系数与六源音频缓存复核](../../logs/c010_E9_display_transfer_20261021/CPU_transfer_and_audio_v1.json)
- [全部实际人物几何测量](../../logs/c010_E9_display_transfer_20261021/actual_geometry_verification_v1.json)
- [独立标量公式、音频和逐题读回](../../logs/c010_E9_display_transfer_20261021/independent_readback_v1.json)
- [固定Wayne22单例计划与真实输入](../../logs/c010_E9_display_transfer_20261021/Wayne22_original_swapped_preview_plan_v1.json)
- [Wayne22原始4秒音频](../../logs/c010_E9_display_transfer_20261021/Wayne22_fixed_first60_audio_v1.wav)
- [后台进程退出及资源记录](../../logs/c010_E9_display_transfer_20261021/CPU_process_exit_v1.json)
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    notice='> **2026-10-21 C-010旧E9人物传递检查完成**：24组合/1440实际姿态及2880投影通过接线和范围复核，限幅保留94%–99.5%系数差异；头部表情投影RMS仅约0.37–0.57像素，尚未判可读性。六源音频缓存一致，已固定首源Wayne22原配/交换单例输入；下一一次CPU视频目检。见[测量与限制]({link})。'
    new='- [x] `P1` 旧E9全部24组合完成既有映射/表情传递、六源同段音频缓存及实际1440姿态/2880投影CPU复核；固定Wayne22单例真实输入与PCM，未渲染/评分。[测量与限制](records/2026-10-21-c010-E9-display-transfer.md)。\n- 当前唯一下一项为固定Wayne22/首锚点原配与交换的一次CPU人物诊断预览：新执行器显式读取本源层级，保持原60帧/15fps/共同相机灯光与声音，完成全帧及解码目检和资源回收；不整批渲染、新模型生成、GPU、训练、招募或评分。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;raw_bytes=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw_bytes else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':raw_bytes=line+raw_bytes
        else:
            cut=raw_bytes.index(nl)+len(nl);raw_bytes=raw_bytes[:cut]+nl+line+raw_bytes[cut:]
        if name=='paper-workbench/tasks.md':
            assert raw_bytes.count(old.encode())==1
            raw_bytes=raw_bytes.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        path.write_bytes(raw_bytes)
    for b in cpu['input_bindings']+protected:assert bind(b['path'])==b
    save('current_handoff_and_result_v1.json',dict(status='E9_CPU_DISPLAY_GEOMETRY_AUDIO_COMPLETE_SINGLE_PREVIEW_INPUTS_FIXED',
        result_binding=bind(NS+'/CPU_transfer_and_audio_v1.json'),geometry_binding=bind(NS+'/actual_geometry_verification_v1.json'),
        independent_verification_binding=bind(NS+'/independent_readback_v1.json'),
        next_preview_binding=bind(NS+'/Wayne22_original_swapped_preview_plan_v1.json'),record_binding=bind(RECORD),
        protected_bindings=protected,compositions=24,poses=1440,projections=2880,all_inputs_unchanged=True,
        human_study_ready=False,perceptibility_accepted=False,quality_accepted=False,visual_review_completed=False,
        new_model_calls=0,new_updates=0,render_calls=0,ratings=0,manuscript_edited=False,
        next_task='One CPU-only fixed Wayne22/144123 original-vs-swapped character preview, all60 frames and audio/video QA, then cleanup.'))
    print('RESULT '+json.dumps(dict(status='E9_CPU_DISPLAY_GEOMETRY_AUDIO_COMPLETE_SINGLE_PREVIEW_INPUTS_FIXED',record=RECORD)))


if __name__=='__main__':main()
