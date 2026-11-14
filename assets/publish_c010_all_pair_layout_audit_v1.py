# -*- coding: utf-8 -*-
"""Finalize shared framing audit and explicitly labelled render-cost projections."""
from pathlib import Path
import hashlib, itertools, json, os, subprocess, time
import psutil
ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_all_pair_layout_audit_retry1_20261021';OUT=ROOT/NS
PRE='logs/c010_unified_preview_20261021';FACE='logs/c010_dynamic_face_visibility_retry1_20261021'
SELF='assets/publish_c010_all_pair_layout_audit_v1.py';CAM='assets/audit_c010_shared_camera_projection_v1.py'
RECORD='paper-workbench/records/2026-10-21-c010-all-pair-shared-framing.md'
BLENDER=Path('F:/steam/steamapps/common/Blender/blender.exe')
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    path=Path(p);path=path if path.is_absolute() else ROOT/path;h=hashlib.sha256()
    with path.open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())
def check(b):assert bind(b['path'])==b,b['path']
def save(name,obj):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
    return bind(NS+'/'+name)
def main():
    plan=read(NS+'/integration_plan_v1.json');geometry=read(NS+'/all_composition_geometry_v1.json');exit=read(NS+'/CPU_process_exit_v1.json')
    assert exit['returncode']==0 and exit['process_exited_and_reaped'] and geometry['actual_mesh_frame_evaluations']==5760
    for b in plan['input_bindings']:check(b)
    assert not any((p.info['name'] or '').lower()=='blender.exe' for p in psutil.process_iter(['name']))
    frozen=[bind(p) for p in (SELF,CAM,NS+'/all_composition_geometry_v1.json')];start=time.monotonic();peak=0;reason=None
    with (OUT/'CPU_projection_stdout_v1.txt').open('xb') as log:
        child=subprocess.Popen([str(BLENDER),'--background','--factory-startup','--disable-autoexec','--python-exit-code','1','--python',str(ROOT/CAM)],cwd=str(ROOT),env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4'),stdout=log,stderr=subprocess.STDOUT)
        process=psutil.Process(child.pid);birth=process.create_time()
        try:
            while child.poll() is None:
                try:peak=max(peak,process.memory_info().rss)
                except psutil.NoSuchProcess:pass
                if time.monotonic()-start>30:reason='30-second projection cap'
                if peak>1<<30:reason='1GiB projection RSS cap'
                if (OUT/'STOP.json').exists():reason='STOP'
                if reason:child.kill();break
                time.sleep(.1)
            code=child.wait(timeout=15)
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    for b in frozen:check(b)
    save('CPU_projection_process_exit_v1.json',dict(returncode=code,stop_reason=reason,pid=child.pid,birth=birth,elapsed_seconds=time.monotonic()-start,
        peak_RSS_bytes=peak,process_exited_and_reaped=True,inputs_unchanged=True,render_calls=0))
    assert code==0 and reason is None
    camera=read(NS+'/actual_shared_camera_projection_v1.json');assert camera['status']=='PASS_ACTUAL_BLENDER_FIXED_CAMERA_PROJECTION'
    bodies=read(PRE+'/video_encoding_and_decode_v1.json')['frames'];faceframes=read(FACE+'/layout_and_decode_receipt_v1.json')['face_frame_bindings']
    assert len(bodies)==60 and len(faceframes)==120
    for b in bodies+faceframes:check(b)
    observed_body=read(PRE+'/video_process_exit_v1.json');observed_face=read(FACE+'/CPU_process_exit_v1.json')
    body_pair_seconds=observed_body['elapsed_seconds']/60;face_seconds=observed_face['elapsed_seconds']/120
    face_hours=5760*face_seconds/3600;body_hours=[5760*body_pair_seconds*f/3600 for f in (.5,1)]
    body_bytes=sum(b['bytes'] for b in bodies)/60;face_bytes=sum(b['bytes'] for b in faceframes)/120
    budget=save('render_export_budget_v1.json',dict(status='EXACT_COUNTS_WITH_UNCALIBRATED_TIME_STORAGE_PROJECTIONS',trials=48,alternatives=96,
        unique_full_compositions=96,unique_expression_tracks=48,unique_gesture_tracks=48,body_reuse_by_gesture_alone_valid=False,
        body_view_frames=5760,face_view_frames=5760,total_render_image_frames=11520,final_trial_video_count=48,
        fps=15,frames_per_video=60,seconds_per_video=4,trial_playback_seconds=192,unique_alternative_seconds=384,
        independent_sources=8,speakers=4,training_initializations=1,not_48_independent_sources=True,
        source_audio_files_needed=8,source_audio_correspondence_verified_count=1,remaining_audio_sources_need_actual_correspondence=7,
        observed_body_pair_resolution=[960,600],observed_body_pair_CPU_seconds_per_frame=body_pair_seconds,
        observed_face_resolution=[480,480],observed_face_CPU_seconds_per_frame=face_seconds,
        proposed_body_resolution=[480,600],proposed_face_resolution=[480,480],face_projection_CPU_hours=face_hours,
        body_projection_CPU_hours_scenarios=body_hours,total_CPU_hours_scenarios=[face_hours+h for h in body_hours],
        time_projection_assumptions='Face: reuse measured fixed-pair cost. Body: one canonical avatar assumed half to all of measured two-avatar pair cost. Scenarios are not measured bounds or a confidence interval; exclude startup, encoding and review.',
        observed_body_pair_mean_PNG_bytes=body_bytes,observed_face_mean_PNG_bytes=face_bytes,
        projected_raw_PNG_bytes=5760*(body_bytes*.5+face_bytes),
        storage_projection_assumptions='Single body image assumed half the old pair PNG size; compression varies with source, motion and new framing. Excludes retained failed outputs, videos, scenes, temporary files and backup.',
        disk_free_bytes=psutil.disk_usage(str(ROOT)).free,observed_face_peak_RSS_bytes=observed_face['CPU_peak_RSS_bytes'],
        observed_body_peak_RSS_bytes=observed_body['peak_RSS_bytes'],sequential_one_process=True,
        per_process_peak_RSS_not_multiplied_by_96=True,full_batch_started=False,full_batch_cost_calibrated=False,
        measured_bindings=[bind(PRE+'/video_process_exit_v1.json'),bind(FACE+'/CPU_process_exit_v1.json'),bind(PRE+'/video_encoding_and_decode_v1.json'),bind(FACE+'/layout_and_decode_receipt_v1.json')]))
    for path in ('logs/e580_matched_recipe_pilot_retry1_20261020/CPU_score_result_v1.json','logs/e583_zero_expression_single_arm_20261021/CPU_score_result_v1.json'):assert read(path)['status']=='PILOT_NOT_PROMISING'
    parity=read(NS+'/reference_parity_v1.json');cost=read(NS+'/render_export_budget_v1.json');actual=camera['cameras']
    next_task='One bounded CPU benchmark of the shared-camera/canonical-light body+face layout: fixed existing x0/source0 E1/G1 and E1/G2, frames1/30/60, twelve actual renders and image review. No48-trial batch, models,training or ratings.'
    record=f'''# C-010：48对清单接入共同取景与成本核验

**已将原48对清单接入身体＋脸部版式，实际评估96个完整组合、5760帧蒙皮；未开始整批渲染、训练或人评。**

## 清单与统计单位

复用原试次顺序、匿名组件引用及左右分配，未重新抽签或挑选效果好的源片。三方法×八源片×两个表情锚点，形成48试次/96备选；原配对在左/右各24次，每方法8/8。每个手势在原配对和交换配对各出现一次；每个试次两边固定表情、方法、源片与时间。详细组件与原答案仍分开保存，尚不是安全盲评发布包。

去重后仍有96种完整的“表情种子×手势种子”组合。身体镜头里也能看到对应脸部，因此不能把同一手势下E1脸的身体图拿去代表E2脸；按48条手势轨道估算两种视图，会漏算身体脸部的渲染。统计边界仍是八源片、四说话人、一个训练初态；48试次不是48个独立源。

## 真实蒙皮与固定镜头

在真实Blender中加载现有Rocketbox与动画，保留原51通道显示传递、43目标身体骨骼、静态根/腿；按全部八份源BVH层级解析，未读取参考动作替换生成输出。先将快速姿态转换与旧动画全部60帧的4734个实际皮肤顶点及头/手位置比较：最大顶点差{parity['max_vertex_error_metres']:.9g}米，头/手差{parity['max_head_hand_error_metres']:.9g}米，小于预设0.00005米。随后扫描96组合×60帧，未渲染图片。

采用头及脸部后代骨骼合计至少50%蒙皮权重的2299顶点区域，保留头动，无逐片缩放或追踪。全部源/方法共同取景加40%边界余量；实际Blender相机再次投影每组合的全部帧包围盒，共每视图768角点。身体480×600正交尺度{actual['body']['orthographic_scale']:.9f}，脸部480×480正交尺度{actual['face']['orthographic_scale']:.9f}；两视图最小NDC边距分别{actual['body']['minimum_NDC_margin']:.6f}/{actual['face']['minimum_NDC_margin']:.6f}，均在画内。脸部最小头部区域高度{actual['face']['minimum_head_region_height_pixels']:.3f}像素，达到预设180像素工程下限。旧单例镜头此次也未发现出画，但共同镜头重新覆盖全部范围并保持统一余量。

初次CPU启动在Blender类型而非骨骼实例查询API文档，立即退出；无渲染或模型启动。修复为实际骨骼实例调用后重新执行，原失败输出保留。几何进程{exit['elapsed_seconds']:.3f}秒，峰值RSS{exit['peak_RSS_bytes']/2**20:.1f}MiB，已退出回收。相机投影使用独立有界CPU进程，也已退出。

包围盒在画内不是遮挡、自交、面部可识别性或协调性验收。新共同身体镜头与共同相对灯光尚未产出图片；这里只完成几何与镜头接线，不能把旧单例视频当作新呈现已通过目视。

## 素材和成本

整批若采用每组合身体/脸部各一视图，需5760身体帧＋5760脸部帧＝11520张图，最终48条4秒试次视频；独特备选总时长384秒，逐试次播放总时长192秒。需八段源音频，当前只有首源完成缓存波形/BVH/WAV的实际对应核验，另七源只确认头信息与文件存在，仍需补齐。

已有Cycles CPU观测：960×600双人物身体约{body_pair_seconds:.3f}秒/帧，480×480单人物脸部约{face_seconds:.3f}秒/帧。用旧脸部速度外推约{face_hours:.2f}小时；新单人物身体尚未标定，若按旧双人物时间的一半至全部计算，总计约{cost['total_CPU_hours_scenarios'][0]:.2f}–{cost['total_CPU_hours_scenarios'][1]:.2f}小时，另加启动、编码、复核。这是明确假设的场景估计，不是已测上限、可信区间或整批执行承诺。

以旧PNG均值外推原图约{cost['projected_raw_PNG_bytes']/10**9:.2f}GB；单身体PNG按旧双人图一半估算，压缩、构图变化会改变结果，还不包含视频、场景、临时文件及备份。顺序单进程时不能把旧峰值内存乘96。详见[成本回执](../../{NS}/render_export_budget_v1.json)。

## 下一步和证据边界

下一项仅固定首源x0/E1的两个既有组合、1/30/60三帧，以共同镜头和统一相对灯光做身体/脸部共12张CPU渲染，并目视核对、实测新单视图速度。不会启动48对整批、模型调用、训练或评分。随后仍须完成其余七源音频对应、素材/盲化验收，才能谈人评材料就绪。

本轮新模型调用0、参数更新0、渲染0、评分0；E580/E583原短筛`PILOT_NOT_PROMISING`不变，无协调收益、人的可辨率、口型同步或创新成立结论，论文正文未改。
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(record)
    handoff=save('current_handoff_and_result_v1.json',dict(status='48_TRIAL_SHARED_GEOMETRY_AND_BUDGET_AUDIT_COMPLETE',
        trial_count=48,full_compositions=96,mesh_frame_evaluations=5760,original_assignment_preserved=True,matched_side_counts=dict(left=24,right=24),
        geometry_binding=bind(NS+'/all_composition_geometry_v1.json'),camera_binding=bind(NS+'/actual_shared_camera_projection_v1.json'),
        reference_parity_binding=bind(NS+'/reference_parity_v1.json'),budget_binding=budget,plan_binding=bind(NS+'/integration_plan_v1.json'),
        CPU_process_binding=bind(NS+'/CPU_process_exit_v1.json'),projection_process_binding=bind(NS+'/CPU_projection_process_exit_v1.json'),
        failed_attempt_binding=bind('logs/c010_all_pair_layout_audit_20261021/CPU_process_exit_v1.json'),record_binding=bind(RECORD),
        new_model_calls=0,new_updates=0,render_calls=0,ratings=0,full_batch_started=False,human_study_ready=False,
        remaining_audio_alignment_sources=7,coherence_assessed=False,perceptibility_assessed=False,original_negative_screens_unchanged=True,
        training_ready=False,manuscript_edited=False,next_task=next_task))
    notice='> **2026-10-21 C-010共同取景与成本核验完成**：原48对/96组合实际5760帧蒙皮与共同相机投影通过，左右24/24保持。整批需11520张图，CPU约9.9–14.8小时仅为未标定外推；未启动整批。下一仅首源两组合三帧/两视图共12张CPU基准与目视。见[核验记录]({link})。'
    old='- 当前唯一下一项为CPU把既有48对清单接入当前版式，审计跨源/跨模型共同取景、左右分配及明确素材预算；不重复原配对清单，不先渲染48对、训练或人评。'
    new='- [x] `P1` 原48对清单已接入共同版式，实际96组合/5760帧蒙皮与共同投影通过，明确11520帧素材及未标定成本外推；未整批渲染或人评。[记录](records/2026-10-21-c010-all-pair-shared-framing.md)。\n- 当前唯一下一项为固定首源x0/E1两组合、1/30/60三帧，以共同镜头及统一相对灯光做身体/脸部共12张CPU基准渲染与目视；不启动48对整批、模型、训练或评分。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n';line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        if name=='paper-workbench/tasks.md':
            assert raw.count(old.encode())==1;raw=raw.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        path.write_bytes(raw)
    for b in plan['input_bindings']+frozen:check(b)
    save('publication_v1.json',dict(handoff_binding=handoff,record_binding=bind(RECORD),source_binding=bind(SELF),original_inputs_unchanged=True))
    print(json.dumps(dict(status='COMPLETE_CPU_AUDIT',CPU_hours_scenarios=cost['total_CPU_hours_scenarios'],PNG_GB=cost['projected_raw_PNG_bytes']/1e9,minimum_head_pixels=actual['face']['minimum_head_region_height_pixels'])))
if __name__=='__main__':main()
