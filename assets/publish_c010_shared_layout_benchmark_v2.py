# -*- coding: utf-8 -*-
"""Publish measured still benchmark; preserve scientific and batch boundaries."""
from pathlib import Path
import hashlib,json,statistics
import psutil
ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_shared_layout_benchmark_20261021';OUT=ROOT/NS
OLD='logs/c010_all_pair_layout_audit_retry1_20261021';SELF='assets/publish_c010_shared_layout_benchmark_v2.py'
RECORD='paper-workbench/records/2026-10-21-c010-shared-layout-render-benchmark.md'
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    path=Path(p);path=path if path.is_absolute() else ROOT/path;h=hashlib.sha256()
    with path.open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())
def check(b):assert bind(b['path'])==b,b['path']
def save(name,data):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
    return bind(NS+'/'+name)
def main():
    plan=read(NS+'/render_plan_v1.json');r=read(NS+'/render_receipt_v1.json');cost=read(NS+'/measured_benchmark_and_frame_readback_v1.json');process=read(NS+'/CPU_process_exit_v1.json');scene=read(NS+'/saved_scene_readback_v1.json')
    assert r['status']=='TWELVE_FIXED_SHARED_LAYOUT_RENDERS_COMPLETE' and len(r['rows'])==12 and len(cost['frame_bindings'])==12
    for b in plan['input_bindings']+cost['frame_bindings']:check(b)
    assert len(list((OUT/'frames').glob('*.png')))==12
    assert scene['status']=='PASS_REOPENED_SHARED_LAYOUT_SCENE' and scene['shared_materials'] and scene['lights_unchanged']
    dependencies=[]
    asset_root=(ROOT/'assets/face_models/microsoft_rocketbox_female_adult_01_arkit').resolve()
    for entry in scene['image_dependencies']:
        assert not entry['packed']
        path=Path(entry['path']).resolve();assert path.is_relative_to(asset_root)
        binding=bind(path.relative_to(ROOT).as_posix());assert binding['sha256']==entry['sha256'] and binding['bytes']==entry['bytes']
        dependencies.append(binding)
    assert len(dependencies)==3
    dependency_receipt=save('external_image_dependency_readback_v1.json',dict(status='POST_RENDER_EXTERNAL_IMAGE_DEPENDENCIES_VERIFIED',bindings=dependencies,
        all_packed=False,source_scene_requires_external_assets=True,pre_render_texture_hash_freeze_missing=True,
        scope='Three existing external TGA resources resolve inside the original asset folder; hashes verified at fresh scene reopen and publication. No claim they were hash-frozen before rendering.'))
    for file in ('CPU_process_exit_v1.json','CPU_scene_readback_exit_v1.json'):
        a=read(NS+'/'+file);assert a['returncode']==0 and a['process_exited_and_reaped']
        try:assert abs(psutil.Process(a['pid']).create_time()-a['birth'])>.01
        except psutil.NoSuchProcess:pass
    assert not any((p.info['name'] or '').lower()=='blender.exe' for p in psutil.process_iter(['name']))
    review=save('agent_visual_review_v1.json',dict(status='ALL_TWELVE_STILLS_VIEWED',review_sheet_binding=bind(NS+'/all_twelve_frames_review_v1.png'),
        frames=[1,30,60],variants=['original','shuffled'],views=['body','face'],reviewer='assistant image inspection, not participant rating',
        observations=['All six body images show the complete avatar including head, hands and feet against the shared background.',
            'All six head closeups show the face; body/head orientation and facial shape vary across the fixed sampled frames.',
            'Hands enter and are cropped by the head-closeup edges in several samples; body views retain the full hands.',
            'No black frame, missing avatar or obvious magenta missing-texture appearance observed in these twelve images.',
            'Gray clay surfaces and fixed lighting are consistent across alternatives; head-pose-dependent shading differences remain.'],
        limits=['Three sampled times from one source/model/face anchor only. No continuous motion quality or temporal flicker assessment.',
            'No claim of accurate lip sync, subjective readability, naturalness, self-intersection freedom or coordination benefit.',
            'Labels reveal original versus shuffled in the review sheet; this is not a blind stimulus package.'],
        human_ratings=0,coherence_assessed=False,perceptibility_assessed=False))
    median_hours=5760*(cost['body']['median_seconds']+cost['face']['median_seconds'])/3600
    revised=save('revised_full_batch_cost_projection_v1.json',dict(status='MEASURED_SMALL_FIXED_SAMPLE_NOT_FULL_BATCH_CALIBRATION',
        total_images=11520,body_images=5760,face_images=5760,body_measurements=cost['body'],face_measurements=cost['face'],
        projected_render_hours_from_means=cost['projected_11520_frame_hours'],projected_render_hours_from_medians=median_hours,
        projected_raw_PNG_bytes=cost['projected_raw_PNG_bytes'],excluded_costs=['Startup','encoding','review','audio alignment','other sources and methods may differ','temporary files and backups'],
        sample_sources=1,sample_methods=1,sampled_times=[1,30,60],compositions=2,alternative_cameras_fixed=True,
        supersedes_old_body_half_pair_cost_assumption_for_this_sample=True,not_a_completion_time_guarantee=True,full_batch_started=False,
        measured_binding=bind(NS+'/measured_benchmark_and_frame_readback_v1.json'),old_projection_binding=bind(OLD+'/render_export_budget_v1.json')))
    next_task='One CPU-only actual correspondence audit for the remaining seven exposed source clips: verify frozen selected LMDB record bytes, cached audio/Mel/pose against original WAV/BVH at the predetermined frame100 start; export seven exact4s PCM segments. No search for alignment offsets, rendering, models,training,holdout or ratings.'
    text=f'''# C-010：共同镜头身体/脸部的12张真实渲染基准

**固定首源x0/E1的原配对与交换手势组合，完成1/30/60帧×两组合×身体/脸部的12张真实CPU渲染，逐张查看，重载保存场景复核；未开始48对整批。**

## 查看实际画面

[全部12张复核图](../../{NS}/all_twelve_frames_review_v1.png)包含预先固定的三个时刻，没有按图像或分数重新挑帧。每行依次为原配对身体、原配对脸部、交换手势身体、交换手势脸部；标签揭示答案，属于接线基准，不能给盲评参与者直接使用。

身体480×600、脸部480×480，直接使用上一轮覆盖全部96组合/5760帧的共同固定相机，不按试次跟踪或缩放。两人物均只去除原布局±0.85米静态平移；同一组三盏灯在世界中的位置、方向、能量和尺寸保持，身体/脸部镜头切换也不移动灯。原51通道显示传递、头手姿态与时间不变，无平滑、头部稳定或新动作生成。

## 实测与复核

Cycles CPU四线程，身体四采样、脸部八采样，固定噪声种子0、不随帧变化；AgX/Medium High Contrast、曝光0/gamma1。整次进程{process['elapsed_seconds']:.3f}秒，峰值RSS{process['peak_RSS_bytes']/2**20:.1f}MiB，已退出回收。

身体六张平均{cost['body']['mean_seconds']:.3f}秒、中位{cost['body']['median_seconds']:.3f}秒，最小/最大{cost['body']['minimum_seconds']:.3f}/{cost['body']['maximum_seconds']:.3f}秒；脸部六张平均{cost['face']['mean_seconds']:.3f}秒、中位{cost['face']['median_seconds']:.3f}秒，最小/最大{cost['face']['minimum_seconds']:.3f}/{cost['face']['maximum_seconds']:.3f}秒。计时包含每张渲染与PNG写入，不包含启动和外部复核。

实际皮肤顶点静态重定位误差最大{r['max_vertex_recenter_error_metres']:.9g}米、头手差{r['max_head_hand_error_metres']:.9g}米、51系数最大差{r['max_face_value_error']:.9g}；实际相机最小NDC边距{r['minimum_NDC_margin']:.6f}。保存后的场景重新在独立CPU进程打开，三帧/两边的姿态、系数、相同材质及灯光通过复核，发现三张图像依赖为外部TGA而非packed资源，均解析到原资产目录，已在重载和交付两次核对SHA并记录。保存场景需与原贴图目录一起保留；本轮启动前未单列这三张贴图的哈希，不能追溯声称贴图已在渲染前冻结。旧场景与捕获文件SHA保持。

## 目视结论的范围

12张全部查看：六张身体图均包含完整头、手、脚；六张近景脸部在画内，三个预定时刻的头部/表情和手势变化仍在。未见黑图、人物缺失或明显洋红缺贴图外观。灰色材质和共同灯光一致，头姿不同产生的明暗差保留。部分近景边界切到进入画面的手，身体镜头仍保留整手，没有遮掉手或改动作。

这仅是一源、一模型、一个表情锚点、三个时刻的静帧显示检查，不代表完整动画、闪烁、自交、人的可辨率、口型同步、自然性或协调性通过。没有主观评分或协调收益判断。

## 更新整批成本估计

原清单仍需96完整组合，每组合60帧×身体/脸部，共11520张图，最终48条4秒对比视频。用本轮单身体镜头的实际六张替代此前“旧双人时间的一半至全部”假设，按均值外推约{cost['projected_11520_frame_hours']:.2f}小时；按中位数约{median_hours:.2f}小时。两者都是小样本外推，尚不覆盖其他源/方法、启动、编码及复核，不是任务完成时长保证。

身体PNG均值{cost['body']['mean_PNG_bytes']:.0f}字节、脸部{cost['face']['mean_PNG_bytes']:.0f}字节，外推原PNG约{cost['projected_raw_PNG_bytes']/1e9:.2f}GB；未含视频、场景、临时文件或备份。整批尚未启动。[实测与所有原图绑定](../../{NS}/measured_benchmark_and_frame_readback_v1.json)。

## 下一项

仅CPU核验剩余七个已暴露源片的真实缓存波形/Mel/姿态与原WAV/BVH对应，并导出各四秒精确PCM。沿原先固定的第100帧起点，不搜索偏移，不渲染整批或产生新模型输出。首源的音频对应上轮已通过，不能据此替其余七源背书。

本轮模型调用0、参数更新0、评分0，无训练与论文正文编辑。E580/E583原`PILOT_NOT_PROMISING`不改判，配对协调性仍是未验证研究问题。
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    handoff=save('current_handoff_and_result_v1.json',dict(status='TWELVE_FIXED_SHARED_LAYOUT_BENCHMARK_AND_REVIEW_COMPLETE',
        rendered_images=12,frames=[1,30,60],sources=1,methods=1,compositions=2,
        plan_binding=bind(NS+'/render_plan_v1.json'),render_binding=bind(NS+'/render_receipt_v1.json'),
        process_binding=bind(NS+'/CPU_process_exit_v1.json'),scene_readback_binding=bind(NS+'/saved_scene_readback_v1.json'),
        scene_readback_process_binding=bind(NS+'/CPU_scene_readback_exit_v1.json'),scene_binding=bind(NS+'/shared_layout_benchmark_scene_v1.blend'),
        measured_binding=bind(NS+'/measured_benchmark_and_frame_readback_v1.json'),projection_binding=revised,review_binding=review,external_image_dependencies_binding=dependency_receipt,
        review_sheet_binding=bind(NS+'/all_twelve_frames_review_v1.png'),record_binding=bind(RECORD),
        new_model_calls=0,new_updates=0,ratings=0,coherence_assessed=False,human_perceptibility_assessed=False,
        full_batch_started=False,human_study_ready=False,remaining_audio_alignment_sources=7,training_ready=False,manuscript_edited=False,next_task=next_task))
    notice='> **2026-10-21 C-010共同布局12张实测完成**：固定首源两组合三时刻的身体/脸部已真实CPU渲染并逐张查看，共同相机/相对灯光和原姿态保持；单图约3秒，整批均值外推9.56小时/中位10.20小时仍非保证。未启动整批，下一仅CPU补其余七源音频对应。见[实图与记录]({link})。'
    old='- 当前唯一下一项为固定首源x0/E1两组合、1/30/60三帧，以共同镜头及统一相对灯光做身体/脸部共12张CPU基准渲染与目视；不启动48对整批、模型、训练或评分。'
    new='- [x] `P1` 固定首源两组合三帧/两视图共12张CPU实测、逐张目视及场景重载通过；整批耗时更新为约9.56小时均值外推，仍未整批渲染。[实图与记录](records/2026-10-21-c010-shared-layout-render-benchmark.md)。\n- 当前唯一下一项为CPU核验其余七个已暴露源片的缓存波形/Mel/姿态与原WAV/BVH在预定第100帧起点的真实对应，导出七份4秒PCM；不搜索对齐偏移，不渲染、调用模型、训练、读取holdout或评分。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n';line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        if name=='paper-workbench/tasks.md':
            assert raw.count(old.encode())==1;raw=raw.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        path.write_bytes(raw)
    for b in plan['input_bindings']+cost['frame_bindings']+dependencies:check(b)
    save('publication_v1.json',dict(handoff_binding=handoff,record_binding=bind(RECORD),source_binding=bind(SELF),original_inputs_unchanged=True))
    print(json.dumps(dict(status='PUBLISHED',projected_mean_hours=cost['projected_11520_frame_hours'],projected_median_hours=median_hours)))
if __name__=='__main__':main()
