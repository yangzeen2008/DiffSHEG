# -*- coding: utf-8 -*-
"""Encode and decode the actual60 CPU frames, bind evidence, publish operational record."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,time
from PIL import Image,ImageDraw,ImageFont,ImageStat
ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_unified_preview_20261021';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-21-c010-unified-body-face-preview.md'
def read(path):return json.loads((ROOT/path).read_text('utf8'))
def bind(path):
    p=ROOT/path;h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=path,bytes=p.stat().st_size,sha256=h.hexdigest())
def save(name,obj):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
    return bind(NS+'/'+name)
def main():
    for tag in ('bake_review','video'):
        r=read(NS+'/'+tag+'_process_exit_v1.json');assert r['returncode']==0 and r['stop_reason'] is None and r['process_exited_and_reaped']
        for b in r['frozen']:
            path=Path(b['path']);rel=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else None
            if rel:assert bind(rel)['sha256']==b['sha256']
    geom=read(NS+'/saved_geometry_readback_v1.json');assert geom['status']=='PASS_SAVED_RETARGET_DIRECTION_LENGTH_AND_HEAD_SOURCE'
    render=read(NS+'/video_render_receipt_v1.json');assert render['rendered_frames']==60 and render['fps']==15
    video=OUT/'silent_pair_diagnostic_v1.mp4'
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe');assert ffmpeg and ffprobe and not video.exists()
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',21)
    command=[ffmpeg,'-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','960x680','-r','15','-i','pipe:0',
        '-an','-frames:v','60','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(video)]
    frames=[];hashes=set();start=time.monotonic()
    with (OUT/'video_encoding_stderr_v1.txt').open('xb') as log:
        child=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
        try:
            for i in range(1,61):
                assert time.monotonic()-start<60
                path=OUT/'video_frames'/f'frame_{i:03}.png'
                with Image.open(path) as image:
                    assert image.size==(960,600) and max(ImageStat.Stat(image).var)>20
                    frame=Image.new('RGB',(960,680),'#20252c');frame.paste(image,(0,50))
                draw=ImageDraw.Draw(frame)
                draw.text((18,14),'Same face E1  |  original G1 (left) vs shuffled G2 (right)',font=font,fill='white')
                draw.text((18,653),'Silent wiring preview. No smoothing. Not a quality or coherence result.',font=font,fill='#e2b86d')
                child.stdin.write(frame.tobytes())
                binding=bind(path.relative_to(ROOT).as_posix());frames.append(binding);hashes.add(binding['sha256'])
            child.stdin.close();code=child.wait(timeout=60);assert code==0
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    assert len(hashes)==60,'All60 frames actually differ'
    result=subprocess.run([ffprobe,'-v','error','-count_frames','-show_streams','-show_format','-of','json',str(video)],capture_output=True,check=True,timeout=30)
    probe=json.loads(result.stdout);streams=probe['streams'];assert len(streams)==1 and streams[0]['codec_type']=='video'
    stream=streams[0];assert stream['r_frame_rate']=='15/1' and int(stream['nb_read_frames'])==60 and abs(float(probe['format']['duration'])-4)<.001
    subprocess.run([ffmpeg,'-v','error','-i',str(video),'-f','null','-'],check=True,capture_output=True,timeout=30)
    save('video_encoding_and_decode_v1.json',dict(status='PASS_EXACT60_FRAME_SILENT_VIDEO_DECODE',probe=probe,frames=frames,
        unique_frame_hashes=60,video_binding=bind(NS+'/silent_pair_diagnostic_v1.mp4'),encoder_exit=code,full_decode_exit=0,
        diagnostic_left_right_labels=True,participant_blind_stimulus=False))
    payload=read(NS+'/render_payload_v1.json')
    for b in payload['original_capture_bindings']+[payload['stats_binding'],payload['source_BVH_binding']]:assert bind(b['path'])==b
    ledger=read(NS+'/source_FK_and_display_ledger_check_v1.json')
    # Both original quality screens remain failed; no new metric is promoted to acceptance.
    for p in ('logs/e580_matched_recipe_pilot_retry1_20261020/CPU_score_result_v1.json','logs/e583_zero_expression_single_arm_20261021/CPU_score_result_v1.json'):
        assert read(p)['status']=='PILOT_NOT_PROMISING'
    next_task='One CPU-only exact source-window/BVH/waveform alignment check for this fixed pair; add the existing4-second audio only if the correspondence passes. No new model output, training, batch expansion or ratings.'
    record='''# C-010：第一组真实身体—脸部无声联合预览

**已实际打通同一人物的身体和脸部显示，交付60帧/15fps/4秒无声视频，不再只有骨架或系数曲线。固定x0、首个既有源片、E1锚点，比较原G1与另一种子G2。没有模型调用、参数更新或新动作生成。**

## 可直接查看

- [4秒无声诊断视频](../../logs/c010_unified_preview_20261021/silent_pair_diagnostic_v1.mp4)：左原配对，右交换手势；这是带答案标签的接线演示，不是匿名盲评刺激。
- [正面/斜面/脸部近景复核图](../../logs/c010_unified_preview_20261021/diagnostic_contact_sheet_v1.png)。已实际打开这些渲染图检查，能见手臂、手指、头颈及嘴部变化；两侧脸部数值相同，头颈跟随各自手势。
- [已保存的可编辑动画](../../logs/c010_unified_preview_20261021/paired_animation_v1.blend)。独立进程重载并检查全部60帧，而非只看内存中的场景。

## 接线与证据

Blender5.2.2实查80根角色骨骼，51/51实际脸部shape keys存在。源BVH骨架为T姿势，角色为A姿势；为43根目标身体骨骼建立显式的参考方向与前向轴校准。所有47个建模关节先在原源层级计算全局旋转，随后重定向；未建模的局部旋转取单位阵，根和下肢固定，没有从GT替换动作。

角色的脊柱/手指节数比源骨架少，部分源段旋转在目标全局方向中合成；没有精确复现原骨架的全部关节位置或长度。新进程已核验60帧的肢段方向、长度不变、下肢固定，以及头部确实来自各自手势的Neck/Neck1链。上述数值容差只检查接线，不能当作动作质量或协调性门槛。

动画重载后的头/手位置与保存前一致；脸部值最大误差约2.95e-8，两边锚点全帧相同。头部不再采用旧0.7缩放/22度限幅，直接跟随各自身体来源；没有平滑。使用原已核验51通道顺序，两边施加完全相同且记录在案的脸部显示变换。

此例原脸部3060个系数中302个小于0，没有大于1的项；显示裁剪和eyeWide乘0.25/封顶0.20均已逐帧记录，120个眼部值受到变换。原数组、指标和checkpoint不变。不能把人物显示当作未变换的系数评价。

## 当前观察与边界

有可见手势差异，仍有较快帧间变化。源FK手部最大单帧位移约0.292/0.310米，角色头/手最大单帧变化约0.257米，说明原保存轨迹也存在较大跳变；没有用平滑掩盖，也不据此把全部伪影归因于模型或渲染。未检测全部网格自交，未证明自然性或协调性。主体视频脸部较小，另提供512像素近景静帧；人评前还需评估表情的动态可辨性与固定构图。

单源、单模型、单锚点只证明能显示这组已保存动作，不能覆盖全部48对，不能判原配对更好。没有评分、显著性检验、参与者盲化或外部上传。E580/E583短筛失败保持，不能由渲染成功宣布联合FM或创新性成立。

本轮渲染使用Cycles CPU、4线程，单进程600秒/8GiB上限与STOP；烘焙和视频原进程已退出，源资产SHA保持。视频编码、60帧唯一性、15fps/4秒/无音轨及完整解码均通过。未开启GPU模型或训练，未改论文正文。

## 唯一下一步

对这个固定源片做一次CPU缓存窗口→原BVH→原WAV的实际对齐核验；对应关系通过后才给当前4秒片段加入已有声音。暂不扩展模型、训练或48对渲染，不开展人评。音频适配性、显示识别力和评价设计仍是未回答的问题。
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(record)
    report=dict(status='FIRST_EXISTING_OUTPUT_SILENT_UNIFIED_PREVIEW_COMPLETE',source='1_wayne_0_111_111',recipe='x0',
        face_seed=144123,gesture_seeds=[144123,244123],frames=60,fps=15,duration_seconds=4,
        rendered_diagnostic_pairs=1,participant_study_stimuli_created=0,ratings=0,human_study_ready=False,
        actual_shape_keys_verified=51,target_body_bones_driven=43,source_modeled_rotations=47,
        visual_review='Opened front1/front60, oblique30, both512px face closeups and assembled sheet; wiring visible. Not scientific quality acceptance.',
        record_binding=bind(RECORD),video_binding=bind(NS+'/silent_pair_diagnostic_v1.mp4'),
        contact_sheet_binding=bind(NS+'/diagnostic_contact_sheet_v1.png'),scene_binding=bind(NS+'/paired_animation_v1.blend'),
        payload_binding=bind(NS+'/render_payload_v1.json'),geometry_binding=bind(NS+'/saved_geometry_readback_v1.json'),
        saved_scene_readback_binding=bind(NS+'/saved_scene_readback_v1.json'),
        encoding_binding=bind(NS+'/video_encoding_and_decode_v1.json'),
        CPU_process_bindings=[bind(NS+'/'+tag+'_process_exit_v1.json') for tag in ('bake_review','video','geometry')],
        waveform_alignment_verified=False,next_task=next_task,new_model_calls=0,new_training_GPU_calls=0,new_updates=0,
        renderer='Cycles CPU',original_negative_screens_unchanged=True,manuscript_edited=False,training_ready=False)
    save('current_handoff_and_result_v1.json',report)
    notice='> **2026-10-21 C-010首个身体—脸部联合预览完成**：固定既有x0源片/两个组合，交付4秒无声视频、脸部近景与可编辑动画；51脸部/43目标身体骨骼实接，60帧重载/几何/解码核验通过。下一仅CPU核验同片音频对齐，不扩训或人评。见[视频与记录]({link})。'
    old='- 当前唯一下一项为固定一个既有源片和两个组合，实现并核验无声统一身体—脸部预览适配器；实查rig/重定向与可见运动，无新模型输出、训练或外部人评队列。'
    new='- [x] `P1` 实现固定单源两组合的真实人物身体—脸部无声预览，完成60帧重载、几何和视频解码核验；只证明该例接线，未做人评。[视频与记录](records/2026-10-21-c010-unified-body-face-preview.md)。\n- 当前唯一下一项为同一固定源片的CPU缓存窗口/BVH/WAV实际对齐核验，通过后才加入原4秒音频；无新模型输出、扩训、扩批渲染或人评队列。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        if name=='paper-workbench/tasks.md':
            assert raw.count(old.encode())==1
            raw=raw.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        path.write_bytes(raw)
    save('publication_v1.json',dict(source_binding=bind('assets/finalize_c010_unified_preview_v1.py'),
        record_binding=bind(RECORD),handoff_binding=bind(NS+'/current_handoff_and_result_v1.json')))
    print(json.dumps(dict(status=report['status'],video=report['video_binding'],next_task=next_task),ensure_ascii=False))
if __name__=='__main__':main()
