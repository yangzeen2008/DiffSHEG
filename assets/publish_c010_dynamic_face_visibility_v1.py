# -*- coding: utf-8 -*-
"""Compose existing body frames and actual fixed-camera closeups, retaining source AAC packets."""
from pathlib import Path
import hashlib,json,shutil,subprocess,time
from PIL import Image,ImageDraw,ImageFont,ImageStat

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_dynamic_face_visibility_retry1_20261021';OUT=ROOT/NS
PREVIEW='logs/c010_unified_preview_20261021'
AUDIO='logs/c010_fixed_pair_audio_alignment_20261021'
SELF='assets/publish_c010_dynamic_face_visibility_v1.py'
RECORD='paper-workbench/records/2026-10-21-c010-dynamic-face-closeups.md'
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    h=hashlib.sha256();path=ROOT/p
    with path.open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())
def check(b):
    path=Path(b['path'])
    if path.is_absolute() and not path.is_relative_to(ROOT):
        h=hashlib.sha256()
        with path.open('rb') as f:
            for c in iter(lambda:f.read(1<<20),b''):h.update(c)
        assert path.stat().st_size==b['bytes'] and h.hexdigest()==b['sha256']
    else:assert bind(b['path'])==b,b['path']
def save(name,obj):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
    return bind(NS+'/'+name)
def main():
    plan=read(NS+'/render_plan_v1.json');process=read(NS+'/CPU_process_exit_v1.json')
    assert process['returncode']==0 and process['stop_reason'] is None and process['process_exited_and_reaped']
    for b in plan['input_bindings']:check(b)
    result=read(NS+'/dynamic_face_render_receipt_v1.json');camera=read(NS+'/fixed_camera_plan_v1.json')
    assert result['rendered_face_frames']==120 and result['fixed_camera'] and result['face_anchor_identical_all_frames']
    assert result['minimum_face_height_pixels']>=180 and result['max_canonical_world_vertex_difference_m']<1e-5
    assert camera['camera_tracking'] is False and camera['pose_stabilization'] is False
    audio=read(AUDIO+'/current_handoff_and_result_v2.json');check(audio['video_binding']);check(audio['PCM_binding'])
    bodies=read(PREVIEW+'/video_encoding_and_decode_v1.json')['frames'];assert len(bodies)==60
    for b in bodies:check(b)
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe');assert ffmpeg and ffprobe
    output=OUT/'body_face_closeups_with_audio_v1.mp4';assert not output.exists()
    cmd=[ffmpeg,'-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1920x800','-r','15','-i','pipe:0',
        '-i',str(ROOT/audio['video_binding']['path']),'-map','0:v:0','-map','1:a:0','-frames:v','60',
        '-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-c:a','copy','-t','4','-movflags','+faststart',str(output)]
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',28);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',24)
    face_bindings=[];face_hashes={'original':set(),'shuffled':set()};start=time.monotonic()
    with (OUT/'layout_encoding_stderr_v1.txt').open('xb') as log:
        child=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
        try:
            for i,b in enumerate(bodies):
                assert time.monotonic()-start<120
                frame=Image.new('RGB',(1920,800),'#20252c');draw=ImageDraw.Draw(frame)
                with Image.open(ROOT/b['path']) as original:
                    assert original.size==(960,600)
                    left=original.crop((0,0,480,600));right=original.crop((480,0,960,600))
                    frame.paste(left,(0,80));frame.paste(right,(960,80))
                    assert frame.crop((0,80,480,680)).tobytes()==left.tobytes()
                    assert frame.crop((960,80,1440,680)).tobytes()==right.tobytes()
                for variant,x in (('original',480),('shuffled',1440)):
                    path=NS+f'/face_frames/{variant}_{i+1:03}.png'
                    with Image.open(ROOT/path) as face:
                        assert face.size==(480,480) and max(ImageStat.Stat(face).var)>20
                        frame.paste(face,(x,140))
                    binding=bind(path);face_bindings.append(binding);face_hashes[variant].add(binding['sha256'])
                draw.line((959,0,959,800),fill='#53616e',width=2)
                draw.text((20,12),'Original pairing: E1 + G1',font=font,fill='white')
                draw.text((980,12),'Shuffled gesture: E1 + G2',font=font,fill='white')
                for x in (20,980):draw.text((x,51),'Body (saved original frame)',font=small,fill='#cad3dc')
                for x in (500,1460):draw.text((x,51),'Face (fixed shared camera)',font=small,fill='#cad3dc')
                draw.text((20,708),'Same source audio | 60 frames / 15 fps | same face values | no smoothing',font=small,fill='white')
                draw.text((20,744),'Closeups share relative lighting and fixed framing. Head motion retained; no camera tracking.',font=small,fill='#cad3dc')
                draw.text((20,776),'Diagnostic only. Larger faces are not evidence of lip sync, naturalness or coordination benefit.',font=small,fill='#e2b86d')
                if i in (0,29,59):frame.save(OUT/f'layout_frame_{i+1:03}_v1.png')
                child.stdin.write(frame.tobytes())
            child.stdin.close();code=child.wait(timeout=60);assert code==0
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    assert all(len(h)>1 for h in face_hashes.values()),'Actually changing face sequences'
    probe=json.loads(subprocess.run([ffprobe,'-v','error','-count_frames','-show_streams','-show_format','-of','json',str(output)],capture_output=True,check=True,timeout=30).stdout)
    video=next(s for s in probe['streams'] if s['codec_type']=='video');sound=next(s for s in probe['streams'] if s['codec_type']=='audio')
    assert len(probe['streams'])==2 and int(video['nb_read_frames'])==60 and video['r_frame_rate']=='15/1'
    assert (video['width'],video['height'])==(1920,800) and float(probe['format']['duration'])==4
    assert float(sound['start_time'])==0 and float(sound['duration'])==4
    def packet_hash(path):return subprocess.run([ffmpeg,'-v','error','-i',str(path),'-map','0:a:0','-c','copy','-f','hash','-hash','sha256','-'],capture_output=True,check=True,timeout=30).stdout.decode().strip()
    assert packet_hash(output)==packet_hash(ROOT/audio['video_binding']['path']),'Previous aligned audio packets exact'
    subprocess.run([ffmpeg,'-v','error','-i',str(output),'-f','null','-'],capture_output=True,check=True,timeout=30)
    # Every rendered frame is included in four review sheets, not only a selected attractive frame.
    thumbfont=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
    sheets=[]
    for chunk in range(4):
        sheet=Image.new('RGB',(1600,576),'#20252c');draw=ImageDraw.Draw(sheet)
        for j in range(15):
            index=chunk*15+j+1;x=(j%5)*320;y=(j//5)*192
            draw.text((x+4,y+3),f'Frame {index:02} | original / shuffled',font=thumbfont,fill='white')
            for vi,v in enumerate(('original','shuffled')):
                with Image.open(OUT/f'face_frames/{v}_{index:03}.png') as image:sheet.paste(image.resize((160,160),Image.Resampling.LANCZOS),(x+vi*160,y+28))
        name=f'all_frames_review_sheet_{chunk+1}_v1.png';sheet.save(OUT/name);sheets.append(bind(NS+'/'+name))
    ratio=(480/camera['orthographic_scale'])/(960/3.4)
    encoding=save('layout_and_decode_receipt_v1.json',dict(status='PASS_BODY_FACE_LAYOUT_AND_AUDIO_DECODE',probe=probe,
        face_frame_bindings=face_bindings,original_body_frame_bindings=bodies,body_panel_pixels_unchanged_before_encoding=True,
        all_original_frames_included=True,face_frames_per_variant=60,distinct_face_image_hashes={k:len(v) for k,v in face_hashes.items()},
        source_AAC_packet_hash_unchanged=True,audio_packet_hash=packet_hash(output),
        whole_video_full_decode_passed=True,video_binding=bind(NS+'/body_face_closeups_with_audio_v1.mp4'),
        review_sheets=sheets,nominal_horizontal_pixels_per_metre_ratio_to_original=ratio,
        scale_ratio_is_not_human_visibility_assessment=True,source_PCM_binding=audio['PCM_binding'],
        known_AAC_native_padding_samples=512,participant_blind_stimulus=False,new_model_calls=0,new_updates=0))
    for b in plan['input_bindings']:check(b)
    for path in ('logs/e580_matched_recipe_pilot_retry1_20261020/CPU_score_result_v1.json','logs/e583_zero_expression_single_arm_20261021/CPU_score_result_v1.json'):
        assert read(path)['status']=='PILOT_NOT_PROMISING'
    record='''# C-010：固定双组合的动态脸部近景与身体共屏

**同一固定源片/两个组合已补齐动态脸部近景，交付4秒、60帧、15fps的身体+脸部共屏有声版。本轮没有新动作生成、模型调用、训练或人评，不扩48对。**

## 直接查看

- [身体与动态脸部近景有声预览](../../logs/c010_dynamic_face_visibility_retry1_20261021/body_face_closeups_with_audio_v1.mp4)：每边同时显示身体与对应脸部，原配对在左，交换手势在右；带答案标签，仅接线和显示诊断。
- [第30帧完整布局](../../logs/c010_dynamic_face_visibility_retry1_20261021/layout_frame_030_v1.png)。
- 四份全帧复核图覆盖原/交换两边全部120张脸部渲染，没有挑选表现好的时间片：[1–15](../../logs/c010_dynamic_face_visibility_retry1_20261021/all_frames_review_sheet_1_v1.png)、[16–30](../../logs/c010_dynamic_face_visibility_retry1_20261021/all_frames_review_sheet_2_v1.png)、[31–45](../../logs/c010_dynamic_face_visibility_retry1_20261021/all_frames_review_sheet_3_v1.png)、[46–60](../../logs/c010_dynamic_face_visibility_retry1_20261021/all_frames_review_sheet_4_v1.png)。

## 本轮实际改变的显示内容

身体画面逐帧复用上一轮已核验960×600原PNG，拆为左右480×600后不缩放地放入新布局；组合前主体像素逐字节相同。脸部480×480是真实重载动画后的新CPU渲染，不是把原小脸裁切放大。最终视频1920×800，原4秒音频AAC包保持，不重新提取声音或修改时长；已做60帧/15fps/4秒、音轨0起点和完整音视频解码检查。

脸部镜头根据两组合全部60帧的同一解剖区域确定共同边界和固定正交尺度，之后不追踪、不稳定头部、不选择帧。只移除两个人物原布局的固定左右平移，让两边相对灯光完全一致；逐帧测得的实际皮肤顶点只发生这一静态平移，头/手姿态保持。身体面板保留原来的场景与光照，不能把本轮近景检查当作全部盲评呈现条件已经一致。

51通道值在两边、全部60帧保持同一表情锚点；仍使用原0–1裁剪与eyeWide乘0.25/封顶0.20，头部不设限幅、不平滑。实际姿态/形态、时间及原文件SHA均保持。嘴部/眼周实际形态键具有时变值，相关头部表面形变也测得非零；这是渲染几何与数据接线事实，不是人的可辨率或协调性分数。

## 首次取景错误及修正

初版把任何非零形态键位移都算作脸部支持，其中包含身体顶点的微小数值扰动，导致近景意外变成全身图。目视首张时发现后主动STOP，原失败过程与图像保留；没有把该次取景或180像素阈值验收当作通过。

修复版按实际Head及脸部后代骨骼的合计蒙皮权重至少50%定义头部区域，排除Neck/身体，并在渲染前检查区域高度不会覆盖全身。两组合的全部帧统一取景并逐帧核验投影不出画。180像素只是头部区域的工程取景下限，包含头部/头发，不能替代眼睛/嘴部的感知识别实验。名义水平投影密度约为原主体视频的2.75倍；实际测量见[渲染回执](../../logs/c010_dynamic_face_visibility_retry1_20261021/dynamic_face_render_receipt_v1.json)。

## 结论与剩余问题

本轮完成动态大脸和身体同屏，保留对应头颈运动与原音频。仍只有一源、一模型、一个表情锚点；没有盲化或收集评分，不能宣布原配对更协调、口型已同步、动作自然性通过或创新成立。原E580/E583短筛失败不变。镜头不出画不等于无手部遮挡；未自动检测遮挡、自交或人的识别力。

渲染使用Cycles CPU、4线程、900秒/4GiB上限与STOP；原失败过程及成功过程分别保留，进程已退出。没有GPU模型或训练、论文正文修改、招募或上传。

下一项只做CPU：把这一版式和原48对平衡清单接起来，核对跨源/跨模型的共同取景边界、左右分配与素材规模预算；不重复既有配对清单，不先渲染48对或启动人评。只有共享呈现条件和原统计单位边界明确后，才准备更大范围材料。
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(record)
    next_task='One CPU-only integration of the existing48-pair counterbalanced manifest with this body/face layout: audit shared framing across sources/models and exact render/export budget; no48-pair render, models,training or ratings.'
    handoff=dict(status='FIXED_PAIR_DYNAMIC_FACE_AND_BODY_AUDIO_LAYOUT_COMPLETE',video_binding=bind(NS+'/body_face_closeups_with_audio_v1.mp4'),
        record_binding=bind(RECORD),render_binding=bind(NS+'/dynamic_face_render_receipt_v1.json'),camera_binding=bind(NS+'/fixed_camera_plan_v1.json'),
        media_binding=encoding,CPU_process_binding=bind(NS+'/CPU_process_exit_v1.json'),source_audio_handoff_binding=bind(AUDIO+'/current_handoff_and_result_v2.json'),
        stopped_attempt_binding=bind('logs/c010_dynamic_face_visibility_20261021/CPU_process_exit_v1.json'),
        frames=60,fps=15,duration_seconds=4,rendered_face_frames=120,source_pairs=1,new_model_calls=0,new_updates=0,
        human_study_ready=False,human_perceptibility_measured=False,coherence_assessed=False,ratings=0,
        original_negative_screens_unchanged=True,training_ready=False,manuscript_edited=False,next_task=next_task)
    save('current_handoff_and_result_v1.json',handoff)
    notice='> **2026-10-21 C-010动态脸部近景完成**：同一固定双组合补齐120张真实脸部帧，与原身体60帧及原音频共屏；固定共同镜头/相对灯光，保留头动，不改形态和时间。只验证显示接线，未测人的识别力或协调性；下一CPU接回48对清单并核对共同取景/预算。见[新版预览]({link})。'
    old='- 当前唯一下一项为同一固定源片/两个组合的共同版式动态脸部近景与可辨性核验；保留现有时间、声音和显示传递，无新模型输出、训练、48对扩批或人评队列。'
    new='- [x] `P1` 固定单源两组合已补动态脸部近景并与原身体/声音共屏，逐帧核验固定镜头、同锚点与原姿态；没有人的识别率或协调性结论。[预览与记录](records/2026-10-21-c010-dynamic-face-closeups.md)。\n- 当前唯一下一项为CPU把既有48对清单接入当前版式，审计跨源/跨模型共同取景、左右分配及明确素材预算；不重复原配对清单，不先渲染48对、训练或人评。'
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
    save('publication_v1.json',dict(source_binding=bind(SELF),handoff_binding=bind(NS+'/current_handoff_and_result_v1.json'),record_binding=bind(RECORD)))
    print(json.dumps(dict(status=handoff['status'],video=handoff['video_binding'],nominal_linear_scale=ratio),ensure_ascii=False))
if __name__=='__main__':main()
