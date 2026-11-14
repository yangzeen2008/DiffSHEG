# -*- coding: utf-8 -*-
"""Correct audio-preview labels from original render PNGs and publish exact correspondence evidence."""
from pathlib import Path
import hashlib,json,shutil,subprocess,time,wave
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_fixed_pair_audio_alignment_20261021'
PREVIEW='logs/c010_unified_preview_20261021'
RECORD='paper-workbench/records/2026-10-21-c010-fixed-pair-source-audio.md'
SELF='assets/finalize_c010_audio_preview_v1.py'
def read(path):return json.loads((ROOT/path).read_text('utf8'))
def bind(path):
    p=ROOT/path;h=hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return dict(path=path,bytes=p.stat().st_size,sha256=h.hexdigest())
def check(b):assert bind(b['path'])==b,b['path']
def save(name,obj):
    with (ROOT/NS/name).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
    return bind(NS+'/'+name)

def main():
    handoff=read(NS+'/current_handoff_and_result_v1.json');plan=read(NS+'/alignment_plan_v1.json')
    for b in plan['input_bindings']:check(b)
    alignment=read(handoff['alignment_binding']['path']);check(handoff['alignment_binding'])
    assert alignment['status']=='PASS_EXACT_CACHE_BVH_WAV_CORRESPONDENCE'
    record_frames=read(PREVIEW+'/video_encoding_and_decode_v1.json')['frames']
    assert len(record_frames)==60
    for b in record_frames:check(b)
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe');assert ffmpeg and ffprobe
    output=ROOT/NS/'paired_preview_with_source_audio_v2.mp4';assert not output.exists()
    # The first copy-mux preserves the old "Silent" footer as evidence. Rebuild only framing text
    # from the same original PNG pixels; no model call, Blender render, pose edit or timing change.
    audio=ROOT/handoff['PCM_binding']['path']
    cmd=[ffmpeg,'-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','960x680','-r','15','-i','pipe:0',
        '-i',str(audio),'-map','0:v:0','-map','1:a:0','-frames:v','60','-c:v','libx264','-threads','2','-crf','18',
        '-pix_fmt','yuv420p','-c:a','aac','-b:a','128k','-ar','16000','-ac','1','-t','4','-movflags','+faststart',str(output)]
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',21);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    begin=time.monotonic()
    with (ROOT/NS/'corrected_caption_encoding_stderr_v1.txt').open('xb') as log:
        child=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
        try:
            for i,b in enumerate(record_frames):
                assert time.monotonic()-begin<60
                frame=Image.new('RGB',(960,680),'#20252c')
                with Image.open(ROOT/b['path']) as image:
                    assert image.size==(960,600);frame.paste(image,(0,50))
                    assert frame.crop((0,50,960,650)).tobytes()==image.convert('RGB').tobytes(),'Original body-frame pixels unchanged'
                draw=ImageDraw.Draw(frame)
                draw.text((18,14),'Same face E1  |  original G1 (left) vs shuffled G2 (right)',font=font,fill='white')
                draw.text((18,655),'Source audio aligned. No smoothing. Diagnostic only; no lip-sync or coherence verdict.',font=small,fill='#e2b86d')
                if i==29:frame.save(ROOT/NS/'audio_preview_frame30_v1.png')
                child.stdin.write(frame.tobytes())
            child.stdin.close();code=child.wait(timeout=60);assert code==0
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    probe=json.loads(subprocess.run([ffprobe,'-v','error','-count_frames','-show_streams','-show_format','-of','json',str(output)],capture_output=True,check=True,timeout=30).stdout)
    video=next(s for s in probe['streams'] if s['codec_type']=='video');aud=next(s for s in probe['streams'] if s['codec_type']=='audio')
    assert len(probe['streams'])==2 and int(video['nb_read_frames'])==60 and video['r_frame_rate']=='15/1'
    assert float(aud['start_time'])==0 and float(aud['duration'])==4 and float(probe['format']['duration'])==4
    subprocess.run([ffmpeg,'-v','error','-i',str(output),'-f','null','-'],capture_output=True,check=True,timeout=30)
    decoded=subprocess.run([ffmpeg,'-v','error','-i',str(output),'-map','0:a:0','-f','f32le','-'],capture_output=True,check=True,timeout=30).stdout
    assert len(decoded)%4==0 and len(decoded)//4>=64000
    # Verify both caption versions encoded exactly the same audio packets, not merely duration.
    def audio_hash(path):
        return subprocess.run([ffmpeg,'-v','error','-i',str(path),'-map','0:a:0','-c','copy','-f','hash','-hash','sha256','-'],capture_output=True,check=True,timeout=30).stdout.decode().strip()
    old_audio_hash=audio_hash(ROOT/handoff['video_binding']['path']);new_audio_hash=audio_hash(output)
    assert old_audio_hash==new_audio_hash
    encoding=save('corrected_caption_media_v1.json',dict(status='PASS_ANNOTATED_AUDIO_PREVIEW_FULL_DECODE',probe=probe,
        original_render_frame_bindings=record_frames,original_body_frame_pixels_unchanged_before_encoding=True,
        video_reencoded_from_original_PNGs_for_footer_only=True,original_copy_mux_video_retained=True,
        no_new_Blender_frames=True,encoder_exit=code,full_decode_exit=0,native_AAC_decoded_samples=len(decoded)//4,
        native_AAC_padding_samples=len(decoded)//4-64000,source_PCM_samples=64000,AAC_is_lossy=True,
        audio_packet_hash_matches_initial_mux=True,audio_packet_sha256=new_audio_hash,
        output_binding=bind(NS+'/paired_preview_with_source_audio_v2.mp4')))
    for b in plan['input_bindings']:check(b)
    assert read('logs/e580_matched_recipe_pilot_retry1_20261020/CPU_score_result_v1.json')['status']=='PILOT_NOT_PROMISING'
    assert read('logs/e583_zero_expression_single_arm_20261021/CPU_score_result_v1.json')['status']=='PILOT_NOT_PROMISING'
    text='''# C-010：固定预览的真实缓存/BVH/WAV对应关系与有声版

**对齐核验已通过，已给上一轮固定单源、两个组合的4秒预览加入同一段原音频。本轮没有生成动作、重训或新增Blender渲染，不开展人评。**

## 可查看的结果

- [4秒有声对照预览](../../logs/c010_fixed_pair_audio_alignment_20261021/paired_preview_with_source_audio_v2.mp4)：左E1/G1，右E1/G2，两边共用同一音频；仅接线诊断，不是匿名盲评刺激。
- [原始PCM片段](../../logs/c010_fixed_pair_audio_alignment_20261021/source_segment_4s_v1.wav)：16000Hz、单声道、64000采样，字节完全来自原WAV，不做音量归一化、降噪、拉伸或重采样。
- [实际对应关系证据](../../logs/c010_fixed_pair_audio_alignment_20261021/alignment_result_v1.json)。

## 本次实际读取和核验

固定源`1_wayne_0_111_111`，原缓存记录966–969，四个输入窗口从原15fps第100、110、120、130帧开始。编号和起点先固定，没有搜索最佳时间偏移。四个pickle字节的SHA先与E580原导出回执逐一核对，再只反序列化这四个已公开开发源记录；LMDB只读并关闭，9GB数据库没有全量扫描或加载。

每个缓存波形包含36266个float32采样，与原WAV按原floor规则抽出的片段逐样本完全相等；四个缓存Mel也与实际推理generation bank完全相等。未重新跑HuBERT、Mel提取或任何模型，不能把原缓存特征复核称为独立神经特征重提取。

将原评分bank的64帧GT反归一化为47个轴角，按canonical141通道对照120fps原BVH的预定行800、808……1304。最大旋转差约0.000002801度，远低于事先固定的0.001度数值对应容差；四个实际缓存窗口也分别通过。这项容差只证明来源和时间对应，不是生成质量标准。GT只用于对齐检查，没有替换视频中的生成动作或表情。

实际提交拼接是窗口0前30帧加窗口1/2/3的20:30帧，严格覆盖原15fps第100:160帧。声音截取原WAV第106666:170666号采样，共64000个；视频仍是原60帧、15fps、4秒。floor产生的起点误差约−41.67微秒，即不足一个音频采样，已记录，没有另加人为偏移。

## 编码、标签与边界

先以视频流copy完成对齐复核，确认视频包字节保持；该版本保留作证据。它继承了旧画面的“Silent”字样，因此正式交付v2从同一批原始PNG重新编码，仅更新边框说明，逐帧主体像素保持，未重新渲染人物。v2与初始mux的AAC音频包哈希完全相同，60帧/15fps/容器与音轨4秒/音轨起点0，以及完整音视频解码均通过。

MP4使用有损AAC方便播放，不声称它与原PCM字节相同；原PCM文件另交付。AAC原生解码会有512采样（32ms）的尾部编码填充，而MP4音轨标记时长为4秒。这不属于额外模型动作或额外源语音，也没有被藏作对齐证据；严格采样级检查使用单独的64000采样WAV。

这证明预览加的是生成输入对应时段的声音，**未证明生成口型同步、语义适配、自然性或原配对更协调**。一个源片/单模型/一个表情锚点不能代表48对；仍保留较快动作、旧显示裁剪/眼部传递和身体重定向的局限。两次短筛原负结果不变。

实际数据核验子进程约0.66秒，内部峰值RSS约57.9MiB，原进程和LMDB已关闭。无GPU、模型前向、更新、论文正文修改或外部消息。

## 唯一下一步

仍只用这个固定源片和两个组合，补齐共同版式的动态脸部近景，并核验眼睛/嘴部变化能否辨认、时间和显示传递是否一致。保留当前原音频，不先扩48对、不训练或收集评分。是否能形成有识别力的协调性评价，还需后续证据。
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    handoff.update(status='FIXED_PAIR_AUDIO_PREVIEW_DELIVERED_WITH_SOURCE_CORRESPONDENCE',
        video_binding=bind(NS+'/paired_preview_with_source_audio_v2.mp4'),corrected_caption_encoding_binding=encoding,
        initial_copy_mux_retained_binding=bind(NS+'/paired_preview_with_source_audio_v1.mp4'),
        record_binding=bind(RECORD),source_correspondence_only_not_perceptual_sync=True,
        native_AAC_tail_padding_samples=len(decoded)//4-64000)
    save('current_handoff_and_result_v2.json',handoff)
    notice='> **2026-10-21 C-010固定预览原音频对齐通过**：四缓存窗口波形与原WAV逐采样完全一致，64帧姿态与原BVH最大差约0.0000028度；已交付原60帧的4秒有声版及字节精确PCM。仅证明同源同时间，不是口型/协调性收益；下一只补同例动态脸部近景。见[有声预览与证据]({link})。'
    old='- 当前唯一下一项为同一固定源片的CPU缓存窗口/BVH/WAV实际对齐核验，通过后才加入原4秒音频；无新模型输出、扩训、扩批渲染或人评队列。'
    new='- [x] `P1` 完成固定单源四缓存窗口/BVH/WAV实际对应核验及4秒有声预览；只证明来源与时间，不是生成口型或协调性收益。[有声版与证据](records/2026-10-21-c010-fixed-pair-source-audio.md)。\n- 当前唯一下一项为同一固定源片/两个组合的共同版式动态脸部近景与可辨性核验；保留现有时间、声音和显示传递，无新模型输出、训练、48对扩批或人评队列。'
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
    save('publication_v1.json',dict(source_binding=bind(SELF),record_binding=bind(RECORD),
        current_handoff_binding=bind(NS+'/current_handoff_and_result_v2.json')))
    print(json.dumps(dict(status=handoff['status'],video=handoff['video_binding'],record=RECORD),ensure_ascii=False))

if __name__=='__main__':main()
