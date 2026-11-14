"""Bounded CPU export of existing twelve E9 videos for author/developer feedback."""
from pathlib import Path
import hashlib,json,random,shutil,subprocess,time,wave,zipfile
import psutil
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_coordination_developer_20261022'
SOURCE=ROOT/'logs/c010_E9_six_source_material_delivery_20261021/six_source_manifest_and_readback_v1.json'
PROTOCOL=ROOT/'logs/c010_coordination_pretest_protocol_retry1_20261021/protocol_v1.json'
HTML=ROOT/'assets/c010_coordination_developer_index_v1.html'

def binding(p):
    raw=p.read_bytes()
    return dict(path=p.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def check(b):
    assert binding(ROOT/b['path'])==b,b['path']

def save(path,data):
    with path.open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)

def main():
    began=time.monotonic();assert not OUT.exists()
    assert binding(SOURCE)['sha256']=='6d91283faf5ae150ead64f26a32dba86b5ae9b54f5028f86ae2178905fed5a73'
    assert binding(PROTOCOL)['sha256']=='ce614d5103213f7a30740818e3f7a6b141ebe677262391b9c7b10681d94e301f'
    source=json.loads(SOURCE.read_text('utf8'));trials=source['trials'];assert len(trials)==12
    inputs=[binding(SOURCE),binding(PROTOCOL),binding(HTML),binding(Path(__file__)),binding(ROOT/'assets/score_c010_coordination_developer_v1.py')]+source['protected_bindings']
    for t in trials:
        assert t['all60_master_RGB_and_original_PCM_bitwise_equal']
        for key in ['master','master_receipt','render_plan','source_PCM_binding']:inputs.append(t[key])
    inputs=list({b['path']:b for b in inputs}.values())
    for b in inputs:check(b)
    assert {t['original_side'] for t in trials}=={'A','B'}
    order=list(trials);rng=random.Random(20261022)
    for _ in range(10000):
        rng.shuffle(order)
        if all(a['source_index']!=b['source_index'] for a,b in zip(order,order[1:])):break
    else:raise AssertionError('No schedule')
    private=[]
    for t in order:
        opaque=hashlib.sha256(('C010_DEVELOPER_V1|'+t['trial_id']).encode()).hexdigest()[:20]
        private.append(dict(trial_id=opaque,source_index=t['source_index'],speaker=t['speaker'],anchor=t['anchor'],original_side=t['original_side'],source_trial_id=t['trial_id'],master=t['master'],PCM=t['source_PCM_binding']))
    OUT.mkdir();public=OUT/'public';public.mkdir();(public/'media').mkdir()
    plan=dict(status='FROZEN_BEFORE_EXPORT',package_id='c010-coordination-developer-v1',mode='developer_feedback',input_bindings=inputs,private_trials=private,
        new_protocol_scope='12 existing E9 pairs / 6 exposed source clips / 4 speakers; excludes independent-participant 48-trial protocol',
        scoring='Technical flags before private join; A/B -> original +1 or swapped -1, tie 0, cannot_judge missing; mean two anchors per source only when both valid and judgeable, then mean sources within speaker and equally across four speakers only with full coverage. Always report choice, tie, cannot_judge and missing denominators. No accuracy, p-value, efficacy threshold or quality admission.',
        user_feedback={'date':'2026-10-22','text':'现在已经不快了，正常','scope':'User-reported current speed normal; no claim of all browser interaction acceptance or objective absence of jitter.'},
        seconds=600,RSS_limit_bytes=1610612736,threads=2,STOP_file='STOP.json',preserved_pixels='all RGB rows y=80:700 inclusive start/exclusive end from each existing lossless frame; no resampling',new_render_calls=0,new_model_calls=0,new_updates=0)
    save(OUT/'execution_plan_v1.json',plan)
    ff=shutil.which('ffmpeg');fp=shutil.which('ffprobe');assert ff and fp
    processes=[];peak=0;rows=[];preview=Image.new('RGB',(1920,1600),'#20252c')
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',30)
    def monitor():
        nonlocal peak
        rss=psutil.Process().memory_info().rss
        for p in psutil.Process().children(recursive=True):
            try:rss+=p.memory_info().rss
            except psutil.NoSuchProcess:pass
        peak=max(peak,rss)
        assert time.monotonic()-began<600 and rss<1610612736 and not (OUT/'STOP.json').exists(),'CPU bound or STOP'
    def run(cmd):
        monitor();p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE);birth=psutil.Process(p.pid).create_time()
        try:stdout,stderr=p.communicate(timeout=min(45,max(1,600-(time.monotonic()-began))))
        finally:
            if p.poll() is None:p.kill();p.wait(timeout=10)
            processes.append(dict(pid=p.pid,birth=birth,returncode=p.returncode,reaped=True))
        assert p.returncode==0,stderr[-2000:];return stdout
    for ti,t in enumerate(private):
        target=public/'media'/(t['trial_id']+'.mp4');master=ROOT/t['master']['path'];pcm=ROOT/t['PCM']['path']
        with wave.open(str(pcm),'rb') as wav:assert (wav.getnframes(),wav.getframerate(),wav.getnchannels(),wav.getsampwidth())==(64000,16000,1,2);ref=wav.readframes(64000)
        assert run([ff,'-v','error','-threads','2','-i',str(master),'-map','0:a:0','-f','s16le','-'])==ref
        hashes=[];active=[]
        with (OUT/(t['trial_id']+'_decode.txt')).open('xb') as dl,(OUT/(t['trial_id']+'_encode.txt')).open('xb') as el:
            decoder=subprocess.Popen([ff,'-v','error','-hwaccel','none','-threads','2','-i',str(master),'-map','0:v:0','-vsync','0','-frames:v','60','-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE,stderr=dl)
            active.append((decoder,psutil.Process(decoder.pid).create_time()))
            encoder=subprocess.Popen([ff,'-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1920x800','-r','15','-i','pipe:0','-i',str(pcm),'-map','0:v:0','-map','1:a:0','-frames:v','60','-threads','2','-c:v','libx264','-crf','12','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k','-t','4','-map_metadata','-1','-movflags','+faststart',str(target)],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=el)
            active.append((encoder,psutil.Process(encoder.pid).create_time()))
            try:
                for frame in range(60):
                    monitor();raw=decoder.stdout.read(1920*800*3);assert len(raw)==1920*800*3
                    image=Image.frombytes('RGB',(1920,800),raw);preserved=image.crop((0,80,1920,700)).tobytes();draw=ImageDraw.Draw(image)
                    draw.rectangle((0,0,1919,79),fill='#20252c');draw.rectangle((0,700,1919,799),fill='#20252c')
                    draw.text((20,14),'A',font=font,fill='white');draw.text((980,14),'B',font=font,fill='white')
                    assert image.crop((0,80,1920,700)).tobytes()==preserved
                    hashes.append(hashlib.sha256(preserved).hexdigest());encoder.stdin.write(image.tobytes())
                assert decoder.stdout.read(1)==b'';decoder.stdout.close();encoder.stdin.close();assert decoder.wait(timeout=15)==0;assert encoder.wait(timeout=30)==0
            finally:
                for p,birth in active:
                    if p.poll() is None:p.kill();p.wait(timeout=10)
                    processes.append(dict(pid=p.pid,birth=birth,returncode=p.returncode,reaped=True))
        probe=json.loads(run([fp,'-v','error','-count_frames','-show_streams','-show_format','-of','json',str(target)]));v=next(s for s in probe['streams'] if s['codec_type']=='video');a=next(s for s in probe['streams'] if s['codec_type']=='audio')
        assert len(probe['streams'])==2 and (v['width'],v['height'],int(v['nb_read_frames']),v['r_frame_rate'])==(1920,800,60,'15/1')
        assert float(probe['format']['duration'])==float(a['duration'])==4 and float(v['start_time'])==float(a['start_time'])==0
        run([ff,'-v','error','-threads','2','-i',str(target),'-f','null','-'])
        audio=run([ff,'-v','error','-threads','2','-i',str(target),'-map','0:a:0','-f','s16le','-']);assert len(audio)==64512*2
        still=run([ff,'-v','error','-threads','2','-i',str(target),'-vf','select=eq(n\,29)','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','-']);assert len(still)==1920*800*3
        im=Image.frombytes('RGB',(1920,800),still);im.save(OUT/(t['trial_id']+'_frame30.png'));preview.paste(im.resize((640,267)),((ti%3)*640,(ti//3)*400+50));ImageDraw.Draw(preview).text(((ti%3)*640+8,(ti//3)*400+10),str(ti+1),font=font,fill='white')
        rows.append(dict(trial_id=t['trial_id'],video_binding=binding(target),preserved_region_hashes=hashes,all60_preserved_before_lossy_encode=True,original_PCM_exact=True,AAC_decoded_sha256=hashlib.sha256(audio).hexdigest(),AAC_samples=64512,full_decode_passed=True,probe=probe))
        print(json.dumps(dict(completed=ti+1,total=12,seconds=round(time.monotonic()-began,2))),flush=True)
    for si in range(6):
        ids={t['trial_id'] for t in private if t['source_index']==si};assert len({r['AAC_decoded_sha256'] for r in rows if r['trial_id'] in ids})==1
    preview.save(OUT/'all12_frame30_sheet_v1.png')
    manifest=dict(package_id=plan['package_id'],version=1,mode='developer_feedback',protocol_sha256=binding(OUT/'execution_plan_v1.json')['sha256'],trials=[dict(trial_id=r['trial_id'],video='media/'+r['trial_id']+'.mp4',sha256=r['video_binding']['sha256'],duration_seconds=4) for r in rows])
    save(public/'trials.json',manifest)
    with (public/'index.html').open('x',encoding='utf8') as f:f.write(HTML.read_text('utf8').replace('__PUBLIC_MANIFEST__',json.dumps(manifest,ensure_ascii=False).replace('<','\\u003c')))
    save(public/'empty-responses.json',dict(package_id=manifest['package_id'],version=1,mode='developer_feedback',session_id='EMPTY_TEMPLATE',protocol_sha256=manifest['protocol_sha256'],responses=[],technical_observations=[]))
    with (public/'打开说明.txt').open('x',encoding='utf8') as f:f.write('完整解压后，用桌面浏览器打开index.html，保留media目录。建议横屏全宽观看并开启声音。完成后下载coordination-developer-responses.json。只下载空答卷也可以，未答题不会自动生成选择。此包用于开发反馈，不是独立参与者正式预试。')
    with zipfile.ZipFile(OUT/'coordination_developer_v1.zip','x',compression=zipfile.ZIP_STORED) as z:
        for p in sorted(public.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(public).as_posix())
    for b in inputs:check(b)
    save(OUT/'media_result_v1.json',dict(status='TWELVE_EXISTING_PAIRS_EXPORTED_CPU',input_bindings=inputs,rows=rows,manifest_binding=binding(public/'trials.json'),archive_binding=binding(OUT/'coordination_developer_v1.zip'),elapsed_seconds=time.monotonic()-began,peak_parent_children_RSS_bytes=peak,processes=processes,owned_processes_reaped=all(p['reaped'] and p['returncode']==0 for p in processes),browser_runtime_tested=False,human_responses=0,independent_participant_study_ready=False,new_render_calls=0,new_model_calls=0,new_updates=0))

if __name__=='__main__':main()
