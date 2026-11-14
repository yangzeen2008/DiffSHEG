# -*- coding: utf-8 -*-
"""Actual selected-cache/BVH/WAV correspondence, then copy video and mux original audio."""
from pathlib import Path
import ast,hashlib,json,math,os,subprocess,sys,time,wave

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_fixed_pair_audio_alignment_20261021'
PREVIEW='logs/c010_unified_preview_20261021'
OLD='logs/c010_existing_pairing_readiness_retry1_20261021'
BANKS='logs/e580_matched_pilot_bank_and_driver_20261020'
CACHE='data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train'
SELF='assets/align_c010_fixed_pair_audio_v1.py'
CLIP='1_wayne_0_111_111'
START=time.monotonic()

def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def read(path):return json.loads((ROOT/path).read_text('utf8'))
def bind(path):
    h=hashlib.sha256();p=ROOT/path
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            require(time.monotonic()-START<120,'CPU120-second cap');h.update(b)
    return dict(path=path,bytes=p.stat().st_size,sha256=h.hexdigest())
def check(binding):require(bind(binding['path'])==binding,'Frozen input '+binding['path'])
def save(name,obj):
    with (ROOT/NS/name).open('x',encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,sort_keys=True,allow_nan=False);f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)
def identity(path):
    s=Path(path).stat()
    return dict(device=s.st_dev,inode=s.st_ino,size=s.st_size,ctime_ns=s.st_ctime_ns,mtime_ns=s.st_mtime_ns)
def literal(path,name):
    return next(ast.literal_eval(n.value) for n in ast.parse((ROOT/path).read_text('utf8')).body
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))

def worker():
    token=read(NS+'/run_token_v1.json');check(token['plan_binding']);p=read(token['plan_binding']['path'])
    require(sys.flags.isolated==sys.flags.no_site==1 and os.getppid()==token['parent_pid'] and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Original isolated CPU worker')
    for b in p['input_bindings']:check(b)
    allowed_npz={(ROOT/p[k]['path']).resolve() for k in ('generation_binding','scoring_binding')}
    def audit(event,args):
        require(event not in ('subprocess.Popen','socket.__new__'),'No worker children/network')
        if event=='import':require(args[0].split('.')[0] not in ('models','trainers','torch','bpy','transformers','librosa'),'No model/feature extraction imports')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve()
            require(path.suffix.lower() not in ('.pt','.pth','.tar','.bin','.npy'),'No checkpoints or other raw arrays')
            if path.suffix.lower()=='.npz':require(path in allowed_npz,'Only original selected banks')
            if isinstance(args[1],str) and any(k in args[1] for k in 'wax+'):
                require(path.parent==(ROOT/NS).resolve(),'Own metadata/audio output only')
    sys.addaudithook(audit);sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil,lmdb,pickle
    from scipy.spatial.transform import Rotation
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        require(time.monotonic_ns()<token['deadline_ns'] and not (ROOT/NS/'STOP.json').exists(),'STOP/deadline')
        require(peak<1<<30,'CPU RSS below1GiB')
    budget()
    with np.load(ROOT/p['scoring_binding']['path'],allow_pickle=False) as z:
        stats={k:z[k].astype(float) for k in ('aa_mean','aa_std')};gt=z['gt_normalized'][0].copy()
    with np.load(ROOT/p['generation_binding']['path'],allow_pickle=False) as z:
        bank_indices=z['indices'][0].copy();bank_mel=z['aud_feat'][0].copy()
    require(np.array_equal(bank_indices,p['record_indices']) and gt.shape==(64,192),'Actual source bank order')
    channels=np.asarray(literal('datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_CHANNELS'))
    # Fixed from frozen selection before reading data. No lag search or best alignment selection.
    start=p['start_pose_frame'];source_frame_indices=None;selected={};in_motion=False;source_fps=None;motion_count=0;declared_frames=None
    with (ROOT/p['bvh_binding']['path']).open(encoding='utf8') as f:
        for line in f:
            budget()
            s=line.strip()
            if s=='MOTION':in_motion=True;continue
            if not in_motion:continue
            if s.startswith('Frames:'):declared_frames=int(s.split(':')[1]);continue
            if s.lower().startswith('frame time:'):
                source_fps=1/float(s.split(':')[1]);nearest=round(source_fps)
                if abs(source_fps-nearest)/nearest<.001:source_fps=float(nearest)
                source_frame_indices=np.rint(np.arange(start,start+64)/15*source_fps).astype(int)
                wanted=set(source_frame_indices.tolist());continue
            if not s:continue
            if motion_count in wanted:
                v=np.fromstring(s,sep=' ');require(v.shape==(228,),'Original full BVH channels');selected[motion_count]=v[channels]
            motion_count+=1
            if len(selected)==64:break
    require(source_fps==120 and len(selected)==64,'All fixed120fps source rows')
    euler=np.stack([selected[int(i)] for i in source_frame_indices])
    source_rot=Rotation.from_euler('XYZ',euler.reshape(-1,3),degrees=True)
    physical=(gt[:,:141].astype(float)*np.maximum(stats['aa_std'],.01)+stats['aa_mean']).reshape(-1,3)
    gt_error=(source_rot.inv()*Rotation.from_rotvec(physical)).magnitude()
    require(float(gt_error.max())<p['numeric_pose_tolerance_radians'],'Fixed start matches physical cached GT')
    with wave.open(str(ROOT/p['wav_binding']['path']),'rb') as f:
        require((f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes())==(1,2,16000,1008000),'Actual raw PCM header')
        pcm=f.readframes(f.getnframes())
    raw_float=np.frombuffer(pcm,dtype='<i2').astype(np.float32)/32768
    rows=[];pieces=[];db=ROOT/p['lmdb_directory'];before=identity(db/'data.mdb')
    require(before==p['original_LMDB_identity'],'Same original cache file identity; no full database hash claim')
    env=lmdb.open(str(db),readonly=True,lock=False,readahead=False,max_readers=32)
    try:
        with env.begin(write=False) as txn:
            for j,index in enumerate(p['record_indices']):
                budget();payload=txn.get(f'{index:05}'.encode('ascii'));old=p['record_receipts'][j]
                require(payload is not None and len(payload)==old['original_pickle_bytes'] and hashlib.sha256(payload).hexdigest()==old['original_pickle_sha256'],'Actual original record bytes before unpickle')
                values=pickle.loads(payload);require(isinstance(values,(tuple,list)) and len(values)==9,'Original nine-field schema')
                audio=np.asarray(values[2]);aa=np.asarray(values[1],dtype=np.float32).reshape(34,141);face=np.asarray(values[4],dtype=np.float32).reshape(34,51)
                mel=np.asarray(values[3],dtype=np.float32)
                frame_start=start+j*10;sample_start=frame_start*16000//15;sample_length=34*16000//15
                reference=raw_float[sample_start:sample_start+sample_length]
                require(audio.shape==reference.shape and np.isfinite(audio).all() and np.array_equal(audio,reference),'All actual cached waveform samples equal raw WAV')
                require(np.array_equal(mel,bank_mel[j]),'Actual cached Mel equals original inference bank')
                joined=np.concatenate((aa,face),axis=-1);pieces.append(joined)
                require(np.array_equal(joined,gt[j*10:j*10+34]),'Actual original34-frame GT exactly equals scoring bank')
                angles=(Rotation.from_euler('XYZ',euler[j*10:j*10+34].reshape(-1,3),degrees=True).inv()*
                    Rotation.from_rotvec((aa.astype(float)*np.maximum(stats['aa_std'],.01)+stats['aa_mean']).reshape(-1,3))).magnitude()
                require(float(angles.max())<p['numeric_pose_tolerance_radians'],'Each original window matches independently sampled BVH')
                rows.append(dict(index=index,source_pose_frames=[frame_start,frame_start+34],wav_start_sample=sample_start,
                    wav_samples=sample_length,cached_waveform_dtype=str(audio.dtype),audio_max_absolute_difference=float(np.abs(audio-reference).max()),
                    waveform_float32_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),original_pickle_sha256=old['original_pickle_sha256'],
                    mel_exact_original_bank=True,pose_error_max_radians=float(angles.max())))
    finally:env.close()
    require(identity(db/'data.mdb')==before,'Original LMDB unchanged after closure')
    reconstructed=np.concatenate([v[:10] for v in pieces[:3]]+[pieces[3]],axis=0)
    require(np.array_equal(reconstructed,gt),'Exact64-frame target chain; no replacement of generated output')
    # Rendering committed0:30 + window1/2/3[20:30] maps contiguously to source100:160.
    committed_frames=list(range(start,start+30))
    for j in (1,2,3):committed_frames+=list(range(start+j*10+20,start+j*10+30))
    require(committed_frames==list(range(start,start+60)),'All60 committed frames contiguous in source time')
    sample_start=start*16000//15;sample_count=60*16000//15;cut=pcm[sample_start*2:(sample_start+sample_count)*2]
    require(len(cut)==128000,'Exactly64000 original PCM samples')
    with (ROOT/NS/'source_segment_4s_v1.wav').open('xb') as stream:
        with wave.open(stream,'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes(cut)
    with wave.open(str(ROOT/NS/'source_segment_4s_v1.wav'),'rb') as f:require(f.getnframes()==64000 and f.readframes(64000)==cut,'Exact original PCM readback')
    for b in p['input_bindings']:check(b)
    budget()
    save('alignment_result_v1.json',dict(status='PASS_EXACT_CACHE_BVH_WAV_CORRESPONDENCE',clip=CLIP,record_indices=p['record_indices'],
        original_cache_records_read=4,record_checks=rows,pose_frames_checked=64,committed_source_frames=[start,start+60],
        original_BVH_frame_indices=source_frame_indices.tolist(),source_fps=source_fps,declared_source_frames=declared_frames,
        pose_max_error_radians=float(gt_error.max()),pose_max_error_degrees=float(np.rad2deg(gt_error.max())),
        numeric_pose_tolerance_radians=p['numeric_pose_tolerance_radians'],tolerance_role='Numerical source identity only, never a quality gate',
        wav_start_sample=sample_start,wav_end_sample_exclusive=sample_start+sample_count,wav_sample_count=sample_count,
        ideal_pose_start_seconds=start/15,actual_PCM_start_seconds=sample_start/16000,
        audio_floor_offset_seconds=sample_start/16000-start/15,duration_seconds=4,
        PCM_byte_exact=True,audio_time_shift_stretch_smoothing=False,generated_motion_replaced=False,
        waveform_RMS=float(np.sqrt(np.mean(raw_float[sample_start:sample_start+sample_count].astype(float)**2))),
        waveform_peak=float(np.abs(raw_float[sample_start:sample_start+sample_count]).max()),
        segment_binding=bind(NS+'/source_segment_4s_v1.wav'),LMDB_environment_closed=True,
        full_database_SHA_not_claimed=True,source_audio_cached_Mel_match=True,neural_features_reextracted=False,
        motion_audio_source_correspondence_verified=True,perceptual_lip_sync_verified=False,coherence_assessed=False,
        used_GT_for_source_correspondence_only=True,CPU_peak_RSS_bytes=peak,new_model_calls=0,new_updates=0))

def prepare():
    require(not (ROOT/NS).exists(),'One new fixed-source namespace')
    handoff=read(PREVIEW+'/current_handoff_and_result_v1.json')
    require((handoff['recipe'],handoff['source'],handoff['frames'],handoff['fps'])==('x0',CLIP,60,15),'Original fixed preview only')
    for k in ('video_binding','payload_binding'):check(handoff[k])
    previous=read(OLD+'/CPU_plan_v1.json');descriptor=previous['sources'][0]
    require(descriptor['clip']==CLIP and descriptor['window_indices']==[966,967,968,969],'Fixed exposed monitor source')
    export=read(BANKS+'/selected_bank_export_manifest_v1.json')
    rows=[r for r in export['source_records'] if r['clip']==CLIP and r['role']=='development_monitor']
    require([r['index'] for r in rows]==descriptor['window_indices'],'Four original record identities')
    config=read('logs/e579_matched_recipe_pilot_protocol_20261020/pilot_x0_definition_v1.json')['configuration']
    require(config['audio_norm'] is False and config['pose_fps']==15 and config['stride']==10 and config['multi_length_training']==[1.0],'Original waveform semantics')
    row=previous['audio_inventory'][0];bvh=row['assets']['motion_path']['path'].removeprefix('./');wav=Path(bvh).with_suffix('.wav').as_posix()
    source_paths=[SELF,PREVIEW+'/current_handoff_and_result_v1.json',OLD+'/CPU_plan_v1.json',
        BANKS+'/selected_bank_export_manifest_v1.json','logs/e579_matched_recipe_pilot_protocol_20261020/pilot_x0_definition_v1.json',
        CACHE+'/temporal_alignment_manifest.json',CACHE+'/bvh_rot_cache_len34_stride10/motion_manifest.json',
        'preprocess_beat.py','datasets/beat.py','datasets/beat_bvh_layout.py','utils/audio_conditioning.py']
    inputs=[bind(s) for s in source_paths]+[handoff['video_binding'],handoff['payload_binding'],export['bank_bindings']['monitor_generation'],export['bank_bindings']['monitor_scoring'],bind(bvh),bind(wav)]
    for b in inputs:check(b)
    (ROOT/NS).mkdir()
    plan=dict(status='FIXED_SOURCE_READONLY_ALIGNMENT',input_bindings=inputs,video_binding=handoff['video_binding'],
        generation_binding=export['bank_bindings']['monitor_generation'],scoring_binding=export['bank_bindings']['monitor_scoring'],
        bvh_binding=bind(bvh),wav_binding=bind(wav),lmdb_directory=CACHE+'/bvh_rot_cache_len34_stride10',
        original_LMDB_identity=export['original_LMDB_identity'],record_indices=descriptor['window_indices'],record_receipts=rows,
        start_pose_frame=(descriptor['window_indices'][0]-descriptor['source_first_index'])*10,
        numeric_pose_tolerance_radians=math.radians(.001),alignment_selection='Original fixed indices, no offset search',
        new_model_calls=0,new_updates=0)
    plan_binding=save('alignment_plan_v1.json',plan)
    save('run_token_v1.json',dict(parent_pid=os.getpid(),deadline_ns=time.monotonic_ns()+120*10**9,plan_binding=plan_binding))
    import psutil
    require(psutil.virtual_memory().available>2<<30,'CPU2GiB preflight')
    begin=time.monotonic();peak=0;reason=None
    with (ROOT/NS/'CPU_stdout_v1.txt').open('xb') as log:
        child=subprocess.Popen([sys._base_executable,'-I','-S','-B','-X','utf8',str(ROOT/SELF),'--worker'],cwd=str(ROOT),
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
        process=psutil.Process(child.pid);birth=process.create_time()
        try:
            while child.poll() is None:
                try:peak=max(peak,process.memory_info().rss)
                except psutil.NoSuchProcess:pass
                if time.monotonic()-begin>120:reason='120-second deadline'
                if peak>1<<30:reason='1GiB RSS cap'
                if (ROOT/NS/'STOP.json').exists():reason='STOP'
                if reason:child.kill();break
                time.sleep(.1)
            code=child.wait(timeout=15)
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    save('CPU_process_exit_v1.json',dict(pid=child.pid,birth=birth,returncode=code,stop_reason=reason,
        process_exited_and_reaped=True,peak_RSS_bytes=peak,elapsed_seconds=time.monotonic()-begin))
    require(code==0 and reason is None,'Actual alignment failed; inspect saved CPU_stdout, do not mux')
    mux(plan)

def mux(plan):
    result=read(NS+'/alignment_result_v1.json');require(result['status']=='PASS_EXACT_CACHE_BVH_WAV_CORRESPONDENCE','Alignment gate before mux')
    check(plan['video_binding']);check(result['segment_binding'])
    import shutil
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe');require(ffmpeg and ffprobe,'Installed media tools')
    video=ROOT/plan['video_binding']['path'];audio=ROOT/result['segment_binding']['path'];output=ROOT/NS/'paired_preview_with_source_audio_v1.mp4'
    command=[ffmpeg,'-v','error','-n','-i',str(video),'-i',str(audio),'-map','0:v:0','-map','1:a:0','-c:v','copy',
        '-c:a','aac','-b:a','128k','-ar','16000','-ac','1','-t','4','-movflags','+faststart',str(output)]
    actual=subprocess.run(command,capture_output=True,timeout=30)
    require(actual.returncode==0,'Mux failed '+actual.stderr.decode('utf8',errors='replace')[-1000:])
    def stream_hash(path,kind):
        return subprocess.run([ffmpeg,'-v','error','-i',str(path),'-map',kind,'-c','copy','-f','hash','-hash','sha256','-'],capture_output=True,check=True,timeout=30).stdout.decode().strip()
    require(stream_hash(video,'0:v:0')==stream_hash(output,'0:v:0'),'Encoded video packet bytes unchanged')
    probe=json.loads(subprocess.run([ffprobe,'-v','error','-count_frames','-show_streams','-show_format','-of','json',str(output)],capture_output=True,check=True,timeout=30).stdout)
    vs=[r for r in probe['streams'] if r['codec_type']=='video'];aud=[r for r in probe['streams'] if r['codec_type']=='audio']
    require(len(vs)==len(aud)==1 and int(vs[0]['nb_read_frames'])==60 and vs[0]['r_frame_rate']=='15/1','Original60-frame15fps video')
    require(aud[0]['sample_rate']=='16000' and aud[0]['channels']==1 and
        abs(float(probe['format']['duration'])-4)<.001 and abs(float(aud[0]['start_time']))<1e-8 and abs(float(aud[0]['duration'])-4)<.001,'Four-second zero-start audio track')
    subprocess.run([ffmpeg,'-v','error','-i',str(output),'-f','null','-'],capture_output=True,check=True,timeout=30)
    decoded=subprocess.run([ffmpeg,'-v','error','-i',str(output),'-map','0:a:0','-f','f32le','-'],capture_output=True,check=True,timeout=30).stdout
    require(len(decoded)%4==0 and len(decoded)//4>=64000,'Complete AAC decode')
    save('mux_and_decode_v1.json',dict(status='PASS_AUDIO_MUX_AND_FULL_DECODE',probe=probe,video_packet_hash_before=stream_hash(video,'0:v:0'),
        video_packet_hash_after=stream_hash(output,'0:v:0'),video_not_reencoded=True,source_PCM_samples=64000,
        native_AAC_decoded_samples=len(decoded)//4,AAC_native_padding_samples=len(decoded)//4-64000,
        AAC_is_lossy_not_PCM_byte_exact=True,exact_source_PCM_delivered_separately=True,
        media_duration_seconds=4,audio_track_start_seconds=0,output_binding=bind(NS+'/paired_preview_with_source_audio_v1.mp4'),
        full_decode_passed=True,perceptual_lip_sync_not_verified=True,new_model_calls=0,new_updates=0))
    save('current_handoff_and_result_v1.json',dict(status='FIXED_PAIR_SOURCE_AUDIO_CORRESPONDENCE_AND_MUX_COMPLETE',
        alignment_binding=bind(NS+'/alignment_result_v1.json'),mux_binding=bind(NS+'/mux_and_decode_v1.json'),
        CPU_process_binding=bind(NS+'/CPU_process_exit_v1.json'),video_binding=bind(NS+'/paired_preview_with_source_audio_v1.mp4'),
        PCM_binding=result['segment_binding'],motion_audio_source_correspondence_verified=True,perceptual_lip_sync_verified=False,
        human_study_ready=False,ratings=0,new_model_calls=0,new_updates=0,new_training_GPU_calls=0,manuscript_edited=False,
        original_negative_screens_unchanged=True,training_ready=False,
        next_task='On this same fixed pair only, improve and audit dynamic facial visibility with a shared face-closeup layout; retain original timing and logged display transfer. No model output, training,48-pair expansion or ratings.'))
    print(json.dumps(dict(status='SOURCE_ALIGNMENT_AND_AUDIO_PREVIEW_COMPLETE',alignment_max_degrees=result['pose_max_error_degrees'],
        PCM_samples=64000,AAC_decoded_samples=len(decoded)//4,video=NS+'/paired_preview_with_source_audio_v1.mp4'),ensure_ascii=False))

if __name__=='__main__':
    if '--worker' in sys.argv:worker()
    else:prepare()
