# -*- coding: utf-8 -*-
"""Seven exposed source clips: fixed-index cache/BVH/WAV audit, no models."""
from pathlib import Path
import ast,hashlib,json,math,os,subprocess,sys,time,wave
ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_remaining_sources_audio_20261021';OUT=ROOT/NS
OLD='logs/c010_existing_pairing_readiness_retry1_20261021';BANK='logs/e580_matched_pilot_bank_and_driver_20261020'
CACHE='data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train'
SELF='assets/align_c010_remaining_sources_audio_v1.py';START=time.monotonic()
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    path=ROOT/p;h=hashlib.sha256()
    with path.open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):
            require(time.monotonic()-START<120,'CPU120s binding cap');h.update(c)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())
def check(b):require(bind(b['path'])==b,'Bound input '+b['path'])
def save(name,obj):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,sort_keys=True,allow_nan=False);f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)
def identity(path):
    s=path.stat();return dict(device=s.st_dev,inode=s.st_ino,size=s.st_size,ctime_ns=s.st_ctime_ns,mtime_ns=s.st_mtime_ns)
def worker():
    token=read(NS+'/run_token_v1.json');check(token['plan_binding']);plan=read(token['plan_binding']['path'])
    require(sys.flags.isolated==sys.flags.no_site==1 and os.getppid()==token['parent_pid'] and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Isolated owned CPU worker')
    for b in plan['input_bindings']:check(b)
    allowed_npz={(ROOT/plan[k]['path']).resolve() for k in ('generation_binding','scoring_binding')}
    def audit(event,args):
        require(event not in ('subprocess.Popen','socket.__new__'),'No worker children/network')
        if event=='import':require(args[0].split('.')[0] not in ('models','trainers','torch','bpy','transformers','librosa'),'No models or feature extraction')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(args[0])).resolve();require(p.suffix.lower() not in ('.pt','.pth','.tar','.bin','.npy'),'No checkpoints or other raw arrays')
            if p.suffix.lower()=='.npz':require(p in allowed_npz,'Only original monitor banks')
            if isinstance(args[1],str) and any(c in args[1] for c in 'wax+'):require(p.parent==OUT.resolve(),'Only own metadata/PCM writes')
    sys.addaudithook(audit);sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil,lmdb,pickle
    from scipy.spatial.transform import Rotation
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        require(time.monotonic_ns()<token['deadline_ns'] and not (OUT/'STOP.json').exists(),'STOP/deadline')
        require(peak<1<<30,'CPU1GiB RSS cap')
    with np.load(ROOT/plan['scoring_binding']['path'],allow_pickle=False) as z:
        stats={k:z[k].astype(float) for k in ('aa_mean','aa_std')};all_gt=z['gt_normalized'].copy()
    with np.load(ROOT/plan['generation_binding']['path'],allow_pickle=False) as z:indices=z['indices'].copy();mels=z['aud_feat'].copy()
    channels=np.array(next(ast.literal_eval(n.value) for n in ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf8')).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_CHANNELS' for t in n.targets)))
    require(all_gt.shape==(8,64,192) and indices.shape==(8,4),'Original eight-source monitor shapes')
    db=ROOT/plan['lmdb_directory'];before=identity(db/'data.mdb');require(before==plan['original_LMDB_identity'],'Original LMDB file identity')
    env=lmdb.open(str(db),readonly=True,lock=False,readahead=False,max_readers=32);results=[];failures=[]
    try:
        with env.begin(write=False) as txn:
            for source in plan['sources']:
                budget();s=source['source_index'];clip=source['clip'];start=source['start_pose_frame'];gt=all_gt[s]
                try:
                    require(np.array_equal(indices[s],source['record_indices']),'Fixed original source bank order')
                    selected={};in_motion=False;frame_count=0;fps=None;wanted=None;declared=None
                    with (ROOT/source['bvh_binding']['path']).open(encoding='utf8') as f:
                        for line in f:
                            budget();text=line.strip()
                            if text=='MOTION':in_motion=True;continue
                            if not in_motion:continue
                            if text.startswith('Frames:'):declared=int(text.split(':')[1]);continue
                            if text.lower().startswith('frame time:'):
                                fps=1/float(text.split(':')[1]);nearest=round(fps)
                                if abs(fps-nearest)/nearest<.001:fps=float(nearest)
                                source_frames=np.rint(np.arange(start,start+64)/15*fps).astype(int);wanted=set(source_frames.tolist());continue
                            if not text:continue
                            if frame_count in wanted:
                                values=np.fromstring(text,sep=' ');require(values.shape==(228,),'Original228-channel BVH');selected[frame_count]=values[channels]
                            frame_count+=1
                            if len(selected)==64:break
                    require(fps==120 and len(selected)==64,'All predetermined120fps BVH rows')
                    euler=np.stack([selected[int(i)] for i in source_frames]);physical=(gt[:,:141].astype(float)*np.maximum(stats['aa_std'],.01)+stats['aa_mean']).reshape(-1,3)
                    angles=(Rotation.from_euler('XYZ',euler.reshape(-1,3),degrees=True).inv()*Rotation.from_rotvec(physical)).magnitude()
                    require(float(angles.max())<plan['numeric_pose_tolerance_radians'],'Fixed cached64-frame GT vs BVH')
                    with wave.open(str(ROOT/source['wav_binding']['path']),'rb') as f:
                        require((f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes())==tuple(source['expected_PCM_header']),'RawWAV matches frozen temporal metadata')
                        pcm=f.readframes(f.getnframes())
                    audio=np.frombuffer(pcm,dtype='<i2').astype(np.float32)/32768;pieces=[];rows=[]
                    for j,index in enumerate(source['record_indices']):
                        budget();payload=txn.get(f'{index:05}'.encode('ascii'));receipt=source['record_receipts'][j]
                        require(payload is not None and len(payload)==receipt['original_pickle_bytes'] and hashlib.sha256(payload).hexdigest()==receipt['original_pickle_sha256'],'Original record SHA before unpickle')
                        values=pickle.loads(payload);require(isinstance(values,(tuple,list)) and len(values)==9,'Original nine-field record')
                        raw=np.asarray(values[2]);aa=np.asarray(values[1],dtype=np.float32).reshape(34,141);face=np.asarray(values[4],dtype=np.float32).reshape(34,51);mel=np.asarray(values[3],dtype=np.float32)
                        frame_start=start+j*10;sample_start=frame_start*16000//15;length=34*16000//15;reference=audio[sample_start:sample_start+length]
                        require(raw.shape==reference.shape and np.isfinite(raw).all() and np.array_equal(raw,reference),'Cached waveform exactly equals predetermined original WAV samples')
                        require(np.array_equal(mel,mels[s,j]),'Cached Mel exactly equals generation bank')
                        joined=np.concatenate((aa,face),axis=-1);require(np.array_equal(joined,gt[j*10:j*10+34]),'Cached AA/face exactly equals scoring bank');pieces.append(joined)
                        error=(Rotation.from_euler('XYZ',euler[j*10:j*10+34].reshape(-1,3),degrees=True).inv()*Rotation.from_rotvec((aa.astype(float)*np.maximum(stats['aa_std'],.01)+stats['aa_mean']).reshape(-1,3))).magnitude()
                        require(float(error.max())<plan['numeric_pose_tolerance_radians'],'Each cached window corresponds to fixed BVH rows')
                        rows.append(dict(index=index,source_pose_frames=[frame_start,frame_start+34],wav_start_sample=sample_start,wav_samples=length,
                            cached_waveform_dtype=str(raw.dtype),audio_max_absolute_difference=float(np.abs(raw-reference).max()),waveform_float32_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
                            original_pickle_sha256=receipt['original_pickle_sha256'],Mel_exact=True,AA_face_exact=True,pose_max_error_radians=float(error.max())))
                    require(np.array_equal(np.concatenate([v[:10] for v in pieces[:3]]+[pieces[3]]),gt),'Exact64-frame overlapping target chain')
                    committed=list(range(start,start+30))
                    for j in (1,2,3):committed+=list(range(start+j*10+20,start+j*10+30))
                    require(committed==list(range(start,start+60)),'Committed output corresponds to contiguous source time')
                    sample_start=start*16000//15;count=64000;cut=pcm[sample_start*2:(sample_start+count)*2];require(len(cut)==128000,'64000 original samples')
                    name=f'source_{s:02}_segment_4s_v1.wav'
                    with (OUT/name).open('xb') as stream:
                        with wave.open(stream,'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes(cut)
                    with wave.open(str(OUT/name),'rb') as f:require((f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes())==(1,2,16000,64000) and f.readframes(64000)==cut,'ExactPCM readback')
                    segment=audio[sample_start:sample_start+count]
                    row=dict(status='PASS_EXACT_CACHE_BVH_WAV_CORRESPONDENCE',source_index=s,clip=clip,record_indices=source['record_indices'],record_checks=rows,
                        pose_frames_checked=64,committed_source_frames=[start,start+60],source_fps=fps,declared_BVH_frames=declared,source_BVH_frame_indices=source_frames.tolist(),
                        pose_max_error_radians=float(angles.max()),pose_max_error_degrees=float(np.rad2deg(angles.max())),numeric_pose_tolerance_radians=plan['numeric_pose_tolerance_radians'],
                        wav_start_sample=sample_start,wav_end_sample_exclusive=sample_start+count,wav_sample_count=count,duration_seconds=4,
                        ideal_start_seconds=start/15,actual_PCM_start_seconds=sample_start/16000,audio_floor_offset_seconds=sample_start/16000-start/15,
                        PCM_byte_exact=True,PCM_binding=bind(NS+'/'+name),PCM_payload_sha256=hashlib.sha256(cut).hexdigest(),
                        waveform_RMS=float(np.sqrt(np.mean(segment.astype(float)**2))),waveform_peak=float(np.abs(segment).max()),
                        no_offset_search=True,neural_features_reextracted=False,generated_outputs_replaced=False,perceptual_lip_sync_verified=False,coherence_assessed=False)
                    results.append(row);save(f'source_{s:02}_alignment_v1.json',row);print(json.dumps(dict(source_index=s,clip=clip,status=row['status'],pose_max_degrees=row['pose_max_error_degrees'])),flush=True)
                except Exception as error:
                    failure=dict(source_index=s,clip=clip,status='FAILED_FIXED_ALIGNMENT',error_type=type(error).__name__,error=str(error));failures.append(failure);save(f'source_{s:02}_failure_v1.json',failure)
                    print(json.dumps(failure),flush=True)
                    # STOP/resource failure stops the phase; a source mismatch is retained and other fixed sources may be checked.
                    budget()
    finally:env.close()
    require(identity(db/'data.mdb')==before,'Original LMDB identity unchanged after closure')
    for b in plan['input_bindings']:check(b)
    budget();save('alignment_result_v1.json',dict(status='PASS_SEVEN_FIXED_SOURCE_CORRESPONDENCES' if not failures else 'INCOMPLETE_FIXED_SOURCE_CORRESPONDENCES',
        sources_passed=len(results),sources_failed=len(failures),results=results,failures=failures,selected_records_requested=28,
        LMDB_environment_closed=True,original_LMDB_identity_unchanged=True,full_database_SHA_not_claimed=True,
        CPU_peak_RSS_bytes=peak,new_model_calls=0,new_updates=0,render_calls=0,human_ratings=0,no_holdout_read=True))
    require(len(results)==7 and not failures,'All seven fixed source alignments required')
def prepare():
    require(not OUT.exists(),'Exclusive namespace')
    prior=read(OLD+'/CPU_plan_v1.json');export=read(BANK+'/selected_bank_export_manifest_v1.json')
    config=read('logs/e579_matched_recipe_pilot_protocol_20261020/pilot_x0_definition_v1.json')['configuration']
    require(config['audio_norm'] is False and config['pose_fps']==15 and config['stride']==10 and config['multi_length_training']==[1.0],'Original preprocessing semantics')
    inputs=[bind(p) for p in (SELF,'assets/align_c010_fixed_pair_audio_v1.py',OLD+'/CPU_plan_v1.json',BANK+'/selected_bank_export_manifest_v1.json',
        'logs/e579_matched_recipe_pilot_protocol_20261020/pilot_x0_definition_v1.json',CACHE+'/temporal_alignment_manifest.json',
        CACHE+'/bvh_rot_cache_len34_stride10/motion_manifest.json','datasets/beat_bvh_layout.py','datasets/beat.py','preprocess_beat.py','utils/audio_conditioning.py',
        'logs/c010_shared_layout_benchmark_20261021/current_handoff_and_result_v1.json')]
    inputs+=[export['bank_bindings']['monitor_generation'],export['bank_bindings']['monitor_scoring']];sources=[]
    for s in range(1,8):
        d=prior['sources'][s];a=prior['audio_inventory'][s];clip=d['clip'];require(clip==a['clip'] and d['role']=='development_monitor','Exposed monitor only')
        records=[r for r in export['source_records'] if r['clip']==clip and r['role']=='development_monitor'];require([r['index'] for r in records]==d['window_indices'],'Frozen four-record identities')
        start=(d['window_indices'][0]-d['source_first_index'])*10;require(start==100 and d['window_indices']==list(range(d['window_indices'][0],d['window_indices'][0]+4)),'Predetermined frame100, no offset search')
        bvh=a['assets']['motion_path']['path'].removeprefix('./');wav=Path(bvh).with_suffix('.wav').as_posix();meta=a['temporal_manifest_row']['source']
        require(meta['audio_sample_rate']==16000 and meta['motion_fps']==120,'Original temporal rates')
        bb=bind(bvh);wb=bind(wav);inputs+=[bb,wb]
        sources.append(dict(source_index=s,clip=clip,record_indices=d['window_indices'],record_receipts=records,start_pose_frame=start,bvh_binding=bb,wav_binding=wb,
            expected_PCM_header=[1,2,16000,meta['audio_samples']],original_temporal_metadata=a['temporal_manifest_row']))
    for b in inputs:check(b)
    import psutil
    require(psutil.virtual_memory().available>2<<30,'CPU2GiB available')
    OUT.mkdir();plan_binding=save('alignment_plan_v1.json',dict(status='SEVEN_EXPOSED_SOURCE_FIXED_ALIGNMENT_CPU_ONLY',input_bindings=inputs,sources=sources,
        generation_binding=export['bank_bindings']['monitor_generation'],scoring_binding=export['bank_bindings']['monitor_scoring'],
        lmdb_directory=CACHE+'/bvh_rot_cache_len34_stride10',original_LMDB_identity=export['original_LMDB_identity'],numeric_pose_tolerance_radians=math.radians(.001),
        CPU_seconds=120,RSS_limit_bytes=1<<30,no_offset_search=True,no_holdout=True,no_models=True,no_training=True,no_render=True))
    save('run_token_v1.json',dict(parent_pid=os.getpid(),deadline_ns=time.monotonic_ns()+120*10**9,plan_binding=plan_binding))
    start=time.monotonic();peak=0;reason=None
    with (OUT/'CPU_stdout_v1.txt').open('xb') as log:
        child=subprocess.Popen([sys._base_executable,'-I','-S','-B','-X','utf8',str(ROOT/SELF),'--worker'],cwd=str(ROOT),env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
        process=psutil.Process(child.pid);birth=process.create_time()
        try:
            while child.poll() is None:
                try:peak=max(peak,process.memory_info().rss)
                except psutil.NoSuchProcess:pass
                if time.monotonic()-start>120:reason='120-second cap'
                if peak>1<<30:reason='1GiB RSS cap'
                if (OUT/'STOP.json').exists():reason='STOP'
                if reason:child.kill();break
                time.sleep(.1)
            code=child.wait(timeout=15)
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    for b in inputs:check(b)
    save('CPU_process_exit_v1.json',dict(returncode=code,stop_reason=reason,pid=child.pid,birth=birth,elapsed_seconds=time.monotonic()-start,peak_RSS_bytes=peak,
        process_exited_and_reaped=True,all_bound_inputs_unchanged=True,new_model_calls=0,new_updates=0,render_calls=0))
    print(json.dumps(dict(returncode=code,stop_reason=reason,elapsed_seconds=time.monotonic()-start,peak_RSS_bytes=peak)))
    require(code==0 and reason is None,'Read saved source results; fixed alignment incomplete')
if __name__=='__main__':
    if '--worker' in sys.argv:worker()
    else:prepare()
