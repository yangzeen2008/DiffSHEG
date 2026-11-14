# -*- coding: utf-8 -*-
"""Bounded open-val input audit, excluding all known reserved-chain source clips.

No model/checkpoint or generated output is decoded. This creates an audit, not
a condition bank or permission for GPU evaluation.
"""
from pathlib import Path
import ast,base64,hashlib,importlib.util,json,os,re,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];NS='logs/e258_open_validation_inputs_20261013';OUT=ROOT/NS
SOURCE='assets/audit_e258_open_validation_inputs_v1.py'
BASE='data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4'
MAP='paper-workbench/records/2026-09-25-val-source-index-map.json'
BUILD='logs/build_beat_4english_15_141_sync_v3_principal_v4.log'
PREVIOUS='logs/e257_second_seed_20261013/final_receipt_v1.json'
PREVIOUS_SHA='c5c2001b3adba5b712542b544dd7b0ed5e6348820e9dd29a3674e46cd1c1cb94'
HISTORY=['paper-workbench/records/2026-09-25-v5-independent-holdout-selection.md','paper-workbench/records/2026-09-25-main-evaluation-manifest-readiness.md','paper-workbench/records/2026-09-25-validation-source-map-reconstruction.md','assets/select_v5_holdout_chains.py','assets/validate_local_v5_pilot.py']
SOURCES=[SOURCE,'assets/probe_e257_second_seed_v1.py','assets/prepare_development_condition_bank_v1.py','assets/development_condition_bank_v1.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py','datasets/beat.py','preprocess_beat.py']
RESERVED=[250,1267,2260,3250];EXPOSED=[0,500,1000,1500,2000,2500,3000,3500,4000]
spec=importlib.util.spec_from_file_location('e257_bound_reader',ROOT/'assets/probe_e257_second_seed_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
def read(path,cap=2<<20):
    assert (ROOT/path).stat().st_size<=cap
    return json.loads((ROOT/path).read_bytes())
def write(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    assert len(raw)<=2<<20 and sum(x.stat().st_size for x in OUT.iterdir())+len(raw)<=4<<20
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return r.snapshot(NS+'/'+name)['binding']
def symbols(path,name):
    tree=ast.parse((ROOT/path).read_bytes())
    return ast.literal_eval(next(x.value for x in tree.body if isinstance(x,ast.Assign) and any(isinstance(y,ast.Name) and y.id==name for y in x.targets)))
def prepare():
    r.framework_free();assert not OUT.exists();previous=r.snapshot(PREVIOUS);assert previous['binding']['sha256']==PREVIOUS_SHA
    old=read(PREVIOUS);preservation=read('logs/e257_second_seed_20261013/preservation_v1.json')
    protected={x['binding']['path']:x for x in preservation['protected']+old['source_snapshots']}
    record=next(x for x in old['documentation_bindings'] if x['path'].endswith('/2026-10-13-branch-second-seed-replication.md'))
    for b in old['artifact_bindings']+[previous['binding'],record,old['formal_thesis_body']]:
        x=r.snapshot(b['path']);assert x['binding']==b;protected[b['path']]=x
    for x in protected.values():r.verify(x)
    inputs={}
    def add(path):inputs[path]=r.snapshot(path);return read(path)
    manifests={}
    for split in ('train','val'):
        for key,suffix in [('temporal','temporal_alignment_manifest.json'),('motion','bvh_rot_cache_len34_stride10/motion_manifest.json'),('audio','aud_feat_cache/hubert_large_ls960_ft/manifest.json'),('stats','axis_angle_stats_manifest.json')]:
            manifests[split,key]=add(BASE+'/'+split+'/'+suffix)
    mapping=add(MAP);inputs[BUILD]=r.snapshot(BUILD)
    for path in HISTORY:inputs[path]=r.snapshot(path)
    temporal={x['clip']:x for x in manifests['val','temporal']['clips']};rows=mapping['clips']
    excluded={x['clip'] for x in rows for start in RESERVED+EXPOSED if start<x['end_index_exclusive'] and start+20>x['first_index']}
    chosen=[]
    for speaker in range(4):
        x=next(x for x in rows if x['speaker_id']==speaker and x['clip'] not in excluded and x['full_seconds_frames']>=284)
        rawbase='data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/'+str(speaker+1)+'/'+x['clip']
        raw={k:rawbase+ext for k,ext in [('bvh','.bvh'),('face','.json'),('wave','.wav')]}
        for path in raw.values():inputs[path]=r.snapshot(path);assert inputs[path]['binding']['bytes']<64<<20
        indices=list(range(x['first_index']+10,x['first_index']+26))
        for index in indices:
            path=BASE+f'/val/aud_feat_cache/hubert_large_ls960_ft/{index:05d}.npy';inputs[path]=r.snapshot(path);assert inputs[path]['binding']['bytes']<2<<20
        chosen.append(dict(clip=x['clip'],speaker=speaker,start=x['first_index'],count=x['window_count'],target_frames=x['target_frames'],window_indices=indices,source_start_frame15=100,common_frames=180,source_metadata=temporal[x['clip']]['source'],raw_sources=raw))
    for split in ('train','val'):
        for name in ('axis_angle_mean.npy','axis_angle_std.npy','facial52/json_mean.npy','facial52/json_std.npy'):
            path=BASE+'/'+split+'/'+name;inputs[path]=r.snapshot(path)
    missing=[dict(clip=x['clip'],field=k,path=v) for x in temporal.values() for k,v in x['source'].items() if k.endswith('_path') and not (ROOT/v).exists()]
    mdb=ROOT/BASE/'val/bvh_rot_cache_len34_stride10/data.mdb';mdbstat=r.identity(r.plain(mdb))
    sources=[r.snapshot(path) for path in SOURCES]
    OUT.mkdir();write('preservation_v1.json',dict(protected=[protected[k] for k in sorted(protected)],previous=previous['binding']))
    p=dict(status='FROZEN_CPU_OPEN_VAL_INPUT_AUDIT',previous=previous['binding'],sources=sources,input_snapshots=list(inputs.values()),clips=chosen,known_reserved_starts=RESERVED,known_exposed_starts=EXPOSED,excluded_entire_source_clips=sorted(excluded),history_audit_scope='documented R016/E037/E038 and old pilot; not exhaustive project-wide exposure or checkpoint validation use',selection_rule='first source-map ordered clip per speaker outside all source clips intersecting known20-window chains; fixed100-frame start and16windows; no quality selection',missing_legacy_source_paths=missing,lmdb_path=mdb.relative_to(ROOT).as_posix(),lmdb_identity=mdbstat,full_database_sha256_verified=False,caps=dict(wall_seconds=60,rss_bytes=1<<30,export_bytes=4<<20),tolerances=dict(rotation_deg=1e-4,face_abs=1e-6,audio_abs=1e-7),model_calls=0,cuda_calls=0,optimizer_updates=0,sealed_generated_outputs_read=False,validation_bank_prepared=False,GPU_execution_ready=False)
    b=write('protocol_v1.json',p);print(json.dumps(dict(status=p['status'],binding=b,clips=[x['clip'] for x in chosen],legacy_missing_paths=len(missing),protected_files=len(protected))))
def audit():
    p=read(NS+'/protocol_v1.json');start=float(os.environ['DIFFSHEG_E258_CPU_START']);import psutil
    me=psutil.Process();peak=0
    def check():
        nonlocal peak
        assert time.monotonic()-start<p['caps']['wall_seconds'] and not (OUT/'STOP.json').exists()
        peak=max(peak,me.memory_info().rss);assert peak<p['caps']['rss_bytes']
    for x in p['sources']+p['input_snapshots']:r.verify(x,check)
    assert r.identity(r.plain(ROOT/p['lmdb_path']))==p['lmdb_identity']
    t=read(BASE+'/val/temporal_alignment_manifest.json');m=read(BASE+'/val/bvh_rot_cache_len34_stride10/motion_manifest.json');h=read(BASE+'/val/aud_feat_cache/hubert_large_ls960_ft/manifest.json');mapping=read(MAP)
    train=read(BASE+'/train/temporal_alignment_manifest.json');assert {x['clip'] for x in train['clips']}.isdisjoint({x['clip'] for x in t['clips']})
    assert m['cache_id']==h['source_motion_cache_id']==mapping['cache_id'] and m['sample_count']==h['sample_count']==4609
    assert m['temporal_manifest_id']==t['manifest_id']==mapping['temporal_manifest_id'] and m['axis_angle_convention']=='principal_quaternion_w_nonnegative_v1' and m['gesture_layout']=='beat_spine_neck_141_canonical_v1' and m['pose_length']==h['pose_length']==34 and m['stride']==h['stride']==10
    assert m['target_pose_fps']==m['target_facial_fps']==t['target_pose_fps']==t['target_facial_fps']==15 and m['audio_sample_rate']==t['audio_sample_rate']==h['sample_rate']==16000
    snapshots={x['binding']['path']:x for x in p['input_snapshots']}
    for key,path in [('motion_manifest',BASE+'/val/bvh_rot_cache_len34_stride10/motion_manifest.json'),('temporal_manifest',BASE+'/val/temporal_alignment_manifest.json'),('build_log',BUILD)]:assert mapping['input_sha256'][key]==snapshots[path]['binding']['sha256']
    log=(ROOT/BUILD).read_text('utf8',errors='replace');val=log[log.index('Prepared BEAT train motion cache'):log.index('Prepared BEAT val motion cache')]
    names=re.findall(r'Building cache for Pose\s+(\S+)\s+----',val);counts=[int(x) for x in re.findall(r'(\d+) clips is expected with stride 10',val)]
    assert names==[x['clip'] for x in t['clips']] and len(counts)==52 and re.search(r'no\. of excluded samples: 0 \(0\.0%\)',val)
    cursor=0;index_rows=[]
    for row,old,count in zip(t['clips'],mapping['clips'],counts):
        frames=row['target_frames'];whole=frames//15*15;actual=(whole-34)//10+1
        assert row['clip']==old['clip'] and actual==count==old['window_count'] and cursor==old['first_index'] and cursor+count==old['end_index_exclusive'] and frames==old['target_frames']
        assert abs(row['aligned_duration_seconds']-frames/15)<1e-9
        index_rows.append(dict(clip=row['clip'],first_index=cursor,count=count,target_frames=frames,full_seconds_frames=whole));cursor+=count
    assert cursor==4609
    import numpy as np,lmdb,soundfile as sf
    from scipy.spatial.transform import Rotation
    spec2=importlib.util.spec_from_file_location('e175_raw_input_reader',ROOT/'assets/prepare_development_condition_bank_v1.py');helper=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(helper)
    spec3=importlib.util.spec_from_file_location('e175_numpy_core',ROOT/'assets/development_condition_bank_v1.py');core=importlib.util.module_from_spec(spec3);spec3.loader.exec_module(core)
    channels=symbols('datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_CHANNELS');facial=symbols('utils/deployment_contract.py','FACIAL_CHANNELS')
    stats={};statbindings=[]
    for key,name,shape in [('aa_mean','axis_angle_mean.npy',(141,)),('aa_std','axis_angle_std.npy',(141,)),('face_mean','facial52/json_mean.npy',(51,)),('face_std','facial52/json_std.npy',(51,))]:
        paths=[BASE+'/'+split+'/'+name for split in ('train','val')];assert snapshots[paths[0]]['binding']['sha256']==snapshots[paths[1]]['binding']['sha256']
        x=np.load(ROOT/paths[0],allow_pickle=False);assert x.shape==shape and x.dtype==np.float32 and np.isfinite(x).all();stats[key]=np.maximum(x,np.float32(.01)) if key=='aa_std' else x
        statbindings.append(dict(name=name,train=snapshots[paths[0]]['binding'],val=snapshots[paths[1]]['binding']))
    assert (stats['face_std']>0).all()
    aa=read(BASE+'/train/axis_angle_stats_manifest.json');assert aa==read(BASE+'/val/axis_angle_stats_manifest.json') and hashlib.sha256(json.dumps(aa,sort_keys=True).encode()).hexdigest()==m['axis_angle_stats_id']
    assert all(snapshots[BASE+'/train/'+k]['binding']['sha256']==v for k,v in aa['files'].items())
    env=lmdb.open(str((ROOT/p['lmdb_path']).parent),readonly=True,lock=False,create=False,readahead=False,max_readers=1);entries=[];clips=[];decoded=[];rawpose=[];rawface=[];findings=[]
    try:
        with env.begin(write=False) as txn:
            assert txn.stat()['entries']==4609;txn_id=txn.id()
            for clip in p['clips']:
                check();rows=[];features=[]
                for wi,index in enumerate(clip['window_indices']):
                    payload=txn.get(f'{index:05d}'.encode('ascii'));row=helper.cache_row(payload,clip['speaker'],np);rows.append(row)
                    path=BASE+f'/val/aud_feat_cache/hubert_large_ls960_ft/{index:05d}.npy';feature=np.load(ROOT/path,allow_pickle=False)
                    assert feature.shape==(113,1024) and feature.dtype==np.float32 and np.isfinite(feature).all()
                    entries.append(dict(clip=clip['clip'],window=wi,index=index,row_bytes=len(payload),row_sha256=hashlib.sha256(payload).hexdigest(),huBERT_binding=snapshots[path]['binding'],fields=[dict(shape=list(x.shape),dtype=str(x.dtype)) for x in row]));check()
                target=np.stack([np.concatenate((x[1],x[4]),axis=-1).astype(np.float32) for x in rows]);overlap=core.bitwise_equal(target[1:,:24],target[:-1,10:34]);assert overlap
                joined=np.concatenate([target[0]]+[target[i,24:34] for i in range(1,16)],axis=0);decoded.append(joined)
                paths=clip['raw_sources'];pose,motion=helper.raw_bvh_gt(ROOT/paths['bvh'],np,Rotation,channels,clip['source_metadata'],check);face,faceinfo=helper.raw_face_gt(ROOT/paths['face'],np,facial,check);rawpose.append(pose);rawface.append(face)
                wav,rate=sf.read(ROOT/paths['wave'],dtype='float32');assert wav.ndim==1 and rate==16000 and len(wav)==clip['source_metadata']['audio_samples'] and np.isfinite(wav).all()
                facepayload=helper.read(ROOT/paths['face']);times=np.asarray([x['time'] for x in facepayload['frames']]);step=float(np.median(np.diff(times)));fps=round(1/step)
                assert abs(1/step-fps)/fps<1e-3 and fps==clip['source_metadata']['facial_fps'] and len(times)==clip['source_metadata']['facial_frames']
                assert abs(times[-1]+1/fps-clip['source_metadata']['facial_duration_seconds'])<1e-5
                errors=[];audio_overlap=[]
                for wi,row in enumerate(rows):
                    offset=((100+10*wi)*16000)//15;crop=wav[offset:offset+36266];assert crop.shape==(36266,)
                    err=float(np.max(np.abs(crop.astype(np.float64)-row[2].astype(np.float64))));errors.append(err)
                    if err>p['tolerances']['audio_abs']:findings.append(dict(clip=clip['clip'],window=wi,kind='audio_source_mismatch',observed=err))
                    if wi:
                        shift=offset-(((100+10*(wi-1))*16000)//15);audio_overlap.append(core.bitwise_equal(rows[wi-1][2][shift:],row[2][:36266-shift]))
                assert all(audio_overlap)
                clips.append(dict(clip=clip['clip'],window_indices=clip['window_indices'],normalized_target_24_frame_overlap_bitwise=True,audio_adjacent_overlap_bitwise=audio_overlap,motion_alignment=motion,face_alignment=faceinfo,raw_face_frames=len(times),raw_face_fps=fps,audio_sample_rate=rate,audio_samples=len(wav),audio_source_max_abs_errors=errors,raw_source_bindings={k:snapshots[v]['binding'] for k,v in paths.items()},missing_manifest_paths_retained=True));check()
    finally:env.close()
    joined=np.stack(decoded);rot=core.rotation_error_deg(joined[...,:141].astype(np.float64)*stats['aa_std']+stats['aa_mean'],np.stack(rawpose));faceerr=np.max(np.abs(joined[...,141:].astype(np.float64)*stats['face_std']+stats['face_mean']-np.stack(rawface)),axis=(1,2))
    for i,row in enumerate(clips):
        row['maximum_rotation_source_error_deg']=float(np.max(rot[i]));row['maximum_face_source_abs_error']=float(faceerr[i])
        if row['maximum_rotation_source_error_deg']>p['tolerances']['rotation_deg']:findings.append(dict(clip=row['clip'],kind='motion_source_mismatch',observed=row['maximum_rotation_source_error_deg']))
        if faceerr[i]>p['tolerances']['face_abs']:findings.append(dict(clip=row['clip'],kind='face_source_mismatch',observed=float(faceerr[i])))
    for x in p['sources']+p['input_snapshots']:r.verify(x,check)
    assert r.identity(r.plain(ROOT/p['lmdb_path']))==p['lmdb_identity'] and 'torch' not in sys.modules
    report=dict(status='PASS_SELECTED_OPEN_VAL_SOURCE_ALIGNMENT' if not findings else 'FAIL_SELECTED_OPEN_VAL_SOURCE_ALIGNMENT',blocking_findings=findings,protocol_binding=r.snapshot(NS+'/protocol_v1.json')['binding'],source_snapshot=r.snapshot(SOURCE),index_rows=index_rows,clip_audits=clips,selected_cache_entries=entries,stats_bindings=statbindings,lmdb_transaction_id=txn_id,full_database_sha256_verified=False,lmdb_identity_unchanged=True,legacy_missing_path_count=len(p['missing_legacy_source_paths']),historical_source_locations_not_recreated=True,raw_source_equivalence_scope='64 selected entries versus original raw media; not whole4609 cache or missing historical files byte identity',prior_exposure_audit_scope=p['history_audit_scope'],never_seen_or_independent_test_claim=False,validation_bank_prepared=False,GPU_execution_ready=False,selected_clips=4,selected_rows=64,selected_raw_GT_unique_frames=736,model_calls=0,cuda_calls=0,optimizer_updates=0,checkpoint_decoded=False,generated_or_sealed_outputs_read=False,automatic_retries=0,cooperative_peak_rss_bytes=peak,elapsed_seconds=time.monotonic()-start,independent_review=False,training_admission='NO_GO')
    check();b=write('input_audit_v1.json',report);print(json.dumps(dict(status=report['status'],binding=b,findings=findings,seconds=report['elapsed_seconds'],peak_rss=peak,alignment=[{k:x[k] for k in ('clip','maximum_rotation_source_error_deg','maximum_face_source_abs_error')} for x in clips])));return 0 if not findings else 1
def run():
    assert not (OUT/'run_consumed_v1.json').exists();write('run_consumed_v1.json',dict(attempts=1,parent_pid=os.getpid(),start_monotonic=time.monotonic()))
    start=time.monotonic();cmd=[str(ROOT/'.venv/Scripts/python.exe'),'-I','-B','-X','utf8',str(ROOT/SOURCE),'--audit'];env=dict(os.environ,DIFFSHEG_E258_CPU_START=str(start))
    try:
        with (OUT/'worker_stdout.txt').open('xb') as stdout,(OUT/'worker_stderr.txt').open('xb') as stderr:
            result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=stdout,stderr=stderr,timeout=60)
        code=result.returncode;timed_out=False
    except subprocess.TimeoutExpired:code=None;timed_out=True
    b=write('parent_receipt_v1.json',dict(command=cmd,returncode=code,timed_out=timed_out,attempts=1,elapsed_seconds=time.monotonic()-start,stdout_binding=r.snapshot(NS+'/worker_stdout.txt')['binding'],stderr_binding=r.snapshot(NS+'/worker_stderr.txt')['binding'],scope='simple CPU reader subprocess; timeout kills and waits direct child; no model or GPU descendants'))
    print(json.dumps(dict(returncode=code,timed_out=timed_out,binding=b)));return 0 if code==0 else 1
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--audit']:sys.exit(audit())
    else:raise ValueError('Explicit prepare, run or audit mode required')
