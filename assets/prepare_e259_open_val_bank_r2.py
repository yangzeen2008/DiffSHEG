# -*- coding: utf-8 -*-
"""Prepare the fixed E258 open-development validation input bank on CPU.

Reuse the frozen E175 raw readers, NumPy bank contract and CPU ownership
supervisor. No learned model, checkpoint or generated output is loaded.
"""
from pathlib import Path
import hashlib,importlib.util,io,json,os,sys,time
ROOT=Path(__file__).absolute().parents[1];SOURCE='assets/prepare_e259_open_val_bank_r2.py'
NS='logs/e259_open_val_bank_r2_20261013';OUT=ROOT/NS
BANK_REL='bvh_output/root_motion_validation/open_val_condition_bank_cpu_r2';BANK_OUT=ROOT/BANK_REL
PREVIOUS='logs/e258_open_validation_inputs_20261013/final_receipt_v1.json';PREVIOUS_SHA='df705ff6a1564def64d9494bc942aad7a8ec42acba737f987666dbe21220256f'
E258='logs/e258_open_validation_inputs_20261013';BASE='data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4'
OFFICIAL='archives/downloads/official_diffsheg/stats/data/BEAT/beat_cache/beat_4english_15_141/train'
SOURCES=[SOURCE,'assets/prepare_e259_bank_redirector_repair_v1.py','assets/prepare_e259_open_val_bank_v1.py','assets/observe_e259_python_start_chain_v1.py','assets/prepare_development_condition_bank_v1.py','assets/development_condition_bank_v1.py','assets/development_condition_bank_supervisor_v1.py','utils/rollout_process_supervisor.py','utils/audio_conditioning.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py','assets/probe_e257_second_seed_v1.py']
spec=importlib.util.spec_from_file_location('e257_bound_reader',ROOT/'assets/probe_e257_second_seed_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
def load(path):return json.loads((ROOT/path).read_bytes())
def write(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');assert len(raw)<2<<20
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return r.snapshot(NS+'/'+name)['binding']
def module(name,path):
    s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def prepare():
    r.framework_free();assert not OUT.exists() and not BANK_OUT.exists();prev=r.snapshot(PREVIOUS);assert prev['binding']['sha256']==PREVIOUS_SHA
    old=load(PREVIOUS);protected={x['binding']['path']:x for x in load(E258+'/preservation_v1.json')['protected']+old['source_snapshots']}
    record=next(x for x in old['documentation_bindings'] if x['path'].endswith('/2026-10-13-open-validation-input-alignment.md'))
    for b in old['artifact_bindings']+[prev['binding'],record,old['formal_thesis_body']]:
        x=r.snapshot(b['path']);assert x['binding']==b;protected[b['path']]=x
    failed=['assets/prepare_e259_open_val_bank_v1.py','assets/observe_e259_python_start_chain_v1.py','logs/e259_python_start_chain_observation_v1.json']
    for directory in ('logs/e259_open_val_bank_20261013','bvh_output/root_motion_validation/open_val_condition_bank_cpu_v1'):
        failed.extend(x.relative_to(ROOT).as_posix() for x in (ROOT/directory).rglob('*') if x.is_file())
    for path in failed:protected[path]=r.snapshot(path)
    for x in protected.values():r.verify(x)
    prior=load(E258+'/protocol_v1.json');audit=load(E258+'/input_audit_v1.json');design=load(E258+'/next_cpu_condition_bank_v1.json')
    assert audit['status']=='PASS_SELECTED_OPEN_VAL_SOURCE_ALIGNMENT' and not audit['blocking_findings'] and design['clips']==prior['clips'] and not design['validation_bank_prepared']
    assert audit['protocol_binding']==r.snapshot(E258+'/protocol_v1.json')['binding'] and design['input_audit_binding']==r.snapshot(E258+'/input_audit_v1.json')['binding']
    inputs={x['binding']['path']:x for x in prior['input_snapshots']}
    for path in (E258+'/protocol_v1.json',E258+'/input_audit_v1.json',E258+'/next_cpu_condition_bank_v1.json'):
        inputs[path]=r.snapshot(path)
    oldcard=load('bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/data_card.json')
    for name in ('axis_angle_mean.npy','axis_angle_std.npy','facial52/json_mean.npy','facial52/json_std.npy'):
        path=OFFICIAL+'/'+name;x=r.snapshot(path);assert x['binding']==oldcard['input_bindings'][path];inputs[path]=x
    for x in inputs.values():r.verify(x)
    sources=[r.snapshot(path) for path in SOURCES]
    for x in sources:compile((ROOT/x['binding']['path']).read_bytes(),x['binding']['path'],'exec',dont_inherit=True)
    assert r.identity(r.plain(ROOT/prior['lmdb_path']))==prior['lmdb_identity']
    OUT.mkdir();write('preservation_v1.json',dict(protected=[protected[k] for k in sorted(protected)],previous=prev['binding']))
    p=dict(schema='E259_FIXED_OPEN_VAL_CPU_BANK_V1',previous=prev['binding'],sources=sources,inputs=list(inputs.values()),clips=prior['clips'],excluded_entire_source_clips=prior['excluded_entire_source_clips'],expected_cache_rows=[dict(index=x['index'],row_sha256=x['row_sha256']) for x in audit['selected_cache_entries']],lmdb_path=prior['lmdb_path'],lmdb_identity=prior['lmdb_identity'],output=BANK_REL,caps=dict(wall_seconds=60,rss_bytes=1<<30,encoded_export_bytes=32<<20),known_prefix_frames=20,commit_frames=10,lookahead_frames=4,tolerances=dict(rotation_deg=1e-4,face_abs=1e-6,audio_abs=1e-7),selection_changed=False,model_calls=0,cuda_calls=0,optimizer_updates=0,sealed_generated_outputs_read=False,validation_bank_prepared=False,GPU_execution_ready=False,training_admission='NO_GO',never_seen_or_independent_test_claim=False,automatic_retries=0)
    print(json.dumps(dict(status='PREPARED_FIXED_OPEN_VAL_CPU_BANK_PROTOCOL',binding=write('protocol_v1.json',p),clips=[x['clip'] for x in p['clips']],protected_files=len(protected))))
def worker():
    p=load(NS+'/protocol_v1.json');started=float(os.environ['DIFFSHEG_CPU_STARTED_MONOTONIC']);assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert BANK_OUT.is_dir() and p['output']==BANK_REL
    import psutil
    me=psutil.Process();peak=0
    ancestry=me.parents();owner_pid=int(os.environ['DIFFSHEG_CPU_OWNER_PID'])
    assert len(ancestry)>=2 and ancestry[1].pid==owner_pid and Path(ancestry[0].exe()).resolve()==(ROOT/'.venv/Scripts/python.exe').resolve()
    assert ancestry[0].create_time()<=me.create_time() and ancestry[1].create_time()<=ancestry[0].create_time()
    launch_identity=dict(worker_pid=me.pid,redirector_pid=ancestry[0].pid,redirector_exe=ancestry[0].exe(),supervisor_pid=owner_pid,worker_create_time=me.create_time(),redirector_create_time=ancestry[0].create_time(),supervisor_create_time=ancestry[1].create_time())
    def check():
        nonlocal peak
        assert time.monotonic()-started<60 and not (BANK_OUT/'STOP.json').exists()
        peak=max(peak,me.memory_info().rss);assert peak<1<<30
    protocol_snapshot=r.snapshot(NS+'/protocol_v1.json',check)
    for x in p['inputs']+p['sources']:r.verify(x,check)
    assert r.identity(r.plain(ROOT/p['lmdb_path']))==p['lmdb_identity']
    import numpy as np,lmdb,torch,soundfile as sf
    from scipy.spatial.transform import Rotation
    helper=module('e175_frozen_raw_readers','assets/prepare_development_condition_bank_v1.py')
    core=module('e175_frozen_bank_core','assets/development_condition_bank_v1.py')
    if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
    from utils.audio_conditioning import resize_hubert_tokens
    from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_CHANNELS
    from utils.deployment_contract import FACIAL_CHANNELS
    torch.set_num_threads(1);torch.set_num_interop_threads(1);check()
    inputs={x['binding']['path']:x for x in p['inputs']};expected={x['index']:x['row_sha256'] for x in p['expected_cache_rows']}
    stats={}
    for key,name in dict(aa_mean='axis_angle_mean.npy',aa_std='axis_angle_std.npy',face_mean='facial52/json_mean.npy',face_std='facial52/json_std.npy').items():
        x=np.load(ROOT/BASE/'train'/name,allow_pickle=False);assert x.dtype==np.float32
        stats[key]=np.maximum(x,np.float32(.01)) if key=='aa_std' else x
        original=np.load(ROOT/OFFICIAL/name,allow_pickle=False);assert original.dtype==np.float64;stats['official_'+key]=original
    prepared={key:[] for key in ('audio','mel','hubert','speaker','target')};entries=[]
    env=lmdb.open(str((ROOT/p['lmdb_path']).parent),readonly=True,lock=False,create=False,readahead=False,max_readers=1)
    try:
        with env.begin(write=False) as txn:
            assert txn.stat()['entries']==4609;txn_id=txn.id()
            for clip in p['clips']:
                windows={key:[] for key in prepared}
                for wi,index in enumerate(clip['window_indices']):
                    check();payload=txn.get(f'{index:05d}'.encode('ascii'));assert hashlib.sha256(payload).hexdigest()==expected[index]
                    row=helper.cache_row(payload,clip['speaker'],np)
                    path=BASE+f'/val/aud_feat_cache/hubert_large_ls960_ft/{index:05d}.npy';feature=np.load(ROOT/path,allow_pickle=False)
                    assert feature.shape==(113,1024) and feature.dtype==np.float32 and np.isfinite(feature).all()
                    resized=resize_hubert_tokens(torch.from_numpy(feature),34);assert resized.device.type=='cpu' and not resized.requires_grad
                    resized=resized.numpy().copy()
                    for key,value in dict(audio=row[2].astype(np.float32),mel=row[3].astype(np.float32),hubert=resized,speaker=row[8].astype(np.int32),target=np.concatenate((row[1],row[4]),axis=-1).astype(np.float32)).items():windows[key].append(value)
                    entries.append(dict(clip=clip['clip'],window_index=wi,cache_index=index,source_frame15=100+10*wi,row_sha256=expected[index],original_hubert=inputs[path]['binding'],resized_hubert_sha256=hashlib.sha256(resized.tobytes()).hexdigest()))
                for key in prepared:prepared[key].append(np.stack(windows[key]))
    finally:env.close()
    bank=dict(stats);bank.update({key:np.stack(value) for key,value in prepared.items()})
    bank['target_joined']=np.concatenate([bank['target'][:,0]]+[bank['target'][:,wi,24:34] for wi in range(1,16)],axis=1)
    poses=[];faces=[];raw_audits=[]
    for ci,clip in enumerate(p['clips']):
        paths=clip['raw_sources'];pose,motion=helper.raw_bvh_gt(ROOT/paths['bvh'],np,Rotation,CANONICAL_SPINE_NECK_141_CHANNELS,clip['source_metadata'],check);face,facial=helper.raw_face_gt(ROOT/paths['face'],np,FACIAL_CHANNELS,check)
        wav,rate=sf.read(ROOT/paths['wave'],dtype='float32');assert rate==16000 and wav.ndim==1 and np.isfinite(wav).all() and len(wav)==clip['source_metadata']['audio_samples']
        errors=[]
        for wi in range(16):
            offset=(100+10*wi)*16000//15;crop=wav[offset:offset+36266];assert crop.shape==(36266,)
            error=float(np.max(np.abs(crop.astype(np.float64)-bank['audio'][ci,wi].astype(np.float64))));assert error<=p['tolerances']['audio_abs'];errors.append(error)
        poses.append(pose);faces.append(face);raw_audits.append(dict(clip=clip['clip'],motion_alignment=motion,facial_alignment=facial,audio_source_max_abs_errors=errors));check()
    bank['raw_gt_axis_angle']=np.stack(poses);bank['raw_gt_face']=np.stack(faces)
    audit=core.validate_bank(bank,p['clips']);check()
    for x in p['inputs']+p['sources']:r.verify(x,check)
    assert r.identity(r.plain(ROOT/p['lmdb_path']))==p['lmdb_identity']
    buf=io.BytesIO();np.savez_compressed(buf,**bank);encoded=buf.getvalue();assert len(encoded)<31<<20
    bank_dir=BANK_OUT/'bank';bank_dir.mkdir();bank_binding=helper.publish(bank_dir/'inputs.npz',encoded,check)
    # Validate the published bytes and all16 fields, not only in-memory inputs.
    with np.load(bank_dir/'inputs.npz',allow_pickle=False) as z:
        assert set(z.files)==set(bank)
        for key,value in bank.items():assert core.bitwise_equal(z[key],value)
    card=dict(launch_identity=launch_identity,status='COMPLETE_CPU_OPEN_VAL_BANK_VALUES_PREPARED',schema=p['schema'],protocol_binding=protocol_snapshot['binding'],bank_binding=bank_binding,clips=p['clips'],entries=entries,array_audit=audit,raw_source_alignment=raw_audits,input_snapshots=p['inputs'],source_snapshots=p['sources'],lmdb_transaction_id=txn_id,lmdb_identity_unchanged=True,full_database_sha256_verified=False,source_scope='fixed64 selected rows and原始736GT帧; no whole-cache producer identity claim',hubert_resize=dict(method='utils.audio_conditioning.resize_hubert_tokens',device='cpu',input_tokens=113,output_frames=34,mode='linear',align_corners=True,learned_encoder_calls=0,raw_features_reencoded=False),serialized16_fields_bitwise_equal=True,GT_arrays_for_scoring_only=True,GT_prefixes_authorized_for_generation=False,validation_bank_prepared=True,GPU_execution_ready=False,model_calls=0,cuda_calls=0,optimizer_updates=0,checkpoint_deserialized=False,generated_or_sealed_outputs_read=False,never_seen_or_independent_test_claim=False,missing_historical_paths_restored=False,independent_review=False,torch_imported_for_CPU_interpolation_only=True,cooperative_peak_rss_bytes=peak,elapsed_seconds_before_publication=time.monotonic()-started,automatic_retries=0,training_admission='NO_GO')
    card_binding=helper.publish(bank_dir/'data_card.json',helper.encode_json(card),check)
    r.verify(protocol_snapshot,check)
    for x in p['inputs']+p['sources']:r.verify(x,check)
    assert r.identity(r.plain(ROOT/p['lmdb_path']))==p['lmdb_identity']
    completion=dict(status='COMPLETE_CPU_OPEN_VAL_BANK_PREPARATION',bank_binding=bank_binding,data_card_binding=card_binding,protocol_binding=protocol_snapshot['binding'],serialized16_fields_bitwise_equal=True,input_bindings_unchanged=True,validation_bank_prepared=True,GPU_execution_ready=False,model_calls=0,cuda_calls=0,optimizer_updates=0,independent_review=False,training_admission='NO_GO')
    helper.publish(bank_dir/'completion.json',helper.encode_json(completion),check);check()
    print(json.dumps(dict(status=completion['status'],bank=bank_binding,seconds=time.monotonic()-started,peak_rss_bytes=peak)))
def run():
    r.framework_free();p=load(NS+'/protocol_v1.json');assert not (OUT/'run_consumed_v1.json').exists() and not BANK_OUT.exists()
    for x in p['sources']+p['inputs']:r.verify(x)
    write('run_consumed_v1.json',dict(attempts=1,parent_pid=os.getpid(),automatic_retries=0))
    if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
    from assets.development_condition_bank_supervisor_v1 import supervise
    cmd=[str(ROOT/'.venv/Scripts/python.exe'),'-I','-B','-X','utf8',str(ROOT/SOURCE),'--worker']
    receipt=supervise(cmd,str(BANK_OUT),wall_seconds=60,rss_bytes=1<<30,export_bytes=32<<20)
    write('actual_parent_outcome_v1.json',dict(status=receipt['status'],completed=receipt['completed'],cleanup_verified=receipt['cleanup_verified'],worker_returncode=receipt['worker_returncode'],supervisor_binding=r.snapshot(BANK_REL+'/supervisor_receipt.json')['binding'],validation_bank_prepared=receipt['completed'],GPU_execution_ready=False,model_calls=0,cuda_calls=0,optimizer_updates=0))
    print(json.dumps(dict(status=receipt['status'],completed=receipt['completed'],cleanup_verified=receipt['cleanup_verified'],seconds=receipt['elapsed_seconds_before_terminal_seal'],peak_tree_rss=receipt['process_tree_peak_rss_bytes'],stop_reason=receipt['stop_reason'])));return 0 if receipt['completed'] else 1
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
    else:raise ValueError('Explicit prepare, run or owned worker mode required')
