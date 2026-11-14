"""Recover the original 9-field loader inputs for exactly the fixed64 train rows."""
from pathlib import Path
import hashlib
import json
import pickle
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
NS=ROOT/'logs/e263_training_inference_contract_20261013_r2'
CARD='bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/data_card.json'


def binding(path):
    path=Path(path)
    if not path.is_absolute(): path=ROOT/path
    raw=path.read_bytes()
    return dict(path=path.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def require(value,message):
    if not value: raise RuntimeError(message)


def save(name,value):
    target=NS/name
    require(not target.exists(),'No overwrite')
    target.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf8')


def prepare():
    card=json.loads((ROOT/CARD).read_bytes())
    manifest=Path(card['lmdb']['path']).parent/'motion_manifest.json'
    original=card['input_bindings'][manifest.as_posix()]
    require(binding(manifest)==original,'Original manifest binding')
    selected=[dict(cache_index=x['cache_index'],source_index=x['source_index'],window_index=x['window_index'],
        row_sha256=x['row_sha256'],row_bytes=x['row_bytes'],row_fields=x['row_fields']) for x in card['entries']]
    require(len(selected)==64,'Original64 selections')
    save('train_fields_protocol_v1.json',dict(status='FROZEN_EXACT64_TRAIN_ROW_RECOVERY',
        materials=[binding(CARD),binding('assets/complete_e263_train_fields_v1.py'),binding(manifest),
            card['bank'],binding(NS/'audit_v1.json'),binding('datasets/beat.py')],
        lmdb=card['lmdb'],selected=selected,read_only=True,model_calls=0,cuda_calls=0,optimizer_updates=0,
        checkpoint_deserialization=False,full_database_sha256_verified=False,
        scope='Exact selected cached payload hashes; no raw semantic annotation reconstruction claim',
        observed_seconds_budget=30,observed_RSS_bytes=1<<30,OS_hard_limit_claim=False,training_authorized=False))
    print('FROZEN_E263_EXACT_TRAIN_FIELD_RECOVERY')


def recover():
    start=time.monotonic()
    import numpy as np
    import lmdb
    import psutil
    p=json.loads((NS/'train_fields_protocol_v1.json').read_bytes())
    for row in p['materials']: require(binding(row['path'])==row,'Original material unchanged')
    card=json.loads((ROOT/CARD).read_bytes())
    database=ROOT/p['lmdb']['path']
    file_before=database.stat()
    require(file_before.st_size==p['lmdb']['file_stat_after']['bytes'] and file_before.st_mtime_ns==p['lmdb']['file_stat_after']['mtime_ns'],'Original database stat')
    with np.load(ROOT/card['bank']['path'],allow_pickle=False) as z:
        bank={k:z[k].copy() for k in ('target','audio','mel','speaker')}
    fields={k:[] for k in ('pose','word','emo','sem')}
    rows=[]; peak=0
    environment=lmdb.open(str(database.parent),readonly=True,lock=False,readahead=False,meminit=False,create=False,max_readers=1)
    try:
        with environment.begin(write=False) as txn:
            require(txn.id()==p['lmdb']['transaction_id'],'Original read transaction ID')
            for row in p['selected']:
                value=txn.get(('{:05}'.format(row['cache_index'])).encode('ascii'))
                require(value is not None and len(value)==row['row_bytes'] and hashlib.sha256(value).hexdigest()==row['row_sha256'],'Selected original payload identity before deserialization')
                sample=pickle.loads(value)
                require(len(sample)==9,'Original9-field format')
                for field,metadata in zip(sample,row['row_fields']):
                    require(list(field.shape)==metadata['shape'] and str(field.dtype)==metadata['dtype'],'Original stored dtype and shape')
                ci,wi=row['source_index'],row['window_index']
                pose,aa,audio,mel,face,word,emo,sem,vid=sample
                require(np.array_equal(np.concatenate((aa.astype(np.float32),face.astype(np.float32)),axis=-1),bank['target'][ci,wi]),'Original loader motion exactly matches existing bank')
                require(np.array_equal(audio.astype(np.float32),bank['audio'][ci,wi]) and np.array_equal(mel.astype(np.float32),bank['mel'][ci,wi]),'Actual audio and Mel identity')
                require(np.array_equal(vid.astype(np.int32),bank['speaker'][ci,wi]),'Actual speaker identity')
                converted={'pose':pose.astype(np.float32),'word':word.astype(np.int32), 'emo':emo.astype(np.int32), 'sem':sem.astype(np.float32)}
                for key,field in converted.items():
                    require(np.isfinite(field).all(),'Finite supplemental fields')
                    fields[key].append(field)
                rows.append(dict(cache_index=row['cache_index'],source_index=ci,window_index=wi,
                    payload_sha256=row['row_sha256'],existing_bank_fields_bitwise_equal=True,
                    sem_float32_sha256=hashlib.sha256(converted['sem'].tobytes()).hexdigest()))
                peak=max(peak,psutil.Process().memory_info().rss)
                require(time.monotonic()-start < p['observed_seconds_budget'] and peak < p['observed_RSS_bytes'],'Observed CPU recovery budget')
    finally:
        environment.close()
    for key,values in fields.items(): fields[key]=np.stack(values).reshape((4,16)+values[0].shape)
    require(fields['sem'].shape==(4,16,34) and (fields['sem']+1>0).all(),'Actual34-frame positive semantic multipliers')
    target=NS/'train_supplement_v1.npz'
    require(not target.exists(),'Separate output; never rewrite original bank')
    np.savez_compressed(target,**fields)
    with np.load(target,allow_pickle=False) as z:
        require(all(np.array_equal(z[k],v) for k,v in fields.items()),'Supplement publication exact roundtrip')
    # A second mmap read verifies every published sem slice against the raw selected source.
    env=lmdb.open(str(database.parent),readonly=True,lock=False,readahead=False,meminit=False,create=False,max_readers=1)
    try:
        with env.begin(write=False) as txn:
            require(txn.id()==p['lmdb']['transaction_id'],'Review transaction unchanged')
            for row in p['selected']:
                raw=txn.get(('{:05}'.format(row['cache_index'])).encode('ascii'))
                require(hashlib.sha256(raw).hexdigest()==row['row_sha256'],'Review payload SHA')
                sample=pickle.loads(raw)
                ci,wi=row['source_index'],row['window_index']
                for key,index,dtype in [('pose',0,np.float32),('word',5,np.int32),('emo',6,np.int32),('sem',7,np.float32)]:
                    require(np.array_equal(fields[key][ci,wi],sample[index].astype(dtype)),'Second source-to-published field equality')
    finally: env.close()
    file_after=database.stat()
    require((file_before.st_size,file_before.st_mtime_ns)==(file_after.st_size,file_after.st_mtime_ns),'Database not rewritten')
    for row in p['materials']: require(binding(row['path'])==row,'Materials still bound')
    semantic=fields['sem'];multiplier=semantic+1
    save('train_fields_receipt_v1.json',dict(status='PASS_EXACT64_ORIGINAL_TRAIN_FIELDS_RECOVERED',
        protocol_binding=binding(NS/'train_fields_protocol_v1.json'), supplement_binding=binding(target),
        shapes={k:list(v.shape) for k,v in fields.items()}, dtypes={k:str(v.dtype) for k,v in fields.items()},
        rows=rows,second_source_read_all4_fields_bitwise_equal=True, existing_bank_untouched=True,
        sem_min=float(semantic.min()),sem_max=float(semantic.max()),sem_nonzero_frames=int(np.count_nonzero(semantic)),
        sem_frames=semantic.size,semantic_multiplier_min=float(multiplier.min()),semantic_multiplier_max=float(multiplier.max()),
        identity_scope=p['scope'],full_database_sha256_verified=False, cache_read_only=True,
        input_gap='Original9-field bank assembly now possible; full trainer/network loss not executed',
        elapsed_seconds=time.monotonic()-start,peak_observed_RSS_bytes=peak,OS_hard_limit_claim=False,
        learned_network_calls=0,cuda_calls=0,optimizer_updates=0,training_authorized=False,independent_review=False))
    print(json.dumps(dict(status='PASS_EXACT64_TRAIN_FIELDS',sem_nonzero_frames=int(np.count_nonzero(semantic)),
        sem_frames=semantic.size,sem_min=float(semantic.min()),sem_max=float(semantic.max()),elapsed_seconds=time.monotonic()-start)))


if __name__=='__main__':
    require(len(sys.argv)==2 and sys.argv[1] in ('--prepare','--recover'),'Use --prepare or --recover')
    prepare() if sys.argv[1]=='--prepare' else recover()
