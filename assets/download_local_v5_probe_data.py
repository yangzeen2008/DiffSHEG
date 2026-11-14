"""Read-only CPU export from the no-GPU server; bounded local diagnostic bundle."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shlex

import numpy as np
import server_root_motion_session as session

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'bvh_output/root_motion_validation/local_v5_probe'
CACHE = 'beat_4english_15_141_sync_v3_principal_v4'
INDICES = {'train':[i for start in (0,1000,10000,30000) for i in range(start,start+4)],
           'val':[i for start in (0,2000) for i in range(start,start+4)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,required=True)
    args = parser.parse_args()
    if (OUT/'samples.npz').exists():
        raise FileExistsError('Existing local bundle preserved')
    code = '''import hashlib,io,json,lmdb,pickle,sys
from pathlib import Path
import numpy as np
root=Path('data/BEAT/beat_cache/CACHE_NAME')
indices=INDICES_JSON
arrays={}
manifest={'cache':'CACHE_NAME','indices':indices,'splits':{},'samples':[],'statistics_sha256':{}}
for name in ('axis_angle_mean.npy','axis_angle_std.npy','facial52/json_mean.npy','facial52/json_std.npy'):
 p=root/'train'/name
 manifest['statistics_sha256'][name]=hashlib.sha256(p.read_bytes()).hexdigest()
 arrays['stats__'+name.replace('/','__')]=np.load(p,allow_pickle=False)
manifest['axis_angle_stats_manifest']=json.loads((root/'train/axis_angle_stats_manifest.json').read_text())
for split,ids in indices.items():
 base=root/split
 motion=json.loads((base/'bvh_rot_cache_len34_stride10/motion_manifest.json').read_text())
 hubert=json.loads((base/'aud_feat_cache/hubert_large_ls960_ft/manifest.json').read_text())
 temporal=json.loads((base/'temporal_alignment_manifest.json').read_text())
 assert motion['cache_version']==4
 assert hubert['source_motion_cache_id']==motion['cache_id']
 assert motion['temporal_manifest_id']==temporal['manifest_id']
 manifest['splits'][split]={'motion':motion,'hubert':hubert,'temporal_manifest_id':temporal['manifest_id']}
 env=lmdb.open(str(base/'bvh_rot_cache_len34_stride10'),readonly=True,lock=False,readahead=False,max_readers=32)
 try:
  with env.begin(write=False) as txn:
   for idx in ids:
    key=f'{idx:05d}'
    raw=txn.get(key.encode())
    assert raw is not None,(split,key)
    values=pickle.loads(raw)
    assert len(values)==9
    prefix=split+'__'+key+'__'
    shape={}
    for label,value in zip(('pose','pose_axis_angle','audio','mel','facial','word','emo','sem','vid'),values):
     value=np.asarray(value)
     assert value.dtype.kind in 'fiu' and np.isfinite(value).all(),(split,key,label)
     arrays[prefix+label]=value
     shape[label]=list(value.shape)
    hp=base/'aud_feat_cache/hubert_large_ls960_ft'/f'{key}.npy'
    feature=np.load(hp,allow_pickle=False)
    assert np.isfinite(feature).all()
    arrays[prefix+'hubert']=feature
    shape['hubert']=list(feature.shape)
    manifest['samples'].append({'split':split,'index':idx,'lmdb_value_sha256':hashlib.sha256(raw).hexdigest(),
      'hubert_sha256':hashlib.sha256(hp.read_bytes()).hexdigest(),'shapes':shape})
 finally:env.close()
arrays['manifest']=np.frombuffer(json.dumps(manifest).encode(),dtype=np.uint8)
buffer=io.BytesIO()
np.savez_compressed(buffer,**arrays)
sys.stdout.buffer.write(buffer.getvalue())
'''.replace('CACHE_NAME',CACHE).replace('INDICES_JSON',repr(INDICES))
    client = session.connect(args.port)
    try:
        active = session.remote.run(client,"pgrep -af '[p]ython.*runner.py|[p]reprocess_beat.py|[b]uild_hubert_cache.py' || true").strip()
        if active:
            raise RuntimeError('Server data may be in active use; inspect before export')
        _,stdout,stderr = client.exec_command(session.remote.environment('python -c '+shlex.quote(code)),timeout=180)
        payload,error = stdout.read(),stderr.read().decode(errors='replace')
        if stdout.channel.recv_exit_status()!=0:
            raise RuntimeError(error)
        with np.load(io.BytesIO(payload),allow_pickle=False) as bundle:
            manifest = json.loads(bundle['manifest'].tobytes())
            assert len(manifest['samples'])==24 and manifest['indices']==INDICES
        # Validate server statistics against the previously checkpoint-bound local evidence.
        stats = ROOT/'bvh_output/root_motion_validation/principal_v4/metadata/train'
        for name,digest in manifest['statistics_sha256'].items():
            if hashlib.sha256((stats/name).read_bytes()).hexdigest()!=digest:
                raise RuntimeError('Server/local statistics identity mismatch: '+name)
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/'samples.npz').write_bytes(payload)
        (OUT/'bundle_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        result = {'bundle_sha256':hashlib.sha256(payload).hexdigest(),'bytes':len(payload),
                  'counts':{k:len(v) for k,v in INDICES.items()},'server_writes':False,
                  'statistics_match_local_checkpoint_metadata':True}
        (OUT/'download.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result,indent=2))
    finally:
        client.close()


if __name__=='__main__':
    main()
