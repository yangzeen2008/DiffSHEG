"""Resumable, hash-verified read-only download of bound train/val cache payloads."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path,PurePosixPath
import shlex
import shutil
import threading
import tarfile
import time
import traceback
import paramiko

import server_root_motion_session as session

ROOT=Path(__file__).resolve().parents[1]
CACHE='beat_4english_15_141_sync_v3_principal_v4'
BASE=ROOT/'data/BEAT/beat_cache'
STAGING=BASE/(CACHE+'.incoming-local')
DEST=BASE/CACHE
EVIDENCE=ROOT/'bvh_output/root_motion_validation/local_v5_probe'
REMOTE=f'/root/DiffSHEG/data/BEAT/beat_cache/{CACHE}'
RANGE_BYTES=256*1024**2


def copy_exact(source,out,size,on_block=lambda block:None):
    """Bound memory, reject short/oversized streams; partial bytes remain resumable."""
    remaining=size
    while remaining:
        block=source.read(min(4*1024**2,remaining))
        if not block:raise EOFError('Source stream ended before requested byte range')
        if len(block)>remaining:raise RuntimeError('Oversized source response')
        out.write(block);on_block(block);remaining-=len(block)
    if source.read(1):raise RuntimeError('Source exceeded requested byte range')


def event(kind,**fields):
    EVIDENCE.mkdir(parents=True,exist_ok=True)
    value={'time':time.strftime('%Y-%m-%dT%H:%M:%S'),'event':kind,**fields}
    with (EVIDENCE/'full_cache_transfer_events.jsonl').open('a',encoding='utf-8') as log:
        log.write(json.dumps(value)+'\n')
    print(json.dumps(value),flush=True)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def local_target(relative):
    p=PurePosixPath(relative)
    if p.is_absolute() or any(x in ('..','.') or ':' in x or '\\' in x for x in p.parts):
        raise ValueError('Unsafe cache path')
    path=STAGING.joinpath(*p.parts)
    if not path.resolve().is_relative_to(STAGING.resolve()):
        raise ValueError('Cache target escapes staging')
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,required=True)
    args=parser.parse_args()
    if DEST.exists():raise FileExistsError('Final cache exists; audit instead of overwriting')
    client=session.connect(args.port)
    try:
        active=session.remote.run(client,"pgrep -af '[p]ython.*runner.py|[p]reprocess_beat.py|[b]uild_hubert_cache.py' || true").strip()
        if active:raise RuntimeError('Source cache may be active; no download started')
        inventory_path=EVIDENCE/'full_cache_inventory.json'
        if inventory_path.exists():
            inventory=json.loads(inventory_path.read_text())
            print('Reusing hashed inventory; every received payload will be verified',flush=True)
        else:
            code='''import hashlib,json
from pathlib import Path
root=Path(REMOTE_ROOT)
records=[]
for split in ('train','val'):
 for p in sorted((root/split).rglob('*')):
  if not p.is_file() or p.name=='lock.mdb':continue
  rel=p.relative_to(root)
  selected=('bvh_rot_cache_len34_stride10' in rel.parts or 'aud_feat_cache' in rel.parts
    or p.name.endswith('manifest.json') or p.name.endswith('_mean.npy') or p.name.endswith('_std.npy'))
  if not selected:continue
  h=hashlib.sha256()
  with p.open('rb') as f:
   for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
  stat=p.stat()
  records.append({'path':rel.as_posix(),'bytes':stat.st_size,'mtime':int(stat.st_mtime),'sha256':h.hexdigest()})
print(json.dumps({'cache':CACHE_NAME,'files':records,'bytes':sum(x['bytes'] for x in records)}))
'''.replace('REMOTE_ROOT',repr(REMOTE)).replace('CACHE_NAME',repr(CACHE))
            print('Hashing source train/val payloads (read-only, no archive created)',flush=True)
            inventory=json.loads(session.remote.run(client,session.remote.environment('python -c '+shlex.quote(code)),timeout=600))
            EVIDENCE.mkdir(parents=True,exist_ok=True)
            inventory_path.write_text(json.dumps(inventory,indent=2),encoding='utf-8')
        assert inventory['cache']==CACHE
        entries=inventory['files']
        if len({x['path'] for x in entries})!=len(entries):raise ValueError('Duplicate inventory path')
        for entry in entries:local_target(entry['path'])
        if shutil.disk_usage(BASE).free < inventory['bytes']+20*1024**3:
            raise RuntimeError('Insufficient free disk plus safety reserve')
        reference=json.loads((EVIDENCE/'bundle_manifest.json').read_text())
        index={x['path']:x for x in entries}
        for name,value in reference['statistics_sha256'].items():
            assert index['train/'+name]['sha256']==value,'Statistics identity mismatch'
        with client.open_sftp() as sf:
            for split in ('train','val'):
                for sub,label in [('bvh_rot_cache_len34_stride10/motion_manifest.json','motion'),
                                  ('aud_feat_cache/hubert_large_ls960_ft/manifest.json','hubert')]:
                    with sf.open(REMOTE+'/'+split+'/'+sub) as f:payload=f.read()
                    assert hashlib.sha256(payload).hexdigest()==index[split+'/'+sub]['sha256']
                    assert json.loads(payload)==reference['splits'][split][label]
        STAGING.mkdir(parents=True,exist_ok=True)
        progress={'verified_files':0,'verified_bytes':0,'transferred_bytes':0,'total_bytes':inventory['bytes'],'total_files':len(entries)}
        lock=threading.Lock()
        verified=set()
        last=[0.]
        started=time.monotonic()
        def show(force=False):
            now=time.monotonic()
            if force or now-last[0]>20:
                last[0]=now
                data={**progress,'seconds':round(now-started,1)}
                print(json.dumps(data),flush=True)
                (EVIDENCE/'full_cache_download_progress.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
        show(True)
        def mark(entry):
            with lock:
                if entry['path'] not in verified:
                    verified.add(entry['path'])
                    progress['verified_files']+=1;progress['verified_bytes']+=entry['bytes'];show()
        def received(block):
            with lock:
                progress['transferred_bytes']+=len(block);show()
        # Bounded raw SSH ranges avoid whole-LMDB SFTP prefetch buffering.
        # Each range uses a fresh connection; server files are only read.
        def worker(items):
            for entry in items:
                    target=local_target(entry['path'])
                    target.parent.mkdir(parents=True,exist_ok=True)
                    if target.exists():
                        if target.stat().st_size!=entry['bytes'] or digest(target)!=entry['sha256']:
                            raise RuntimeError('Existing staged file differs; preserved: '+entry['path'])
                    else:
                        partial=target.with_name(target.name+'.part')
                        offset=partial.stat().st_size if partial.exists() else 0
                        if offset>entry['bytes']:raise RuntimeError('Oversized partial file preserved')
                        while offset<entry['bytes']:
                            for attempt in range(1,4):
                                offset=partial.stat().st_size if partial.exists() else 0
                                count=min(RANGE_BYTES,entry['bytes']-offset)
                                if not count:break
                                try:
                                    with session.remote.connect(args.port) as source_client:
                                        with source_client.open_sftp() as sf:
                                            st=sf.stat(REMOTE+'/'+entry['path'])
                                        if st.st_size!=entry['bytes'] or int(st.st_mtime)!=entry['mtime']:
                                            raise RuntimeError('Source identity changed')
                                        command='dd if='+shlex.quote(REMOTE+'/'+entry['path'])+f' bs=4M iflag=skip_bytes,count_bytes skip={offset} count={count} status=none'
                                        _,stdout,stderr=source_client.exec_command(command,timeout=60)
                                        with partial.open('ab') as out:copy_exact(stdout,out,count,received)
                                        error=stderr.read().decode(errors='replace')
                                        if stdout.channel.recv_exit_status()!=0:raise RuntimeError('Source range failed: '+error)
                                    offset=partial.stat().st_size
                                    event('RANGE_COMPLETE',path=entry['path'],offset=offset)
                                    break
                                except (OSError,EOFError,paramiko.SSHException) as error:
                                    event('RANGE_RETRY',path=entry['path'],attempt=attempt,error=str(error))
                                    if attempt==3:raise
                                    time.sleep(2*attempt)
                        if partial.stat().st_size!=entry['bytes'] or digest(partial)!=entry['sha256']:
                            raise RuntimeError('SHA mismatch; partial preserved: '+entry['path'])
                        partial.rename(target)
                    mark(entry)
        def stream_chunk(items):
            missing=[]
            for entry in items:
                path=local_target(entry['path'])
                if path.exists():
                    if path.stat().st_size!=entry['bytes'] or digest(path)!=entry['sha256']:
                        raise RuntimeError('Existing staged payload differs; preserved')
                    mark(entry)
                else:missing.append(entry)
            if not missing:return
            expected={x['path']:x for x in missing}
            command='tar --create --dereference --no-recursion --format=ustar -C '+shlex.quote(REMOTE)+' -- '+shlex.join(list(expected))
            # Separate bounded connections avoid multiplexed channel-close/rekey
            # contention. Rekey and authentication security settings are unchanged.
            with session.remote.connect(args.port) as source_client:
                _,stdout,stderr=source_client.exec_command(command,timeout=180)
                seen=set()
                with tarfile.open(fileobj=stdout,mode='r|',bufsize=1024**2) as archive:
                    for member in archive:
                        if member.name not in expected or member.name in seen or not member.isfile():
                            raise RuntimeError('Unexpected tar member; no extraction performed')
                        entry=expected[member.name]
                        if member.size!=entry['bytes']:raise RuntimeError('Source size changed')
                        target=local_target(member.name)
                        target.parent.mkdir(parents=True,exist_ok=True)
                        partial=target.with_name(target.name+'.part')
                        h=hashlib.sha256()
                        # Restart only our incomplete staging member, not completed files.
                        with archive.extractfile(member) as source,partial.open('wb') as out:
                            for block in iter(lambda:source.read(1024**2),b''):
                                out.write(block);h.update(block)
                                received(block)
                        if h.hexdigest()!=entry['sha256']:raise RuntimeError('Tar payload SHA mismatch; partial preserved')
                        partial.rename(target);seen.add(member.name)
                        mark(entry)
                error=stderr.read().decode(errors='replace')
                if stdout.channel.recv_exit_status()!=0 or seen!=set(expected):raise RuntimeError('Incomplete source stream: '+error)
        def bounded_stream(items):
            for attempt in range(1,4):
                try:return stream_chunk(items)
                except (OSError,EOFError,paramiko.SSHException) as error:
                    event('SMALL_STREAM_RETRY',attempt=attempt,error=str(error))
                    if attempt==3:raise
                    time.sleep(2*attempt)
        # Large LMDBs retain byte-range resume. Small files share a tar stream,
        # without creating any archive or writing to disk on the server.
        entries=sorted(entries,key=lambda x:x['bytes'],reverse=True)
        large=[x for x in entries if x['bytes']>=8*1024**2]
        small=[x for x in entries if x['bytes']<8*1024**2]
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(worker,[entry]) for entry in large]
            futures += [pool.submit(bounded_stream,small[i:i+128]) for i in range(0,len(small),128)]
            for future in as_completed(futures):future.result()
        assert progress['verified_files']==len(entries)
        assert progress['verified_bytes']==inventory['bytes']
        STAGING.rename(DEST)
        result={**progress,'seconds':time.monotonic()-started,'status':'HASH_VERIFIED',
                'inventory_sha256':digest(inventory_path),'local_cache':str(DEST),'server_writes':False,
                'raw_sources_copied':False,'training_started':False}
        (EVIDENCE/'full_cache_download_complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result),flush=True)
    finally:client.close()


if __name__=='__main__':
    try:main()
    except Exception as error:
        event('TRANSFER_FAILED',error=str(error),traceback=traceback.format_exc())
        raise
