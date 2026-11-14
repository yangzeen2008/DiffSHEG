"""Independent selected-input/source/output byte and exit observer; no arrays decoded."""
import hashlib,json,os,sys,time
from pathlib import Path

def main():
    import ctypes,socket
    user=ctypes.create_unicode_buffer(256);size=ctypes.c_ulong(256)
    assert ctypes.windll.advapi32.GetUserNameW(user,ctypes.byref(size))
    assert socket.gethostname()=='WIN-V3J7UIJ7742' and user.value=='Administrator'
    import psutil,lmdb
    payload=json.loads(Path(sys.argv[1]).read_text('utf-8'));began=time.monotonic()
    me=psutil.Process();claim=dict(nonce=payload['nonce'],identity=dict(pid=me.pid,create_time=me.create_time()))
    cp=Path(payload['root'])/'.lan-runtime/recording_memory_increment_v3/observer_claim.json'
    with cp.open('x',encoding='utf-8') as f:json.dump(claim,f)
    def h(b):return hashlib.sha256(b).hexdigest()
    def check():assert time.monotonic()-began<25 and psutil.Process().memory_info().rss<4<<30
    exits=[]
    for ident in payload['identities']:
        if ident is None:raise RuntimeError('Unknown identity')
        try:alive=abs(psutil.Process(ident['pid']).create_time()-ident['create_time'])<1e-4
        except psutil.NoSuchProcess:alive=False
        assert not alive,ident;exits.append(dict(**ident,matching_identity_alive=False))
    root=Path(payload['root']);plan=json.loads((root/payload['plan_relative']).read_text('utf-8'))
    source_checks=[]
    for rel,expected in plan['source_bindings'].items():
        b=(root/rel).read_bytes();assert h(b)==expected;source_checks.append(dict(path=str(root/rel),sha256=h(b),bytes=len(b)))
    for b in plan['metadata_bindings']:
        raw=Path(b['path']).read_bytes();assert len(raw)==b['bytes'] and h(raw)==b['sha256']
    run=root/'logs/c010_recording_memory_increment_real_LAN_20261109_once_v3'
    data=json.loads((run/'data_identity_and_inputs.json').read_text('utf-8'));count=0
    env=lmdb.open(plan['lmdb_path'],readonly=True,lock=False,readahead=False,max_readers=32)
    try:
        with env.begin(write=False) as txn:
            for b in data['records']:
                check();raw=txn.get(f"{b['index']:05d}".encode());assert raw is not None
                count+=len(raw);assert len(raw)==b['bytes'] and h(raw)==b['sha256']
    finally:env.close()
    for b in data['hubert']:
        check();raw=Path(b['path']).read_bytes();count+=len(raw)
        assert len(raw)==b['bytes'] and h(raw)==b['sha256']
    assert count==data['logical_payload_bytes'] and 2*count<=1<<30
    manifest=json.loads((run/'output_manifest.json').read_text('utf-8'));outputs=[]
    for b in manifest['files']:
        check();q=Path(b['path']);assert q.parent==run and q.stat().st_size<=16<<20
        raw=q.read_bytes();assert len(raw)==b['bytes'] and h(raw)==b['sha256'];outputs.append(b)
    assert sum(q.stat().st_size for q in run.iterdir() if q.is_file())<32<<20
    me=psutil.Process();ids=[dict(pid=me.pid,create_time=me.create_time())];par=me.parent()
    if par and Path(par.exe()).resolve()==(root/'.venv/Scripts/python.exe').resolve():ids.append(dict(pid=par.pid,create_time=par.create_time()))
    print(json.dumps(dict(status='PASS_INDEPENDENT_SELECTED_BYTES_AND_EXITS',exits=exits,sources=source_checks,outputs=outputs,
        selected_record_reads=len(data['records']),hubert_byte_reads=len(data['hubert']),new_array_decodes=0,
        observer_payload_bytes=count,total_worker_plus_observer_payload_bytes=2*count,observer_identities=ids,
        elapsed_seconds=time.monotonic()-began)),flush=True)

if __name__=='__main__':main()
