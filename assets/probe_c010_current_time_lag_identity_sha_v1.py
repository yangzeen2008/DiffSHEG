"""Post-exit raw-byte SHA and identity proof; no arrays or neural imports."""
import datetime,hashlib,json,math,re,sys,time
from pathlib import Path
import psutil
def epoch(v):
    if isinstance(v,(int,float)):assert math.isfinite(v);return float(v)
    m=re.fullmatch(r'(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)\.(\d{1,7})Z',v);assert m
    return datetime.datetime.strptime(m[1]+'.'+(m[2]+'000000')[:6],'%Y-%m-%dT%H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc).timestamp()
def main():
    start=time.monotonic();p=json.loads(sys.stdin.buffer.readline(1<<20));root=Path(p['root']).resolve()
    proof=[]
    for row in p['identities']:
        try:alive=abs(psutil.Process(row['pid']).create_time()-epoch(row['create_time']))<1e-6
        except psutil.NoSuchProcess:alive=False
        proof.append(dict(**row,matching_identity_alive=alive))
    assert not any(x['matching_identity_alive']for x in proof)
    counts=dict(input=0,output=0,source=0);total=0;opaque=0
    for b in p['files']:
        assert time.monotonic()-start<15
        q=Path(b['path']).resolve();assert q.is_relative_to(root)and b['bytes']<=1<<20
        assert q.suffix.lower()not in('.tar','.pt','.pth','.ckpt')
        raw=q.read_bytes();assert len(raw)==b['bytes']and hashlib.sha256(raw).hexdigest()==b['sha256']
        counts[b['category']]+=1;total+=len(raw);assert total<=61<<20
        opaque+=q.suffix.lower()=='.npz'
    assert counts==p['expected_counts']and opaque==80
    me=psutil.Process();parent=me.parent();identities=[dict(pid=me.pid,create_time=me.create_time())]
    if parent and Path(parent.exe()).resolve()==root/'.venv/Scripts/python.exe':identities.append(dict(pid=parent.pid,create_time=parent.create_time()))
    assert not any(n.split('.')[0]in('numpy','torch','models','trainers')for n in sys.modules)
    print(json.dumps(dict(status='CURRENT_ALL_INPUT_OUTPUT_SOURCE_SHA_AND_RESEARCH_EXITS_VERIFIED',observer_identities=identities,
        verified_research_identities=proof,file_counts=counts,opaque_NPZ_hashes=opaque,total_bytes=total,
        array_deserializations=0,weight_bytes_read=0,model_metric_Q_calls=0,elapsed_seconds=time.monotonic()-start)),flush=True)
if __name__=='__main__':main()
