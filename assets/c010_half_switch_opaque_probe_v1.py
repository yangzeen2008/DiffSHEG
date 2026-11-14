"""Bounded read-only byte authentication after v2 creators exited. No arrays."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import psutil

ROOT=Path(__file__).resolve().parents[1]
PREP=ROOT/'logs/c010_half_switch_json_closure_CPU_20261108_v1'
OUT=ROOT/'logs/c010_half_switch_json_probe_real_LAN_20261108_once_v1'
INPUT=ROOT/'logs/c010_checkpoint_half_switch_real_LAN_20261108_once_v2'
START=time.monotonic()


def require(ok,text):
    if not ok:raise RuntimeError(text)


def main():
    require(sys.argv[1:]==['--probe'] and sys.version_info[:3]==(3,9,13),'Exact stdlib opaque probe')
    require(os.environ.get('COMPUTERNAME')=='WIN-V3J7UIJ7742' and not any(x in sys.modules for x in ('torch','numpy','models','trainers')),'Exact authorized host, no numerical libraries')
    plan=json.loads((PREP/'probe_plan.json').read_text('utf-8'));me=psutil.Process();identity=dict(pid=me.pid,create_time=me.create_time())
    OUT.mkdir(exist_ok=False)
    with (OUT/'claim.json').open('x',encoding='utf-8') as f:json.dump(dict(identity=identity,nonce=plan['nonce']),f)
    ready=Path(plan['monitor_ready_path']);deadline=time.monotonic()+2
    while not ready.exists():
        require(time.monotonic()<deadline,'Current native parent registration');time.sleep(.02)
    ready_packet=json.loads(ready.read_text('utf-8-sig'))
    require(ready_packet['identity']==identity and ready_packet['nonce']==plan['nonce'],'Actual registered opaque probe')
    selected={str(Path(row['path']).resolve()) for row in plan['models'].values()}
    def audit(event,args):
        if event in ('subprocess.Popen','os.system','socket.connect','socket.bind'):raise PermissionError('No child or network')
        if event=='import' and str(args[0]).split('.')[0] in ('torch','numpy','models','trainers','datasets'):raise PermissionError('No neural/array import')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(args[0])).resolve();mode=args[1] or '';flags=args[2]
            writing=any(x in str(mode) for x in 'wax+') or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
            if writing:require(p==OUT/'result.json' and not p.exists() and bool(flags&os.O_EXCL),'Only exclusive bounded proof result')
            elif p.suffix in ('.npz','.npy','.tar','.pth','.pt','.mdb'):
                require(str(p) in selected or p.is_relative_to(INPUT/'captures') or p.is_relative_to(INPUT/'scoring_inputs'),'Only exact completed current payload bytes')
    sys.addaudithook(audit)
    last=-1.
    def check():
        nonlocal last
        now=time.monotonic();require(now-START<30,'Opaque probe30s including startup')
        if now-last>=.2:
            last=now;require(me.memory_info().rss<=256<<20 and psutil.virtual_memory().available>=4<<30 and shutil.disk_usage(OUT).free>=16<<30,'Original stricter CPU/free-memory/disk floor')
    def bind(path,expected=None):
        path=Path(path).resolve();st=path.stat();require(not path.is_symlink() and st.st_size<= (3<<30 if str(path) in selected else 1<<20),'Exact bounded immutable file')
        h=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(1<<20),b''):check();h.update(block)
        after=path.stat();require((st.st_size,st.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Stable file while hashing')
        row=dict(path=str(path),bytes=st.st_size,sha256=h.hexdigest())
        if expected:
            require(expected['sha256']==row['sha256'] and ('bytes' not in expected or expected['bytes']==row['bytes']),'Declared current file SHA/size')
        return row
    files={}
    def load(name):
        path=INPUT/name;row=bind(path);files[row['path']]=row
        return json.loads(path.read_text('utf-8'))
    generation=load('generation_complete.json');jobs=load('scoring_jobs.json')['jobs'];metrics=load('metric_only_result.json')['cases']
    neural=load('neural_completion.json');load('quality_consumer_manifest.json');load('endpoints.json')
    require(len(generation['receipts'])==len(jobs)==len(metrics)==40,'All40 current packets')
    require(neural['status']=='COMPLETE_NEURAL_AND_BUNDLES' and neural['new_generation_root_calls']==16000
        and neural['native_root_module_hooks']==dict(E=8000,A=8000) and neural['RNG_restored'] is True and neural['flags_restored'] is True,'Actual complete neural hooks/state witness')
    require(all(row['before']==row['after']==plan['model_SHA'][row['model']] for row in neural['model_states']),'Full models unchanged before/after generation')
    expected={(row['case_id'],row['track']) for row in generation['receipts']}
    require(len(expected)==40 and { (x['case_id'],x['track']) for x in jobs }=={ (x['case_id'],x['track']) for x in metrics }==expected,'Exact paired current case identities')
    indexed={(x['case_id'],x['track']):x for x in jobs}
    for row in generation['receipts']:
        require(row['status']=='GENERATION_COMPLETE' and row['frames']==60 and row['label_payload_reads']==0,'Original cold generation declaration')
        require(Path(row['file']['path']).resolve()==INPUT/'captures'/(row['case_id']+'_'+row['track']+'.npz'),'Exact current prediction path')
        b=bind(row['file']['path'],row['file']);files[b['path']]=b
    for row in jobs:
        for key in ('bundle','metadata'):
            b=bind(row[key]['path'],row[key]);files[b['path']]=b
    for row in metrics:
        b=bind(row['path'],row);files[b['path']]=b
        packet=json.loads(Path(row['path']).read_text('utf-8'));job=indexed[row['case_id'],row['track']]
        require(packet['status']=='OFFLINE_CAPTURE_METRICS_NOT_QUALITY_PASS' and packet['input_bundle_sha256']==job['bundle']['sha256']
            and packet['metadata_sha256']==job['metadata']['sha256'],'Every producer packet binds its exact inputs')
    models=[]
    for row in plan['models'].values():
        b=bind(row['path'],row);b['mtime_ns']=Path(row['path']).stat().st_mtime_ns;models.append(b)
    check()
    result=dict(status='COMPLETE_OPAQUE_CURRENT_BYTES_AND_MODEL_SHA',identity=identity,elapsed_seconds=time.monotonic()-START,
        files=list(files.values()),generation_count=40,metric_count=40,new_generation_root_calls=16000,native_root_hooks=neural['native_root_module_hooks'],
        current_neural_RNG_restored=True,current_neural_flags_restored=True,neural_completion=neural,
        immutable_model_files=models,arrays_deserialized=0,new_model_calls=0,new_metric_producers=0,new_quality_decisions=0,
        role_native_exit_not_observed_inside_itself=True)
    raw=json.dumps(result,indent=2,allow_nan=False).encode();require(len(raw)<=1<<20,'Proof1MiB')
    with (OUT/'result.json').open('xb') as f:f.write(raw)
    print(json.dumps(dict(status=result['status'],identity=identity,elapsed_seconds=result['elapsed_seconds'])),flush=True)


if __name__=='__main__':main()
