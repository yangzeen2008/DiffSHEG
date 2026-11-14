"""One owned current12 JSON reader; existing pure-CPU audit/lifecycle pattern."""
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'logs/c010_prefix_risk_summary_real_LAN_20261108_once_v1'
WORK=ROOT/'.lan-runtime/prefix_risk_summary_v1'
CONTEXT=ROOT/'logs/c010_prefix_risk_summary_CPU_20261108_v1/plan.json'
START=time.monotonic()

def require(value,message):
    if not value:raise RuntimeError(message)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def save(name,value):
    raw=json.dumps(value,indent=2,allow_nan=False).encode('utf-8');require(len(raw)<=1<<20,'Scalar JSON1MiB')
    with (RUN/name).open('xb') as f:f.write(raw)

def main():
    import psutil
    me=psutil.Process();plan=json.loads(CONTEXT.read_text('utf-8'))
    require(plan['role']=='existing_prefix_risk_summary_CPU_once' and plan['remaining_wall_seconds']==30 and plan['owner_wall_seconds']==45,'Exact frozen CPU30/owner45 role')
    require(sys.version_info[:3]==(3,9,13) and Path(sys.base_prefix).resolve()==Path(plan['runtime_base_prefix']).resolve(),'Original private Python identity')
    require(len(plan['inputs'])==2 and sum(x['bytes'] for x in plan['inputs'])<=2<<20,'Exact bounded2 JSON inputs')
    RUN.mkdir(exist_ok=False);identity=dict(pid=me.pid,create_time=me.create_time());save('claim.json',dict(identity=identity,nonce=plan['nonce']))
    allowed={str(Path(x['path']).resolve()) for x in plan['inputs']+[plan['helper_binding']]}
    outputs={'preflight_cpu.json','analysis.json','input_final_SHA.json','result.json','STOP.json'};base=Path(sys.base_prefix).resolve()
    def audit(event,args):
        if event in ('subprocess.Popen','os.system','os.fork','os.posix_spawn','socket.connect','socket.bind'):raise PermissionError('Scalar reader cannot spawn/connect')
        if event=='import' and str(args[0]).split('.')[0] in ('torch','numpy','models','trainers'):raise PermissionError('No neural/numerical array imports')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1] or '',args[2]
        writing=any(c in str(mode) for c in 'wax+') or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if writing:require(path.parent==RUN and path.name in outputs,'Only current named scalar outputs')
        elif path.is_relative_to(ROOT):
            library=path.is_relative_to(ROOT/'.venv') or path.is_relative_to(base/'Lib') or path.is_relative_to(base/'DLLs') or path==base/'python39.zip'
            require(str(path) in allowed or path==CONTEXT or path==WORK/'monitor_ready.json' or library,'Unbound project read')
    sys.addaudithook(audit)
    peak=0;host=None;restoration=None;error=None;reads=[];analysis=None;final=[]
    def check():
        nonlocal peak
        peak=max(peak,me.memory_info().rss)
        require(time.monotonic()-START<30 and peak<=2<<30 and not me.children(recursive=True),'CPU30/original stricter2GiB/no child')
        require(sum(x.stat().st_size for x in RUN.iterdir() if x.is_file())<=1<<20,'Named scalar output1MiB')
    flags_before=dict(switch_interval=sys.getswitchinterval(),no_pyc=sys.dont_write_bytecode)
    try:
        while not (WORK/'monitor_ready.json').exists():
            require(time.monotonic()-START<10,'Current owner registration');time.sleep(.02)
        attach=json.loads((WORK/'monitor_ready.json').read_text());require(attach['pid']==me.pid and attach['nonce']==plan['nonce'],'Exact actual monitor identity')
        check();resource=dict(available_RAM_bytes=psutil.virtual_memory().available,available_disk_bytes=psutil.disk_usage(str(ROOT)).free)
        save('preflight_cpu.json',resource);require(resource['available_RAM_bytes']>=4<<30 and resource['available_disk_bytes']>=16<<30,'Original CPU RAM4GiB/disk16GiB floor')
        host=random.getstate();documents={}
        for binding in plan['inputs']+[plan['helper_binding']]:
            check();path=Path(binding['path']);require(path.resolve()==path and not path.is_symlink() and path.stat().st_size==binding['bytes']<=1<<20 and sha(path)==binding['sha256'],'Before input/source SHA/size/path')
        for binding in plan['inputs']:
            check();documents[binding['path']]=json.loads(Path(binding['path']).read_text('utf-8'));reads.append(binding)
        namespace={'__name__':'current_frozen_nonlocal_sign_math'}
        exec(compile(Path(plan['helper_binding']['path']).read_text('utf-8'),'<bound-nonlocal-source-sign>','exec'),namespace)
        analysis=namespace['analyze'](plan,documents[plan['summary_binding']['path']],documents[plan['grid_binding']['path']]);save('analysis.json',analysis);check()
    except BaseException as exc:error=repr(exc)
    finally:
        if host is not None:
            try:
                random.setstate(host);restoration=dict(Python_RNG=random.getstate()==host,
                    flags=dict(switch_interval=sys.getswitchinterval(),no_pyc=sys.dont_write_bytecode)==flags_before,
                    forbidden_modules_absent=not any(x.split('.')[0] in ('torch','numpy','models','trainers') for x in sys.modules))
                require(all(restoration.values()),'Actual current scalar-role state/import boundary')
            except BaseException as exc:error=(error or '')+' RESTORATION '+repr(exc)
        try:
            for binding in plan['inputs']+[plan['helper_binding']]:
                final.append(dict(path=binding['path'],match=Path(binding['path']).stat().st_size==binding['bytes'] and sha(binding['path'])==binding['sha256']))
            require(all(x['match'] for x in final),'Final all2/source SHA unchanged');save('input_final_SHA.json',dict(files=final,match=True))
        except BaseException as exc:error=(error or '')+' FINAL_SHA '+repr(exc)
        gc.collect();elapsed=time.monotonic()-START
        if elapsed>=30 and error is None:error='CPU30 terminal deadline'
        report=dict(status='COMPLETE_EXISTING_PREFIX_RISK_SUMMARY_NOT_QUALITY' if error is None else 'STOP_NO_AUTOMATIC_RETRY',error=error,
            identity=identity,nonce=plan['nonce'],json_reads=reads,arrays_decoded=0,decoded_bytes=0,
            groups_completed=0 if analysis is None else len(analysis['primary_cells']),state_restoration=restoration,max_RSS_bytes=peak,elapsed_seconds=elapsed,
            model_calls=0,GPU_calls=0,VJP=0,updates=0,generation=0,quality_scores=0,historical_neural_CPU_host_unknowns='PRESERVED')
        save('result.json' if error is None else 'STOP.json',report)
    if error:raise RuntimeError(error)
    print(json.dumps(dict(status=report['status'],identity=identity,groups=4)),flush=True)

if __name__=='__main__':main()
