"""One CPU dependency/temp-policy check; never a real acceptance or model run."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
PREP=ROOT/'logs/c010_auxiliary_bundle_zero_acceptance_prepare_CPU_20261102_v2'
BASE=PREP/'temp_routing_probe_CPU'
ENTRY=ROOT/'assets/c010_auxiliary_bundle_zero_acceptance_v2.py'


def bind(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2,allow_nan=False)


def entry():
    spec=importlib.util.spec_from_file_location('_c010_temp_route_v2_only',ENTRY)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def child():
    import tempfile
    module=entry();temporary=module._owned_temporary_directory(BASE)
    assert all(os.environ.get(k)==str(temporary) for k in ('TMPDIR','TEMP','TMP'))
    # Also exercise an already-cached outside choice without creating any file there.
    tempfile.tempdir=str(PREP)
    tempfile.tempdir=str(temporary)
    assert Path(tempfile.gettempdir()).resolve()==temporary
    writes=[];denied=[];library_resources=[]
    venv=(ROOT/'.venv').resolve()
    def audit(event,args):
        if event.startswith(('socket.connect','socket.getaddrinfo','urllib.Request')):
            raise RuntimeError('No network in CPU temporary-route check')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2]
            writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
            if writing:
                if not p.is_relative_to(BASE):
                    denied.append(str(p));raise RuntimeError('OWNED_TEMP_PROBE_BLOCKED_OUTSIDE: '+str(p))
                writes.append(str(p))
            if p.suffix.lower() in ('.tar','.pt','.pth','.ckpt','.mdb','.bvh'):
                raise RuntimeError('No research weight/motion payloads')
            if p.suffix.lower() in ('.npy','.npz'):
                if not p.is_relative_to(venv):raise RuntimeError('No research arrays')
                library_resources.append(str(p))
    sys.addaudithook(audit)
    import scipy.stats
    import scipy.stats._unuran.unuran_wrapper
    scipy_write_count=len(writes)
    assert scipy_write_count>0, 'Original dependency must exercise actual temporary file creation'
    assert all(Path(p).is_relative_to(temporary) for p in writes), 'Dependency writes stay in owned temporary directory'
    with tempfile.TemporaryFile() as stream:
        stream.write(b'owned-temp-route-v2');stream.seek(0);assert stream.read()==b'owned-temp-route-v2'
    outside=PREP/'must_not_be_created_outside_probe.tmp'
    assert not outside.exists()
    try:
        with outside.open('wb') as stream:stream.write(b'must-not-write')
    except RuntimeError as exc:
        assert str(exc).startswith('OWNED_TEMP_PROBE_BLOCKED_OUTSIDE:')
    else:
        raise AssertionError('Outside write guard was bypassed')
    assert not outside.exists() and denied==[str(outside)]
    forbidden_modules=[n for n in sys.modules if n.split('.')[0] in ('torch','models','trainers','datasets')]
    assert not forbidden_modules
    save(BASE/'result_v1.json',dict(status='PASS_SCIPY_OWNED_TEMP_ROUTE_ONLY',entry_source=bind(ENTRY),probe_source=bind(Path(__file__)),
        environment={k:os.environ[k] for k in ('TMPDIR','TEMP','TMP')},process_tempfile_directory=tempfile.gettempdir(),
        scipy_version=scipy.__version__,scipy_temporary_write_events=scipy_write_count,allowed_write_events=writes,
        denied_outside_write_events=denied,outside_file_created=False,forbidden_modules_imported=forbidden_modules,
        library_array_resources=library_resources,real_payload_reads=0,real_acceptance_worker_launches=0,model_calls=0,
        training_updates=0,VJPs=0,sampler_calls=0,score_calls=0,prior_failure_reproduced=False))


def parent():
    import psutil
    plan=json.loads((PREP/'plan_v1.json').read_text(encoding='utf-8'))
    assert bind(ENTRY)==plan['entry_source'] and not BASE.exists()
    before={k:os.environ.get(k) for k in ('TMPDIR','TEMP','TMP')}
    BASE.mkdir();temporary=entry()._owned_temporary_directory(BASE,create=True)
    env=dict(os.environ,TMPDIR=str(temporary),TEMP=str(temporary),TMP=str(temporary),
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    started=time.monotonic();proc=None;known={};peak=0
    try:
        with (BASE/'output_v1.txt').open('x',encoding='utf-8') as stream:
            proc=subprocess.Popen([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--child'],
                cwd=str(ROOT),env=env,stdout=stream,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            while proc.poll() is None:
                try:
                    main=psutil.Process(proc.pid);children=main.children(recursive=True)+[main]
                except psutil.NoSuchProcess:
                    if proc.poll() is not None:break
                    raise
                rss=0
                for p in children:
                    try:known[p.pid]=p.create_time();rss+=p.memory_info().rss
                    except psutil.NoSuchProcess:pass
                peak=max(peak,rss)
                if time.monotonic()-started>30 or rss>1<<30:raise RuntimeError('CPU temp-route probe timeout/RSS limit')
                time.sleep(.1)
            if proc.returncode!=0:raise RuntimeError('CPU temp-route check stopped; preserve output, do not auto-repeat')
        result=json.loads((BASE/'result_v1.json').read_text(encoding='utf-8'))
        assert result['status']=='PASS_SCIPY_OWNED_TEMP_ROUTE_ONLY'
        save(PREP/'temp_probe_ready_v1.json',dict(entry_source=bind(ENTRY),probe_source=bind(Path(__file__)),
            result_binding=bind(BASE/'result_v1.json'),elapsed_seconds=time.monotonic()-started,
            sampled_process_tree_peak_RSS_bytes=peak,CPU_probe_only=True,real_acceptance_started=False))
    finally:
        for pid,ctime in reversed(list(known.items())):
            try:
                p=psutil.Process(pid)
                if p.create_time()==ctime and p.is_running():p.kill()
            except psutil.NoSuchProcess:pass
        if proc is not None:
            if proc.poll() is None:proc.kill()
            proc.wait(timeout=5)
        assert before=={k:os.environ.get(k) for k in before}, 'Parent process environment changed'
    print('PASS_CPU_TEMP_ROUTING_ONLY: SciPy initialization writes stay owned, outside write denied; no model/GPU acceptance')


if __name__=='__main__':
    child() if sys.argv[1:]==['--child'] else parent()
