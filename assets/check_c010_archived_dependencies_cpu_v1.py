"""One complete archived dependency import, CPU only; no model construction."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_owned_dependency_import_CPU_20261102'
WORK=OUT/'worker'
sys.path.insert(0,str(ROOT))


def bind(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def checked(b):
    if bind(b['path'])!={k:b[k] for k in ('path','bytes','sha256')}:raise RuntimeError('Changed code/metadata binding: '+b['path'])
    return Path(b['path'])


def save(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2,allow_nan=False)


def child():
    from assets.c010_owned_dependency_io_v1 import OwnedDependencyIO
    policy=OwnedDependencyIO(WORK);policy.install()
    actual=dict(archived_constructor_attempts=0,archived_forward_or_training_attempts=0,
                checkpoint_load_attempts=0,model_forwards=0,optimizer_steps=0,VJPs=0,sampler_calls=0,score_calls=0,real_payload_reads=0)
    result=dict(status='CPU_IMPORT_NOT_COMPLETE',actual=actual)
    base=None;old_profile=sys.getprofile()
    try:
        # Positive operations are confined to a fresh owned fixture.
        fixture=WORK/'mutation_probe';fixture.mkdir()
        a=fixture/'a.txt';b=fixture/'b.txt'
        a.write_text('owned',encoding='utf-8');os.replace(a,b);b.unlink();fixture.rmdir()
        keep=WORK/'keep.txt';keep.write_text('inside',encoding='utf-8')
        outside=OUT/'outside_fixture';outside_keep=outside/'keep.txt'
        def expect_denied(label,operation):
            try:operation()
            except RuntimeError as exc:
                if not str(exc).startswith('Owned IO denied '):raise
            else:raise AssertionError('Boundary did not reject '+label)
        expect_denied('open outside',lambda:(outside/'new.txt').write_text('no',encoding='utf-8'))
        expect_denied('mkdir outside',lambda:(outside/'new_dir').mkdir())
        expect_denied('rename destination outside',lambda:os.replace(keep,outside/'escaped.txt'))
        expect_denied('rename source outside',lambda:os.replace(outside_keep,WORK/'taken.txt'))
        expect_denied('unlink outside',outside_keep.unlink)
        expect_denied('rmdir outside',outside.rmdir)
        assert keep.read_text(encoding='utf-8')=='inside' and outside_keep.read_text(encoding='utf-8')=='outside'
        assert not (outside/'new.txt').exists() and not (outside/'new_dir').exists() and not (outside/'escaped.txt').exists()
        baseline_denials=len([e for e in policy.events if not e['allowed']]);assert baseline_denials==6

        import torch
        assert not torch.cuda.is_initialized()
        def deny_load(*a,**kw):
            actual['checkpoint_load_attempts']+=1
            raise RuntimeError('CPU import probe cannot restore weights')
        original_load=torch.load;torch.load=deny_load
        prefix=str(WORK/'bound_sources').replace('\\','/').lower()+'/'
        def profile(frame,event,arg):
            if event!='call':return
            name=frame.f_code.co_filename.replace('\\','/').lower()
            if not name.startswith(prefix):return
            method=frame.f_code.co_name
            if method=='__init__':
                actual['archived_constructor_attempts']+=1
                raise RuntimeError('Archived class construction forbidden in CPU import probe')
            if method in ('forward','training_losses','backward_G','update','train','sample','sample_with_inpaint'):
                actual['archived_forward_or_training_attempts']+=1
                raise RuntimeError('Archived model computation forbidden in CPU import probe')
        sys.setprofile(profile)
        try:
            from utils import c010_auxiliary_bundle_real_backend_v1 as B
            plan=read(OUT/'preparation_v1.json')
            spec=read(checked(plan['closed_training_spec']))
            base=B.RealBackend(spec);base.out=WORK;base.torch=torch
            base.cfg=read(checked(spec['original_config']))
            base._install_archive()  # Imports exact production classes; no constructor/restore/run.
            assert isinstance(base.Model,type) and isinstance(base.Trainer,type) and isinstance(base.Dataset,type)
            classes=dict(Model=base.Model.__module__+'.'+base.Model.__name__,Trainer=base.Trainer.__module__+'.'+base.Trainer.__name__,
                         Dataset=base.Dataset.__module__+'.'+base.Dataset.__name__)
        finally:
            sys.setprofile(old_profile);torch.load=original_load
        assert not torch.cuda.is_initialized()
        assert all(n==0 for n in actual.values()) and policy.payload_opens==[]
        assert len([e for e in policy.events if not e['allowed']])==baseline_denials, 'Unexpected dependency filesystem denial'
        assert any(c['request']['appname']=='YAPF' for c in policy.cache_requests)
        import yapf_third_party._ylib2to3.pgen2.driver as driver
        import yapf_third_party._ylib2to3.pygram as pygram
        cache=Path(driver._generate_pickle_name(pygram._GRAMMAR_FILE)).resolve()
        assert cache.is_relative_to(WORK/'cache') and cache.is_file()
        result.update(status='PASS_CPU_COMPLETE_ARCHIVED_DEPENDENCY_IMPORT_ONLY',classes_imported=classes,
                      YAPF_grammar_cache_binding=bind(cache),outside_negative_probes=6,CUDA_initialized=False)
    except BaseException as exc:
        result.update(status='STOP_CPU_IMPORT_NO_AUTOMATIC_RETRY',error=type(exc).__name__+': '+str(exc))
        raise
    finally:
        sys.setprofile(old_profile)
        if base is not None:
            if hasattr(base,'old_utils_path'):sys.modules['utils'].__path__=base.old_utils_path
            if hasattr(base,'archive_path') and base.archive_path in sys.path:sys.path.remove(base.archive_path)
        result.update(IO_policy=policy.snapshot(),training_authorized=False,real_acceptance_started=False,queue_created=False)
        save(WORK/'result_v1.json',result)


def parent():
    import psutil
    from assets.c010_owned_dependency_io_v1 import child_environment
    if OUT.exists():raise RuntimeError('Preserve existing CPU import attempt; no automatic repetition')
    failure=read(ROOT/'logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v2/final_handoff_v1.json')
    spec_b=failure['closed_training_spec'];checked(spec_b);checked(failure['backend_unchanged'])
    immutable=[b for b in failure['artifacts'] if Path(b['path']).name!='C010_CURRENT.md']
    immutable+=failure['prior_v1_failure_and_entries_preserved']
    for b in immutable+failure['protected_unchanged']:checked(b)
    for p in (Path(__file__),ROOT/'assets/c010_owned_dependency_io_v1.py'):
        compile(ast.parse(p.read_text(encoding='utf-8')),str(p),'exec')
    OUT.mkdir();WORK.mkdir();outside=OUT/'outside_fixture';outside.mkdir();(outside/'keep.txt').write_text('outside',encoding='utf-8')
    save(OUT/'preparation_v1.json',dict(closed_training_spec=spec_b,code_bindings=[bind(Path(__file__)),bind(ROOT/'assets/c010_owned_dependency_io_v1.py'),failure['backend_unchanged']],
         prior_immutable_bindings=immutable,protected_unchanged=failure['protected_unchanged'],CPU_seconds_limit=50,cleanup_seconds=5,RSS_limit_bytes=2<<30,
         model_construction_allowed=False,weight_restore_allowed=False,training_authorized=False))
    env=child_environment(WORK,dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
    started=time.monotonic();proc=None;known={};peak=0;error=None
    try:
        with (OUT/'output_v1.txt').open('x',encoding='utf-8') as stream:
            proc=subprocess.Popen([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--child'],cwd=str(ROOT),env=env,
                stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            while proc.poll() is None:
                try:
                    parent_process=psutil.Process(proc.pid);children=parent_process.children(recursive=True)+[parent_process]
                except psutil.NoSuchProcess:
                    if proc.poll() is not None:break
                    raise
                rss=0
                for p in children:
                    try:known[p.pid]=p.create_time();rss+=p.memory_info().rss
                    except psutil.NoSuchProcess:pass
                peak=max(peak,rss)
                if time.monotonic()-started>50 or rss>2<<30:raise RuntimeError('CPU import time/RSS cap')
                time.sleep(.1)
            if proc.returncode!=0:raise RuntimeError('CPU import check STOP; preserve output, do not repeat automatically')
        result=read(WORK/'result_v1.json')
        if result['status']!='PASS_CPU_COMPLETE_ARCHIVED_DEPENDENCY_IMPORT_ONLY':raise RuntimeError('CPU import result not PASS')
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc);raise
    finally:
        for pid,ctime in reversed(list(known.items())):
            try:
                p=psutil.Process(pid)
                if p.create_time()==ctime and p.is_running():p.kill()
            except psutil.NoSuchProcess:pass
        if proc is not None:
            if proc.poll() is None:proc.kill()
            proc.wait(timeout=5)
        for b in immutable+failure['protected_unchanged']:checked(b)
        save(OUT/'owner_result_v1.json',dict(status='STOP_NO_RETRY' if error else 'CLOSED_CPU_IMPORT_ONLY',error=error,
             elapsed_seconds=time.monotonic()-started,sampled_process_tree_peak_RSS_bytes=peak,owned_processes=known,
             child_returncode=None if proc is None else proc.returncode,training_authorized=False,real_acceptance_started=False))
    print('PASS CPU complete archive dependency import; 6 outside mutations denied; zero constructors/forwards/weights/CUDA')


if __name__=='__main__':
    child() if sys.argv[1:]==['--child'] else parent()
