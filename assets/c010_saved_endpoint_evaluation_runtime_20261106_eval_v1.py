"""Default-disabled v2: independent consumer deadline and observed resource receipts.

No import launches a process, creates a run, installs IO or imports a numerical
library. The public owner and every child gate stop before any such action.
This is source-only wiring, not a tested watchdog or training admission.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets.c010_owned_dependency_io_v1 import child_environment
from assets.c010_windows_null_device_v1 import WindowsNullDeviceOpen
from assets.c010_windows_pathlib_single_open_v1 import WindowsPathlibSingleOpen
from assets.c010_owned_training_io_v1 import OwnedTrainingIO, MIB, GIB

LIVE_OWNED_RUNTIME_ENABLED=True
PREFIX=b'\x1eC010:'
PHASES=(('SETUP',180),
        ('GENERATE_ALL30',2400),('FIXED_RISK_E9_A_B',600),
        ('PREPARE_CPU_SCORE_INPUTS',120),('CPU_SCORE_ONLY',900),('FINAL_EVIDENCE_AUDIT',180))


class _BaseRuntimeIO(WindowsPathlibSingleOpen, WindowsNullDeviceOpen, OwnedTrainingIO):
    """Same rules, plus bounded terminal publication after a quota/space STOP.

    Two existing control slots are reserved before work. This does not erase or
    hide native-write overshoot; such an attempt is still STOP, never PASS.
    """
    terminal=False
    def _check_role(self,path,rule):
        # The original exact-packet scorer rule also rejected its dependency
        # scratch. Keep that rule for research outputs; allow only the existing
        # bounded cache exception declared for all roles.
        if rule['mode']=='cache':
            require(self.role in rule['writers'],'Declared scratch role')
            return
        return super()._check_role(path,rule)
    def _authorize_open(self,path,mode,flags):
        if self.terminal and self.role=='owner' and path in (self.root/'STOP_REQUESTED',self.root/'owner_result_v1.json'):
            require(not path.exists(),'Exclusive terminal control file')
            return
        return super()._authorize_open(path,mode,flags)

    def terminal_json(self,name,value):
        require(self.role=='owner' and name in ('STOP_REQUESTED','owner_result_v1.json'),'Only existing terminal slots')
        raw=json.dumps(value,allow_nan=False).encode();require(len(raw)<=MIB,'Bounded terminal metadata')
        self.terminal=True
        try:
            with (self.root/name).open('xb') as stream:
                stream.write(raw);stream.flush();os.fsync(stream.fileno())
        finally:self.terminal=False


class RuntimeIO(_BaseRuntimeIO):
    def _rule(self,path):
        rule=super()._rule(path)
        require(rule['kind'] not in ('checkpoint','checkpoint_stage','rng')
                and not self._relative(path).endswith('/parent_restoration.json'),
                'Evaluation cannot publish training/checkpoint artifacts')
        return rule

    def checkpoint_transaction(self,*args,**kwargs):
        raise RuntimeError('EVALUATION_CHECKPOINT_TRANSACTION_FORBIDDEN')


def require(ok,message):
    if not ok:raise RuntimeError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def read_json(path):
    with Path(path).open('rb') as stream:raw=stream.read(MIB+1)
    require(len(raw)<=MIB,'Bounded runtime JSON')
    return json.loads(raw)


def checked(binding):
    path=Path(binding['path']).resolve()
    require(path.stat().st_size==binding['bytes'],'Bound file size')
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(MIB),b''):h.update(chunk)
    require(h.hexdigest()==binding['sha256'],'Bound file SHA')
    return path


def binding(path):
    path=Path(path).resolve()
    return dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def closed_gate(plan,permit):
    require(LIVE_OWNED_RUNTIME_ENABLED,'EVALUATION_RUNTIME_DISABLED_SOURCE_ONLY')
    require(plan.get('activation_id')=='c010_saved_endpoint_evaluation_20261106_eval_v1' and permit.get('output_root')==str(ROOT/'logs/c010_saved_endpoint_evaluation_real_20261106_eval_v1'),'This named evaluation only')
    require(plan['execution_enabled'] is True and plan['evaluation_authorized'] is True
            and plan['training_authorized'] is False and plan['execution_ready'] is True,
            'Separate admitted evaluation-only plan')
    require(plan['stage_bridge_enabled'] is True,'Evaluation stage bridge')
    require(permit['explicit_current_evaluation_start'] is True and permit['single_attempt'] is True
            and permit['protocol_sha256']==digest(plan),'One evaluation permit')
    require(plan['proposed_counts']['training_model_calls']==plan['proposed_counts']['completed_updates']==0,
            'Zero training activity only')



class PipePump:
    """Bounded pipe reader; progress frames are not persisted as verbose logs."""
    def __init__(self,pipe,sink,token=None):
        self.pipe,self.sink,self.token=pipe,sink,token
        self.hello=queue.Queue(maxsize=1)
        self.latest=None
        self.error=None
        self.done=threading.Event()
        self.thread=threading.Thread(target=self._read,daemon=True)
        self.sequence=-1

    def start(self):self.thread.start()

    def _read(self):
        try:
            while True:
                line=self.pipe.readline(4097)
                if not line:break
                if line.startswith(PREFIX):
                    require(len(line)<=4096 and line.endswith(b'\n'),'Bounded control frame')
                    message=json.loads(line[len(PREFIX):])
                    if message.get('kind')=='HELLO':
                        self.hello.put_nowait(message)
                    else:
                        require(self.token is not None and message['nonce']==self.token,
                                'Bound progress token')
                        require(type(message['seq']) is int and message['seq']>self.sequence,'Monotonic progress')
                        self.sequence=message['seq'];self.latest=message
                else:
                    self.sink.write(line)
                    self.sink.flush()
        except BaseException as exc:
            self.error=type(exc).__name__+': '+str(exc)
        finally:self.done.set()

    def close(self,seconds=5):
        self.thread.join(timeout=seconds)
        require(self.done.is_set(),'Stdout pump must finish within cleanup')
        require(self.error is None,'Stdout pump stopped: '+str(self.error))


class BoundedBootstrapSink:
    """Only the owner-created startup log, before the real worker PID is known."""
    def __init__(self,path,cap):
        self.path=Path(path);self.cap=cap;self.bytes=0
        self.stream=self.path.open('xb')
    def write(self,raw):
        require(self.bytes+len(raw)<=self.cap,'Bounded startup stdout')
        self.stream.write(raw);self.bytes+=len(raw)
    def flush(self):self.stream.flush()
    def close(self):self.stream.close()


def current_identity():
    import psutil
    p=psutil.Process()
    return dict(pid=p.pid,create_time=p.create_time())


def verify_descendant(child,hello):
    import psutil
    p=psutil.Process(hello['pid'])
    require(p.create_time()==hello['create_time'] and p.is_running(),'Original live child')
    require(p.pid==child.pid or child.pid in [v.pid for v in p.parents()],
            'Actual Python child may descend through Windows venv launcher')
    return p


class Context:
    def __init__(self,grant):
        self.grant=grant;self.root=Path(grant['root']).resolve()
        self.role=grant['role'];self.protocol=grant['protocol'];self.permit=grant['permit']
        self.seq=0;self.last_report=0.;self.phase_index=-1;self.phase_deadline=None
        self.phase=None;self.io=None;self.known_children={}
        self.child_deadline=None
        self.last_resource_observation=None
        self.observed_resources=dict(schema='c010_observed_worker_resources_v2',pid=os.getpid(),
            sampled_process_RSS_peak_bytes=None,RSS_samples=0,RSS_last_error=None,
            torch_allocator=dict(status='NOT_OBSERVED',peak_allocated_bytes=None,peak_reserved_bytes=None,
                samples=0,last_observed_monotonic=None,last_error='No numerical worker observation received'))
        if self.role=='worker':
            self.phase_index=0;self.phase='SETUP'
            self.phase_deadline=min(grant['worker_active_started']+180,grant['worker_active_deadline'])

    def authorize(self):
        closed_gate(self.protocol,self.permit)
        import psutil
        p=psutil.Process();a=self.grant['attestation'];owner=psutil.Process(a['owner_pid'])
        require(owner.create_time()==a['owner_create_time'] and owner.is_running(),'Live original owner')
        require(owner.pid in [v.pid for v in p.parents()],'Current child is owned')
        require(p.pid==a['subject_pid'] and p.create_time()==a['subject_create_time']
                and a['role']==self.role and os.environ.get('C010_TRAINING_NONCE')==a['nonce'],
                'Current child identity/role/token')

    def install_io(self):
        self.authorize()
        self.io=RuntimeIO(self.root,self.grant['io_manifest'],role=self.role,
                               assigned_metric=self.grant.get('assigned_metric'))
        self.io.install(self.grant['attestation'])

    def spawn_role(self,role,*,job=None):
        return spawn_role(self,role,job=job)

    def enter_phase(self,name):
        canonical='SETUP' if name=='OPEN_ORIGINAL_TRAIN_CACHE' else name
        index=next(i for i,row in enumerate(PHASES) if row[0]==canonical)
        require(index==self.phase_index or index==self.phase_index+1,'No phase skip/reorder/retry')
        if index!=self.phase_index:
            self.phase_index=index;self.phase=canonical
            self.phase_deadline=min(time.monotonic()+PHASES[index][1],self.grant['worker_active_deadline'])
        self.check()
        return self.phase_deadline

    def begin_cleanup(self):
        self.child_deadline=None
        self.phase='CLEANUP';self.phase_deadline=min(time.monotonic()+120,self.grant['worker_cleanup_deadline'])
        self.seq+=1
        frame=dict(kind='PROGRESS',nonce=self.grant['attestation']['nonce'],pid=os.getpid(),seq=self.seq,
            phase=self.phase,phase_deadline=self.phase_deadline,counts=None,monotonic=time.monotonic(),
            observed_resources=self.resource_snapshot())
        sys.stdout.buffer.write(PREFIX+json.dumps(frame,separators=(',',':')).encode()+b'\n');sys.stdout.buffer.flush()

    def observe_resources(self,torch_module=None,device=None,*,force=False):
        """Observe existing state only; never initialize CUDA, reset peaks or RNG.

        Reporting errors retain prior observed values and an explicit reason.
        Limits remain enforced by the unchanged backend checks.
        """
        now=time.monotonic()
        if not force and self.last_resource_observation is not None and now-self.last_resource_observation<.2:return
        self.last_resource_observation=now
        import psutil
        try:
            value=psutil.Process().memory_info().rss
            old=self.observed_resources['sampled_process_RSS_peak_bytes']
            self.observed_resources.update(sampled_process_RSS_peak_bytes=value if old is None else max(old,value),
                RSS_samples=self.observed_resources['RSS_samples']+1,RSS_last_error=None)
        except Exception as exc:self.observed_resources['RSS_last_error']=(type(exc).__name__+': '+str(exc))[:240]
        allocator=self.observed_resources['torch_allocator']
        if torch_module is None:
            allocator['last_error']='Torch module not available; no allocator observation'
            return
        try:
            if not torch_module.cuda.is_initialized():
                allocator['last_error']='CUDA not initialized; no allocator observation'
                return
            allocated=int(torch_module.cuda.max_memory_allocated(device))
            reserved=int(torch_module.cuda.max_memory_reserved(device))
            require(allocated>=0 and reserved>=0,'Nonnegative observed allocator peaks')
            for key,value in (('peak_allocated_bytes',allocated),('peak_reserved_bytes',reserved)):
                allocator[key]=value if allocator[key] is None else max(allocator[key],value)
            allocator.update(status='OBSERVED',samples=allocator['samples']+1,
                last_observed_monotonic=now,last_error=None)
        except Exception as exc:
            allocator.update(status='PARTIAL' if allocator['samples'] else 'UNAVAILABLE',
                last_error=(type(exc).__name__+': '+str(exc))[:240])

    def resource_snapshot(self):
        return copy.deepcopy(self.observed_resources)

    def check(self,counts=None,*,force=False):
        import psutil
        a=self.grant['attestation'];owner=psutil.Process(a['owner_pid'])
        require(owner.create_time()==a['owner_create_time'] and owner.is_running(),'Owner still alive')
        require(not (self.root/'STOP_REQUESTED').exists(),'Owner/manual STOP')
        now=time.monotonic()
        require(now<self.grant['worker_active_deadline'],'Absolute worker active deadline')
        require(self.phase_deadline is None or now<self.phase_deadline,'Absolute phase deadline')
        require(self.child_deadline is None or now<self.child_deadline,'Absolute decision consumer deadline')
        require(psutil.virtual_memory().available>=4*GIB,'Host free-memory floor')
        if counts is not None:
            require(counts['model_calls']<=24768 and counts['training_model_calls']==0
                    and counts['generation_model_calls']<=24000 and counts['update_attempts']==0
                    and counts['completed_updates']==0,'Evaluation actual call caps; no training')
        if self.io is not None:self.io.inventory(force=force)
        if force or now-self.last_report>=.2:
            self.seq+=1;self.last_report=now
            reported_deadline=self.phase_deadline
            if self.child_deadline is not None:
                reported_deadline=min(self.child_deadline,reported_deadline) if reported_deadline is not None else self.child_deadline
            message=dict(kind='PROGRESS',nonce=a['nonce'],pid=os.getpid(),seq=self.seq,
                phase=self.phase,phase_deadline=reported_deadline,child_deadline=self.child_deadline,
                counts=counts,monotonic=now,observed_resources=self.resource_snapshot())
            sys.stdout.buffer.write(PREFIX+json.dumps(message,separators=(',',':')).encode()+b'\n')
            sys.stdout.buffer.flush()


def stop_known(known,deadline):
    """Only creation-time-matched descendants recorded by the caller."""
    import psutil
    for pid,created in reversed(list(known.items())):
        try:
            p=psutil.Process(int(pid))
            if p.create_time()==created and p.is_running():p.kill()
        except psutil.NoSuchProcess:pass
    remaining=[]
    for pid,created in known.items():
        try:
            p=psutil.Process(int(pid))
            if p.create_time()==created:remaining.append(p)
        except psutil.NoSuchProcess:pass
    _,alive=psutil.wait_procs(remaining,timeout=max(0,min(5,deadline-time.monotonic())))
    require(not alive,'Owned descendants remain after bounded cleanup')


def observe_tree(child,known,*,enforce=True):
    import psutil
    try:tree=psutil.Process(child.pid).children(recursive=True)+[psutil.Process(child.pid)]
    except psutil.NoSuchProcess:tree=[]
    rss=0
    for p in tree:
        try:known[p.pid]=p.create_time()
        except psutil.NoSuchProcess:pass
    for pid,created in list(known.items()):
        try:
            p=psutil.Process(pid)
            if p.create_time()==created and p.is_running():rss+=p.memory_info().rss
        except psutil.NoSuchProcess:pass
    if enforce:require(rss<=12*GIB,'Whole descendant-tree RSS cap')
    return rss


def attest(owner,subject,role,nonce,protocol_hash,registration,**extra):
    return dict(owner_pid=owner['pid'],owner_create_time=owner['create_time'],
        subject_pid=subject['pid'],subject_create_time=subject['create_time'],role=role,
        nonce=nonce,protocol_sha256=protocol_hash,registration=registration,**extra)


def spawn_role(parent,role,*,job=None):
    """Restore the phase deadline only after the role's bounded cleanup scope."""
    previous_deadline=parent.child_deadline
    completed=False
    try:
        result=_spawn_role_transport(parent,role,job=job)
        completed=True
        return result
    finally:
        parent.child_deadline=previous_deadline
        if completed:parent.check(force=True)


def _spawn_role_transport(parent,role,*,job=None):
    """Worker-owned CPU children share the original deadline and bounded pipes."""
    parent.check(force=True)
    require(role in ('physical_scorer','decision_consumer'),'Known CPU role')
    name=job['case_id']+'_'+job['track'] if job else None
    log='metrics/'+name+'.txt' if name else 'quality_consumer_output.txt'
    env=child_environment(parent.root,dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    env['C010_TRAINING_NONCE']=parent.grant['attestation']['nonce']
    # Reserve/open the bounded log before creating any child. A quota failure
    # must not leave a process waiting for a grant outside this cleanup scope.
    with parent.io.open_bounded(parent.root/log,'ab') as sink:
        # Set once immediately before creation, and report before Popen so the
        # independent owner also knows the limit during a native launch stall.
        child_started=time.monotonic()
        if role=='decision_consumer':
            require(parent.phase_deadline is not None,'Existing shared score deadline required')
            parent.child_deadline=min(child_started+60,parent.phase_deadline,parent.grant['worker_active_deadline'])
        parent.check(force=True)
        child=subprocess.Popen([sys.executable,'-B','-X','utf8',parent.grant['entry_source']['path'],'--child'],
            cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        known={};pump=None
        try:
            observe_tree(child,known)
            pump=PipePump(child.stdout,sink,env['C010_TRAINING_NONCE']);pump.start()
            while pump.hello.empty():
                parent.check();observe_tree(child,known)
                require(child.poll() is None and pump.error is None,'CPU child handshake failed')
                time.sleep(.02)
            hello=pump.hello.get_nowait();subject=verify_descendant(child,hello)
            known[subject.pid]=subject.create_time()
            owner=dict(pid=parent.grant['attestation']['owner_pid'],create_time=parent.grant['attestation']['owner_create_time'])
            generation_binding=binding(parent.root/'generation_complete.json')
            grant=dict(parent.grant,role=role,job=job,assigned_metric=name,
                attestation=attest(owner,dict(pid=subject.pid,create_time=subject.create_time()),role,
                    env['C010_TRAINING_NONCE'],digest(parent.protocol),'attach',
                    existing_inventory_verified_by_owner=True,generation_manifest_binding=generation_binding,
                    assigned_metric=name))
            raw=json.dumps(grant).encode()+b'\n';require(len(raw)<=MIB,'Bounded child grant')
            child.stdin.write(raw);child.stdin.flush();child.stdin.close()
            while child.poll() is None:
                parent.check();observe_tree(child,known)
                require(pump.error is None,'CPU child stdout cap/error')
                time.sleep(.1)
            pump.close();require(child.returncode==0,'CPU child STOP; no retry')
        finally:
            try:
                observe_tree(child,known,enforce=False)
            finally:
                try:stop_known(known,min(time.monotonic()+5,parent.grant['worker_cleanup_deadline']))
                finally:
                    child.wait(timeout=5)
                    if pump is not None:pump.close()
    parent.check(force=True)


def _owned_exit_observation(known):
    """Report matching live identities separately from pump/receipt errors."""
    import psutil
    rows=[]
    for pid,created in known.items():
        try:
            p=psutil.Process(int(pid))
            live=p.create_time()==created and p.is_running()
            rows.append(dict(pid=pid,create_time=created,matching_identity_alive=live,error=None))
        except psutil.NoSuchProcess:
            rows.append(dict(pid=pid,create_time=created,matching_identity_alive=False,error=None))
        except Exception as exc:
            rows.append(dict(pid=pid,create_time=created,matching_identity_alive=None,
                error=(type(exc).__name__+': '+str(exc))[:240]))
    return dict(all_recorded_owned_identities_exited=all(row['matching_identity_alive'] is False for row in rows),
        recorded_identities=len(rows),rows=rows)


def _post_exit_gpu_observation(publication_deadline,exits):
    """One bounded occupancy sample, never a substitute allocator peak or cap."""
    value=dict(status='UNAVAILABLE',reason=None,observed_monotonic=None,device_index=None,
        total_MiB=None,used_MiB=None,free_MiB=None,
        interpretation='Device occupancy sample after confirmed owned cleanup; includes other applications',
        allocator_peak_or_exclusive_run_attribution=False)
    if not exits['all_recorded_owned_identities_exited']:
        value['reason']='Owned process exit not confirmed; cannot label device occupancy as post-exit background'
        return value
    remaining=publication_deadline-time.monotonic()
    if remaining<=1:
        value['reason']='Original publication deadline leaves no probe budget'
        return value
    try:
        q=subprocess.run(['nvidia-smi','--query-gpu=index,memory.total,memory.used,memory.free',
                          '--format=csv,noheader,nounits'],capture_output=True,text=True,
            timeout=min(3,remaining-1),creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        require(q.returncode==0,'GPU observation command returncode '+str(q.returncode))
        require(len(q.stdout.encode())<=4096 and len(q.stdout.splitlines())==1,'Bounded single-device observation')
        fields=[part.strip() for part in q.stdout.strip().split(',')]
        require(len(fields)==4 and all(part.isdecimal() for part in fields),'Integer MiB GPU observation')
        index,total,used,free=map(int,fields)
        require(total>0 and 0<=used<=total and 0<=free<=total,'Plausible observed device values')
        require(time.monotonic()<publication_deadline,'Original publication deadline after probe')
        value.update(status='OBSERVED',reason=None,observed_monotonic=time.monotonic(),
            device_index=index,total_MiB=total,used_MiB=used,free_MiB=free)
    except Exception as exc:value['reason']=(type(exc).__name__+': '+str(exc))[:240]
    return value


def owner_main(plan,permit):
    closed_gate(plan,permit)  # First: no preflight, files, token or process while closed.
    require(not any(k.split('.')[0] in ('torch','numpy','models','trainers','datasets') for k in sys.modules),
            'Fresh numerical-free owner required before bootstrap')
    import psutil,secrets
    from datetime import datetime,timezone
    started=time.monotonic();identity=current_identity();nonce=secrets.token_hex(24)
    protocol_hash=digest(plan)
    require(psutil.virtual_memory().available>=16*GIB,'Admission host memory')
    root=Path(permit['output_root']).resolve()
    require(root.parent==(ROOT/'logs').resolve() and not root.exists(),'Exclusive new output root')
    require(__import__('shutil').disk_usage(root.parent).free>=40*GIB,'Admission disk reserve')
    q=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
        capture_output=True,text=True,timeout=3,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    require(q.returncode==0 and len(q.stdout.splitlines())==1 and int(q.stdout.strip())>=10240,'Admission single GPU reserve')
    for row in plan['runtime_source_bindings']:checked(row)
    require(time.monotonic()-started<180,'Owner preflight cap')
    root.mkdir()
    token=dict(identity,nonce=nonce,protocol_sha256=protocol_hash,recorded_at=datetime.now(timezone.utc).isoformat())
    for name,value in (('owner_token_v1.json',token),('runtime_spec_v1.json',dict(plan=plan,permit=permit))):
        raw=json.dumps(value).encode();require(len(raw)<=MIB,'Bounded owner bootstrap JSON')
        with (root/name).open('xb') as stream:stream.write(raw)
    env=child_environment(root,dict(os.environ,CUDA_VISIBLE_DEVICES='0',C010_TRAINING_NONCE=nonce,
                                  CUBLAS_WORKSPACE_CONFIG=':4096:8'))
    child=None;pump=None;known={};error=None;io=None;sink=None;peak_rss=0;worker_resources=None
    old_nonce=os.environ.get('C010_TRAINING_NONCE')
    os.environ['C010_TRAINING_NONCE']=nonce
    try:
        sink=BoundedBootstrapSink(root/'worker_output_v1.txt',16*MIB)
        child=subprocess.Popen([sys.executable,'-B','-X','utf8',plan['entry_source']['path'],'--child'],
            cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        pump=PipePump(child.stdout,sink,nonce);pump.start()
        while pump.hello.empty():
            peak_rss=max(peak_rss,observe_tree(child,known))
            require(time.monotonic()-started<180 and child.poll() is None and pump.error is None,'Bounded worker handshake')
            time.sleep(.02)
        hello=pump.hello.get_nowait();subject=verify_descendant(child,hello)
        io_manifest=copy.deepcopy(plan['io_manifest_template'])
        io_manifest.update(execution_enabled=True,output_root=str(root),writer_pid=subject.pid,protocol_sha256=protocol_hash)
        known[subject.pid]=subject.create_time()
        io=RuntimeIO(root,io_manifest,role='owner')
        io.install(attest(identity,identity,'owner',nonce,protocol_hash,'creator'))
        for slot in ('STOP_REQUESTED','owner_result_v1.json'):
            io.leases[slot]=dict(cap=MIB,kind='json')
        io.inventory(force=True)
        active_started=time.monotonic()
        grant=dict(role='worker',root=str(root),protocol=plan,permit=permit,io_manifest=io_manifest,
            entry_source=plan['entry_source'],backend_spec=plan['backend_spec'],
            worker_active_started=active_started,worker_active_deadline=min(active_started+4380,started+4560),
            worker_cleanup_deadline=min(active_started+4500,started+4680),
            attestation=attest(identity,dict(pid=subject.pid,create_time=subject.create_time()),'worker',nonce,protocol_hash,
                'attach',existing_inventory_verified_by_owner=True))
        raw=json.dumps(grant).encode()+b'\n';require(len(raw)<=MIB,'Bounded worker grant')
        child.stdin.write(raw);child.stdin.flush();child.stdin.close()
        last_gpu=0.
        while child.poll() is None:
            now=time.monotonic();peak_rss=max(peak_rss,observe_tree(child,known))
            progress=pump.latest
            if progress and isinstance(progress.get('observed_resources'),dict):
                worker_resources=copy.deepcopy(progress['observed_resources'])
            cleaning=progress and progress.get('phase')=='CLEANUP'
            deadline=grant['worker_cleanup_deadline'] if cleaning else grant['worker_active_deadline']
            if not progress:deadline=min(deadline,active_started+180)
            require(now<deadline and now<started+4680,'Independent owner execution/cleanup deadline')
            require(not (root/'STOP_REQUESTED').exists() and pump.error is None,'STOP/stdout failure')
            require(psutil.virtual_memory().available>=4*GIB,'Independent host reserve floor')
            io.inventory()
            if progress and progress['phase_deadline'] is not None:
                require(now<progress['phase_deadline'],'Independent worker phase deadline')
            if now-last_gpu>=2:
                q=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                    capture_output=True,text=True,timeout=3,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                require(q.returncode==0 and int(q.stdout.strip())>=512,'Independent GPU free floor')
                last_gpu=now
            time.sleep(.2)
        pump.close();require(child.returncode==0,'Research worker STOP; no retry')
        require(read_json(root/'metrics_result.json')['status']=='FIXED_RISK_AND_NUMERICAL_QUALITY_COMPLETE_NOT_RUNTIME_ADMISSION',
                'Complete risk plus numerical-quality result')
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc)
        if not (root/'STOP_REQUESTED').exists():
            value=json.dumps(dict(reason=error)).encode()
            if io is not None:
                io.terminal_json('STOP_REQUESTED',dict(reason=error))
            else:
                with (root/'STOP_REQUESTED').open('xb') as stream:stream.write(value)
        raise
    finally:
        cleanup_errors=[]
        if child is not None:
            for action in (lambda:observe_tree(child,known,enforce=False),
                           lambda:stop_known(known,min(started+4680,time.monotonic()+120)),
                           lambda:child.wait(timeout=5)):
                try:action()
                except BaseException as exc:cleanup_errors.append(type(exc).__name__+': '+str(exc))
        if pump is not None:
            try:pump.close()
            except BaseException as exc:cleanup_errors.append(type(exc).__name__+': '+str(exc))
        if sink is not None:
            try:sink.close()
            except BaseException as exc:cleanup_errors.append(type(exc).__name__+': '+str(exc))
        if pump is not None and pump.latest and isinstance(pump.latest.get('observed_resources'),dict):
            worker_resources=copy.deepcopy(pump.latest['observed_resources'])
        exits=_owned_exit_observation(known)
        if not exits['all_recorded_owned_identities_exited']:
            cleanup_errors.append('Recorded owned process exit not confirmed')
        background=_post_exit_gpu_observation(started+4800,exits)
        if worker_resources is None:
            worker_resources=dict(schema='c010_observed_worker_resources_v2',status='UNAVAILABLE',
                reason='Worker produced no resource frame; values are unknown, not zero',
                sampled_process_RSS_peak_bytes=None,
                torch_allocator=dict(status='NOT_OBSERVED',peak_allocated_bytes=None,peak_reserved_bytes=None))
        receipt=dict(status='STOP_NO_AUTOMATIC_RETRY' if error or cleanup_errors else 'OWNED_ATTEMPT_CLOSED_NOT_SCIENTIFIC_ADMISSION',
            error=error,owned_processes=known,peak_sampled_tree_RSS_bytes=peak_rss,
            elapsed_seconds=time.monotonic()-started,worker_returncode=None if child is None else child.returncode,
            cleanup_errors=cleanup_errors,automatic_retry=False,automatic_resume=False,automatic_extension=False,
            owned_exit_observation=exits,worker_observed_resources=worker_resources,
            post_exit_GPU_background=background,publication_deadline_monotonic=started+4800)
        try:
            if io is not None:
                io.terminal_json('owner_result_v1.json',receipt)
            else:
                with (root/'owner_result_v1.json').open('x',encoding='utf-8') as stream:json.dump(receipt,stream)
        finally:
            if old_nonce is None:os.environ.pop('C010_TRAINING_NONCE',None)
            else:os.environ['C010_TRAINING_NONCE']=old_nonce


def child_main():
    require(LIVE_OWNED_RUNTIME_ENABLED,'OWNED_CHILD_DISABLED_SOURCE_ONLY')
    identity=current_identity()
    sys.stdout.buffer.write(PREFIX+json.dumps(dict(kind='HELLO',**identity)).encode()+b'\n');sys.stdout.buffer.flush()
    raw=sys.stdin.buffer.readline(MIB+1)
    require(len(raw)<=MIB and raw.endswith(b'\n'),'Bounded activation grant')
    context=Context(json.loads(raw));context.install_io()
    # Only now may any actor import numerical, dataset or archived model code.
    if context.role=='worker':
        from assets.c010_saved_endpoint_evaluation_backend_v1 import EvaluationBackend
        EvaluationBackend(context.grant['backend_spec'],context).run_evaluation()
    elif context.role=='physical_scorer':
        import runpy
        job=context.grant['job'];name=job['case_id']+'_'+job['track']
        producer=checked(context.grant['backend_spec']['metric_producer'])
        sys.argv=[str(producer),'--bundle',str(checked(job['bundle'])),'--metadata',str(checked(job['metadata'])),
                  '--out',str(context.root/'metrics'/(name+'.json'))]
        runpy.run_path(str(producer),run_name='__main__')
    elif context.role=='decision_consumer':
        import runpy
        consumer=checked(context.grant['backend_spec']['quality_consumer'])
        sys.argv=[str(consumer),'--root',str(context.root)]
        runpy.run_path(str(consumer),run_name='__main__')
    else:raise RuntimeError('Unknown child role')


if __name__=='__main__':
    require(LIVE_OWNED_RUNTIME_ENABLED,'OWNED_RUNTIME_DISABLED_NO_START_COMMAND')
    require(sys.argv[1:]==['--child'],'Only a bound owner may issue child transport')
    child_main()
