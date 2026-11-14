"""One fixed full-pair entry. A separate explicit start context is mandatory.

Import and the prepared start_REQUIRED file do not launch anything. Training,
evaluation and CPU children have separate scopes and fresh process identities.
"""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
import traceback
import types

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets.c010_antithetic_learning_backend_v1 import Limits,OwnedOutput,require
from assets.c010_antithetic_full_training_services_v1 import FULL_LIMITS,PER_ARM,FullTrainingLease,FullTrainingServices,FixedTrainingBudget
from assets.c010_antithetic_full_training_port_v1 import _owned_training_stage
from assets.c010_antithetic_full_owner_controls_v1 import FamilyQuota,FullOwnerSupervisor
from assets.c010_antithetic_pair_supervision_v1 import WorkerResourceProbe,original_process_controls
from assets.c010_antithetic_probe_services_v1 import actual_identity,canonical_sha
from assets.c010_antithetic_probe_transport_v1 import read_packet,write_packet
from assets import c010_antithetic_full_evaluation_scope_v1 as E
from assets import c010_saved_endpoint_evaluation_runtime_v1 as R
from assets import c010_antithetic_pair_real_ports_v1 as P

PREP=ROOT/'logs/c010_antithetic_full_pair_execution_LAN_20261107_v4'
OUTPUT=ROOT/'logs/c010_antithetic_full_pair_real_LAN_20261107_once_v4'
CPU_ENTRY=ROOT/'assets/c010_antithetic_full_pair_cpu_entry_lan_v4.py'
COUNTS=dict(training_root_calls=6020,training_VJPs=6020,updates=1510,evaluation_root_calls=24768)


def legacy_adam_hash_input(value):
    # PyTorch 2.7 adds this False default in Adam.__setstate__; omit ONLY that
    # metadata field when using the archived 2.1 digest. Native Adam is untouched.
    if not isinstance(value,dict) or not {'state','param_groups'}.issubset(value):return value
    groups=[]
    for group in value['param_groups']:
        if 'decoupled_weight_decay' in group:
            require(group['decoupled_weight_decay'] is False,'Only original coupled Adam metadata')
        groups.append({k:v for k,v in group.items() if k!='decoupled_weight_decay'})
    result=copy.copy(value);result['param_groups']=groups
    return result


def platform_cold_type(helper_bindings):
    from assets.c010_antithetic_pair_cold_v1 import compile_private_cold_type
    Parent=compile_private_cold_type(helper_bindings)
    class PlatformCold(Parent):
        def _install_archive(self):
            Parent._install_archive(self)
            original=self.nested_hash
            self.nested_hash=lambda value:original(legacy_adam_hash_input(value))
    return PlatformCold


def platform_training_port():
    from contextlib import contextmanager
    from assets import c010_antithetic_full_training_port_v1 as port
    from assets.c010_antithetic_probe_source_v4 import ClosedSourceV4Factory
    original=ClosedSourceV4Factory._open_body.__wrapped__
    cloned=types.FunctionType(original.__code__,dict(original.__globals__,compile_private_cold_type=platform_cold_type),original.__name__,original.__defaults__,original.__closure__)
    Factory=type('PlatformClosedSourceV4Factory',(ClosedSourceV4Factory,),{'_open_body':contextmanager(cloned)})
    original=port._owned_training_stage
    return types.FunctionType(original.__code__,dict(original.__globals__,ClosedSourceV4Factory=Factory),original.__name__,original.__defaults__,original.__closure__)


_owned_training_stage=platform_training_port()



CARRIED_RESEARCH_SECONDS=22.81299999996554

def research_budget_origins(issued):
    require(issued>CARRIED_RESEARCH_SECONDS,'Valid same-host budget origin')
    return issued,issued-CARRIED_RESEARCH_SECONDS


def binding(path,deadline=None):
    p=Path(path).resolve();h=hashlib.sha256();size=0
    with p.open('rb') as f:
        for raw in iter(lambda:f.read(1<<20),b''):
            if deadline is not None:require(time.monotonic()<deadline,'Hash/readback inside fixed deadline')
            h.update(raw);size+=len(raw)
    return dict(path=str(p),bytes=size,sha256=h.hexdigest())


def bound_json(b):
    require(b['bytes']<=1<<20 and binding(b['path'])==b,'Bound current control metadata')
    return json.loads(Path(b['path']).read_text(encoding='utf-8'))


def validate_start(context,definition):
    require(context['schema']=='c010_full_pair_explicit_start_v1' and context['formal_start_authorized'] is True
        and context['training_authorized'] is True and context['evaluation_authorized'] is True
        and type(context['user_instruction']) is str and context['user_instruction'].strip()
        and context['single_attempt'] is True and context['automatic_retry'] is False,
        'Explicit formal full-comparison start required; ordinary heartbeat is not a start')
    require(context['expected_counts']==COUNTS and context['limits']==FULL_LIMITS
        and Path(context['output_root']).resolve()==OUTPUT and definition['limits']==FULL_LIMITS,
        'Only the reviewed five-epoch pair and full original quality panel')
    require(definition['schema']=='c010_full_pair_execution_definition_v1','One frozen full execution definition')
    require(Path(context['definition_binding']['path']).resolve()==PREP/'definition_lan_v4.json'
        and canonical_sha(definition)==context['definition_sha256'],'Exact reviewed execution definition')
    previous=bound_json(context['prior_research_binding'])
    require(previous['status']=='STOP' and previous.get('cumulative_research_elapsed_seconds',previous['elapsed_seconds'])==CARRIED_RESEARCH_SECONDS
        and previous['actual_updates_certified'] is None and previous['possible_partial_step'] is None,
        'Previous actual time and unknown native counts must survive')
    for name,sha in definition['source_bindings'].items():
        require(binding(ROOT/name)['sha256']==sha,'Frozen source: '+name)


def training_definition(definition):
    result=copy.deepcopy(definition['training_definition'])
    result.update(schema='c010_full_pair_training_services_definition_v1',limits=copy.deepcopy(FULL_LIMITS),
        training_authorized=True,generation_authorized=False,scoring_authorized=False)
    result['source_bindings']=copy.deepcopy(definition['source_bindings'])
    result['read_files']=sorted(set(result['read_files']+[str(ROOT/name) for name in definition['source_bindings']]))
    return result


class PairTrainingServices(FullTrainingServices):
    def exclusive_learning_root(self,arm):
        self.lease.check('LEARNING_SCOPE')
        require(arm==self.lease.contract['stage'].removeprefix('TRAIN_'),'Current training arm')
        path=self.root/'evidence/learning'
        require(not path.exists(),'OwnedOutput itself must create the exclusive learning root')
        return path


class PairEvaluationIO(E.EvaluationIO):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.rules.update({'pair_completion.json':dict(kind='json',cap=1<<20,writers=['worker'],mode='create_once'),
            'cpu_identities.jsonl':dict(kind='log',cap=1<<20,writers=['worker'],mode='append')})


def captured_CPU_transport(parent,role,*,job=None):
    before_cleanup=[]
    def observe(child,known,*,enforce=True):
        rss=E.observe_current_tree(child,known,enforce=enforce)
        for pid,created in known.items():
            if pid not in parent.known_children:
                row=dict(pid=pid,create_time=created,worker_pid=parent.grant['attestation']['subject_pid'],
                    nonce=parent.protocol['nonce'],contract_sha256=E.digest(parent.protocol),role=role)
                with parent.io.open_bounded(parent.root/'cpu_identities.jsonl','ab') as stream:
                    stream.write((json.dumps(row)+'\n').encode())
            parent.known_children[pid]=created
        return rss
    def stop(known,deadline):
        before_cleanup.append(R._owned_exit_observation(known))
        return R.stop_known(known,deadline)
    body=E.clone(R._spawn_role_transport,observe_tree=observe,stop_known=stop)
    value=body(parent,role,job=job)
    require(before_cleanup and all(row['all_recorded_owned_identities_exited'] for row in before_cleanup),
        'CPU role must exit naturally before cleanup; forced cleanup is STOP')
    parent.cpu_exit_receipts.append(dict(role=role,exits=before_cleanup[-1]))
    return value


class PairEvaluationContext(E.EvaluationContext):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.cpu_exit_receipts=[]
    install_io=E.clone(E.EvaluationContext.install_io,EvaluationIO=PairEvaluationIO)
    spawn_role=E.clone(E.EvaluationContext.spawn_role,transport=captured_CPU_transport)


class PairEvaluationServices(E.EvaluationServices):
    def _initialize_owned(self,grant,*,identity=None):
        self.context=PairEvaluationContext(grant,identity=identity);self.context.install_io()
        a=grant['attestation'];self.current_worker_identity=dict(pid=a['subject_pid'],create_time=a['subject_create_time'])
        self.helper_bindings=copy.deepcopy(self.context.protocol['helper_bindings'])
        return self


def restoration_observer(backend):
    original_rng,original_restore=backend._rng,backend._restore_rng
    backend.owner_first_rng_hash=None;backend.owner_first_rng_state=None;backend.owner_restoration_checks=0
    def equal(a,b):
        if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        if isinstance(a,(tuple,list)):return type(a) is type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        if hasattr(a,'detach'):return bool(backend.torch.equal(a,b))
        if hasattr(a,'dtype') and hasattr(a,'shape'):return bool(backend.np.array_equal(a,b))
        return bool(a==b)
    backend.owner_rng_equal=equal
    def observed_rng():
        state=original_rng()
        if backend.owner_first_rng_state is None:
            backend.owner_first_rng_state=state
            if hasattr(backend,'nested_hash'):backend.owner_first_rng_hash=backend.nested_hash(state)
        return state
    def restored(state):
        original_restore(state)
        require(equal(original_rng(),state),'Actual RNG restoration')
        backend.owner_restoration_checks+=1
    backend._rng,backend._restore_rng=observed_rng,restored


def evaluation_port():
    tree=ast.parse(Path(P.__file__).read_text(encoding='utf-8'))
    original=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluation_stage_body')
    method=copy.deepcopy(original)
    positions=[i for i,n in enumerate(method.body) if isinstance(n,ast.Assign)
        and ast.dump(n.value)==ast.dump(ast.parse('CurrentEvaluation(spec, context)',mode='eval').body)]
    require(len(positions)==1,'One evaluator construction')
    index=positions[0]+1
    method.body[index:index]=ast.parse('context.backend = backend\nrestoration_observer(backend)').body
    masked=copy.deepcopy(method);del masked.body[index:index+2]
    require(ast.dump(masked)==ast.dump(original),'Original evaluation math/panel unchanged')
    ns=dict(vars(P),restoration_observer=restoration_observer,compile_private_cold_type=platform_cold_type)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),'<full-pair-evaluation-observer>','exec'),ns)
    return ns['evaluation_stage_body']


def grant_for(contract,stage,worker):
    owner=contract['owner'];sha=canonical_sha(contract)
    if stage!='EVALUATE':
        return dict(schema='c010_full_pair_train_grant_v1',stage=stage,scope='ONE_FIXED_FIVE_EPOCH_TRAIN_ARM',
            nonce=contract['nonce'],contract_sha256=sha,owner=owner,worker=worker,root=contract['root'])
    permit=dict(schema='c010_full_pair_evaluation_permit_v1',protocol_sha256=sha,
        single_attempt=True,family=contract['family'])
    return dict(schema='c010_full_pair_evaluation_grant_v1',stage=stage,role='worker',root=contract['root'],
        owner=owner,worker=worker,protocol=contract,permit=permit,backend_spec=contract['backend_spec'],
        io_manifest=E.current_manifest(contract,worker['pid']),entry_source=binding(CPU_ENTRY),
        worker_active_started=contract['worker_active_started'],worker_active_deadline=contract['worker_active_deadline'],
        worker_cleanup_deadline=min(contract['owner_started']+10800,contract['worker_active_deadline']+120),
        attestation=R.attest(owner,worker,'worker',contract['nonce'],sha,'creator'))


def register(child,wr,c,stage,controls,known,pump=None):
    import psutil
    launcher=psutil.Process(child.pid);me=c['owner']
    require(any(p.pid==me['pid'] and p.create_time()==me['create_time'] for p in launcher.parents()),'Current launcher ownership')
    launcher_id=dict(pid=launcher.pid,create_time=launcher.create_time());known[launcher.pid]=launcher.create_time()
    deadline=min(c.get('deadline',c.get('worker_active_deadline')),time.monotonic()+30)
    expected=dict(stage=stage,nonce=c['nonce'],contract_sha256=canonical_sha(c))
    while True:
        require(time.monotonic()<deadline,'Fixed registration deadline')
        require(controls.observe_tree(child,known,enforce=False)<=16<<30,'Registration tree RSS')
        require((wr/'stdout.txt').stat().st_size<=1<<20 and (pump is None or pump.error is None),'Bounded bootstrap output')
        if Path(str(wr/'registration.json')+'.ready').exists():
            row=read_packet(wr/'registration.json')
            require({k:row[k] for k in expected}==expected,'Current stage registration token')
            actual=controls.verify_descendant(child,row)
            require(any(p.pid==me['pid'] and p.create_time()==me['create_time'] for p in actual.parents()),'Actual worker ownership')
            for p in [actual]+actual.parents():
                if p.pid==me['pid']:break
                known[p.pid]=p.create_time()
            write_packet(wr/'grant.json',grant_for(c,stage,dict(pid=actual.pid,create_time=actual.create_time())))
            return row,launcher_id,expected
        require(child.poll() is None,'Worker exited before registration');time.sleep(.02)


class FullJob:
    synthetic_only=False
    def __init__(self,child,wr,root,registration,launcher,expected,contract,pump=None):
        self.child,self.worker_root,self.root=child,wr,root
        self.registration,self.launcher_identity,self.expected=registration,launcher,expected
        self.role_contract,self.pump=contract,pump;self.cpu_known={}
    def identities(self):
        path=self.root/'evaluation/cpu_identities.jsonl'
        if self.expected['stage']!='EVALUATE' or not path.exists():return self.cpu_known
        raw=path.read_bytes();require(len(raw)<=1<<20,'Bounded CPU identity registry')
        lines=raw.splitlines()
        for index,line in enumerate(lines):
            # An append can be observed before its final newline.
            if not line:continue
            try:r=json.loads(line)
            except json.JSONDecodeError:
                require(index==len(lines)-1 and not raw.endswith(b'\n'),
                    'Only the unfinished last identity line may be pending');continue
            require(r['nonce']==self.expected['nonce'] and r['contract_sha256']==self.expected['contract_sha256']
                and r['worker_pid']==self.registration['pid'] and r['role'] in ('physical_scorer','decision_consumer'),
                'Bound current CPU identity registry')
            require(r['pid'] not in self.cpu_known or self.cpu_known[r['pid']]==r['create_time'],'Creation identity cannot change')
            self.cpu_known[r['pid']]=r['create_time']
        return self.cpu_known
    def read_telemetry(self):
        ready=self.worker_root/'monitor_ready.json'
        if not ready.exists():write_packet(ready,dict(self.expected,monitor_owns_registered_identity=True))
        if self.pump is None:
            files=sorted((self.worker_root/'evidence/telemetry').glob('*.json'))
            return None if not files else R.read_json(files[-1])
        require(self.pump.error is None,'Bounded evaluation pipe')
        t=self.pump.latest
        if t is None:return None
        require(t['nonce']==self.expected['nonce'] and t['pid']==self.registration['pid'],'Actual current evaluation telemetry')
        for key in ('phase_deadline','child_deadline'):
            if t.get(key) is not None:require(time.monotonic()<t[key],'Evaluation phase/CPU role absolute deadline')
        allocator=t['observed_resources']['torch_allocator']
        if allocator['status']!='OBSERVED':return None
        return dict(self.expected,sequence=t['seq'],cuda_allocated_bytes=allocator['peak_allocated_bytes'],
            cuda_reserved_bytes=allocator['peak_reserved_bytes'])
    def stop_requested(self):
        return (self.root/'STOP_REQUESTED').exists() or (self.worker_root/'STOP_REQUESTED').exists() or (self.worker_root/'stdout.txt').stat().st_size>1<<20
    def request_stop(self,reason):
        p=self.root/'STOP_REQUESTED'
        if not p.exists():write_packet(p,dict(reason=reason,automatic_retry=False))
    def validate_completion(self,expected):
        worker=dict(pid=self.registration['pid'],create_time=self.registration['create_time'])
        if expected['stage']=='EVALUATE':
            r=R.read_json(self.root/'evaluation/pair_completion.json')
            require({k:r[k] for k in expected}==expected and r['worker']==worker
                and r['status']=='COMPLETE_NUMERICAL_EVALUATION_NOT_QUALITY_PASS','Current complete evaluation packet')
            require(r['result']['evaluation']['counts']==dict(generation_root_calls=24000,risk_root_calls=768,
                generation_receipts=30,scoring_inputs=30,updates=0,VJPs=0),'Original full evaluation footprint')
            require(r['rng_restored'] is True and r['runtime_flags_restored'] is True
                and r['CPU_roles_completed']==31 and len(r['CPU_exit_receipts'])==31
                and all(v['exits']['all_recorded_owned_identities_exited'] for v in r['CPU_exit_receipts']),
                'Actual restoration and naturally exited CPU roles')
            require(r['CPU_identities']=={str(k):v for k,v in self.identities().items()},'Complete CPU registry/terminal agreement')
            return r['result']
        packet=read_packet(self.worker_root/'completion.json')
        require({k:packet[k] for k in expected}==expected and packet['worker']==worker and packet['error'] is None,
            'Current full training completion')
        result=packet['result'];n=packet['observed_counters'];api=packet['API_counts']
        require(result['status']=='PASS_TRAINING_ARM_ONLY_NOT_QUALITY' and result['worker']==worker
            and result['family']==str(self.root) and result['native_counters']==n,'Complete current arm')
        require(n==dict(counter_origin='REAL_BRANCH_HOOKS',completed_microbatches=1505,root_calls=3010,
            VJP_attempts=3010,VJPs_completed=3010,clip_calls=755,step_attempts=755,steps_completed=755,
            possible_partial_step=False,actual_research_updates=755),'Actual complete native training footprint')
        require(api==dict(optimizer_constructions=1,grad_attempts=3010,grad_completed=3010,clip_attempts=755,
            clip_completed=755,step_attempts=755,step_completed=755,save_attempts=5,save_completed=5,
            pairs_attempted=1505,pairs_completed=1505,checkpoints_attempted=5,epochs_completed=5,failed=False),
            'Exact independent complete training APIs')
        require(result['actual_updates_certified']==755 and result['possible_partial_step'] is False
            and result['raw_learning_result']['error'] is None and result['raw_learning_result']['cleanup_error'] is None,
            'Clean actual complete arm, never partial')
        arm=expected['stage'].removeprefix('TRAIN_');files=result['raw_learning_result']['clean_checkpoints']
        require(len(files)==5 and result['counts']==dict(root_calls=3010,VJPs=3010,updates=755,Adam_step=2265),
            'Five original complete epochs and Adam2265 counter')
        for epoch,b in zip(range(10,15),files):
            require(Path(b['path']).resolve()==self.worker_root/'evidence/learning'/arm/('e%03d.tar'%epoch)
                and 0<b['bytes']<=3<<30 and binding(b['path'],self.role_contract['deadline'])==b,
                'Current exact epoch snapshot full-file disk SHA readback')
        require({k:result['endpoint'][k] for k in ('path','bytes','sha256')}==files[-1]
            and result['endpoint']['epoch']==14 and result['endpoint']['additional_updates']==755,
            'Only fixed e014 endpoint')
        return result


class StageControls:
    def __init__(self,base,job):self.base,self.job=base,job
    def __getattr__(self,name):return getattr(self.base,name)
    def observe_tree(self,child,known,*,enforce=True):
        known.update(self.job.identities())
        return self.base.observe_tree(child,known,enforce=enforce)


def run_stage(root,stage,c,bootstrap,quota,limits,started):
    wr=root/(stage if stage!='EVALUATE' else 'EVALUATE_CONTROL');wr.mkdir()
    write_packet(wr/'bootstrap.json',dict(bootstrap,contract=c,stage=stage))
    base=original_process_controls();known={};process=pump=None;observed=None;cleanup_errors=[]
    sink=R.BoundedBootstrapSink(wr/'stdout.txt',1<<20)
    try:
        process=subprocess.Popen([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--child',str(wr)],cwd=ROOT,
            env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',C010_TRAINING_NONCE=c['nonce']),
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        pump=R.PipePump(process.stdout,sink,c['nonce']);pump.start()
        packet,launcher,expected=register(process,wr,c,stage,base,known,pump)
        job=FullJob(process,wr,root,packet,launcher,expected,c,pump if stage=='EVALUATE' else None)
        observed=FullOwnerSupervisor(quota)._watch_owned(job,StageControls(base,job),expected=expected,
            limits=limits,owner_started=started)
        known.update(job.identities())
    except BaseException as exc:
        observed=dict(status='STOP',failure=dict(type=type(exc).__name__,message=str(exc)),handoff=None)
    finally:
        if process is not None:
            for label,action in [('discover',lambda:base.observe_tree(process,known,enforce=False)),
                ('stop',lambda:base.stop_known(known,min(started+10800,time.monotonic()+300))),
                ('wait',lambda:process.wait(timeout=max(.01,min(5,started+10800-time.monotonic()))))]:
                try:action()
                except BaseException as exc:cleanup_errors.append(dict(stage=label,message=str(exc)))
        for label,action in [('pipe',lambda:pump.close(seconds=max(.01,min(5,started+10800-time.monotonic())))
            if pump is not None else None),('sink',sink.close)]:
            try:action()
            except BaseException as exc:cleanup_errors.append(dict(stage=label,message=str(exc)))
    observed=observed or dict(status='STOP',failure=dict(message='No complete stage result'),handoff=None)
    observed['outer_cleanup_errors']=cleanup_errors;observed['worker_process_created']=process is not None
    if cleanup_errors:observed['status']='STOP'
    terminal=wr/'completion.json'
    observed['worker_terminal']=None
    if stage!='EVALUATE' and Path(str(terminal)+'.ready').exists():
        try:observed['worker_terminal']=read_packet(terminal)
        except BaseException as exc:
            observed['status']='STOP';observed['terminal_read_error']=str(exc)
    return observed


def training_activity(records):
    native=[(r['supervisor'].get('worker_terminal') or {}).get('observed_counters')
        for r in records if r['stage'] in ('TRAIN_I','TRAIN_AT')]
    valid=lambda n:isinstance(n,dict) and n.get('counter_origin')=='REAL_BRANCH_HOOKS' and type(n.get('steps_completed')) is int and 0<=n['steps_completed']<=755
    known=sum(n['steps_completed'] for n in native if valid(n))
    ambiguous=any(not valid(n) or n.get('possible_partial_step') is not False for n in native)
    return dict(observed_native_counters=native,known_completed_updates=known,
        actual_updates_certified=None if ambiguous else known,possible_partial_step=None if ambiguous else False)


def owner(context_path):
    issued,started=research_budget_origins(time.monotonic());context=json.loads(Path(context_path).read_text(encoding='utf-8'))
    definition=bound_json(context['definition_binding']);validate_start(context,definition)
    root=Path(context['output_root']).resolve();require(not root.exists(),'Fresh single-attempt root; never retry an existing claim')
    root.mkdir();current=actual_identity()['current'];quota=FamilyQuota(root);records=[];error=None
    write_packet(root/'claim.json',dict(owner=current,context=binding(context_path),started=started,attempt_started=issued,carried_research_seconds=CARRIED_RESEARCH_SECONDS,prior_research_binding=context['prior_research_binding'],single_attempt=True,automatic_retry=False))
    try:
        import psutil,shutil
        free=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
            capture_output=True,text=True,check=True,timeout=10).stdout.strip().splitlines()
        resource=dict(gpu_count=len(free),gpu_free_MiB=float(free[0]) if len(free)==1 else None,host_available_bytes=psutil.virtual_memory().available,disk_free_bytes=shutil.disk_usage(root).free)
        write_packet(root/'resource_preflight_attempt.json',resource)
        require(resource['gpu_count']==1 and resource['gpu_free_MiB']*2**20>=10<<30 and resource['host_available_bytes']>=16<<30
            and resource['disk_free_bytes']>=48<<30,'Original GPU/host and family32+free16 disk preflight')
        train=training_definition(definition);parent=train['backend_spec']['parent']
        require(binding(parent['path'],started+900)==parent,'Original immutable parent full-file SHA')
        write_packet(root/'preflight.json',dict(GPU_free_MiB=free,parent_SHA_verified=True,disk_floor_bytes=48<<30))
        require(time.monotonic()<started+900,'Fixed setup deadline')
        for arm in ('I','AT'):
            now=time.monotonic();stage='TRAIN_'+arm
            c=dict(schema='c010_full_pair_train_scope_v1',stage=stage,nonce=secrets.token_hex(24),owner=current,
                root=str(root/stage),family_root=str(root),family=str(root),owner_started=started,stage_started=now,
                deadline=min(now+2700,started+10800-300),definition_sha256=canonical_sha(train),
                formal_start_authorized=True,training_authorized=True,full_pair_training_only=True,
                generation_authorized=False,scoring_authorized=False,per_arm=PER_ARM,epochs=[10,11,12,13,14],limits=FULL_LIMITS)
            observed=run_stage(root,stage,c,dict(definition_binding=context['definition_binding'],activation_binding=binding(context_path)),
                quota,Limits(**FULL_LIMITS),started)
            records.append(dict(stage=stage,supervisor=observed));write_packet(root/('stage_'+arm+'.json'),records[-1])
            require(observed['status']=='PASS_STAGE_HANDOFF_ONLY','Complete training arm and exited identity before next')
        a,b=[r['supervisor']['handoff'] for r in records]
        require(a['restore_anchor']==b['restore_anchor'] and a['restore_anchor']['Adam_step']==1510,
            'Independent identical original model/Adam/RNG/orders/schedules')
        require(binding(parent['path'],started+10800-300)==parent,'Original parent unchanged after both arms')
        endpoints=dict(E9=parent,I=a['endpoint'],AT=b['endpoint'])
        closure=root/'training_closure.json';write_packet(closure,dict(status='COMPLETE_CURRENT_TRAINING_PAIR',
            family=str(root),actual_counts=dict(root_calls=6020,VJPs=6020,updates=1510),stages=records))
        slots={slot:dict(copy.deepcopy(endpoints[arm]),arm=slot,source_arm=arm) for slot,arm in E.SLOTS.items()}
        endpoint_path=root/'endpoints_e014.json';write_packet(endpoint_path,slots)
        evdef=copy.deepcopy(definition['evaluation_definition'])
        evdef['current_code_bindings']=[dict(binding(ROOT/name),readers=list(E.ROLES)) for name in definition['source_bindings']]
        c=E.protocol_from_definition(evdef,family=str(root),family_root=root,endpoints=endpoints,
            saved_endpoints_binding=binding(endpoint_path),training_closure_binding=binding(closure),
            owner_started=started,worker_active_started=time.monotonic(),nonce=secrets.token_hex(24),formal_start_authorized=True)
        c['backend_spec'].update(execution_enabled=True,execution_ready=True)
        c['owner']=current;(root/'evaluation').mkdir()
        observed=run_stage(root,'EVALUATE',c,dict(definition_binding=context['definition_binding'],activation_binding=binding(context_path),
            endpoints=endpoints),quota,Limits(**FULL_LIMITS),started)
        records.append(dict(stage='EVALUATE',supervisor=observed));write_packet(root/'stage_EVALUATE.json',records[-1])
        require(observed['status']=='PASS_STAGE_HANDOFF_ONLY','Complete original panel, restoration and all identities exited')
        require(binding(parent['path'],started+10800-300)==parent,'Original parent unchanged after full comparison')
        quota.scan()
    except BaseException as exc:error=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
    passed=error is None and len(records)==3
    result=dict(status='COMPLETE_FULL_PAIR_NUMERICAL_COMPARISON_NOT_QUALITY_PASS' if passed else 'STOP',error=error,stages=records,
        **training_activity(records),shared_quota=quota.receipt(),
        elapsed_seconds=time.monotonic()-issued,cumulative_research_elapsed_seconds=time.monotonic()-started,carried_research_seconds=CARRIED_RESEARCH_SECONDS,default_promotion=False,quality_rules_changed=False,automatic_retry=False,queue=[])
    write_packet(root/'owner_result.json',result)
    print(json.dumps(dict(status=result['status'],actual_updates_certified=result['actual_updates_certified'],elapsed_seconds=result['elapsed_seconds'])),flush=True)
    return result


def flags(t):
    return dict(threads=t.get_num_threads(),deterministic=t.are_deterministic_algorithms_enabled(),
        warn=t.is_deterministic_algorithms_warn_only_enabled(),benchmark=t.backends.cudnn.benchmark,
        cudnn=t.backends.cudnn.deterministic,matmul_tf32=t.backends.cuda.matmul.allow_tf32,cudnn_tf32=t.backends.cudnn.allow_tf32)


def await_monitor(wr,contract,stage):
    path=wr/'monitor_ready.json';deadline=contract.get('deadline',contract.get('worker_active_deadline'))
    while not Path(str(path)+'.ready').exists():
        require(time.monotonic()<deadline and not (Path(contract['family_root'])/'STOP_REQUESTED').exists(),
            'Original role deadline/STOP while awaiting registered monitor')
        time.sleep(.01)
    row=read_packet(path)
    require({k:row[k] for k in ('stage','nonce','contract_sha256')}==dict(stage=stage,nonce=contract['nonce'],
        contract_sha256=canonical_sha(contract)),'Current owner monitor acknowledgment')


def child(worker_root):
    wr=Path(worker_root).resolve();boot=read_packet(wr/'bootstrap.json');c,stage=boot['contract'],boot['stage']
    definition=bound_json(boot['definition_binding']);context=bound_json(boot['activation_binding']);validate_start(context,definition)
    require(c['family_root']==context['output_root'] and c['formal_start_authorized'] is True,'Current full bootstrap family')
    me=actual_identity()['current'];expected=dict(stage=stage,nonce=c['nonce'],contract_sha256=canonical_sha(c))
    write_packet(wr/'registration.json',dict(me,**expected))
    deadline=c.get('deadline',c.get('worker_active_deadline'))
    while not Path(str(wr/'grant.json')+'.ready').exists():
        require(time.monotonic()<deadline,'Original role deadline while registering');time.sleep(.02)
    grant=read_packet(wr/'grant.json')
    await_monitor(wr,c,stage)
    if stage=='EVALUATE':
        services=PairEvaluationServices()._initialize_owned(grant)
        import torch
        before=flags(torch)
        result=evaluation_port()(services,boot['endpoints'],c['family'])
        ctx=services.context;b=ctx.backend
        require(b.owner_restoration_checks>0 and b.owner_rng_equal(b._rng(),b.owner_first_rng_state),'Final original RNG restored')
        require(flags(torch)==before,'Original runtime flags restored')
        require(len(ctx.role_completed)==31 and len(ctx.cpu_exit_receipts)==31,'Complete original CPU scoring roles')
        ctx.observe_resources(torch,b.device,force=True);ctx.check(force=True)
        terminal=dict(expected,worker=me,status=result['status'],result=result,rng_restored=True,runtime_flags_restored=True,
            CPU_roles_completed=31,CPU_exit_receipts=ctx.cpu_exit_receipts,CPU_identities=ctx.known_children)
        services.evaluation_json('pair_completion.json',terminal)
        return
    train=training_definition(definition)
    require(c['definition_sha256']==canonical_sha(train),'Exact full training definition')
    lease=FullTrainingLease(grant,c);lease.check('PUBLISH');probe=WorkerResourceProbe()
    budget=FixedTrainingBudget(Limits(**FULL_LIMITS),probe.sample,lease=lease,started=c['owner_started'])
    output=OwnedOutput(wr/'evidence',budget);services=PairTrainingServices();result=error=None
    try:
        services._initialize_owned(lease,train,probe=probe,budget=budget,output=output)
        result=_owned_training_stage(services,stage.removeprefix('TRAIN_'),c['family'])
    except BaseException as exc:error=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
    finally:
        if getattr(services,'guard',None) is not None:services.close()
    counter=getattr(services,'observation_counter',None);guard=getattr(services,'guard',None)
    native=None if counter is None else counter.receipt()
    packet=dict(expected,worker=me,status='STOP' if error or result is None else result['status'],error=error,result=result,
        observed_counters=native,API_counts=None if guard is None else guard.receipt(),
        actual_updates_certified=None if native is None or native['possible_partial_step'] else native['steps_completed'],
        possible_partial_step=None if native is None else native['possible_partial_step'])
    write_packet(wr/'completion.json',packet)
    if error or result['status']!='PASS_TRAINING_ARM_ONLY_NOT_QUALITY':raise SystemExit(1)


if __name__=='__main__':
    require(len(sys.argv)==3 and sys.argv[1] in ('--owner','--child'),'Exact full-pair entry mode')
    require('torch' not in sys.modules,'Configure deterministic CUDA before Torch import')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
    (owner if sys.argv[1]=='--owner' else child)(sys.argv[2])
