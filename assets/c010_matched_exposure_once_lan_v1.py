"""Independent single matched-exposure30/full-panel owner and registered child.

Requires a frozen bound definition and standing-authorized once context. Import
does not execute the owner. No old claim/root or unused budget is accepted.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_antithetic_full_pair_once_lan_v4 as V
from assets import c010_antithetic_full_owner_controls_v1 as F
from assets import c010_matched_exposure_training_v1 as T
from assets import c010_matched_exposure_evaluation_scope_v1 as E
from assets import c010_matched_exposure_evaluation_math_v1 as N
from assets.c010_antithetic_learning_backend_v1 import Limits,OwnedOutput,require
from assets.c010_antithetic_pair_supervision_v1 import WorkerResourceProbe
from assets.c010_antithetic_probe_services_v1 import actual_identity,canonical_sha
from assets.c010_antithetic_probe_transport_v1 import read_packet,write_packet

PREP=ROOT/'logs/c010_matched_exposure_execution_CPU_20261108_v1'
OUTPUT=ROOT/'logs/c010_matched_exposure_real_LAN_20261108_once_v1'
CPU_ENTRY=ROOT/'assets/c010_matched_exposure_cpu_entry_lan_v1.py'
PROPOSAL_SHA='25777c6706f11e8f1cf0d890dc9e366deb5c3f129d986d432cf1beeb6756ffab'


def bound_json(b):
    require(b['bytes']<=1<<20 and V.binding(b['path'])==b,'Bound small current control metadata')
    return json.loads(Path(b['path']).read_text('utf-8'))


def validate(context,definition):
    require(context['schema']=='c010_matched_exposure_once_start_v1' and context['standing_autonomy_authorized'] is True
        and context['formal_start_authorized'] is True and context['single_attempt'] is True
        and context['automatic_retry'] is False and context['old_budget_reused'] is False,
        'One current bounded independent scientific context, no repeated start token')
    require(definition['schema']=='c010_matched_exposure_execution_definition_v1'
        and definition['limits']==T.SHORT_LIMITS and definition['per_arm']==T.PER_ARM
        and definition['stream_seeds']==T.SEEDS and definition['new_evaluation_counts']==N.COUNTS
        and Path(context['output_root']).resolve()==OUTPUT and context['definition_sha256']==canonical_sha(definition),
        'Exact reviewed dose, original math, whole-panel counts and budget')
    require(definition['scientific_proposal']['sha256']==PROPOSAL_SHA
        and V.binding(definition['scientific_proposal']['path'])==definition['scientific_proposal'],'Frozen scientific design')
    material=bound_json(definition['material_index'])
    require(material['status']=='COMPLETE_MATCHED_EXPOSURE_BANK_AND_BASELINE_IDENTITIES'
        and set(material['banks'])=={'Expose88','Expose99'},'Both actual restricted banks and complete E9 reuse proof')
    for name,sha in definition['source_bindings'].items():
        require(V.binding(ROOT/name)['sha256']==sha,'Exact old and new source: '+name)
    return material


def training_definition(definition,arm):
    result=copy.deepcopy(definition['training_definition'])
    material=bound_json(definition['material_index'])
    result.update(schema='c010_matched_exposure_training_services_v1',limits=copy.deepcopy(T.SHORT_LIMITS),
        training_authorized=True,generation_authorized=False,scoring_authorized=False,
        exposure_bank=material['banks'][T.SLOTS[arm]],source_bindings=copy.deepcopy(definition['source_bindings']))
    result['read_files']=sorted(set([p for p in result['read_files'] if Path(p).suffix!='.npz']
        +[str(ROOT/name) for name in definition['source_bindings']]+[result['exposure_bank']['binding']['path']]))
    return result


def grant_for(contract,stage,worker):
    owner=contract['owner'];sha=canonical_sha(contract)
    if stage!='EVALUATE':
        return dict(schema='c010_matched_exposure_training_grant_v1',stage=stage,
            scope='ONE_FIXED_MATCHED_EXPOSURE_30_UPDATE_ARM',nonce=contract['nonce'],contract_sha256=sha,
            owner=owner,worker=worker,root=contract['root'])
    permit=dict(schema='c010_matched_exposure_evaluation_permit_v1',protocol_sha256=sha,single_attempt=True,family=contract['family'])
    return dict(schema='c010_matched_exposure_evaluation_grant_v1',stage=stage,role='worker',root=contract['root'],
        owner=owner,worker=worker,protocol=contract,permit=permit,backend_spec=contract['backend_spec'],
        io_manifest=E.manifest(contract,worker['pid']),entry_source=V.binding(CPU_ENTRY),
        worker_active_started=contract['worker_active_started'],worker_active_deadline=contract['worker_active_deadline'],
        worker_cleanup_deadline=min(contract['owner_started']+7200,contract['worker_active_deadline']+120),
        attestation=V.R.attest(owner,worker,'worker',contract['nonce'],sha,'creator'))


class SharedQuota:
    """One aggregate32GiB across every declared old/new family; stat only."""
    def __init__(self,root,others):
        self.root=Path(root).resolve();self.stopped=False;self.maximum=0;self.samples=0;self.last=None
        roots=list(dict.fromkeys([str(self.root)]+[str(Path(p).resolve()) for p in others]))
        self.quotas=[];self.absent=[]
        for value in roots:
            p=Path(value)
            require(p.is_relative_to(ROOT/'logs') or p.is_relative_to(ROOT/'.lan-runtime'), 'Exact declared project family metadata')
            if not p.exists():self.absent.append(value);continue
            q=object.__new__(F.FamilyQuota);q.root=p;q.stopped=False;q.last=None;q.max_bytes=0;q.samples=0
            self.quotas.append(q)
    def scan(self,root=None):
        require(not self.stopped and (root is None or Path(root).resolve()==self.root),'Same aggregate quota, no reset')
        total=0
        try:
            for q in self.quotas:total+=q.scan()
            self.last=total;self.maximum=max(total,self.maximum);self.samples+=1
            require(total<=32<<30,'All declared old/new families and partials combined32GiB')
            return total
        except BaseException:
            self.stopped=True;raise
    def receipt(self):
        return dict(scope='ALL_DECLARED_OLD_AND_NEW_FAMILIES_COMBINED',cap_bytes=32<<30,
            current_family=str(self.root),maximum_observed_named_bytes=self.maximum,last_named_bytes=self.last,
            samples=self.samples,stopped=self.stopped,initially_absent_roots=self.absent,
            roots=[q.receipt() for q in self.quotas],native_transient_overshoot_precluded=False)


_issued=E.constant_clone(F.issued_deadline,E.SCHEMA_REPLACEMENTS | {'c010_full_pair_train_scope_v1':'c010_matched_exposure_training_contract_v1',2700:900},
    globals_changes={'FULL_LIMITS':T.SHORT_LIMITS})


class Supervisor(F.FullOwnerSupervisor):
    def __init__(self,quota):
        self.quota=quota;self._monitor=T.clone(F.monitor_body(quota)[1],issued_deadline=_issued)


class Job(V.FullJob):
    def validate_completion(self,expected):
        worker=dict(pid=self.registration['pid'],create_time=self.registration['create_time'])
        if expected['stage']=='EVALUATE':
            packet=V.R.read_json(self.root/'evaluation/pair_completion.json')
            require({k:packet[k] for k in expected}==expected and packet['worker']==worker
                and packet['result']['status']=='COMPLETE_MATCHED_EXPOSURE_NUMERICAL_EVALUATION_NOT_QUALITY_ADMISSION',
                'Exact complete current evaluation terminal')
            result=packet['result']
            require(result['counts']==N.COUNTS and result['RNG_restored'] is True and result['runtime_flags_restored'] is True
                and len(result['CPU_exit_receipts'])==21 and result['actual_new_evaluation_root_calls']==16512
                and result['carried_evaluation_root_calls']==8256 and result['updates']==result['VJPs']==0,
                'Full comparable original panel with true new/carried counts and runtime witnesses')
            require(packet['CPU_identities']=={str(k):v for k,v in self.identities().items()},'Actual current CPU identities and complete registry agree')
            return result
        packet=read_packet(self.worker_root/'completion.json')
        require({k:packet[k] for k in expected}==expected and packet['worker']==worker and packet['error'] is None,
                'Actual current short-training terminal')
        r=packet['result'];n=packet['observed_counters'];api=packet['API_counts']
        require(r['status']=='PASS_TRAINING_ARM_ONLY_NOT_QUALITY' and r['worker']==worker
            and r['family']==str(self.root) and r['native_counters']==n,'Exact independent training result')
        require(n==dict(counter_origin='REAL_BRANCH_HOOKS',completed_microbatches=60,root_calls=120,VJP_attempts=120,VJPs_completed=120,
            clip_calls=30,step_attempts=30,steps_completed=30,possible_partial_step=False,actual_research_updates=30),
            'Actual native120/120/30, not fake counters')
        require(api==dict(optimizer_constructions=1,grad_attempts=120,grad_completed=120,clip_attempts=30,clip_completed=30,
            step_attempts=30,step_completed=30,save_attempts=1,save_completed=1,pairs_attempted=60,pairs_completed=60,
            checkpoints_attempted=1,epochs_completed=1,failed=False),'Independent original API footprint')
        require(r['actual_updates_certified']==30 and r['possible_partial_step'] is False
            and r['counts']==dict(root_calls=120,VJPs=120,updates=30,Adam_step=1540)
            and r['dose']['exposure_per_window']==[240]*4 and r['dose']['background_presentations']==6720,
            'Frozen exact dose and no partial update')
        require(all(packet['host_restoration'][k] is True for k in ('RNG_restored','flags_restored','numpy_error_flags_restored')),
                'Actual current-role host restoration, never assumed finally success')
        arm=expected['stage'].removeprefix('TRAIN_');files=r['raw_learning_result']['clean_checkpoints']
        require(len(files)==1 and Path(files[0]['path']).resolve()==self.worker_root/'evidence/learning'/arm/'update0030.tar'
            and V.binding(files[0]['path'],self.role_contract['deadline'])==files[0]
            and {k:r['endpoint'][k] for k in ('path','bytes','sha256')}==files[0], 'One immutable fixed update0030 disk SHA')
        return r


_register=T.clone(V.register,grant_for=grant_for)
run_stage=E.constant_clone(V.run_stage,{10800:7200},globals_changes=dict(__file__=__file__,register=_register,FullJob=Job,FullOwnerSupervisor=Supervisor))


def activity(records):
    native=[(r['supervisor'].get('worker_terminal') or {}).get('observed_counters') for r in records if r['stage'].startswith('TRAIN_')]
    valid=lambda n:isinstance(n,dict) and n.get('counter_origin')=='REAL_BRANCH_HOOKS' and type(n.get('steps_completed')) is int and 0<=n['steps_completed']<=30
    known=sum(n['steps_completed'] for n in native if valid(n))
    ambiguous=any(not valid(n) or n.get('possible_partial_step') is not False for n in native)
    return dict(observed_native_counters=native,known_completed_updates=known,
        actual_updates_certified=None if ambiguous else known,possible_partial_step=None if ambiguous else False)


def owner(context_path):
    started=time.monotonic();context=json.loads(Path(context_path).read_text('utf-8'));definition=bound_json(context['definition_binding'])
    material=validate(context,definition);require(not OUTPUT.exists(),'Never reuse a root/claim')
    OUTPUT.mkdir();identity=actual_identity()['current'];records=[];error=None
    quota=SharedQuota(OUTPUT,definition['shared_family_roots'])
    write_packet(OUTPUT/'claim.json',dict(owner=identity,context=V.binding(context_path),started=started,single_attempt=True,
        independent_research_cap_seconds=7200,old_budget_reused=False,automatic_retry=False))
    try:
        import psutil,shutil,subprocess
        free=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10).stdout.strip().splitlines()
        resource=dict(gpu_count=len(free),gpu_free_MiB=float(free[0]) if len(free)==1 else None,
            host_available_bytes=psutil.virtual_memory().available,disk_free_bytes=shutil.disk_usage(OUTPUT).free)
        write_packet(OUTPUT/'resource_preflight.json',resource)
        require(resource['gpu_count']==1 and resource['gpu_free_MiB']>=10240 and resource['host_available_bytes']>=16<<30
            and resource['disk_free_bytes']>=48<<30,'Original exact combined GPU/RAM/disk startup gates')
        parent=definition['training_definition']['backend_spec']['parent'];require(V.binding(parent['path'],started+300)==parent,'Original E9 full-file SHA')
        quota.scan();require(time.monotonic()<started+300,'Model-internal setup cap300')
        for arm in ('I','AT'):
            stage='TRAIN_'+arm;now=time.monotonic();train=training_definition(definition,arm)
            c=dict(schema='c010_matched_exposure_training_contract_v1',stage=stage,nonce=secrets.token_hex(24),owner=identity,
                root=str(OUTPUT/stage),family_root=str(OUTPUT),family=str(OUTPUT),owner_started=started,stage_started=now,
                deadline=min(now+900,started+7200-300),definition_sha256=canonical_sha(train),formal_start_authorized=True,
                training_authorized=True,generation_authorized=False,scoring_authorized=False,scientific_arm=T.SLOTS[arm],
                per_arm=T.PER_ARM,epochs=[10],limits=T.SHORT_LIMITS,estimator='independent_double_noise_I',stream_seeds=T.SEEDS)
            observed=run_stage(OUTPUT,stage,c,dict(definition_binding=context['definition_binding'],activation_binding=V.binding(context_path)),quota,Limits(**T.SHORT_LIMITS),started)
            records.append(dict(stage=stage,supervisor=observed));write_packet(OUTPUT/('stage_'+arm+'.json'),records[-1])
            require(observed['status']=='PASS_STAGE_HANDOFF_ONLY','Complete current arm and actual identity exit')
        a,b=[r['supervisor']['handoff'] for r in records]
        core=lambda r:{k:v for k,v in r['restore_anchor'].items() if k!='matched_exposure'}
        require(core(a)==core(b) and core(a)['Adam_step']==1510,'Independent same original model/Adam/RNG/logical order')
        require(a['restore_anchor']['matched_exposure']['background_indices_sha256']==b['restore_anchor']['matched_exposure']['background_indices_sha256'],
                'Exactly same background sequence across two exposure policies')
        endpoints=dict(E9=parent,I=a['endpoint'],AT=b['endpoint'])
        closure=OUTPUT/'training_closure.json';write_packet(closure,dict(status='COMPLETE_MATCHED_EXPOSURE_TRAINING_PAIR',family=str(OUTPUT),
            actual_counts=dict(root_calls=240,VJPs=240,updates=60),stages=records))
        endpoint_path=OUTPUT/'endpoints_update0030.json'
        slots={slot:dict(copy.deepcopy(endpoints[arm]),arm=slot,source_arm=arm) for slot,arm in E.E.SLOTS.items()}
        write_packet(endpoint_path,slots)
        evdef=copy.deepcopy(definition['evaluation_definition'])
        evdef['current_code_bindings']=[dict(V.binding(ROOT/name),readers=list(E.E.ROLES)) for name in definition['source_bindings']]
        c=E.protocol_from_definition(evdef,family=str(OUTPUT),family_root=OUTPUT,endpoints=endpoints,
            saved_endpoints_binding=V.binding(endpoint_path),training_closure_binding=V.binding(closure),owner_started=started,
            worker_active_started=time.monotonic(),nonce=secrets.token_hex(24),material=material)
        c['backend_spec'].update(execution_enabled=True,execution_ready=True);c['owner']=identity;(OUTPUT/'evaluation').mkdir()
        observed=run_stage(OUTPUT,'EVALUATE',c,dict(definition_binding=context['definition_binding'],activation_binding=V.binding(context_path),endpoints=endpoints),quota,Limits(**T.SHORT_LIMITS),started)
        records.append(dict(stage='EVALUATE',supervisor=observed));write_packet(OUTPUT/'stage_EVALUATE.json',records[-1])
        require(observed['status']=='PASS_STAGE_HANDOFF_ONLY','Complete full original quality/cost panel and current runtime witnesses')
    except BaseException as exc:
        error=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
    final_SHA=[]
    try:
        for binding in [definition['training_definition']['backend_spec']['parent']]+[r['supervisor']['handoff']['endpoint'] for r in records
                if r['stage'].startswith('TRAIN_') and r['supervisor'].get('handoff')]:
            expected={k:binding[k] for k in ('path','bytes','sha256')}
            actual=V.binding(expected['path'],min(started+7200,time.monotonic()+300));require(actual==expected,'Final original E9/new endpoint full SHA')
            final_SHA.append(actual)
        quota.scan()
    except BaseException as exc:
        error=error or dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
    result=dict(status='COMPLETE_MATCHED_EXPOSURE_FULL_NUMERICAL_PANEL_NOT_QUALITY_ADMISSION' if error is None and len(records)==3 else 'STOP',
        error=error,stages=records,**activity(records),immutable_full_SHA_readbacks=final_SHA,shared_quota=quota.receipt(),
        elapsed_seconds=time.monotonic()-started,independent_research_cap_seconds=7200,old_budget_reused=False,
        automatic_retry=False,automatic_resume=False,default_promotion=False,quality_rules_changed=False)
    write_packet(OUTPUT/'owner_result.json',result)
    print(json.dumps(dict(status=result['status'],actual_updates_certified=result['actual_updates_certified'],elapsed_seconds=result['elapsed_seconds'])),flush=True)
    return result


def child(worker_root):
    wr=Path(worker_root).resolve();boot=read_packet(wr/'bootstrap.json');c,stage=boot['contract'],boot['stage']
    definition=bound_json(boot['definition_binding']);context=bound_json(boot['activation_binding']);material=validate(context,definition)
    require(c['family_root']==str(OUTPUT) and c['formal_start_authorized'] is True,'Current independent family')
    me=actual_identity()['current'];expected=dict(stage=stage,nonce=c['nonce'],contract_sha256=canonical_sha(c))
    write_packet(wr/'registration.json',dict(me,**expected));deadline=c.get('deadline',c.get('worker_active_deadline'))
    while not Path(str(wr/'grant.json')+'.ready').exists():
        require(time.monotonic()<deadline,'Same issued registration deadline');time.sleep(.02)
    grant=read_packet(wr/'grant.json');V.await_monitor(wr,c,stage)
    if stage=='EVALUATE':
        services=E.EvaluationServices()._initialize_owned(grant)
        result=N.evaluation_stage(services,boot['endpoints'],c['family'],material)
        services.evaluation_json('pair_completion.json',dict(expected,worker=me,result=result,CPU_identities=services.context.known_children))
        return
    arm=stage.removeprefix('TRAIN_');train=training_definition(definition,arm)
    require(c['definition_sha256']==canonical_sha(train),'Exact per-policy training definition')
    lease=T.MatchedTrainingLease(grant,c);lease.check('PUBLISH');probe=WorkerResourceProbe()
    budget=T.MatchedTrainingBudget(Limits(**T.SHORT_LIMITS),probe.sample,lease=lease,started=c['owner_started'])
    output=OwnedOutput(wr/'evidence',budget);services=T.MatchedTrainingServices();result=error=None
    try:
        services._initialize_owned(lease,train,probe=probe,budget=budget,output=output)
        result=T.train_stage(services,arm,c['family'])
    except BaseException as exc:error=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
    finally:
        if getattr(services,'guard',None) is not None:services.close()
    counter=getattr(services,'observation_counter',None);guard=getattr(services,'guard',None)
    native=None if counter is None else counter.receipt()
    write_packet(wr/'completion.json',dict(expected,worker=me,status='STOP' if error or result is None else result['status'],error=error,result=result,
        observed_counters=native,API_counts=None if guard is None else guard.receipt(),host_restoration=getattr(services,'host_restoration',None),
        actual_updates_certified=None if native is None or native['possible_partial_step'] else native['steps_completed'],
        possible_partial_step=None if native is None else native['possible_partial_step']))
    if error or result['status']!='PASS_TRAINING_ARM_ONLY_NOT_QUALITY':raise SystemExit(1)


if __name__=='__main__':
    require(len(sys.argv)==3 and sys.argv[1] in ('--owner','--child'),'Exact independent owner/child entry')
    require('torch' not in sys.modules,'Fresh process before neural imports')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
    if sys.argv[1]=='--owner':
        result=owner(sys.argv[2]);raise SystemExit(0 if result['status'].startswith('COMPLETE_') else 1)
    child(sys.argv[2])
