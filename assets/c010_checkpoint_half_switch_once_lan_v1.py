"""Single admitted half-switch experiment: independent owner and isolated roles.

No work at import. Never invokes training, the old entry points or defaults.
"""
import ast
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import secrets
import shutil
import subprocess
import sys
import time
import traceback
import types

ENTRY_STARTED=time.monotonic()

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_checkpoint_half_switch_math_v1 as M
from assets.c010_saved_endpoint_evaluation_runtime_v1 import RuntimeIO, PipePump, verify_descendant, attest, stop_known, _owned_exit_observation
from assets.c010_owned_training_io_v1 import OwnedTrainingIO
from assets.c010_completed_training_evaluation_scope_v1 import _apply_single_open
from assets.c010_owned_dependency_io_v1 import child_environment
from utils import c010_auxiliary_bundle_prepare_v1 as C

PREP=ROOT/'logs/c010_checkpoint_half_switch_CPU_20261108_v1'
OUT=ROOT/'logs/c010_checkpoint_half_switch_real_LAN_20261108_once_v1'
ENTRY=ROOT/'assets/c010_checkpoint_half_switch_once_lan_v1.py'
CAPS=dict(SETUP=60,MODEL_PREP=120,GENERATE_NEW20=1800,SCORE_NEW20=480,JSON_FIVE_COMPARISONS=120,FINAL_AUDIT_CLEANUP=120)


def binding(path, check=lambda:None):
    path=Path(path).resolve();h=hashlib.sha256();before=path.stat()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):
            check();h.update(chunk)
    after=path.stat()
    M.require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Stable input while hashing')
    return dict(path=str(path),bytes=before.st_size,sha256=h.hexdigest())


def checked(row,check=lambda:None):
    M.require(binding(row['path'],check)==row,'Exact binding: '+row['path'])
    return Path(row['path'])


def read(row,check=lambda:None):
    M.require(row['bytes']<=1<<20,'Bounded control JSON')
    return json.loads(checked(row,check).read_text('utf-8'))


def save(path,value,io=None):
    path=Path(path);raw=json.dumps(value,indent=2,allow_nan=False).encode('utf-8')
    M.require(len(raw)<=1<<20,'Single JSON1MiB')
    if not path.parent.exists():path.parent.mkdir(parents=True)
    with (io.open_bounded(path,'xb') if io else path.open('xb')) as stream:stream.write(raw)


def identity():
    import psutil
    p=psutil.Process();return dict(pid=p.pid,create_time=p.create_time())


class IO(RuntimeIO):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        rules={k:v for k,v in self.rules.items() if k.startswith(('cache/','temporary/','bound_sources/'))}
        def add(name,kind='json',cap=1<<20,writers=('worker',),mode='create_once'):
            M.require(name not in rules,'Unique new output rule')
            rules[name]=dict(kind=kind,cap=cap,writers=list(writers),mode=mode)
        for name in ('owner_token_v1.json','runtime_spec_v1.json','claim.json','resource_preflight.json','owner_result.json','STOP_REQUESTED','final_SHA.json','final_outputs.json'):
            add(name,writers=('owner',))
        for name in ('endpoints.json','generation_complete.json','scoring_jobs.json','neural_completion.json','metric_only_result.json','quality_consumer_manifest.json'):
            add(name)
        add('events.jsonl','log',16<<20,mode='append')
        for case in C.cases():
            for track in M.TRACKS:
                stem=case['id']+'_'+track
                add('captures/'+stem+'.npz','capture');add('captures/'+stem+'.json')
                add('scoring_inputs/'+stem+'.npz','score_input');add('scoring_inputs/'+stem+'.json')
                add('metrics/'+stem+'.json',writers=('physical_scorer','worker'))
                add('roles/'+stem+'.json');add('roles/'+stem+'.txt','log',1<<20,writers=('owner',),mode='append')
                add('roles/'+stem+'_exit.json',writers=('owner',))
        for stem in ('neural','decision'):
            add('roles/'+stem+'.json',writers=('worker','decision_consumer'))
            add('roles/'+stem+'.txt','log',16<<20,writers=('owner',),mode='append')
            add('roles/'+stem+'_exit.json',writers=('owner',))
        for index in range(58):add('fixed_risk/rows_%03d.json'%index,writers=('decision_consumer',))
        for name in ('row_index.json','summary.json','completion.json'):
            add('fixed_risk/'+name,writers=('decision_consumer',))
        for label,_,_ in M.PAIRS:
            for field in ('all_cost_differences','regressions'):
                for i in range(12):add('quality_decision/comparisons_%s_%s_%03d.json'%(label,field,i),writers=('decision_consumer',))
        for name in ('index.json','consumer_status.json','causal_contrasts.json'):
            add('quality_decision/'+name,writers=('decision_consumer',))
        for index in range(15):
            add('quality_decision/interactions_%03d.json'%index,writers=('decision_consumer',))
        self.rules=rules;self.directories={'','cache','temporary'}
        for name in rules:self.directories.update(p.as_posix() for p in Path(name).parents if p.as_posix()!='.')
        self.exact_project_reads={Path(row['path']).resolve() for row in self.manifest['read_only_files']}

    def _authorize_open(self,path,mode,flags):
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if not writing and path.is_relative_to(ROOT) and not path.is_relative_to(ROOT/'.venv') and not path.is_relative_to(self.root):
            # All project sources and controls are explicit, not extension-wide.
            if path.suffix=='.pyc' and not path.exists():return
            M.require(path in self.exact_project_reads,'Unbound project read: '+str(path))
            if os.path.normcase(str(path)) in self.blocked_development:
                M.require(self.generation_unlocked,'All40 barrier before GT/scalar/metric input')
        return super()._authorize_open(path,mode,flags)

    def install(self,attestation):
        _apply_single_open(self,attestation)
        # Original install/checks; only its metadata facade knows the four tracks.
        return M.clone(OwnedTrainingIO.install,C=M.facade())(self,attestation)

    unlock_generation_inputs=M.clone(OwnedTrainingIO.unlock_generation_inputs,C=M.facade())


def manifest(plan,pid):
    files=copy.deepcopy(plan['allowed_inputs'])
    return dict(execution_enabled=True,training_authorized=False,output_root=str(OUT),writer_pid=pid,
                archived_source_names=plan['archived_source_names'],read_only_files=[dict(x,readers=['worker','physical_scorer','decision_consumer']) for x in files],
                read_only_trees=[],generation_gated_files=plan['gated_inputs'],protocol_sha256=C.digest(plan))


class Role:
    def __init__(self,grant):
        import psutil
        self.grant=grant;self.plan=grant['plan'];self.me=psutil.Process();self.seq=0;self.last=0.
        self.phase=grant['phase'];self.deadline=grant['phase_deadline'];self.peak=0
        self.io=IO(OUT,manifest(self.plan,self.me.pid),role=grant['role'],assigned_metric=grant.get('assigned_metric'))
        self.io.install(grant['attestation'])
        self.torch=None;self.counts=dict(new_generation_root_calls=0,new_risk_root_calls=0,VJP=0,updates=0)

    def check(self,force=False):
        import psutil
        now=time.monotonic()
        M.require(now<min(self.deadline,self.grant['active_deadline']) and not (OUT/'STOP_REQUESTED').exists(),'Same absolute role/phase deadline or stop')
        if not force and now-self.last<.2:return
        self.last=now;rss=self.me.memory_info().rss;self.peak=max(self.peak,rss)
        M.require(rss<=16<<30 and psutil.virtual_memory().available>=4<<30,'Original RSS/free RAM limits')
        self.io.inventory()
        allocator=None
        if self.torch is not None and self.torch.cuda.is_initialized():
            a=self.torch.cuda.max_memory_allocated();r=self.torch.cuda.max_memory_reserved()
            M.require(a<=10<<30 and r<=11<<30,'Original peak CUDA allocated/reserved caps')
            allocator=dict(allocated=a,reserved=r)
        self.seq+=1
        print('\x1eC010:'+json.dumps(dict(kind='PROGRESS',nonce=self.plan['nonce'],seq=self.seq,
            phase=self.phase,phase_deadline=self.deadline,monotonic=now,rss=rss,allocator=allocator,counts=self.counts)),flush=True)

    def phase_enter(self,name):
        M.require(name in ('GENERATE_NEW20','SCORE_NEW20'),'Only original ordered neural phases')
        expected='GENERATE_NEW20' if self.phase=='MODEL_PREP' else 'SCORE_NEW20' if self.phase=='GENERATE_NEW20' else None
        M.require(name==expected,'No phase renewal/reordering')
        self.phase=name;self.deadline=min(time.monotonic()+CAPS[name],self.grant['active_deadline']);self.check(True)

    def save(self,name,value):save(OUT/name,value,self.io)

    def copy(self,row,relative):
        self.check();raw=checked(row,lambda:self.check()).read_bytes()
        M.require(len(raw)<=1<<20,'Opaque carry file1MiB')
        path=OUT/relative
        if not path.parent.exists():path.parent.mkdir(parents=True)
        with self.io.open_bounded(path,'xb') as f:f.write(raw)
        actual=binding(path);M.require(actual['sha256']==row['sha256'] and actual['bytes']==row['bytes'],'Byte-identical current carry')
        return actual


def neural(role):
    import numpy as np
    import torch
    from unittest.mock import patch
    from assets.c010_antithetic_full_pair_once_lan_v4 import platform_cold_type,flags
    from utils import c010_auxiliary_bundle_real_backend_v1 as B
    role.torch=torch
    M.require(torch.__version__=='2.7.1+cu128' and torch.cuda.is_available() and torch.get_default_dtype()==torch.float32,
              'Existing admitted remote FP32 Torch identity')
    plan=role.plan;host=None;original_flags=None;state_witness=[];primary=None;restored=None;b=None
    native_calls=dict(E=0,A=0);handles=[]
    def forbidden(*args,**kwargs):raise RuntimeError('ZERO_TRAINING_OPTIMIZER_AUTOGRAD_CHECKPOINT_FORBIDDEN')
    Private=platform_cold_type(plan['helper_bindings'])
    class Backend(Private):
        _generate=M.generation_method();_scoring_bundles=M.bundle_method()
        def _check(self):role.check()
        def _phase(self,name,seconds=None):
            role.phase_enter('GENERATE_NEW20' if name=='GENERATE_ALL30' else 'SCORE_NEW20')
        def _save_json(self,relative,value):
            if relative.startswith('captures/') and relative.endswith('.json'):
                value['policy_id']=self.plan['policy_ids'][value['track']]
            role.save(relative,value)
        def _new_trainer(self,track):return self.models[track[0]]
        def _release_trainer(self):self.trainer=None
        def dispatch_binding(self,track):return self.plan['endpoints'][track[0]]
        def dispatch_expected_sha(self,track):return self.plan['model_SHA'][track[0]]
        def dispatch_load(self,track,binding):return dict(encoder=self.models[track[0]].encoder.state_dict())
        def dispatch_hook(self,hook):
            self.current_hook=hook
            return types.SimpleNamespace(remove=lambda:None)
        def dispatch_sample(self,t,track,condition,kwargs):
            # Only inspect the same deterministic grid; no RNG draw is added.
            times=torch.linspace(1.,0.,51,device=self.device);stages=[]
            for i in range(50):
                a,z=times[i].item(),times[i+1].item();h=z-a
                for v in (a,a+.5*h,a+.5*h,z):stages.append(float((torch.full((1,),v,device=self.device)*1000.)[0].item()))
            def observe(index,selected):
                self.current_hook(None,())
                role.counts['new_generation_root_calls']+=1
            selector=M.OuterStepSelector(self.models[track[0]].encoder,self.models[track[1]].encoder,stages,observe)
            value=t.diffusion.sample_with_inpaint(selector,(1,34,192),model_kwargs=kwargs,
                                                inpaint_dict=condition,progress=False,device=self.device)
            selector.complete();return value
    try:
        b=Backend(copy.deepcopy(plan['spec']));b.plan=plan;b.out=OUT;b.np=np;b.torch=torch;b.device=torch.device('cuda:0')
        b.started=time.monotonic();b.models={};b.cfg=read(plan['spec']['original_config'])
        host=b._rng();original_flags=flags(torch)
        torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        b._install_archive()
        b.Dataset=forbidden
        with patch.object(torch.optim.Optimizer,'__init__',forbidden),patch.object(torch.Tensor,'backward',forbidden),patch.object(torch.autograd,'backward',forbidden),patch.object(torch.autograd,'grad',forbidden):
            for label in ('E','A'):
                row=plan['endpoints'][label];path=checked(row,lambda:role.check())
                trainer=Private._new_trainer(b,label)
                M.require(trainer.opt.mode=='test' and not hasattr(trainer,'opt_encoder'),'Inference-only trainer')
                state=torch.load(str(path),map_location='cpu',mmap=True)
                trainer.encoder.load_state_dict(state['encoder'],strict=True);del state
                trainer.encoder.requires_grad_(False);trainer.eval_mode()
                M.require(trainer.diffusion.sample_steps==50 and trainer.diffusion.use_rk4,'Original RK4/50')
                sha=b.nested_hash(trainer.encoder.state_dict())
                M.require(sha==plan['model_SHA'][label],'Whole parameter/BN identity')
                b.models[label]=trainer;state_witness.append(dict(model=label,before=sha,after=None))
                def native(module,args,key=label):
                    native_calls[key]+=1;role.check()
                handles.append(trainer.encoder.register_forward_pre_hook(native))
            role.check(True)
            role.save('endpoints.json',dict(immutable_fields=plan['endpoints'],model_SHA=plan['model_SHA'],policy_ids=plan['policy_ids'],
                selector='outer_step_call_index//4; first25 and last25 whole fields; duplicate midpoint contexts distinct',new_checkpoint_created=False))
            generation=read(plan['carry_generation'])
            b.carry_receipts=[];b.carry_captures={};b.carry_jobs=[]
            for old in generation['receipts']:
                if old['track'] not in ('E9','A_nine'):continue
                row=copy.deepcopy(old);track='EE' if old['track']=='E9' else 'AA';row['track']=track
                row['file']=role.copy(old['file'],'captures/'+row['case_id']+'_'+track+'.npz')
                row.update(carried_current_task=True,source_track=old['track'],policy_id=plan['policy_ids'][track])
                b.carry_receipts.append(row);b.carry_captures[row['case_id'],track]=row['file']
                role.save('captures/'+row['case_id']+'_'+track+'.json',row)
            M.require(len(b.carry_receipts)==20,'Exact twenty baseline captures')
            b.model_calls=b.generation_model_calls=16000
            receipts,captures=b._generate({track:plan['endpoints'][track[0]] for track in M.NEW})
            M.require(all(row['policy_id']==plan['policy_ids'][row['track']] for row in receipts),'All forty exact endpoint-pair/selector policy identities')
            M.facade().check_generation_barrier(receipts);role.io.unlock_generation_inputs(receipts)
            M.require(role.counts['new_generation_root_calls']==16000,'Exactly16000 real new complete-field calls')
            M.require(native_calls==dict(E=8000,A=8000),'Actual immutable root module hooks agree with selector accounting')
            for old in plan['carry_jobs']:
                track='EE' if old['track']=='E9' else 'AA';stem=old['case_id']+'_'+track
                b.carry_jobs.append(dict(case_id=old['case_id'],track=track,
                    bundle=role.copy(old['bundle'],'scoring_inputs/'+stem+'.npz'),
                    metadata=role.copy(old['metadata'],'scoring_inputs/'+stem+'.json')))
            jobs=b._scoring_bundles(receipts,captures)
            M.require(len(jobs)==40,'Twenty carried and twenty new complete score bundles')
            for item in state_witness:
                trainer=b.models[item['model']]
                item['after']=b.nested_hash(trainer.encoder.state_dict())
                M.require(item['after']==item['before'] and all(p.grad is None and not p.requires_grad for p in trainer.encoder.parameters()),'Immutable full models and no gradients')
            role.check(True)
    except BaseException:
        primary=traceback.format_exc()
    finally:
        if b is not None:
            for handle in handles:handle.remove()
            b.trainer=None
            if hasattr(b,'models'):b.models.clear()
            # Remove every local alias before empty_cache; returned predictions
            # were serialized and are no longer retained by this scope.
            for name in ('trainer','selector','state'):
                if name=='trainer':trainer=None
            gc.collect();torch.cuda.empty_cache()
            if host is not None:
                b._restore_rng(host)
                restored=b._rng_hash()==rng_digest(b,host)
            if original_flags is not None:
                torch.set_num_threads(original_flags['threads'])
                torch.use_deterministic_algorithms(original_flags['deterministic'],warn_only=original_flags['warn'])
                torch.backends.cudnn.benchmark=original_flags['benchmark'];torch.backends.cudnn.deterministic=original_flags['cudnn']
                torch.backends.cuda.matmul.allow_tf32=original_flags['matmul_tf32'];torch.backends.cudnn.allow_tf32=original_flags['cudnn_tf32']
            if hasattr(b,'old_utils_path'):sys.modules['utils'].__path__=b.old_utils_path
            if hasattr(b,'archive_path') and b.archive_path in sys.path:sys.path.remove(b.archive_path)
        flags_restored=(flags(torch)==original_flags) if original_flags is not None else None
        role.save('neural_completion.json',dict(status='COMPLETE_NEURAL_AND_BUNDLES' if primary is None else 'STOP',
            error=primary,counts=role.counts,native_root_module_hooks=native_calls,carried_generation_root_calls=16000,new_generation_root_calls=role.counts['new_generation_root_calls'],
            new_risk_root_calls=0,model_states=state_witness,RNG_restored=restored,flags_restored=flags_restored,
            CUDA_allocated_after_cleanup=torch.cuda.memory_allocated(),historical_host_RNG_flags='UNKNOWN_PRESERVED',
            VJP=0,updates=0,checkpoint_writes=0))
    if primary:raise RuntimeError(primary)
    M.require(restored is True and flags_restored is True,'Actual current neural terminal state restoration')


def rng_digest(backend,state):
    current=backend._rng()
    try:
        backend._restore_rng(state);return backend._rng_hash()
    finally:backend._restore_rng(current)


def decision(role):
    from assets.c010_current_complete_metrics_decision_once_v1 import adapted_consumer
    from assets import consume_c010_auxiliary_bundle_quality_v1 as Original
    from assets import c010_matched_exposure_evaluation_math_v1 as N
    from utils import c010_auxiliary_bundle_quality_v1 as Q
    plan=role.plan
    source_completion=read(plan['risk_completion'])
    M.risk_identity(source_completion,plan['endpoints'],plan['model_SHA'])
    rows=[]
    for row in plan['risk_parts']:rows.extend(read(row,lambda:role.check()))
    M.require(len(rows)==11136 and C.digest(rows)==plan['risk_rows_digest'],'Original complete measured risk rows SHA/order')
    selected,counts=M.selected_risk(rows);del rows
    summary=M.risk_summary(selected,read(plan['spec']['fixed_risk_definition'])['grid'])
    parts=[]
    for i in range(0,len(selected),256):
        name='fixed_risk/rows_%03d.json'%(i//256);role.save(name,selected[i:i+256]);parts.append(binding(OUT/name))
    role.save('fixed_risk/row_index.json',dict(rows=len(selected),parts=parts,canonical_sha256=C.digest(selected),counts=counts))
    role.save('fixed_risk/summary.json',summary);role.save('fixed_risk/completion.json',dict(status='DERIVED_FROM_CURRENT_MEASURED_FIELDS_NOT_NEW_RISK',
        source_risk_phase_RNG_restored=source_completion['phase_RNG_restored'],historical_host_RNG_flags='UNKNOWN_PRESERVED',**counts))
    # Collect/read/pack/unpack/write retain their original byte/time limits.
    Parent=adapted_consumer(OUT,OUT,lambda consumer:role.check())
    collect=M.compile_method(Original,'Consumer','collect',
        {"len(jobs_file['jobs']) == len(metrics_file['cases']) == 30":"len(jobs_file['jobs']) == len(metrics_file['cases']) == 40"},dict(C=M.facade()))
    class Consumer(Parent):pass
    Consumer.collect=collect
    consumer=Consumer(OUT);consumer.out.mkdir()
    error=None
    try:
        payload=consumer.collect();comparisons=M.compare_all(payload)
        # Carry the existing AA/EE decision declaration/binding; no Q rerun.
        result=dict(schema='c010_half_switch_five_original_comparisons_v1',comparisons=comparisons,
            carried_AA_vs_EE=plan['carried_decision'],new_cost_coordinates=14450,new_core_coordinates=25,
            naturalness='NOT_MEASURED',coordination='NOT_ESTABLISHED',independent_confirmation=False,
            default_promotion=False,automatic_training_extension=False,historical_host_RNG_flags='UNKNOWN_PRESERVED',
            runtime_admission='CURRENT_ROLE_EVIDENCE_ONLY_NOT_HISTORICAL_REPAIR')
        indexed,_,_=M.quality_validator()(payload)
        descriptive=[]
        for case in C.cases():
            panel={track:indexed[case['id'],track] for track in M.TRACKS}
            for profile in ('native173','segment_errors','world_hand_errors','self_motion'):
                for field in panel['EE'][profile]:
                    corners={track:(metric[profile][field]['prediction_energy'] if profile=='self_motion' else metric[profile][field])
                             for track,metric in panel.items()}
                    descriptive.append(dict(case_id=case['id'],source=case['source_key'],seed=case['seed'],metric=profile+'/'+field,
                        values=corners,interaction=corners['AA']-corners['AE']-corners['EA']+corners['EE'],
                        units='raw_prediction_energy' if profile=='self_motion' else 'original_cost_units'))
        M.require(len(descriptive)==3610,'All289 costs plus72 raw self-motion energies for each fixed case')
        interaction_parts=[]
        for i in range(0,len(descriptive),256):
            interaction_parts.append(consumer.write(consumer.out/('interactions_%03d.json'%(i//256)),descriptive[i:i+256]))
        interaction_roundtrip=[]
        for item in interaction_parts:interaction_roundtrip.extend(consumer.read(item['path'],binding=item))
        M.require(interaction_roundtrip==descriptive,'All four-corner vectors and interactions lossless')
        result['descriptive_interactions']=dict(parts=interaction_parts,length=3610,canonical_sha256=C.digest(descriptive),
            not_a_new_quality_score=True,no_unique_main_cause_fraction=True)
        # Explicit original field selected in the frozen plan; no search.
        values={track:[] for track in M.TRACKS}
        for case in C.cases():
            for track in M.TRACKS:
                metric=indexed[case['id'],track];v=metric
                for key in plan['primary_metric_path']:v=v[key]
                M.require(type(v) in (int,float),'Original scalar amplitude error')
                values[track].append(dict(case_id=case['id'],source=case['source_key'],seed=case['seed'],value=v))
        import math
        means={k:math.fsum(row['value'] for row in v)/10 for k,v in values.items()}
        signs=dict(EA_gt_EE=means['EA']>means['EE'],EA_gt_AE=means['EA']>means['AE'],AE_lt_AA=means['AE']<means['AA'])
        causal=dict(metric_path=plan['primary_metric_path'],values=values,means=means,primary_signs=signs,
            primary_hypothesis=all(signs.values()),interaction=means['AA']-means['AE']-means['EA']+means['EE'],
            total_AA_minus_EE=means['AA']-means['EE'],scope='FINITE_DISCRETE_ALGORITHM_TOTAL_EFFECT_NOT_TRUE_VELOCITY_OR_UNIQUE_CAUSE_SHARE')
        consumer.write(consumer.out/'causal_contrasts.json',causal)
        packed=consumer.pack(result);consumer.write(consumer.out/'index.json',packed)
        M.require(consumer.unpack(consumer.read(consumer.out/'index.json'))==result,'All14450 costs and benefits lossless readback')
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc);raise
    finally:
        consumer.write(consumer.out/'consumer_status.json',dict(status='COMPLETE' if error is None else 'STOP',error=error,
            input_bytes=consumer.input_bytes,output_bytes=consumer.output_bytes,new_model_calls=0,new_measurements=0,
            identity=identity(),elapsed_seconds=time.monotonic()-consumer.started),terminal=True)


def child():
    me=identity();print('\x1eC010:'+json.dumps(dict(kind='HELLO',**me)),flush=True)
    raw=sys.stdin.buffer.readline((1<<20)+1);M.require(len(raw)<=1<<20,'Bounded current role grant')
    grant=json.loads(raw);plan=grant['plan']
    M.require(grant['attestation']['subject_pid']==me['pid'] and grant['attestation']['subject_create_time']==me['create_time']
              and plan['status']=='FROZEN_HALF_SWITCH_EXECUTABLE_CLOSURE' and grant['plan_sha256']==C.digest(plan), 'Exact fresh subject/plan')
    role=Role(grant)
    try:
        if grant['kind']=='neural':neural(role)
        elif grant['kind']=='metric':
            M.require('torch' not in sys.modules,'Fresh CPU metric process')
            job=grant['job'];stem=job['case_id']+'_'+job['track']
            sys.argv=[plan['spec']['metric_producer']['path'],'--bundle',job['bundle']['path'],
                      '--metadata',job['metadata']['path'],'--out',str(OUT/'metrics'/(stem+'.json'))]
            import numpy as np
            py_state=random.getstate();np_state=np.random.get_state();np_errors=np.geterr()
            try:runpy.run_path(checked(plan['spec']['metric_producer']).as_posix(),run_name='__main__')
            finally:
                random.setstate(py_state);np.random.set_state(np_state);np.seterr(**np_errors)
            M.require(random.getstate()==py_state and all(np.array_equal(a,b) if isinstance(a,np.ndarray) else a==b for a,b in zip(np.random.get_state(),np_state)) and np.geterr()==np_errors,
                      'Actual isolated CPU metric Python/NumPy state restoration')
        else:
            M.require(grant['kind']=='decision','Only one JSON decision child');decision(role)
        role.check(True)
        if grant['kind']!='metric':role.save('roles/'+grant['kind']+'.json',dict(status='COMPLETE',identity=me,counts=role.counts,peak_RSS=role.peak))
        role.seq+=1
        print('\x1eC010:'+json.dumps(dict(kind='COMPLETE',nonce=plan['nonce'],seq=role.seq,phase=role.phase,
            phase_deadline=role.deadline,monotonic=time.monotonic(),allocator=None,identity=me,
            Python_NumPy_restored=True if grant['kind']=='metric' else 'SEE_EXPLICIT_ROLE_RECEIPT',counts=role.counts)),flush=True)
    except BaseException:
        print(traceback.format_exc(),flush=True);raise


class Sink:
    def __init__(self,path,cap=16<<20):self.stream=path.open('xb');self.cap=cap;self.size=0
    def write(self,value):
        self.size+=len(value);M.require(self.size<=self.cap,'Bounded actor stdout');self.stream.write(value)
    def flush(self):self.stream.flush()
    def close(self):self.stream.close()


class Owner:
    def __init__(self,plan):
        import psutil
        self.plan=plan;self.me=identity();self.started=ENTRY_STARTED;self.deadline=self.started+2700
        self.phase='SETUP';self.phase_deadline=self.started+60;self.known={};self.exits=[];self.last=-1.;self.max_RSS=0;self.max_named=0
        self.phase_started={'SETUP':self.started}
    def enter(self,name,started=None):
        if name==self.phase:return
        M.require(name not in self.phase_started,'Never renew a phase deadline')
        self.phase=name;self.phase_started[name]=time.monotonic() if started is None else started
        self.phase_deadline=min(self.phase_started[name]+CAPS[name],self.deadline-(0 if name=='FINAL_AUDIT_CLEANUP' else 120))
    def check(self,cheap=False):
        import psutil
        now=time.monotonic();M.require(now<min(self.deadline,self.phase_deadline),'Original total/phase hard deadline')
        M.require(not (OUT/'STOP_REQUESTED').exists(),'Owner stop')
        if cheap or now-self.last<.2:return
        self.last=now
        p=psutil.Process();processes=[p]+p.children(recursive=True);rss=0
        for process in processes:
            try:
                created=process.create_time();rss+=process.memory_info().rss
                if process.pid!=p.pid:self.known[process.pid]=created
            except psutil.NoSuchProcess:pass
        self.max_RSS=max(self.max_RSS,rss);M.require(rss<=16<<30 and psutil.virtual_memory().available>=4<<30,'Original family RSS/free RAM')
        from assets.c010_antithetic_full_owner_controls_v1 import FamilyQuota
        total=0
        for path in self.plan['shared_family_roots']+[str(OUT)]:
            if Path(path).exists():
                q=object.__new__(FamilyQuota);q.root=Path(path).resolve();q.stopped=False;q.last=None;q.max_bytes=0;q.samples=0
                total+=q.scan()
        self.max_named=max(self.max_named,total);M.require(total<=32<<30,'All declared old/new families share32GiB')
        M.require(shutil.disk_usage(OUT).free>=16<<30,'Original running disk floor')
    def run(self,kind,job=None):
        import psutil
        stem=job['case_id']+'_'+job['track'] if job else kind
        (OUT/'roles').mkdir(exist_ok=True)
        role='physical_scorer' if kind=='metric' else 'decision_consumer' if kind=='decision' else 'worker'
        env=child_environment(OUT);env.update(C010_TRAINING_NONCE=self.plan['nonce'],CUBLAS_WORKSPACE_CONFIG=':4096:8',TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
        if kind!='neural':env['CUDA_VISIBLE_DEVICES']=''
        sink=Sink(OUT/'roles'/(stem+'.txt'));pump=None;child_process=None;known={};natural=False
        start=time.monotonic()
        local_deadline=min(self.phase_deadline,start+60) if kind=='decision' else self.phase_deadline
        try:
            child_process=subprocess.Popen([sys.executable,'-B','-X','utf8',str(ENTRY),'--child'],cwd=ROOT,env=env,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            launcher=psutil.Process(child_process.pid);known[launcher.pid]=launcher.create_time();self.known.update(known)
            pump=PipePump(child_process.stdout,sink,self.plan['nonce']);pump.start()
            while pump.hello.empty():
                self.check();M.require(time.monotonic()-start<10 and child_process.poll() is None and pump.error is None,'Current child HELLO');time.sleep(.02)
            hello=pump.hello.get_nowait();subject=verify_descendant(child_process,hello)
            known[subject.pid]=subject.create_time();self.known.update(known)
            grant=dict(kind=kind,role=role,job=job,assigned_metric=stem if job else None,plan=self.plan,plan_sha256=C.digest(self.plan),
                phase=self.phase,phase_deadline=local_deadline,active_deadline=self.deadline-120,
                attestation=attest(self.me,dict(pid=subject.pid,create_time=subject.create_time()),role,self.plan['nonce'],C.digest(self.plan),'attach',
                    existing_inventory_verified_by_owner=True,assigned_metric=stem if job else None,
                    generation_manifest_binding=binding(OUT/'generation_complete.json') if kind!='neural' else None))
            packet=json.dumps(grant).encode()+b'\n';M.require(len(packet)<=1<<20,'Grant1MiB')
            child_process.stdin.write(packet);child_process.stdin.flush();child_process.stdin.close()
            last_native=None
            while child_process.poll() is None:
                self.check();M.require(pump.error is None,'Actor stdout pump')
                if kind=='neural' and pump.latest is not None:
                    frame=pump.latest;M.require(frame['monotonic']>=start,'Current telemetry clock')
                    if frame['phase']!=self.phase:
                        M.require(frame['phase'] in ('GENERATE_NEW20','SCORE_NEW20'),'Exact phase telemetry')
                        self.enter(frame['phase'],frame['phase_deadline']-CAPS[frame['phase']])
                        M.require(self.phase_deadline==frame['phase_deadline'],'Shared absolute phase deadline')
                    allocator=frame['allocator']
                    if allocator is not None:M.require(allocator['allocated']<=10<<30 and allocator['reserved']<=11<<30,'Original allocator limits')
                    M.require(time.monotonic()-frame['monotonic']<60,'Original telemetry freshness')
                elif kind=='neural':M.require(time.monotonic()-start<60,'Neural telemetry startup')
                M.require(time.monotonic()< (self.phase_deadline if kind=='neural' else local_deadline),'Existing actor deadline')
                time.sleep(.1)
            child_process.wait(timeout=5);pump.close();natural=child_process.returncode==0
            if kind=='neural' and pump.latest is not None and pump.latest['phase']!=self.phase:
                frame=pump.latest;self.enter(frame['phase'],frame['phase_deadline']-CAPS[frame['phase']])
                M.require(self.phase_deadline==frame['phase_deadline'],'Final shared neural phase deadline')
            M.require(natural and pump.latest is not None and pump.latest['kind']=='COMPLETE','Real actor STOP or missing terminal; no automatic retry')
        finally:
            try:
                if child_process is not None:
                    try:
                        root=psutil.Process(child_process.pid)
                        for p in [root]+root.children(recursive=True):known[p.pid]=p.create_time()
                    except psutil.NoSuchProcess:pass
                    stop_known(known,min(time.monotonic()+5,self.deadline));child_process.wait(timeout=5)
                if pump:pump.close()
            finally:sink.close()
            result=dict(kind=kind,assigned_metric=stem if job else None,native_exit=child_process.returncode if child_process else None,
                        natural_exit=natural,identities=known,exits=_owned_exit_observation(known),
                        terminal=pump.latest if pump else None,elapsed_seconds=time.monotonic()-start)
            self.exits.append(result);self.known.update(known)
            save(OUT/'roles'/(stem+'_exit.json'),result)
            M.require(result['exits']['all_recorded_owned_identities_exited'] is True,'Each actor creation identity exits before next role')
        return result


def owner():
    import psutil
    M.require(os.environ.get('COMPUTERNAME')=='WIN-V3J7UIJ7742' and os.environ.get('USERNAME','').lower()=='administrator',
              'Only the authorized LAN computer/account may own this run')
    plan=json.loads((PREP/'plan.json').read_text('utf-8'))
    authorization=json.loads((PREP/'start_AUTHORIZED.json').read_text('utf-8'))
    M.require(authorization['status']=='AUTHORIZED_ONCE_FROZEN_HALF_SWITCH' and authorization['standing_autonomy_authorized'] is True
        and authorization['plan_binding']==binding(PREP/'plan.json') and read(authorization['control_binding'])['status']=='PASS_AFFECTED_CONTROLS_ONLY_NOT_RESEARCH',
        'Concrete complete executable and affected controls before activation')
    controls=read(authorization['control_binding'])
    M.require(controls['plan_binding']==binding(PREP/'plan.json') and controls['source_bindings']==plan['source_bindings'],
              'Exact final executable source identities, not a previous draft')
    M.require(plan['schema']=='c010_checkpoint_half_switch_once_v1' and plan['status']=='FROZEN_HALF_SWITCH_EXECUTABLE_CLOSURE'
        and plan['old_budget_reused'] is False and plan['single_attempt'] is True and plan['automatic_retry'] is False,
        'Current standalone frozen once authorization')
    M.require(not OUT.exists(),'Fresh once root; never reuse a claim')
    OUT.mkdir();o=Owner(plan);save(OUT/'claim.json',dict(identity=o.me,nonce=plan['nonce'],plan_SHA=C.digest(plan)))
    save(OUT/'owner_token_v1.json',dict(identity=o.me,nonce=plan['nonce']));save(OUT/'runtime_spec_v1.json',plan)
    error=None;final=None
    try:
        for name,sha in plan['source_bindings'].items():M.require(binding(ROOT/name,lambda:o.check(True))['sha256']==sha,'Frozen source: '+name)
        gpu=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,creationflags=subprocess.CREATE_NO_WINDOW)
        M.require(gpu.returncode==0,'Original GPU preflight command')
        free=[int(v.strip()) for v in gpu.stdout.strip().splitlines()]
        operands=dict(GPU_free_MiB=free,RAM_available_bytes=psutil.virtual_memory().available,disk_free_bytes=shutil.disk_usage(OUT).free)
        save(OUT/'resource_preflight.json',operands)
        M.require(len(free)==1 and free[0]>=10240 and operands['RAM_available_bytes']>=16<<30 and operands['disk_free_bytes']>=48<<30,'Original joint resource floors')
        checked(plan['proposal'],lambda:o.check(True));checked(plan['carry_generation'],lambda:o.check(True));o.check()
        o.enter('MODEL_PREP');o.run('neural')
        neural_result=json.loads((OUT/'neural_completion.json').read_text('utf-8'))
        M.require(neural_result['status']=='COMPLETE_NEURAL_AND_BUNDLES' and neural_result['RNG_restored'] is True and neural_result['flags_restored'] is True,'Actual restored neural completion')
        generation=json.loads((OUT/'generation_complete.json').read_text('utf-8'));M.facade().check_generation_barrier(generation['receipts'])
        for row in generation['receipts']:checked(row['file'],lambda:o.check(True))
        o.enter('SCORE_NEW20')
        jobs=json.loads((OUT/'scoring_jobs.json').read_text('utf-8'))['jobs'];M.require(len(jobs)==40,'All40 current jobs')
        measured=[]
        for old in plan['carry_metrics']:
            track='EE' if old['track']=='E9' else 'AA';stem=old['case_id']+'_'+track
            path=OUT/'metrics'/(stem+'.json');path.parent.mkdir(exist_ok=True)
            raw=checked(old['binding'],lambda:o.check(True)).read_bytes();M.require(len(raw)<=1<<20,'Opaque metric carry1MiB')
            with path.open('xb') as f:f.write(raw)
            measured.append(dict(case_id=old['case_id'],track=track,**binding(path)))
        for job in jobs:
            if job['track'] not in M.NEW:continue
            o.run('metric',job)
            measured.append(dict(case_id=job['case_id'],track=job['track'],**binding(OUT/'metrics'/(job['case_id']+'_'+job['track']+'.json'))))
        M.require(len(measured)==40,'Exactly20 new naturally exited physical producers plus20 carried')
        save(OUT/'metric_only_result.json',dict(status='METRICS_COMPLETE_NOT_JOINT_QUALITY_ADMISSION',quality_admission='NOT_EVALUATED',cases=measured))
        save(OUT/'quality_consumer_manifest.json',dict(schema='c010_auxiliary_bundle_quality_consumer_manifest_v1',origin='prospective_capture',
            parent_checkpoint_sha256=plan['endpoints']['E']['sha256'],motion_cache_id=C.VAL_CACHE_ID,precision='float32',
            source_registry_binding=plan['spec']['source_registry'],generation_binding=binding(OUT/'generation_complete.json'),
            jobs_binding=binding(OUT/'scoring_jobs.json'),metrics_binding=binding(OUT/'metric_only_result.json')))
        o.enter('JSON_FIVE_COMPARISONS');o.run('decision')
        o.enter('FINAL_AUDIT_CLEANUP')
        final=[binding(row['path'],lambda:o.check(True)) for row in plan['endpoints'].values()]
        M.require(final==list(plan['endpoints'].values()),'Original E9/Expose88 full-file final SHA unchanged')
        save(OUT/'final_SHA.json',dict(endpoints=final,source_bindings=plan['source_bindings']))
        # Check all declared non-checkpoint inputs again after the isolated
        # producers/JSON consumer exit; unchanged sources are not a second test.
        for row in plan['allowed_inputs']:
            if row['path'] not in {v['path'] for v in plan['endpoints'].values()}:
                checked(row,lambda:o.check(True))
        files=[]
        for path in OUT.rglob('*'):
            if path.is_file():files.append(binding(path,lambda:o.check(True)))
        save(OUT/'final_outputs.json',dict(files=files))
        o.check()
    except BaseException:
        error=traceback.format_exc()
        if not (OUT/'STOP_REQUESTED').exists():save(OUT/'STOP_REQUESTED',dict(error=error,automatic_retry=False))
    finally:
        stop_known(o.known,min(time.monotonic()+10,o.deadline))
        exits=_owned_exit_observation(o.known)
        if exits['all_recorded_owned_identities_exited'] is not True:
            error=(error or '')+'\nCurrent owned creation identities not all exited'
        result=dict(status='COMPLETE_HALF_SWITCH_FULL_PANEL_NOT_DEFAULT_ADMISSION' if error is None else 'STOP',error=error,
            identity=o.me,elapsed_seconds=time.monotonic()-o.started,phase_starts=o.phase_started,phase_caps=CAPS,total_cap=2700,
            role_exits=o.exits,all_current_children_exit_observation=exits,peak_tree_RSS=o.max_RSS,peak_combined_named_bytes=o.max_named,
            actual_updates_certified=0 if error is None else None,possible_partial_step=False if error is None else None,
            authorized_optimizer_constructions=0,VJP=0 if error is None else None,
            new_generation_root_calls=16000 if error is None else None,new_risk_root_calls=0,
            carried_generation_root_calls=16000,carried_risk_root_calls=512,new_physical_metrics=20 if error is None else None,
            new_cost_coordinates=14450 if error is None else None,immutable_final_SHA=final,
            final_audit_seconds=time.monotonic()-o.phase_started['FINAL_AUDIT_CLEANUP'] if 'FINAL_AUDIT_CLEANUP' in o.phase_started else None,
            old_host_RNG_flags='UNKNOWN_PRESERVED',naturalness='NOT_MEASURED',coordination='NOT_ESTABLISHED',automatic_retry=False,default_promotion=False)
        save(OUT/'owner_result.json',result)
        print(json.dumps(dict(status=result['status'],elapsed_seconds=result['elapsed_seconds'])),flush=True)
    raise SystemExit(0 if error is None else 1)


if __name__=='__main__':
    M.require(sys.argv[1:] in (['--owner'],['--child']),'One explicit once owner/child role')
    M.require('torch' not in sys.modules and 'numpy' not in sys.modules,'Fresh before numerical imports')
    if sys.argv[1]=='--owner':owner()
    else:child()
