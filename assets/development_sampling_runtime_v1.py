"""E176 CPU-developed sampling adapter; real target admission is incomplete.

Import/default execution uses only the standard library, reads no bank and
dispatches no process. Explicit fixture helpers use synthetic NumPy arrays.
One reference or timing job is injectable; no multi-job orchestration, model
retry, budget extension, training or scientific completion is implemented.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
SCHEMA='development_sampling_runtime_v1'
REAL_ADMISSION_IMPLEMENTED=False
SEEDS=(144123,244123)
STEPS=(50,25)
SHAPE=(4,34,192)
CHAIN_SHAPE=(4,16,34,192)
REFERENCE_SHAPE=(2,4,16,34,192)
EXPECTED_ENCODER='47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5'
E175_BANK=dict(path='bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/inputs.npz',
               bytes=16433451,sha256='8878e5760399a9fafd7120bc8409054acf8171f9fe45ae5e75267cfc42703b67')
LEGACY_RUNTIME=dict(path='assets/run_e9_batch4_quality_first_v1.py',bytes=54487,
                    sha256='35834a4d7f284de3c0c714a21b422269ec3d53f4bfb114dcf7ceafb52a6b5a78')
CAPS=dict(wall_seconds=900,field_calls=10000,cuda_allocated_bytes=2<<30,
          host_rss_bytes=8<<30,raw_export_bytes=32<<20)
SPEC=dict(solver='rk4',precision='float32',batch_size=4,
          clips=['1_wayne_0_114_114','2_scott_0_104_104','3_solomon_0_81_81','4_lawrence_0_87_87'],
          seeds=list(SEEDS),steps=list(STEPS),shape=list(SHAPE),windows_per_chain=16,
          visible_frames=184,committed_frames=180,first_commit=[0,30],later_commit=[20,30],
          next_history=[10,30],lookahead=[30,34],cold_first=True,gt_prefix=False,
          own_generated_history=True,paired_seed_rule='seed_base + window_index',
          original_split='train',postprocessing=dict(release_blend=0,angular_speed_limit=0,smoothing=0),
          optimizer_updates=0,training_authorized=False,sealed_holdout_read=False,
          automatic_retries=0,budget_extension=False)
MODE_COUNTS=dict(
    reference=dict(field_calls=6600,completed_windows=33,completed_chains=2,
                   warmup_calls=200,chain_calls=6400,output_shape=list(REFERENCE_SHAPE)),
    timing=dict(field_calls=8500,completed_windows=51,completed_chains=3,
                untimed_gate_calls=3400,measured_warmup_calls=300,measured_chain_calls=4800,
                output_shape=list(CHAIN_SHAPE)))
TIMING_SCOPE=('Synchronized sampler using precomputed conditions. Preparation, seeding, D2H, '
              'durable saves, identity gates, warmups and cleanup are outside measured sampling '
              'and inside the one inclusive job budget. Timing is descriptive only.')
_FROZEN_METADATA=json.dumps(dict(spec=SPEC,resource_caps=CAPS,mode_counts=MODE_COUNTS),sort_keys=True,allow_nan=False)


class IncompleteRun(RuntimeError):
    pass


def require(ok,message):
    if not ok:raise IncompleteRun(message)


def validate_metadata(plan):
    """Check fixed local metadata only; Root validates its outer source bindings."""
    require(type(plan) is dict,'Metadata object required')
    require(all(key in plan for key in ('spec','resource_caps','mode_counts')),'Required adapter metadata')
    local={key:plan[key] for key in ('spec','resource_caps','mode_counts')}
    try:
        actual=json.dumps(local,sort_keys=True,allow_nan=False)
    except (TypeError,ValueError) as error:
        raise IncompleteRun('Finite canonical metadata required') from error
    require(actual==_FROZEN_METADATA,'Fixed batch4/source/history/cost/cap metadata differs')
    return plan


def build_backend(plan,bank,monitor,*,admission_validator,root=ROOT):
    """Future source-bound legacy backend factory; currently always fail-closed.

    A boolean-returning callback is never an admission capability. The concrete
    current-target/source-cost verifier is unimplemented in v1. That constant
    gate precedes importing the old NumPy runner, Torch or loading checkpoint.
    This source cannot turn a lambdaTrue into a real model job.
    """
    validate_metadata(plan)
    require(callable(admission_validator),'Mandatory source-bound admission validator')
    require(plan.get('execution_ready') is True,'Real GPU execution is not ready')
    require(REAL_ADMISSION_IMPLEMENTED,'Current real target/source-cost admission verifier is NOT_IMPLEMENTED')
    admitted=admission_validator(plan,root=Path(root))
    require(type(admitted) is dict and admitted.get('status')=='SOURCE_BOUND_REAL_TARGET_AND_COST_ADMITTED'
            and admitted.get('input_bank')==E175_BANK and admitted.get('current_target_verified') is True
            and admitted.get('source_specific_cost_verified') is True and admitted.get('owned_stop_verified') is True
            and type(admitted.get('backend_identity_protocol')) is dict,'Concrete bound admission capability required')
    require(plan.get('input_bank')==E175_BANK,'Only actual E175 source-bound bank admitted')
    path=Path(root)/LEGACY_RUNTIME['path']
    raw=path.read_bytes()
    require(len(raw)==LEGACY_RUNTIME['bytes'] and hashlib.sha256(raw).hexdigest()==LEGACY_RUNTIME['sha256'],
            'Frozen legacy backend source changed')
    from assets.run_e9_batch4_quality_first_v1 import Batch4TorchBackend
    return Batch4TorchBackend(admitted['backend_identity_protocol'],bank,monitor,root=Path(root))


class FixtureMonitor:
    """Synthetic forward-counter budget; no model or CUDA resource API."""
    def __init__(self,*,clock=time.monotonic,started=None,caps=None,stop_reader=None,resource_reader=None):
        self.clock=clock;self.started=clock() if started is None else started
        require(type(self.started) in (int,float) and math.isfinite(self.started) and 0<=self.started<=clock(),
                'Inclusive prior start required')
        self.caps=dict(CAPS if caps is None else caps)
        require(set(self.caps)==set(CAPS),'Exact budget fields')
        for key,value in self.caps.items():
            require(type(value) in (int,float) and math.isfinite(value) and 0<value<=CAPS[key], 'Bounded budget '+key)
            if key!='wall_seconds':require(type(value) is int,'Exact byte/call budget '+key)
        self.stop_reader=stop_reader or (lambda:False)
        self.resource_reader=resource_reader or (lambda:dict(cuda_allocated_bytes=0,cuda_reserved_bytes=0,host_rss_bytes=0))
        self.field_calls=0;self.raw_export_bytes=0;self.stage='prepared';self.peaks={}
        self.fixture_only=True

    def check(self,stage=None):
        if stage is not None:self.stage=stage
        now=self.clock()
        require(type(now) in (int,float) and math.isfinite(now) and now>=self.started,'Monotonic observed time')
        require(now-self.started<self.caps['wall_seconds'],'Inclusive wall budget exhausted')
        require(not self.stop_reader(),'Owned supervisor requested stop')
        require(type(self.field_calls) is int and 0<=self.field_calls<=self.caps['field_calls'],'Observed forward count cap')
        require(type(self.raw_export_bytes) is int and 0<=self.raw_export_bytes<=self.caps['raw_export_bytes'],'Encoded export budget exhausted')
        values=self.resource_reader()
        for key in ('cuda_allocated_bytes','cuda_reserved_bytes','host_rss_bytes'):
            require(type(values.get(key)) is int and values[key]>=0,'Valid resource telemetry '+key)
            self.peaks[key]=max(self.peaks.get(key,0),values[key])
        require(values['cuda_reserved_bytes']>=values['cuda_allocated_bytes'],'Reserved CUDA telemetry below allocated')
        for key in ('cuda_allocated_bytes','host_rss_bytes'):
            require(values[key]<=self.caps[key],'Resource cap '+key)

    def before_forward(self,*unused):
        self.check('sampling_before_forward')
        require(self.field_calls<self.caps['field_calls'],'Next forward would exceed field-call cap')
        self.field_calls+=1
        self.check('sampling_after_forward_observation')

    def reserve_export(self,size):
        require(type(size) is int and size>=0,'Encoded export bytes exact')
        self.raw_export_bytes+=size;self.check('export_reserved')

    def receipt(self):
        return dict(simulated_field_calls=self.field_calls,raw_export_bytes=self.raw_export_bytes,
                    inclusive_elapsed_seconds=self.clock()-self.started,observed_resource_peaks=dict(self.peaks),
                    fixture_only=True,model_calls=0,cuda_api_calls=0)


class FixtureBackend:
    """Tiny deterministic synthetic field simulator, never an E9 model."""
    fixture_only=True
    def __init__(self,monitor,*,clock=time.monotonic):
        import numpy as np
        self.np=np;self.monitor=monitor;self.clock=clock;self.seeds=[];self.preparations=[];self.samples=[]
        self.close_count=0;self.updates=0;self.gradients=False;self._state='synthetic_readonly_v1'

    def prepare(self,wi,prefix):
        require(type(wi) is int and 0<=wi<16,'Fixture window')
        require((wi==0)==(prefix is None),'Fixture cold/own history relation')
        saved=None if prefix is None else prefix.copy()
        self.preparations.append(dict(window_index=wi,prefix=saved))
        return saved

    def seed(self,value):
        self.seeds.append(value);self.rng=self.np.random.default_rng(value)

    def synchronize(self):
        pass

    def sample(self,steps,prepared):
        require(type(steps) is int and steps in STEPS,'Fixture50/25 only')
        self.samples.append(steps)
        for _ in range(4*steps):self.monitor.before_forward()
        prediction=self.rng.standard_normal(SHAPE).astype(self.np.float32)*self.np.float32(50/steps)
        if prepared is not None:prediction[:,:20]=prepared
        if hasattr(self.clock,'advance'):self.clock.advance(.002)
        return prediction

    def to_numpy(self,value):return value
    def state_hash(self):return hashlib.sha256(self._state.encode()).hexdigest()
    def assert_readonly(self):require(self.updates==0 and self.gradients is False,'Fixture readonly state/gradient violation')
    def close(self):self.close_count+=1


def fixture_reference():
    """Generate synthetic expectations without model or observed forward calls.

    This is never a real independent50 reference. CPU generation consumes the
    caller's inclusive job time; its model-call count is zero.
    """
    import numpy as np
    result={}
    for seed in SEEDS:
        windows=[];previous=None
        for wi in range(16):
            value=np.random.default_rng(seed+wi).standard_normal(SHAPE).astype(np.float32)
            if previous is not None:value[:,:20]=previous[:,10:30]
            windows.append(value);previous=value
        result['seed%d'%seed]=np.stack(windows,axis=1)
    return result


def _hash(array,np):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _same(first,second,np):
    return first.shape==second.shape and first.dtype==second.dtype==np.float32 and first.tobytes()==second.tobytes()


class _Run:
    def __init__(self,backend,monitor,journal,clock,mode):
        import numpy as np
        self.np=np;self.backend=backend;self.monitor=monitor;self.journal=journal;self.clock=clock;self.mode=mode
        self.window_count=self.chain_count=0;self.warmups=[];self.chains=[]
        require(type(monitor.field_calls) is int and monitor.field_calls==0,'One job begins with zero observed calls')
        monitor.check('before_backend_state')
        backend.assert_readonly();self.before=backend.state_hash()
        require(type(self.before) is str and len(self.before)==64 and all(c in '0123456789abcdef' for c in self.before),'State SHA metadata')
        if not getattr(backend,'fixture_only',False):require(self.before==EXPECTED_ENCODER,'Historical E9 fingerprint required')
        journal.json('model_identity_before.json',dict(status='STATE_BEFORE_SINGLE_JOB',state_sha256=self.before,
                      fixture_only=bool(getattr(backend,'fixture_only',False)),optimizer_updates=0))

    def window(self,steps,seed,wi,prefix,kind,repetition):
        np=self.np;backend=self.backend;monitor=self.monitor
        require((wi==0)==(prefix is None),'Cold first or own previous prefix required')
        if prefix is not None:
            require(type(prefix) is np.ndarray and prefix.shape==(4,20,192) and prefix.dtype==np.float32 and np.isfinite(prefix).all(),'Finite generated own prefix')
        meta=dict(mode=self.mode,steps=steps,seed=seed+wi,seed_base=seed,window_index=wi,kind=kind,repetition=repetition,
                  timed=kind=='measured',own_generated_history=kind!='warmup' and not kind.endswith('warmup'),
                  prefix_present=prefix is not None,prefix_raw_sha256=None if prefix is None else _hash(prefix,np),
                  commit_slice=[0,30] if wi==0 else [20,30],lookahead_discarded=4)
        number=self.journal.begin_window(meta)
        require(type(number) is int and number==self.window_count+1,'Consecutive journal window number')
        monitor.check('condition_prepare');backend.assert_readonly()
        prepared=backend.prepare(wi,None if prefix is None else prefix.copy())
        backend.seed(seed+wi);backend.synchronize()
        entered=self.clock();calls_before=monitor.field_calls
        prediction=backend.sample(steps,prepared);backend.synchronize()
        seconds=self.clock()-entered;calls=monitor.field_calls-calls_before
        monitor.check('sample_complete')
        require(calls==4*steps,'Observed RK4 forward count differs')
        require(type(seconds) in (int,float) and math.isfinite(seconds) and seconds>0,'Positive synchronized sample duration')
        array=backend.to_numpy(prediction)
        require(type(array) is np.ndarray and array.shape==SHAPE and array.dtype==np.float32 and np.isfinite(array).all(),'Finite float32[4,34,192] output required')
        require(prefix is None or _same(array[:,:20],prefix,np),'Generated own-history prefix changed')
        array=array.copy();backend.assert_readonly()
        record=self.journal.complete_window(number,array,meta,seconds,calls)
        self.window_count+=1
        require(self.window_count<=MODE_COUNTS[self.mode]['completed_windows'],'Single-job window cap')
        monitor.check('window_durably_accepted')
        return array,seconds,calls,record

    def warmup(self,steps,seed,kind):
        _,seconds,calls,_=self.window(steps,seed,0,None,kind,None)
        row=dict(steps=steps,seed=seed,window_index=0,kind=kind,field_calls=calls,sampling_seconds=seconds,timed=False)
        self.warmups.append(row);return row

    def chain(self,steps,seed,kind,repetition):
        previous=None;windows=[];durations=[];counts=[];records=[]
        for wi in range(16):
            prefix=None if previous is None else previous[:,10:30]
            previous,seconds,calls,record=self.window(steps,seed,wi,prefix,kind,repetition)
            windows.append(previous);durations.append(seconds);counts.append(calls);records.append(record)
        array=self.np.stack(windows,axis=1)
        row=dict(steps=steps,seed=seed,kind=kind,repetition=repetition,timed=kind=='measured',
                 window_seconds=durations,window_field_calls=counts,sampling_seconds=float(sum(durations)),
                 first_window_seconds=durations[0],later_windows_seconds=float(sum(durations[1:])),
                 normalized_sha256=_hash(array,self.np))
        self.journal.complete_chain(row,records);self.chain_count+=1
        self.chains.append(row)
        self.monitor.check('chain_durably_accepted')
        return array,row

    def finish(self,outputs,extra):
        self.backend.assert_readonly();self.monitor.check('model_hash_after')
        after=self.backend.state_hash();self.monitor.check('model_hash_after_complete')
        require(self.before==after,'Model parameters or buffers changed')
        expected=MODE_COUNTS[self.mode]
        require(self.monitor.field_calls==expected['field_calls'] and self.window_count==expected['completed_windows'] and self.chain_count==expected['completed_chains'],'Single-job final call/window/chain support differs')
        for key,value in [('window_count',self.window_count),('chain_count',self.chain_count)]:
            if hasattr(self.journal,key):require(getattr(self.journal,key)==value,'Journal completed counter differs')
        timing=dict(status='CPU_FIXTURE_DESCRIPTIVE_ONLY' if getattr(self.backend,'fixture_only',False) else 'WORKER_DESCRIPTIVE_PENDING_PARENT_REVIEW',
            mode=self.mode,timing_scope=TIMING_SCOPE,warmups=self.warmups,repetitions=self.chains,
            observed_field_calls=self.monitor.field_calls,completed_windows=self.window_count,completed_chains=self.chain_count,**extra)
        return dict(status='SINGLE_JOB_SAMPLING_OBSERVED_REQUIRES_PARENT_CLEANUP_AND_REVIEW',normalized_outputs=outputs,
                    timing=timing,model_hash_before=self.before,model_hash_after=after,state_unchanged=True,
                    gradients_absent=True,optimizer_updates=0,automatic_retries=0,budget_extension=False,
                    fixture_only=bool(getattr(self.backend,'fixture_only',False)),
                    parent_cleanup_verified=False,backend_cleanup_finished=False,scientific_completion=False)


def _close_backend(backend,monitor,result):
    # Closing the adapter is separate from native owned-process cleanup.
    backend.close();monitor.check('backend_cleanup_complete')
    if result is not None:result['backend_cleanup_finished']=True


def run_reference(backend,monitor,journal,*,clock=time.monotonic):
    """One cold50 reference job for both seeds:6600 calls/33 windows/2 chains."""
    result=None
    try:
        run=_Run(backend,monitor,journal,clock,'reference')
        run.warmup(50,SEEDS[0],'reference_warmup')
        arrays=[run.chain(50,seed,'reference',None)[0] for seed in SEEDS]
        outputs={'step_50':run.np.stack(arrays)}
        result=run.finish(outputs,dict(real_independent_reference_admitted=False,reference_creation_only=True))
    finally:_close_backend(backend,monitor,result)
    return result


def run_timing(reference,backend,monitor,journal,*,seed,repetition,measured_order,clock=time.monotonic):
    """One cell:complete untimed50 gate before measured solver warmups/chains."""
    result=None
    try:
        require(type(seed) is int and seed in SEEDS,'Exactly one fixed seed per timing job')
        require(type(repetition) is int and 0<=repetition<4,'One prescribed repetition0..3')
        require(type(measured_order) in (tuple,list) and list(measured_order) in ([50,25],[25,50]) and all(type(x) is int for x in measured_order),'Balanced-order cell50/25 or25/50 only')
        run=_Run(backend,monitor,journal,clock,'timing');np=run.np
        require(type(reference) is dict and set(reference)=={'seed%d'%s for s in SEEDS},'Both source-bound reference seed slots required')
        for value in reference.values():
            require(type(value) is np.ndarray and value.shape==CHAIN_SHAPE and value.dtype==np.float32 and np.isfinite(value).all(),'Full float32 reference4clips×16windows')
        expected=reference['seed%d'%seed].copy()
        run.warmup(50,seed,'identity_gate_warmup')
        replay,gate_row=run.chain(50,seed,'identity_gate',None)
        matched=_same(replay,expected,np)
        journal.json('untimed50_identity_gate.json',dict(status='REFERENCE_ACCEPTED' if matched else 'REFERENCE_REJECTED',
                     bitwise_all_four_sources_all16windows=matched,field_calls=monitor.field_calls,
                     expected_sha256=_hash(expected,np),actual_sha256=_hash(replay,np),step25_calls_started=False))
        require(monitor.field_calls==3400 and matched,'Full50 reference gate failed; no25 call admitted')
        outputs={};measured50_accepted=False
        for steps in measured_order:
            run.warmup(steps,seed,'measured_warmup')
            array,_=run.chain(steps,seed,'measured',repetition)
            outputs['step_%d'%steps]=array
            if steps==50:
                measured50_accepted=_same(array,expected,np)
                journal.json('measured50_reference_gate.json',dict(status='MEASURED50_ACCEPTED' if measured50_accepted else 'MEASURED50_REJECTED',
                             bitwise_all_four_sources_all16windows=measured50_accepted,field_calls=monitor.field_calls))
                require(measured50_accepted,'Measured50 repeated output differs from complete reference')
        result=run.finish(outputs,dict(seed=seed,repetition=repetition,measured_order=list(measured_order),
                    untimed_gate_calls=3400,untimed_gate_accepted=True,measured50_bitwise_accepted=measured50_accepted,
                    measured_warmup_calls=300,measured_chain_calls=4800,untimed_gate_order='50-first in every job'))
    finally:_close_backend(backend,monitor,result)
    return result


def validate_parent_cleanup(receipt):
    """JSON-only ownership joins, not a fresh live-process or publication audit.

    Root must independently bind the complete parent receipt and recheck its
    owned identities and output/source seals. A sampler's close flag is not
    enough to satisfy these structural terminal joins.
    """
    require(type(receipt) is dict and receipt.get('completed') is True and receipt.get('cleanup_verified') is True,'Completed owned parent and verified cleanup required')
    require(type(receipt.get('status')) is str and receipt['status'].startswith('PASS_'),'Parent terminal PASS status required')
    require(type(receipt.get('worker_returncode')) is int and receipt['worker_returncode']==0,'Owned worker zero exit required')
    require(type(receipt.get('automatic_retries')) is int and receipt['automatic_retries']==0 and receipt.get('budget_extension',False) is False and receipt.get('budget_exceeded',False) is False and receipt.get('stop_reason') is None,'No retry,extended,stopped or exceeded job admitted')
    require(type(receipt.get('launch_count')) is int and receipt['launch_count']==1,'Exactly one owned launch required')
    for key in ('remaining_running','remaining_zombie','remaining_running_pids','remaining_zombie_pids','cleanup_errors'):
        require(type(receipt.get(key,[])) is list and receipt.get(key,[])==[],'Owned terminal cleanup field '+key)
    require(type(receipt.get('native_owned_members_after_cleanup')) is int and receipt['native_owned_members_after_cleanup']==0,'Native owned containment must be empty')
    require(type(receipt.get('nonce')) is str and bool(receipt['nonce']),'Owned nonce required')
    def identity(value):
        return type(value) is dict and type(value.get('pid')) is int and value['pid']>0 and type(value.get('create_time')) in (int,float) and math.isfinite(value['create_time']) and value['create_time']>0
    require(identity(receipt.get('owner')),'Parent PID/create-time identity required')
    owned=receipt.get('owned_identities')
    require(type(owned) is list and bool(owned) and all(identity(value) for value in owned),'Observed owned PID/create-time identities required')
    pairs=[(value['pid'],value['create_time']) for value in owned]
    require(len(set(pairs))==len(pairs),'Duplicate owned process identities')
    worker=dict(pid=receipt.get('worker_pid'),create_time=receipt.get('worker_create_time'))
    require(identity(worker) and (worker['pid'],worker['create_time']) in pairs,'Direct worker identity must join owned ledger')
    require(receipt['owner']['pid'] not in [value['pid'] for value in owned],'Parent may not be its owned child')
    return receipt


if __name__=='__main__':
    print(json.dumps(dict(schema=SCHEMA,status='CPU_ADAPTER_ONLY_REAL_GPU_TARGET_ADMISSION_NOT_IMPLEMENTED',
                         numpy_imported=False,torch_imported=False,bank_loaded=False,worker_launches=0,
                         model_calls=0,cuda_calls=0,real_execution_ready=False)))
