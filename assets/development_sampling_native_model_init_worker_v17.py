"""One source-bound E200 native model-initialization actor; default has no I/O."""
from pathlib import Path
import copy
import hashlib
import json
import os
import stat
import sys
import time
import types

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e229_native_executor_candidate_20261012'
BOOTSTRAP = 'assets/development_sampling_native_model_init_bootstrap_v17.py'
NATIVE_ACTIVATION_ENABLED = False


def _require_candidate_activation():
    if NATIVE_ACTIVATION_ENABLED is not True:
        raise RuntimeError('E229 source-prepared candidate; native/model activation is disabled')


def bootstrap():
    _require_candidate_activation()
    # Keep this initial routine identical to the parent raw bootstrap.
    def read(path, maximum):
        for member in (path, *path.parents):
            info = member.lstat()
            if member.is_symlink() or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise ValueError('Plain bootstrap input')
        def identity(info):
            return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                        mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= maximum:
            raise ValueError('Bounded bootstrap input')
        with path.open('rb') as stream:
            if identity(os.fstat(stream.fileno())) != identity(before):
                raise ValueError('Bootstrap original open inode')
            raw = stream.read(before.st_size+1)
            if identity(os.fstat(stream.fileno())) != identity(before):
                raise ValueError('Bootstrap original handle changed')
        if identity(path.lstat()) != identity(before) or len(raw) != before.st_size:
            raise ValueError('Bootstrap original path changed')
        return raw, identity(before)
    raw, unused = read(OUT / 'protocol_v1.json', 2 << 20)
    def pairs(rows):
        value = {}
        for key, item in rows:
            if key in value:
                raise ValueError('Duplicate bootstrap key')
            value[key] = item
        return value
    protocol = json.loads(raw.decode('utf8'), object_pairs_hook=pairs,
        parse_constant=lambda text: (_ for _ in ()).throw(ValueError('Nonfinite bootstrap metadata')))
    json.dumps(protocol, allow_nan=False)
    selected = [row for row in protocol['sources'] if row['binding']['path'] == BOOTSTRAP]
    if len(selected) != 1:
        raise ValueError('One bound bootstrap source')
    raw, original = read(ROOT / BOOTSTRAP, 1 << 20)
    row = selected[0]
    if original != row['identity'] or len(raw) != row['binding']['bytes'] or hashlib.sha256(raw).hexdigest() != row['binding']['sha256']:
        raise ValueError('Bound raw bootstrap source')
    name = 'assets.development_sampling_native_model_init_bootstrap_v17'
    if name in sys.modules:
        raise ValueError('Canonical bootstrap already loaded')
    module = types.ModuleType(name)
    module.__package__ = 'assets'
    module.__cached__ = None
    sys.modules[name] = module
    module.__file__ = str(ROOT / BOOTSTRAP)
    exec(compile(raw, module.__file__, 'exec', dont_inherit=True), module.__dict__)
    after_raw, after_identity = read(ROOT / BOOTSTRAP, 1 << 20)
    if after_raw != raw or after_identity != original:
        raise ValueError('Original raw bootstrap changed during execution')
    return (module, *module.load())



def _new_worker_failure_state():
    return dict(first_error=None,first_operation_failure=None,seen=[],
        operation_failure_facts=[],recording_secondary_failure_facts=[],recording_complete=True)


def _worker_failure_fact(stage,error):
    try:message=str(error)[:2048]
    except BaseException:message='<exception message unavailable>'
    try:label=type(error).__name__[:160]
    except BaseException:label='UNKNOWN_EXCEPTION'
    return dict(stage=stage,type=label,message=message)


def _record_worker_failure(state,ledger,stage,error,*,parent_api):
    if state['first_error'] is None:
        state['first_error']=error;state['first_operation_failure']=_worker_failure_fact(stage,error)
    if not any(error is prior for prior in state['seen']):
        state['seen'].append(error);state['operation_failure_facts'].append(_worker_failure_fact(stage,error))
    try:ledger.record(stage,error)
    except BaseException as secondary:
        state['recording_complete']=False
        state['recording_secondary_failure_facts'].append(_worker_failure_fact('worker_failure_recording',secondary))


def _worker_failure_receipt(state,ledger,*,parent_api):
    captured=None
    try:
        captured=ledger.receipt()
        keys={'first_operation_failure','operation_failure_facts','ledger_secondary_failure_facts','has_operation_failure'}
        if (type(captured) is not dict or set(captured)!=keys
                or type(captured['operation_failure_facts']) is not list
                or type(captured['ledger_secondary_failure_facts']) is not list
                or type(captured['has_operation_failure']) is not bool
                or (type(captured['first_operation_failure']) is not dict if captured['has_operation_failure']
                    else captured['first_operation_failure'] is not None or captured['operation_failure_facts']!=[])):
            raise ValueError('Typed worker ledger receipt')
        if captured['has_operation_failure'] is not (state['first_error'] is not None):
            raise ValueError('Worker ledger cannot omit or invent the independent first cause')
        if captured['has_operation_failure']:
            first=captured['first_operation_failure']
            if (not {'stage','type','message'}<=set(first)
                    or not all(type(first[key]) is str for key in ('stage','type','message'))
                    or not captured['operation_failure_facts']):
                raise ValueError('Known first worker failure facts')
        if not all(type(fact) is dict for fact in captured['operation_failure_facts']+captured['ledger_secondary_failure_facts']):
            raise ValueError('Known worker ledger fact rows')
    except BaseException as error:
        captured=None
        state['recording_complete']=False
        _record_worker_failure(state,ledger,'worker_failure_ledger_receipt',error,parent_api=parent_api)
    secondary=list(state['recording_secondary_failure_facts'])
    if captured is not None:secondary.extend(captured['ledger_secondary_failure_facts'])
    return parent_api._parent_json_facts(dict(first_operation_failure=state['first_operation_failure'],
        operation_failure_facts=list(state['operation_failure_facts']),ledger_secondary_failure_facts=secondary,
        has_operation_failure=state['first_error'] is not None,recording_complete=state['recording_complete'],
        original_ledger_receipt=captured))


def _cleanup_worker_owned_resources(boot,admission,backend,monitor,capability,*,parent_api,ledger,failure_state,
        close_attempted=False,retirement_attempted=False,retired=False,cleanup=None,
        backend_receipt=None,monitor_receipt=None,cap_receipt=None,query_close=None):
    # Keep returned facts. Receipt failures cannot decide query ownership.
    state=dict(cleanup=cleanup,backend_receipt=backend_receipt,monitor_receipt=monitor_receipt,
        cap_receipt=cap_receipt,query_close=query_close,close_attempted=close_attempted,
        retirement_attempted=retirement_attempted,retired=retired,
        attempts={name:0 for name in ('backend_close','backend_receipt','monitor_receipt','retire',
            'query_phase_before','query_close','query_phase_after')},returned={},
        physical_release_certified=False,actual_authority=False)
    def attempt(name,operation,target=None):
        state['attempts'][name]+=1
        try:
            value=operation()
            if target is not None:state[target]=value
            state['returned'][name]=True
            return True
        except BaseException as error:
            state['returned'][name]=False
            _record_worker_failure(failure_state,ledger,'worker_'+name,error,parent_api=parent_api)
            if name=='query_close':
                try:partial=getattr(error,'native_query_close_receipt',None)
                except BaseException as capture_error:
                    partial=None
                    _record_worker_failure(failure_state,ledger,'worker_query_close_partial_capture',capture_error,parent_api=parent_api)
                if partial is not None:state['query_close']=partial
            return False
    if backend is not None and not state['close_attempted']:
        state['close_attempted']=True
        attempt('backend_close',lambda:backend.close(),'cleanup')
    if backend is not None:attempt('backend_receipt',lambda:backend.receipt(),'backend_receipt')
    if monitor is not None:attempt('monitor_receipt',lambda:monitor.receipt(),'monitor_receipt')
    if capability is not None and not state['retirement_attempted']:
        state['retirement_attempted']=True
        if attempt('retire',lambda:admission.retire_model_init_entry(capability),'cap_receipt'):state['retired']=True
    # The original close uses its private verified registry. It denies foreign
    # or absent entries before any CloseHandle; this helper passes no handle.
    attempt('query_phase_before',lambda:boot.phase_current_worker('query_close',stage='BEFORE'))
    attempt('query_close',lambda:boot.close_current_worker(),'query_close')
    attempt('query_phase_after',lambda:boot.phase_current_worker('query_close',stage='AFTER'))
    return state


def _refresh_worker_failure_fields(value,state,ledger,cleanup_state,*,parent_api):
    facts=_worker_failure_receipt(state,ledger,parent_api=parent_api)
    value.update(first_operation_failure=facts['first_operation_failure'],worker_failure_ledger=facts,
        ledger_secondary_failure_facts=facts['ledger_secondary_failure_facts'],
        worker_cleanup=parent_api._parent_json_facts(cleanup_state),
        candidate_only=True,activation_pending=True,full_model_protocol_issued=False)
    return value


def run():
    _require_candidate_activation()
    print(json.dumps(dict(schema='e201_worker_boot_progress_v1',name='raw_bootstrap',stage='BEFORE',
        current_pid=os.getpid(),observation_only=True,actual_authority=False)),flush=True)
    boot,support,protocol,finder = bootstrap()
    print(json.dumps(dict(schema='e201_worker_boot_progress_v1',name='raw_bootstrap',stage='AFTER',
        current_pid=os.getpid(),observation_only=True,actual_authority=False)),flush=True)
    from assets import development_sampling_native_model_init_parent_v17 as parent_api
    from assets import development_sampling_model_init_admission_v17 as admission
    entry=capability=monitor=backend=None
    backend_receipt=cleanup=cap_receipt=monitor_receipt=query_close=None
    errors=[]; error_objects=[]; decoded=False; audit=None; bank_card=None; framework_path=None
    close_attempted=False; retirement_attempted=False; retired=False; bank=None
    def original_remember(stage,error):
        if any(error is prior for prior in error_objects): return
        error_objects.append(error); fact=support.failure(stage,error)
        for name in ('backend_cleanup_receipt','model_init_cleanup_secondary','model_init_cleanup_recording_secondary',
                     'native_query_close_receipt','atomic_publication_observation','original_active_observation',
                     'nvml_calls','nvml_shutdown_secondary'):
            if hasattr(error,name):
                saved=getattr(error,name)
                fact[name]=support.failure(name,saved) if isinstance(saved,BaseException) else saved
        errors.append(fact)
    ledger=parent_api.ParentFailureLedger(original_remember)
    failure_state=_new_worker_failure_state();cleanup_state=None
    def remember(stage,error):
        _record_worker_failure(failure_state,ledger,stage,error,parent_api=parent_api)
    try:
        print(json.dumps(dict(schema='e201_worker_boot_progress_v1',name='native_registration',stage='BEFORE',
            current_pid=os.getpid(),observation_only=True,actual_authority=False)),flush=True)
        entry = boot.register_current_worker()
        entry.phase('worker_ready',stage='BEFORE')
        ready=dict(schema=boot.READY_SCHEMA,ready=True,context=entry.context,
            native_entry=entry.receipt(),model_initialized=False,field_calls=0,
            full_job_authority=False,reference_authority=False,scientific_completion=False)
        boot.publish_atomic('worker_ready_v1.json',ready)
        entry.phase('worker_ready',stage='AFTER')
        from assets import development_sampling_model_init_admission_v17 as admission
        from assets import development_sampling_actual_model_monitor_v17 as monitors
        capability = admission.open_model_init_entry()
        monitor = monitors.create_model_init_monitor(capability)
        framework_path = boot.enable_frameworks(entry)
        permission = admission.require_model_init_capability(capability,stage='TARGET_QUERY_ONLY')
        custody = admission.material_custody(capability)
        from assets import development_sampling_full_material_v2 as material
        from assets import prepare_development_sampling_v1 as prepare
        def check(): monitor.check('original_development_bank_decode')
        def verify(role,phase):
            # The frozen reader temporarily invalidates custody while reading.
            # Its interior guard uses the original native observer; the outer
            # Monitor checks the normal capability before/after that interval.
            return monitor.action('original_'+role+'_raw_'+phase,lambda: material.verify_file(
                custody,role,root=ROOT,check=lambda:entry.check('original_'+role+'_raw_'+phase)))
        entry.phase('bank_decode',stage='BEFORE')
        bank_before=verify('bank','before')
        card_before=verify('card','before')
        bank_protocol=support.read_json(ROOT/permission['context']['protocol']['path'])
        bank,audit=prepare.load_bank(bank_protocol,root=ROOT,check=check)
        decoded=True
        card=support.read_json(ROOT/permission['context']['data_card']['path'])
        bank_after=verify('bank','after')
        card_after=verify('card','after')
        support.require(bank_before==bank_after and card_before==card_after
            and audit==card['array_audit'],'Original raw bank/card inode and physical input audit join')
        bank_card=dict(bank_before=bank_before,bank_after=bank_after,card_before=card_before,card_after=card_after,
            array_audit_current_verified=True,input_bank_arrays_decoded=True,scientific_outputs_decoded=False)
        entry.phase('bank_decode',stage='AFTER')
        from assets import development_sampling_source_bound_model_init_backend_v17 as factory
        backend=factory.build_model_init_backend(capability,bank,monitor,root=ROOT)
        backend_receipt=backend.receipt()
        support.require(backend_receipt['actual_model_initialized'] is True
            and monitor.forward_attempts==0,'Actual model initialized without a forward')
        close_attempted=True
        cleanup=backend.close()
        backend_receipt=backend.receipt()
        monitor_receipt=monitor.receipt()
        entry.recheck_inputs()
        retirement_attempted=True
        cap_receipt=admission.retire_model_init_entry(capability); retired=True
    except BaseException as error:
        remember('worker_model_initialization',error)
    finally:
        cleanup_state=_cleanup_worker_owned_resources(boot,admission,backend,monitor,capability,
            parent_api=parent_api,ledger=ledger,failure_state=failure_state,
            close_attempted=close_attempted,retirement_attempted=retirement_attempted,retired=retired,
            cleanup=cleanup,backend_receipt=backend_receipt,monitor_receipt=monitor_receipt,
            cap_receipt=cap_receipt,query_close=query_close)
        cleanup=cleanup_state['cleanup'];backend_receipt=cleanup_state['backend_receipt']
        monitor_receipt=cleanup_state['monitor_receipt'];cap_receipt=cleanup_state['cap_receipt']
        query_close=cleanup_state['query_close'];retired=cleanup_state['retired']
        bank=None;backend=None
    native_receipt=None
    try: native_receipt=boot.current_worker_receipt()
    except BaseException as error: remember('worker_native_terminal_receipt',error)
    if native_receipt is not None:
        try:
            support.require(type(native_receipt) is dict and type(native_receipt['phase_failures']) is list,
                'Typed terminal native phase failures')
            errors.extend(copy.deepcopy(native_receipt['phase_failures']))
        except BaseException as error:remember('worker_native_phase_failures',error)
    try:
        receipt=dict(schema='e200_native_model_init_worker_v1',status='FAIL_NATIVE_MODEL_INIT_WORKER',errors=errors,
            context=None if native_receipt is None else native_receipt['context'],native_entry=native_receipt,
            capability=cap_receipt,monitor=monitor_receipt,backend=backend_receipt,cleanup_owner=cleanup,
            query_close=query_close,framework_path=framework_path,bank_card=bank_card,
            input_bank_arrays_decoded=decoded,scientific_outputs_decoded=False,
            field_calls=0 if monitor_receipt is None else monitor_receipt['forward_attempts'],optimizer_updates=0,
            training_authorized=False,training_admission='NO_GO',full_gradient_scientific_completions='0/2',
            full_job_authority=False,reference_authority=False,scientific_journal_authority=False,
            scientific_completion=False,quality='NOT_EVALUATED',execution_outcome='MODEL_INIT_DIAGNOSTIC_FAILED',
            original_owner_extended=False,automatic_retries=0,sealed_holdout_read=False,
            source_bindings=[row['binding'] for row in protocol['sources']],source_snapshot=protocol['sources'],
            original_caps=protocol['caps'],diagnostic_caps=protocol['diagnostic_caps'],base_runtime_only=True,
            torch_dll_abi_closure_complete=False,candidate_only=True,activation_pending=True,full_model_protocol_issued=False)
    except BaseException as error:
        remember('worker_terminal_receipt_construction',error)
        receipt=dict(schema='e200_native_model_init_worker_v1',status='FAIL_NATIVE_MODEL_INIT_WORKER',
            execution_outcome='MODEL_INIT_DIAGNOSTIC_FAILED',errors=parent_api._parent_json_facts(errors),
            context=None,native_entry=parent_api._parent_json_facts(native_receipt),
            capability=parent_api._parent_json_facts(cap_receipt),monitor=parent_api._parent_json_facts(monitor_receipt),
            backend=parent_api._parent_json_facts(backend_receipt),cleanup_owner=parent_api._parent_json_facts(cleanup),
            query_close=parent_api._parent_json_facts(query_close),receipt_construction_complete=False)
    _refresh_worker_failure_fields(receipt,failure_state,ledger,cleanup_state,parent_api=parent_api)
    if (not errors and failure_state['first_error'] is None
            and receipt['worker_failure_ledger']['recording_complete'] is True
            and receipt['ledger_secondary_failure_facts']==[]):
        try:
            from assets import development_sampling_native_model_init_parent_v17 as parent
            # Pure metadata classifier; this import creates no parent process.
            receipt['status']='PASS_NATIVE_MODEL_INIT_WORKER'; receipt['execution_outcome']='MODEL_INITIALIZED_AND_OWNED_CLEANUP_RETURNED'
            receipt['completion_review']=parent._validate_worker_model_init_completion(receipt)
        except BaseException as error:
            receipt['status']='FAIL_NATIVE_MODEL_INIT_WORKER';receipt['execution_outcome']='MODEL_INIT_DIAGNOSTIC_FAILED'
            remember('worker_terminal_classifier',error)
    _refresh_worker_failure_fields(receipt,failure_state,ledger,cleanup_state,parent_api=parent_api)
    try: support.publish(OUT/'worker_done_v1.json',parent_api._parent_json_facts(receipt))
    except BaseException as error:
        remember('worker_done_publication',error);receipt['status']='FAIL_NATIVE_MODEL_INIT_WORKER'
        receipt['execution_outcome']='MODEL_INIT_DIAGNOSTIC_FAILED'
        _refresh_worker_failure_fields(receipt,failure_state,ledger,cleanup_state,parent_api=parent_api)
        try:support.publish(OUT/'worker_publication_failure_v1.json',parent_api._parent_json_facts(receipt))
        except BaseException as secondary:remember('worker_failure_evidence_publication',secondary)
        _refresh_worker_failure_fields(receipt,failure_state,ledger,cleanup_state,parent_api=parent_api)
        try:error.worker_runtime_partial=parent_api._parent_json_facts(receipt)
        except BaseException:pass
        raise
    return 0 if receipt['status']=='PASS_NATIVE_MODEL_INIT_WORKER' else 2


def describe():
    return dict(status='DESCRIBE_ONLY_NO_IO',native_calls=0,process_launches=0,model_calls=0,
        actual_authority=False,gpu_capability_issued=False,scientific_completion=False,
        candidate_only=True,activation_pending=True,full_model_protocol_issued=False,
        native_activation_enabled=NATIVE_ACTIVATION_ENABLED)


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--native-model-init-worker']: raise SystemExit(run())
    if args not in ([],['--describe']): raise SystemExit(2)
    print(json.dumps(describe(),sort_keys=True))

