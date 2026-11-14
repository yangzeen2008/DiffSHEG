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
OUT = ROOT / 'logs/e221_full_guard_native_candidate_20261012'
BOOTSTRAP = 'assets/development_sampling_native_model_init_bootstrap_v11.py'
NATIVE_ACTIVATION_ENABLED = False


def bootstrap():
    raise RuntimeError('E221 raw bootstrap candidate is staging-disabled before file reads')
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
    name = 'assets.development_sampling_native_model_init_bootstrap_v11'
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


def run():
    raise RuntimeError('E221 source-prepared candidate; native/model activation is disabled')
    print(json.dumps(dict(schema='e201_worker_boot_progress_v1',name='raw_bootstrap',stage='BEFORE',
        current_pid=os.getpid(),observation_only=True,actual_authority=False)),flush=True)
    boot,support,protocol,finder = bootstrap()
    print(json.dumps(dict(schema='e201_worker_boot_progress_v1',name='raw_bootstrap',stage='AFTER',
        current_pid=os.getpid(),observation_only=True,actual_authority=False)),flush=True)
    entry=capability=monitor=backend=None
    backend_receipt=cleanup=cap_receipt=monitor_receipt=query_close=None
    errors=[]; error_objects=[]; decoded=False; audit=None; bank_card=None; framework_path=None
    close_attempted=False; retired=False; bank=None
    def remember(stage,error):
        if any(error is prior for prior in error_objects): return
        error_objects.append(error); fact=support.failure(stage,error)
        for name in ('backend_cleanup_receipt','model_init_cleanup_secondary','model_init_cleanup_recording_secondary',
                     'native_query_close_receipt','atomic_publication_observation','original_active_observation',
                     'nvml_calls','nvml_shutdown_secondary'):
            if hasattr(error,name):
                saved=getattr(error,name)
                fact[name]=support.failure(name,saved) if isinstance(saved,BaseException) else saved
        errors.append(fact)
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
        from assets import development_sampling_model_init_admission_v11 as admission
        from assets import development_sampling_actual_model_monitor_v11 as monitors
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
        from assets import development_sampling_source_bound_model_init_backend_v11 as factory
        backend=factory.build_model_init_backend(capability,bank,monitor,root=ROOT)
        backend_receipt=backend.receipt()
        support.require(backend_receipt['actual_model_initialized'] is True
            and monitor.forward_attempts==0,'Actual model initialized without a forward')
        close_attempted=True
        cleanup=backend.close()
        backend_receipt=backend.receipt()
        monitor_receipt=monitor.receipt()
        entry.recheck_inputs()
        cap_receipt=admission.retire_model_init_entry(capability); retired=True
    except BaseException as error:
        remember('worker_model_initialization',error)
    finally:
        if backend is not None and not close_attempted:
            close_attempted=True
            try: cleanup=backend.close()
            except BaseException as error: remember('worker_owned_model_cleanup',error)
        if backend is not None:
            try: backend_receipt=backend.receipt()
            except BaseException as error: remember('worker_backend_receipt',error)
        if monitor is not None:
            try: monitor_receipt=monitor.receipt()
            except BaseException as error: remember('worker_monitor_receipt',error)
        if capability is not None and not retired:
            try:
                from assets import development_sampling_model_init_admission_v11 as admission
                cap_receipt=admission.retire_model_init_entry(capability); retired=True
            except BaseException as error: remember('worker_capability_retirement',error)
        # Original verified QUERY cleanup needs no renewed normal capability,
        # live worker check, current material read or GPU callback.
        if boot.current_worker_receipt() is not None:
            try: boot.phase_current_worker('query_close',stage='BEFORE')
            except BaseException as error: remember('worker_query_close_phase_before',error)
            try: query_close=boot.close_current_worker()
            except BaseException as error:
                query_close=getattr(error,'native_query_close_receipt',None)
                remember('worker_original_query_close',error)
            finally:
                try: boot.phase_current_worker('query_close',stage='AFTER')
                except BaseException as error: remember('worker_query_close_phase_after',error)
        bank=None; backend=None
    native_receipt=None
    try: native_receipt=boot.current_worker_receipt()
    except BaseException as error: remember('worker_native_terminal_receipt',error)
    if native_receipt is not None:
        errors.extend(copy.deepcopy(native_receipt['phase_failures']))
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
    if not errors:
        try:
            from assets import development_sampling_native_model_init_parent_v11 as parent
            # Pure metadata classifier; this import creates no parent process.
            receipt['status']='PASS_NATIVE_MODEL_INIT_WORKER'; receipt['execution_outcome']='MODEL_INITIALIZED_AND_OWNED_CLEANUP_RETURNED'
            receipt['completion_review']=parent._validate_worker_model_init_completion(receipt)
        except BaseException as error:
            receipt['status']='FAIL_NATIVE_MODEL_INIT_WORKER';receipt['execution_outcome']='MODEL_INIT_DIAGNOSTIC_FAILED'
            remember('worker_terminal_classifier',error)
    try: support.publish(OUT/'worker_done_v1.json',receipt)
    except BaseException as error:
        remember('worker_done_publication',error);receipt['status']='FAIL_NATIVE_MODEL_INIT_WORKER'
        receipt['execution_outcome']='MODEL_INIT_DIAGNOSTIC_FAILED'
        support.publish(OUT/'worker_publication_failure_v1.json',receipt)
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

