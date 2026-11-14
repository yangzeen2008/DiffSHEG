"""One CPU mmap read of six BN buffers in each of three authenticated snapshots."""
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import zipfile

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'logs/c010_existing_bn_buffer_identity_real_LAN_20261108_once_v2'
WORK = ROOT/'.lan-runtime/existing_bn_buffer_identity_v2'
CONTEXT = ROOT/'logs/c010_existing_bn_buffer_identity_CPU_20261108_v2/plan.json'
START = time.monotonic()


def require(value, message):
    if not value:
        raise RuntimeError(message)


def save(name, value):
    raw = json.dumps(value, indent=2, allow_nan=False).encode('utf-8')
    require(len(raw) <= 1 << 20, 'Scalar output1MiB')
    with (RUN/name).open('xb') as f:
        f.write(raw)


def main():
    import psutil
    me = psutil.Process()
    plan = json.loads(CONTEXT.read_text('utf-8'))
    require(plan['role'] == 'existing_bn_buffer_identity_CPU_once_v2' and
            abs(plan['remaining_wall_seconds']+plan['prior_cpu_consumed_seconds']-60)<1e-9 and
            abs(plan['owner_wall_seconds']+plan['prior_owner_consumed_seconds']-90)<1e-9,
            'Exact CPU60/owner90 scope')
    require(sys.version_info[:3] == (3,9,13) and Path(sys.base_prefix).resolve() ==
            Path(plan['runtime_base_prefix']).resolve(), 'Private original Python identity')
    require(set(plan['inputs']) == {'E9','I','AT'} and len(plan['exact_buffer_names']) == 6,
            'Only current three snapshots/six buffers')
    RUN.mkdir(exist_ok=False)
    identity = dict(pid=me.pid, create_time=me.create_time())
    save('claim.json',dict(identity=identity,nonce=plan['nonce']))
    self_binding = plan['self_binding']
    self_bytes = Path(__file__).read_bytes()
    require(Path(self_binding['path']).resolve() == Path(__file__).resolve() and len(self_bytes) == self_binding['bytes'] and hashlib.sha256(self_bytes).hexdigest() == self_binding['sha256'], 'Exact current self-source SHA before import')
    del self_bytes
    base = Path(sys.base_prefix).resolve()
    allowed = {str(Path(x['path']).resolve()) for x in list(plan['inputs'].values())+[plan['helper_binding'],plan['self_binding']]}
    outputs = {'preflight_cpu.json','analysis.json','input_final_SHA.json','result.json','STOP.json'}
    audit_events = dict(null_device_opens=0,forbidden_attempts=0,denied_events=[])
    import_denial_baseline = None

    def audit(event, args):
        if event in ('subprocess.Popen','os.system','os.fork','os.posix_spawn','socket.connect','socket.bind'):
            audit_events['forbidden_attempts'] += 1
            audit_events['denied_events'].append(dict(event=event,phase='IMPORT' if import_denial_baseline is None else 'PAYLOAD'))
            raise PermissionError('No spawn or network')
        if event == 'import' and str(args[0]).split('.')[0] in ('models','trainers'):
            audit_events['forbidden_attempts'] += 1
            audit_events['denied_events'].append(dict(event=event,phase='IMPORT' if import_denial_baseline is None else 'PAYLOAD'))
            raise PermissionError('No production model/trainer imports')
        if event != 'open' or not isinstance(args[0], (str,bytes,os.PathLike)):
            return
        # Same exact Windows null device RDWR exception as existing owned IO.
        if os.name == 'nt' and os.fsdecode(args[0]).casefold() == os.devnull.casefold():
            mode, flags = args[1], args[2]
            mask = os.O_RDWR | getattr(os,'O_BINARY',0) | getattr(os,'O_NOINHERIT',0)
            require(mode is None and isinstance(flags,int) and not flags & ~mask and
                    flags & (os.O_WRONLY|os.O_RDWR) == os.O_RDWR, 'Exact NUL RDWR only')
            audit_events['null_device_opens'] += 1
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1] or '', args[2]
        writing = any(c in str(mode) for c in 'wax+') or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if writing:
            require(path.parent == RUN and path.name in outputs, 'Only current named scalar outputs')
        elif path.is_relative_to(ROOT):
            library = (path.is_relative_to(ROOT/'.venv') or path.is_relative_to(base/'Lib') or
                       path.is_relative_to(base/'DLLs') or path == base/'python39.zip')
            require(str(path) in allowed or path == CONTEXT or path == WORK/'monitor_ready.json' or library,
                    'No unbound project reads')
    sys.addaudithook(audit)
    peak = 0
    opaque_bytes = 0
    tensor_bytes = 0
    completed = []
    initial = {}
    final = []
    metadata = []
    restoration = None
    host = None
    error = None
    analysis = None
    patches = []
    denied = {}
    np = torch = None
    flags_entry = None

    def check():
        nonlocal peak
        peak = max(peak, me.memory_info().rss)
        require(time.monotonic()-START < plan['remaining_wall_seconds'] and peak <= 2 << 30 and not me.children(recursive=True),
                'CPU60/2GiB/no child')
        require(sum(x.stat().st_size for x in RUN.iterdir() if x.is_file()) <= 1 << 20, 'Output1MiB')

    def file_digest(binding):
        nonlocal opaque_bytes
        path = Path(binding['path'])
        require(path.resolve() == path and not path.is_symlink() and path.stat().st_size == binding['bytes'],
                'Exact immutable input path/size')
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(1<<20), b''):
                check()
                h.update(block)
                opaque_bytes += len(block)
        require(h.hexdigest() == binding['sha256'], 'Bound file SHA')
        stat = path.stat()
        return dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,sha256=h.hexdigest())

    def deny(label):
        def no_call(*args, **kwargs):
            denied[label] = denied.get(label,0)+1
            raise RuntimeError('Forbidden API: '+label)
        return no_call

    def flags():
        return dict(dtype=str(torch.get_default_dtype()),threads=torch.get_num_threads(),
                    interop_threads=torch.get_num_interop_threads(),
                    deterministic=torch.are_deterministic_algorithms_enabled(),
                    warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                    numpy_error=np.geterr(),switch=sys.getswitchinterval(),no_pyc=sys.dont_write_bytecode)

    try:
        while not (WORK/'monitor_ready.json').exists():
            require(time.monotonic()-START < 10, 'Current owner registration')
            time.sleep(.02)
        attach = json.loads((WORK/'monitor_ready.json').read_text())
        require(attach['pid'] == me.pid and attach['nonce'] == plan['nonce'], 'Exact owner attach')
        check()
        resource = dict(available_RAM_bytes=psutil.virtual_memory().available,
                        available_disk_bytes=psutil.disk_usage(str(ROOT)).free)
        save('preflight_cpu.json', resource)
        require(resource['available_RAM_bytes'] >= 4 << 30 and resource['available_disk_bytes'] >= 16 << 30,
                'Original CPU RAM4GiB/disk16GiB floors')
        helper = plan['helper_binding']
        file_digest(helper)
        # Imports occur in the owned bounded role, never a local smoke process.
        python_entry = random.getstate()
        import numpy as np
        numpy_entry = np.random.get_state()
        import torch
        require(torch.__version__ == plan['runtime_torch_version'] == '2.7.1+cu128', 'Existing remote Torch identity')
        require(not vars(torch.cuda).get('_initialized',False), 'No CUDA initialization')
        host = (python_entry, numpy_entry, torch.get_rng_state().clone())
        import_denial_baseline = audit_events['forbidden_attempts']
        flags_entry = flags()
        for obj, name in [(torch.nn.Module,'__init__'),(torch.nn.Module,'_call_impl'),
                          (torch.optim.Optimizer,'__init__'),(torch.autograd,'grad'),
                          (torch.autograd,'backward'),(torch.Tensor,'backward'),(torch.Tensor,'cuda'),
                          (torch.cuda,'init'),(torch.cuda,'_lazy_init'),(torch.cuda,'is_available'),
                          (torch.cuda,'device_count')]:
            patches.append((obj,name,getattr(obj,name)))
            setattr(obj,name,deny(str(obj)+'.'+name))
        snapshots = {}
        for slot in ('E9','I','AT'):
            binding = plan['inputs'][slot]
            initial[slot] = file_digest(binding)
            with zipfile.ZipFile(binding['path']) as archive:
                infos = [x for x in archive.infolist() if x.filename.endswith('/data.pkl')]
                require(len(infos) == 1 and infos[0].file_size <= 32 << 20, 'One bounded pickle metadata member')
                metadata.append(dict(slot=slot,pickle_bytes=infos[0].file_size,
                                     storage_payload_policy='Only six selected CPU BN buffers; other tensors mmap references'))
            check()
            state = torch.load(binding['path'],map_location='cpu',mmap=True,weights_only=False)
            require(isinstance(state,dict) and isinstance(state.get('encoder'),dict), 'Original checkpoint state mapping')
            numpy_arrays = []
            def note_numpy(value, trail=''):
                if isinstance(value,np.ndarray):
                    numpy_arrays.append(dict(path=trail,shape=list(value.shape),dtype=str(value.dtype),bytes=value.nbytes))
                elif isinstance(value,dict):
                    for key,child in value.items():
                        note_numpy(child,trail+'/'+str(key))
                elif isinstance(value,(tuple,list)):
                    for index,child in enumerate(value):
                        note_numpy(child,trail+'/'+str(index))
            note_numpy(state)
            metadata[-1]['numpy_arrays_reconstructed_by_pickle'] = numpy_arrays
            selected = {}
            for name in plan['exact_buffer_names']:
                tensor = state['encoder'][name]
                counter = name.endswith('num_batches_tracked')
                require(isinstance(tensor,torch.Tensor) and tensor.device.type == 'cpu' and
                        tuple(tensor.shape) == (() if counter else (128,)) and
                        tensor.dtype == (torch.int64 if counter else torch.float32) and
                        not tensor.requires_grad and tensor.storage_offset() == 0 and tensor.is_contiguous(),
                        'Exact selected CPU BN shape/dtype/layout')
                array = tensor.detach().numpy().copy()
                require(bool(np.isfinite(array).all()) and (not name.endswith('running_var') or bool((array>=0).all())),
                        'Finite BN buffer and nonnegative variance')
                raw = array.tobytes()
                tensor_bytes += len(raw)
                selected[name] = dict(shape=list(array.shape),dtype=str(array.dtype),bytes=len(raw),
                                      raw_sha256=hashlib.sha256(raw).hexdigest(),
                                      values=[int(array)] if counter else array.tolist())
                del tensor,array,raw
            snapshots[slot] = selected
            require(sum(x['bytes'] for x in selected.values()) == 2064, 'Exactly selected target2064 bytes per checkpoint')
            completed.append(slot)
            del state,selected
            gc.collect()
            check()
        namespace = {'__name__':'existing_buffer_identity_math'}
        exec(compile(Path(helper['path']).read_text('utf-8'),'<bound-buffer-identity-helper>','exec'),namespace)
        analysis = namespace['analyze'](plan,snapshots)
        analysis['checkpoint_metadata_accounting'] = metadata
        save('analysis.json',analysis)
        check()
    except BaseException as exc:
        error = repr(exc)
    finally:
        if host is not None:
            try:
                random.setstate(host[0])
                np.random.set_state(host[1])
                torch.set_rng_state(host[2])
                actual_np = np.random.get_state()
                restoration = dict(Python_RNG=random.getstate()==host[0],
                                   NumPy_RNG=(actual_np[0]==host[1][0] and np.array_equal(actual_np[1],host[1][1]) and
                                              actual_np[2:]==host[1][2:]),
                                   Torch_CPU_RNG=bool(torch.equal(torch.get_rng_state(),host[2])),
                                   flags=flags()==flags_entry,
                                   CUDA_never_initialized=not vars(torch.cuda).get('_initialized',False))
                require(all(restoration.values()), 'Actual current CPU RNG/flags restored')
            except BaseException as exc:
                error = (error or '')+' RESTORATION '+repr(exc)
        for obj,name,value in reversed(patches):
            setattr(obj,name,value)
        try:
            for slot,binding in plan['inputs'].items():
                if slot not in initial:
                    final.append(dict(slot=slot,match=None,reason='Not authenticated before failure'))
                    continue
                current = file_digest(binding)
                final.append(dict(slot=slot,match=current==initial[slot],identity=current))
            file_digest(plan['helper_binding'])
            file_digest(plan['self_binding'])
            match = len(initial)==3 and all(x['match'] is True for x in final)
            save('input_final_SHA.json',dict(files=final,match=match,helper_match=True))
            if error is None:
                require(match,'All three authenticated file identities unchanged')
        except BaseException as exc:
            error = (error or '')+' FINAL_SHA '+repr(exc)
        gc.collect()
        elapsed = time.monotonic()-START
        if elapsed >= plan['remaining_wall_seconds']:
            error = (error or '')+' CPU60 terminal deadline'
        if error is None:
            require(restoration is not None and not denied and audit_events['forbidden_attempts']==import_denial_baseline,
                    'Current successful state/API boundary')
        report = dict(status='COMPLETE_EXISTING_BN_BUFFER_IDENTITY_NOT_QUALITY' if error is None else 'STOP_NO_AUTOMATIC_RETRY',
                      error=error,identity=identity,nonce=plan['nonce'],groups_completed=len(completed),
                      completed_checkpoints=completed,selected_BN_tensor_payload_bytes=tensor_bytes,
                      opaque_input_hash_bytes=opaque_bytes,metadata_accounting=metadata,
                      state_restoration=restoration,max_RSS_bytes=peak,elapsed_seconds=elapsed,
                      model_calls=0,GPU_calls=0,VJP=0,updates=0,generation=0,quality_scores=0,
                      parameter_Adam_numerical_reads=0,forbidden_API_attempts=denied,audit=audit_events,
                      historical_unknowns='PRESERVED',import_denial_baseline=import_denial_baseline,
                      Torch_CPU_RNG_scope='After successful Torch import; Python/NumPy entry before Torch import',
                      import_phase_GPU_or_library_API_counts='NOT_CERTIFIED; denied spawn events retained, no subprocess allowed')
        save('result.json' if error is None else 'STOP.json',report)
    if error:
        raise RuntimeError(error)
    print(json.dumps(dict(status=report['status'],identity=identity,groups=3)),flush=True)


if __name__ == '__main__':
    main()
