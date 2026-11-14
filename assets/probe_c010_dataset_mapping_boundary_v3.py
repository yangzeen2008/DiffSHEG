"""One bounded read-only LMDB replay; no model, optimizer, backward or training."""
import copy
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import psutil
from assets import c010_owned_runtime_control_v5 as R
from assets.c010_windows_mapped_residency_v1 import MappedResidency

OUT = ROOT/'logs/c010_dataset_mapping_boundary_20261106_v3'


def worker():
    sys.stdout.buffer.write(R.PREFIX+json.dumps(dict(kind='HELLO', **R.current_identity())).encode()+b'\n')
    sys.stdout.buffer.flush()
    raw=sys.stdin.buffer.readline((1<<20)+1)
    assert len(raw)<=1<<20 and raw.endswith(b'\n')
    grant=json.loads(raw)
    assert Path(grant['root']).resolve()==OUT.resolve() and not R.LIVE_OWNED_RUNTIME_ENABLED
    null_attempts=[]
    def trace_null_device(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).casefold()==os.devnull.casefold():
            frames=[];frame=sys._getframe(1)
            for _ in range(10):
                if frame is None:break
                frames.append(dict(file=frame.f_code.co_filename,function=frame.f_code.co_name,line=frame.f_lineno))
                frame=frame.f_back
            null_attempts.append(dict(mode=args[1],flags=args[2],frames=frames))
    sys.addaudithook(trace_null_device)
    policy=R.RuntimeIO(OUT,grant['manifest'],role='worker')
    policy.install(grant['attestation'])
    import numpy as np
    import torch
    import types
    def forbidden(*args,**kwargs):raise RuntimeError('Model/checkpoint/training execution forbidden in Dataset boundary probe')
    torch.load=forbidden
    from assets.c010_owned_backend_v5 import OwnedBackend
    spec=R.read_json(ROOT/'logs/c010_lmdb_mapping_integration_CPU_20261106/disabled_owned_runtime_plan_v5.json')['backend_spec']
    context=types.SimpleNamespace(io=policy,authorize=forbidden)
    backend=OwnedBackend(spec,context)
    backend.out=OUT;backend.torch=torch;backend.device=torch.device('cpu')
    backend.cfg=R.read_json(R.checked(spec['original_config']))
    backend._new_trainer=forbidden
    backend._install_archive()
    print(json.dumps(dict(probe='BOOTSTRAP_DIAGNOSTIC',CUDA_initialized=torch.cuda.is_initialized(),IO_denied_events=policy.denied_count,IO_snapshot=policy.snapshot())),flush=True)
    device_denials=[e for e in policy.events if 'denied' in e]
    assert not torch.cuda.is_initialized()
    assert policy.denied_count==1 and len(device_denials)==1
    assert device_denials[0]['denied']=='Only the exact Windows null-device RDWR open is permitted'
    baseline_device_denials=policy.denied_count
    backend.Model=forbidden;backend.Trainer=forbidden
    candidate_class=backend.Dataset;original_class=candidate_class.__mro__[1]
    assert original_class.__name__=='BeatDataset'
    options=backend._options('train_cache')
    order=torch.randperm(38468,generator=torch.Generator().manual_seed(620935)).tolist()
    positions=(1,4095,4096,4097)
    def packet(value):
        result={}
        for key,item in sorted(value.items()):
            assert isinstance(item,torch.Tensor) and item.device.type=='cpu' and not item.requires_grad
            a=item.detach().contiguous().numpy()
            result[key]=dict(dtype=str(item.dtype),shape=list(item.shape),sha256=hashlib.sha256(a.tobytes()).hexdigest())
        return result
    baseline=original_class(options,'train',build_cache=False)
    expected={}
    for position in positions:expected[position]=packet(baseline[order[position-1]])
    baseline.lmdb_env.close();baseline.lmdb_env=None
    dataset=candidate_class(options,'train',build_cache=False);backend.dataset=dataset
    metadata_before=(dataset.axis_angle_stats_id,dataset.motion_cache_id)
    A_reset=backend._prepare_training_mapping('A_nine')
    assert dataset.lmdb_env is None and dataset._c010_mapping_reads==dataset._c010_mapping_cycles==0
    held=None;held_digest=None;checks=[];getitem_calls=4
    try:
        for position,index in enumerate(order[:4097],1):
            value=dataset[index];getitem_calls+=1
            if position in positions:
                actual=packet(value);assert actual==expected[position],f'Actual Dataset output mismatch at {position}'
                checks.append(dict(position=position,index=index,field_count=len(actual),all_fields_bitwise_sha_equal=True))
            if position==4096:
                held=value;held_digest=packet(held);old_environment=dataset.lmdb_env
                assert dataset._c010_mapping_reads==4096 and dataset._c010_mapping_cycles==0
            if position==4097:
                assert dataset._c010_mapping_reads==1 and dataset._c010_mapping_cycles==1
                assert dataset.lmdb_env is not old_environment
                assert packet(held)==held_digest
            del value
        boundary_cycle_count=dataset._c010_mapping_cycles
        # Synthetic terminal counter state only; no A-arm training was run.
        dataset._c010_mapping_reads=3924;dataset._c010_mapping_cycles=46
        before_B_environment=dataset.lmdb_env
        B_reset=backend._prepare_training_mapping('B_four')
        assert B_reset['before']['reads']==3924 and B_reset['before']['cycles']==46
        assert dataset.lmdb_env is None and dataset._c010_mapping_reads==dataset._c010_mapping_cycles==0
        assert packet(held)==held_digest
        first_B=dataset[order[0]];getitem_calls+=1
        assert packet(first_B)==expected[1]
        assert dataset.lmdb_env is not before_B_environment
        assert dataset._c010_mapping_reads==1 and dataset._c010_mapping_cycles==0
        assert metadata_before==(dataset.axis_angle_stats_id,dataset.motion_cache_id)
        print(json.dumps(dict(probe='DATASET_FINAL_DIAGNOSTIC',CUDA_initialized=torch.cuda.is_initialized(),IO_denied_events=policy.denied_count,IO_snapshot=policy.snapshot())),flush=True)
        assert not torch.cuda.is_initialized() and policy.denied_count==baseline_device_denials
        print(json.dumps(dict(probe='ACTUAL_DATASET_MAPPING_BOUNDARY_ONLY',status='PASS_ACTUAL_DATASET_BOUNDARY_AND_ARM_RESET',
            candidate_block_reads=4096,actual_candidate_prefix_reads=4097,actual_Dataset_getitem_calls=getitem_calls,
            boundary_checks=checks,field_names=sorted(expected[1]),held_tensor_packet_stable_after_cycle_and_B_reset=True,
            boundary_cycles=boundary_cycle_count,A_reset=A_reset,B_reset=B_reset,
            B_reset_input_state_synthetic=True,B_first_output_equals_original_first=True,
            B_after_first_read=dict(reads=dataset._c010_mapping_reads,cycles=dataset._c010_mapping_cycles),
            motion_and_stats_metadata_unchanged=True,source_archive_and_training_payloads_read=True,
            weight_checkpoints_loaded=0,model_constructions=0,model_calls=0,backward_or_VJP=0,
            optimizer_updates=0,new_quality_scores=0,CUDA_initialized=False,IO_denied_events=policy.denied_count,
            known_device_denials_before_Dataset=baseline_device_denials,new_Dataset_denials=policy.denied_count-baseline_device_denials,
            NULL_device_attempts=null_attempts)),flush=True)
    finally:
        if dataset.lmdb_env is not None:dataset.lmdb_env.close();dataset.lmdb_env=None






def owner():
    assert not OUT.exists(), 'One attribution probe; no automatic retry'
    assert not R.LIVE_OWNED_RUNTIME_ENABLED
    plan = R.read_json(ROOT/'logs/c010_lmdb_mapping_integration_CPU_20261106/disabled_owned_runtime_plan_v5.json')
    for row in R.read_json(ROOT/'logs/c010_lmdb_mapping_integration_CPU_20261106/static_readback_v1.json')['sources']:
        R.checked(row)
    R.checked(dict(path=str(ROOT/'assets/c010_windows_mapped_residency_v1.py'),
        bytes=(ROOT/'assets/c010_windows_mapped_residency_v1.py').stat().st_size,
        sha256=hashlib.sha256((ROOT/'assets/c010_windows_mapped_residency_v1.py').read_bytes()).hexdigest()))
    assert plan['training_authorized'] is False
    database = Path(plan['backend_spec']['cache_root'])/'train/bvh_rot_cache_len34_stride10/data.mdb'
    assert database.is_file() and database.stat().st_size == 9770000384
    assert psutil.virtual_memory().available >= 16*(1 << 30), 'Keep original host admission floor'
    started = time.monotonic()
    OUT.mkdir()
    me = psutil.Process()
    nonce = secrets.token_hex(24)
    protocol = dict(scope='ACTUAL_DATASET_FIXED4096_BOUNDARY_AND_ARM_RESET_NO_MODEL',
        total_seconds=180, worker_seconds=150, cleanup_seconds=15,
        tree_RSS_cap_bytes=12*(1 << 30), minimum_host_available_bytes=4*(1 << 30),
        output_cap_bytes=64 << 20, training_authorized=False)
    protocol['fixed_reads_per_mapping']=4096
    protocol['candidate_block_length_search']=False
    protocol_hash = R.digest(protocol)
    for name, value in [('runtime_spec_v1.json', protocol), ('owner_token_v1.json',
                        dict(pid=me.pid, create_time=me.create_time(), protocol_sha256=protocol_hash))]:
        with (OUT/name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream)
    child = pump = sink = None
    known = {}
    peak = 0
    error = None
    cleanup_errors = []
    result = None
    last_print = 0
    try:
        sink = R.BoundedBootstrapSink(OUT/'worker_output_v1.txt', 1 << 20)
        env = R.child_environment(OUT, dict(os.environ, CUDA_VISIBLE_DEVICES='',
            C010_TRAINING_NONCE=nonce, PYTHONDONTWRITEBYTECODE='1'))
        child = subprocess.Popen([sys.executable, '-B', '-X', 'utf8', str(Path(__file__).resolve()), '--worker'],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        pump = R.PipePump(child.stdout, sink)
        pump.start()
        while pump.hello.empty():
            assert time.monotonic() < started+10 and child.poll() is None and pump.error is None
            peak = max(peak, R.observe_tree(child, known))
            time.sleep(.02)
        subject = R.verify_descendant(child, pump.hello.get_nowait())
        known[subject.pid] = subject.create_time()
        manifest = copy.deepcopy(plan['io_manifest_template'])
        manifest.update(execution_enabled=True, training_authorized=False, execution_ready=False,
            output_root=str(OUT), writer_pid=subject.pid, protocol_sha256=protocol_hash,
            read_only_files=[dict(plan['backend_spec']['source_archive'], readers=['worker'])], read_only_trees=[str(Path(plan['backend_spec']['cache_root'])/'train')], generation_gated_files=[])
        manifest['quotas']['output_bytes'] = 64 << 20
        manifest['quotas']['cache_and_temporary_bytes'] = 32 << 20
        attestation = R.attest(dict(pid=me.pid, create_time=me.create_time()),
            dict(pid=subject.pid, create_time=subject.create_time()), 'worker', nonce, protocol_hash, 'creator')
        child.stdin.write(json.dumps(dict(root=str(OUT), database=str(database), manifest=manifest,
                                         attestation=attestation)).encode()+b'\n')
        child.stdin.flush()
        child.stdin.close()
        while child.poll() is None:
            now = time.monotonic()
            assert now < started+150, 'Read-only attribution deadline'
            peak = max(peak, R.observe_tree(child, known))
            assert psutil.virtual_memory().available >= 4*(1 << 30), 'Host available floor'
            assert pump.error is None, 'Bounded output pump'
            assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) <= 64 << 20
            if now-last_print >= 20:
                print(json.dumps(dict(kind='READ_ONLY_MEMORY_PROBE_PROGRESS', elapsed_seconds=now-started,
                                      sampled_tree_RSS_peak_bytes=peak)), flush=True)
                last_print = now
            time.sleep(.2)
        pump.close()
        assert child.returncode == 0, 'Read-only attribution STOP; no retry'
        for line in (OUT/'worker_output_v1.txt').read_text(encoding='utf-8').splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get('probe') == 'ACTUAL_DATASET_MAPPING_BOUNDARY_ONLY':
                result = row
        assert result and result['status'] == 'PASS_ACTUAL_DATASET_BOUNDARY_AND_ARM_RESET'
    except BaseException as exc:
        error = type(exc).__name__+': '+str(exc)
    finally:
        if child is not None:
            for action in (lambda: R.observe_tree(child, known, enforce=False),
                           lambda: R.stop_known(known, min(started+180, time.monotonic()+5)),
                           lambda: child.wait(timeout=5)):
                try:
                    action()
                except BaseException as exc:
                    cleanup_errors.append(type(exc).__name__+': '+str(exc))
        for item in (pump, sink):
            if item is not None:
                try:
                    item.close()
                except BaseException as exc:
                    cleanup_errors.append(type(exc).__name__+': '+str(exc))
        receipt = dict(status='STOP_ATTRIBUTION_NO_RETRY' if error or cleanup_errors else 'PASS_ZERO_UPDATE_ACTUAL_DATASET_MAPPING_BOUNDARY',
            error=error, cleanup_errors=cleanup_errors, elapsed_seconds=time.monotonic()-started,
            sampled_owned_tree_RSS_peak_bytes=peak, worker_result=result,
            owned_exit_observation=R._owned_exit_observation(known), training_authorized=False,
            optimizer_updates=0, model_calls=0, automatic_retry=False, new_training_attempt_queued=False)
        with (OUT/'owner_result_v1.json').open('x', encoding='utf-8') as stream:
            json.dump(receipt, stream, indent=2)
        print(json.dumps({k:receipt[k] for k in ('status', 'error', 'elapsed_seconds',
            'sampled_owned_tree_RSS_peak_bytes', 'optimizer_updates')}), flush=True)
    assert error is None and not cleanup_errors, 'Attribution STOP; evidence retained'


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        worker()
    else:
        assert sys.argv[1:] == ['--run-once']
        owner()
