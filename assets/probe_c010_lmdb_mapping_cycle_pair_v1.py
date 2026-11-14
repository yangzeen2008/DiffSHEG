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
from assets import c010_owned_runtime_control_v4 as R
from assets.c010_windows_mapped_residency_v1 import MappedResidency

OUT = ROOT/'logs/c010_lmdb_mapping_cycle_pair_20261106_v1'


def worker():
    sys.stdout.buffer.write(R.PREFIX+json.dumps(dict(kind='HELLO', **R.current_identity())).encode()+b'\n')
    sys.stdout.buffer.flush()
    raw=sys.stdin.buffer.readline((1<<20)+1)
    assert len(raw)<=1<<20 and raw.endswith(b'\n')
    grant=json.loads(raw)
    assert Path(grant['root']).resolve()==OUT.resolve() and not R.LIVE_OWNED_RUNTIME_ENABLED
    policy=R.RuntimeIO(OUT,grant['manifest'],role='worker')
    policy.install(grant['attestation'])
    def no_research(event,args):
        if event=='import' and args[0].split('.')[0] in ('models','trainers','datasets','runner'):
            raise RuntimeError('Raw LMDB pair only; no research model imports')
    sys.addaudithook(no_research)
    import numpy as np
    import torch
    import lmdb
    from assets.c010_lmdb_mapping_cycle_v1 import READS_PER_MAPPING, training_dataset_with_bounded_mapping
    assert READS_PER_MAPPING==4096 and not torch.cuda.is_initialized()
    order_array=torch.randperm(38468,generator=torch.Generator().manual_seed(620935)).numpy()
    order=order_array.tolist()
    process=psutil.Process(); api=MappedResidency(); database=Path(grant['database'])
    before_stat=database.stat()
    class RawDataset:
        def __init__(self):
            self.loader_type='train';self._lmdb_path=str(database.parent)
            self.lmdb_env=lmdb.open(self._lmdb_path,readonly=True,lock=False)
            self._lmdb_owner_pid=os.getpid();self.open_calls=1
        def _get_lmdb_env(self):
            environment=self.lmdb_env
            if environment is not None and self._lmdb_owner_pid!=os.getpid():
                environment.close();environment=None
            if environment is None:
                environment=lmdb.open(self._lmdb_path,readonly=True,lock=False,readahead=False)
                self.lmdb_env=environment;self._lmdb_owner_pid=os.getpid();self.open_calls+=1
            return environment
        def __getitem__(self,index):
            with self._get_lmdb_env().begin(write=False) as txn:
                value=txn.get(f'{index:05d}'.encode('ascii'))
                assert isinstance(value,bytes) and value
                return value
        def close(self):
            if self.lmdb_env is not None:self.lmdb_env.close();self.lmdb_env=None
    baseline_digests=[];results=[];total_bytes=0;address_lookups=0
    for label,cls in [('ORIGINAL_SINGLE_MAPPING',RawDataset),('FIXED4096_MAPPING_CYCLE',training_dataset_with_bounded_mapping(RawDataset))]:
        started=time.monotonic();dataset=cls();base=None;rows=[];peak=0;digest=hashlib.sha256();held=None;held_sha=None;matched=0
        def snapshot(stage,count,mapped=True):
            nonlocal peak
            before=process.memory_full_info(); peak=max(peak,before.rss)
            residency=api.resident(base,before_stat.st_size) if mapped else None
            after=process.memory_full_info();peak=max(peak,after.rss)
            row=dict(stage=stage,reads=count,RSS_before_bytes=before.rss,RSS_after_bytes=after.rss,
                private_commit_bytes=after.private,USS_bytes=after.uss,LMDB_residency=residency,
                cycles=getattr(dataset,'_c010_mapping_cycles',0),open_calls=dataset.open_calls)
            rows.append(row)
            print(json.dumps(dict(probe='LMDB_MAPPING_PAIR_PROGRESS',arm=label,snapshot=row)),flush=True)
        try:
            assert dataset.lmdb_env.stat()['entries']==38468
            for i,index in enumerate(order,1):
                value=dataset[index];total_bytes+=len(value)
                item_hash=hashlib.sha256(value).digest()
                digest.update(index.to_bytes(8,'little')+len(value).to_bytes(8,'little')+item_hash)
                if label=='ORIGINAL_SINGLE_MAPPING':baseline_digests.append(item_hash)
                else:
                    assert item_hash==baseline_digests[i-1],f'Record mismatch at {i}'
                    matched+=1
                if i==1:held=value;held_sha=item_hash
                new_mapping=(i==1 or (label=='FIXED4096_MAPPING_CYCLE' and (i-1)%4096==0))
                if new_mapping:
                    with dataset.lmdb_env.begin(write=False,buffers=True) as txn:
                        view=txn.get(f'{index:05d}'.encode('ascii'));array=np.frombuffer(view,dtype=np.uint8,count=1)
                        base,_=api.identify(array.ctypes.data,database)
                        del array,view
                    address_lookups+=1
                if i%128==0:peak=max(peak,process.memory_info().rss)
                if i in (1,4096,4097,35968,38468) or (label=='FIXED4096_MAPPING_CYCLE' and i%4096==0):
                    snapshot('AFTER_FIRST_READ_AFTER_REOPEN' if i==4097 and label=='FIXED4096_MAPPING_CYCLE' else 'READS',i)
                if i==4097 and label=='FIXED4096_MAPPING_CYCLE':
                    assert hashlib.sha256(held).digest()==held_sha,'Owned bytes must survive mapping close'
                del value
        finally:dataset.close()
        mapping_name=api.mapped_name(base)
        assert not mapping_name or not mapping_name.casefold().endswith(str(database)[2:].casefold())
        snapshot('CLOSED',38468,False)
        assert hashlib.sha256(held).digest()==held_sha
        result=dict(arm=label,reads=38468,elapsed_seconds=time.monotonic()-started,
            rolling_index_length_content_sha256=digest.hexdigest(),per_record_candidate_matches=matched,
            mapping_cycles=getattr(dataset,'_c010_mapping_cycles',0),environment_open_calls=dataset.open_calls,
            sampled_process_RSS_peak_bytes=peak,held_bytes_survive_close=True,snapshots=rows)
        results.append(result)
    assert results[0]['rolling_index_length_content_sha256']==results[1]['rolling_index_length_content_sha256']
    assert results[1]['per_record_candidate_matches']==38468 and results[1]['mapping_cycles']==9 and results[1]['environment_open_calls']==10
    assert (database.stat().st_size,database.stat().st_mtime_ns)==(before_stat.st_size,before_stat.st_mtime_ns)
    assert not torch.cuda.is_initialized() and policy.denied_count==0
    print(json.dumps(dict(probe='LMDB_MAPPING_CYCLE_PAIR_ONLY',status='PASS_FIXED4096_RAW_RECORD_AND_RSS_PAIR',
        block_reads=4096,block_length_search=False,order_seed=620935,
        order_sha256=hashlib.sha256(order_array.tobytes()).hexdigest(),arms=results,
        total_raw_record_reads=76936,address_identification_buffer_lookups=address_lookups,total_copied_record_bytes=total_bytes,
        raw_bytes_and_order_equal=True,record_unpickling=False,HuBERT_loaded=False,full_Dataset_outputs_not_compared=True,
        reopening_uses_original_get_environment_arguments=True,models_loaded=0,optimizer_updates=0,
        backward_or_VJP=0,new_quality_scores=0,CUDA_initialized=False,
        source_size_and_mtime_unchanged=True,source_content_hash_not_recomputed=True)),flush=True)




def owner():
    assert not OUT.exists(), 'One attribution probe; no automatic retry'
    assert not R.LIVE_OWNED_RUNTIME_ENABLED
    plan = R.read_json(ROOT/'logs/c010_pathlib_single_open_CPU_20261106/disabled_owned_runtime_plan_v4.json')
    for row in R.read_json(ROOT/'logs/c010_pathlib_single_open_CPU_20261106/static_readback_v1.json')['sources']:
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
    protocol = dict(scope='FIXED4096_LMDB_RAW_RECORD_PAIR_NO_MODEL_OR_UPDATES',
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
            read_only_files=[dict(path=str(database), readers=['worker'])], read_only_trees=[], generation_gated_files=[])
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
            if row.get('probe') == 'LMDB_MAPPING_CYCLE_PAIR_ONLY':
                result = row
        assert result and result['status'] == 'PASS_FIXED4096_RAW_RECORD_AND_RSS_PAIR'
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
        receipt = dict(status='STOP_ATTRIBUTION_NO_RETRY' if error or cleanup_errors else 'PASS_ZERO_UPDATE_LMDB_MAPPING_PAIR',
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
