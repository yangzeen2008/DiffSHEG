"""Measure the v831 E9 initialization stages with zero field calls."""
import gc
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
from contextlib import closing
from types import SimpleNamespace

import psutil

from assets import c010_e9_tail_order_local as pair
from utils.c010_es_owned_process import Identity, WindowsJob


OUT = pair.ROOT / 'logs/c010_fm_e9_local_headroom_LOCAL_20261112_v1'
PREVIOUS = pair.OUT / 'final_state.json'
PREVIOUS_SHA = 'e230184f85264136e7c3c6e6da86468fe1b5da7ef697f30f3562458c25226667'
DEADLINE_SECONDS = 90


def measure(info):
    limits = info['proposed_contract']['limits']
    process = psutil.Process()
    started = time.monotonic()
    rows = []
    cuda = None

    def mark(stage, *, cleanup=False):
        memory = process.memory_full_info()
        row = dict(stage=stage, seconds=time.monotonic()-started, available=psutil.virtual_memory().available,
                   rss=memory.rss, uss=memory.uss, private=memory.private, vms=memory.vms)
        if cuda is not None:
            row.update(allocated=cuda.memory_allocated(), reserved=cuda.memory_reserved(),
                       peak_allocated=cuda.max_memory_allocated(), peak_reserved=cuda.max_memory_reserved())
        rows.append(row)
        with (OUT / 'stages.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
        if not cleanup:
            pair.require(row['available'] >= limits['free_host_floor_bytes'], f'Available RAM floor at {stage}')
            pair.require(row['rss'] <= limits['rss_cap_bytes'], f'Process RSS cap at {stage}')
            if cuda is not None:
                pair.require(row['peak_allocated'] <= limits['gpu_allocated_cap_bytes']
                             and row['peak_reserved'] <= limits['gpu_reserved_cap_bytes'], f'CUDA caps at {stage}')

    status, reason = 'STOP', None
    model = state = previous_flags = None
    try:
        mark('stdlib_baseline')
        time.sleep(.5)
        mark('stdlib_idle_control')
        import numpy as np
        import torch
        from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves

        mark('framework_imports')
        pair.require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Single local CUDA device')
        pair.require(torch.cuda.mem_get_info(0)[0] >= limits['free_gpu_floor_MiB'] * (1 << 20), 'Initial CUDA free floor')
        cuda = torch.cuda
        mark('cuda_context')
        features, _ = pair.conditions(info, np)
        mark('verified_conditions')
        model_hash = pair.source_check(info, torch)
        inputs = info['source_inputs']
        ckpt = pair.read_bound(inputs['parent'])
        config = json.loads(pair.read_bound(inputs['original_config']).read_text('utf8'))
        mark('source_and_checkpoint_stream_hash')
        opt = SimpleNamespace(**dict(config, device=torch.device('cuda:0'), mode='test', mean_pose_path=None))
        route_dataset_leaves()
        from models.flow_matching import FlowMatching
        from models.transformer import UniDiffuser

        mark('model_source_imports')
        previous_flags = pair.flags(torch)
        pair.set_flags(torch, (4, True, False, False, True, False, False))
        total = cuda.get_device_properties(0).total_memory
        cuda.set_per_process_memory_fraction(limits['gpu_reserved_cap_bytes'] / total, 0)
        model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                           aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
                           num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip,
                           no_eff=opt.no_eff, pe_type=opt.PE)
        mark('cpu_model_init')
        state = torch.load(str(ckpt), map_location='cpu', mmap=True, weights_only=False)
        pair.require((state['ep'], state['total_it']) == (9, 3010), 'Original E9 epoch and iteration')
        mark('checkpoint_mmap_deserialize')
        model.load_state_dict(state['encoder'], strict=True)
        mark('strict_encoder_copy_mapping_live')
        state = None
        mark('checkpoint_mapping_released')
        pair.require(model_hash(model.state_dict()) == info['proposed_contract']['parent_model_state_sha256'], 'E9 encoder state SHA')
        mark('cpu_encoder_digest')
        model.eval().requires_grad_(False).to(opt.device)
        cuda.synchronize()
        mark('cuda_encoder_resident')
        sampler = FlowMatching(opt)
        pair.require(sampler.use_rk4 and sampler.sample_steps == 50 and sampler.prefix_condition, 'Original sampler configuration')
        mark('sampler_constructed')
        time.sleep(.5)
        mark('resident_idle_control')
        status = 'COMPLETE_ZERO_FIELD'
    except Exception as exc:
        reason = f'{type(exc).__name__}: {exc}'
    finally:
        model = state = None
        gc.collect()
        if cuda is not None:
            cuda.synchronize()
            cuda.empty_cache()
            cuda.set_per_process_memory_fraction(1.0, 0)
            if previous_flags is not None:
                pair.set_flags(torch, previous_flags)
        mark('cleanup', cleanup=True)
        pair.save(OUT / 'measurement.json', dict(status=status, reason=reason, phases=rows, field_calls=0,
                  label_reads=0, optimizer_updates=0, captures=0, training_steps=0,
                  flags_restored=previous_flags is None or pair.flags(torch) == previous_flags))
    return status == 'COMPLETE_ZERO_FIELD'


def owner(info):
    pair.require(socket.gethostname().upper() == 'DESKTOP-UKAG9BA' and Path.cwd().resolve() == pair.ROOT, 'Local workspace')
    pair.require(pair.file_hash(PREVIOUS) == PREVIOUS_SHA, 'v831 stop binding')
    original_claim = json.loads((pair.OUT/'claim.json').read_text('utf8'))
    pair.require(pair.file_hash(pair.__file__) == original_claim['runner_sha256'], 'Original runner binding')
    limits = info['proposed_contract']['limits']
    pair.host_resources(limits, psutil)
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(previous_sha256=PREVIOUS_SHA, implementation_sha256=pair.file_hash(__file__),
              owner=vars(Identity.observe(os.getpid())), worker_seconds=DEADLINE_SECONDS, limits=limits, field_calls=0,
              trace_limit_bytes=1 << 20, transfer_seconds=0, retries=0, purpose='initialize and release only'))
    gate = OUT / 'start'
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='4', NUMBA_CACHE_DIR=str(OUT/'numba'))
    started = time.monotonic()
    identities = {}
    stop = None
    with closing(WindowsJob('Local\\C010ES_' + secrets.token_hex(24))) as job:
        with (OUT/'worker.log').open('xb') as stream:
            child = subprocess.Popen([sys.executable, '-B', '-m', 'assets.c010_e9_local_headroom', 'worker'],
                                     cwd=pair.ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                job.attach(child)
                gate.touch(exist_ok=False)
                while child.poll() is None:
                    for pid in job.members() - identities.keys():
                        try:
                            identities[pid] = Identity.observe(pid)
                        except OSError:
                            pair.require(pid not in job.members(), 'Owned identity unavailable')
                    for identity in identities.values():
                        try:
                            if identity.alive():
                                pair.require(psutil.Process(identity.pid).memory_info().rss <= limits['rss_cap_bytes'], 'Owned RSS cap')
                        except psutil.NoSuchProcess:
                            pass
                    pair.require(time.monotonic()-started < DEADLINE_SECONDS, 'Worker time cap')
                    pair.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file()) < 1 << 20, 'Trace size cap')
                    time.sleep(.25)
            except Exception as exc:
                stop = str(exc)
            finally:
                if job.members():
                    job.terminate()
                if child.poll() is None:
                    child.kill()
                child.wait(timeout=10)
        gone = not job.members() and not any(i.alive() for i in identities.values())
    pair.save(OUT/'lifecycle.json', dict(native_exit=child.returncode, identities=[vars(i) for i in identities.values()],
                                       gone=gone, seconds=time.monotonic()-started, owner_stop=stop))
    pair.require(gone and stop is None and child.returncode == 0, 'Worker stopped; preserve stage evidence')


if __name__ == '__main__':
    info = pair.admission()
    if sys.argv[1:] == ['owner']:
        owner(info)
    else:
        pair.require(sys.argv[1:] == ['worker'], 'Explicit owner or worker argument')
        deadline = time.monotonic() + 10
        while not (OUT / 'start').is_file():
            pair.require(time.monotonic() < deadline, 'Owner start gate timeout')
            time.sleep(.05)
        claim = json.loads((OUT / 'claim.json').read_text('utf8'))
        pair.require(Identity(**claim['owner']).alive() and pair.file_hash(__file__) == claim['implementation_sha256'], 'Bound owner')
        sys.exit(0 if measure(info) else 1)
