"""Run the frozen v830 prospective E9 tail-order diagnostic once on the local host."""
import argparse
import ast
import gc
import json
import os
from pathlib import Path
import pickle
import random
import secrets
import shutil
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from utils import c010_auxiliary_bundle_prepare_v1 as C
from utils.c010_auxiliary_bundle_real_backend_v1 import array_hash, file_hash, read_bound, require
from utils.c010_es_owned_process import Identity, WindowsJob


ROOT = Path(__file__).resolve().parents[1]
ADMISSION = ROOT / 'logs/c010_fm_e9_lookahead_noise_local_admission_LOCAL_JSON_20261112_v2/result.json'
ADMISSION_SHA = '8cb4bf1b4cd4c50d55aa77a6deb0612dddd2c0f45f00fe2071d08c06d8f7e917'
OUT = ROOT / 'logs/c010_fm_e9_lookahead_tail_order_paired_LOCAL_20261112_v1'
CASE = 'val_chain_04000_seed_1234'
ARMS = ('baseline', 'reverse_tail_pose', 'reverse_tail_expression')
CHANNELS = dict(reverse_tail_pose=slice(0, 141), reverse_tail_expression=slice(141, 192))


def save(path, obj):
    data = json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf8')
    with path.open('xb') as stream:
        stream.write(data)


def admission():
    require(file_hash(ADMISSION) == ADMISSION_SHA, 'Frozen v830 admission SHA mismatch')
    return json.loads(ADMISSION.read_text('utf8'))


def tail_order(draw, arm, window):
    if arm == 'baseline' or window:
        return draw
    channels = CHANNELS[arm]
    result = draw.clone()
    result[:, 30:34, channels] = draw[:, 30:34, channels].flip(1)
    return result


def conditions(info, np):
    with np.load(read_bound(info['source_inputs']['generation_features']), allow_pickle=False) as pack:
        features = C.select_conditions({k: pack[k] for k in pack.files}, CASE)
    digest = C.digest({key: array_hash(value) for key, value in sorted(features.items())})
    require(digest == info['proposed_contract']['conditions']['conditions_sha256'], 'Selected condition SHA mismatch')
    return features, digest


def source_check(info, torch=None):
    inputs = info['source_inputs']
    protocol = json.loads(read_bound(inputs['original_protocol']).read_text('utf8'))
    import hashlib
    with ZipFile(read_bound(inputs['source_archive'])) as archive:
        for name in ('models/transformer.py', 'models/flow_matching.py', 'utils/prefix_conditioning.py'):
            digest = protocol['source_hashes'][name]
            require(hashlib.sha256(archive.read(name)).hexdigest() == digest == file_hash(ROOT / name), name)
        raw = archive.read('assets/run_v5_late_lr_pair.py')
    require(hashlib.sha256(raw).hexdigest() == protocol['source_hashes']['assets/run_v5_late_lr_pair.py'], 'Original state serializer SHA')
    fn = next(node for node in ast.parse(raw.decode('utf8')).body
              if isinstance(node, ast.FunctionDef) and node.name == 'nested_hash')
    ns = dict(torch=torch, hashlib=hashlib)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'original_nested_hash', 'exec'), ns)
    return ns['nested_hash']


def host_resources(limits, psutil):
    require(psutil.virtual_memory().available >= limits['free_host_floor_bytes'], 'Available RAM below contract floor')
    require(shutil.disk_usage(ROOT).free >= limits['free_disk_floor_bytes'], 'Available disk below contract floor')


def flags(torch):
    return (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(), torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic, torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32)


def set_flags(torch, values):
    threads, deterministic, warn, benchmark, cudnn, matmul_tf32, cudnn_tf32 = values
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic, warn_only=warn)
    torch.backends.cudnn.benchmark = benchmark
    torch.backends.cudnn.deterministic = cudnn
    torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
    torch.backends.cudnn.allow_tf32 = cudnn_tf32


def generate(info):
    import numpy as np
    import psutil
    import torch
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves

    limits = info['proposed_contract']['limits']
    process = psutil.Process()
    host_resources(limits, psutil)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exact local CUDA device count')
    device = torch.device('cuda:0')
    require(torch.cuda.mem_get_info(device)[0] >= limits['free_gpu_floor_MiB'] * (1 << 20), 'CUDA free bytes below contract floor')
    features, condition_sha = conditions(info, np)
    model_hash = source_check(info, torch)
    inputs = info['source_inputs']
    ckpt = read_bound(inputs['parent'])
    config = json.loads(read_bound(inputs['original_config']).read_text('utf8'))
    require(config['fm_transition_blend'] == config['fm_rotation_speed_limit_deg'] == config['fm_rotation_smoothing_strength'] == 0,
            'No stats-dependent inference branches')
    opt = SimpleNamespace(**dict(config, device=device, mode='test', mean_pose_path=None))
    route_dataset_leaves()
    from models.flow_matching import FlowMatching
    from models.transformer import UniDiffuser

    def rng():
        return (pickle.dumps(random.getstate()), pickle.dumps(np.random.get_state()),
                torch.get_rng_state(), torch.cuda.get_rng_state(device))

    before_flags = flags(torch)
    py, numpy, cpu, gpu = rng()
    calls = 0
    def field_check(module, args):
        nonlocal calls
        calls += 1
        require(calls <= 2400, 'Field calls exceed frozen ceiling')
        if calls % 25 == 0:
            host_resources(limits, psutil)
            require(process.memory_info().rss <= limits['rss_cap_bytes'], 'Worker RSS cap')
            require(torch.cuda.max_memory_allocated(device) <= limits['gpu_allocated_cap_bytes'], 'CUDA allocated cap')
            require(torch.cuda.max_memory_reserved(device) <= limits['gpu_reserved_cap_bytes'], 'CUDA reserved cap')

    model = hook = None
    receipts = []
    try:
        set_flags(torch, (4, True, False, False, True, False, False))
        torch.cuda.set_per_process_memory_fraction(limits['gpu_reserved_cap_bytes'] / torch.cuda.get_device_properties(device).total_memory, device)
        model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                           aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
                           num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip,
                           no_eff=opt.no_eff, pe_type=opt.PE)
        state = torch.load(str(ckpt), map_location='cpu', mmap=True, weights_only=False)
        require((state['ep'], state['total_it']) == (9, 3010), 'Original E9 epoch and iteration')
        model.load_state_dict(state['encoder'], strict=True)
        del state
        require(model_hash(model.state_dict()) == info['proposed_contract']['parent_model_state_sha256'], 'E9 encoder state SHA')
        model.eval().requires_grad_(False).to(device)
        require(torch.cuda.max_memory_allocated(device) <= limits['gpu_allocated_cap_bytes']
                and torch.cuda.max_memory_reserved(device) <= limits['gpu_reserved_cap_bytes'], 'Model-load CUDA caps')
        sampler = FlowMatching(opt)
        require(sampler.use_rk4 and sampler.sample_steps == 50 and sampler.prefix_condition, 'Original RK4/50 and prefix')
        hook = model.register_forward_pre_hook(field_check)
        randn, randn_like = torch.randn, torch.randn_like
        with torch.no_grad():
            for arm in ARMS:
                started = time.monotonic()
                torch.cuda.reset_peak_memory_stats(device)
                pieces, noises = [], []
                previous = None
                for window in range(4):
                    seed = 1234 + window
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.default_generator.manual_seed(seed)
                    torch.cuda.manual_seed(seed)
                    context = torch.zeros((1, 34, 192), device=device)
                    mask = torch.zeros_like(context, dtype=torch.bool)
                    if window:
                        context[:, :20] = previous[:, 10:30]
                        mask[:, :20] = True
                    condition = dict(gt=context, outpainting_mask=mask)
                    to_gpu = lambda name: torch.from_numpy(features[name][window:window+1].copy()).to(device)
                    kwargs = dict(audio_emb=to_gpu('aud_feat'), length=torch.full((1,), 34, dtype=torch.long, device=device),
                                  person_id=torch.nn.functional.one_hot(to_gpu('id').long().reshape(-1), opt.speaker_dim).float(),
                                  add_cond={'pretrain_aud_feat': to_gpu('pretrain_aud_feat')}, y=condition, pe_type=opt.PE)
                    draws = []

                    def initial(*args, **kw):
                        draw = randn(*args, **kw)
                        changed = tail_order(draw, arm, window)
                        draws.append(('A', array_hash(draw), array_hash(changed)))
                        return changed

                    def known(*args, **kw):
                        draw = randn_like(*args, **kw)
                        sha = array_hash(draw)
                        draws.append(('B', sha, sha))
                        return draw

                    start_count = calls
                    with patch.object(torch, 'randn', initial), patch.object(torch, 'randn_like', known):
                        previous = sampler.sample_with_inpaint(model, (1, 34, 192), kwargs, condition, False, device)
                    require([item[0] for item in draws] == ['A', 'B'] and calls - start_count == 200, 'Exact draws and window calls')
                    require(previous.shape == (1, 34, 192) and previous.dtype == torch.float32
                            and torch.isfinite(previous).all().item(), 'Finite original output shape and dtype')
                    require(not window or torch.equal(previous[:, :20], context[:, :20]), 'Exact own-history bridge')
                    if receipts:
                        reference = receipts[0]['draws'][window]
                        require(draws[0][1] == reference[0][1] and draws[1] == reference[1], 'Original draws differ across arms')
                        require((draws[0][2] == reference[0][2]) == bool(window), 'Only first A may change')
                    noises.append(draws)
                    pieces.append(previous[0, 20 if window else 0:30].cpu().numpy().copy())
                committed = np.concatenate(pieces)
                path = OUT / f'{arm}.npy'
                with path.open('xb') as stream:
                    np.save(stream, committed, allow_pickle=False)
                row = dict(arm=arm, case=CASE, fields=800, label_reads=0, draws=noises,
                           conditions_sha256=condition_sha, committed_sha256=array_hash(committed),
                           file_sha256=file_hash(path), seconds=time.monotonic() - started,
                           peak_allocated=torch.cuda.max_memory_allocated(device), peak_reserved=torch.cuda.max_memory_reserved(device))
                save(OUT / f'{arm}.json', row)
                receipts.append(row)
    finally:
        if hook:
            hook.remove()
        model = previous = kwargs = condition = context = mask = None
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(1.0, device)
        random.setstate(pickle.loads(py))
        np.random.set_state(pickle.loads(numpy))
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu, device)
        set_flags(torch, before_flags)
        restored = rng()
        rng_ok = restored[:2] == (py, numpy) and torch.equal(restored[2], cpu) and torch.equal(restored[3], gpu)
        save(OUT / 'worker_exit.json', dict(fields=calls, rng_restored=rng_ok, flags_restored=flags(torch) == before_flags,
                    allocated=torch.cuda.memory_allocated(device), reserved=torch.cuda.memory_reserved(device), label_reads=0))
    require(calls == 2400 and rng_ok and flags(torch) == before_flags, 'Exact calls and worker-local restoration')
    save(OUT / 'generation_complete.json', dict(fields=calls, receipts=receipts, label_reads=0))


def barrier(record, folder, np):
    require(record['fields'] == 2400 and record['label_reads'] == 0, 'Generation count and label barrier')
    receipts = record['receipts']
    require(tuple(row['arm'] for row in receipts) == ARMS, 'Exact three branches before any scoring')
    predictions = {}
    for row in receipts:
        arm = row['arm']
        path = folder / f'{arm}.npy'
        require(row['fields'] == 800 and row['label_reads'] == 0 and row['case'] == CASE
                and file_hash(path) == row['file_sha256'], 'Bound capture receipt')
        value = np.load(path, allow_pickle=False)
        require(value.shape == (60, 192) and value.dtype == np.float32 and np.isfinite(value).all()
                and array_hash(value) == row['committed_sha256'], 'Bound capture array')
        predictions[arm] = value
    return predictions


def score(info):
    import numpy as np
    inputs = info['source_inputs']
    record = json.loads((OUT / 'generation_complete.json').read_text('utf8'))
    predictions = barrier(record, OUT, np)
    source = json.loads(read_bound(info['proposed_contract']['source_binding']).read_text('utf8'))
    registry = json.loads(read_bound(inputs['source_registry']).read_text('utf8'))
    row = next(row for row in registry['sources'] if row['source_key'] == C.case_by_id(CASE)['source_key'])
    require(row['source'] == source and row['cache_id'] == C.VAL_CACHE_ID, 'Bound scorer source and cache')
    read_bound(inputs['metric_producer'])
    from utils import c010_arm_screen_metrics as metrics

    with np.load(read_bound(inputs['loss_labels']), allow_pickle=False) as package:
        target, stats = C._target({key: package[key] for key in package.files}, CASE)
    deps = metrics._dependencies()
    torch = deps['torch']
    normalized = dict(mean_axis_angle=stats['aa_mean'], std_axis_angle=stats['aa_std'],
                      face_mean=stats['face_mean'], face_std=stats['face_std'])
    gesture_groups, face_groups = deps['groups'](deps['names'])
    packets, d3, physical = {}, {}, {}
    for receipt in record['receipts']:
        arm = receipt['arm']
        packets[arm] = metrics.produce(predictions[arm], target, stats, source,
                                      conditions_sha256=receipt['conditions_sha256'], noise_sha256=C.digest(receipt['draws']))
    for name, value in {**predictions, 'target': target}.items():
        motion = torch.from_numpy(value[:30].astype(np.float64, copy=True)[None])
        rotation, face = deps['physical'](motion, **normalized)
        physical[name] = rotation, face
        angular, linear = deps['temporal'](rotation, face, metrics.DT)
        require(angular[-1].shape[1] == linear[-1].shape[1] == 27, 'Exact first-local derivative support')
        d3[name] = angular[-1], linear[-1]
    def energy(a, f):
        return {**{f'gesture/{key}': float(a[:, :, ids].square().sum(-1).mean()) for key, ids in gesture_groups.items()},
                **{f'face/{key}': float(f[:, :, ids].square().mean()) for key, ids in face_groups.items()}}

    paired = {}
    baseline = packets['baseline']
    for arm in ARMS[1:]:
        packet = packets[arm]
        require(packet['target_sha256'] == baseline['target_sha256'], 'Identical scoring target and metadata')
        deltas = {f'{family}/{key}': value - baseline[family][key]
                  for family in ('native173', 'segment_errors', 'world_hand_errors') for key, value in packet[family].items()}
        require(len(deltas) == 289, 'Original 289 cost rows per pair')
        p, b = predictions[arm], predictions['baseline']
        rotation, face = physical[arm]
        base_rotation, base_face = physical['baseline']
        rotation_error = deps['rotation_log'](base_rotation.transpose(-1, -2) @ rotation).square().sum(-1)
        face_error = (face - base_face).square()
        paired[arm] = dict(cost_deltas=deltas, improved=sum(v < 0 for v in deltas.values()),
                           regressed=sum(v > 0 for v in deltas.values()), equal=sum(v == 0 for v in deltas.values()),
                           first_normalized_mse={key: float(np.mean((p[:30, dim] - b[:30, dim])**2, dtype=np.float64))
                                                 for key, dim in CHANNELS.items()},
                           later_normalized_mse={key: float(np.mean((p[30:, dim] - b[30:, dim])**2, dtype=np.float64))
                                                 for key, dim in CHANNELS.items()},
                           first_physical_mse={**{f'gesture/{key}': float(rotation_error[:, :, ids].mean())
                                                  for key, ids in gesture_groups.items()},
                                               **{f'face/{key}': float(face_error[:, :, ids].mean())
                                                  for key, ids in face_groups.items()}},
                           first_paired_d3=energy(*(a - r for a, r in zip(d3[arm], d3['baseline']))))
    save(OUT / 'metrics.json', dict(packets=packets, paired=paired, first_raw_d3={key: energy(*val) for key, val in d3.items()},
                                   label_pack_loads=1, historical_capture_reads=0, cuda_initialized=torch.cuda.is_initialized(),
                                   naturalness='UNKNOWN', coordination='UNKNOWN'))


def launch(stage, timeout, limits):
    import psutil
    gate = OUT / f'{stage}.start'
    observed = {}
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8', NUMBA_CACHE_DIR=str(OUT / 'numba'),
               OMP_NUM_THREADS='4' if stage == 'generate' else '1')
    if stage == 'score':
        env['CUDA_VISIBLE_DEVICES'] = '-1'
    job = WindowsJob('Local\\C010ES_' + secrets.token_hex(24))
    started = time.monotonic()
    try:
        with (OUT / f'{stage}.log').open('xb') as log:
            child = subprocess.Popen([sys.executable, '-B', '-m', 'assets.c010_e9_tail_order_local', stage], cwd=ROOT,
                                     stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                job.attach(child)
                gate.touch(exist_ok=False)
                while child.poll() is None:
                    for pid in job.members() - observed.keys():
                        try:
                            observed[pid] = Identity.observe(pid)
                        except OSError:
                            require(pid not in job.members(), 'Owned identity unavailable')
                    for identity in observed.values():
                        try:
                            if identity.alive():
                                require(psutil.Process(identity.pid).memory_info().rss <= limits['rss_cap_bytes'], 'Owned RSS cap')
                        except psutil.NoSuchProcess:
                            pass
                    require(time.monotonic() - started < timeout, f'{stage} timeout')
                    require(sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) <= limits['output_cap_bytes'], 'Output cap')
                    time.sleep(.25)
                require(child.returncode == 0, f'{stage} native exit {child.returncode}')
            finally:
                if job.members():
                    job.terminate()
                if child.poll() is None:
                    child.kill()
                child.wait(timeout=10)
                save(OUT / f'{stage}_lifecycle.json', dict(exit_code=child.returncode, seconds=time.monotonic()-started,
                     identities=[vars(identity) for identity in observed.values()], kernel_members=sorted(job.members()),
                     observed_identities_gone=not any(identity.alive() for identity in observed.values())))
        require(not job.members() and not any(identity.alive() for identity in observed.values()), 'Owned process exit')
    finally:
        job.close()


def owner(info):
    import psutil
    limits = info['proposed_contract']['limits']
    require(socket.gethostname().upper() == 'DESKTOP-UKAG9BA' and Path.cwd().resolve() == ROOT, 'Local host and workspace required')
    host_resources(limits, psutil)
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                  text=True, timeout=8, creationflags=subprocess.CREATE_NO_WINDOW)
    require(int(gpu.strip()) >= limits['free_gpu_floor_MiB'], 'Live CUDA free MiB below contract floor')
    OUT.mkdir(exist_ok=False)
    start = time.monotonic()
    save(OUT / 'claim.json', dict(case=CASE, admission_sha256=ADMISSION_SHA, runner_sha256=file_hash(__file__),
                                  owner=vars(Identity.observe(os.getpid())), limits=limits, free_gpu_MiB=int(gpu.strip())))
    try:
        launch('generate', limits['worker_seconds'], limits)
        left = limits['owner_seconds'] - (time.monotonic() - start)
        require(left > 0, 'Owner time exhausted before scoring')
        launch('score', min(limits['cpu_score_seconds'], left), limits)
    except BaseException as exc:
        save(OUT / 'STOP.json', dict(reason=str(exc), seconds=time.monotonic()-start, retry=False))
        raise
    save(OUT / 'completion.json', dict(status='COMPLETE_PROSPECTIVE_PAIR', seconds=time.monotonic()-start,
                                      metrics_sha256=file_hash(OUT / 'metrics.json'), model_calls=2400, updates=0,
                                      transfers=0, retry=False))


def fixture(info):
    from tempfile import TemporaryDirectory
    import numpy as np
    import torch
    features, sha = conditions(info, np)
    source_check(info)
    draw = torch.arange(34 * 192, dtype=torch.float32).reshape(1, 34, 192)
    for arm, channels in CHANNELS.items():
        actual = tail_order(draw, arm, 0)
        changed = actual != draw
        expected = torch.zeros_like(changed)
        expected[:, 30:34, channels] = True
        require(torch.equal(changed, expected), 'Only intended first-window modality changes')
        require(torch.equal(tail_order(actual, arm, 0), draw), 'Exact reversed temporal permutation')
        require(tail_order(draw, arm, 1) is draw, 'Later draw unchanged')
    require(tail_order(draw, 'baseline', 0) is draw, 'Baseline draw unchanged')
    try:
        barrier(dict(fields=2400, label_reads=0, receipts=[]), ROOT, np)
    except ValueError as exc:
        require('Exact three branches' in str(exc), 'Incomplete barrier failure reason')
    else:
        raise ValueError('Incomplete barrier was accepted')
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        value = np.zeros((60, 192), dtype=np.float32)
        rows = []
        for arm in ARMS:
            path = folder / f'{arm}.npy'
            np.save(path, value, allow_pickle=False)
            rows.append(dict(arm=arm, case=CASE, fields=800, label_reads=0, file_sha256=file_hash(path),
                             committed_sha256=array_hash(value)))
        require(tuple(barrier(dict(fields=2400, label_reads=0, receipts=rows), folder, np)) == ARMS,
                'Complete synthetic three-branch barrier')
    print(json.dumps(dict(conditions=sha, indices=features['indices'].tolist(), fixture='PASS', model_calls=0, label_reads=0)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fixture', 'owner', 'generate', 'score'))
    stage = parser.parse_args().stage
    if stage in ('generate', 'score'):
        gate = OUT / f'{stage}.start'
        end = time.monotonic() + 12
        while not gate.is_file():
            require(time.monotonic() < end, 'Owner gate timed out')
            time.sleep(.05)
        claim = json.loads((OUT / 'claim.json').read_text('utf8'))
        require(Identity(**claim['owner']).alive() and claim['runner_sha256'] == file_hash(__file__), 'Live bound owner required')
    dict(fixture=fixture, owner=owner, generate=generate, score=score)[stage](admission())
