"""Prospective E9 tail-order contrast on condition 03000 with the same noise draws."""
import argparse
import gc
import json
import os
from pathlib import Path
import pickle
import random
import secrets
import socket
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

from assets import c010_e9_tail_order_local as pair
from assets import c010_e9_tail_order_support as support
from assets.c010_e9_tail_order_local import (
    ADMISSION_SHA, ROOT, admission, array_hash, file_hash, flags, host_resources,
    read_bound, require, save, set_flags, source_check, tail_order,
)
from assets.c010_e9_tail_order_local_v2 import entry_requirement, PROFILE_SHA, WARMUP_MARGIN
from utils import c010_auxiliary_bundle_prepare_v1 as C
from utils.c010_es_owned_process import Identity, WindowsJob

OUT = ROOT / 'logs/c010_fm_e9_tail_order_condition_transfer_LOCAL_20261112_v1'
SOURCE_STATE_SHA = '9d070a37ace6ac7b39df03b9fda8f0c5754dae595bf176a32b07aca8eadf1547'
CASE = 'val_chain_03000_seed_1234'
ARMS = ('baseline', 'reverse_tail_pose')
EXPECTED_FIELDS = 1600
SOURCE = dict(path=str(ROOT/'logs/c010_val_fk_source_metadata_CPU_20261102/source_03000_v1.json'),
              bytes=30643, sha256='ef0155852b0995b61656e8886a449e9dabad2427877c7d1f915a960846c51307')


def read_predecessor():
    state = support.OUT/'final_state.json'
    require(file_hash(state) == SOURCE_STATE_SHA, 'Bound v834 transfer rationale')
    prior = json.loads(state.read_text('utf8'))
    require(file_hash(ROOT/'paper-workbench/C010_CURRENT.md') == prior['current_sha256'], 'Live v834 execution entry')
    return prior


def conditions(info, np):
    with np.load(read_bound(info['source_inputs']['generation_features']), allow_pickle=False) as pack:
        features = C.select_conditions({name: pack[name] for name in pack.files}, CASE)
    sha = C.digest({key: array_hash(value) for key, value in sorted(features.items())})
    frozen = info['verified_conditions'][CASE]
    require(sha == frozen['conditions_sha256'] and features['indices'].tolist() == frozen['indices'], 'Bound 03000 conditions')
    return features, sha


def score(info):
    import numpy as np
    from utils import c010_arm_screen_metrics as metric

    prior = read_predecessor()
    require(file_hash(support.SOURCE/'final_state.json') == prior['source_state']['sha256'], 'v833 noise metadata binding')
    old = json.loads((support.SOURCE/'final_state.json').read_text('utf8'))
    previous = json.loads(read_bound(old['new_capture_barrier']).read_text('utf8'))
    record = json.loads((OUT/'generation_complete.json').read_text('utf8'))
    lifecycle = json.loads((OUT/'generate_lifecycle.json').read_text('utf8'))
    require(lifecycle['exit_code'] == 0 and lifecycle['observed_identities_gone'] and lifecycle['kernel_members'] == [],
            'Generation worker exits before CPU score')
    rows = record['receipts']
    require(record['fields'] == EXPECTED_FIELDS and record['label_reads'] == 0
            and tuple(row['arm'] for row in rows) == ARMS, 'Exact two new arms before scoring')
    condition_sha = info['verified_conditions'][CASE]['conditions_sha256']
    predictions = {}
    for row, old_row in zip(rows, previous['receipts'][:2]):
        arm = row['arm']
        require(row['case'] == CASE and row['fields'] == 800 and row['label_reads'] == 0 and row['conditions_sha256'] == condition_sha
                and arm == old_row['arm'] and row['draws'] == old_row['draws'], 'Paired 03000 conditions and exact 04000 noise identity')
        path = OUT/f'{arm}.npy'
        require(file_hash(path) == row['file_sha256'], 'Capture file SHA')
        value = np.load(path, allow_pickle=False)
        require(value.shape == (60, 192) and value.dtype == np.float32 and np.isfinite(value).all()
                and array_hash(value) == row['committed_sha256'], 'Capture array SHA and schema')
        predictions[arm] = value
    inputs = info['source_inputs']
    read_bound(inputs['metric_producer'])
    source = json.loads(read_bound(SOURCE).read_text('utf8'))
    registry = json.loads(read_bound(inputs['source_registry']).read_text('utf8'))
    row = next(row for row in registry['sources'] if row['source_key'] == C.case_by_id(CASE)['source_key'])
    require(row['source'] == source and row['cache_id'] == C.VAL_CACHE_ID, 'Bound 03000 scorer source')
    with np.load(read_bound(inputs['loss_labels']), allow_pickle=False) as label:
        target, stats = C._target({key: label[key] for key in label.files}, CASE)
    deps = metric._dependencies()
    torch = deps['torch']
    stats = {key: value.copy() for key, value in stats.items()}
    packets = {row['arm']: metric.produce(predictions[row['arm']], target, stats, source,
               conditions_sha256=condition_sha, noise_sha256=C.digest(row['draws'])) for row in rows}
    base, changed = (packets[arm] for arm in ARMS)
    require(base['target_sha256'] == changed['target_sha256'], 'Same scoring target')
    deltas = {f'{family}/{key}': val-base[family][key] for family in ('native173', 'segment_errors', 'world_hand_errors')
              for key, val in changed[family].items()}
    require(len(deltas) == 289, 'All original paired costs')
    normalized = dict(mean_axis_angle=stats['aa_mean'], std_axis_angle=stats['aa_std'],
                      face_mean=stats['face_mean'], face_std=stats['face_std'])
    groups, face = deps['groups'](deps['names'])
    ids = dict(right_arm=groups['right_arm'], mouth_jaw=face['mouth_jaw'])
    physical, d3 = {}, {}
    for name, motion in {**predictions, 'target': target}.items():
        physical[name] = deps['physical'](torch.from_numpy(motion[None, :30].astype(np.float64)), **normalized)
        angular, linear = deps['temporal'](*physical[name], metric.DT)
        d3[name] = dict(right_arm=angular[-1][:, :, ids['right_arm']], mouth_jaw=linear[-1][:, :, ids['mouth_jaw']])
    localization = {}
    for group in ids:
        b, p, t = (d3[name][group] for name in (*ARMS, 'target'))
        parts = support.by_endpoint(support.d3_components(b, p, t, group))
        family = 'gesture' if group == 'right_arm' else 'face'
        support.require_close(parts['gt_delta']['total_mean'], deltas[f'segment_errors/{family}_jerk/first_0:30/{group}'],
                              'Exact first-window GT jerk delta')
        quantity = 'gesture_pairwise_rms_radians' if group == 'right_arm' else 'face_temporal_std_coefficients'
        amplitude = {}
        for start in (0, 10, 20):
            matrices = [support.pair_energies(physical[name], group, start, ids[group], deps['rotation_log'])
                        for name in (ARMS[1], ARMS[0], 'target')]
            block = f'{start}:{start+10}'
            amplitude[block] = support.amplitude_delta(*matrices)
            support.require_close(amplitude[block]['absolute_cost_change'],
                                  deltas[f'native173/amplitude_absolute_error/block/{block}/{quantity}/{group}'], 'Amplitude cost delta')
        localization[group] = dict(d3=parts, amplitude=amplitude)
    right = localization['right_arm']
    parts = right['d3']['raw_delta']
    bands = {name: row['contribution_to_full_mean'] for name, row in parts['bins'].items()}
    last = right['amplitude']['20:30']
    criteria = dict(negative_total_right_arm_self_D3=parts['total_mean'] < 0,
                    early_3_to_9_largest_net_decrease=bands['3:10'] < 0 and min(bands, key=bands.get) == '3:10',
                    late_20_to_29_existing_over_amplitude_worsens=0 < last['baseline_minus_target'] < last['candidate_minus_target'])
    require(not torch.cuda.is_initialized(), 'Dedicated scorer leaves CUDA untouched')
    save(OUT/'metrics.json', dict(packets=packets, cost_deltas=deltas, localization=localization, criteria=criteria,
         improved=sum(v < 0 for v in deltas.values()), regressed=sum(v > 0 for v in deltas.values()),
         equal=sum(v == 0 for v in deltas.values()), conditions_sha256=condition_sha,
         cross_condition_draws_match=True, score_label_pack_loads=1, prior_capture_payload_reads=0,
         normalized_mse={f'{a}:{b}/{name}': float(np.mean((predictions[ARMS[1]][a:b, dim]-predictions[ARMS[0]][a:b, dim])**2, dtype=np.float64))
                         for a, b in ((0, 30), (30, 60)) for name, dim in (('pose', slice(0, 141)), ('face', slice(141, 192)))},
         naturalness='UNKNOWN', coordination='UNKNOWN'))


def fixture(info):
    import numpy as np
    import torch
    read_predecessor()
    features, sha = conditions(info, np)
    draw = torch.arange(34*192).reshape(1, 34, 192)
    changed = tail_order(draw, ARMS[1], 0)
    require(torch.equal(changed[:, :30], draw[:, :30]) and torch.equal(changed[:, :, 141:], draw[:, :, 141:])
            and torch.equal(changed[:, 30:, :141], draw[:, 30:, :141].flip(1))
            and tail_order(draw, ARMS[1], 1) is draw, 'Exact prospective tail-only control')
    read_bound(SOURCE)
    print(json.dumps(dict(fixture='PASS', indices=features['indices'].tolist(), conditions_sha256=sha, model_calls=0)))


def generate(info):
    import psutil
    limits = info['proposed_contract']['limits']
    process = psutil.Process()
    calls = 0
    worker_started = time.monotonic()

    def mark(stage, minimum=limits['free_host_floor_bytes']):
        available = psutil.virtual_memory().available
        rss = process.memory_info().rss
        with (OUT / 'resources.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(dict(stage=stage, seconds=time.monotonic()-worker_started, fields=calls,
                                         available=available, rss=rss, available_floor=minimum)) + '\n')
        require(available >= minimum, f'{stage}: RAM {available} < {minimum} bytes')
        require(rss <= limits['rss_cap_bytes'], f'{stage}: RSS {rss} exceeds cap')

    mark('entry', entry_requirement(info))
    import numpy as np
    import torch
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves

    host_resources(limits, psutil)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exact local CUDA device count')
    device = torch.device('cuda:0')
    require(torch.cuda.mem_get_info(device)[0] >= limits['free_gpu_floor_MiB'] * (1 << 20), 'CUDA free bytes below contract floor')
    mark('framework_cuda_ready')
    features, condition_sha = conditions(info, np)
    model_hash = source_check(info, torch)
    inputs = info['source_inputs']
    ckpt = read_bound(inputs['parent'])
    config = json.loads(read_bound(inputs['original_config']).read_text('utf8'))
    mark('bound_inputs')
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
    def field_check(module, args):
        nonlocal calls
        calls += 1
        require(calls <= EXPECTED_FIELDS, 'Field calls exceed frozen ceiling')
        if calls == 1 or calls % 25 == 0:
            mark('field_pre_hook')
            require(torch.cuda.max_memory_allocated(device) <= limits['gpu_allocated_cap_bytes'], 'CUDA allocated cap')
            require(torch.cuda.max_memory_reserved(device) <= limits['gpu_reserved_cap_bytes'], 'CUDA reserved cap')

    model = hook = None
    receipts = []
    failure = None
    try:
        set_flags(torch, (4, True, False, False, True, False, False))
        torch.cuda.set_per_process_memory_fraction(limits['gpu_reserved_cap_bytes'] / torch.cuda.get_device_properties(device).total_memory, device)
        model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                           aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
                           num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip,
                           no_eff=opt.no_eff, pe_type=opt.PE)
        mark('cpu_model_init')
        state = torch.load(str(ckpt), map_location='cpu', mmap=True, weights_only=False)
        require((state['ep'], state['total_it']) == (9, 3010), 'Original E9 epoch and iteration')
        model.load_state_dict(state['encoder'], strict=True)
        mark('strict_copy_mapping_live')
        del state
        require(model_hash(model.state_dict()) == info['proposed_contract']['parent_model_state_sha256'], 'E9 encoder state SHA')
        model.eval().requires_grad_(False).to(device)
        require(torch.cuda.max_memory_allocated(device) <= limits['gpu_allocated_cap_bytes']
                and torch.cuda.max_memory_reserved(device) <= limits['gpu_reserved_cap_bytes'], 'Model-load CUDA caps')
        mark('encoder_cuda_resident')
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
    except Exception as exc:
        failure = f'{type(exc).__name__}: {exc}'
        traceback.print_exc()
        traceback.clear_frames(exc.__traceback__)
    finally:
        if hook:
            hook.remove()
        model = state = previous = kwargs = condition = context = mask = None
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
                    allocated=torch.cuda.memory_allocated(device), reserved=torch.cuda.memory_reserved(device), label_reads=0,
                    failure=failure))
    require(failure is None, failure)
    require(calls == EXPECTED_FIELDS and rng_ok and flags(torch) == before_flags, 'Exact calls and worker-local restoration')
    save(OUT / 'generation_complete.json', dict(fields=calls, receipts=receipts, label_reads=0))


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
            child = subprocess.Popen([sys.executable, '-B', '-m', 'assets.c010_e9_tail_order_transfer', stage], cwd=ROOT,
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
    minimum = entry_requirement(info)
    available = psutil.virtual_memory().available
    require(available >= minimum, f'Available RAM at owner entry {available} < measured headroom floor {minimum}')
    read_predecessor()
    OUT.mkdir(exist_ok=False)
    start = time.monotonic()
    save(OUT / 'claim.json', dict(case=CASE, admission_sha256=ADMISSION_SHA, runner_sha256=file_hash(__file__),
                                  owner=vars(Identity.observe(os.getpid())), limits=limits, free_gpu_MiB=int(gpu.strip()),
                                  available_ram_bytes=available, entry_floor_bytes=minimum, v832_profile_sha256=PROFILE_SHA,
                                  warmup_margin_bytes=WARMUP_MARGIN, predecessor_sha256=SOURCE_STATE_SHA,
                                  arms=ARMS, expected_fields=EXPECTED_FIELDS, steps=50, windows_per_arm=4,
                                  criterion=['negative_total_right_arm_self_D3', 'early_3_to_9_largest_net_decrease',
                                             'late_20_to_29_existing_over_amplitude_worsens'],
                                  scoring_rows=289, native_packets=2, old_budget_reused=False, retry=False))
    try:
        launch('generate', limits['worker_seconds'], limits)
        left = limits['owner_seconds'] - (time.monotonic() - start)
        require(left > 0, 'Owner time exhausted before scoring')
        launch('score', min(limits['cpu_score_seconds'], left), limits)
    except BaseException as exc:
        save(OUT / 'STOP.json', dict(reason=str(exc), seconds=time.monotonic()-start, retry=False))
        raise
    save(OUT / 'completion.json', dict(status='COMPLETE_PROSPECTIVE_PAIR', seconds=time.monotonic()-start,
                                      metrics_sha256=file_hash(OUT / 'metrics.json'), model_calls=EXPECTED_FIELDS, updates=0,
                                      transfers=0, retry=False))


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
