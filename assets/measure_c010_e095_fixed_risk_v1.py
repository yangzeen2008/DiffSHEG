"""One bounded zero-update fixed-risk measurement; no sampler or optimizer.

All neural/loss source is loaded from the E095 archive. Only the pure original
loss method closure is compiled: no trainer constructor, forward lifecycle,
backward/update/optimizer method or runner is imported. Historical missing-input
byte identity remains uncertified; this is a current-cache-bound fixed retest.
"""
from pathlib import Path
import argparse
import ast
import hashlib
import importlib.machinery
import json
import os
import subprocess
import sys
import time
import types
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
OUT = ROOT/'logs/c010_e095_fixed_risk_20261025/attempt4'
RECOVERY = ROOT/'logs/c010_e095_input_recovery_20261024'
DESIGN = ROOT/'logs/c010_objective_discrimination_design_20261024/selected_verification_v1.json'
PYTHON = ROOT/'.venv/Scripts/python.exe'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text('utf8'))


def save(name, obj):
    with (OUT/name).open('x', encoding='utf8') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)


def bind(path):
    path = Path(path)
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=h.hexdigest())


def check(binding):
    actual = bind(binding['path'])
    require(all(actual[k] == binding[k] for k in ('bytes', 'sha256')), 'Bound input changed: '+binding['path'])


def prepare():
    require(not OUT.exists(), 'One exclusive fixed-risk measurement directory')
    OUT.mkdir()
    design, old_p, old_r = read(DESIGN), read(OLD/'protocol.json'), read(OLD/'report.json')
    recovery = read(RECOVERY/'current_handoff_and_result_v1.json')
    require(design['noise_seeds'] == [241026, 241027] and design['model_field_calls_planned_max'] == 768, 'Frozen selection')
    models = [dict(name='e9', path=old_p['parent'], sha256=old_p['parent_sha256'], state_sha256=old_p['parent_model_sha256'])]
    models += [dict(name=name, path=r['path'], sha256=r['sha256'], state_sha256=r['model_sha256']) for name, r in old_r['endpoints'].items()]
    # Full checkpoint digests are verified inside the single measured worker;
    # owner preparation does not read or restore any optimizer state.
    for row in models:
        row['bytes'] = Path(row['path']).stat().st_size
    paths = [DESIGN, OLD/'protocol.json', OLD/'report.json', OLD/'config.json', OLD/'source_snapshot.zip', OLD/'summary.json',
             RECOVERY/'current_handoff_and_result_v1.json', RECOVERY/'generation_features_v1.npz', RECOVERY/'loss_labels_v1.npz',
             ROOT/'logs/e580_matched_pilot_bank_and_driver_20261020/training_bank_v1.npz',
             ROOT/'logs/c010_arm_residual_bounded_screen_20261024/screen_protocol_v1.json', Path(__file__)]
    require(recovery['status'] == 'PASS_OPENED_E095_DEV100_INPUT_RECOVERY', 'Recovered real dev100')
    code = {}
    with zipfile.ZipFile(OLD/'source_snapshot.zip') as archive:
        for name in archive.namelist():
            if name.startswith(('utils/', 'models/')) or name in ('datasets/rotation_converter.py', 'datasets/beat_bvh_layout.py'):
                require('..' not in Path(name).parts and not Path(name).is_absolute(), 'Archive path boundary')
                data = archive.read(name)
                require(hashlib.sha256(data).hexdigest() == old_p['source_hashes'][name], 'Archived source mismatch: '+name)
                target = OUT/'archived_sources'/name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(data)
                code[name] = hashlib.sha256(data).hexdigest()
        trainer = archive.read('trainers/ddpm_beat_trainer.py')
        require(hashlib.sha256(trainer).hexdigest() == old_p['source_hashes']['trainers/ddpm_beat_trainer.py'], 'Archived trainer source')
        (OUT/'archived_loss_source.py').write_bytes(trainer)
    protocol = dict(schema='c010_e095_fixed_risk_runtime_v1', status='FROZEN_BEFORE_MODEL_READOUT',
        models=models, input_bindings=[bind(p) for p in paths], archived_source_sha256=code,
        model_calls_max=768, batch_max=16, flow_times=design['flow_times'], seeds=design['noise_seeds'],
        prefix_strata=['no_prefix', 'GT20_std002'], prefix_weights=[.2, .8],
        train_indices=[i for r in read(ROOT/'logs/c010_arm_residual_bounded_screen_20261024/screen_protocol_v1.json')['data']['train'] for i in r['window_indices']],
        development_indices=design['fixed_opened_development_indices'],
        evaluation_mode=True, dropout_disabled=True, classifier_free=False,
        original_training_expectation_claimed=False, current_cache_retest_historical_missing_fields_uncertified=True,
        scalar_batch_vs_sample_absolute_tolerance=1e-4, scalar_batch_vs_sample_relative_tolerance=2e-5,
        risk_direction_relative_resolution=1e-4, risk_direction_absolute_resolution=1e-5,
        direction_policy='Per-source differences; strict decline must exceed resolution in every source, otherwise mixed/inconclusive. No significance/convergence claim.',
        owner_seconds=900, worker_seconds=840, host_RSS_cap_bytes=4 << 30,
        CUDA_allocated_cap_bytes=3 << 30, CUDA_reserved_cap_bytes=4 << 30,
        minimum_GPU_free_bytes=6 << 30, minimum_host_available_bytes=8 << 30,
        optimizer_updates=0, backward_calls=0, new_RK4_calls=0, new_quality_scores=0,
        loss_evaluation_only=True, automatic_retries=0, queued_actions=[])
    protocol.update(earlier_stopped_attempt_actual_model_calls=1, total_cap_including_earlier_stopped_attempt=769,
                    budget_correction='Original complete-run768 unchanged; one unpersisted earlier forward stopped at missing face_std, accounted separately before repaired run')
    save('protocol_v1.json', protocol)
    return protocol


def install_archived_packages():
    for name in ('utils', 'models', 'datasets'):
        require(name not in sys.modules, 'Fresh worker namespace required: '+name)
        package = types.ModuleType(name)
        package.__path__ = [str(OUT/'archived_sources'/name)]
        package.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
        sys.modules[name] = package


def loss_class():
    import math
    import numpy as np
    import torch
    from collections import OrderedDict
    import datasets.rotation_converter as rot_cvt
    import utils.prefix_conditioning as prefix
    import utils.temporal_training as temporal
    import utils.training_safety as safety
    source = (OUT/'archived_loss_source.py').read_text('utf8')
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'DDPMTrainer_beat')
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    selected = {'backward_G'}  # Historical name: computes losses only, no backward.
    while True:
        more = {n.func.attr for name in selected for n in ast.walk(methods[name]) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                and n.func.value.id == 'self' and n.func.attr in methods}
        if more <= selected:
            break
        selected |= more
    require(not selected & {'__init__', 'forward', 'update', 'train', 'load', 'save', 'step', 'zero_grad', 'clip_norm'}, 'Pure loss closure only')
    body = [methods[name] for name in sorted(selected)]
    for node in body:
        require(not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ('backward', 'step') for n in ast.walk(node)), 'No backward/step in loss closure')
    unit = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name='ArchivedLossOnly', bases=[], keywords=[], body=body, decorator_list=[])], type_ignores=[]))
    namespace = dict(np=np, torch=torch, F=torch.nn.functional, math=math, rot_cvt=rot_cvt, OrderedDict=OrderedDict)
    for module in (prefix, temporal, safety):
        namespace.update({name: getattr(module, name) for name in dir(module) if not name.startswith('__')})
    exec(compile(unit, 'archived_e095_loss_only', 'exec'), namespace)
    return namespace['ArchivedLossOnly'], sorted(selected)


def fixed_fm_function():
    import torch
    from utils.prefix_conditioning import normalize_prefix_condition
    # Keep the original training_losses body intact. Replace only its namespace
    # RNG provider with explicit fixed draws; neural modules use their own torch.
    source = (OUT/'archived_sources/models/flow_matching.py').read_text('utf8')
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'FlowMatching')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'training_losses')
    class ExplicitDraws:
        def __getattr__(self, name):
            return getattr(torch, name)
        def randn_like(self, value):
            self.noise_draws += 1
            require(value.shape == self.noise.shape, 'Explicit FM noise shape')
            return self.noise.to(value)
        def rand(self, size, *, device):
            self.time_draws += 1
            return torch.full((size,), self.tau, device=device, dtype=torch.float32)
    draws = ExplicitDraws()
    namespace = dict(torch=draws, F=torch.nn.functional, normalize_prefix_condition=normalize_prefix_condition)
    unit = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    exec(compile(unit, 'archived_e095_fixed_draw_fm', 'exec'), namespace)
    return namespace['training_losses'], draws


def model_hash(model):
    # Compile the exact archived serializer, including its scalar-key encoding.
    # A similar tensor digest is not interchangeable with this historical ID.
    import torch
    with zipfile.ZipFile(OLD/'source_snapshot.zip') as archive:
        data = archive.read('assets/run_v5_late_lr_pair.py')
    require(hashlib.sha256(data).hexdigest() == read(OLD/'protocol.json')['source_hashes']['assets/run_v5_late_lr_pair.py'],
            'Archived state serializer source binding')
    tree = ast.parse(data.decode('utf8'))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'nested_hash')
    namespace = dict(torch=torch, hashlib=hashlib)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), 'archived_exact_state_hash', 'exec'), namespace)
    return namespace['nested_hash'](model.state_dict())


def worker():
    import gc
    import math
    import numpy as np
    import psutil
    import torch
    began = time.monotonic()
    p = read(OUT/'protocol_v1.json')
    for b in p['input_bindings']:
        check(b)
    token = read(OUT/'owner_token_v1.json')
    # Windows .venv launcher may be the immediate parent of the real worker.
    require(token['pid'] in [a.pid for a in psutil.Process().parents()]
            and psutil.Process(token['pid']).create_time() == token['create_time']
            and os.environ.get('C010_FIXED_RISK_NONCE') == token['nonce'], 'Original worker owner ancestry/token')
    require(psutil.virtual_memory().available >= p['minimum_host_available_bytes'], 'Host memory reserve')
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= p['minimum_GPU_free_bytes'], 'GPU free reserve')
    install_archived_packages()
    from models.transformer import UniDiffuser
    Loss, method_names = loss_class()
    fm, draws = fixed_fm_function()
    from utils.prefix_conditioning import normalize_prefix_condition
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    calls, peak, batch_error = 0, 0, 0.
    def budget():
        nonlocal peak
        info = psutil.Process().memory_info()
        peak = max(peak, info.rss, getattr(info, 'peak_wset', 0))
        require(time.monotonic()-began < p['worker_seconds'] and not (OUT/'STOP').exists(), 'Worker deadline/stop')
        require(peak < p['host_RSS_cap_bytes'], 'Worker RSS cap')
        require(torch.cuda.max_memory_allocated() <= p['CUDA_allocated_cap_bytes'] and torch.cuda.max_memory_reserved() <= p['CUDA_reserved_cap_bytes'], 'CUDA allocator caps')
        require(calls <= p['model_calls_max'], 'Exact forward cap')
    cfg = read(OLD/'config.json')
    require(cfg['classifier_free'] is False and cfg['diversity_loss_weight'] == 0 and cfg['rot_6d'] is False, 'Original fixed-eval loss domain')
    with np.load(RECOVERY/'generation_features_v1.npz', allow_pickle=False) as z:
        dev_f = {k: z[k] for k in z.files}
    with np.load(RECOVERY/'loss_labels_v1.npz', allow_pickle=False) as z:
        dev_l = {k: z[k] for k in z.files}
    with np.load(ROOT/'logs/e580_matched_pilot_bank_and_driver_20261020/training_bank_v1.npz', allow_pickle=False) as z:
        positions = {int(v): i for i, v in enumerate(z['indices'])}
        take = [positions[i] for i in p['train_indices']]
        tr = {k: z[k][take].copy() for k in ('motion', 'aud_feat', 'pretrain_aud_feat', 'id', 'sem')}
        for key in ('aa_mean', 'face_mean', 'face_std'):
            require(np.array_equal(z[key], dev_l[key]), 'Train/dev normalization')
        require(np.array_equal(np.maximum(z['aa_std'], .01), dev_l['aa_std']), 'Effective axis-angle std floor')
    require(dev_f['indices'].tolist() == dev_l['indices'].tolist() == p['development_indices'], 'Fixed dev100 ordering')
    data = dict(train=dict(**tr, indices=p['train_indices']), development=dict(motion=dev_l['target'], sem=dev_l['sem'],
                aud_feat=dev_f['aud_feat'], pretrain_aud_feat=dev_f['pretrain_aud_feat'], id=dev_f['id'], indices=p['development_indices']))
    records, states = [], []
    for m in p['models']:
        budget(); check(m)
        opt = types.SimpleNamespace(**cfg)
        opt.device = torch.device('cuda:0')
        # Administrative paths are not used; no trainer or FlowMatching ctor.
        torch.manual_seed(241025)
        model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
            num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
        state = torch.load(m['path'], map_location='cpu', mmap=True, weights_only=False)
        model.load_state_dict(state['encoder'], strict=True)
        del state
        model.requires_grad_(False); model.eval(); model.to(opt.device)
        before = model_hash(model)
        require(before == m['state_sha256'], 'Exact archived parent model state')
        def count(module, args):
            nonlocal calls
            budget(); calls += 1
            with (OUT/'observed_model_calls.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(dict(call=calls, model=m['name']))+'\n')
        hook = model.register_forward_pre_hook(count)
        try:
            for split, bank in data.items():
                n = len(bank['indices'])
                for stratum, stratum_name in enumerate(p['prefix_strata']):
                    for seed in p['seeds']:
                        noises, contexts = [], []
                        for idx in bank['indices']:
                            g = torch.Generator().manual_seed(seed+int(idx)*101+(10000000 if split == 'development' else 0))
                            noises.append(torch.randn(34, 192, generator=g))
                            contexts.append(torch.randn(34, 192, generator=g)*.02)
                        noise, context = torch.stack(noises), torch.stack(contexts)
                        for ti, tau in enumerate(p['flow_times']):
                            for start in range(0, n, 16):
                                stop = min(start+16, n); length = stop-start
                                budget()
                                x = torch.from_numpy(bank['motion'][start:stop]).to(opt.device)
                                gt = torch.zeros_like(x); mask = torch.zeros_like(x, dtype=torch.bool)
                                if stratum:
                                    gt[:, :20] = x[:, :20]+context[start:stop, :20].to(opt.device)
                                    mask[:, :20] = True
                                condition = normalize_prefix_condition(x, dict(gt=gt, outpainting_mask=mask))
                                features = dict(audio_emb=torch.from_numpy(bank['aud_feat'][start:stop]).to(opt.device),
                                    person_id=torch.nn.functional.one_hot(torch.from_numpy(bank['id'][start:stop]).to(opt.device).long().reshape(-1), num_classes=30).float(),
                                    length=torch.full((length,), 34, dtype=torch.long, device=opt.device), pe_type=opt.PE,
                                    add_cond={'pretrain_aud_feat': torch.from_numpy(bank['pretrain_aud_feat'][start:stop]).to(opt.device)}, y=condition)
                                draws.noise, draws.tau, draws.noise_draws, draws.time_draws = noise[start:stop].to(opt.device), tau, 0, 0
                                rng = torch.random.get_rng_state().clone(); cuda_rng = torch.cuda.get_rng_state().clone()
                                with torch.no_grad():
                                    output = fm(types.SimpleNamespace(prefix_condition=True), model, x, None, features)
                                require(draws.noise_draws == draws.time_draws == 1, 'Exactly explicit FM noise/time draws')
                                require(torch.equal(rng, torch.random.get_rng_state()) and torch.equal(cuda_rng, torch.cuda.get_rng_state()), 'Eval model consumed RNG')
                                require(all(torch.isfinite(v).all() for v in output.values()), 'Finite original FM outputs')
                                # No extra model call: original loss runs on CPU copies
                                # once per row to retain source-level components.
                                cpu = {k: v.detach().cpu() for k, v in output.items()}
                                cpu_condition = {k: v.detach().cpu() for k, v in condition.items()}
                                def losses(selection):
                                    obj = Loss(); obj.opt=opt; obj.epoch=9
                                    obj.mse_criterion=torch.nn.MSELoss(reduction='none')
                                    obj.real_noise=cpu['target'][selection]; obj.fake_noise=cpu['pred'][selection]
                                    obj.real_x0=cpu['target_x0'][selection]; obj.fake_x0=cpu['pred_x0'][selection]
                                    obj.real_vel=cpu['target_vel'][selection]; obj.fake_vel=cpu['pred_vel'][selection]
                                    obj.real_acc=cpu['target_acc'][selection]; obj.fake_acc=cpu['pred_acc'][selection]
                                    obj.in_sem=torch.from_numpy(bank['sem'][start:stop])[selection]
                                    obj.src_mask=torch.ones(obj.real_x0.shape[:2])
                                    obj.fm_prefix_condition={k: v[selection] for k,v in cpu_condition.items()}
                                    obj.axis_angle_mean=torch.from_numpy(dev_l['aa_mean'])
                                    obj.axis_angle_std=torch.from_numpy(dev_l['aa_std'])
                                    obj.face_mean=dev_l['face_mean']
                                    obj.face_std=dev_l['face_std']
                                    return obj.backward_G()
                                all_losses = losses(slice(None))
                                row_losses = [losses(slice(i, i+1)) for i in range(length)]
                                for key, value in all_losses.items():
                                    averaged = sum(r[key] for r in row_losses)/length
                                    delta = abs(averaged-value); batch_error=max(batch_error,delta)
                                    require(delta <= p['scalar_batch_vs_sample_absolute_tolerance']+p['scalar_batch_vs_sample_relative_tolerance']*abs(value), 'Batch/sample original loss reduction mismatch: '+key)
                                for i, loss in enumerate(row_losses):
                                    require(all(math.isfinite(v) and v >= 0 for v in loss.values()), 'Finite original loss components')
                                    require(abs(sum(v for k,v in loss.items() if k!='final_loss')-loss['final_loss']) <= 1e-3+2e-5*loss['final_loss'], 'All loss components sum to original total')
                                    records.append(dict(model=m['name'], split=split, cache_index=int(bank['indices'][start+i]),
                                        source_axis=(start+i)//(4 if split=='train' else 20), stratum=stratum_name, seed=seed,
                                        flow_time=tau, losses=dict(loss)))
                                del output, cpu, x, features, condition
        finally:
            hook.remove()
        require(model_hash(model) == before and all(p.grad is None and not p.requires_grad for p in model.parameters()), 'Frozen parent state/gradients changed')
        states.append(dict(model=m['name'], before_sha256=before, after_sha256=before, frozen=True))
        save(m['name']+'_progress_v1.json', dict(completed=True, cumulative_model_calls=calls, cumulative_rows=len(records)))
        del model
        gc.collect(); torch.cuda.empty_cache()
    budget()
    require(calls == 768 and len(records) == 3*116*32, 'Complete frozen fixed-risk coverage')
    save('fixed_risk_rows_v1.json', dict(schema='c010_fixed_risk_rows_v1', records=records))
    save('worker_result_v1.json', dict(status='FIXED_RISK_MEASUREMENT_COMPLETE', actual_model_calls=calls, rows=len(records),
        loss_method_closure=method_names, exact_archived_loss_body=True, fixed_draws_only_override_random_provider=True,
        model_states=states, batch_vs_sample_max_abs_loss_difference=batch_error,
        CPU_host_peak_RSS_bytes=peak, CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(), CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        worker_seconds=time.monotonic()-began, original_training_dropout_disabled=True, optimizer_created=False,
        optimizer_state_restored=False, optimizer_updates=0, backward_calls=0, new_sampling_calls=0, new_quality_scores=0,
        historical_missing_input_bytes_certified=False))


def run():
    import psutil
    p = prepare()
    start = time.monotonic()
    nonce = os.urandom(24).hex()
    save('owner_token_v1.json', dict(pid=os.getpid(), create_time=psutil.Process().create_time(), nonce=nonce,
                                   monotonic_deadline=start+p['owner_seconds']))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', C010_FIXED_RISK_NONCE=nonce)
    with (OUT/'worker_stdout.txt').open('x', encoding='utf8') as stdout, (OUT/'worker_stderr.txt').open('x', encoding='utf8') as stderr:
        child = subprocess.Popen([str(PYTHON), '-B', '-X', 'utf8', str(Path(__file__).resolve()), '--worker'], cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
        reason = None; peak = 0
        while child.poll() is None:
            try:
                process = psutil.Process(child.pid)
                tree = [process]+process.children(recursive=True)
                rss = sum(x.memory_info().rss for x in tree if x.is_running()); peak=max(peak,rss)
                if time.monotonic()-start > p['owner_seconds'] or rss > p['host_RSS_cap_bytes'] or (OUT/'STOP').exists():
                    reason='OWNER_DEADLINE_RSS_OR_STOP'
                    for proc in reversed(tree):
                        try: proc.kill()
                        except psutil.Error: pass
                    break
            except psutil.NoSuchProcess:
                break
            time.sleep(.2)
        child.wait(timeout=20)
    closed = not psutil.pid_exists(child.pid)
    status = 'COMPLETE_ZERO_UPDATE_FIXED_RISK' if child.returncode == 0 and closed and reason is None else 'STOP_NO_AUTOMATIC_RETRY'
    save('owner_result_v1.json', dict(status=status, exit_code=child.returncode, stop_reason=reason,
        child_pid=child.pid, worker_exited=closed, owner_seconds=time.monotonic()-start, sampled_process_tree_RSS_peak_bytes=peak,
        new_training_updates=0, automatic_retry=False))
    print(json.dumps(read(OUT/'owner_result_v1.json')))
    return 0 if status == 'COMPLETE_ZERO_UPDATE_FIXED_RISK' else 1


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    args=parser.parse_args()
    if args.worker:
        worker()
    else:
        sys.exit(run())
