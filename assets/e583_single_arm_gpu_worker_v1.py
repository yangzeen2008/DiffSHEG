"""One future paired pilot; exact production model/FM/trainer/rollout, no legacy runner."""
from pathlib import Path
import gc, hashlib, json, os, random, sys, time, types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import e583_pipeline_contract_v1 as current
p = current.p


def main():
    p.c.framework_free(); folder = ROOT / p.RUN
    token = p.read(p.RUN + '/run_consumed_v1.json'); p.check(token['plan_binding'])
    plan = p.read(token['plan_binding']['path'])
    p.require(os.getppid() == token['parent_pid'] and os.environ.get('E583_PILOT_NONCE') == token['nonce']
        and sys.flags.isolated == sys.flags.no_site == 1, 'Original isolated GPU worker')
    for binding in plan['source_bindings'] + plan['variant_bindings'] + [plan['schedule_binding'], plan['environment_binding'], plan['platform_binding']]:
        p.check(binding)
    env = p.read(plan['environment_binding']['path'])
    p.require(all(os.environ.get(k) == v for k, v in env['expected_GPU'].items()), 'Original frozen GPU environment')
    allowbanks = {str((ROOT / plan['banks'][key]['path']).resolve()).casefold() for key in ('training', 'monitor_generation')}
    # Audit before NumPy/Torch/model imports. No raw data, old weights or scoring labels.
    def audit(event, args):
        p.require(event not in ('subprocess.Popen', 'socket.__new__'), 'No GPU-worker network/children')
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve(); suffix = path.suffix.lower()
            if suffix == '.npz':
                p.require(str(path).casefold() in allowbanks or path.parent == folder, 'Only generation/train banks or own captures')
            if suffix in ('.npy', '.bin', '.tar', '.pth'):
                raise RuntimeError('No raw arrays, LMDB or old weights')
            if suffix == '.pt':
                p.require(path.parent == folder and path.name in ('zero_final_model_v1.pt',), 'Only own model-state exports')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(p.read(plan['platform_binding']['path'])['actual_metadata'], p.require)
    sys.path.insert(0, str(ROOT / '.venv/Lib/site-packages'))
    import numpy as np, torch, psutil
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves, load_real_trainer
    route_dataset_leaves()
    from assets.e582_expression_input_ablation_v1 import load_experimental_class
    UniDiffuser=load_experimental_class()
    from models.flow_matching import FlowMatching
    from utils.rollout_stage0 import run_stage0_rollout
    from utils.training_safety import isolated_validation_rng
    from utils.temporal_training import validate_auxiliary_options
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    p.require(torch.cuda.device_count() == 1, 'One visible GPU')
    device = torch.device('cuda:0'); torch.cuda.set_device(device)
    p.require(torch.cuda.mem_get_info()[0] >= 9 << 30, 'Actual pre-model9GiB free')
    process = psutil.Process(); began = time.monotonic(); peak = 0
    counts = dict(forwards=0, updates=0, smoke_updates=0, pilot_updates=0)
    phase = 'initialization'
    def budget():
        nonlocal peak
        p.clock(token, folder / 'STOP.json')
        p.require(time.monotonic()-began < 900, 'GPU phase900 seconds')
        p.require(token['owner_deadline_ns']-time.monotonic_ns() > 300*10**9, 'Reserve CPU scoring and cleanup')
        peak = max(peak, process.memory_info().rss)
        p.require(peak < 8 << 30, '8GiB GPU-worker host RSS')
        p.require(torch.cuda.max_memory_allocated() <= 6 << 30 and torch.cuda.max_memory_reserved() <= 8 << 30, 'Actual GPU memory caps')
        p.require(sum(x.stat().st_size for x in folder.iterdir() if x.is_file()) < 2 << 30, '3GiB total exports')
        p.require(counts['forwards'] <= 3500 and counts['updates'] <= 241, 'Actual call/update caps')
    budget()
    banks = {}
    for role in ('training', 'monitor_generation'):
        binding = plan['banks'][role]; p.check(binding, budget)
        with np.load(ROOT / binding['path'], allow_pickle=False) as archive:
            banks[role] = {key: archive[key].copy() for key in archive.files}
        p.require(all(np.isfinite(value).all() for value in banks[role].values()), 'Finite actual selected bank')
    bank, monitor = banks['training'], banks['monitor_generation']
    position = {int(index): i for i, index in enumerate(bank['indices'])}
    schedule = p.read(plan['schedule_binding']['path'])['rows']
    definitions = [p.read(binding['path'])['configuration'] for binding in plan['variant_bindings']]
    # Common administrative relocation prevents sampler.__init__ from loading raw .npy statistics.
    config = dict(definitions[0]); config.update(device=device, is_train=True, mode='train', resume=False,
        mean_pose_path=str(folder / 'bank_only_statistics'), save_root=str(folder),
        model_dir=str(folder), meta_dir=str(folder))
    p.require(not Path(config['mean_pose_path']).exists(), 'Bank-only stats path has no raw NPYs')
    opt = types.SimpleNamespace(**config); validate_auxiliary_options(opt)
    def seed(value):
        random.seed(value); np.random.seed(value % 2**32)
        torch.manual_seed(value); torch.cuda.manual_seed_all(value)
    def tensor_hash(values):
        digest = hashlib.sha256()
        for name, value in values:
            array = value.detach().cpu().contiguous().numpy()
            digest.update(name.encode('utf8')); digest.update(str(array.dtype).encode()); digest.update(str(array.shape).encode()); digest.update(array.tobytes())
        return digest.hexdigest()
    def rng_hash():
        return tensor_hash([('cpu', torch.get_rng_state()), ('cuda', torch.cuda.get_rng_state(device))])
    seed(2468)
    model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
        aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
        num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip,
        no_eff=opt.no_eff, pe_type=opt.PE).to(device)
    Trainer, methods = load_real_trainer()
    p.require(methods == plan['exact_trainer_methods'], 'Production method closure unchanged')
    initial = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    initial_hash = tensor_hash(initial.items())
    p.require(initial_hash==plan['reference']['common_initial_tensor_hash'],'Exact original full model-state initialization')
    parameter_order = [(name, list(value.shape), str(value.dtype)) for name, value in model.named_parameters()]
    def state_hash(): return tensor_hash(model.state_dict().items())
    def buffers_hash(): return tensor_hash(model.named_buffers())
    def save_state(name, state):
        budget(); expected = sum(value.numel()*value.element_size() for value in state.values())
        p.require(sum(x.stat().st_size for x in folder.iterdir() if x.is_file()) + expected + (16 << 20) < 2 << 30, 'Reserve serialized model bytes')
        with (folder / name).open('xb') as stream:
            torch.save(state, stream); stream.flush(); os.fsync(stream.fileno())
        return p.bind(p.RUN + '/' + name)
    initial_binding = plan['reference']['common_initial_state_binding']
    def count_forward(module, args):
        budget(); p.require(counts['forwards'] < 3500, 'Before actual full-network call cap')
        counts['forwards'] += 1
    forward_hook = model.register_forward_pre_hook(count_forward)
    step_rows = []; evaluations = []; probes = []; arms = []; smokes = []
    first_pair_records = {}; all_updates = 0
    def setup(recipe):
        model.zero_grad(set_to_none=True); model.load_state_dict(initial, strict=True)
        opt.fm_expression_condition = 'velocity'
        model.experimental_expression_route = 'zero'
        p.require(state_hash() == initial_hash, 'Exact common full parameter/buffer initialization')
        seed(2468); model.train()
        trainer = Trainer(); trainer.opt = opt; trainer.device = device; trainer.epoch = 0
        trainer.encoder = model; trainer.diffusion = FlowMatching(opt)
        trainer.diffusion.set_axis_angle_stats(bank['aa_mean'], bank['aa_std'], 141)
        trainer.axis_angle_mean = torch.from_numpy(bank['aa_mean']).float()
        trainer.axis_angle_std = torch.from_numpy(bank['aa_std']).float().clamp_min(.01)
        trainer.face_std = bank['face_std']; trainer.mse_criterion = torch.nn.MSELoss(reduction='none')
        trainer.opt_encoder = torch.optim.Adam(model.parameters(), lr=.0002)
        p.require(not trainer.opt_encoder.state, 'Fresh empty Adam moments')
        p.require(parameter_order == [(name, list(value.shape), str(value.dtype)) for name, value in model.named_parameters()], 'Same named optimizer parameter order')
        return trainer
    def actual_batch(trainer, row):
        ids = [position[index] for index in row['indices']]
        def take(key): return torch.from_numpy(bank[key][ids].copy()).to(device)
        trainer.in_sem = take('sem'); trainer.epoch = row['epoch']
        data = [take('aud_feat'), take('motion'), torch.nn.functional.one_hot(take('id').long().reshape(-1), num_classes=30).float()]
        return data, {'pretrain_aud_feat': take('pretrain_aud_feat')}
    def forward(trainer, row, step):
        seed(100000+step); before_rng = rng_hash()
        data, condition = actual_batch(trainer, row)
        input_hash = tensor_hash([(str(i), value) for i, value in enumerate(data)] + [('hubert', condition['pretrain_aud_feat']), ('sem', trainer.in_sem)])
        trainer.forward(data, add_cond=condition, inpaint_dict={})
        prefix = trainer.fm_prefix_condition
        return dict(step=step, indices=row['indices'], input_hash=input_hash, rng_before=before_rng,
            rng_after=rng_hash(), noise_time_prefix_hash=tensor_hash([('target', trainer.real_noise), ('time', trainer.fm_training_times),
                ('prefix', prefix['gt']), ('mask', prefix['outpainting_mask'])]))
    def update(trainer, row, step, is_smoke):
        nonlocal all_updates
        budget(); model.train(); before = counts['forwards']
        record = forward(trainer, row, step)
        key = ('smoke' if is_smoke else 'pilot', step)
        binding = plan['reference_smoke_binding'] if is_smoke else plan['reference_update_bindings'][step]
        p.check(binding, budget)
        reference=p.read(binding['path'])
        pairkeys=('step','indices','input_hash','rng_before','rng_after','noise_time_prefix_hash')
        p.require(reference['recipe']=='velocity' and reference['smoke']==is_smoke and all(record[k]==reference[k] for k in pairkeys),
            'Original velocity input/RNG/target/time/prefix exact before optimizer update')
        steps_before = counts['updates']
        # Observe the real optimizer; no replacement training callback or synthetic gradients.
        def actual_step(optimizer, args, kwargs):
            nonlocal all_updates
            p.require(counts['updates'] < 241, 'Before real optimizer update cap')
            budget()
            gradients = [value.grad for value in model.parameters() if value.grad is not None]
            p.require(gradients and all(torch.isfinite(value).all() for value in gradients), 'Finite real clipped gradients')
            norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(value.detach()) for value in gradients]))
            p.require(float(norm) <= .50001, 'Production clipping0.5')
        def did_step(optimizer, args, kwargs):
            nonlocal all_updates
            counts['updates'] += 1; counts['smoke_updates' if is_smoke else 'pilot_updates'] += 1; all_updates += 1
        before_hook = trainer.opt_encoder.register_step_pre_hook(actual_step)
        after_hook = trainer.opt_encoder.register_step_post_hook(did_step)
        try: logs = trainer.update()
        finally: before_hook.remove(); after_hook.remove()
        p.require(counts['updates'] == steps_before+1 and counts['forwards'] == before+1, 'Exactly one genuine forward/update')
        p.require(all(torch.isfinite(value).all() for value in model.parameters()), 'Finite updated parameters')
        record.update(recipe='zero', smoke=is_smoke, losses={key: float(value) for key, value in logs.items()})
        p.save(folder, 'step_{:03d}_v1.json'.format(all_updates), record)
        step_rows.append(record); return record
    def probe(trainer, step):
        before = state_hash(); previous_mode = model.training; model.eval()
        count_before = counts['forwards']
        try:
            with isolated_validation_rng(100000, device), torch.no_grad():
                record = forward(trainer, schedule[0], 0); logs = trainer.backward_G()
                loss = float(logs['loss_model_pred'])
        finally: model.train(previous_mode)
        p.require(state_hash() == before and counts['forwards'] == count_before+1, 'Fixed probe no parameter/buffer changes or update')
        p.require(np.isfinite(loss), 'Finite fixed main FM probe')
        probes.append(dict(recipe='zero', step=step, loss_model_pred=loss, pairing=record))
    def evaluate(trainer, step):
        for gen_seed in (144123, 244123):
            budget(); previous = state_hash(); buffer_before = buffers_hash()
            features = []
            for window in range(4):
                def feature(key): return torch.from_numpy(monitor[key][:, window].copy()).to(device)
                features.append(dict(audio_emb=feature('aud_feat'), person_id=torch.nn.functional.one_hot(feature('id').long().reshape(-1), num_classes=30).float(),
                    length=torch.full((8,), 34, dtype=torch.long, device=device), add_cond={'pretrain_aud_feat': feature('pretrain_aud_feat')}, pe_type=opt.PE))
            before = counts['forwards']
            output = run_stage0_rollout(trainer.diffusion, model, features, shape=(8,34,192), branch='cold_start', mode='normal', seed=gen_seed, device=device)
            p.require(counts['forwards'] == before+800 and state_hash() == previous and buffers_hash() == buffer_before, '800 true fields and exact model restoration')
            arrays = {'committed': output['committed'].detach().cpu().numpy()}
            for window in range(4):
                arrays['window_'+str(window)] = output['outputs'][window].detach().cpu().numpy()
                arrays['prefix_'+str(window)] = output['prefix_history'][window]['gt'].detach().cpu().numpy()
                arrays['mask_'+str(window)] = output['prefix_history'][window]['outpainting_mask'].detach().cpu().numpy()
            name = '{}_step{}_seed{}_capture_v1.npz'.format('zero', step, gen_seed)
            with (folder / name).open('xb') as stream:
                np.savez(stream, **arrays); stream.flush(); os.fsync(stream.fileno())
            evaluations.append(dict(recipe='zero', step=step, seed=gen_seed, binding=p.bind(p.RUN+'/'+name),
                counts=output['counts'], model_hash=previous, buffer_hash=buffer_before))
            del output, arrays, features; gc.collect(); budget()
    for recipe in ('zero',):
        phase = 'smoke_'+recipe; trainer = setup(recipe); update(trainer, schedule[0], 0, True)
        smoke_hash = state_hash(); p.require(smoke_hash != initial_hash, 'Smoke changed actual model')
        smokes.append(dict(recipe=recipe, passed=True, discarded=True, after_hash=smoke_hash))
        del trainer; model.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache()
    for recipe in ('zero',):
        phase = 'pilot_'+recipe; trainer = setup(recipe); probe(trainer, 0); evaluate(trainer, 0)
        before = state_hash()
        for step, row in enumerate(schedule): update(trainer, row, step, False)
        probe(trainer, 240); evaluate(trainer, 240); after = state_hash()
        p.require(before == initial_hash and after != before, 'Fresh pilot and nonzero terminal displacement')
        checkpoint = save_state(recipe+'_final_model_v1.pt', {name: value.detach().cpu() for name, value in model.state_dict().items()})
        arms.append(dict(recipe=recipe, initial_hash=before, final_hash=after, updates=240, model_only_state=checkpoint, no_optimizer_checkpoint=True))
        del trainer; model.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache()
    forward_hook.remove(); budget()
    p.require(counts == dict(forwards=3443, updates=241, smoke_updates=1, pilot_updates=240), 'Complete exact paired call counts')
    p.require(len(evaluations) == 4 and len(probes) == 2 and len(step_rows) == 241, 'All fixed endpoints')
    p.save(folder, 'GPU_result_v1.json', dict(status='COMPLETE_MATCHED_PILOT_REQUIRES_CPU_SCORE', counts=counts, arms=arms,
        common_initial_hash=initial_hash, common_initial_state=initial_binding, smokes=smokes, probes=probes+[row for row in plan['reference_GPU_probes'] if row['recipe']=='velocity'], evaluations=evaluations,
        peak_RSS_bytes=peak, peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(), peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
        genuine_production_methods=methods, generation_label_bank_read=False, seconds=time.monotonic()-began))


if __name__ == '__main__': main()
