"""Authenticated inference/scoring child. No trainer, optimizer, or training entry."""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import c010_known_expression_pair_runtime_v1 as p


def guard(folder, token, mode):
    p.c.framework_free()
    plan = p.read(token['plan_binding']['path'])
    for binding in plan['entry_bindings']:
        p.check(binding)
    p.save(folder, 'guard_ready_v1.json', dict(framework_imported=False, mode=mode))
    if mode == 'HANG':
        while True:
            time.sleep(.01)  # Deliberate CPU-only uncooperative child for parent watchdog.
    try:
        while True:
            p.clock(token, folder/'STOP.json'); time.sleep(.005)
    except RuntimeError as exc:
        expected = 'C010_STOP' if mode == 'STOP' else 'C010_OWNER_DEADLINE'
        p.require(str(exc) == expected, 'Exact production cooperative condition')
        p.save(folder, 'guard_result_v1.json', dict(condition=str(exc), framework_imported=False, model_forwards=0))


def setup(folder, token, phase):
    p.c.framework_free(); p.clock(token, folder/'STOP.json')
    p.check(token['plan_binding']); launch = p.read(token['plan_binding']['path'])
    protocol = p.verify_plan(launch, 'GPU' if phase == 'GPU' else 'CPU')
    environment = p.read(protocol['environment_binding']['path'])
    p.require(all(os.environ.get(k) == v for k,v in environment['expected_GPU' if phase == 'GPU' else 'expected_CPU'].items()), 'Original frozen worker environment')
    allowed = {str((ROOT/protocol['banks']['monitor_generation' if phase == 'GPU' else 'monitor_scoring']['path']).resolve()).casefold()}
    allowed.update(str((ROOT/r['binding']['path']).resolve()).casefold() for r in protocol['baseline_captures'])
    checkpoint = (ROOT/protocol['checkpoint']['path']).resolve()
    def audit(event, args):
        p.require(event not in ('subprocess.Popen','socket.__new__'), 'No worker network or children')
        if event == 'import':
            p.require(args[0].split('.')[0] not in (('trainers',) if phase == 'GPU' else ('models','trainers')), 'No training/scoring model imports')
        if event == 'open' and isinstance(args[0], (str,bytes,os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve(); suffix = path.suffix.lower()
            p.require(suffix not in ('.pth','.tar','.bin','.npy','.lmdb'), 'No raw dataset or other weights')
            if suffix == '.pt':
                p.require(phase == 'GPU' and path == checkpoint and args[1] in ('r','rb'), 'Only exact read-only x0 checkpoint')
            if suffix == '.npz':
                p.require(str(path).casefold() in allowed or path.parent == folder, 'Only phase-appropriate arrays')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(p.read(protocol['platform_binding']['path'])['actual_metadata'], p.require)
    sys.path.insert(0, str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np, torch, psutil
    torch.set_num_threads(1); torch.set_grad_enabled(False)
    process = psutil.Process(); began = time.monotonic(); peak = [0]
    def budget():
        p.clock(token, folder/'STOP.json'); peak[0] = max(peak[0], process.memory_info().rss)
        p.require(time.monotonic()-began < (900 if phase == 'GPU' else 480), 'Worker phase time cap')
        p.require(peak[0] < 8 << 30 and p.export_bytes(folder) < 128 << 20, 'Worker host RSS/export caps')
        p.require(token['owner_deadline_ns']-time.monotonic_ns() > (540 if phase == 'GPU' else 60)*10**9, 'Owner scoring/cleanup reserve')
        if phase != 'GPU':
            p.require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules), 'CPU scorer remains model/GPU free')
    budget()
    return protocol, np, torch, budget, peak, began


def gpu(folder, token):
    protocol, np, torch, budget, peak, began = setup(folder, token, 'GPU')
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
    route_dataset_leaves()
    from assets.c010_known_expression_input_ablation_v1 import load_experimental_class
    from models.flow_matching import FlowMatching
    from utils.rollout_stage0 import run_stage0_rollout
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    p.require(torch.cuda.device_count() == 1, 'One original visible GPU')
    device = torch.device('cuda:0'); torch.cuda.set_device(device)
    p.require(torch.cuda.mem_get_info()[0] >= 9 << 30, 'At least9GiB actual free GPU memory')
    random.seed(2468); np.random.seed(2468); torch.manual_seed(2468); torch.cuda.manual_seed_all(2468)
    with np.load(ROOT/protocol['banks']['monitor_generation']['path'], allow_pickle=False) as archive:
        p.require(set(archive.files) == set(protocol['generation_bank_allowlist']), 'Audio/style/stats only')
        monitor = {k:archive[k].copy() for k in archive.files}
    configuration = p.read(protocol['configuration']['path'])['configuration']
    configuration.update(device=device, is_train=True, mode='train', resume=False,
                         mean_pose_path=str(folder/'bank_only_statistics'), save_root=str(folder),
                         model_dir=str(folder), meta_dir=str(folder))
    p.require(not Path(configuration['mean_pose_path']).exists(), 'Absent raw statistics path')
    opt = types.SimpleNamespace(**configuration)
    Model = load_experimental_class()
    model = Model(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                  aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
                  num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip,
                  no_eff=opt.no_eff, pe_type=opt.PE).to(device)
    state = torch.load(ROOT/protocol['checkpoint']['path'], map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True); del state; gc.collect()
    model.requires_grad_(False)
    sampler = FlowMatching(opt); sampler.set_axis_angle_stats(monitor['aa_mean'], monitor['aa_std'], 141)
    def tensor_hash(values):
        digest = hashlib.sha256()
        for name,value in values:
            array = value.detach().cpu().contiguous().numpy()
            digest.update(name.encode('utf8')); digest.update(str(array.dtype).encode())
            digest.update(str(array.shape).encode()); digest.update(array.tobytes())
        return digest.hexdigest()
    def state_hash(): return tensor_hash(model.state_dict().items())
    def buffers_hash(): return tensor_hash(model.named_buffers())
    def rng_hash(): return tensor_hash([('cpu',torch.get_rng_state()),('cuda',torch.cuda.get_rng_state(device))])
    p.require(state_hash() == protocol['expected_state_hash'] and buffers_hash() == protocol['expected_buffer_hash'], 'Actual loaded x0 state/buffer identity')
    counts = dict(forwards=0); captures = []
    def field(module, args):
        budget()
        p.require(torch.cuda.max_memory_allocated() <= 6 << 30 and torch.cuda.max_memory_reserved() <= 8 << 30, 'GPU actual allocated/reserved caps')
        p.require(not torch.is_grad_enabled() and counts['forwards'] < 3200, 'No grad and exact field cap')
        counts['forwards'] += 1
        if counts['forwards'] % 200 == 0:
            p.save(folder, 'progress_{:04d}_v1.json'.format(counts['forwards']), dict(field_calls_started=counts['forwards'], route=model.experimental_known_expression_route))
    hook = model.register_forward_pre_hook(field)
    for schedule in protocol['schedule']:
        budget(); route,seed = schedule['route'],schedule['seed']
        if route == 'suppress_known':
            p.require(len([r for r in captures if r['route'] == 'enabled' and r['baseline_replay_exact']]) == 2, 'Both original replays before any candidate')
        model.experimental_known_expression_route = route
        features = []
        for window in range(4):
            def feature(key): return torch.from_numpy(monitor[key][:,window].copy()).to(device)
            features.append(dict(audio_emb=feature('aud_feat'), person_id=torch.nn.functional.one_hot(feature('id').long().reshape(-1),num_classes=30).float(),
                                 length=torch.full((8,),34,dtype=torch.long,device=device), add_cond={'pretrain_aud_feat':feature('pretrain_aud_feat')}, pe_type=opt.PE))
        before = counts['forwards']; rng = rng_hash(); modes = (opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only)
        output = run_stage0_rollout(sampler,model,features,shape=(8,34,192),branch='cold_start',mode='normal',seed=seed,device=device)
        p.require(counts['forwards'] == before+800 and rng_hash() == rng and modes == (opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only), 'Exact fields, RNG and modes restored')
        p.require(state_hash() == protocol['expected_state_hash'] and buffers_hash() == protocol['expected_buffer_hash'], 'Actual state/buffers unchanged')
        p.require(all(v.grad is None for v in model.parameters()) and not output['committed'].requires_grad, 'No gradients or training')
        arrays = {'committed':output['committed'].detach().cpu().numpy()}
        for i in range(4):
            arrays[f'window_{i}'] = output['outputs'][i].detach().cpu().numpy()
            arrays[f'prefix_{i}'] = output['prefix_history'][i]['gt'].detach().cpu().numpy()
            arrays[f'mask_{i}'] = output['prefix_history'][i]['outpainting_mask'].detach().cpu().numpy()
        name = f'{route}_seed{seed}_capture_v1.npz'
        p.require(p.export_bytes(folder)+sum(a.nbytes for a in arrays.values())+(1<<20) < 128 << 20, 'Pre-export capture cap')
        with (folder/name).open('xb') as stream:
            np.savez(stream,**arrays); stream.flush(); os.fsync(stream.fileno())
        p.contract.capture_contract(arrays)
        original = next(r['binding'] for r in protocol['baseline_captures'] if r['seed'] == seed)
        if route == 'enabled':
            with np.load(ROOT/original['path'],allow_pickle=False) as archive:
                p.require(set(archive.files) == set(arrays) and all(archive[k].tobytes() == arrays[k].tobytes() for k in arrays), 'Exact archived baseline replay')
            pair = None
        else:
            with np.load(folder/f'enabled_seed{seed}_capture_v1.npz',allow_pickle=False) as archive:
                pair = p.contract.pair_capture_contract({k:archive[k] for k in archive.files},arrays)
        captures.append(dict(route=route,seed=seed,binding=p.bind((folder/name).relative_to(ROOT).as_posix()),
                             baseline_replay_exact=route == 'enabled',pair_identity=pair,counts=output['counts']))
        p.save(folder, f'{route}_seed{seed}_receipt_v1.json', captures[-1])
        del arrays,output,features; gc.collect(); budget()
    hook.remove()
    p.require(counts['forwards'] == 3200 and len(captures) == 4, 'Complete one bounded pair')
    p.save(folder,'GPU_result_v1.json',dict(status='PASS_FULL_PAIRED_INFERENCE',forwards=3200,optimizer_updates=0,backward_calls=0,
          checkpoint=protocol['checkpoint'],state_hash=state_hash(),buffer_hash=buffers_hash(),captures=captures,
          peak_RSS_bytes=peak[0],peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
          seconds=time.monotonic()-began,training_bank_read=False,scoring_bank_read=False))


def cpu(folder, token, fixture=False):
    protocol,np,torch,budget,peak,began = setup(folder,token,'CPU')
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
    route_dataset_leaves()
    from scipy.spatial.transform import Rotation
    from utils.rollout_objectives import compute_rollout_objectives
    from assets.experimental_rollout_pair_quality_v1 import profile
    from assets.saved_output_proxy_e433_v1 import primitive_values
    scorer, unused = p.score_function()
    with np.load(ROOT/protocol['banks']['monitor_scoring']['path'],allow_pickle=False) as archive:
        bank = {k:archive[k].copy() for k in archive.files}
    topology = p.read(protocol['scoring']['topology_binding']['path'])
    p.require(len(topology['primitive_rows']) == 5985, 'Original full physical topology')
    flat = dict(independent_metric_absolute_tolerance=protocol['scoring']['independent_absolute_tolerance'],
                independent_metric_relative_tolerance=protocol['scoring']['independent_relative_tolerance'],
                numerical_resolution_floor=protocol['scoring']['numerical_resolution_floor'])
    def score(arrays,index,seed):
        return scorer(arrays,index,bank,protocol['sources'][index],dict(recipe='x0',step=240,seed=seed),flat,
                      budget,np,torch,Rotation,compute_rollout_objectives,profile,primitive_values,p,topology)
    if fixture:
        capture = next(r for r in protocol['baseline_captures'] if r['seed'] == 144123)
        with np.load(ROOT/capture['binding']['path'],allow_pickle=False) as archive:
            arrays = {k:archive[k] for k in archive.files}
        actual = score(arrays,0,144123); expected = p.read(protocol['baseline_scores'][0]['path'])
        def close(a,b):
            return abs(a-b) <= flat['independent_metric_absolute_tolerance']+flat['independent_metric_relative_tolerance']*abs(b)
        p.require(actual['definition'] == expected['definition'] and actual['support'] == expected['support'], 'Genuine metric support/definition parity')
        p.require(set(actual['native173']) == set(expected['native173']) and all(close(v,expected['native173'][k]) for k,v in actual['native173'].items()), '173 saved-output parity')
        p.require(len(actual['physical5985']) == len(expected['physical5985']) == 5985 and all(close(a,b) for a,b in zip(actual['physical5985'],expected['physical5985'])), '5985 saved-output parity')
        p.save(folder,'fixture_result_v1.json',dict(status='PASS_CACHED_OUTPUT_FIXTURE',native173_parity=True,physical5985_parity=True,
               scoring_old_output_only=True,new_motion_samples=0,model_forwards=0,GPU_calls=0,seconds=time.monotonic()-began))
        return
    outcome = p.read(p.RUN+'/GPU_owned_outcome_v1.json')
    p.require(not outcome['errors'] and outcome['resources_closed'] and p.closed(outcome['owned_cleanup']), 'Actual GPU process not live and handles closed')
    generated = p.read(p.RUN+'/GPU_result_v1.json')
    p.require(generated['status'] == 'PASS_FULL_PAIRED_INFERENCE' and generated['forwards'] == 3200 and generated['optimizer_updates'] == 0, 'Complete genuine inference receipt')
    p.require([(r['route'],r['seed']) for r in generated['captures']] == [(r['route'],r['seed']) for r in protocol['schedule']], 'No missing/extra captures')
    pairs=[]; case_bindings=[]
    for seed in p.contract.SEEDS:
        captures = [next(r for r in generated['captures'] if r['route'] == route and r['seed'] == seed) for route in ('enabled','suppress_known')]
        values=[]
        for row in captures:
            budget(); p.check(row['binding'])
            with np.load(ROOT/row['binding']['path'],allow_pickle=False) as archive:
                values.append({k:archive[k] for k in archive.files})
        original = next(r['binding'] for r in protocol['baseline_captures'] if r['seed'] == seed)
        with np.load(ROOT/original['path'],allow_pickle=False) as archive:
            p.require(all(archive[k].tobytes() == values[0][k].tobytes() for k in archive.files), 'Independent baseline replay identity')
        p.contract.pair_capture_contract(*values)
        for index in range(8):
            binding = next(b for b in protocol['baseline_scores'] if b['path'].endswith(f'seed{seed}_source{index}_score_v1.json'))
            p.check(binding); baseline = p.read(binding['path']); candidate = score(values[1],index,seed)
            candidate['experimental_route'] = 'suppress_known'; candidate['raw_capture_binding'] = captures[1]['binding']
            case_bindings.append(p.save(folder,f'suppress_known_seed{seed}_source{index}_score_v1.json',candidate))
            pairs.append((baseline,candidate))
    decision = p.contract.compare_scores(pairs)
    # Each source has two nested seeds. Preserve every native dimension and sign.
    source_differences=[]
    for index in range(8):
        rows = [(a,b) for a,b in pairs if a['source_index'] == index]
        source_differences.append(dict(source_index=index,clip=rows[0][0]['clip'],nested_seeds=list(p.contract.SEEDS),
            native173_difference={key:sum(b['native173'][key]-a['native173'][key] for a,b in rows)/2 for key in rows[0][0]['native173']},
            pose_difference=sum(b['pose_RMS_radians']-a['pose_RMS_radians'] for a,b in rows)/2,
            activity_difference={g:None if any(a['activity_log_distance'][g] is None or b['activity_log_distance'][g] is None for a,b in rows) else sum(b['activity_log_distance'][g]-a['activity_log_distance'][g] for a,b in rows)/2 for g in p.contract.GROUPS}))
    budget()
    p.save(folder,'CPU_score_result_v1.json',dict(status=decision['status'],decision=decision,source_differences=source_differences,
           baseline_reused=16,candidate_scores=16,case_bindings=case_bindings,native_metrics_per_case=173,physical_values_per_case=5985,
           new_model_calls=0,new_GPU_calls=0,optimizer_updates=0,default_promotion=False,
           subjective_naturalness='NOT_MEASURED',coordination='NOT_ESTABLISHED',
           peak_RSS_bytes=peak[0],seconds=time.monotonic()-began))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--phase',choices=('GPU','CPU','FIXTURE'),required=True)
    parser.add_argument('--guard',choices=('STOP','DEADLINE','HANG'))
    args=parser.parse_args(); folder=(ROOT/args.run).resolve()
    p.require(folder.is_relative_to(ROOT/'logs') and folder.is_dir(), 'Owned new run folder')
    token=p.read((folder/'token_v1.json').relative_to(ROOT).as_posix())
    p.require(os.getppid() == token['parent_pid'] and os.environ.get('C010_PAIR_NONCE') == token['nonce']
              and sys.flags.isolated == sys.flags.no_site == 1, 'Exact isolated owned child identity')
    p.check(token['plan_binding'])
    try:
        if args.guard:
            guard(folder,token,args.guard)
        elif args.phase == 'GPU':
            gpu(folder,token)
        else:
            cpu(folder,token,args.phase == 'FIXTURE')
    except BaseException as exc:
        p.save(folder,args.phase+'_failure_v1.json',dict(type=type(exc).__name__,message=str(exc),optimizer_updates=0,automatic_retry=False))
        raise


if __name__ == '__main__':
    main()
