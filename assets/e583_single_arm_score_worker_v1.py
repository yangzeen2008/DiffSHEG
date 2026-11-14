"""Independent CPU scoring of every fixed endpoint; never imports a model/trainer."""
from pathlib import Path
import json, math, os, sys, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import e583_pipeline_contract_v1 as current
p = current.p


def main():
    p.c.framework_free(); folder = ROOT / p.RUN
    token = p.read(p.RUN+'/run_consumed_v1.json'); p.check(token['plan_binding']); plan = p.read(token['plan_binding']['path'])
    p.require(os.getppid() == token['parent_pid'] and os.environ.get('E583_PILOT_NONCE') == token['nonce']
        and sys.flags.isolated == sys.flags.no_site == 1 and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Original isolated CPU scorer')
    gpu_outcome = p.read(p.RUN+'/GPU_owned_outcome_v1.json')
    p.require(not gpu_outcome['errors'] and gpu_outcome['resources_closed'], 'GPU original handles closed before scoring')
    proc = gpu_outcome['owned_cleanup']['popen_close']['original_process']
    from assets.audit_e273_single_real_field_precision_v1 import not_live
    gpu_exit = not_live(dict(pid=proc['pid'], native_birth_100ns=proc['native_create_time_100ns']))
    for binding in plan['source_bindings']+[plan['primitive_topology_binding'], plan['selection_binding']]: p.check(binding)
    gpu = p.read(p.RUN+'/GPU_result_v1.json')
    p.require(gpu['counts'] == dict(forwards=3443, updates=241, smoke_updates=1, pilot_updates=240), 'Exact completed paired counts')
    expected = {(recipe, step, seed) for recipe in ('zero',) for step in (0,240) for seed in (144123,244123)}
    p.require({(row['recipe'],row['step'],row['seed']) for row in gpu['evaluations']} == expected and len(gpu['evaluations']) == 4, 'All eight endpoint captures')
    allow = {str((ROOT/row['binding']['path']).resolve()).casefold() for row in gpu['evaluations']}
    allow.add(str((ROOT/plan['banks']['monitor_scoring']['path']).resolve()).casefold())
    def audit(event, args):
        p.require(event not in ('subprocess.Popen','socket.__new__'), 'No scoring children/network')
        if event == 'import': p.require(args[0].split('.')[0] not in ('models','trainers'), 'No scoring model/trainer import')
        if event == 'open' and isinstance(args[0], (str,bytes,os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            p.require(path.suffix.lower() not in ('.pt','.pth','.tar','.bin','.npy'), 'No scoring model/raw/checkpoint')
            if path.suffix.lower() == '.npz': p.require(str(path).casefold() in allow, 'Only selected scoring bank and fresh complete captures')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(p.read(plan['platform_binding']['path'])['actual_metadata'], p.require)
    sys.path.insert(0, str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np, torch, psutil
    from scipy.spatial.transform import Rotation
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
    route_dataset_leaves()
    from utils.rollout_objectives import compute_rollout_objectives
    from assets.experimental_rollout_pair_quality_v1 import profile
    from assets.saved_output_proxy_e433_v1 import primitive_values
    torch.set_num_threads(1); torch.set_grad_enabled(False)
    began = time.monotonic(); process = psutil.Process(); peak = 0
    score_dir = folder/'CPU_scores_v1'
    last_export_check = -1.0
    def budget():
        nonlocal peak, last_export_check
        p.clock(token, folder/'STOP.json'); peak = max(peak, process.memory_info().rss)
        p.require(time.monotonic()-began < 180 and peak < 8<<30, 'CPU180-second/RSS cap')
        p.require(token['owner_deadline_ns']-time.monotonic_ns() > 120*10**9, 'Reserve final owner cleanup')
        p.require(not torch.cuda.is_initialized() and not any(name.split('.')[0] in ('models','trainers') for name in sys.modules), 'CPU-only metrics')
        # Only this owned worker publishes new files. Check directory bytes once
        # per second, and account exact serialized output bytes before every save.
        if time.monotonic()-last_export_check >= 1:
            p.require(sum(path.stat().st_size for path in folder.rglob('*') if path.is_file()) < 2<<30, 'Total3GiB cap')
            last_export_check = time.monotonic()
    exported_at_start = sum(path.stat().st_size for path in folder.rglob('*') if path.is_file())
    emitted_bytes = 0
    def publish(where, name, value):
        nonlocal emitted_bytes
        size = len((json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode('utf8'))
        p.require(exported_at_start+emitted_bytes+size+(1<<20) < 2<<30, 'Exact pre-publication export cap plus metadata reserve')
        result = p.save(where,name,value); emitted_bytes += result['bytes']; return result
    p.check(plan['banks']['monitor_scoring'], budget)
    with np.load(ROOT/plan['banks']['monitor_scoring']['path'], allow_pickle=False) as archive:
        bank = {key: archive[key].copy() for key in archive.files}
    topology = p.read(plan['primitive_topology_binding']['path'])
    p.require(len(topology['primitive_rows']) == 5985 and all(set(row) == {'family','key','lineage'} for row in topology['primitive_rows']), 'Value topology only; no historical acceptance bounds')
    selection = p.read(plan['selection_binding']['path'])['source_selection']
    monitors = [row for row in selection if row['role'] == 'development_monitor']
    p.require(len(monitors) == 8 and bank['gt_normalized'].shape == (8,64,192), 'All fixed source labels')
    # Verify the exact original draw receipts again, independently of the GPU worker.
    pairkeys=('step','indices','input_hash','rng_before','rng_after','noise_time_prefix_hash')
    steps=[p.read(p.RUN+'/step_{:03d}_v1.json'.format(i)) for i in range(1,242)]
    references=[plan['reference_smoke_binding']]+plan['reference_update_bindings']
    for actual,binding in zip(steps,references):
        p.check(binding,budget);reference=p.read(binding['path'])
        p.require(actual['recipe']=='zero' and reference['recipe']=='velocity' and actual['smoke']==reference['smoke']
            and all(actual[k]==reference[k] for k in pairkeys),'All241 exact reference draws')
    case_bindings=list(plan['reference']['all_32_score_bindings'])
    records=[]
    for binding in case_bindings:
        p.check(binding,budget);row=p.read(binding['path'])
        p.require(row['recipe']=='velocity' and len(row['native173'])==173 and len(row['physical5985'])==5985,'Full unchanged reference record')
        records.append(row)
    for capture in sorted(gpu['evaluations'], key=lambda row:(row['recipe'],row['step'],row['seed'])):
        budget(); p.check(capture['binding'], budget)
        with np.load(ROOT/capture['binding']['path'], allow_pickle=False) as archive: arrays = {key: archive[key].copy() for key in archive.files}
        p.require(set(arrays) == {'committed'} | {kind+'_'+str(i) for i in range(4) for kind in ('window','prefix','mask')}, 'Exactly thirteen capture arrays')
        p.require(arrays['committed'].shape == (8,60,192) and arrays['committed'].dtype == np.float32 and all(np.isfinite(v).all() for v in arrays.values()), 'Finite FP32 original60-frame outputs')
        for i in range(4):
            window, prefix, mask = (arrays[kind+'_'+str(i)] for kind in ('window','prefix','mask'))
            p.require(window.shape == prefix.shape == mask.shape == (8,34,192) and window.dtype == prefix.dtype == np.float32 and mask.dtype == np.bool_, 'Full fixed capture schema')
            expected_mask = np.zeros_like(mask); expected_mask[:,:20] = bool(i)
            p.require(np.array_equal(mask, expected_mask) and np.array_equal(window[mask], prefix[mask]), 'Own history and original mask')
            if i: p.require(np.array_equal(prefix[:,:20], arrays['window_'+str(i-1)][:,10:30]), 'Every own generated-history link')
            else: p.require(not prefix.any(), 'Cold empty history')
        p.require(np.array_equal(arrays['committed'], np.concatenate([arrays['window_0'][:,:30]]+[arrays['window_'+str(i)][:,20:30] for i in range(1,4)], axis=1)), 'Unique commit stitching')
        for index, source in enumerate(monitors):
            budget(); prediction = arrays['committed'][index:index+1].astype(np.float64)
            target = bank['gt_normalized'][index:index+1,:60].astype(np.float64)
            result = compute_rollout_objectives(torch.from_numpy(prediction), torch.from_numpy(target), unit_kind='cold_start', dt=1/15,
                mean_axis_angle=bank['aa_mean'], std_axis_angle=bank['aa_std'], face_mean=bank['face_mean'], face_std=bank['face_std'], amplitude_block_frames=10)
            metrics = result['metrics']; native = profile(metrics); p.require(len(native) == 173, 'All173 native metrics')
            primitives = primitive_values(np, torch, prediction, bank, topology, native, budget, p.require)
            # Independent SciPy SO3 and raw face reference, no model or alternate output.
            std = np.maximum(bank['aa_std'].astype(np.float64), .01); mean = bank['aa_mean'].astype(np.float64)
            pred_R = Rotation.from_rotvec((prediction[0,:,:141]*std+mean).reshape(-1,3))
            gt_R = Rotation.from_rotvec((target[0,:,:141]*std+mean).reshape(-1,3))
            pose = float(np.sqrt(np.mean(np.square((pred_R.inv()*gt_R).magnitude()))))
            face = float(np.sqrt(np.mean(np.square((prediction[:,:,141:]-target[:,:,141:])*bank['face_std'].astype(np.float64)))))
            for actual, check_value in ((math.sqrt(native['component_mse/gesture_pose/full/all']),pose), (math.sqrt(native['component_mse/face_reconstruction/full/face']),face)):
                p.require(abs(actual-check_value) <= plan['independent_metric_absolute_tolerance']+plan['independent_metric_relative_tolerance']*abs(check_value), 'Independent true physical metric parity')
            activity = {}; unresolved = []
            for group in ('left_arm','right_arm','left_fingers','right_fingers'):
                x = metrics['full_unit_amplitude']['prediction']['gesture_pairwise_rms_radians'][group]
                y = metrics['full_unit_amplitude']['target']['gesture_pairwise_rms_radians'][group]
                if min(x,y) <= plan['numerical_resolution_floor']:
                    unresolved.append(group); activity[group] = None
                else: activity[group] = abs(math.log(x/y))
            row = dict(recipe=capture['recipe'], step=capture['step'], seed=capture['seed'], source_index=index, clip=source['clip'],
                source_role='EXPOSED_DEVELOPMENT', pose_RMS_radians=pose, face_RMSE_coefficients=face, activity_log_distance=activity,
                unresolved_activity=unresolved, native173=native, physical5985=primitives, original_metrics=metrics,
                support=result['support'], definition=result['definition'], raw_output_unchanged=True)
            name = '{}_step{}_seed{}_source{}_score_v1.json'.format(row['recipe'],row['step'],row['seed'],index)
            case_bindings.append(publish(score_dir,name,row)); records.append(row)
    p.require(len(records) == 64 and len({(r['recipe'],r['step'],r['seed'],r['clip']) for r in records}) == 64, 'All64 cases, no selection')
    # Two seeds nested in each of eight independent source means. No window/sample replication.
    summaries = []
    for recipe in ('velocity','zero'):
        for step in (0,240):
            sources = []
            for index in range(8):
                rows = [r for r in records if (r['recipe'],r['step'],r['source_index']) == (recipe,step,index)]
                p.require(len(rows) == 2, 'Two nested generation seeds per source')
                activity = {group: None if any(row['activity_log_distance'][group] is None for row in rows) else math.fsum(row['activity_log_distance'][group] for row in rows)/2 for group in rows[0]['activity_log_distance']}
                sources.append(dict(clip=rows[0]['clip'], pose=math.fsum(row['pose_RMS_radians'] for row in rows)/2,
                    face=math.fsum(row['face_RMSE_coefficients'] for row in rows)/2, activity=activity))
            summaries.append(dict(recipe=recipe, step=step, sources=sources, pose=math.fsum(r['pose'] for r in sources)/8,
                face=math.fsum(r['face'] for r in sources)/8,
                activity={group: None if any(row['activity'][group] is None for row in sources) else math.fsum(row['activity'][group] for row in sources)/8 for group in sources[0]['activity']}))
    final = {row['recipe']:row for row in summaries if row['step'] == 240}
    learning = []
    for recipe in ('velocity','zero'):
        a,b = [next(row for row in gpu['probes'] if row['recipe'] == recipe and row['step'] == step) for step in (0,240)]
        p.require(a['pairing'] == b['pairing'], 'Same fixed main-loss probe draws at both endpoints')
        learning.append(dict(recipe=recipe, initial=a['loss_model_pred'], terminal=b['loss_model_pred'], passed=b['loss_model_pred'] < a['loss_model_pred']))
    unresolved = not all(row['passed'] for row in learning) or any(r['unresolved_activity'] for r in records)
    ratios = {}
    for key in ('pose','face'):
        denom = final['zero'][key]
        if denom <= plan['numerical_resolution_floor']: unresolved = True; ratios[key] = None
        else: ratios[key] = final['velocity'][key]/denom
    ratios['activity'] = {}
    for group in final['velocity']['activity']:
        a,b = final['velocity']['activity'][group],final['zero']['activity'][group]
        if a is None or b is None or b <= plan['numerical_resolution_floor']: unresolved = True; ratios['activity'][group] = None
        else: ratios['activity'][group] = a/b
    promising = not unresolved and ratios['pose'] <= .95 and ratios['face'] <= 1.02 and all(value <= 1.05 for value in ratios['activity'].values())
    adverse = []
    for index in range(8):
        for seed in (144123,244123):
            a,b = [next(row for row in records if (row['recipe'],row['step'],row['seed'],row['source_index']) == (recipe,240,seed,index)) for recipe in ('velocity','zero')]
            adverse.append(dict(clip=a['clip'],seed=seed, all173_enabled_minus_zero={key:a['native173'][key]-b['native173'][key] for key in a['native173']}))
    budget()
    publish(folder,'CPU_score_result_v1.json',dict(status='PILOT_UNRESOLVED' if unresolved else 'PILOT_PROMISING_DEVELOPMENT_ONLY' if promising else 'PILOT_NOT_PROMISING',
        comparison_orientation='enabled_velocity_over_zero_input', new_cases=32, reused_reference_cases=32, cases=64, native_metrics_per_case=173, physical_primitives_per_case=5985, case_bindings=case_bindings,
        source_equal_weight_summaries=summaries, learning_gate=learning, prospective_ratios=ratios, all_terminal_adverse_case_differences=adverse,
        original_GPU_exit_verified=gpu_exit, original_E521_failures_unchanged=True, old_acceptance_bounds_applied=False,
        new_model_calls=0, new_GPU_calls=0, optimizer_updates=0, automatic_extension=False, default_promotion=False, peak_RSS_bytes=peak, seconds=time.monotonic()-began))


if __name__ == '__main__': main()
