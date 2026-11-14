"""Cross right-arm and complementary histories on the current 04000 E9 trajectory."""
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
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch

import psutil

from assets import c010_e9_rhand_history_mediation as mediation
from assets.c010_e9_tail_order_local import array_hash, file_hash, flags, host_resources, read_bound, require, save, set_flags, source_check
from utils.c010_es_owned_process import Identity, WindowsJob

pair, transfer, joint, C = mediation.pair, mediation.transfer, mediation.joint, mediation.C
ROOT, CASE = pair.ROOT, pair.CASE
OUT = ROOT/'logs/c010_fm_e9_rhand_history_arm_partition_LOCAL_20261112_v1'
PREVIOUS_SHA = '8c5defc16df7f7c6b2c271459cdefd427cf656c17de0b2496edcd126743c14b2'
MEDIATION_SHA = 'ab0a9435a8e27033334b9358dd146629f5a0feb803bb6d6e56d242b0da21297a'
ARMS = ('right_history', 'complement_history')
EXPECTED_FIELDS = 1200
entry_requirement = transfer.entry_requirement
RIGHT = slice(9,21)
FOCAL = dict(right_seam_jerk='native173/component_mse/gesture_jerk/seam/right_arm',
             right_seam_angle='native173/max_adjacent_angle_radians/seam/right_arm',
             left_later_jerk='segment_errors/gesture_jerk/later_30:60/left_arm',
             left_second_amplitude='world_hand_errors/pairwise_RMS_absolute_GT_error_cm/30:40/LeftHand')

def predecessor():
    state = mediation.OUT/'final_state.json'
    require(file_hash(state)==PREVIOUS_SHA and file_hash(mediation.__file__)==MEDIATION_SHA
            and file_hash(transfer.__file__)==mediation.current_run.factorial.GENERATOR_SHA,'Bound v839 and model recurrence')
    latest = joint.read(state)
    require(file_hash(ROOT/'paper-workbench/C010_CURRENT.md')==latest['current_sha256'],'Live v839 entry')
    v838 = mediation.bound_json(latest['source_state'])
    v837 = mediation.bound_json(v838['source_state'])
    v836 = mediation.bound_json(v837['source_state'])
    v835 = mediation.bound_json(v836['source_state'])
    v834 = mediation.bound_json(v835['source_state'])
    v833 = mediation.bound_json(v834['source_state'])
    return latest,v837,v833


def open_histories(info,np):
    latest,v837,v833 = predecessor()
    originals = mediation.bound_json(v833['new_capture_barrier'])
    changed = mediation.bound_json(v837['generation'])
    baseline_row, = [r for r in originals['receipts'] if r['arm']=='baseline']
    arm_row, = [r for r in changed['receipts'] if r['arm']==mediation.ARM]
    sha = info['proposed_contract']['conditions']['conditions_sha256']
    base = mediation.capture(joint.support.SOURCE,baseline_row,CASE,sha,np)
    arm = mediation.capture(mediation.current_run.factorial.OUT,arm_row,CASE,sha,np)
    require(np.array_equal(base[:,141:],arm[:,141:]),'Expression histories held exact')
    require(arm_row['draws'][1:]==baseline_row['draws'][1:],'Exact common suffix noise')
    oracle = np.load(read_bound(latest['diagnostic_capture_bindings']['04000']),allow_pickle=False)
    require(np.array_equal(oracle[:30],arm[:30]) and np.array_equal(oracle[30:],base[30:]),'Exact v839 carried diagonal')
    return dict(baseline=base, candidate=arm,oracle=oracle, arm_row=arm_row,latest=latest,v837=v837),arm[:30].copy()


def mixed_history(data,first,arm):
    baseline = data['baseline'][10:30]
    changed = first[10:30]
    if arm == ARMS[0]:
        mixed = baseline.copy()
        mixed[:,RIGHT] = changed[:,RIGHT]
    else:
        require(arm==ARMS[1],'Exact history arm')
        mixed = changed.copy()
        mixed[:,RIGHT] = baseline[:,RIGHT]
    return mixed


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
    features, condition_sha = pair.conditions(info, np)
    old, first = open_histories(info, np)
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
                pieces, noises = [first.copy()], []
                history = mixed_history(old, first, arm)
                claim = joint.read(OUT/'claim.json')
                require(array_hash(first)==claim['first_sha256'] and array_hash(history)==claim['history_sha256'][arm],'Bound first commit and mixed history')
                previous = None
                for window in range(1, 4):
                    seed = 1234 + window
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.default_generator.manual_seed(seed)
                    torch.cuda.manual_seed(seed)
                    context = torch.zeros((1, 34, 192), device=device)
                    mask = torch.zeros_like(context, dtype=torch.bool)
                    context[:, :20] = torch.from_numpy(history).to(device) if window == 1 else previous[:, 10:30]
                    mask[:, :20] = True
                    condition = dict(gt=context, outpainting_mask=mask)
                    to_gpu = lambda name: torch.from_numpy(features[name][window:window+1].copy()).to(device)
                    kwargs = dict(audio_emb=to_gpu('aud_feat'), length=torch.full((1,), 34, dtype=torch.long, device=device),
                                  person_id=torch.nn.functional.one_hot(to_gpu('id').long().reshape(-1), opt.speaker_dim).float(),
                                  add_cond={'pretrain_aud_feat': to_gpu('pretrain_aud_feat')}, y=condition, pe_type=opt.PE)
                    draws = []

                    def initial(*args, **kw):
                        draw = randn(*args, **kw)
                        sha = array_hash(draw)
                        draws.append(('A', sha, sha))
                        return draw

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
                    pair.require([list(x) for x in draws] == old['arm_row']['draws'][window], 'Exact carried suffix noise schedule')
                    noises.append(draws)
                    pieces.append(previous[0,20:30].cpu().numpy().copy())
                committed = np.concatenate(pieces)
                path = OUT / f'{arm}.npy'
                with path.open('xb') as stream:
                    np.save(stream, committed, allow_pickle=False)
                row = dict(arm=arm, case=CASE, fields=600, label_reads=0, draws=noises,
                           first_sha256=array_hash(first), second_window_history_sha256=array_hash(history),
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
    env = dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',NUMBA_CACHE_DIR=str(OUT/'numba'),OMP_NUM_THREADS='4' if stage=='generate' else '1')
    if stage == 'score':
        env['CUDA_VISIBLE_DEVICES'] = '-1'
    started = time.monotonic()
    seen = {}
    with closing(WindowsJob('Local\\C010ES_'+secrets.token_hex(24))) as job, (OUT/f'{stage}.log').open('xb') as log:
        child = subprocess.Popen([sys.executable,'-B','-m','assets.c010_e9_rhand_history_factorial',stage],cwd=ROOT,
                                 stdout=log,stderr=subprocess.STDOUT,env=env,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            job.attach(child)
            (OUT/f'{stage}.start').touch(exist_ok=False)
            while child.poll() is None:
                for pid in job.members()-seen.keys():
                    try:
                        seen[pid] = Identity.observe(pid)
                    except OSError:
                        pair.require(pid not in job.members(),'Owned identity unavailable')
                for identity in seen.values():
                    try:
                        if identity.alive():
                            pair.require(psutil.Process(identity.pid).memory_info().rss<=limits['rss_cap_bytes'],'Owned process RSS cap')
                    except psutil.NoSuchProcess:
                        pass
                pair.require(time.monotonic()-started<timeout,f'{stage} time cap')
                pair.require(sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=limits['output_cap_bytes'],'Output cap')
                time.sleep(.25)
        finally:
            if job.members():
                job.terminate()
            if child.poll() is None:
                child.kill()
            child.wait(timeout=10)
            gone = not job.members() and not any(i.alive() for i in seen.values())
            pair.save(OUT/f'{stage}_lifecycle.json',dict(exit_code=child.returncode,gone=gone,seconds=time.monotonic()-started,
                      identities=[vars(i) for i in seen.values()],kernel_members=sorted(job.members())))
        pair.require(gone and child.returncode==0,f'{stage} native exit {child.returncode}')


def score(info):
    import numpy as np
    from utils import c010_arm_screen_metrics as metric

    old,first = open_histories(info,np)
    record = joint.read(OUT/'generation_complete.json')
    life = joint.read(OUT/'generate_lifecycle.json')
    require(life['exit_code']==0 and life['gone'] and record['fields']==EXPECTED_FIELDS and record['label_reads']==0
            and tuple(row['arm'] for row in record['receipts'])==ARMS,'Two completed new captures and native exit before labels')
    claim = joint.read(OUT/'claim.json')
    by_name = {}
    for row in record['receipts']:
        arm = row['arm']
        require(row['case']==CASE and row['fields']==600 and row['label_reads']==0 and row['draws']==old['arm_row']['draws'][1:]
                and row['conditions_sha256']==old['arm_row']['conditions_sha256'] and row['first_sha256']==claim['first_sha256']
                and row['second_window_history_sha256']==claim['history_sha256'][arm],'Bound generation and history receipts')
        path = OUT/f'{arm}.npy'
        require(file_hash(path)==row['file_sha256'],'Exact new capture file')
        value = np.load(path,allow_pickle=False)
        require(value.dtype==np.float32 and value.shape==(60,192) and np.isfinite(value).all()
                and array_hash(value)==row['committed_sha256'] and np.array_equal(value[:30],first),'Exact first commit and capture array')
        by_name[arm] = value
    inputs = info['source_inputs']
    read_bound(inputs['metric_producer'])
    source = mediation.bound_json(info['proposed_contract']['source_binding'])
    registry = mediation.bound_json(inputs['source_registry'])
    source_row = next(r for r in registry['sources'] if r['source_key']==C.case_by_id(CASE)['source_key'])
    require(source_row['source']==source and source_row['cache_id']==C.VAL_CACHE_ID,'Bound 04000 source')
    with np.load(read_bound(inputs['loss_labels']),allow_pickle=False) as pack:
        target,stats = C._target({key:pack[key] for key in pack.files},CASE)
    stats = {key:value.copy() for key,value in stats.items()}
    deps = metric._dependencies()
    joints = deps['groups'](deps['names'])[0]['right_arm']
    require(tuple(3*i+k for i in joints for k in range(3))==tuple(range(RIGHT.start,RIGHT.stop)),'Original right-arm support')
    past = mediation.bound_json(old['v837']['metrics'])['packets']
    original_base = past['c00']
    original_oracle = mediation.bound_json(old['latest']['result'])['results']['04000']['oracle_packet']
    packets = dict(c00=original_oracle,c11=past['c10'])
    for cell,arm in zip(('c10','c01'),ARMS):
        packets[cell] = metric.produce(by_name[arm],target,stats,source,
            conditions_sha256=old['arm_row']['conditions_sha256'],noise_sha256=C.digest(old['arm_row']['draws']))
    require(len({packet['target_sha256'] for packet in [*packets.values(),original_base]})==1,'Same label and source target')
    coefficients = mediation.current_run.factorial.COEFFICIENTS
    coefficients = {name.replace('rhand','right'):weights for name,weights in coefficients.items()}
    cells = {cell:mediation.flatten(packet) for cell,packet in packets.items()}
    base = mediation.flatten(original_base)
    require(all(len(x)==289 and x.keys()==base.keys() for x in cells.values()),'All 289 fields in four cells')
    contrasts = {name:{field:sum(weight*cells[cell][field] for cell,weight in weights.items()) for field in base}
                 for name,weights in coefficients.items()}
    versus_base = {cell:{field:row[field]-base[field] for field in base} for cell,row in cells.items()}
    mechanism = {}
    cell_motion = dict(c00=old['oracle'],c11=old['candidate'],c10=by_name[ARMS[0]],c01=by_name[ARMS[1]])
    for cell,motion in cell_motion.items():
        values = dict(baseline=old['baseline'],candidate=motion,oracle=old['oracle'])
        scores = dict(baseline=original_base,candidate=packets[cell],oracle=packets['c00'])
        derivative,angles = mediation.derivative_support(values,target,stats,deps,metric,scores)
        left = derivative['left_arm']['total']
        mechanism[cell] = dict(left_first_seam_jerk=left['first_cross_seam'],left_inside_suffix_jerk=left['inside_suffix'],
                               **{name:versus_base[cell][field] for name,field in FOCAL.items()},right_seam_angles=angles['candidate'],
                               face_exact=bool(np.array_equal(motion[:,141:],old['baseline'][:,141:])))
        for field in base:
            if field.startswith('segment_errors/') and '/first_0:30/' in field:
                joint.support.require_close(cells[cell][field],cells['c11'][field],'Identical first-segment metric')
    right = mechanism['c10']
    tests = dict(right_seam_gt_jerk_preserved=right['right_seam_jerk']<0,
                 left_cross_seam_not_regressed=right['left_first_seam_jerk']<=0,
                 left_second_amplitude_not_regressed=right['left_second_amplitude']<=0)
    require(not deps['torch'].cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU-only score')
    counts = lambda rows:{k:dict(decreased=sum(x<0 for x in row.values()),increased=sum(x>0 for x in row.values()),
                                equal=sum(x==0 for x in row.values())) for k,row in rows.items()}
    save(OUT/'metrics.json',dict(packets=packets,cost_contrasts=contrasts,versus_unperturbed_baseline=versus_base,
              contrast_counts=counts(contrasts),versus_baseline_counts=counts(versus_base),mechanism=mechanism,tests=tests,
              label_pack_loads=1,historical_capture_reads=0,naturalness='UNKNOWN',coordination='UNKNOWN'))


def owner(info):
    import numpy as np

    old,first = open_histories(info,np)
    limits = info['proposed_contract']['limits']
    require(socket.gethostname().upper()=='DESKTOP-UKAG9BA' and Path.cwd().resolve()==ROOT,'Bound local execution')
    host_resources(limits,psutil)
    gpu = int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
             text=True,timeout=8,creationflags=subprocess.CREATE_NO_WINDOW).strip())
    available = psutil.virtual_memory().available
    require(gpu>=limits['free_gpu_floor_MiB'] and available>=entry_requirement(info),'Live resource admission')
    OUT.mkdir(exist_ok=False)
    started = time.monotonic()
    save(OUT/'claim.json',dict(owner=vars(Identity.observe(os.getpid())),runner_sha256=file_hash(__file__),
         source_sha256=PREVIOUS_SHA,prior_stop=old['latest']['prior_stop'],case=CASE,first_sha256=array_hash(first),
         history_sha256={arm:array_hash(mixed_history(old,first,arm)) for arm in ARMS},right_channels=[RIGHT.start,RIGHT.stop],
         entry_window_index=1,history_frame_indices=[10,30],later_own_history=True,new_field_calls=EXPECTED_FIELDS,
         new_windows_per_arm=3,rk4_steps=50,carried_cells=['baseline_full_history_oracle','rhand_own_history'],
         tests=['Right-only history retains negative right seam GT jerk cost vs original baseline',
                'Right-only history does not worsen left-arm first seam GT jerk or second-window left hand amplitude'],
         original_costs_per_contrast=289,limits=limits,available_ram_bytes=available,free_gpu_MiB=gpu,
         old_budget_reused=False,stop='First bound mismatch; no retry',retry=False))
    try:
        launch('generate',limits['worker_seconds'],limits)
        launch('score',min(limits['cpu_score_seconds'],limits['owner_seconds']-(time.monotonic()-started)),limits)
    except BaseException as exc:
        save(OUT/'STOP.json',dict(reason=str(exc),seconds=time.monotonic()-started,retry=False))
        raise
    save(OUT/'completion.json',dict(status='COMPLETE_HISTORY_FACTORIAL',seconds=time.monotonic()-started,
         metrics_sha256=file_hash(OUT/'metrics.json'),model_calls=EXPECTED_FIELDS,updates=0,transfers=0))


def fixture(info):
    import numpy as np
    from utils import c010_arm_screen_metrics as metric

    old,first = open_histories(info,np)
    deps = metric._dependencies()
    ids = deps['groups'](deps['names'])[0]['right_arm']
    require(tuple(3*i+k for i in ids for k in range(3))==tuple(range(RIGHT.start,RIGHT.stop)),'Original exact right-arm channels')
    a,b = (mixed_history(old,first,arm) for arm in ARMS)
    mask = np.ones(192,dtype=bool); mask[RIGHT] = False
    require(np.array_equal(a[:,RIGHT],first[10:30,RIGHT]) and np.array_equal(a[:,mask],old['baseline'][10:30,mask])
            and np.array_equal(b[:,RIGHT],old['baseline'][10:30,RIGHT]) and np.array_equal(b[:,mask],first[10:30,mask]),
            'Exact reciprocal second-window history tensors')
    print(json.dumps(dict(fixture='PASS',history_sha256=[array_hash(a),array_hash(b)],model_calls=0,label_reads=0)))


if __name__=='__main__':
    stage, = sys.argv[1:]
    info = pair.admission()
    if stage in ('generate','score'):
        end = time.monotonic()+12
        while not (OUT/f'{stage}.start').is_file():
            require(time.monotonic()<end,'Owner start gate timeout')
            time.sleep(.05)
        claim = joint.read(OUT/'claim.json')
        require(Identity(**claim['owner']).alive() and claim['runner_sha256']==file_hash(__file__),'Bound owner')
    dict(owner=owner,fixture=fixture,generate=generate,score=score)[stage](info)
