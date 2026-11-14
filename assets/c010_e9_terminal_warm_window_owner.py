"""Own the three E9 first-warm-window arms and gate scoring on complete receipts."""
import gc
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from contextlib import closing
from types import SimpleNamespace

from assets import c010_e9_terminal_warm_window_cost_boundary as cost
from utils import c010_es_owned_process as owned


warm = cost.warm
pair, med, joint = warm.pair, warm.med, warm.joint
ROOT, CURRENT = warm.ROOT, warm.CURRENT
pending = warm.view.dual.attention.pending
SOURCE = cost.OUT / 'final_state.json'
SOURCE_SHA = '36de21e7d4a3db27cae36bb0a56b5fe8b49f9ea58c35c45cfa7fa10996152a4d'
COST_SHA = 'f01d65fa5ef05635a11f90c77341de3b206308838999f5dd243d22eb852a39e0'
OUT = ROOT / 'logs/c010_fm_e9_terminal_warm_window_owner_LOCAL_20261112_v1'
REAL = ROOT / 'logs/c010_fm_e9_terminal_warm_window_run_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_TERMINAL_WARM_WINDOW_OWNED_ENTRY'


def bindings():
    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(cost.__file__) == COST_SHA, 'Bound v861 and scorer')
    latest = joint.read(SOURCE)
    pair.read_bound(latest['prior_stop'])
    v860 = med.bound_json(latest['source_state'])
    pair.require(med.bound_json(v860['claim'])['implementation_sha256'] == pair.file_hash(warm.__file__)
                 and pair.file_hash(warm.view.__file__) == warm.VIEW_SHA, 'Bound generator and model view')
    states = {861:latest, 860:v860}
    for version in range(859, 832, -1):
        states[version] = med.bound_json(states[version+1]['source_state'])
    return pair.admission(), states


def persist(folder, name, array, *, fields, draws, history_sha, np):
    path = folder / (name + '.npy')
    with path.open('xb') as stream:
        np.save(stream, array, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    row = dict(arm=name, fields=fields, draws=draws, history_sha256=history_sha, label_reads=0,
               file_sha256=pair.file_hash(path), array_sha256=pair.array_hash(array))
    owned.bounded_json(folder / (name + '.json'), row)
    return row


def verified_captures(folder, history, draws, np):
    """Complete the barrier before any caller opens the label pack."""
    barrier = joint.read(folder / 'generation_complete.json')
    pair.require(barrier['fields'] == len(warm.NEW_ARMS)*warm.FIELDS and barrier['label_reads'] == 0
                 and [row['arm'] for row in barrier['arms']] == list(warm.NEW_ARMS), 'All three generation receipts before scoring')
    result = {}
    for row in barrier['arms']:
        name = row['arm']
        path = folder / (name + '.npy')
        pair.require(joint.read(folder/(name+'.json')) == row and row['fields'] == warm.FIELDS and row['draws'] == draws
                     and row['label_reads'] == 0 and row['history_sha256'] == pair.array_hash(history)
                     and row['file_sha256'] == pair.file_hash(path), 'Exact capture receipt, noise and SHA')
        value = np.load(path, allow_pickle=False)
        pair.require(value.shape == warm.view.SHAPE and value.dtype == np.float32 and np.isfinite(value).all()
                     and np.array_equal(value[0, :20], history) and pair.array_hash(value) == row['array_sha256'], 'Complete window and hard endpoint')
        result[name] = value
    return result


def load_encoder(info, device, torch, check_resources):
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves

    config = json.loads(pair.read_bound(info['source_inputs']['original_config']).read_text('utf8'))
    pair.require(config['fm_transition_blend'] == config['fm_rotation_speed_limit_deg'] == config['fm_rotation_smoothing_strength'] == 0,
                 'Original E9 solver without post-repair')
    path = pair.read_bound(info['source_inputs']['parent'])
    model_hash = pair.source_check(info, torch)
    route_dataset_leaves()
    from models.flow_matching import FlowMatching
    from models.transformer import UniDiffuser

    opt = SimpleNamespace(**dict(config, device=device, mode='test', mean_pose_path=None))
    with torch.device('meta'):
        model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim, aud_latent_dim=opt.audio_latent_dim,
                           style_dim=opt.style_dim, num_frames=opt.n_poses, num_layers=opt.num_layers, latent_dim=opt.latent_dim,
                           no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
    signature, aliases = pending.meta.schema(model)
    verified = pending.meta_identity()
    pair.require(pair.C.digest(signature) == verified['tensor_schema_sha256'] and aliases == verified['alias_groups']
                 and all(t.is_meta for t in model.state_dict().values()), 'Original E9 meta schema')
    state = torch.load(str(path), map_location='cpu', mmap=True, weights_only=False)
    pair.require((state['ep'], state['total_it']) == (9,3010), 'Exact E9 checkpoint')
    model.load_state_dict(state['encoder'], strict=True, assign=True)
    del state
    cpu_sha = model_hash(model.state_dict())
    pair.require(cpu_sha == verified['cpu_sha256'] == info['proposed_contract']['parent_model_state_sha256'], 'Exact CPU state')
    check_resources()
    model.eval().requires_grad_(False).to(device)
    cuda_sha = model_hash(model.state_dict())
    pair.require(pending.meta.schema(model) == (signature,aliases) and cuda_sha == verified['cuda_sha256'], 'Exact CUDA state')
    check_resources()
    return model, FlowMatching(opt), config, dict(cpu_sha256=cpu_sha,cuda_sha256=cuda_sha)


def generate(folder, info, states, token):
    import numpy as np
    import psutil
    import torch

    limits = info['proposed_contract']['limits']
    started = time.monotonic()
    device = torch.device('cuda:0')
    pair.require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.mem_get_info(device)[0]
                 >= limits['free_gpu_floor_MiB'] * (1 << 20), 'Original CUDA admission')
    process = psutil.Process()
    calls = 0
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device)
    before_flags = pair.flags(torch)

    def check_resources():
        pair.host_resources(limits, psutil)
        pair.require(time.monotonic()-started < limits['worker_seconds'] and time.monotonic() < token['worker_deadline']
                     and process.memory_info().rss <= limits['rss_cap_bytes']
                     and torch.cuda.max_memory_allocated(device) <= limits['gpu_allocated_cap_bytes']
                     and torch.cuda.max_memory_reserved(device) <= limits['gpu_reserved_cap_bytes'], 'Original resource and time limits')

    def field_guard(_):
        nonlocal calls
        calls += 1
        pair.require(calls <= len(warm.NEW_ARMS)*warm.FIELDS, 'Aggregate field cap')
        check_resources()

    model = None
    try:
        check_resources()
        pair.require(psutil.virtual_memory().available >= pending.entry_requirement(info), 'Original worker entry RAM')
        history, reference, _, features, receipt = warm.verified_inputs(info, states, np)
        pair.set_flags(torch, (4, True, False, False, True, False, False))
        torch.cuda.set_per_process_memory_fraction(limits['gpu_reserved_cap_bytes']/torch.cuda.get_device_properties(device).total_memory, device)
        model, sampler, config, model_receipt = load_encoder(info, device, torch, check_resources)
        owned.bounded_json(folder/'loader_identity.json', model_receipt)
        draws = warm.recorded_draws(torch, device, receipt['draws'][0])
        condition, kwargs = warm.make_inputs(history, features, config, torch, device)
        ref = torch.from_numpy(reference[None].copy()).to(device)
        rows = []
        for name in warm.NEW_ARMS:
            output, fields = warm.sample_window(sampler, model, name=name, condition=condition, kwargs=kwargs, reference=ref,
                                                draws=draws, device=device, field_guard=field_guard)
            check_resources()
            rows.append(persist(folder,name,output.cpu().numpy().copy(), fields=fields,draws=receipt['draws'][0],
                                history_sha=pair.array_hash(history),np=np))
        owned.bounded_json(folder/'generation_complete.json', dict(fields=calls,arms=rows,label_reads=0))
    finally:
        model = None
        gc.collect()
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng, device)
        pair.set_flags(torch,before_flags)
        owned.bounded_json(folder/'generation_exit.json',dict(fields=calls,label_reads=0,seconds=time.monotonic()-started,
                           rng_restored=torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state(device)),
                           flags_restored=before_flags==pair.flags(torch)))


def score(folder, info, states):
    import numpy as np

    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from utils import c010_arm_screen_metrics as metric

    started = time.monotonic()
    history, _, anchor, _, receipt = warm.verified_inputs(info,states,np)
    exit_row = joint.read(folder/'generation_exit.json')
    pair.require(exit_row['fields'] == 600 and exit_row['rng_restored'] and exit_row['flags_restored'], 'Clean completed generation exit')
    captures = verified_captures(folder,history,receipt['draws'][0],np)
    target_sha = med.bound_json(states[839]['result'])['results']['04000']['oracle_packet']['target_sha256']
    with np.load(pair.read_bound(info['source_inputs']['loss_labels']),allow_pickle=False) as package:
        labels = {key:package[key] for key in package.files}
    target, stats = med.C._target(labels,pair.CASE)
    inputs = dict(target=target,statistics=stats,skeleton=med.bound_json(info['proposed_contract']['source_binding']),
                  receipt=receipt,target_sha256=target_sha,metric=metric)
    base = cost.score_motion(anchor, **inputs)
    rows = {name:cost.score_window(anchor,capture,history,**inputs) for name,capture in captures.items()}
    contrasts = {name:cost.comparison(value,base) for name,value in rows.items()}
    dual = contrasts['dual_view']
    left = dual['derivative']['gesture_3']['left_arm']['warm_mean_delta']
    right = dual['derivative']['gesture_3']['right_arm']['warm_mean_delta']
    amp = dual['warm_wrist_amplitude_error']
    passes = left < 0 and amp['Left'] < 0 and max(right, amp['Right'],dual['warm_pose']['right_arm'],
                                                 dual['seam_max_angles']['30']['right_arm']) <= 0
    pair.require(time.monotonic()-started < info['proposed_contract']['limits']['cpu_score_seconds'], 'Original scoring time limit')
    owned.bounded_json(folder/'metrics.json',dict(baseline=base,scores=rows,comparisons=contrasts,passes=passes,
        label_pack_loads=1,quality_rows=3*289,training_steps=0,naturalness='UNKNOWN',coordination='UNKNOWN'))


def synthetic_stage(folder, stage):
    import numpy as np

    history = np.zeros((20,192),dtype=np.float32)
    draws = ['synthetic-A','synthetic-B']
    if stage == 'worker':
        rows = [persist(folder,name,np.full(warm.view.SHAPE,0,dtype=np.float32),fields=warm.FIELDS,draws=draws,
                        history_sha=pair.array_hash(history),np=np) for name in warm.NEW_ARMS]
        owned.bounded_json(folder/'generation_complete.json',dict(fields=600,label_reads=0,arms=rows))
    else:
        owned.bounded_json(folder/'fixture_score.json',dict(arms=list(verified_captures(folder,history,draws,np)),label_reads=0))


def run_owned(folder, info, fixture):
    limits = info['proposed_contract']['limits']
    owner_seconds = 60 if fixture else limits['owner_seconds']
    folder.mkdir(exist_ok=False)
    token = owned.make_token(folder,dict(protocol_sha256=pair.file_hash(__file__),limits=dict(worker_seconds=owner_seconds,
        watchdog_seconds=owner_seconds,owner_seconds=owner_seconds,worker_RSS_bytes=limits['rss_cap_bytes'],
        output_bytes=limits['output_cap_bytes'],log_bytes=limits['output_cap_bytes'])))
    token_path = folder/'owner_token_v1.json'
    owned.bounded_json(token_path,token)
    token_sha = pair.file_hash(token_path)
    with closing(owned.WindowsJob(token['job_name'])) as job:
        try:
            for stage in ('worker','scorer'):
                cap = limits['worker_seconds'] if stage == 'worker' else limits['cpu_score_seconds']
                deadline = min(token['owner_deadline'],time.monotonic()+cap)
                guard = owned.ResourceGuard(dict(token,worker_deadline=deadline,watchdog_deadline=deadline),job)
                command = owned.python_command(__file__,[stage,str(token_path),token_sha,'fixture' if fixture else 'real'],
                                               venv_root=ROOT/'.venv')
                owned.supervise_stage(command,stage,token,token_path,job,cwd=ROOT,guard=guard)
        except BaseException as exc:
            owned.bounded_json(folder/'STOP',dict(reason=str(exc),retry=False))
            raise


def fixture(info):
    import numpy as np

    OUT.mkdir(exist_ok=False)
    owned.bounded_json(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        hypothesis='Two owned synthetic stages complete and a partial generation manifest fails the scoring barrier.',
        fixture_time_cap_seconds=60,fixture_arms=3,full_model_calls=0,label_reads=0,training_steps=0,
        stop='Do not score after a failed generation or incomplete barrier. No automatic retry.'))
    folder = OUT/'owned_fixture'
    run_owned(folder,info,True)
    pair.require(joint.read(folder/'fixture_score.json')['arms'] == list(warm.NEW_ARMS), 'Owned fixture reaches score barrier')
    for stage in ('worker','scorer'):
        row = joint.read(folder/(stage+'_owner_receipt_v1.json'))
        pair.require(row['return_code'] == 0 and row['kernel_job_remaining'] == [], 'Owned fixture exits and reaps both children')
    empty = OUT/'missing_capture_fixture'
    empty.mkdir(exist_ok=False)
    owned.bounded_json(empty/'generation_complete.json',dict(fields=400,label_reads=0,arms=[]))
    try:
        verified_captures(empty,np.zeros((20,192),dtype=np.float32),[],np)
    except ValueError:
        pass
    else:
        raise ValueError('Partial fixture incorrectly opened the score barrier')
    owned.bounded_json(OUT/'result.json',dict(status='COMPLETE_TERMINAL_WARM_WINDOW_OWNED_FIXTURE',owned_stages=2,
        partial_rejected=True,fixture_arms=3,full_model_calls=0,label_reads=0,training_steps=0,quality_rows=0,transfer_bytes=0))


def main():
    stage, *args = sys.argv[1:]
    if stage in ('worker','scorer'):
        token_path, token_sha, mode = args
        token = owned.await_release(token_path,token_sha,stage)
        pair.require(token['protocol_sha256'] == pair.file_hash(__file__) and mode in ('fixture','real'), 'Bound owned child')
        folder = Path(token['output_dir'])
        if mode == 'fixture':
            synthetic_stage(folder,stage)
        else:
            info, states = bindings()
            if stage == 'worker':
                generate(folder,info,states,token)
            else:
                score(folder,info,states)
        return
    pair.require(not args and socket.gethostname().upper() == 'DESKTOP-UKAG9BA' and Path.cwd().resolve() == ROOT, 'Bound local entry')
    info, states = bindings()
    if stage == 'fixture':
        pair.require(states[861]['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == states[861]['current_sha256'], 'Live v861 fixture entry')
        fixture(info)
    elif stage == 'owner':
        import psutil

        ready = joint.read(OUT/'final_state.json')
        pair.require(ready['current_sha256'] == pair.file_hash(CURRENT) and ready['runner_sha256'] == pair.file_hash(__file__), 'Bound ready entry')
        pair.read_bound(ready['result'])
        limits = info['proposed_contract']['limits']
        gpu = int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                                          text=True,timeout=8).strip())
        pair.require(psutil.virtual_memory().available >= pending.entry_requirement(info)
                     and gpu >= limits['free_gpu_floor_MiB'], 'Original live entry resources')
        run_owned(REAL,info,False)
    else:
        raise ValueError('Expected fixture or owner')


if __name__ == '__main__':
    main()
