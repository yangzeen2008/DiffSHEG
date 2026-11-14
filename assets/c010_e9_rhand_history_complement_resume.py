"""Finish only the missing E9 history arm with durable window checkpoints."""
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
from assets import c010_e9_rhand_history_factorial as history
from assets import c010_e9_meta_assign_headroom as meta
from assets import c010_e9_history_prefix_path_isolation as interface
from assets import c010_e9_rhand_history_meta_reentry as prior_run
from assets.c010_e9_tail_order_local import array_hash, file_hash, flags, host_resources, read_bound, require, save, set_flags, source_check
from utils.c010_es_owned_process import Identity, WindowsJob

pair, transfer, joint, C = mediation.pair, mediation.transfer, mediation.joint, mediation.C
ROOT, CASE = pair.ROOT, pair.CASE
RUN = ROOT/'logs/c010_fm_e9_history_complement_only_LOCAL_20261112_v1'
OUT = RUN/'attempt_01'
READY = ROOT/'logs/c010_fm_e9_history_complement_ready_LOCAL_20261112_v1/final_state.json'
SOURCE_SHA = 'c869a37d223e0db86848fe2cba4c98c7d33188a2caeee1493664d72cfe01ea06'
PARTIAL_RUN_SHA = 'c5dc37eefc39b971fa7615a7ecded1c1dcfd9a91c5f228187b88d9462fcd7e90'
PRIOR_RUNNER_SHA = 'adcc4450df98656ae6582010527a260b974f71172c2aafcf8170c33994d23471'
ARMS = history.ARMS
ARM = ARMS[1]
FIELD_CAP = 600
entry_requirement = transfer.entry_requirement
mixed_history = history.mixed_history

def predecessor_states():
    source_path = interface.OUT/'final_state.json'
    require(file_hash(source_path)==SOURCE_SHA and file_hash(prior_run.__file__)==PRIOR_RUNNER_SHA,'Bound v847 and v845 source')
    v847 = joint.read(source_path)
    current = file_hash(ROOT/'paper-workbench/C010_CURRENT.md')
    if current != v847['current_sha256']:
        ready = joint.read(READY)
        require(ready['current_sha256']==current and ready['source_state']['sha256']==SOURCE_SHA
                and ready['ready_runner_sha256']==file_hash(__file__),'Bound current deferred entry')
    v846 = mediation.bound_json(v847['source_state'])
    require(v846['source_state']['sha256']==PARTIAL_RUN_SHA,'Original stopped experiment binding')
    v845 = mediation.bound_json(v846['source_state'])
    read_bound(v845['stop'])
    v844 = mediation.bound_json(v845['source_state']); v843 = mediation.bound_json(v844['source_state'])
    v842 = mediation.bound_json(v843['source_state']); v841 = mediation.bound_json(v842['source_state'])
    v840 = mediation.bound_json(v841['source_state']); v839 = mediation.bound_json(v840['source_state'])
    v838 = mediation.bound_json(v839['source_state']); v837 = mediation.bound_json(v838['source_state'])
    v836 = mediation.bound_json(v837['source_state']); v835 = mediation.bound_json(v836['source_state'])
    v834 = mediation.bound_json(v835['source_state']); v833 = mediation.bound_json(v834['source_state'])
    return v845,v841,v840,(v839,v837,v833)


def meta_identity():
    return predecessor_states()[1]['identity']


def open_histories(info,np):
    with patch.object(history,'predecessor',lambda:predecessor_states()[3]):
        return history.open_histories(info,np)


def checked_windows(folder,np,expected_draws,initial_history):
    complete = []
    for index in (1,2,3):
        data,receipt = folder/f'window_{index}.npy',folder/f'window_{index}.json'
        require(data.exists()==receipt.exists(),'Incomplete window artifact requires audit')
        if not receipt.exists():
            continue
        require(index==len(complete)+1,'Durable windows must be contiguous')
        row = joint.read(receipt)
        require(row['window']==index and row['draws']==expected_draws[index-1] and row['field_calls']==200
                and row['file_sha256']==file_hash(data),'Exact durable window receipt and noise')
        array = np.load(data,allow_pickle=False)
        anchor = complete[-1][0][0,10:30] if complete else initial_history
        require(array.shape==(1,34,192) and array.dtype==np.float32 and np.isfinite(array).all()
                and array_hash(array)==row['array_sha256'] and np.array_equal(array[0,:20],anchor),'Exact durable bridge')
        complete.append((array,row))
    return complete


def persist_window(folder,index,value,draws):
    path = folder/f'window_{index}.npy'
    import numpy as np
    with path.open('xb') as stream:
        np.save(stream,value,allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    row = dict(window=index,draws=draws,field_calls=200,file_sha256=file_hash(path),array_sha256=array_hash(value))
    with (folder/f'window_{index}.json').open('x',encoding='utf8') as stream:
        json.dump(row,stream,sort_keys=True,allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    return row


def remaining_calls(spent,complete_windows):
    remaining = FIELD_CAP-spent
    require(remaining==200*(3-complete_windows) and remaining>0,'Previous work consumed beyond durable windows or generation already complete')
    return remaining


def generate(info):
    import psutil
    limits = info['proposed_contract']['limits']
    process = psutil.Process()
    claim = joint.read(OUT/'claim.json')
    expected_calls = claim['remaining_field_calls']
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
        require(calls <= expected_calls, 'Field calls exceed frozen ceiling')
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
        with torch.device('meta'):
            model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                               aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
                               num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip,
                               no_eff=opt.no_eff, pe_type=opt.PE)
        signature, aliases = meta.schema(model)
        verified = meta_identity()
        require(pair.C.digest(signature) == verified['tensor_schema_sha256'] and aliases == verified['alias_groups']
                and all(t.is_meta for t in model.state_dict().values()), 'v841 exact tensor schema')
        mark('meta_model_init')
        state = torch.load(str(ckpt), map_location='cpu', mmap=True, weights_only=False)
        require((state['ep'], state['total_it']) == (9, 3010), 'Original E9 epoch and iteration')
        model.load_state_dict(state['encoder'], strict=True, assign=True)
        del state
        mark('strict_encoder_assigned')
        require(meta.schema(model) == (signature, aliases) and all(t.device.type == 'cpu' for t in model.state_dict().values()),
                'Strict CPU assignment and tensor identity')
        cpu_sha = model_hash(model.state_dict())
        require(cpu_sha == info['proposed_contract']['parent_model_state_sha256'] == verified['cpu_sha256'], 'E9 CPU encoder state SHA')
        mark('cpu_encoder_digest')
        model.eval().requires_grad_(False).to(device)
        require(meta.schema(model) == (signature, aliases) and all(t.device == device for t in model.state_dict().values()), 'CUDA tensor schema')
        cuda_sha = model_hash(model.state_dict())
        require(cuda_sha == verified['cuda_sha256'], 'E9 CUDA encoder state SHA')
        save(OUT/'loader_identity.json', dict(cpu_sha256=cpu_sha,cuda_sha256=cuda_sha,tensor_schema_sha256=pair.C.digest(signature),loader='meta_mmap_assign'))
        require(torch.cuda.max_memory_allocated(device) <= limits['gpu_allocated_cap_bytes']
                and torch.cuda.max_memory_reserved(device) <= limits['gpu_reserved_cap_bytes'], 'Model-load CUDA caps')
        mark('encoder_cuda_resident')
        sampler = FlowMatching(opt)
        require(sampler.use_rk4 and sampler.sample_steps == 50 and sampler.prefix_condition, 'Original RK4/50 and prefix')
        hook = model.register_forward_pre_hook(field_check)
        randn, randn_like = torch.randn, torch.randn_like
        with torch.no_grad():
            for arm in (ARM,):
                started = time.monotonic()
                torch.cuda.reset_peak_memory_stats(device)
                history = mixed_history(old,first,arm)
                saved = checked_windows(RUN/'windows',np,old['arm_row']['draws'][1:],history)
                require(len(saved)==claim['completed_at_entry'],'No concurrent window mutation')
                pieces = [first.copy()]+[window[0,20:30] for window,_ in saved]
                noises = [row['draws'] for _,row in saved]
                claim = joint.read(OUT/'claim.json')
                require(array_hash(first)==claim['first_sha256'] and array_hash(history)==claim['history_sha256'][arm],'Bound first commit and mixed history')
                previous = torch.from_numpy(saved[-1][0]).to(device) if saved else None
                for window in range(len(saved)+1, 4):
                    mark(f'window_{window}_entry')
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
                    window_array = previous.cpu().numpy().copy()
                    row = persist_window(RUN/'windows',window,window_array,[list(d) for d in draws])
                    noises.append(row['draws'])
                    pieces.append(window_array[0,20:30])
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
    require(calls == expected_calls and rng_ok and flags(torch) == before_flags, 'Exact calls and worker-local restoration')
    save(OUT / 'complement_complete.json', dict(fields=FIELD_CAP, new_fields=calls, receipts=receipts, label_reads=0))


def launch(stage, timeout, limits):
    env = dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',NUMBA_CACHE_DIR=str(OUT/'numba'),OMP_NUM_THREADS='4' if stage=='generate' else '1')
    env['C010_COMPLEMENT_ATTEMPT'] = OUT.name
    if stage == 'score':
        env['CUDA_VISIBLE_DEVICES'] = '-1'
    started = time.monotonic()
    seen = {}
    with closing(WindowsJob('Local\\C010ES_'+secrets.token_hex(24))) as job, (OUT/f'{stage}.log').open('xb') as log:
        child = subprocess.Popen([sys.executable,'-B','-m','assets.c010_e9_rhand_history_complement_resume',stage],cwd=ROOT,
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

    partial = predecessor_states()[0]
    right = mediation.bound_json(partial['right_history_receipt'])
    source = read_bound(partial['right_history_capture'])
    require(file_hash(source)==right['file_sha256'] and right['fields']==600 and right['arm']==ARMS[0], 'Bound carried right arm')
    new = joint.read(OUT/'complement_complete.json')
    complement, = new['receipts']
    require(new['fields']==600 and new['label_reads']==0 and complement['arm']==ARM and complement['fields']==600,
            'Full complementary evidence before assembly')
    old,first = open_histories(info,np)
    durable = checked_windows(RUN/'windows',np,old['arm_row']['draws'][1:],mixed_history(old,first,ARM))
    require(len(durable)==3 and complement['draws']==[row['draws'] for _,row in durable], 'All three durable checkpoints')
    output = np.concatenate([first]+[window[0,20:30] for window,_ in durable])
    require(array_hash(output)==complement['committed_sha256'], 'Exact reassembled complement')
    with (OUT/f'{ARMS[0]}.npy').open('xb') as stream:
        stream.write(source.read_bytes())
    require(file_hash(OUT/f'{ARMS[0]}.npy')==right['file_sha256'],'Exact carried bytes')
    save(OUT/'generation_complete.json',dict(fields=1200,new_fields=new['new_fields'],label_reads=0,
         receipts=[right,complement],carried_right_source=partial['right_history_capture'],
         cumulative_new_complement_fields=600,carried_right_from_original_worker=True))
    with patch.multiple(history,OUT=OUT,predecessor=lambda:predecessor_states()[3]):
        history.score(info)


def owner(info, resume=False):
    global OUT
    import numpy as np

    partial,_,initial,_ = predecessor_states()
    old,first = open_histories(info,np)
    frozen = mediation.bound_json(initial['claim'])
    histories = {arm:array_hash(mixed_history(old,first,arm)) for arm in ARMS}
    require(histories==frozen['history_sha256'] and array_hash(first)==frozen['first_sha256'],'Original v840 histories')
    limits = info['proposed_contract']['limits']
    require(socket.gethostname().upper()=='DESKTOP-UKAG9BA' and Path.cwd().resolve()==ROOT,'Bound local execution')
    host_resources(limits,psutil)
    gpu = int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
             text=True,timeout=8,creationflags=subprocess.CREATE_NO_WINDOW).strip())
    available, floor = psutil.virtual_memory().available,entry_requirement(info)
    require(gpu>=limits['free_gpu_floor_MiB'] and available>=floor,
            f'Live resource admission: RAM {available}/{floor} bytes, CUDA {gpu}/{limits["free_gpu_floor_MiB"]} MiB')
    contract = dict(first_sha256=array_hash(first),history_sha256=histories,case=CASE,new_field_cap=FIELD_CAP,
                    original_partial=PARTIAL_RUN_SHA,carried_right=partial['right_history_capture'],
                    missing_arm=ARM,windows=[1,2,3],steps_each=50,all_original_costs_per_contrast=289,
                    limits=limits,old_budget_reused=False,retry_automatically=False,
                    resume_rule='New owner may resume contiguous windows only if all previously spent calls are durable; aggregate cap 600.')
    if resume:
        require(joint.read(RUN/'contract.json')==contract,'Same frozen resumed contract')
    else:
        RUN.mkdir(exist_ok=False)
        (RUN/'windows').mkdir()
        save(RUN/'contract.json',contract)
    completed = checked_windows(RUN/'windows',np,old['arm_row']['draws'][1:],mixed_history(old,first,ARM))
    attempts = sorted(RUN.glob('attempt_*'))
    require(len(attempts)<3 and (bool(attempts)==resume),'Explicit bounded continuation only')
    spent,used_seconds = 0,0.
    for attempt in attempts:
        claim = joint.read(attempt/'claim.json')
        life = joint.read(attempt/'generate_lifecycle.json')
        w = joint.read(attempt/'worker_exit.json')
        require(life['gone'] and not Identity(**claim['owner']).alive() and (attempt/'STOP.json').is_file()
                and not (attempt/'score.start').exists(),'Prior stopped owner exited and never opened labels')
        spent += w['fields']
        used_seconds += life['seconds']
    remaining = remaining_calls(spent,len(completed))
    require(used_seconds<limits['worker_seconds'],'Cumulative worker budget remains')
    OUT = RUN/f'attempt_{len(attempts)+1:02d}'
    OUT.mkdir(exist_ok=False)
    started = time.monotonic()
    save(OUT/'claim.json',dict(owner=vars(Identity.observe(os.getpid())),runner_sha256=file_hash(__file__),
         original_stop=partial['stop'],source_sha256=SOURCE_SHA,first_sha256=array_hash(first),history_sha256=histories,
         completed_at_entry=len(completed),remaining_field_calls=remaining,previous_field_calls=spent,
         previous_worker_seconds=used_seconds,free_gpu_MiB=gpu,available_ram_bytes=available,labels_before_barrier=0))
    try:
        launch('generate',limits['worker_seconds']-used_seconds,limits)
        left = limits['owner_seconds']-used_seconds-(time.monotonic()-started)
        require(left>0,'Cumulative owner budget remains before score')
        launch('score',min(limits['cpu_score_seconds'],left),limits)
    except BaseException as exc:
        save(OUT/'STOP.json',dict(reason=str(exc),seconds=time.monotonic()-started,retry=False))
        raise
    save(OUT/'completion.json',dict(status='COMPLETE_COMPLEMENT_RESUME',seconds=time.monotonic()-started,
         model_calls=remaining,cumulative_new_fields=FIELD_CAP,carried_right_fields=600,metrics_sha256=file_hash(OUT/'metrics.json'),
         updates=0,transfers=0))


def fixture(info):
    from tempfile import TemporaryDirectory
    import numpy as np

    old,first = open_histories(info,np)
    initial = mixed_history(old,first,ARM)
    partial,_,v840,_ = predecessor_states()
    claim = mediation.bound_json(v840['claim'])
    require(array_hash(initial)==claim['history_sha256'][ARM] and array_hash(first)==claim['first_sha256'],'Original frozen values')
    right = mediation.bound_json(partial['right_history_receipt'])
    require(right['file_sha256']==file_hash(read_bound(partial['right_history_capture'])),'Right capture reusable')
    draws = old['arm_row']['draws'][1:]
    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        a = np.zeros((1,34,192),dtype=np.float32)
        a[0,:20] = initial
        a[0,20:30] = first[20:30]
        persist_window(folder,1,a,draws[0])
        b = np.zeros_like(a)
        b[0,:20] = a[0,10:30]
        persist_window(folder,2,b,draws[1])
        loaded = checked_windows(folder,np,draws,initial)
        require(len(loaded)==2 and np.array_equal(loaded[-1][0],b),'Exact resumed bridge and next index')
        require(remaining_calls(400,len(loaded))==200,'Exact cumulative remaining NFE')
        try:
            remaining_calls(475,len(loaded))
        except ValueError:
            pass
        else:
            raise ValueError('Mid-window wasted calls may not bypass the aggregate cap')
    print(json.dumps(dict(fixture='PASS',synthetic_durable_windows=2,next_window=3,model_calls=0,label_reads=0)))


if __name__=='__main__':
    stage, = sys.argv[1:]
    info = pair.admission()
    if stage in ('generate','score'):
        attempt = os.environ['C010_COMPLEMENT_ATTEMPT']
        require(attempt in ('attempt_01','attempt_02','attempt_03'),'Bound attempt path')
        OUT = RUN/attempt
        end = time.monotonic()+12
        while not (OUT/f'{stage}.start').is_file():
            require(time.monotonic()<end,'Owner start gate timeout')
            time.sleep(.05)
        claim = joint.read(OUT/'claim.json')
        require(Identity(**claim['owner']).alive() and claim['runner_sha256']==file_hash(__file__),'Bound live owner')
    dict(owner=owner,resume=lambda arg:owner(arg,resume=True),fixture=fixture,generate=generate,score=score)[stage](info)
