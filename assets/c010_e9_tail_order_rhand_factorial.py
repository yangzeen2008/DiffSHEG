"""Measure the RHand and complementary input tail permutations on E9."""
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
from contextlib import closing
from unittest.mock import patch

import psutil

from assets import c010_e9_tail_order_joint_alignment as joint
from assets import c010_e9_tail_order_local as pair
from assets import c010_e9_tail_order_support as support
from assets import c010_e9_tail_order_transfer as transfer
from utils import c010_auxiliary_bundle_prepare_v1 as C
from utils.c010_es_owned_process import Identity, WindowsJob


ROOT = pair.ROOT
OUT = ROOT/'logs/c010_fm_e9_tail_order_rhand_factorial_LOCAL_20261112_v1'
PREDECESSOR_SHA = 'e8ec790d0fa191bc3b4c6a9257c6282dc3baae8c072fb263c2977b5fa7773cb2'
GENERATOR_SHA = '0d7bf02490268be4543a9663c6341b4e4cef3ef5e9c7eefe57564059e5ad6f6d'
NEW = ('rhand_only', 'rhand_complement')
CELLS = dict(c00='baseline', c10=NEW[0], c01=NEW[1], c11='reverse_tail_pose')
COEFFICIENTS = dict(rhand_alone={'c10':1,'c00':-1}, complement_alone={'c01':1,'c00':-1},
                    rhand_with_complement={'c11':1,'c01':-1}, complement_with_rhand={'c11':1,'c10':-1},
                    interaction={'c11':1,'c10':-1,'c01':-1,'c00':1})


def predecessor():
    state = joint.OUT/'final_state.json'
    pair.require(pair.file_hash(state) == PREDECESSOR_SHA, 'Bound v836 inference')
    current = joint.read(state)
    pair.require(pair.file_hash(ROOT/'paper-workbench/C010_CURRENT.md') == current['current_sha256'], 'Current v836 entry')
    pair.require(pair.file_hash(transfer.__file__) == GENERATOR_SHA, 'Exact previous generation implementation')
    v835 = joint.read(pair.read_bound(current['source_state']))
    v834 = joint.read(pair.read_bound(v835['source_state']))
    return current, joint.read(pair.read_bound(v834['source_state']))


def rhand_channels():
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves

    if 'datasets' not in sys.modules:
        route_dataset_leaves()
    from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS as names
    start = 3*names.index('RHand')
    pair.require(len(names) == 47 and start+3 <= 141, 'Exact original RHand axis-angle indices')
    return start,start+3


def subsets(draw, arm, window, start, stop):
    if window:
        return draw
    dims = {NEW[0]:(slice(start,stop),), NEW[1]:(slice(0,start),slice(stop,141))}[arm]
    result = draw.clone()
    for span in dims:
        result[:,30:34,span] = draw[:,30:34,span].flip(1)
    return result


def generate(info):
    start, stop = joint.read(OUT/'claim.json')['rhand_axis_angle_slice']

    def apply_subset(value,arm,window):
        if window == 0:
            pair.require((start,stop) == rhand_channels(), 'Exact bound RHand channels in generation worker')
        return subsets(value,arm,window,start,stop)

    with patch.multiple(transfer,CASE=pair.CASE,ARMS=NEW,OUT=OUT,conditions=pair.conditions,tail_order=apply_subset):
        transfer.generate(info)


def score(info):
    import numpy as np
    from utils import c010_arm_screen_metrics as metric

    _, old = predecessor()
    prior = joint.read(pair.read_bound(old['new_capture_barrier']))
    record = joint.read(OUT/'generation_complete.json')
    life = joint.read(OUT/'generate_lifecycle.json')
    pair.require(life['exit_code'] == 0 and life['gone'] and record['fields'] == 1600 and record['label_reads'] == 0,
                 'All new generation and native exit before scoring')
    prior_rows = prior['receipts'][:2]
    rows = record['receipts']
    pair.require(tuple(r['arm'] for r in rows) == NEW, 'Exact two new captures')
    old_values, _ = joint.load_captures(support.SOURCE,prior,pair.CASE,np)
    by_name = dict(old_values)
    condition_sha = info['proposed_contract']['conditions']['conditions_sha256']
    for row in rows:
        arm = row['arm']
        pair.require(row['case'] == pair.CASE and row['fields'] == 800 and row['label_reads'] == 0 and row['conditions_sha256'] == condition_sha
                     and len(row['draws']) == 4, 'Exact held 04000 conditions')
        for index, (a,b) in enumerate(row['draws']):
            old_a, old_b = prior_rows[0]['draws'][index]
            full_a, _ = prior_rows[1]['draws'][index]
            pair.require(a[:2] == old_a[:2] and b == old_b and ((a[2] == old_a[2]) if index else a[2] not in (old_a[2],full_a[2])),
                         'Same original draws and isolated effective first A')
        path = OUT/f'{arm}.npy'
        pair.require(pair.file_hash(path) == row['file_sha256'], 'New capture file SHA')
        value = np.load(path,allow_pickle=False)
        pair.require(value.shape == (60,192) and value.dtype == np.float32 and np.isfinite(value).all()
                     and pair.array_hash(value) == row['committed_sha256'], 'New capture array binding')
        by_name[arm] = value
    inputs = info['source_inputs']
    pair.read_bound(inputs['metric_producer'])
    source = joint.read(pair.read_bound(info['proposed_contract']['source_binding']))
    registry = joint.read(pair.read_bound(inputs['source_registry']))
    source_row = next(r for r in registry['sources'] if r['source_key'] == C.case_by_id(pair.CASE)['source_key'])
    pair.require(source_row['source'] == source and source_row['cache_id'] == C.VAL_CACHE_ID, 'Bound original scoring source')
    with np.load(pair.read_bound(inputs['loss_labels']),allow_pickle=False) as pack:
        target, stats = C._target({name:pack[name] for name in pack.files},pair.CASE)
    stats = {key:value.copy() for key,value in stats.items()}
    deps = metric._dependencies()
    torch = deps['torch']
    old_packets = joint.read(pair.read_bound(old['metrics']))['packets']
    packets = {'c00':old_packets['baseline'], 'c11':old_packets['reverse_tail_pose']}
    for key,row in zip(('c10','c01'),rows):
        packets[key] = metric.produce(by_name[row['arm']],target,stats,source,conditions_sha256=condition_sha,noise_sha256=C.digest(row['draws']))
    pair.require(len({packet['target_sha256'] for packet in packets.values()}) == 1, 'Identical target and normalization across all cells')
    costs = {cell:{f'{family}/{key}':value for family in ('native173','segment_errors','world_hand_errors')
                   for key,value in pkt[family].items()} for cell,pkt in packets.items()}
    pair.require(all(len(x)==289 and x.keys()==costs['c00'].keys() for x in costs.values()), 'Four full metric packets')
    contrasts = {name:{field:sum(weight*costs[cell][field] for cell,weight in weights.items()) for field in costs['c00']}
                 for name,weights in COEFFICIENTS.items()}
    stats_options = dict(mean_axis_angle=stats['aa_mean'],std_axis_angle=stats['aa_std'],face_mean=stats['face_mean'],face_std=stats['face_std'])
    ids = deps['groups'](deps['names'])[0]['right_arm']
    names = tuple(deps['names'][i] for i in ids)
    physical, jerk = {}, {}
    for name,value in {**by_name,'target':target}.items():
        physical[name], face = deps['physical'](torch.from_numpy(value[None,:30].astype(np.float64)),**stats_options)
        jerk[name] = deps['temporal'](physical[name],face,metric.DT)[0][-1][:,:7,ids[names.index('RHand')]]
    raw = {}
    for cell in ('c10','c01','c11'):
        name = CELLS[cell]
        early = joint.early_joint(jerk['baseline'],jerk[name],jerk['target'],len(ids))
        late, group = joint.late_amplitude({'baseline':physical['baseline'],'reverse_tail_pose':physical[name],'target':physical['target']},ids,deps,np)
        late = dict(zip(names,late))
        raw[cell] = dict(early_rhand=early,late_right_arm_group=group,late_joint_cost=late,
                         late_proximal_cost=sum(late[key]['group_absolute_cost_contribution'] for key in ('RArm','RArm1')))
    full = -raw['c11']['early_rhand']['raw_delta_contribution']
    rhand = -raw['c10']['early_rhand']['raw_delta_contribution']
    complement = -raw['c01']['early_rhand']['raw_delta_contribution']
    reference = joint.read(pair.read_bound(joint.read(joint.OUT/'final_state.json')['result']))['result']['04000']['joints']['RHand']['early']
    support.require_close(-full,reference['raw_delta_contribution'],'Carried early RHand effect')
    amplitude_key='native173/amplitude_absolute_error/block/20:30/gesture_pairwise_rms_radians/right_arm'
    for cell,data in raw.items():
        support.require_close(data['late_right_arm_group']['absolute_cost_change'],costs[cell][amplitude_key]-costs['c00'][amplitude_key],'Late amplitude cost')
    criteria = dict(rhand_retains_half_of_full_reduction=rhand>=.5*full, complement_retains_under_half_of_full_reduction=complement<.5*full,
                    rhand_does_not_worsen_proximal_amplitude=raw['c10']['late_proximal_cost']<=0,
                    complement_drives_half_of_full_proximal_worsening=raw['c01']['late_proximal_cost']>=.5*raw['c11']['late_proximal_cost'])
    mixed = (by_name[CELLS['c11']].astype(np.float64)-by_name[CELLS['c10']]-by_name[CELLS['c01']]+by_name[CELLS['c00']])
    pair.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'Dedicated CPU score only')
    pair.save(OUT/'metrics.json',dict(packets=packets,cost_contrasts=contrasts,mechanism=raw,criteria=criteria,
              early_rhand_interaction=-full+rhand+complement,
              output_interaction_mse={f'{a}:{b}/{name}':float(np.mean(mixed[a:b,dim]**2)) for a,b in ((0,30),(30,60))
                                      for name,dim in (('pose',slice(0,141)),('face',slice(141,192)))},
              cost_counts={name:dict(improved=sum(x<0 for x in vals.values()),regressed=sum(x>0 for x in vals.values()),
                                     equal=sum(x==0 for x in vals.values())) for name,vals in contrasts.items()},
              score_label_pack_loads=1,carried_current_captures=2,new_captures=2,historical_capture_reads=0,
              naturalness='UNKNOWN',coordination='UNKNOWN'))


def launch(stage, timeout, limits):
    env = dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',NUMBA_CACHE_DIR=str(OUT/'numba'),OMP_NUM_THREADS='4' if stage=='generate' else '1')
    if stage == 'score':
        env['CUDA_VISIBLE_DEVICES'] = '-1'
    started = time.monotonic()
    seen = {}
    with closing(WindowsJob('Local\\C010ES_'+secrets.token_hex(24))) as job, (OUT/f'{stage}.log').open('xb') as log:
        child = subprocess.Popen([sys.executable,'-B','-m','assets.c010_e9_tail_order_rhand_factorial',stage],cwd=ROOT,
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


def owner(info):
    current,_ = predecessor()
    limits = info['proposed_contract']['limits']
    pair.require(socket.gethostname().upper()=='DESKTOP-UKAG9BA' and Path.cwd().resolve()==ROOT,'Bound local execution')
    pair.host_resources(limits,psutil)
    gpu = int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                                      text=True,timeout=8,creationflags=subprocess.CREATE_NO_WINDOW).strip())
    free = psutil.virtual_memory().available
    pair.require(gpu>=limits['free_gpu_floor_MiB'] and free>=transfer.entry_requirement(info),'Live GPU and host headroom')
    OUT.mkdir(exist_ok=False)
    started = time.monotonic()
    pair.save(OUT/'claim.json',dict(owner=vars(Identity.observe(os.getpid())),source_sha256=PREDECESSOR_SHA,prior_stop=current['prior_stop'],
              runner_sha256=pair.file_hash(__file__),generator_sha256=GENERATOR_SHA,case=pair.CASE,cells=CELLS,contrasts=COEFFICIENTS,
              rhand_axis_angle_slice=rhand_channels(),windows_per_new_cell=4,rk4_steps=50,new_field_calls=1600,
              costs_per_contrast=289,scoring_label_reads_before_capture_barrier=0,limits=limits,available_ram_bytes=free,
              free_gpu_MiB=gpu,stop='First shape, noise, resource, native exit or scoring mismatch; no retry',
              criteria=['RHand alone retains >=50% of full early reduction','complement retains <50%',
                        'RHand alone does not worsen proximal late amplitude','complement accounts for >=50% of full proximal regression'],
              old_budget_reused=False,retry=False))
    try:
        launch('generate',limits['worker_seconds'],limits)
        launch('score',min(limits['cpu_score_seconds'],limits['owner_seconds']-(time.monotonic()-started)),limits)
    except BaseException as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=time.monotonic()-started,retry=False))
        raise
    pair.save(OUT/'completion.json',dict(status='COMPLETE_FOUR_CELLS',seconds=time.monotonic()-started,
              metrics_sha256=pair.file_hash(OUT/'metrics.json'),model_calls=1600,updates=0,transfers=0))


def fixture(info):
    import numpy as np
    import torch

    predecessor()
    pair.conditions(info,np)
    start,stop = rhand_channels()
    original = torch.arange(34*192).reshape(1,34,192)
    a = subsets(original,NEW[0],0,start,stop)
    b = subsets(original,NEW[1],0,start,stop)
    pair.require(torch.equal(subsets(a,NEW[1],0,start,stop),pair.tail_order(original,'reverse_tail_pose',0))
                 and torch.equal(subsets(b,NEW[0],0,start,stop),pair.tail_order(original,'reverse_tail_pose',0))
                 and int((a!=original).sum())==12 and int((b!=original).sum())==552
                 and subsets(original,NEW[0],1,start,stop) is original,'Complementary tail supports and unchanged later draws')
    print(json.dumps(dict(fixture='PASS',rhand_slice=[start,stop],model_calls=0)))


if __name__ == '__main__':
    stage, = sys.argv[1:]
    info = pair.admission()
    if stage in ('generate','score'):
        until = time.monotonic()+12
        while not (OUT/f'{stage}.start').is_file():
            pair.require(time.monotonic()<until,'Owner start gate timeout')
            time.sleep(.05)
        claim = joint.read(OUT/'claim.json')
        pair.require(Identity(**claim['owner']).alive() and claim['runner_sha256']==pair.file_hash(__file__),'Bound live owner')
    dict(owner=owner,generate=generate,score=score,fixture=fixture)[stage](info)
