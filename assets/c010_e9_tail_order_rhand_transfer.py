"""Confirm the isolated RHand input tail perturbation on condition 03000."""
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

from assets import c010_e9_tail_order_rhand_factorial as factorial
from utils.c010_es_owned_process import Identity, WindowsJob

pair, transfer, joint, C = factorial.pair, factorial.transfer, factorial.joint, factorial.C
ROOT = pair.ROOT
OUT = ROOT/'logs/c010_fm_e9_tail_order_rhand_condition_LOCAL_20261112_v1'
STATE_SHA = 'c500a6b4bda42b082b1156bdecaa69f108936799bc94bada4988fb7d44767769'
FACTORIAL_SHA = '3c04adf7b2d0004bd508d275b1d550a76270bb827117bbd3e6e23ed86e40470f'
ARM = factorial.NEW[0]
FOCAL = {
    'first_right_pose': 'segment_errors/gesture_pose/first_0:30/right_arm',
    'first_right_gt_jerk': 'segment_errors/gesture_jerk/first_0:30/right_arm',
    'late_first_block_right_amplitude': 'native173/amplitude_absolute_error/block/20:30/gesture_pairwise_rms_radians/right_arm',
    'seam_right_max_angle': 'native173/max_adjacent_angle_radians/seam/right_arm',
    'later_left_gt_jerk': 'segment_errors/gesture_jerk/later_30:60/left_arm',
    'second_window_left_world_amplitude': 'world_hand_errors/pairwise_RMS_absolute_GT_error_cm/30:40/LeftHand',
}

def launch(stage, timeout, limits):
    env = dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',NUMBA_CACHE_DIR=str(OUT/'numba'),OMP_NUM_THREADS='4' if stage=='generate' else '1')
    if stage == 'score':
        env['CUDA_VISIBLE_DEVICES'] = '-1'
    started = time.monotonic()
    seen = {}
    with closing(WindowsJob('Local\\C010ES_'+secrets.token_hex(24))) as job, (OUT/f'{stage}.log').open('xb') as log:
        child = subprocess.Popen([sys.executable,'-B','-m','assets.c010_e9_tail_order_rhand_transfer',stage],cwd=ROOT,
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


def sources():
    path = factorial.OUT/'final_state.json'
    pair.require(pair.file_hash(path)==STATE_SHA and pair.file_hash(factorial.__file__)==FACTORIAL_SHA
                 and pair.file_hash(transfer.__file__)==factorial.GENERATOR_SHA,'Bound generation and v837 source')
    v837 = joint.read(path)
    pair.require(pair.file_hash(ROOT/'paper-workbench/C010_CURRENT.md')==v837['current_sha256'],'Current v837 entry')
    v836 = joint.read(pair.read_bound(v837['source_state']))
    return v837,v836,joint.read(pair.read_bound(v836['source_state']))


def generate(info):
    start,stop = joint.read(OUT/'claim.json')['rhand_axis_angle_slice']

    def tail(value,arm,window):
        if window==0:
            pair.require((start,stop)==factorial.rhand_channels(),'Exact frozen RHand channel binding')
        return factorial.subsets(value,arm,window,start,stop)

    with patch.multiple(transfer,ARMS=(ARM,),OUT=OUT,EXPECTED_FIELDS=800,tail_order=tail):
        transfer.generate(info)


def score(info):
    import numpy as np
    from utils import c010_arm_screen_metrics as metric

    v837,v836,v835 = sources()
    generation = joint.read(OUT/'generation_complete.json')
    life = joint.read(OUT/'generate_lifecycle.json')
    pair.require(generation['fields']==800 and generation['label_reads']==0 and life['gone'] and life['exit_code']==0,
                 'Native generation exit before scoring')
    row, = generation['receipts']
    baseline_record = joint.read(pair.read_bound(v835['generation']))
    prior = joint.read(pair.read_bound(v837['generation']))
    expected = next(item for item in prior['receipts'] if item['arm']==ARM)
    sha = info['verified_conditions'][transfer.CASE]['conditions_sha256']
    pair.require(row['arm']==ARM and row['case']==transfer.CASE and row['fields']==800 and row['label_reads']==0
                 and row['conditions_sha256']==sha and row['draws']==expected['draws'],
                 '04000 effective and original draws match the prospective 03000 arm exactly')
    for index,(a,b) in enumerate(row['draws']):
        base_a,base_b = baseline_record['receipts'][0]['draws'][index]
        pair.require(a[:2]==base_a[:2] and b==base_b and (a[2]==base_a[2])==bool(index),'Only first draw effective tail differs')
    old_values,_ = joint.load_captures(transfer.OUT,baseline_record,transfer.CASE,np)
    path = OUT/f'{ARM}.npy'
    pair.require(pair.file_hash(path)==row['file_sha256'],'New capture file SHA')
    candidate = np.load(path,allow_pickle=False)
    pair.require(candidate.dtype==np.float32 and candidate.shape==(60,192) and np.isfinite(candidate).all()
                 and pair.array_hash(candidate)==row['committed_sha256'],'Frozen new capture array')
    inputs = info['source_inputs']
    pair.read_bound(inputs['metric_producer'])
    source = joint.read(pair.read_bound(transfer.SOURCE))
    registry = joint.read(pair.read_bound(inputs['source_registry']))
    source_row = next(r for r in registry['sources'] if r['source_key']==C.case_by_id(transfer.CASE)['source_key'])
    pair.require(source_row['source']==source and source_row['cache_id']==C.VAL_CACHE_ID,'Bound scorer metadata')
    with np.load(pair.read_bound(inputs['loss_labels']),allow_pickle=False) as pack:
        target,stats = C._target({key:pack[key] for key in pack.files},transfer.CASE)
    stats = {key:value.copy() for key,value in stats.items()}
    packet = metric.produce(candidate,target,stats,source,conditions_sha256=sha,noise_sha256=C.digest(row['draws']))
    old_metrics = joint.read(pair.read_bound(v835['metrics']))
    baseline = old_metrics['packets']['baseline']
    pair.require(packet['target_sha256']==baseline['target_sha256'],'Exact shared score target')
    costs = {f'{family}/{key}':value-baseline[family][key] for family in ('native173','segment_errors','world_hand_errors')
             for key,value in packet[family].items()}
    pair.require(len(costs)==289,'All original costs retained')
    focal = {name:costs[field] for name,field in FOCAL.items()}
    old_costs = joint.read(pair.read_bound(v837['metrics']))['cost_contrasts']['rhand_alone']
    old_focal = {name:old_costs[field] for name,field in FOCAL.items()}
    deps = metric._dependencies()
    torch = deps['torch']
    ids = deps['groups'](deps['names'])[0]['right_arm']
    rhand = deps['names'].index('RHand')
    options = dict(mean_axis_angle=stats['aa_mean'],std_axis_angle=stats['aa_std'],face_mean=stats['face_mean'],face_std=stats['face_std'])
    rotations, d3 = {}, {}
    for name,values in {'baseline':old_values['baseline'],'reverse_tail_pose':candidate,'target':target}.items():
        rotations[name],face = deps['physical'](torch.from_numpy(values[None,:30].astype(np.float64)),**options)
        d3[name] = deps['temporal'](rotations[name],face,metric.DT)[0][-1][:,:7,rhand]
    early = joint.early_joint(*(d3[name] for name in (*transfer.ARMS,'target')),len(ids))
    late,group = joint.late_amplitude(rotations,ids,deps,np)
    joint.support.require_close(group['absolute_cost_change'],focal['late_first_block_right_amplitude'],'Exact late right-arm amplitude')
    reference = joint.read(pair.read_bound(v836['result']))['result']['03000']['joints']['RHand']['early']['raw_delta_contribution']
    criteria = {name:bool(value<0 if name in ('first_right_pose','first_right_gt_jerk','late_first_block_right_amplitude') else value>0)
                for name,value in focal.items()}
    criteria['early_rhand_reduction'] = early['raw_delta_contribution']<0
    pair.require(not torch.cuda.is_initialized(),'CPU scorer does not initialize CUDA')
    pair.save(OUT/'metrics.json',dict(packet=packet,paired_costs=costs,focal=focal,focal_04000=old_focal,criteria=criteria,
              early_rhand=early,full_pose_early_rhand_reference=reference,late_right_arm=group,
              late_joint_cost=dict(zip((deps['names'][i] for i in ids),late)),
              counts=dict(improved=sum(v<0 for v in costs.values()),regressed=sum(v>0 for v in costs.values()),equal=sum(v==0 for v in costs.values())),
              face_exact=np.array_equal(candidate[:,141:],old_values['baseline'][:,141:]),
              same_draws_as_04000=True,open_label_pack_loads=1,prior_04000_capture_reads=0,historical_capture_reads=0,
              naturalness='UNKNOWN',coordination='UNKNOWN'))


def owner(info):
    v837,_,_ = sources()
    limits = info['proposed_contract']['limits']
    pair.require(socket.gethostname().upper()=='DESKTOP-UKAG9BA' and Path.cwd().resolve()==ROOT,'Bound local host')
    pair.host_resources(limits,psutil)
    gpu = int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
              text=True,timeout=8,creationflags=subprocess.CREATE_NO_WINDOW).strip())
    available = psutil.virtual_memory().available
    pair.require(gpu>=limits['free_gpu_floor_MiB'] and available>=transfer.entry_requirement(info),'Live resource admission')
    OUT.mkdir(exist_ok=False)
    started = time.monotonic()
    pair.save(OUT/'claim.json',dict(owner=vars(Identity.observe(os.getpid())),runner_sha256=pair.file_hash(__file__),
              source_sha256=STATE_SHA,prior_stop=v837['prior_stop'],case=transfer.CASE,arm=ARM,rhand_axis_angle_slice=factorial.rhand_channels(),
              new_field_calls=800,windows=4,rk4_steps=50,all_costs=289,focal=FOCAL,criteria='Match the seven 04000 effect signs independently',
              label_reads_before_generation_exit=0,limits=limits,available_ram_bytes=available,free_gpu_MiB=gpu,
              stop='First resource, draw, shape, SHA, process or score failure; no retry',old_budget_reused=False,retry=False))
    try:
        launch('generate',limits['worker_seconds'],limits)
        launch('score',min(limits['cpu_score_seconds'],limits['owner_seconds']-(time.monotonic()-started)),limits)
    except BaseException as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=time.monotonic()-started,retry=False))
        raise
    pair.save(OUT/'completion.json',dict(status='COMPLETE_RHAND_03000',seconds=time.monotonic()-started,
              metrics_sha256=pair.file_hash(OUT/'metrics.json'),model_calls=800,updates=0,transfers=0))


def fixture(info):
    import numpy as np
    import torch

    sources()
    features,sha = transfer.conditions(info,np)
    start,stop = factorial.rhand_channels()
    original = torch.arange(34*192).reshape(1,34,192)
    changed = factorial.subsets(original,ARM,0,start,stop)
    pair.require(torch.equal(changed[:,30:,start:stop],original[:,30:,start:stop].flip(1)) and int((changed!=original).sum())==12
                 and factorial.subsets(original,ARM,1,start,stop) is original,'Only RHand tail changes')
    print(json.dumps(dict(fixture='PASS',indices=features['indices'].tolist(),condition_sha256=sha,model_calls=0)))


if __name__=='__main__':
    stage, = sys.argv[1:]
    info = pair.admission()
    if stage in ('generate','score'):
        end = time.monotonic()+12
        while not (OUT/f'{stage}.start').is_file():
            pair.require(time.monotonic()<end,'Owner start gate timeout')
            time.sleep(.05)
        claim = joint.read(OUT/'claim.json')
        pair.require(Identity(**claim['owner']).alive() and pair.file_hash(__file__)==claim['runner_sha256'],'Bound owner')
    dict(owner=owner,fixture=fixture,generate=generate,score=score)[stage](info)
