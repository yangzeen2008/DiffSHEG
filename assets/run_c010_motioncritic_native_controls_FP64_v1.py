"""Frozen CPU-only public MotionCritic controls; not a DiffSHEG quality run.

Uses official native example, unchanged frame axis, no BEAT mapping, no trainer.
Independent generate and score processes; no automatic retry or unsafe pickle.
"""
import argparse
import hashlib
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_motioncritic_native_controls_FP64_CPU_20261102'
WEIGHT_SIZE = 273673513
WEIGHT_SHA = 'b846f9adf61b8cc2cae84e567add0a086223b5a9ea3c483746216ebcdf43e668'
WEIGHT_URL = 'https://huggingface.co/littlekoyo/MotionCritic/resolve/e3a2be31f4b6813bc03835bd0aa66e6bb6030dd7/motioncritic_pre.pth?download=true'
EXAMPLE_URL = 'https://drive.usercontent.google.com/download?id=1NED-lJ8vT9KOXwghUcMvJKUsY-fCU1hd&export=download&confirm=t'
NAMES = ['original', 'arm_frame_swap', 'arm_alternating_0p1rad', 'arm_half_excursion',
         'arm_static', 'full_static', 'arm_constant_left_offset_0p5rad']


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def save(name, value):
    with (OUT/name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def binding(p):
    h = hashlib.sha256()
    size = 0
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20), b''):
            h.update(b); size += len(b)
    return dict(path=str(p), bytes=size, sha256=h.hexdigest())


def verify(b):
    assert binding(Path(b['path'])) == b, b['path']


def download(url, path, limit, expected=None):
    assert not path.exists()
    started = time.monotonic(); n = 0
    with urllib.request.urlopen(url, timeout=15) as response, path.open('xb') as f:
        assert response.status == 200 and 'html' not in response.headers.get('Content-Type','')
        length = response.headers.get('Content-Length')
        if length is not None: assert int(length) <= limit
        while True:
            assert time.monotonic()-started < 180, 'Download wall deadline'
            b = response.read(1<<20)
            if not b: break
            n += len(b); assert n <= limit
            f.write(b)
    actual = binding(path)
    if expected: assert actual['bytes'] == expected[0] and actual['sha256'] == expected[1]
    print(json.dumps(dict(downloaded=path.name, bytes=n, seconds=time.monotonic()-started)), flush=True)
    return actual


def prepare():
    import shutil
    prior = ROOT / 'logs/c010_motioncritic_native_controls_CPU_20261102'
    assert not OUT.exists(), 'Distinct repaired numerical preparation scope'
    old = read(prior/'plan_v1.json'); acquired = read(prior/'preparation_result_v1.json')
    failure = read(prior/'generation_failure_v1.json')
    assert failure['model_calls'] == 0 and not (prior/'generation_result_v1.json').exists()
    for item in old['input_bindings'] + acquired['vendor_bindings'] + [acquired['example'], acquired['weights']]:verify(item)
    OUT.mkdir()
    bindings=[binding(Path(__file__)),binding(prior/'plan_v1.json'),binding(prior/'generation_failure_v1.json'),binding(prior/'upstream_files_v1.json')]
    plan=dict(old)
    plan.update(status='PUBLIC_NATIVE_CRITIC_FP64_PREPROCESS_CONTROL_PLAN', input_bindings=bindings,
        numerical_change='Same official 6D->matrix->axis-angle formulas executed in FP64, then critic input cast to FP32; original 1e-5 matrix gate unchanged',
        prior_attempt='FP32 roundtrip gate failed before any model load; preserved, not relabeled complete',
        reused_download_bytes=acquired['weights']['bytes']+acquired['example']['bytes'],new_download_bytes=0)
    save('plan_v1.json',plan)
    vendor=[]
    for item in acquired['vendor_bindings']:
        relative=Path(item['path']).relative_to(prior/'vendor')
        dest=OUT/'vendor'/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(item['path'],dest);vendor.append(binding(dest))
    save('preparation_result_v1.json',dict(status='OFFICIAL_INPUTS_REUSED_WITH_EXPLICIT_FP64_PREPROCESS',
        example=acquired['example'],weights=acquired['weights'],vendor_bindings=vendor,
        model_calls=0,parameter_updates=0,new_download_bytes=0,queued_actions=[]))
    print(json.dumps(dict(status='FP64_SCOPE_PREPARED_REUSE_ONLY',prior_failure_retained=True)))


def cpu():
    import torch
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261102)
    assert not torch.cuda.is_initialized()
    sys.path.insert(0,str(OUT/'vendor'))
    return torch


def generate():
    assert not (OUT/'preparation_failure_v1.json').exists()
    assert not (OUT/'generation_result_v1.json').exists()
    p = read(OUT/'plan_v1.json'); a = read(OUT/'preparation_result_v1.json')
    for b in p['input_bindings'] + a['vendor_bindings'] + [a['example']]: verify(b)
    torch = cpu()
    import numpy as np
    from scipy.spatial.transform import Rotation
    from parsedata import into_critic
    from lib.utils.rotation_conversions import rotation_6d_to_matrix
    try:
        obj = torch.load(Path(a['example']['path']),map_location='cpu',weights_only=True)
        motion = obj['motion']
        assert torch.is_tensor(motion) and motion.ndim==4 and motion.shape[1:3]==(25,6)
        assert 1<=motion.shape[0]<=8 and motion.shape[-1]==60 and torch.isfinite(motion).all()
        motion = motion.double()
        baseline = into_critic(motion).cpu().numpy().astype(np.float64)
        assert baseline.shape == (motion.shape[0],60,25,3)
        original_matrices=rotation_6d_to_matrix(motion[:,:24].permute(0,3,1,2)).cpu().numpy()
        reconstructed=Rotation.from_rotvec(baseline[:,:,:24].reshape(-1,3)).as_matrix().reshape(original_matrices.shape)
        assert np.max(np.abs(reconstructed-original_matrices))<1e-5
        slots = np.arange(16,22); variants=[]; summaries=[]
        permutation = np.arange(60); permutation[1:59]=np.arange(1,59).reshape(-1,2)[:,::-1].reshape(-1)
        def measures(x):
            r=Rotation.from_rotvec(x[:,slots].reshape(-1,3)).as_matrix().reshape(60,6,3,3)
            rel = np.swapaxes(r[:-1],-1,-2)@r[1:]
            vel=Rotation.from_matrix(rel.reshape(-1,3,3)).as_rotvec().reshape(59,6,3)
            jerk=np.diff(vel,n=2,axis=0)
            pair=np.einsum('tjik,ujkl->tujil',np.swapaxes(r,-1,-2),r)
            angle=Rotation.from_matrix(pair.reshape(-1,3,3)).magnitude().reshape(60,60,6)
            return dict(arm_pairwise_amplitude_rad=float(np.sqrt(np.mean(angle**2))),
                        arm_jerk_RMS_per_frame3=float(np.sqrt(np.mean(np.sum(jerk**2,axis=-1)))))
        for i, x in enumerate(baseline):
            r=Rotation.from_rotvec(x[:,slots].reshape(-1,3))
            first=Rotation.from_rotvec(np.broadcast_to(x[0,slots],(60,6,3)).reshape(-1,3))
            controls={name:x.copy() for name in NAMES}
            controls['arm_frame_swap'][:,slots]=x[permutation][:,slots]
            perturb=np.zeros((60,6,3));perturb[:,:,0]=np.where(np.arange(60)%2, -0.1,0.1)[:,None]
            controls['arm_alternating_0p1rad'][:,slots]=(r*Rotation.from_rotvec(perturb.reshape(-1,3))).as_rotvec().reshape(60,6,3)
            controls['arm_half_excursion'][:,slots]=(first*Rotation.from_rotvec(.5*(first.inv()*r).as_rotvec())).as_rotvec().reshape(60,6,3)
            controls['arm_static'][:,slots]=x[0,slots]
            controls['full_static'][:]=x[0]
            offset=Rotation.from_rotvec(np.tile([.5,0,0],(360,1)))
            controls['arm_constant_left_offset_0p5rad'][:,slots]=(offset*r).as_rotvec().reshape(60,6,3)
            protected=np.setdiff1d(np.arange(25),slots)
            base_m=measures(x)
            for name in NAMES:
                y=controls[name]
                assert np.isfinite(y).all()
                if name!='full_static':assert np.array_equal(y[:,protected],x[:,protected])
                m=measures(y)
                if name in ('arm_frame_swap','arm_constant_left_offset_0p5rad'):
                    assert abs(m['arm_pairwise_amplitude_rad']-base_m['arm_pairwise_amplitude_rad'])<1e-10
                if name=='arm_constant_left_offset_0p5rad':
                    assert abs(m['arm_jerk_RMS_per_frame3']-base_m['arm_jerk_RMS_per_frame3'])<1e-10
                if name in ('arm_static','full_static'):
                    assert m['arm_pairwise_amplitude_rad']<1e-10 and m['arm_jerk_RMS_per_frame3']<1e-10
                summaries.append(dict(example=i,control=name,**m,
                    higher_jerk_than_original=m['arm_jerk_RMS_per_frame3']>base_m['arm_jerk_RMS_per_frame3']))
                variants.append(y.astype(np.float32))
        destination=OUT/'native_controls_v1.npz'
        with destination.open('xb') as f:np.savez_compressed(f,motions=np.stack(variants))
        save('generation_result_v1.json',dict(status='ALL_NATIVE_CONTROLS_FROZEN_BEFORE_MODEL_LOAD',
            example_count=int(motion.shape[0]),example_fields=list(obj),motion_shape=list(motion.shape),
            count=len(variants),output=binding(destination),measurements=summaries,
            no_frame_resampling=True,example_FPS='NOT_CERTIFIED',metrics_time_unit='frame index',
            model_calls=0,parameter_updates=0,queued_actions=[]))
        print(json.dumps(dict(status='CONTROLS_FROZEN',examples=int(motion.shape[0]),controls=len(variants))),flush=True)
    except Exception as exc:
        save('generation_failure_v1.json',dict(status='STOP',error=repr(exc),model_calls=0,queued_actions=[]));raise


def score():
    assert not (OUT/'generation_failure_v1.json').exists()
    assert not (OUT/'scoring_result_v1.json').exists()
    p=read(OUT/'plan_v1.json');a=read(OUT/'preparation_result_v1.json');g=read(OUT/'generation_result_v1.json')
    for b in p['input_bindings']+a['vendor_bindings']+[a['weights'],a['example'],g['output']]:verify(b)
    torch=cpu()
    import numpy as np
    import psutil
    from lib.model.critic import MotionCritic
    started=time.monotonic(); calls=0
    try:
        checkpoint=torch.load(Path(a['weights']['path']),map_location='cpu',weights_only=True)
        model=torch.nn.DataParallel(MotionCritic(depth=3,dim_feat=256,dim_rep=512,mlp_ratio=4))
        model.load_state_dict(checkpoint['model_state_dict'],strict=True)
        del checkpoint
        model.eval();model.requires_grad_(False)
        def state_hash():
            h=hashlib.sha256()
            for k,v in model.state_dict().items():
                h.update(k.encode());h.update(v.contiguous().numpy().tobytes())
            return h.hexdigest()
        before=state_hash()
        with np.load(OUT/'native_controls_v1.npz',allow_pickle=False) as z:motions=z['motions']
        assert len(motions)==g['count']<=56 and motions.shape[1:]==(60,25,3)
        rows=[];rss=0
        with torch.inference_mode():
            for j,x in enumerate(motions):
                assert time.monotonic()-started<p['CPU_score_wall_seconds']
                rss=max(rss,psutil.Process().memory_info().rss);assert rss<p['score_RSS_bytes']
                value=float(model.module.batch_critic(torch.from_numpy(x[None])).item());calls+=1
                assert np.isfinite(value)
                rows.append(dict(**g['measurements'][j],critic_score=value))
                print(json.dumps(dict(scored=calls,total=len(motions))),flush=True)
        assert state_hash()==before and not torch.cuda.is_initialized()
        assert not any(x.requires_grad for x in model.parameters())
        for i in range(g['example_count']):
            base=rows[i*len(NAMES)]['critic_score']
            for row in rows[i*len(NAMES):(i+1)*len(NAMES)]:row['score_minus_original']=row['critic_score']-base
        save('scoring_result_v1.json',dict(status='PUBLIC_NATIVE_CRITIC_RESPONSES_MEASURED_NOT_BEAT_QUALIFIED',
            rows=rows,model_calls=calls,parameter_updates=0,model_state_sha256_before_after=before,
            CUDA_initialized=False,seconds=time.monotonic()-started,peak_sampled_RSS_bytes=rss,
            BEAT_transfer='NOT_EVALUATED',naturalness_ordering='NOT_CERTIFIED',
            no_candidate_admission=True,no_metric_replacement=True,queued_actions=[]))
        print(json.dumps(dict(status='NATIVE_CRITIC_RESPONSES_COMPLETE',rows=rows,seconds=time.monotonic()-started)),flush=True)
    except Exception as exc:
        save('scoring_failure_v1.json',dict(status='STOP',error=repr(exc),actual_model_calls=calls,parameter_updates=0,queued_actions=[]));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['prepare','generate','score'],required=True)
    dict(prepare=prepare,generate=generate,score=score)[parser.parse_args().mode]()
