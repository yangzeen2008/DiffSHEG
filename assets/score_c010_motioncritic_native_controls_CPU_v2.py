"""Explicit CPU native critic responses after mandatory quaternion audit.

Reuses the closed 28-control generation. Keeps all prior failed scopes intact.
No DataParallel auto-device behavior, no changed controls or score thresholds.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'logs/c010_motioncritic_native_controls_FP64_CPU_20261102'
ORIGINAL=ROOT/'logs/c010_motioncritic_native_controls_CPU_20261102'
OUT=ROOT/'logs/c010_motioncritic_explicit_CPU_response_20261102'


def read(p):return json.loads(p.read_text(encoding='utf8'))


def binding(p):
    h=hashlib.sha256();size=0
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b);size+=len(b)
    return dict(path=str(p),bytes=size,sha256=h.hexdigest())


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not OUT.exists(),'Distinct corrected CPU scoring scope, no in-place retry'
    a=read(BASE/'preparation_result_v1.json');g=read(BASE/'generation_result_v1.json')
    failed=read(BASE/'scoring_failure_v1.json')
    assert failed['actual_model_calls']==0 and failed['parameter_updates']==0
    assert not (BASE/'scoring_result_v1.json').exists()
    inputs=[binding(Path(__file__)),binding(BASE/'plan_v1.json'),binding(BASE/'generation_result_v1.json'),
            binding(BASE/'scoring_failure_v1.json'),binding(ORIGINAL/'generation_failure_v1.json'),
            a['example'],a['weights'],g['output'],*a['vendor_bindings']]
    for b in inputs:assert binding(Path(b['path']))==b
    OUT.mkdir()
    save('plan_v1.json',dict(status='CORRECTED_EXPLICIT_CPU_PUBLIC_NATIVE_CONTROL_RESPONSES',inputs=inputs,
        prior_failures_retained=True,controls_regenerated=False,controls=g['count'],
        numerical_changes='Same frozen FP64-preprocessed captures; correct unordered pair-distance audit; direct CPU model, strip DataParallel name prefix only',
        audit_before_any_model_load=True,score_gate='No quality admission or optimized threshold',
        CPU_wall_seconds=120,RSS_bytes=2<<30,threads=4,maximum_model_calls=28,
        no_resampling=True,no_BEAT_mapping=True,example_FPS='NOT_CERTIFIED',
        safe_loading='torch.load map_location cpu weights_only=True; no unsafe fallback',
        new_download_bytes=0,new_labels=0,parameter_updates=0,queued_actions=[]))
    calls=0;started=time.monotonic()
    try:
        import numpy as np
        from scipy.spatial.transform import Rotation
        with np.load(g['output']['path'],allow_pickle=False) as z:motions=z['motions']
        assert motions.shape==(28,60,25,3) and motions.dtype==np.float32 and np.isfinite(motions).all()
        slots=np.arange(16,22);protected=np.setdiff1d(np.arange(25),slots);physical=[]
        for j,xf in enumerate(motions):
            x=xf.astype(np.float64);base=motions[(j//7)*7].astype(np.float64)
            q=Rotation.from_rotvec(x[:,slots].reshape(-1,3)).as_quat().reshape(60,6,4)
            dots=np.clip(np.abs(np.einsum('tjk,ujk->tuj',q,q)),0,1)
            amplitude=float(np.sqrt(np.mean((2*np.arccos(dots))**2)))
            vel=(Rotation.from_quat(q[:-1].reshape(-1,4)).inv()*Rotation.from_quat(q[1:].reshape(-1,4))).as_rotvec().reshape(59,6,3)
            jerk=float(np.sqrt(np.mean(np.sum(np.diff(vel,n=2,axis=0)**2,axis=-1))))
            meta=g['measurements'][j]
            assert abs(amplitude-meta['arm_pairwise_amplitude_rad'])<5e-6
            assert abs(jerk-meta['arm_jerk_RMS_per_frame3'])<5e-6
            if j%7!=5:assert np.array_equal(x[:,protected],base[:,protected])
            if j%7 in (1,6):
                qb=Rotation.from_rotvec(base[:,slots].reshape(-1,3)).as_quat().reshape(60,6,4)
                db=np.clip(np.abs(np.einsum('tjk,ujk->tuj',qb,qb)),0,1)
                # A permutation preserves the multiset, not original pair indices.
                assert np.max(np.abs(np.sort(dots.reshape(3600,6),axis=0)-np.sort(db.reshape(3600,6),axis=0)))<1e-6
            if j%7 in (4,5):assert np.array_equal(x[:,slots],np.broadcast_to(x[0,slots],(60,6,3)))
            physical.append(dict(example=j//7,control=meta['control'],amplitude_rad=amplitude,jerk_per_frame3=jerk))
        save('pre_score_quaternion_readback_v1.json',dict(status='ALL28_CONTROL_PHYSICAL_READBACK_PASS',measurements=physical,
            quaternion_scalar_checks=56,pairwise_distance_multiset_cases=8,arm_protected_cases=24,
            model_calls=0,parameter_updates=0))
        import torch
        import psutil
        torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(20261102)
        torch.use_deterministic_algorithms(True)
        assert not torch.cuda.is_initialized()
        sys.path.insert(0,str(BASE/'vendor'))
        from lib.model.critic import MotionCritic
        ckpt=torch.load(a['weights']['path'],map_location='cpu',weights_only=True)
        state=ckpt['model_state_dict'];assert state and all(k.startswith('module.') for k in state)
        model=MotionCritic(depth=3,dim_feat=256,dim_rep=512,mlp_ratio=4,device='cpu').cpu()
        model.load_state_dict({k[len('module.'):]:v for k,v in state.items()},strict=True)
        del state,ckpt
        model.eval();model.requires_grad_(False)
        assert not torch.cuda.is_initialized() and all(p.device.type=='cpu' for p in model.parameters())
        def state_hash():
            h=hashlib.sha256()
            for k,v in model.state_dict().items():
                assert v.device.type=='cpu'
                h.update(k.encode());h.update(v.contiguous().numpy().tobytes())
            return h.hexdigest()
        before=state_hash();rows=[];rss=0
        with torch.inference_mode():
            for j,x in enumerate(motions):
                assert time.monotonic()-started<120
                rss=max(rss,psutil.Process().memory_info().rss);assert rss<2<<30
                score=float(model.batch_critic(torch.from_numpy(x[None])).item());calls+=1
                assert np.isfinite(score)
                rows.append(dict(**physical[j],critic_score=score))
                print(json.dumps(dict(scored=calls,total=28)),flush=True)
        assert state_hash()==before and not torch.cuda.is_initialized()
        assert all(p.grad is None and not p.requires_grad for p in model.parameters())
        for i in range(4):
            baseline=rows[i*7]['critic_score']
            for row in rows[i*7:(i+1)*7]:row['score_minus_original']=row['critic_score']-baseline
        summary={}
        for name in [r['control'] for r in rows[:7]]:
            rr=[r for r in rows if r['control']==name]
            summary[name]=dict(count=4,scored_higher_than_original=sum(r['score_minus_original']>0 for r in rr),
                scored_lower_than_original=sum(r['score_minus_original']<0 for r in rr),
                score_changes=[r['score_minus_original'] for r in rr])
        for b in inputs:assert binding(Path(b['path']))==b
        save('result_v1.json',dict(status='PUBLIC_NATIVE28_CRITIC_RESPONSES_COMPLETE_NOT_BEAT_QUALIFIED',rows=rows,summary=summary,
            model_calls=calls,CPU_only=True,CUDA_initialized=False,model_state_sha256_before_after=before,
            parameter_updates=0,new_download_bytes=0,new_DiffSHEG_outputs=0,new_labels=0,
            seconds=time.monotonic()-started,peak_sampled_RSS_bytes=rss,
            quality_ordering='NOT_CERTIFIED: interventions are diagnostic, original examples are not assumed perfect',
            BEAT_transfer='NOT_EVALUATED',no_candidate_admission=True,no_R_trust_gate=True,queued_actions=[]))
        print(json.dumps(dict(status='CPU_RESPONSES_COMPLETE',summary=summary,seconds=time.monotonic()-started)),flush=True)
    except Exception as exc:
        save('failure_v1.json',dict(status='STOP',error=repr(exc),actual_model_calls=calls,parameter_updates=0,queued_actions=[]));raise


if __name__=='__main__':main()
