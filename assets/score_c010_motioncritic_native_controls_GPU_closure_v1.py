"""Explicit bounded GPU inference of all fixed public native controls.

No optimization, no new controls, no DiffSHEG weights/data. Reuses a successful
pre-score quaternion readback after the closed CPU attempt reaches its cap.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'logs/c010_motioncritic_native_controls_FP64_CPU_20261102'
CPU=ROOT/'logs/c010_motioncritic_explicit_CPU_response_20261102'
OUT=ROOT/'logs/c010_motioncritic_native_GPU_response_closure_20261102'


def read(p):return json.loads(p.read_text(encoding='utf8'))


def binding(p):
    h=hashlib.sha256();size=0
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b);size+=len(b)
    return dict(path=str(p),bytes=size,sha256=h.hexdigest())


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not OUT.exists(),'Separate complete GPU panel, never merge partial CPU scores'
    a=read(BASE/'preparation_result_v1.json');g=read(BASE/'generation_result_v1.json')
    prior=ROOT/'logs/c010_motioncritic_native_GPU_response_20261102'
    assert read(prior/'failure_v1.json')['actual_model_calls']==28
    cfail=read(CPU/'failure_v1.json');assert not (CPU/'result_v1.json').exists()
    assert 0<cfail['actual_model_calls']<28 and cfail['parameter_updates']==0
    audit=read(CPU/'pre_score_quaternion_readback_v1.json')
    assert audit['status']=='ALL28_CONTROL_PHYSICAL_READBACK_PASS'
    inputs=[binding(Path(__file__)),binding(prior/'failure_v1.json'),binding(prior/'plan_v1.json'),binding(BASE/'generation_result_v1.json'),binding(CPU/'plan_v1.json'),
            binding(CPU/'failure_v1.json'),binding(CPU/'pre_score_quaternion_readback_v1.json'),
            a['example'],a['weights'],g['output'],*a['vendor_bindings']]
    for b in inputs:assert binding(Path(b['path']))==b
    OUT.mkdir()
    save('plan_v1.json',dict(status='ALL28_PUBLIC_NATIVE_GPU_INFERENCE_FIXED_PANEL',inputs=inputs,
        prior_CPU_failure='120 second cap retained, partial calls not scored or used for choices',
        no_changed_controls=True,controls=28,maximum_model_calls=28,
        prior_GPU_scores_completed_but_not_published=28,total_prior_partial_CPU_calls=5,
        cleanup_change='Record remaining allocator cache then verify process exit; do not require process-internal CUDA allocator to be zero',
        score_wall_seconds=120,allocator_limit_bytes=1<<30,host_RSS_limit_bytes=2<<30,
        minimum_free_GPU_bytes=3<<30,batch_size=1,tf32=False,
        no_DiffSHEG_data_or_weights=True,no_training=True,no_adaptive_selection=True,
        no_candidate_admission=True,no_metric_replacement=True,queued_actions=[]))
    calls=0;started=time.monotonic()
    try:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
        import torch
        import numpy as np
        import psutil
        torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(20261102)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        assert torch.cuda.is_available()
        device=torch.device('cuda:0');torch.cuda.set_device(device)
        free,total=torch.cuda.mem_get_info();assert free>=3<<30
        torch.cuda.set_per_process_memory_fraction((1<<30)/total,device)
        torch.cuda.reset_peak_memory_stats(device)
        sys.path.insert(0,str(BASE/'vendor'))
        from lib.model.critic import MotionCritic
        checkpoint=torch.load(a['weights']['path'],map_location='cpu',weights_only=True)
        state=checkpoint['model_state_dict'];assert all(k.startswith('module.') for k in state)
        model=MotionCritic(depth=3,dim_feat=256,dim_rep=512,mlp_ratio=4,device='cpu')
        model.load_state_dict({k[7:]:v for k,v in state.items()},strict=True)
        del checkpoint,state
        model.eval();model.requires_grad_(False)
        def state_hash():
            h=hashlib.sha256()
            for k,v in model.state_dict().items():h.update(k.encode());h.update(v.cpu().contiguous().numpy().tobytes())
            return h.hexdigest()
        before=state_hash();model.to(device)
        with np.load(g['output']['path'],allow_pickle=False) as z:motions=z['motions']
        assert motions.shape==(28,60,25,3) and motions.dtype==np.float32
        rows=[];rss=0
        with torch.inference_mode():
            for j,x in enumerate(motions):
                assert time.monotonic()-started<120
                rss=max(rss,psutil.Process().memory_info().rss);assert rss<2<<30
                value=float(model.batch_critic(torch.from_numpy(x[None]).to(device)).item());calls+=1
                assert np.isfinite(value) and torch.cuda.max_memory_reserved(device)<=1<<30
                rows.append(dict(**audit['measurements'][j],critic_score=value))
        torch.cuda.synchronize(device)
        after=state_hash();assert before==after
        assert all(p.grad is None and not p.requires_grad for p in model.parameters())
        for i in range(4):
            baseline=rows[i*7]['critic_score']
            for row in rows[i*7:(i+1)*7]:row['score_minus_original']=row['critic_score']-baseline
        summary={}
        for name in [r['control'] for r in rows[:7]]:
            rr=[r for r in rows if r['control']==name]
            summary[name]=dict(count=4,higher=sum(r['score_minus_original']>0 for r in rr),
                lower=sum(r['score_minus_original']<0 for r in rr),score_changes=[r['score_minus_original'] for r in rr])
        peak_a=torch.cuda.max_memory_allocated(device);peak_r=torch.cuda.max_memory_reserved(device)
        for b in inputs:assert binding(Path(b['path']))==b
        save('scored_panel_v1.json',dict(rows=rows,summary=summary,model_calls=calls,model_state_sha256_before_after=before,parameter_updates=0))
        del model
        torch.cuda.empty_cache();torch.cuda.synchronize(device)
        result=dict(status='ALL28_PUBLIC_NATIVE_CRITIC_RESPONSES_COMPLETE_NOT_BEAT_QUALIFIED',
            rows=rows,summary=summary,model_calls=calls,parameter_updates=0,new_DiffSHEG_outputs=0,
            new_labels=0,model_state_sha256_before_after=before,seconds=time.monotonic()-started,
            device=torch.cuda.get_device_name(device),free_GPU_bytes_at_start=free,
            peak_GPU_allocated_bytes=peak_a,peak_GPU_reserved_bytes=peak_r,
            GPU_allocated_bytes_after_cleanup=torch.cuda.memory_allocated(device),
            peak_sampled_host_RSS_bytes=rss,partial_CPU_scores_used=False,prior_GPU_scores_used=False,
            process_exit_resource_check_required=True,prior_scope_model_calls=33,total_model_calls_including_current=33+calls,
            actual_BEAT_transfer='NOT_EVALUATED',quality_ordering='NOT_CERTIFIED',
            original_examples_not_assumed_perfect=True,no_R_trust_gate=True,no_candidate_admission=True,queued_actions=[])
        save('result_v1.json',result)
        print(json.dumps(dict(status=result['status'],summary=summary,seconds=result['seconds'],peak_GPU_reserved_bytes=peak_r)),flush=True)
    except Exception as exc:
        save('failure_v1.json',dict(status='STOP',error=repr(exc),actual_model_calls=calls,parameter_updates=0,queued_actions=[]));raise


if __name__=='__main__':main()
