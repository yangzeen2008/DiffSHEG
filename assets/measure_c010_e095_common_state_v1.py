"""Cross-checkpoint queries on saved actual E9 states/history; no new ODE.

One existing first E32 case supplies the E9 reference trajectory only. The E32
candidate/head/cross fields are never loaded or used. This is an exposed train
source diagnostic, not the E095 five-validation-source panel or quality test.
"""
import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'logs/c010_e095_fixed_risk_20261025/attempt4'
TRACE=ROOT/'logs/c010_E32_state_history_20261026'
OLD=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
PRIOR=ROOT/'logs/c010_e095_regional_jerk_20261102'
OUT=ROOT/'logs/c010_e095_common_state_20261102'
PYTHON=ROOT/'.venv/Scripts/python.exe'


def read(p):return json.loads(Path(p).read_text('utf8'))


def helper():
    spec=importlib.util.spec_from_file_location('existing_fixed_readout',ROOT/'assets/measure_c010_e095_fixed_risk_v1.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.OUT==BASE
    return module


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def prepare():
    assert not OUT.exists(),'Exclusive single run, no automatic retries'
    h=helper();old=read(BASE/'protocol_v1.json');q=read(TRACE/'enabled_protocol_v1.json')
    done=read(TRACE/'actual_run/generation_result_v1.json');receipt=read(TRACE/'final_handoff_v1.json')
    assert done['states_unchanged'] and done['fields']==3200 and receipt['resources_closed']
    assert q['case']['index']==0 and q['case']['identity']==dict(clip='1_wayne_0_111_111',source_speaker_id=1,window_indices=[966,967,968,969],seed=1234)
    assert q['parent']['expected_model_state_sha256_from_archive']==old['models'][0]['state_sha256']
    trace=done['trace_binding'];feature=q['data']['development'][0]['generation_binding_copied_from_manifest']
    h.check(trace);h.check(feature)
    bindings=[trace,feature]
    for b in old['input_bindings']:
        if Path(b['path']).resolve() in { (OLD/'config.json').resolve(),(OLD/'source_snapshot.zip').resolve() }:
            h.check(b);bindings.append(b)
    for name,sha in old['archived_source_sha256'].items():
        b=h.bind(BASE/'archived_sources'/name);assert b['sha256']==sha;bindings.append(b)
    bindings += [h.bind(p) for p in (Path(__file__),ROOT/'assets/measure_c010_e095_fixed_risk_v1.py',
        TRACE/'enabled_protocol_v1.json',TRACE/'actual_run/generation_result_v1.json',TRACE/'final_handoff_v1.json',
        PRIOR/'region_definition_v1.json',PRIOR/'final_handoff_v1.json')]
    OUT.mkdir()
    save('protocol_v1.json',dict(status='FROZEN_BEFORE_COMMON_STATE_QUERY',models=old['models'],input_bindings=bindings,
        trace=trace,feature=feature,case=q['case']['identity'],arm_coordinates=q['arm_coordinates'],
        trace_members=['reference_full_state','reference_history','history_mask','reference_field','model_times','solver_grid'],
        scope='All800 saved E9 reference stages:4 windows x50 original steps x4 stages, all3 checkpoints, batch1',
        new_model_calls_cap=2400,scalar_fields_per_model=800,no_new_ODE_steps=True,no_history_feedback=True,
        labels_read=0,no_GT_free_bridge=True,no_GT_history_substitution=True,no_E32_candidate_or_head=True,
        source_boundary='One already-exposed TRAIN source Wayne111/seed1234, not the5 E095 validation sources; reference E9 path only',
        query='Same full192 current state, supplied own E9 history, mask, actual stage time, audio and speaker for all checkpoints',
        time_boundary='Saved model times FP32 were timestep/1000; multiply back in FP32, may differ one rounding unit. Gate full800 replay before any E14 query.',
        E9_replay_absolute=3e-6,E9_replay_relative=3e-5,
        E9_replay_scope='All24 raw arm field coordinates for all800 states, no E14 calls if any mismatch; no full192 old field available',
        outputs='Full192 raw fields for every query, unchanged state hash before/after; no alternative motion output',
        analysis='Anchor predicted x0=x-t*field to same known E9 history; local SO3 frame jerk energy, cold committed/conditioned seam/interior separately; no target error or naturalness score',
        averaging='Positive original RK4 quadrature weights abs(diff(grid))*[1,2,2,1]/6; this is saved-state diagnostic averaging, not integrating a candidate path',
        regions=['arms','left_arm','right_arm'],flow_bins=[0,.25,.5,.75,1],
        owner_seconds=540,worker_seconds=480,host_RSS_cap_bytes=4<<30,CUDA_allocated_cap_bytes=3<<30,CUDA_reserved_cap_bytes=4<<30,
        minimum_GPU_free_bytes=6<<30,minimum_host_available_bytes=8<<30,output_bytes_cap=128<<20,
        parameter_updates=0,backward_calls=0,RK4_calls=0,automatic_retries=0,queued_actions=[]))


def worker():
    import numpy as np
    import psutil
    import torch
    began=time.monotonic();p=read(OUT/'protocol_v1.json');calls=0;peak=0;states=[];captures=[];replay_max=0.
    h=helper()
    try:
        token=read(OUT/'owner_token_v1.json')
        assert token['pid'] in [a.pid for a in psutil.Process().parents()]
        assert psutil.Process(token['pid']).create_time()==token['create_time'] and os.environ.get('C010_COMMON_NONCE')==token['nonce']
        for b in p['input_bindings']:h.check(b)
        assert psutil.virtual_memory().available>=p['minimum_host_available_bytes']
        assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['minimum_GPU_free_bytes']
        torch.cuda.set_per_process_memory_fraction(p['CUDA_reserved_cap_bytes']/torch.cuda.get_device_properties(0).total_memory)
        h.install_archived_packages()
        from models.transformer import UniDiffuser
        torch.set_num_threads(4);torch.set_grad_enabled(False)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.use_deterministic_algorithms(True)
        def budget():
            nonlocal peak
            info=psutil.Process().memory_info();peak=max(peak,info.rss,getattr(info,'peak_wset',0))
            assert time.monotonic()-began<p['worker_seconds'] and not (OUT/'STOP').exists()
            assert peak<p['host_RSS_cap_bytes'] and calls<=p['new_model_calls_cap']
            assert torch.cuda.max_memory_allocated()<p['CUDA_allocated_cap_bytes'] and torch.cuda.max_memory_reserved()<p['CUDA_reserved_cap_bytes']
        with np.load(p['trace']['path'],allow_pickle=False) as z:
            trace={name:z[name].copy() for name in p['trace_members']}
        assert trace['reference_full_state'].shape==(4,50,4,34,192)
        assert trace['reference_history'].shape==(4,34,192) and trace['history_mask'].dtype==np.bool_
        assert trace['reference_field'].shape==(4,50,4,34,24)
        assert not trace['history_mask'][0].any() and trace['history_mask'][1:,:20].all() and not trace['history_mask'][1:,20:].any()
        assert all(np.isfinite(v).all() for v in trace.values())
        with np.load(p['feature']['path'],allow_pickle=False) as z:features={k:z[k].copy() for k in z.files}
        assert features['indices'].tolist()==p['case']['window_indices']
        cfg=read(OLD/'config.json');assert cfg['split_pos']==141 and cfg['classifier_free'] is False and cfg['rot_6d'] is False
        tensors={k:torch.from_numpy(v).to('cuda') for k,v in trace.items() if k not in ('solver_grid','reference_field')}
        features_gpu={k:torch.from_numpy(features[k]).to('cuda') for k in ('audio_emb','pretrain_aud_feat','person_id','length')}
        for model_row in p['models']:
            budget();h.check(model_row);opt=types.SimpleNamespace(**cfg);opt.device=torch.device('cuda:0')
            torch.manual_seed(241025)
            model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,aud_latent_dim=opt.audio_latent_dim,
                style_dim=opt.style_dim,num_frames=opt.n_poses,num_layers=opt.num_layers,latent_dim=opt.latent_dim,
                no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
            ckpt=torch.load(model_row['path'],map_location='cpu',mmap=True,weights_only=False)
            model.load_state_dict(ckpt['encoder'],strict=True);del ckpt
            model.requires_grad_(False);model.eval();model.to(opt.device)
            before=h.model_hash(model);assert before==model_row['state_sha256']
            values=np.empty((4,50,4,34,192),dtype=np.float32)
            def count(module,args):
                nonlocal calls
                budget();calls+=1
                with (OUT/'model_calls_v1.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(call=calls,model=model_row['name']))+'\n')
            hook=model.register_forward_pre_hook(count)
            try:
                for w in range(4):
                    condition=dict(gt=tensors['reference_history'][w:w+1],outpainting_mask=tensors['history_mask'][w:w+1])
                    kwargs=dict(audio_emb=features_gpu['audio_emb'][w],person_id=features_gpu['person_id'][w],length=features_gpu['length'][w],
                        pe_type=opt.PE,add_cond={'pretrain_aud_feat':features_gpu['pretrain_aud_feat'][w]},y=condition)
                    for step in range(50):
                        for stage in range(4):
                            x=tensors['reference_full_state'][w,step,stage].unsqueeze(0)
                            scaled=tensors['model_times'][0,w,step,stage].reshape(1)*1000.
                            versions=[(v,v._version) for v in (x,scaled,*condition.values(),kwargs['audio_emb'],kwargs['person_id'],kwargs['length'],kwargs['add_cond']['pretrain_aud_feat'])]
                            cpu_rng=torch.random.get_rng_state().clone();gpu_rng=torch.cuda.get_rng_state().clone()
                            with torch.no_grad():value=model(x,timesteps=scaled,**kwargs)
                            assert value.shape==x.shape and value.dtype==torch.float32 and torch.isfinite(value).all()
                            assert all(v._version==n for v,n in versions)
                            assert torch.equal(cpu_rng,torch.random.get_rng_state()) and torch.equal(gpu_rng,torch.cuda.get_rng_state())
                            actual=value[0].cpu().numpy();values[w,step,stage]=actual
                            if model_row['name']=='e9':
                                expected=trace['reference_field'][w,step,stage];delta=np.abs(actual[:,p['arm_coordinates']]-expected)
                                replay_max=max(replay_max,float(delta.max()))
                                assert np.all(delta<=p['E9_replay_absolute']+p['E9_replay_relative']*np.abs(expected)),('E9_REPLAY_MISMATCH',w,step,stage,float(delta.max()))
                        budget()
                assert h.model_hash(model)==before and all(v.grad is None and not v.requires_grad for v in model.parameters())
            finally:hook.remove()
            destination=OUT/(model_row['name']+'_fields_v1.npz')
            with destination.open('xb') as f:np.savez_compressed(f,field=values)
            states.append(dict(model=model_row['name'],state_sha256_before_after=before,frozen=True))
            captures.append(dict(model=model_row['name'],output=h.bind(destination)))
            save(model_row['name']+'_progress_v1.json',dict(completed=True,model_calls=calls,replay_max_absolute=replay_max))
            if model_row['name']=='e9':save('E9_replay_gate_v1.json',dict(status='PASS_ALL800_REFERENCE_FIELDS',checked_scalars=800*34*24,
                max_absolute_difference=replay_max,absolute_tolerance=p['E9_replay_absolute'],relative_tolerance=p['E9_replay_relative'],
                other_model_calls_before_pass=0,time_roundtrip_not_bitwise_certified=True))
            del model,values;gc.collect();torch.cuda.empty_cache()
        assert calls==2400 and len(captures)==3
        for b in p['input_bindings']:h.check(b)
        assert sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<p['output_bytes_cap']
        save('worker_result_v1.json',dict(status='COMPLETE_COMMON_ACTUAL_E9_STATE_QUERIES_NOT_ALTERNATIVE_ROLLOUT',model_calls=calls,
            states=states,captures=captures,E9_replay_max_absolute=replay_max,worker_seconds=time.monotonic()-began,
            host_RSS_peak_bytes=peak,GPU_allocated_peak_bytes=torch.cuda.max_memory_allocated(),GPU_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
            labels_read=0,backward_calls=0,parameter_updates=0,RK4_calls=0,new_motion_outputs=0,queued_actions=[]))
        print(json.dumps(dict(status='COMPLETE',model_calls=calls,seconds=time.monotonic()-began)),flush=True)
    except Exception as exc:
        save('worker_failure_v1.json',dict(status='STOP_NO_AUTO_RETRY',error=repr(exc),actual_model_calls=calls,completed_models=states,
            captures=captures,parameter_updates=0,queued_actions=[]));raise


def run():
    import psutil
    prepare();p=read(OUT/'protocol_v1.json');started=time.monotonic();nonce=os.urandom(24).hex()
    save('owner_token_v1.json',dict(pid=os.getpid(),create_time=psutil.Process().create_time(),nonce=nonce))
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',C010_COMMON_NONCE=nonce)
    with (OUT/'worker_stdout.txt').open('x',encoding='utf8') as stdout,(OUT/'worker_stderr.txt').open('x',encoding='utf8') as stderr:
        child=subprocess.Popen([str(PYTHON),'-B','-X','utf8',str(Path(__file__).resolve()),'--worker'],cwd=ROOT,env=env,stdout=stdout,stderr=stderr,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        reason=None;peak=0;seen={}
        while child.poll() is None:
            try:
                tree=[psutil.Process(child.pid)]+psutil.Process(child.pid).children(recursive=True)
                for proc in tree:seen[proc.pid]=proc.create_time()
                total=sum(proc.memory_info().rss for proc in tree if proc.is_running());peak=max(peak,total)
                if time.monotonic()-started>p['owner_seconds'] or total>p['host_RSS_cap_bytes'] or (OUT/'STOP').exists():
                    reason='OWNER_WALL_RSS_OR_STOP'
                    for proc in reversed(tree):
                        try:proc.kill()
                        except psutil.Error:pass
                    break
            except psutil.NoSuchProcess:pass
            time.sleep(.2)
        child.wait(timeout=20)
    remaining=[]
    for pid,created in seen.items():
        try:
            if psutil.Process(pid).create_time()==created:remaining.append(pid)
        except psutil.NoSuchProcess:pass
    ok=child.returncode==0 and reason is None and not remaining
    save('owner_result_v1.json',dict(status='COMPLETE_COMMON_STATE_ZERO_UPDATE' if ok else 'STOP_NO_AUTO_RETRY',exit_code=child.returncode,
        stop_reason=reason,worker_tree_exited=not remaining,remaining_pids=remaining,observed_processes=seen,
        wall_seconds=time.monotonic()-started,host_tree_RSS_peak_bytes=peak,parameter_updates=0,queued_actions=[]))
    print(json.dumps(read(OUT/'owner_result_v1.json')),flush=True)
    return 0 if ok else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true');args=parser.parse_args()
    if args.worker:worker()
    else:sys.exit(run())
