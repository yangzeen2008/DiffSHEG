"""One bounded frozen-model 3-group factorial, saved actual supports only."""
import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'logs/c010_e095_own_path_20261102'
OUT=ROOT/'logs/c010_e095_free_groups_20261102'
OLD=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
DEFS=ROOT/'logs/c010_e095_regional_jerk_20261102/region_definition_v1.json'
PATTERNS=(1,2,3,4,5,6)  # bits: arms, other gesture, expression
PYTHON=ROOT/'.venv/Scripts/python.exe'


def read(p):return json.loads(Path(p).read_text('utf8'))


def bind(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def check(b):
    a=bind(b['path']);assert a['bytes']==b['bytes'] and a['sha256']==b['sha256'],b['path']


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def helper():
    spec=importlib.util.spec_from_file_location('saved_fixed_model_loader',ROOT/'assets/measure_c010_e095_fixed_risk_v1.py')
    h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
    return h


def mixed(reference,own,known,selected):
    import numpy as np
    return np.where((~known)[:,None,None,:,:]&selected[None,None,None,None,:],own,reference)


def prepare():
    assert not OUT.exists(),'Exclusive single scope, no automatic retry'
    import numpy as np
    previous=read(SOURCE/'protocol_v1.json');worker=read(SOURCE/'worker_result_v1.json')
    assert read(SOURCE/'CPU_closure_recovery_v1.json')['resources_closed_now']
    assert read(SOURCE/'independent_audit_v1.json')['status']=='PASS'
    definitions=read(DEFS);arms=sorted(3*i+j for i in definitions['groups']['arms'] for j in range(3))
    groups=[arms,sorted(set(range(141))-set(arms)),list(range(141,192))]
    assert list(map(len,groups))==[24,117,51] and sorted(sum(groups,[]))==list(range(192))
    bindings=previous['input_bindings']+[bind(SOURCE/n) for n in ('protocol_v1.json','worker_result_v1.json',
        'final_handoff_v1.json','independent_audit_v1.json','CPU_closure_recovery_v1.json')]
    bindings += [c['output'] for c in worker['captures']]
    bindings += [bind(p) for p in (Path(__file__),DEFS,ROOT/'assets/measure_c010_e095_fixed_risk_v1.py',
        ROOT/'logs/c010_e095_state_carry_CPU_20261102/final_handoff_v1.json')]
    bindings=list({b['path']:b for b in bindings}.values())
    for b in bindings:check(b)
    OUT.mkdir()
    protocol=dict(status='FROZEN_BEFORE_SAME_CHECKPOINT_FREE_GROUP_FACTORIAL',models=previous['models'],
        input_bindings=bindings,trace=previous['trace'],feature=previous['feature'],old_fields=previous['old_fields'],
        own_captures=worker['captures'],case=previous['case'],group_names=['arms','other_gesture','expression'],
        groups=groups,patterns=list(PATTERNS),pattern_bits='bit0 arms24, bit1 other gesture117, bit2 expression51; 1 selects own free state',
        reuse='000=old RR and111=old CR, fixed E9 known/history; no endpoint re-query or new RK4 integration',
        question='Which free input groups and factorial interactions affect the field, separated from direct clean-state carry?',
        readouts=['Matched input X_group-tF_group','Fixed full-own carry X_C-tF_group to isolate field response'],
        analysis='All800 stages, both models, native6x10-frame spans, both hands; world amplitude/position and local arm dynamics; all/five step bins/four old flow bins. Signed full factorial/Mobius interactions, not causal shares.',
        primary=dict(model='low_lr',global_span='40:50',hand='RightHand',attention_steps=[21,40],all_stages_retained=True,previously_exposed=True),
        source_boundary='One repeatedly exposed TRAIN Wayne111/seed1234; no independent confirmation or target uniqueness claim',
        new_model_calls_cap=9600,per_model_calls=4800,new_sampling=0,backward_calls=0,parameter_updates=0,labels_read=0,
        owner_seconds=1160,worker_seconds=1100,host_RSS_cap_bytes=4<<30,CUDA_allocated_cap_bytes=3<<30,
        CUDA_reserved_cap_bytes=4<<30,minimum_GPU_free_bytes=6<<30,minimum_host_available_bytes=8<<30,
        output_bytes_cap=384<<20,automatic_retries=0,queued_actions=[])
    save('protocol_v1.json',protocol)
    with np.load(previous['trace']['path'],allow_pickle=False) as z:
        reference=z['reference_full_state'];known=z['history_mask']
    witnesses=[];checks=0
    for cap in worker['captures']:
        with np.load(cap['output']['path'],allow_pickle=False) as z:own=z['own_state']
        for pattern in range(8):
            selected=np.zeros(192,dtype=bool)
            for bit,coords in enumerate(groups):
                if pattern&(1<<bit):selected[coords]=True
            value=mixed(reference,own,known,selected)
            expected=reference.copy()
            # Independent CPU construction: explicit frame/channel assignment.
            for w in range(4):
                for frame in range(34):
                    coords=[c for c in range(192) if selected[c] and not known[w,frame,c]]
                    expected[w,:,:,frame,coords]=own[w,:,:,frame,coords]
            assert np.array_equal(value,expected)
            checks+=value.size
            witnesses.append(dict(model=cap['model'],pattern=pattern,sha256=hashlib.sha256(value.tobytes()).hexdigest()))
    save('CPU_input_factorial_v1.json',dict(status='PASS_ALL_GROUP_INPUTS_FULL_SAVED_SUPPORT',
        groups_partition_192=True,group_dimensions=[24,117,51],known_reference_package_unchanged=True,
        scalar_input_checks=checks,witnesses=witnesses,new_model_calls=0,parameter_updates=0))


def worker():
    import numpy as np
    import psutil
    import torch
    p=read(OUT/'protocol_v1.json');began=time.monotonic();calls=0;peak=0;captures=[];states=[]
    try:
        token=read(OUT/'owner_token_v1.json')
        assert any(x.pid==token['pid'] and x.create_time()==token['create_time'] for x in psutil.Process().parents())
        assert os.environ.get('C010_FREE_GROUP_NONCE')==token['nonce']
        assert read(OUT/'CPU_input_factorial_v1.json')['status'].startswith('PASS_')
        for b in p['input_bindings']:check(b)
        assert psutil.virtual_memory().available>=p['minimum_host_available_bytes']
        assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['minimum_GPU_free_bytes']
        torch.cuda.set_per_process_memory_fraction(p['CUDA_reserved_cap_bytes']/torch.cuda.get_device_properties(0).total_memory)
        torch.set_num_threads(4);torch.set_grad_enabled(False)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
        def budget():
            nonlocal peak
            peak=max(peak,psutil.Process().memory_info().rss)
            assert time.monotonic()-began<p['worker_seconds'] and not (OUT/'STOP').exists()
            assert peak<p['host_RSS_cap_bytes'] and calls<=p['new_model_calls_cap']
            assert torch.cuda.max_memory_allocated()<p['CUDA_allocated_cap_bytes'] and torch.cuda.max_memory_reserved()<p['CUDA_reserved_cap_bytes']
        with np.load(p['trace']['path'],allow_pickle=False) as z:
            ref=z['reference_full_state'];history=z['reference_history'];known=z['history_mask'];times=z['model_times'][0]
        with np.load(p['feature']['path'],allow_pickle=False) as z:features={k:z[k] for k in ('audio_emb','pretrain_aud_feat','person_id','length','indices')}
        assert features['indices'].tolist()==p['case']['window_indices']
        h=helper();h.install_archived_packages()
        from models.transformer import UniDiffuser
        cfg=read(OLD/'config.json');assert cfg['split_pos']==141 and cfg['classifier_free'] is False
        fg={k:torch.from_numpy(features[k]).cuda() for k in ('audio_emb','pretrain_aud_feat','person_id','length')}
        rh=torch.from_numpy(history).cuda();mask=torch.from_numpy(known).cuda()
        for model_row in p['models']:
            budget();check(model_row);opt=types.SimpleNamespace(**cfg);opt.device=torch.device('cuda:0')
            torch.manual_seed(241025)
            model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,aud_latent_dim=opt.audio_latent_dim,
                style_dim=opt.style_dim,num_frames=opt.n_poses,num_layers=opt.num_layers,latent_dim=opt.latent_dim,
                no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
            ckpt=torch.load(model_row['path'],map_location='cpu',mmap=True,weights_only=False)
            model.load_state_dict(ckpt['encoder'],strict=True);del ckpt
            model.requires_grad_(False);model.eval();model.cuda();before=h.model_hash(model)
            assert before==model_row['state_sha256']
            with np.load(next(x['output']['path'] for x in p['own_captures'] if x['model']==model_row['name']),allow_pickle=False) as z:
                own=z['own_state'];fullcr=z['field_CR']
            with np.load(next(x['output']['path'] for x in p['old_fields'] if x['model']==model_row['name']),allow_pickle=False) as z:rr=z['field']
            values=np.empty((6,4,50,4,34,192),dtype=np.float32);inputs=[];model_start=calls;ctx={}
            def count(module,args):
                nonlocal calls
                budget();calls+=1
                with (OUT/'model_calls_v1.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(call=calls,model=model_row['name'],**ctx))+'\n')
            hook=model.register_forward_pre_hook(count)
            try:
                for pi,pattern in enumerate(PATTERNS):
                    selected=np.zeros(192,dtype=bool)
                    for bit,coords in enumerate(p['groups']):
                        if pattern&(1<<bit):selected[coords]=True
                    state=mixed(ref,own,known,selected)
                    witness=hashlib.sha256(state.tobytes()).hexdigest()
                    expected=next(r['sha256'] for r in read(OUT/'CPU_input_factorial_v1.json')['witnesses'] if r['model']==model_row['name'] and r['pattern']==pattern)
                    assert witness==expected;inputs.append(dict(pattern=pattern,sha256=witness))
                    tensor=torch.from_numpy(state).cuda()
                    for w in range(4):
                        kwargs=dict(audio_emb=fg['audio_emb'][w],person_id=fg['person_id'][w],length=fg['length'][w],pe_type=opt.PE,
                            add_cond={'pretrain_aud_feat':fg['pretrain_aud_feat'][w]},y=dict(gt=rh[w:w+1],outpainting_mask=mask[w:w+1]))
                        for step in range(50):
                            for stage in range(4):
                                x=tensor[w,step,stage].unsqueeze(0);scaled=torch.tensor([times[w,step,stage]],device='cuda')*1000.
                                ctx.update(pattern=pattern,window=w,step=step,stage=stage)
                                vv=[(v,v._version) for v in (x,scaled,rh,mask,*fg.values())]
                                rng=torch.random.get_rng_state();grng=torch.cuda.get_rng_state()
                                out=model(x,timesteps=scaled,**kwargs)
                                assert out.shape==(1,34,192) and out.dtype==torch.float32 and torch.isfinite(out).all()
                                assert all(v._version==n for v,n in vv)
                                assert torch.equal(rng,torch.random.get_rng_state()) and torch.equal(grng,torch.cuda.get_rng_state())
                                values[pi,w,step,stage]=out[0].cpu().numpy()
                        budget()
                    # Archived triangular architecture: expression field has no gesture-state input.
                    expr_expected=fullcr[...,141:] if pattern&4 else rr[...,141:]
                    assert np.array_equal(values[pi,...,141:],expr_expected),'Unexpected gesture-to-expression state dependence'
                    print(json.dumps(dict(model=model_row['name'],pattern=pattern,calls=calls,seconds=time.monotonic()-began)),flush=True)
                    del tensor,state
                assert calls-model_start==4800 and h.model_hash(model)==before
                assert all(v.grad is None and not v.requires_grad for v in model.parameters())
            finally:hook.remove()
            destination=OUT/(model_row['name']+'_group_fields_v1.npz')
            with destination.open('xb') as f:np.savez_compressed(f,field=values,patterns=np.asarray(PATTERNS))
            captures.append(dict(model=model_row['name'],output=bind(destination),input_witnesses=inputs))
            states.append(dict(model=model_row['name'],state_sha256_before_after=before,frozen=True,calls=4800))
            save(model_row['name']+'_progress_v1.json',dict(completed=True,calls=calls))
            del model,values,own,rr,fullcr,out;gc.collect();torch.cuda.empty_cache()
        assert calls==9600
        for b in p['input_bindings']:check(b)
        budget();assert sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<p['output_bytes_cap']
        save('worker_result_v1.json',dict(status='COMPLETE_SAME_E14_FREE_GROUP_FACTORIAL',model_calls=calls,
            captures=captures,states=states,seconds=time.monotonic()-began,host_RSS_peak_bytes=peak,
            CUDA_allocated_peak_bytes=torch.cuda.max_memory_allocated(),CUDA_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
            expression_field_gesture_invariance='PASS_ALL6_PATTERNS_ALL800_STAGES_FULL51',
            new_sampling=0,backward_calls=0,parameter_updates=0,labels_read=0,automatic_retries=0,queued_actions=[]))
    except Exception as exc:
        save('worker_failure_v1.json',dict(status='STOP_NO_AUTO_RETRY',error=repr(exc),actual_model_calls=calls,
            captures=captures,completed_models=states,parameter_updates=0,queued_actions=[]));raise


def run():
    import psutil
    prepare();p=read(OUT/'protocol_v1.json');started=time.monotonic();nonce=os.urandom(24).hex()
    save('owner_token_v1.json',dict(pid=os.getpid(),create_time=psutil.Process().create_time(),nonce=nonce))
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',C010_FREE_GROUP_NONCE=nonce)
    with (OUT/'worker_stdout.txt').open('x',encoding='utf8') as stdout,(OUT/'worker_stderr.txt').open('x',encoding='utf8') as stderr:
        child=subprocess.Popen([str(PYTHON),'-B','-X','utf8',str(Path(__file__).resolve()),'--worker'],cwd=ROOT,env=env,
            stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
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
    save('owner_result_v1.json',dict(status='COMPLETE_FREE_GROUP_ZERO_UPDATE' if ok else 'STOP_NO_AUTO_RETRY',
        exit_code=child.returncode,stop_reason=reason,worker_tree_exited=not remaining,remaining_pids=remaining,
        observed_processes=seen,wall_seconds=time.monotonic()-started,host_tree_RSS_peak_bytes=peak,
        parameter_updates=0,queued_actions=[]))
    print(json.dumps(read(OUT/'owner_result_v1.json')),flush=True)
    return 0 if ok else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true');args=parser.parse_args()
    if args.worker:worker()
    else:sys.exit(run())
