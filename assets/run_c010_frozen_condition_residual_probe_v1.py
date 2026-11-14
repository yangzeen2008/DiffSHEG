"""One E9 fixed-action/audio-correspondence proxy screen; no sampler or AD.

This velocity-regression residual is NOT a likelihood, calibrated semantic
judge, complete training risk, quality metric or a training authorization.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
BASE_OUT=ROOT/'logs/c010_frozen_condition_residual_probe_20261025'
OUT=BASE_OUT/'zero_call_repair_v2'
OLD=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
PYTHON=ROOT/'.venv/Scripts/python.exe'


def read(path):return json.loads(Path(path).read_text('utf8'))


def require(ok,message):
    if not ok:raise ValueError(message)


def binding(path):
    path=Path(path);h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return dict(path=str(path),bytes=path.stat().st_size,sha256=h.hexdigest())


def bound(row):
    now=binding(row['path']);require(now['sha256']==row['sha256'] and now['bytes']==row['bytes'],'Changed bound input: '+row['path'])


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def prepare():
    failed=read(BASE_OUT/'owner_receipt_v1.json');failure=read(BASE_OUT/'worker_failure_v1.json')
    require(failed['actual_field_calls']==0 and failed['resources_closed']
            and failure['type']=='KeyError' and failure['message']=="'model_forward_calls_total'",'Only bound zero-field startup repair allowed')
    OUT.mkdir(exist_ok=False)
    library=read(ROOT/'logs/c010_reference_retrieval_baseline_20261024_r3/plan_v1.json')
    old=read(ROOT/'logs/c010_arm_eight_update_screen_20261025/actual_run/runtime_protocol_v1.json')
    risk=read(ROOT/'logs/c010_e095_fixed_risk_20261025/protocol_v1.json')
    sources=library['monitor_sources'];require(len(sources)==8,'Existing eight exposed monitor sources only')
    pairs=[]
    for speaker in (1,2,3,4):
        group=[i for i,v in enumerate(sources) if v['source_speaker_id']==speaker]
        require(len(group)==2,'Exactly two existing clips per speaker');pairs.append(group)
    files=[Path(__file__),OLD/'config.json',OLD/'protocol.json',OLD/'source_snapshot.zip',
           ROOT/'logs/c010_reference_retrieval_baseline_20261024_r3/plan_v1.json',
           ROOT/'logs/c010_e095_fixed_risk_20261025/protocol_v1.json',
           ROOT/'logs/c010_condition_evidence_roles_20261025/capability_result_v1.json',
           ROOT/'models/transformer.py',ROOT/'models/flow_matching.py',ROOT/'utils/rollout_stage0.py',
           ROOT/'utils/c010_arm_dual_executor.py',ROOT/'assets/e580_paired_recipe_methods_v1.py',
           ROOT/'assets/measure_c010_e095_fixed_risk_v1.py']
    banks={}
    for key in ('generation_bank','scoring_bank'):
        row=library[key];p=ROOT/row['path'];actual=binding(p)
        require(actual['sha256']==row['sha256'] and actual['bytes']==row['bytes'],'Previously opened bank changed');files.append(p)
        banks[key]=actual
    parent=old['fixed_spec']['parent']
    plan=dict(schema='c010_frozen_condition_residual_correspondence_v1',
        scope='One exposed fixed8-source source-correspondence screen, primary frozen FM velocity MSE only',
        score='S(C,X)=mean_z,t ||v_E9((1-t)X+t*z,1000*t,C)-(z-X)||^2; X is the candidate recorded first34-frame motion, no known prefix',
        no_likelihood_or_calibration_claim=True,not_original_total_training_loss=True,
        sources=sources,same_speaker_pairs=pairs,banks=banks,
        candidate_slice='gt_normalized[:,0:34,:] of already opened E580 monitor scoring bank',
        condition_slice='aud_feat/pretrain_aud_feat/id[:,0] of same existing generation bank',
        condition_changes='For each fixed X_i, compare C_i and the other clip C_j of its speaker; all other inputs held fixed',
        flow_times=risk['flow_times'],seeds=risk['seeds'],
        noise_rule='CPU local Generator seed=base_seed+104729*candidate_index; same z for both conditions and all8 times; no selection',
        readouts=dict(primary=['gesture141','expression51'],secondary=['arms24']),
        decision='Only retain as source-correspondence proxy if BOTH primary regions favor original C in EACH of four speaker-pair means beyond numeric tolerance. Report all8 candidate differences; no p-values or semantic-validity claim.',
        numeric_tolerance='per candidate:1e-6+2e-5*max(abs(correct_score),abs(wrong_score)); group margin is mean candidate tolerance',
        failure_action='Stop this fixed proxy, no alternative time/seed/region/score selection',
        parent=dict(path=str(ROOT/parent['checkpoint']),sha256=parent['expected_checkpoint_sha256_from_archive'],state_sha256=parent['expected_model_state_sha256_from_archive']),
        limits=dict(field_calls=256,worker_seconds=300,watchdog_seconds=330,RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,
                    minimum_host_available_bytes=10<<30,minimum_GPU_free_bytes=8<<30,output_bytes=8<<20),
        batch_size=1,precision='FP32 eval deterministic no_grad',RK4_calls=0,parameter_VJPs=0,optimizer_updates=0,
        old_retrieval_and_ES_stops_preserved=True,training_admission=False,automatic_retries=0,queued_actions=[],
        zero_field_startup_repair=dict(original_owner_clock_retained=True,
            original_deadline=read(BASE_OUT/'owner_token_v1.json')['deadline'],prior_actual_field_calls=0,
            repaired_only='Initialize existing EvaluationGuard model_forward_calls_total counter'),
        input_bindings=[binding(p) for p in files])
    require(plan['flow_times']==[(i+.5)/8 for i in range(8)] and plan['seeds']==[241026,241027],'Reuse already frozen risk grid, no time/seed tuning')
    save('frozen_protocol_v1.json',plan)
    require(not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules),'No-model preparation')
    save('pre_model_audit_v1.json',dict(status='PASS_FIXED256_FIELD_SCREEN_PREPARATION',checkpoint_content_reads=0,array_values_loaded=0,new_model_calls=0,
        frozen_protocol_sha256=binding(OUT/'frozen_protocol_v1.json')['sha256'],scope_not_generation_or_training=True))
    print(json.dumps(dict(status='FIXED_CONDITION_PROXY_PREPARED',maximum_field_calls=256)))


def worker():
    import types
    import psutil
    import numpy as np
    import torch
    began=time.monotonic();p=read(OUT/'frozen_protocol_v1.json');token=read(OUT/'owner_token_v1.json');limits=p['limits']
    require(os.environ.get('C010_CONDITION_PROXY_NONCE')==token['nonce'] and any(a.pid==token['pid'] and a.create_time()==token['create_time'] for a in psutil.Process().parents()),'Bound original owner required')
    calls=0;peak=0;model=None;hook=None;failure=None;state_ok=False;rows=[];status='STARTED'
    def budget():
        nonlocal peak
        m=psutil.Process().memory_info();peak=max(peak,m.rss,getattr(m,'peak_wset',0))
        require(time.monotonic()<token['deadline'] and not (OUT/'STOP').exists(),'Deadline or STOP')
        require(peak<=limits['RSS_bytes'],'Host memory cap')
        if torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=limits['GPU_allocated_bytes'] and torch.cuda.max_memory_reserved()<=limits['GPU_reserved_bytes'],'GPU memory caps')
    def count(module,args):
        nonlocal calls
        budget();require(calls<256,'No extra field calls');calls+=1
    try:
        for item in p['input_bindings']:bound(item)
        require(psutil.virtual_memory().available>=limits['minimum_host_available_bytes'],'Host reserve')
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=limits['minimum_GPU_free_bytes'],'GPU reserve')
        torch.set_num_threads(4);torch.set_grad_enabled(False);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
        route_dataset_leaves()
        from models.transformer import UniDiffuser
        from assets.measure_c010_e095_fixed_risk_v1 import model_hash
        from utils.rollout_stage0 import _EvaluationGuard
        from utils.c010_arm_dual_executor import _stable_rng,arm_coordinates
        require(binding(p['parent']['path'])['sha256']==p['parent']['sha256'],'Original E9 file')
        opt=types.SimpleNamespace(**read(OLD/'config.json'));opt.device=torch.device('cuda:0')
        model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,aud_latent_dim=opt.audio_latent_dim,
            style_dim=opt.style_dim,num_frames=opt.n_poses,num_layers=opt.num_layers,latent_dim=opt.latent_dim,
            no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
        checkpoint=torch.load(str(p['parent']['path']),map_location='cpu',mmap=True,weights_only=False)
        model.load_state_dict(checkpoint['encoder'],strict=True);del checkpoint
        model.to(opt.device).eval().requires_grad_(False)
        require(model_hash(model)==p['parent']['state_sha256'],'Original E9 state')
        versions=[(v,v._version) for v in model.state_dict(keep_vars=True).values()]
        with np.load(p['banks']['generation_bank']['path'],allow_pickle=False) as z:
            audio=z['aud_feat'][:,0].copy();hubert=z['pretrain_aud_feat'][:,0].copy();ids=z['id'][:,0].copy();indices=z['indices'].copy()
        with np.load(p['banks']['scoring_bank']['path'],allow_pickle=False) as z:motions=z['gt_normalized'][:,:34].copy()
        require(motions.shape==(8,34,192) and audio.shape==(8,34,128) and hubert.shape==(8,34,1024),'Fixed first-window arrays')
        for i,source in enumerate(p['sources']):
            require(indices[i].tolist()==source['window_indices'] and int(ids[i,0])==source['speaker_bank_value'],'Bound source index and ID')
        raw=[];guard_counts={'model_forward_calls_total':0};guard=_EvaluationGuard(model,budget,guard_counts)
        hook=model.register_forward_pre_hook(count)
        regions={'gesture141':torch.arange(141,device=opt.device),'expression51':torch.arange(141,192,device=opt.device),'arms24':torch.tensor(arm_coordinates(),device=opt.device)}
        partner={a:b for left,right in p['same_speaker_pairs'] for a,b in ((left,right),(right,left))}
        rng=torch.get_rng_state().clone();gpu_rng=torch.cuda.get_rng_state().clone()
        for i in range(8):
            x=torch.from_numpy(motions[i:i+1]).to(opt.device)
            for seed in p['seeds']:
                gen=torch.Generator().manual_seed(seed+104729*i)
                z=torch.randn(x.shape,generator=gen,dtype=torch.float32).to(opt.device)
                target=z-x
                for tau in p['flow_times']:
                    state=(1-tau)*x+tau*z
                    for condition in (i,partner[i]):
                        c=p['sources'][condition]
                        person=torch.nn.functional.one_hot(torch.tensor([int(ids[condition,0])],device=opt.device),num_classes=30).float()
                        features=dict(audio_emb=torch.from_numpy(audio[condition:condition+1]).to(opt.device),person_id=person,
                            length=torch.tensor([34],device=opt.device),pe_type=opt.PE,
                            add_cond={'pretrain_aud_feat':torch.from_numpy(hubert[condition:condition+1]).to(opt.device)},
                            y={'gt':torch.zeros_like(state),'outpainting_mask':torch.zeros_like(state,dtype=torch.bool)})
                        with _stable_rng(opt.device):v=guard(state,timesteps=torch.tensor([tau*1000],device=opt.device),**features)
                        require(v.shape==x.shape and v.dtype==torch.float32 and torch.isfinite(v).all(),'Finite original field')
                        err=(v-target).square()
                        raw.append(dict(candidate=i,condition=condition,matched=i==condition,seed=seed,tau=tau,
                            losses={name:float(err.index_select(-1,dims).mean().cpu()) for name,dims in regions.items()}))
        require(calls==256 and len(raw)==256,'Exactly fixed256 forward calls')
        require(torch.equal(rng,torch.get_rng_state()) and torch.equal(gpu_rng,torch.cuda.get_rng_state()),'No global RNG drift')
        state_ok=model_hash(model)==p['parent']['state_sha256'] and all(v._version==version for v,version in versions)
        require(state_ok and all(param.grad is None and not param.requires_grad for param in model.parameters()),'No model/gradient-buffer updates')
        for i in range(8):
            values={}
            for region in regions:
                matched=sum(r['losses'][region] for r in raw if r['candidate']==i and r['matched'])/16
                swapped=sum(r['losses'][region] for r in raw if r['candidate']==i and not r['matched'])/16
                values[region]=dict(matched=matched,swapped=swapped,delta=swapped-matched,tolerance=1e-6+2e-5*max(abs(matched),abs(swapped)))
            rows.append(dict(candidate=i,clip=p['sources'][i]['clip'],speaker=p['sources'][i]['source_speaker_id'],scores=values))
        groups=[]
        for left,right in p['same_speaker_pairs']:
            scores={region:dict(delta=(rows[left]['scores'][region]['delta']+rows[right]['scores'][region]['delta'])/2,
                tolerance=(rows[left]['scores'][region]['tolerance']+rows[right]['scores'][region]['tolerance'])/2) for region in regions}
            groups.append(dict(speaker=p['sources'][left]['source_speaker_id'],scores=scores))
        retained=all(g['scores'][region]['delta']>g['scores'][region]['tolerance'] for g in groups for region in ('gesture141','expression51'))
        status='RETAIN_SOURCE_CORRESPONDENCE_PROXY_ONLY_NOT_SEMANTIC_JUDGE' if retained else 'STOP_FROZEN_RESIDUAL_PROXY_NO_RECIPE_OR_TRAINING'
        save('score_result_v1.json',dict(status=status,raw256=raw,source_rows=rows,speaker_pairs=groups,
            total_field_calls=256,model_state_unchanged=state_ok,gradients_enabled=False,model_VJPs=0,
            RK4_calls=0,new_generated_motion=0,optimizer_updates=0,validated_semantic_judge=False,
            source_correspondence_only=True,no_likelihood_or_quality_claim=True,training_admission=False,queued_actions=[]))
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
        status='RUNTIME_STOP_NO_RETRY';save('worker_failure_v1.json',failure)
    finally:
        if hook is not None:hook.remove()
        save('worker_result_v1.json',dict(status=status,actual_field_calls=calls,model_state_unchanged=state_ok,failure=failure,
            peak_worker_RSS_bytes=peak,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
            worker_seconds=time.monotonic()-began,model_VJPs=0,optimizer_updates=0,automatic_retry=False))


def run():
    import psutil
    p=read(OUT/'frozen_protocol_v1.json');audit=read(OUT/'pre_model_audit_v1.json')
    require(audit['frozen_protocol_sha256']==binding(OUT/'frozen_protocol_v1.json')['sha256'],'Bound preparation required')
    for item in p['input_bindings']:bound(item)
    require(not (OUT/'owner_token_v1.json').exists(),'One actual attempt only')
    old_token=read(BASE_OUT/'owner_token_v1.json');start=old_token['deadline']-300
    require(time.monotonic()<old_token['deadline'],'Original worker clock expired; no budget reset')
    token=dict(pid=os.getpid(),create_time=psutil.Process().create_time(),nonce=os.urandom(24).hex(),deadline=old_token['deadline'],watchdog=old_token['watchdog'])
    save('owner_token_v1.json',token)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',C010_CONDITION_PROXY_NONCE=token['nonce'],OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    tracked={};stop=None;peak=0
    with (OUT/'worker_stdout.txt').open('x',encoding='utf8') as stdout,(OUT/'worker_stderr.txt').open('x',encoding='utf8') as stderr:
        child=subprocess.Popen([str(PYTHON),'-B','-X','utf8',str(Path(__file__).resolve()),'--worker'],cwd=ROOT,env=env,stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        while child.poll() is None:
            try:
                tree=[psutil.Process(child.pid)]+psutil.Process(child.pid).children(recursive=True);rss=0
                for proc in tree:tracked[proc.pid]=proc.create_time();rss+=proc.memory_info().rss
                peak=max(peak,rss)
                size=sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())
                if time.monotonic()>token['watchdog'] or rss>8<<30 or size>8<<20 or (OUT/'STOP').exists():
                    stop='OWNED_STOP'
                    for proc in reversed(tree):
                        try:proc.kill()
                        except psutil.Error:pass
                    break
            except psutil.NoSuchProcess:pass
            time.sleep(.25)
        child.wait(timeout=20)
    alive=[]
    for pid,created in tracked.items():
        try:
            if psutil.Process(pid).create_time()==created and psutil.Process(pid).is_running():alive.append(pid)
        except psutil.NoSuchProcess:pass
    result=read(OUT/'worker_result_v1.json') if (OUT/'worker_result_v1.json').exists() else dict(status='WORKER_RESULT_MISSING',actual_field_calls=None)
    receipt=dict(status=result['status'] if not stop and child.returncode==0 and not alive else 'OWNED_RUNTIME_STOP',actual_field_calls=result['actual_field_calls'],
        exit_code=child.returncode,stop_reason=stop,resources_closed=not alive,remaining_PIDs=alive,owner_seconds=time.monotonic()-start,peak_tree_RSS_bytes=peak,
        optimizer_updates=0,model_VJPs=0,new_generated_motion=0,training_admission=False,queued_actions=[])
    save('owner_receipt_v1.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for name in ('prepare','run','worker'):g.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if args.prepare:prepare()
    elif args.run:run()
    else:worker()
