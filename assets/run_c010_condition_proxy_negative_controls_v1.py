"""Fixed timing/static falsification of the frozen E9 residual proxy.

Reuse original256 baseline scores; score two deterministic input controls,
never generate motions, compute model derivatives or update parameters.
"""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'logs/c010_condition_proxy_negative_controls_20261025'
BASE=ROOT/'logs/c010_frozen_condition_residual_probe_20261025/zero_call_repair_v2'
OLD=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
PYTHON=ROOT/'.venv/Scripts/python.exe'
VARIANTS=('interleaved','static_midpoint')


def read(path):return json.loads(Path(path).read_text('utf8'))


def require(ok,message):
    if not ok:raise ValueError(message)


def binding(path):
    path=Path(path);h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return dict(path=str(path),bytes=path.stat().st_size,sha256=h.hexdigest())


def bound(row):
    b=binding(row['path']);require(b['sha256']==row['sha256'] and b['bytes']==row['bytes'],'Changed bound input: '+row['path'])


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def prepare():
    OUT.mkdir(exist_ok=False)
    baseline=read(BASE/'score_result_v1.json');prior=read(BASE/'frozen_protocol_v1.json')
    require(baseline['total_field_calls']==256 and baseline['model_state_unchanged'],'Completed original proxy only')
    for item in prior['input_bindings']:bound(item)
    permutation=[j for i in range(15) for j in (i,i+15)]+list(range(30,34))
    require(sorted(permutation)==list(range(34)) and permutation[0]==0 and permutation[29]==29,'Fixed bijection/endpoints')
    files=[Path(__file__),BASE/'frozen_protocol_v1.json',BASE/'score_result_v1.json',BASE/'worker_result_v1.json',
           ROOT/'models/transformer.py',ROOT/'models/flow_matching.py',ROOT/'utils/rollout_stage0.py',
           ROOT/'utils/c010_arm_dual_executor.py',ROOT/'assets/e580_paired_recipe_methods_v1.py',
           ROOT/'assets/measure_c010_e095_fixed_risk_v1.py',OLD/'config.json',OLD/'protocol.json',OLD/'source_snapshot.zip',
           ROOT/'datasets/beat_bvh_layout.py']
    plan=dict(schema='c010_fixed_proxy_timing_static_falsification_v1',prior_protocol_sha256=binding(BASE/'frozen_protocol_v1.json')['sha256'],
        sources=prior['sources'],same_speaker_pairs=prior['same_speaker_pairs'],banks=prior['banks'],parent=prior['parent'],
        score=prior['score'],flow_times=prior['flow_times'],seeds=prior['seeds'],noise_rule=prior['noise_rule'],
        baseline_scores_reused=256,new_baseline_field_calls=0,variants=VARIANTS,
        perturbation=dict(interleaved=permutation,static_midpoint='repeat original frame15 across all34 frames; no mean pose or rotation averaging',
                          scope='Apply whole192D row synchronously; interleave only first30 and keep lookahead30:34 untouched'),
        physical_diagnostics='First30 committed frames only,15FPS; physical SO3 ordered/self-inclusive amplitude, preceding-body angular jerk RMS; original face coefficient RMS/std/jerk',
        primary_readout='Raw correct-audio residual S(control)-S(original); lower control residual despite verified physical degradation rejects cross-candidate raw-score use',
        secondary_readout='Previously defined Delta=S(wrong_audio)-S(correct_audio); report Delta(original)-Delta(control), positive means greater source preference for original. Do not substitute it for failed primary.',
        primary_regions=['gesture141','expression51'],secondary_regions=['arms24'],
        decision='Any robust lower raw residual on a physically degraded control is a falsification of raw residual as a standalone physical-quality judge. Otherwise require all primary controls separated beyond margin; no training or semantic promotion in either case.',
        sign_tolerance='1e-6+2e-5*max(abs(compared scores)); contrast margin is sum of two raw comparison margins',
        physical_active_tolerance=1e-9,physical_change_tolerance='1e-8+1e-7*abs(reference value)',
        failure_action='Stop without new permutation/frame/seed/time/region/normalization search',
        limits=dict(field_calls=512,worker_seconds=300,watchdog_seconds=330,RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,
                    minimum_host_available_bytes=10<<30,minimum_GPU_free_bytes=8<<30,output_bytes=16<<20),
        optimizer_updates=0,model_VJPs=0,RK4_calls=0,new_model_generated_motion=0,automatic_retries=0,queued_actions=[],
        input_bindings=[binding(f) for f in files])
    # Freeze choices before opening motion values or evaluating perturbations.
    save('frozen_protocol_v1.json',plan)
    import numpy as np
    from scipy.spatial.transform import Rotation
    for row in prior['banks'].values():bound(row)
    with np.load(prior['banks']['scoring_bank']['path'],allow_pickle=False) as z:
        source=z['gt_normalized'][:,:34].copy()
        stats={k:z[k].astype(np.float64) for k in ('aa_mean','aa_std','face_mean','face_std')}
    require(source.shape==(8,34,192) and source.dtype==np.float32 and np.isfinite(source).all(),'Existing8 first windows')
    candidates={'original':source,'interleaved':source[:,permutation].copy(),
                'static_midpoint':np.repeat(source[:,15:16],34,axis=1)}
    require(np.array_equal(candidates['interleaved'][:,30:],source[:,30:]),'Unchanged lookahead')
    for i in range(8):
        require(Counter(v.tobytes() for v in candidates['interleaved'][i,:30])==Counter(v.tobytes() for v in source[i,:30]),'Exact whole-pose multiset')
        require(np.array_equal(candidates['interleaved'][i,0],source[i,0]) and np.array_equal(candidates['interleaved'][i,29],source[i,29]),'Unchanged committed endpoints')
    def physical(x):
        aa=(x[:30,:141].astype(np.float64)*np.maximum(stats['aa_std'],.01)+stats['aa_mean']).reshape(30,47,3)
        return Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(30,47,3,3),x[:30,141:].astype(np.float64)*stats['face_std']+stats['face_mean']
    def log(r):return Rotation.from_matrix(r.reshape(-1,3,3)).as_rotvec().reshape(*r.shape[:-2],3)
    arms=[3,4,5,6,25,26,27,28];physical_rows=[]
    for i in range(8):
        reference,rf=physical(source[i]);base_metrics={}
        for variant,xs in candidates.items():
            r,f=physical(xs[i]);pose=log(np.swapaxes(r,-1,-2)@reference)
            velocity=log(np.swapaxes(r[:-1],-1,-2)@r[1:])*15
            jerk=np.diff(np.diff(velocity,axis=0)*15,axis=0)*15
            fjerk=np.diff(np.diff(np.diff(f,axis=0)*15,axis=0)*15,axis=0)*15
            values={}
            for region,ids in (('gesture141',list(range(47))),('arms24',arms)):
                g=r[:,ids];pair=log(np.swapaxes(g[:,None],-1,-2)@g[None,:])
                values[region]=dict(amplitude=float(np.sqrt(np.square(pair).sum(-1).mean())),
                    own_jerk_RMS=float(np.sqrt(np.square(jerk[:,ids]).sum(-1).mean())),pose_RMS_error=float(np.sqrt(np.square(pose[:,ids]).sum(-1).mean())))
            values['expression51']=dict(amplitude=float(np.sqrt(np.square(f-f.mean(0)).mean())),
                own_jerk_RMS=float(np.sqrt(np.square(fjerk).mean())),pose_RMS_error=float(np.sqrt(np.square(f-rf).mean())))
            if variant=='original':base_metrics=values
            else:
                for region,v in values.items():
                    b=base_metrics[region];v['amplitude_error']=abs(v['amplitude']-b['amplitude'])
                    v['jerk_increased']=v['own_jerk_RMS']>b['own_jerk_RMS']+1e-8+1e-7*abs(b['own_jerk_RMS'])
                    v['source_active']=b['amplitude']>1e-9
                    v['physically_degraded']=(v['jerk_increased'] if variant=='interleaved' else v['source_active'] and v['amplitude']<1e-9)
                    if variant=='interleaved':require(abs(v['amplitude']-b['amplitude'])<1e-10,'Physical whole-segment amplitude preserved')
                    else:require(v['amplitude']<1e-9 and v['own_jerk_RMS']<1e-9,'Static physical motion must be zero')
            physical_rows.append(dict(candidate=i,clip=prior['sources'][i]['clip'],variant=variant,metrics=values))
    with (OUT/'fixed_controls_v1.npz').open('xb') as f:np.savez(f,**candidates)
    save('physical_control_check_v1.json',dict(status='FIXED_CONTROLS_CONSTRUCTION_PASS',rows=physical_rows,
        exact_committed_pose_multiset_and_endpoints_preserved=True,interleaved_lookahead_unchanged=True,
        static_pose_is_original_frame15=True,full_quality_gate_recomputed=False,new_model_calls=0))
    save('prepared_binding_v1.json',dict(status='CPU_CONTROLS_PREPARED',candidate_binding=binding(OUT/'fixed_controls_v1.npz'),
        physical_check_binding=binding(OUT/'physical_control_check_v1.json'),protocol_sha256=binding(OUT/'frozen_protocol_v1.json')['sha256']))
    print(json.dumps(dict(status='CPU_FIXED_CONTROLS_READY',new_field_call_cap=512,baseline_scores_reused=256,
        physical_degradation_counts={variant:{region:sum(v['metrics'][region]['physically_degraded'] for v in physical_rows if v['variant']==variant)
            for region in ('gesture141','expression51','arms24')} for variant in VARIANTS})))


def worker():
    import types
    import psutil
    import numpy as np
    import torch
    began=time.monotonic();p=read(OUT/'frozen_protocol_v1.json');prepared=read(OUT/'prepared_binding_v1.json');token=read(OUT/'owner_token_v1.json');limits=p['limits']
    require(os.environ.get('C010_PROXY_CONTROL_NONCE')==token['nonce'] and any(a.pid==token['pid'] and a.create_time()==token['create_time'] for a in psutil.Process().parents()),'Original bound owner required')
    calls=0;peak=0;hook=None;state_ok=False;failure=None;status='STARTED';raw=[]
    def budget():
        nonlocal peak
        m=psutil.Process().memory_info();peak=max(peak,m.rss,getattr(m,'peak_wset',0))
        require(time.monotonic()<token['deadline'] and not (OUT/'STOP').exists(),'Deadline or STOP')
        require(peak<=limits['RSS_bytes'],'Host memory cap')
        if torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=limits['GPU_allocated_bytes'] and torch.cuda.max_memory_reserved()<=limits['GPU_reserved_bytes'],'GPU memory caps')
    def count(module,args):
        nonlocal calls
        budget();require(calls<512,'No extra field calls');calls+=1
    try:
        for item in p['input_bindings']:bound(item)
        for item in p['banks'].values():bound(item)
        bound(prepared['candidate_binding']);bound(prepared['physical_check_binding'])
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
        require(model_hash(model)==p['parent']['state_sha256'],'Exact original E9')
        versions=[(v,v._version) for v in model.state_dict(keep_vars=True).values()]
        with np.load(p['banks']['generation_bank']['path'],allow_pickle=False) as z:
            audio=z['aud_feat'][:,0].copy();hubert=z['pretrain_aud_feat'][:,0].copy();ids=z['id'][:,0].copy()
        with np.load(OUT/'fixed_controls_v1.npz',allow_pickle=False) as z:controls={name:z[name].copy() for name in VARIANTS}
        regions={'gesture141':torch.arange(141,device=opt.device),'expression51':torch.arange(141,192,device=opt.device),'arms24':torch.tensor(arm_coordinates(),device=opt.device)}
        counts={'model_forward_calls_total':0};guard=_EvaluationGuard(model,budget,counts);hook=model.register_forward_pre_hook(count)
        partner={a:b for left,right in p['same_speaker_pairs'] for a,b in ((left,right),(right,left))}
        rng=torch.get_rng_state().clone();gpu_rng=torch.cuda.get_rng_state().clone()
        for variant in VARIANTS:
            for i in range(8):
                x=torch.from_numpy(controls[variant][i:i+1]).to(opt.device)
                for seed in p['seeds']:
                    z=torch.randn(x.shape,generator=torch.Generator().manual_seed(seed+104729*i),dtype=torch.float32).to(opt.device)
                    target=z-x
                    for tau in p['flow_times']:
                        state=(1-tau)*x+tau*z
                        for condition in (i,partner[i]):
                            person=torch.nn.functional.one_hot(torch.tensor([int(ids[condition,0])],device=opt.device),num_classes=30).float()
                            features=dict(audio_emb=torch.from_numpy(audio[condition:condition+1]).to(opt.device),person_id=person,
                                length=torch.tensor([34],device=opt.device),pe_type=opt.PE,
                                add_cond={'pretrain_aud_feat':torch.from_numpy(hubert[condition:condition+1]).to(opt.device)},
                                y={'gt':torch.zeros_like(state),'outpainting_mask':torch.zeros_like(state,dtype=torch.bool)})
                            with _stable_rng(opt.device):v=guard(state,timesteps=torch.tensor([tau*1000],device=opt.device),**features)
                            require(v.shape==x.shape and torch.isfinite(v).all(),'Finite original field')
                            err=(v-target).square()
                            raw.append(dict(variant=variant,candidate=i,condition=condition,matched=condition==i,seed=seed,tau=tau,
                                losses={name:float(err.index_select(-1,index).mean().cpu()) for name,index in regions.items()}))
        require(calls==counts['model_forward_calls_total']==len(raw)==512,'Exactly two controls, no baseline rerun')
        require(torch.equal(rng,torch.get_rng_state()) and torch.equal(gpu_rng,torch.cuda.get_rng_state()),'No RNG drift')
        state_ok=model_hash(model)==p['parent']['state_sha256'] and all(v._version==n for v,n in versions)
        require(state_ok and all(v.grad is None and not v.requires_grad for v in model.parameters()),'Frozen state/no gradient buffers')
        save('field_scores_v1.json',dict(status='FIXED512_CONTROL_FIELD_SCORES_COMPLETE',raw512=raw,actual_field_calls=512,
            baseline_field_calls=0,model_state_unchanged=True,model_VJPs=0,optimizer_updates=0))
        status='CONTROL_SCORING_COMPLETE_NO_QUALITY_PROMOTION'
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
        status='RUNTIME_STOP_NO_RETRY';save('worker_failure_v1.json',failure)
    finally:
        if hook is not None:hook.remove()
        save('worker_result_v1.json',dict(status=status,actual_field_calls=calls,model_state_unchanged=state_ok,failure=failure,
            peak_worker_RSS_bytes=peak,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
            worker_seconds=time.monotonic()-began,model_VJPs=0,optimizer_updates=0,automatic_retry=False))


def summarize():
    p=read(OUT/'frozen_protocol_v1.json');base=read(BASE/'score_result_v1.json');scored=read(OUT/'field_scores_v1.json');physical=read(OUT/'physical_control_check_v1.json')
    require(scored['actual_field_calls']==512 and scored['model_state_unchanged'],'Complete fixed scores required')
    original={r['candidate']:r['scores'] for r in base['source_rows']}
    phys={(r['candidate'],r['variant']):r['metrics'] for r in physical['rows']}
    rows=[]
    for variant in VARIANTS:
        for i in range(8):
            scores={}
            for region in ('gesture141','expression51','arms24'):
                a=[r['losses'][region] for r in scored['raw512'] if r['variant']==variant and r['candidate']==i and r['matched']]
                b=[r['losses'][region] for r in scored['raw512'] if r['variant']==variant and r['candidate']==i and not r['matched']]
                require(len(a)==len(b)==16,'All fixed8 times and2 seeds')
                matched=math.fsum(a)/16;wrong=math.fsum(b)/16;old=original[i][region]
                tol=1e-6+2e-5*max(abs(matched),abs(old['matched']))
                wrong_tol=1e-6+2e-5*max(abs(wrong),abs(old['swapped']))
                raw_delta=matched-old['matched'];contrast_delta=old['delta']-(wrong-matched)
                scores[region]=dict(control_correct=matched,control_wrong=wrong,original_correct=old['matched'],
                    raw_control_minus_original=raw_delta,raw_margin=tol,
                    raw_control_preferred=raw_delta < -tol,raw_original_preferred=raw_delta>tol,
                    source_contrast_original=old['delta'],source_contrast_control=wrong-matched,
                    contrast_original_minus_control=contrast_delta,contrast_margin=tol+wrong_tol,
                    contrast_original_preferred=contrast_delta>tol+wrong_tol,
                    contrast_control_preferred=contrast_delta < -(tol+wrong_tol),
                    physically_degraded=phys[i,variant][region]['physically_degraded'])
            rows.append(dict(variant=variant,candidate=i,clip=p['sources'][i]['clip'],scores=scores))
    summary={}
    for variant in VARIANTS:
        part=[r for r in rows if r['variant']==variant]
        summary[variant]={region:dict(physically_degraded=sum(r['scores'][region]['physically_degraded'] for r in part),
            raw_original_preferred=sum(r['scores'][region]['raw_original_preferred'] for r in part),
            raw_control_preferred=sum(r['scores'][region]['raw_control_preferred'] for r in part),
            raw_false_preferences=sum(r['scores'][region]['raw_control_preferred'] and r['scores'][region]['physically_degraded'] for r in part),
            contrast_original_preferred=sum(r['scores'][region]['contrast_original_preferred'] for r in part),
            contrast_control_preferred=sum(r['scores'][region]['contrast_control_preferred'] for r in part),
            raw_mean_original=math.fsum(r['scores'][region]['original_correct'] for r in part)/8,
            raw_mean_control=math.fsum(r['scores'][region]['control_correct'] for r in part)/8)
            for region in ('gesture141','expression51','arms24')}
    false=sum(summary[v][r]['raw_false_preferences'] for v in VARIANTS for r in ('gesture141','expression51'))
    separated=all(summary[v][r]['raw_original_preferred']==summary[v][r]['physically_degraded']==8 for v in VARIANTS for r in ('gesture141','expression51'))
    status='REJECT_RAW_RESIDUAL_AS_STANDALONE_QUALITY_JUDGE' if false else ('RETAIN_RAW_PROXY_FOR_FURTHER_CHECKS_ONLY' if separated else 'FIXED_CONTROLS_INSUFFICIENT_TO_QUALIFY_RAW_PROXY')
    save('negative_control_result_v1.json',dict(status=status,summary=summary,source_rows=rows,primary_false_preferences=false,
        new_field_calls=512,baseline_scores_reused=256,baseline_field_calls=0,
        secondary_contrast_not_substituted_for_primary=True,source_correspondence_prior_preserved=True,
        model_VJPs=0,optimizer_updates=0,new_model_generated_motion=0,deterministic_input_controls=16,
        no_new_score_or_threshold_selected=True,training_admission=False,queued_actions=[]))
    print(json.dumps(dict(status=status,summary=summary,primary_false_preferences=false),ensure_ascii=False,indent=2))


def run():
    import psutil
    p=read(OUT/'frozen_protocol_v1.json');prepared=read(OUT/'prepared_binding_v1.json')
    require(prepared['protocol_sha256']==binding(OUT/'frozen_protocol_v1.json')['sha256'],'Bound preparation')
    for item in p['input_bindings']:bound(item)
    bound(prepared['candidate_binding']);bound(prepared['physical_check_binding'])
    require(not (OUT/'owner_token_v1.json').exists(),'One actual attempt only')
    start=time.monotonic();token=dict(pid=os.getpid(),create_time=psutil.Process().create_time(),nonce=os.urandom(24).hex(),deadline=start+300,watchdog=start+330)
    save('owner_token_v1.json',token)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',C010_PROXY_CONTROL_NONCE=token['nonce'],OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    tracked={};stop=None;peak=0
    with (OUT/'worker_stdout.txt').open('x',encoding='utf8') as stdout,(OUT/'worker_stderr.txt').open('x',encoding='utf8') as stderr:
        child=subprocess.Popen([str(PYTHON),'-B','-X','utf8',str(Path(__file__).resolve()),'--worker'],cwd=ROOT,env=env,stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        while child.poll() is None:
            try:
                tree=[psutil.Process(child.pid)]+psutil.Process(child.pid).children(recursive=True);rss=0
                for proc in tree:tracked[proc.pid]=proc.create_time();rss+=proc.memory_info().rss
                peak=max(peak,rss)
                size=sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())
                if time.monotonic()>token['watchdog'] or rss>8<<30 or size>16<<20 or (OUT/'STOP').exists():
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
        optimizer_updates=0,model_VJPs=0,RK4_calls=0,training_admission=False,queued_actions=[])
    save('owner_receipt_v1.json',receipt)
    if receipt['status']=='CONTROL_SCORING_COMPLETE_NO_QUALITY_PROMOTION':summarize()
    else:print(json.dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for name in ('prepare','run','worker'):g.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if args.prepare:prepare()
    elif args.run:run()
    else:worker()
