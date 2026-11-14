"""One explicitly authorized eight-update arm-residual screen, no retries.

Frozen E9 parents, candidate-owned arm history and independent reference. No
parent optimizer, checkpoint overwrite, sealed inputs or automatic followup.
GPU learning and CPU scoring are separate owned processes sharing one deadline.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
BASE_OUT=ROOT/'logs/c010_arm_eight_update_screen_20261025'
OUT=BASE_OUT/'actual_run'
DATA=ROOT/'logs/c010_arm_opened_bank_adapter_20261024/export_v3'
OLD=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
PYTHON=ROOT/'.venv/Scripts/python.exe'


def read(path): return json.loads(Path(path).read_text('utf8'))
def require(ok,message):
    if not ok: raise ValueError(message)
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as stream: json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
def binding(path):
    path=Path(path); h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''): h.update(block)
    return dict(path=str(path),bytes=path.stat().st_size,sha256=h.hexdigest())
def check(b):
    v=binding(b['path']); require(v['bytes']==b['bytes'] and v['sha256']==b['sha256'],'Changed bound file: '+b['path'])


def prepare():
    from utils import c010_arm_screen_gate as gate
    p=gate.load_protocol()
    require(not OUT.exists(),'One exclusive authorized screen attempt')
    OUT.mkdir()
    manifest=read(DATA/'generation/manifest_v1.json'); labels=read(DATA/'scoring/manifest_v1.json')
    paths=[Path(__file__),gate.PROTOCOL,DATA/'generation/manifest_v1.json',DATA/'scoring/manifest_v1.json',
        OLD/'protocol.json',OLD/'report.json',OLD/'config.json',OLD/'source_snapshot.zip',
        ROOT/'utils/c010_arm_dual_executor.py',ROOT/'utils/c010_arm_endpoint_unit.py',
        ROOT/'utils/c010_arm_opened_bank_adapter.py',ROOT/'utils/c010_arm_screen_metrics.py',ROOT/'utils/c010_arm_screen_gate.py',
        ROOT/'utils/c010_arm_zero_update_pipeline.py',
        ROOT/'logs/e579_matched_recipe_pilot_protocol_20261020/opened_fit_source_split_and_cache_metadata_contract_v1.json']
    expected=p['data']['train']+p['data']['development']
    require([r['clip'] for r in manifest['chains']]==[r['clip'] for r in expected],'All fixed source chains')
    for row in manifest['chains']:
        path=DATA/'generation'/row['features']['path']
        require(binding(path)['sha256']==row['features']['sha256'],'Feature binding')
        paths.append(path)
    for row in labels['cases']:
        path=DATA/'scoring'/row['path']
        require(binding(path)['sha256']==row['sha256'],'Label binding')
        paths.append(path)
    cache=ROOT/'data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train/bvh_rot_cache_len34_stride10/motion_manifest.json'
    cp=read(cache)
    require(cp['cache_id']==p['data']['motion_cache_id'],'Current cache metadata lineage')
    old=read(OLD/'protocol.json')
    rel=cache.relative_to(ROOT).as_posix()
    require(binding(cache)['sha256']==old['cache_bindings'][rel],'Current motion manifest bound to E9 source')
    paths.append(cache)
    protocol=dict(schema='c010_arm_actual_eight_update_runtime_v1',frozen_protocol_sha256=gate.PROTOCOL_SHA256,
        authorization='Human continued directly in response to the explicit question permitting the frozen eight-update, two-hour arm-head screen; no retries/followup.',
        fixed_spec=p,input_bindings=[binding(path) for path in paths],
        expected_parent_file_sha256=p['parent']['expected_checkpoint_sha256_from_archive'],
        checkpoint_path=str(ROOT/p['parent']['checkpoint']),maximum_total_actual_calls=64000,
        uncached_ordinary_calls=57600,example_recompute_calls=6400,
        no_separate_probe=True,automatic_retries=0,automatic_followups=0)
    save('runtime_protocol_v1.json',protocol)
    return protocol


def token_and_budget():
    import psutil
    token=read(OUT/'owner_token_v1.json')
    require(token['pid'] in [p.pid for p in psutil.Process().parents()]
        and psutil.Process(token['pid']).create_time()==token['create_time']
        and os.environ.get('C010_SCREEN_NONCE')==token['nonce'],'Bound original owner ancestry/token')
    require(time.monotonic()<token['worker_deadline'],'Single worker deadline')
    return token


def gpu_worker():
    import gc
    import types
    import numpy as np
    import psutil
    import torch
    began=time.monotonic(); token=token_and_budget(); runtime=read(OUT/'runtime_protocol_v1.json'); p=runtime['fixed_spec']
    calls=0; updates=0; phase='loading'; action='loading'; phase_start=began; training_start=None; development_start=None
    training_seconds=development_seconds=0.; peak=0; monitor_updates=[]; update_sources=[]; errors=[]; result=None
    observed=(OUT/'actual_fields.jsonl').open('x',encoding='utf8',buffering=1)
    def budget():
        nonlocal peak
        info=psutil.Process().memory_info(); peak=max(peak,info.rss,getattr(info,'peak_wset',0))
        require(time.monotonic()<token['worker_deadline'] and not (OUT/'STOP').exists(),'Single deadline or stop')
        require(peak<=8<<30,'Worker RSS cap')
        if torch.cuda.is_initialized():
            require(torch.cuda.max_memory_allocated()<=6<<30 and torch.cuda.max_memory_reserved()<=8<<30,'CUDA allocator caps')
        if phase=='training': require(time.monotonic()-phase_start<=3600,'Training phase cap')
        if phase=='development': require(time.monotonic()-phase_start<=2400,'Development phase cap')
        require(calls<=64000,'Whole-screen actual forward cap')
    def field_count(module,args):
        nonlocal calls
        budget(); require(calls<64000,'No headroom for extra field/recompute'); calls+=1
        observed.write(json.dumps(dict(call=calls,action=action,updates=updates,owner_elapsed=time.monotonic()-token['start']))+'\n')
    hooks=[]; executor=None; parent_verified=False; parents_unchanged=None
    try:
        for b in runtime['input_bindings']: check(b)
        require(psutil.virtual_memory().available>=12<<30,'12GiB available host before loading')
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=9<<30,'9GiB available GPU before loading')
        torch.set_num_threads(4); torch.set_grad_enabled(False)
        torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        torch.use_deterministic_algorithms(True)
        from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
        route_dataset_leaves()
        from models.transformer import UniDiffuser
        from utils.c010_arm_dual_executor import ArmDualTrajectoryExecutor,make_noise_schedule
        from utils.c010_arm_endpoint_unit import generate_arm_endpoint_unit,training_label_loader
        from utils.c010_arm_opened_bank_adapter import load_feature_windows
        from utils.c010_arm_zero_update_pipeline import _tree_hash,_verify_arrays
        from utils.rollout_objectives import compute_rollout_objectives
        from assets.measure_c010_e095_fixed_risk_v1 import model_hash
        checkpoint=Path(runtime['checkpoint_path'])
        require(binding(checkpoint)['sha256']==runtime['expected_parent_file_sha256'],'Original E9 checkpoint file')
        cfg=read(OLD/'config.json'); opt=types.SimpleNamespace(**cfg); opt.device=torch.device('cuda:0')
        reference=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,aud_latent_dim=opt.audio_latent_dim,
            style_dim=opt.style_dim,num_frames=opt.n_poses,num_layers=opt.num_layers,latent_dim=opt.latent_dim,
            no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
        saved=torch.load(str(checkpoint),map_location='cpu',mmap=True,weights_only=False)
        reference.load_state_dict(saved['encoder'],strict=True); del saved
        candidate=copy.deepcopy(reference)
        reference.to(opt.device); candidate.to(opt.device)
        executor=ArmDualTrajectoryExecutor(reference,candidate)
        expected=p['parent']['expected_model_state_sha256_from_archive']
        require(model_hash(reference)==model_hash(candidate)==expected,'Exact separate E9 parent states')
        parent_verified=True
        require(sum(x.numel() for x in executor.residual.parameters())==34392,'Actual512-width parent head34392 parameters')
        hooks=[reference.register_forward_pre_hook(field_count),candidate.register_forward_pre_hook(field_count)]
        optimizer=torch.optim.Adam(executor.residual.parameters(),lr=2e-5,betas=(.9,.999),eps=1e-8,weight_decay=0,foreach=False)
        train=p['data']['train']
        loaded=[]
        for row in train:
            features,identity=load_feature_windows(DATA/'generation',row['clip'],row['noise_seed'],device=opt.device)
            loaded.append((features,identity,training_label_loader(DATA/'scoring',identity)))
        def monitor(step):
            nonlocal action
            records=[]
            for features,identity,load_labels in loaded:
                action='monitor_'+str(step)+'_'+identity['clip']
                noises=make_noise_schedule(1,identity['seed'],device=opt.device)
                output=executor.run(features,noises,deadline_monotonic=token['worker_deadline'],cancelled=lambda:(budget() or False))
                if step==0: require(torch.equal(output['reference_committed'],output['candidate_committed']),'Zero residual monitor must equal own reference')
                labels=load_labels(); stats=labels['statistics']
                with torch.no_grad():
                    v=compute_rollout_objectives(output['candidate_committed'].detach().cpu(),torch.tensor(labels['target'],dtype=torch.float32)[None],
                        unit_kind='cold_start',dt=1/15,mean_axis_angle=stats['aa_mean'],std_axis_angle=stats['aa_std'],
                        face_mean=stats['face_mean'],face_std=stats['face_std'],amplitude_block_frames=10)
                comp={k:float(.5*(v['group_losses'][k]['full']['left_arm']+v['group_losses'][k]['full']['right_arm']))
                      for k in ('gesture_pose','gesture_velocity','gesture_acceleration','gesture_jerk')}
                records.append(dict(identity=identity,components=comp,loss=.125*sum(comp.values()),counts=dict(output['counts'])))
                del output,v,noises
            monitor_updates.append(step); save('monitor_'+str(step)+'_v1.json',dict(update=step,cases=records,actual_calls_so_far=calls))
        phase='training'; training_start=phase_start=time.monotonic(); monitor(0)
        for step in range(8):
            features,identity,load_labels=loaded[step%4]; action='update_'+str(step+1)+'_'+identity['clip']; budget()
            unit=generate_arm_endpoint_unit(executor,features,identity=identity,load_labels=load_labels,
                deadline_monotonic=token['worker_deadline'],cancelled=lambda:(budget() or False))
            readout=unit.head_gradients()  # One real graph, before any optimizer update.
            params=tuple(executor.residual.parameters()); before=[v.detach().clone() for v in params]
            optimizer.zero_grad(set_to_none=True)
            for param,gradient in zip(params,readout['gradients']): param.grad=gradient.clone()
            clipped=torch.nn.utils.clip_grad_norm_(params,.5,error_if_nonfinite=True,foreach=False)
            budget(); optimizer.step(); updates+=1; update_sources.append(identity['source_speaker_id'])
            require(all(torch.isfinite(v).all() for v in params),'Finite learned small head')
            delta=float(torch.sqrt(sum((a.detach().double()-b.double()).square().sum() for a,b in zip(params,before))).cpu())
            require(delta>0,'Actual head parameters must change at each update')
            require(all(int(s['step'])==updates for s in optimizer.state.values()),'Actual new-head Adam step')
            optimizer.zero_grad(set_to_none=True)
            save('update_'+str(updates)+'_v1.json',dict(update=updates,identity=identity,loss=float(unit.loss.detach().cpu()),
                components={k:float(v.detach().cpu()) for k,v in unit.components.items()},unclipped_gradient_L2=readout['gradient_L2'],
                clip_norm_return=float(clipped.cpu()),head_parameter_delta_L2=delta,counts_including_recompute=dict(unit.rollout['counts']),
                actual_calls_so_far=calls,parent_parameters_updated=0))
            del unit,readout,before,params
            gc.collect()
            if updates in (4,8): monitor(updates)
        training_seconds=time.monotonic()-training_start
        phase='development'; development_start=phase_start=time.monotonic()
        with (OUT/'residual_endpoint8_v1.npz').open('xb') as stream:
            np.savez(stream,**{k:v.detach().cpu().numpy() for k,v in executor.residual.state_dict().items()})
        capture_rows=[]
        for row in p['data']['development']:
            for seed in row['noise_seeds']:
                features,identity=load_feature_windows(DATA/'generation',row['clip'],seed,device=opt.device)
                noises=make_noise_schedule(1,seed,device=opt.device); action='development_'+row['clip']+'_'+str(seed)
                output=executor.run(features,noises,deadline_monotonic=token['worker_deadline'],cancelled=lambda:(budget() or False))
                arrays={name:output[name].detach().cpu().numpy().copy() for name in ('reference_committed','candidate_committed')}
                for i in range(4):
                    for track in ('reference','candidate'):
                        arrays[f'{track}_window_{i}']=output[track+'_windows'][i].detach().cpu().numpy().copy()
                        prefix=output[track+'_prefix_history'][i]
                        arrays[f'{track}_prefix_{i}']=prefix['gt'].detach().cpu().numpy().copy()
                        arrays[f'{track}_mask_{i}']=prefix['outpainting_mask'].detach().cpu().numpy().copy()
                    for kind in ('initial','prefix'): arrays[f'noise_{kind}_{i}']=getattr(noises[i],kind).detach().cpu().numpy().copy()
                protection=_verify_arrays(arrays,np)
                filename=row['clip']+'_'+str(seed)+'_raw.npz'
                with (OUT/filename).open('xb') as stream: np.savez(stream,**arrays)
                capture_rows.append(dict(identity=identity,endpoint_update=8,arrays_binding=binding(OUT/filename),
                    conditions_sha256=_tree_hash(features),noise_sha256=_tree_hash([dict(initial=n.initial,prefix=n.prefix) for n in noises]),
                    protected_values_equal=protection['protected_values_equal'],recomputed_protection=protection,
                    executor_counts=dict(output['counts'])))
                save(row['clip']+'_'+str(seed)+'_capture_v1.json',capture_rows[-1])
                del output,arrays,noises,features
                gc.collect()
        development_seconds=time.monotonic()-development_start
        require(calls<=64000 and updates==8 and len(capture_rows)==16,'Complete bounded learning screen')
        parents_unchanged=model_hash(reference)==model_hash(candidate)==expected
        require(parents_unchanged,'Frozen E9 parent states changed')
        save('capture_manifest_v1.json',dict(cases=capture_rows))
        result='COMPLETE_GPU_SCREEN_ENDPOINT8'
    except BaseException as exc:
        errors.append(dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),phase=phase,action=action))
        save('gpu_failure_v1.json',dict(errors=errors,actual_model_calls=calls,actual_optimizer_updates=updates))
        if training_start is not None and not training_seconds: training_seconds=time.monotonic()-training_start
        if development_start is not None and not development_seconds: development_seconds=time.monotonic()-development_start
        result='RUNTIME_STOP_NO_RETRY'
    finally:
        for hook in hooks: hook.remove()
        observed.close()
        save('gpu_result_v1.json',dict(status=result,actual_full_field_calls_including_recompute=calls,optimizer_updates=updates,endpoint_update=updates,
            errors=errors,parent_checkpoint_verified=parent_verified,parent_parameters_and_buffers_unchanged=parents_unchanged,
            candidate_full_history_gradient=updates==8,reference_independent=executor is not None,
            training_monitor_updates=monitor_updates,update_source_speaker_ids=update_sources,
            worker_seconds=time.monotonic()-began,training_seconds=training_seconds,development_seconds=development_seconds,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else 0,peak_worker_RSS_bytes=peak,
            parent_parameter_VJPs=0,discarded_smoke_updates=0,automatic_retry=False))


def cpu_score():
    import numpy as np
    token=token_and_budget(); began=time.monotonic()
    from utils.c010_arm_screen_metrics import produce
    from utils.c010_arm_zero_update_pipeline import _verify_arrays,_numpy_hash
    manifest=read(OUT/'capture_manifest_v1.json'); label_manifest=read(DATA/'scoring/manifest_v1.json')
    cases=[]
    for case in manifest['cases']:
        require(time.monotonic()<token['worker_deadline'] and not (OUT/'STOP').exists(),'CPU scoring single deadline')
        check(case['arrays_binding'])
        with np.load(case['arrays_binding']['path'],allow_pickle=False) as z: arrays={k:z[k] for k in z.files}
        protection=_verify_arrays(arrays,np); require(protection==case['recomputed_protection'],'Raw protection readback')
        noise=[{kind:_numpy_hash(arrays[f'noise_{kind}_{i}']) for kind in ('initial','prefix')} for i in range(4)]
        noise_digest=hashlib.sha256(json.dumps(noise,sort_keys=True,separators=(',',':')).encode('utf8')).hexdigest()
        require(noise_digest==case['noise_sha256'],'Raw noise digest')
        rows=[r for r in label_manifest['cases'] if r['identity']==case['identity']]
        require(len(rows)==1,'One matched development label')
        b=dict(rows[0],path=str(DATA/'scoring'/rows[0]['path'])); check(b); lab=read(b['path'])
        scores={}
        for name,track in (('baseline','reference'),('candidate','candidate')):
            scores[name]=produce(arrays[track+'_committed'][0],np.asarray(lab['target']),
                {k:np.asarray(v) for k,v in lab['statistics'].items()},lab['source'],
                conditions_sha256=case['conditions_sha256'],noise_sha256=case['noise_sha256'])
        cases.append(dict(**case['identity'],endpoint_update=8,protected_values_equal=case['protected_values_equal'],
            protected_coverage=dict(committed=60*168,history=3*20*168,stages=case['executor_counts']['stage_protected_values']),**scores))
    save('paired_metrics_v1.json',dict(cases=cases,actual_case_count=len(cases),new_optimizer_updates=0,
        CPU_score_seconds=time.monotonic()-began,world_metric_scope='fixed-root wrist positions, not contacts/fingertip/orientation semantics'))


def owned_process(stage,token):
    import psutil
    started=time.monotonic(); peak=0; reason=None; tracked={}
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',C010_SCREEN_NONCE=token['nonce'])
    if stage=='score': env['CUDA_VISIBLE_DEVICES']=''
    with (OUT/(stage+'_stdout.txt')).open('x',encoding='utf8') as stdout,(OUT/(stage+'_stderr.txt')).open('x',encoding='utf8') as stderr:
        process=subprocess.Popen([str(PYTHON),'-B','-X','utf8',str(Path(__file__).resolve()),'--stage',stage],cwd=ROOT,env=env,stdout=stdout,stderr=stderr)
        while process.poll() is None:
            try:
                tree=[psutil.Process(process.pid)]+psutil.Process(process.pid).children(recursive=True)
                rss=0
                for proc in tree:
                    tracked[proc.pid]=proc.create_time(); rss+=proc.memory_info().rss
                peak=max(peak,rss)
                if time.monotonic()>token['watchdog_deadline'] or rss>8<<30 or (OUT/'STOP').exists():
                    reason='WATCHDOG_RSS_OR_STOP'
                    for proc in reversed(tree):
                        try: proc.kill()
                        except psutil.Error: pass
                    break
                size=sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())
                logs=sum(f.stat().st_size for f in OUT.iterdir() if f.is_file() and f.suffix in ('.txt','.jsonl'))
                if size>4<<30 or logs>32<<20:
                    reason='OUTPUT_OR_LOG_CAP'
                    for proc in reversed(tree):
                        try: proc.kill()
                        except psutil.Error: pass
                    break
            except psutil.NoSuchProcess: pass
            time.sleep(.25)
        process.wait(timeout=20)
    alive=[]
    for pid,created in tracked.items():
        try:
            if psutil.Process(pid).create_time()==created and psutil.Process(pid).is_running(): alive.append(pid)
        except psutil.NoSuchProcess: pass
    receipt=dict(stage=stage,exit_code=process.returncode,stop_reason=reason,resources_closed=not alive,remaining_PIDs=alive,
        seconds=time.monotonic()-started,peak_tree_RSS_bytes=peak)
    save(stage+'_owner_receipt_v1.json',receipt)
    return receipt


def run():
    import psutil
    from utils import c010_arm_screen_gate as gate
    # This version repairs only the pre-model Path/mmap loading failure. Keep
    # the ORIGINAL owner clock; no reset, actual-learning retry or new budget.
    startup=read(BASE_OUT/'current_handoff_and_result_v1.json')
    require(startup['actual_optimizer_updates']==startup['actual_model_calls']==0 and startup['resources_closed']
            and len(startup['errors'])==1 and 'string filename' in startup['errors'][0]['message'],
            'Only the recorded zero-call loading API correction is allowed')
    start=read(BASE_OUT/'owner_token_v1.json')['start']
    require(time.monotonic()<start+6900,'Original deadline remains live')
    protocol=prepare(); p=protocol['fixed_spec']
    token=dict(pid=os.getpid(),create_time=psutil.Process().create_time(),nonce=os.urandom(24).hex(),start=start,
        worker_deadline=start+6900,watchdog_deadline=start+7000,owner_deadline=start+7200)
    save('owner_token_v1.json',token)
    gpu=owned_process('gpu',token)
    result=read(OUT/'gpu_result_v1.json') if (OUT/'gpu_result_v1.json').exists() else dict(status='WORKER_RESULT_MISSING',optimizer_updates=None,errors=[dict(message='Worker exited without completion receipt')])
    score=None; cases=[]
    if gpu['exit_code']==0 and gpu['resources_closed'] and result['status']=='COMPLETE_GPU_SCREEN_ENDPOINT8':
        score=owned_process('score',token)
        if score['exit_code']==0 and score['resources_closed']: cases=read(OUT/'paired_metrics_v1.json')['cases']
    runtime=dict(result)
    closed=gpu['resources_closed'] and (score is None or score['resources_closed'])
    runtime.update(resources_closed=closed,owner_seconds=time.monotonic()-start,
        worker_seconds=result.get('worker_seconds',0)+(score['seconds'] if score else 0),
        peak_tree_RSS_bytes=max(gpu['peak_tree_RSS_bytes'],score['peak_tree_RSS_bytes'] if score else 0),
        output_bytes=sum(f.stat().st_size for f in OUT.iterdir() if f.is_file()),
        log_bytes=sum(f.stat().st_size for f in OUT.iterdir() if f.is_file() and f.suffix in ('.txt','.jsonl')))
    if score and score['exit_code']!=0: runtime.setdefault('errors',[]).append(dict(message='CPU scorer failed'))
    payload=dict(schema=gate.SCHEMA,origin='prospective_run',protocol_sha256=gate.PROTOCOL_SHA256,
        parent_checkpoint_sha256=p['parent']['expected_checkpoint_sha256_from_archive'] if result.get('parent_checkpoint_verified') else None,
        motion_cache_id=p['data']['motion_cache_id'],precision='float32',
        definition=dict(unit_kind='cold_start',dt_seconds=1/15,committed_frames=60,seams=[30,40,50],amplitude_block_frames=10,
            angular_convention='preceding_body_log_then_untransported_component_differences'),runtime=runtime,cases=cases)
    decision=gate.evaluate(payload,p)
    save('gate_input_v1.json',payload); save('gate_result_v1.json',decision)
    save('current_handoff_and_result_v1.json',dict(status=decision['gate_decision'],actual_optimizer_updates=result.get('optimizer_updates'),
        actual_model_calls=result.get('actual_full_field_calls_including_recompute'),actual_development_cases=len(cases),
        resources_closed=closed,owner_seconds=time.monotonic()-start,errors=result.get('errors',[]),
        default_model_changed=False,automatic_retry=False,queued_actions=[]))
    print(json.dumps(read(OUT/'current_handoff_and_result_v1.json'),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--stage',choices=('gpu','score'))
    args=parser.parse_args()
    if args.stage=='gpu': gpu_worker()
    elif args.stage=='score': cpu_score()
    else: run()
