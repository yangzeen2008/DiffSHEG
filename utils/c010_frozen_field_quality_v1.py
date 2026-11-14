"""One bounded, inference-only native E9/E140/composite quality experiment.

No optimizer, gradient, training entry or default inference modification. All
16 opened generations precede every label parse in a separate CPU process.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time

from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity

ROOT=Path(__file__).resolve().parents[1]
ORIGIN=ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z'
DESIGN=ROOT/'logs/c010_frozen_E140_arm_composition_design_20261027'
COMPONENT=ROOT/'logs/c010_frozen_E140_arm_composition_component_CPU_r2_20261027'
DEFAULT=ROOT/'logs/c010_frozen_field_quality_runtime_20261027/disabled_protocol_v2.json'
FLAGS=('execution_enabled','execution_ready')
TRACKS=('reference','native','composite')
LIMITS=dict(owner_seconds=4980,worker_seconds=4800,watchdog_seconds=4920,CPU_scoring_seconds=240,
    case_seconds=360,worker_RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,
    minimum_available_host_bytes=12<<30,minimum_free_GPU_bytes=9<<30,
    minimum_free_output_disk_bytes=1<<30,output_bytes=128<<20,log_bytes=8<<20)


def read(path):
    require(Path(path).stat().st_size<8<<20,'Bounded JSON input')
    return json.loads(Path(path).read_text('utf8'))


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def build(path=DEFAULT):
    old=read(ORIGIN/'enabled_protocol_v1.json');design=read(DESIGN/'design_v1.json')
    accepted=read(COMPONENT/'component_handoff_v1.json');cpu=read(COMPONENT/'CPU_result_v1.json')
    require(cpu['tests_run']==6 and cpu['failures']==cpu['errors']==0 and not cpu['CUDA_initialized'],'Accepted new CPU component only')
    require(file_binding(accepted['component_binding']['path'])==accepted['component_binding'],'Same tested composition')
    hist=read(ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1/report.json')['endpoints']['gesture_only']
    history=next(b for b in old['parent_loader_source_bindings'] if b['path'].endswith('runtime_protocol_v1.json'))
    hp=read(history['path'])
    config=next(b for b in hp['input_bindings'] if b['path'].endswith('late_lr_pair_v1/config.json') or b['path'].endswith('late_lr_pair_v1\\config.json'))
    files=[Path(__file__),ROOT/'assets/run_c010_frozen_field_quality_v1.py',ROOT/'utils/c010_frozen_field_composition_v1.py',
        COMPONENT/'component_handoff_v1.json',COMPONENT/'CPU_result_v1.json',DESIGN/'design_v1.json',
        ROOT/'assets/run_c010_E32_quality_v2.py',ROOT/'utils/c010_pinned_output_scan_v2.py',
        ROOT/'assets/e580_paired_recipe_methods_v1.py',ROOT/'assets/measure_c010_e095_fixed_risk_v1.py',
        ROOT/'utils/rollout_stage0.py',ROOT/'models/transformer.py',ROOT/'models/flow_matching.py',
        ROOT/'datasets/beat_bvh_layout.py',ROOT/'utils/window_stitching.py',
        ORIGIN/'enabled_protocol_v1.json',ORIGIN/'actual_run/generation_result_v1.json',ORIGIN/'actual_run/metrics_v1.json']
    bindings=old['parent_loader_source_bindings']+[config]+[file_binding(f) for f in files]
    parents=[dict(role='E9',binding=dict(path=str(ROOT/old['parent']['checkpoint']),bytes=1878148842,
        sha256=old['parent']['expected_checkpoint_sha256_from_archive']),model_sha256=old['parent']['expected_model_state_sha256_from_archive']),
        dict(role='E140',binding=dict(path=design['checkpoint']['path'],bytes=design['checkpoint']['bytes'],
        sha256=hist['sha256']),model_sha256=hist['model_sha256'])]
    return dict(schema='c010_frozen_three_track_quality_v1',protocol_file=str(Path(path).resolve()),
        execution_enabled=False,execution_ready=False,training_authorized=False,limits=LIMITS,
        parent_checkpoints=parents,config_binding=config,data=old['data'],
        cases=[dict(index=i,identity=row['identity']) for i,row in enumerate(old['cases'])],
        old_E9_cases=read(ORIGIN/'actual_run/generation_result_v1.json')['branches']['E']['quality_cases'],
        old_metrics_binding=file_binding(ORIGIN/'actual_run/metrics_v1.json'),
        expected_fields=38400,expected_labels=16,AD=0,updates=0,optimizer_instances=0,
        generation_before_labels=True,old_quality_gates_unchanged=True,comparison_tracks=list(TRACKS),
        input_bindings=list({b['path']:b for b in bindings}.values()),
        automatic_retry=False,automatic_extension=False,default_inference_changed=False,queued_actions=[])


def load(path=DEFAULT):
    p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),'Only explicit inference flags may differ')
    require(all(type(p[k]) is bool for k in FLAGS) and p['training_authorized'] is False,'Typed inference-only flags')
    return p


def sources(p):
    for b in p['input_bindings']:require(file_binding(b['path'])==b,'Immutable inference source/evidence: '+b['path'])


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS) and p['training_authorized'] is False,'Frozen inference disabled before scope/model')
    require(file_binding(scope['path'])==scope and scope['bytes']<65536,'One exact scope file')
    s=read(scope['path'])
    require(s['schema']=='c010_frozen_three_track_start_v1' and s['source']=='direct_user_message'
        and s['user_instruction'] and s['intent']=='one_opened16_frozen_E9_E140_composite_quality'
        and s['protocol_sha256']==digest(p) and s['limits']==LIMITS
        and (s['fields'],s['labels'],s['AD'],s['updates'],s['optimizer_instances'])==(38400,16,0,0,0)
        and s['allow_retry'] is s['allow_extension'] is s['training_authorized'] is False,'Exact one inference-only scope')


def journal_accounting(path):
    return dict(status='USE_CASE_COMPLETION_AND_LIVE_LOWER_BOUND_NO_MISSING_RETURN_INFERRED',automatic_retry=False)


def load_models(p,check):
    import types
    import torch
    from utils.c010_es_bound_inputs import stream_verify,checked_bytes
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
    from utils.c010_frozen_field_composition_v1 import FrozenFieldComposition
    cfg=json.loads(checked_bytes(p['config_binding'],cap=1<<20,check_budget=check))
    require(cfg['PE']=='pe_sinu' and cfg['n_poses']==34 and cfg['net_dim_pose']==192 and cfg['classifier_free'] is False,'Original joint inference configuration')
    route_dataset_leaves()
    from models.transformer import UniDiffuser
    torch.set_num_threads(4);torch.set_grad_enabled(False)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    models=[]
    for parent in p['parent_checkpoints']:
        stream_verify(parent['binding'],check_budget=check)
        opt=types.SimpleNamespace(**copy.deepcopy(cfg));opt.device=torch.device('cuda:0')
        with torch.random.fork_rng(devices=[0]):
            model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
                aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
                num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
        saved=torch.load(parent['binding']['path'],map_location='cpu',mmap=True,weights_only=False)
        model.load_state_dict(saved['encoder'],strict=True);del saved
        model.to(opt.device).requires_grad_(False).eval()
        require(model_hash(model)==parent['model_sha256'],'Historical encoder-state identity: '+parent['role'])
        stream_verify(parent['binding'],check_budget=check);models.append(model);check()
    models.append(copy.deepcopy(models[1]))
    require(model_hash(models[2])==p['parent_checkpoints'][1]['model_sha256'],'Separate exact native/composite state')
    return FrozenFieldComposition(*models)


def verify_arrays(arrays,np,arm):
    expected={t+'_committed' for t in TRACKS}
    expected|={f'{t}_{k}_{i}' for t in TRACKS for k in ('window','prefix','mask') for i in range(4)}
    expected|={f'noise_{k}_{i}' for k in ('initial','prefix') for i in range(4)}
    require(set(arrays)==expected and len(arrays)==47,'Exact three-track47-array archive')
    for key,x in arrays.items():
        shape=(1,60 if key.endswith('_committed') else 34,192)
        dtype=np.dtype('bool' if '_mask_' in key else 'float32')
        require(x.shape==shape and x.dtype==dtype and np.isfinite(x).all(),'Exact raw output shape/dtype')
    for t in TRACKS:
        pieces=[]
        for i in range(4):
            win,pre,mask=[arrays[f'{t}_{k}_{i}'] for k in ('window','prefix','mask')]
            want=np.zeros_like(mask)
            if i:
                want[:,:20]=True
                require(np.array_equal(pre[:,:20],arrays[f'{t}_window_{i-1}'][:,10:30]),'Own committed history')
            require(np.array_equal(mask,want) and not np.any(pre[~mask]) and np.array_equal(win[mask],pre[mask]),'Original complete prefix bridge')
            pieces.append(win[:,0 if i==0 else 20:30])
        require(np.array_equal(arrays[t+'_committed'],np.concatenate(pieces,axis=1)),'Unique60 committed sequence')
    protected=[i for i in range(192) if i not in arm]
    for i in range(4):
        for k in ('window','prefix'):
            require(np.array_equal(arrays[f'reference_{k}_{i}'][...,protected],arrays[f'composite_{k}_{i}'][...,protected]),'All archived protected values equal E9')
    require(np.array_equal(arrays['reference_committed'][...,protected],arrays['composite_committed'][...,protected]),'Protected committed identity')
    return dict(protected_committed_values=10080,protected_history_values=10080,protected_local_equal=True,
                own_histories_verified_tracks=3,stage_checks='live component counters; full stage arrays not archived')


def generate(p,token,root,check):
    import psutil
    require(psutil.virtual_memory().available>=LIMITS['minimum_available_host_bytes']
        and psutil.disk_usage(str(root)).free>=LIMITS['minimum_free_output_disk_bytes'],'Host/disk admission')
    import numpy as np
    import torch
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=LIMITS['minimum_free_GPU_bytes'],'GPU free admission')
    torch.cuda.set_per_process_memory_fraction(.67)
    torch.cuda.reset_peak_memory_stats()
    from utils.c010_es_bound_inputs import BoundInputs,stream_verify
    from utils.c010_arm_dual_executor import make_noise_schedule,arm_coordinates
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    executor=None;completed=[];failure=None;last=[0.];reader=None;active_case=[None]
    def poll():
        check();now=time.monotonic()
        if now-last[0]>=1:
            row=dict(monotonic=now,complete_cases=len(completed),completed_fields=2400*len(completed),
                live_case_index=active_case[0],
                live_case_counts=None if executor is None or active_case[0] is None else executor.last_counts,labels=0)
            with (root/'progress_v1.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n');f.flush()
            last[0]=now
        return False
    try:
        executor=load_models(p,poll)
        bounded_json(root/'loaded_states_v1.json',dict(protocol_sha256=digest(p),attempt_nonce=token['nonce'],
            parent_checkpoints=p['parent_checkpoints'],all_model_states_match_historical=True,optimizer_instantiated=False))
        reader=BoundInputs(p,check_budget=poll,read_receipt=lambda r:None)
        for case in p['cases']:
            i=case['index'];identity=case['identity'];poll()
            row=next(r for r in p['data']['development'] if r['clip']==identity['clip'])
            features,observed=reader.conditions(dict(row,noise_seed=identity['seed']),device=executor.device)
            require(observed==identity,'Fixed case identity')
            noises=make_noise_schedule(1,identity['seed'],device=executor.device)
            fh=_tree_hash(features);nh=_tree_hash([dict(initial=n.initial,prefix=n.prefix) for n in noises])
            case_deadline=min(token['worker_deadline'],time.monotonic()+LIMITS['case_seconds'])
            bounded_json(root/f'case_{i:02d}_started.json',dict(index=i,identity=identity,
                protocol_sha256=digest(p),attempt_nonce=token['nonce'],deadline=case_deadline))
            active_case[0]=i
            output=executor.run(features,noises,deadline_monotonic=case_deadline,cancelled=poll,build_graph=False)
            require(_tree_hash(features)==fh and _tree_hash([dict(initial=n.initial,prefix=n.prefix) for n in noises])==nh,'Caller inputs unchanged')
            arrays={}
            for name,track in output['tracks'].items():
                arrays[name+'_committed']=track['committed'].cpu().numpy().copy()
                for w in range(4):
                    arrays[f'{name}_window_{w}']=track['windows'][w].cpu().numpy().copy()
                    arrays[f'{name}_prefix_{w}']=track['prefix_history'][w]['gt'].cpu().numpy().copy()
                    arrays[f'{name}_mask_{w}']=track['prefix_history'][w]['outpainting_mask'].cpu().numpy().copy()
            for w,n in enumerate(noises):
                arrays[f'noise_initial_{w}']=n.initial.cpu().numpy().copy();arrays[f'noise_prefix_{w}']=n.prefix.cpu().numpy().copy()
            protection=verify_arrays(arrays,np,arm_coordinates())
            old=p['old_E9_cases'][i]
            require(old['identity']==identity and file_binding(old['arrays_binding']['path'])==old['arrays_binding'],'Original raw E9 reference binding')
            with np.load(old['arrays_binding']['path'],allow_pickle=False) as z:
                require(arrays['reference_committed'].tobytes()==z['reference_committed'].tobytes(),'Exact original E9 output replay')
            require(output['counts']=={name:dict(entered=800,returned=800) for name in TRACKS}
                and output['ownership']==dict(stage_protected_values=4569600,history_protected_values=10080,committed_protected_values=10080),'Complete live ownership/call accounting')
            dest=root/f'case_{i:02d}_arrays_v1.npz'
            with dest.open('xb') as f:np.savez(f,**arrays)
            item=dict(index=i,identity=identity,arrays_binding=file_binding(dest),conditions_sha256=fh,noise_sha256=nh,
                counts=output['counts'],ownership=output['ownership'],protection=protection,receipt=output['receipt'])
            bounded_json(root/f'case_{i:02d}_completed.json',item);completed.append(item);active_case[0]=None
            del output,arrays,features,noises;poll()
        require(reader.payload_reads==0 and sum(sum(c['returned'] for c in row['counts'].values()) for row in completed)==38400,'All16 actual generations, no labels')
        for model,expected in zip(executor.models,[p['parent_checkpoints'][0]['model_sha256']]+[p['parent_checkpoints'][1]['model_sha256']]*2):
            require(model_hash(model)==expected,'Historical frozen model state unchanged after all generation')
        for parent in p['parent_checkpoints']:stream_verify(parent['binding'],check_budget=poll)
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        bounded_json(root/'generation_result_v1.json',dict(status='ALL16_FROZEN_THREE_TRACK_GENERATION_COMPLETE' if failure is None else 'INFERENCE_STOP',
            failure=failure,protocol_sha256=digest(p),attempt_nonce=token['nonce'],cases=completed,
            completed_case_fields=2400*len(completed),live_last_counts=None if executor is None else executor.last_counts,
            AD=0,updates=0,optimizer_instances=0,label_payload_reads=0 if reader is None else reader.payload_reads,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
            automatic_retry=False,queued_actions=[]))


def score(p,token,root,check):
    import os
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    w=read(root/'generation_result_v1.json');receipt=read(root/'worker_owner_receipt_v1.json')
    require(receipt['return_code']==0 and receipt['failure'] is None and not receipt['kernel_job_remaining']
        and not Identity(**receipt['child']).alive(),'GPU worker fully exited before labels')
    require(w['failure'] is None and w['completed_case_fields']==38400 and w['label_payload_reads']==0
        and w['protocol_sha256']==digest(p) and w['attempt_nonce']==token['nonce'],'One complete no-label generation')
    import numpy as np
    import torch
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_arm_dual_executor import arm_coordinates
    from utils.c010_arm_zero_update_pipeline import _numpy_hash
    from utils.c010_arm_screen_metrics import produce
    from utils.c010_es_control_evaluation import _core,_costs
    old=read(p['old_metrics_binding']['path'])['recipes']['E'];accepted=[]
    require(len(w['cases'])==16,'Full fixed panel before labels')
    for expected,m in zip(p['cases'],w['cases']):
        check();require(m['identity']==expected['identity'] and m['index']==expected['index'],'Fixed raw identity/order')
        require(file_binding(m['arrays_binding']['path'])==m['arrays_binding'],'Immutable completed raw output')
        with np.load(m['arrays_binding']['path'],allow_pickle=False) as z:a={k:z[k] for k in z.files}
        require(verify_arrays(a,np,arm_coordinates())==m['protection'],'Independent raw history/ownership readback')
        require(m['conditions_sha256']==old[m['index']]['baseline']['conditions_sha256']
            and m['noise_sha256']==old[m['index']]['baseline']['noise_sha256'],'Original condition/noise metadata')
        nh=[{key:_numpy_hash(a[f'noise_{key}_{i}']) for key in ('initial','prefix')} for i in range(4)]
        require(hashlib.sha256(json.dumps(nh,sort_keys=True,separators=(',',':')).encode()).hexdigest()==m['noise_sha256'],
                'Independent archived noise content identity')
        accepted.append(a)
    bounded_json(root/'all16_prelabel_barrier_v1.json',dict(status='ALL16_THREE_TRACK_RAW_PREFLIGHT_PASS',
        protocol_sha256=digest(p),attempt_nonce=token['nonce'],cases=16,labels=0,arrays=[m['arrays_binding'] for m in w['cases']]))
    label_receipts=[]
    reader=BoundInputs(p,check_budget=check,read_receipt=lambda r:label_receipts.append(r))
    indexed={name:{} for name in ('native_vs_E9','composite_vs_E9','composite_vs_native')};metric_files=[]
    for m,a in zip(w['cases'],accepted):
        check();label=reader.development_label(m['identity'])
        bounded_json(root/f'label_read_{m["index"]:02d}.json',dict(identity=m['identity'],ordinal=reader.payload_reads,
            protocol_sha256=digest(p),attempt_nonce=token['nonce']))
        require(set(label)=={'schema','origin','identity','target','statistics','source'}
                and label['identity']==m['identity'],'Original six-field opened label schema/identity')
        target=np.asarray(label['target']);stats={k:np.asarray(v) for k,v in label['statistics'].items()}
        metrics={t:produce(a[t+'_committed'][0].astype(np.float64),target,stats,label['source'],
            conditions_sha256=m['conditions_sha256'],noise_sha256=m['noise_sha256']) for t in TRACKS}
        require(metrics['reference']==old[m['index']]['baseline'],'Full original baseline score parity')
        path=root/f'case_{m["index"]:02d}_metrics_v1.json';bounded_json(path,dict(identity=m['identity'],tracks=metrics));metric_files.append(file_binding(path))
        for name,from_,to in [('native_vs_E9','reference','native'),('composite_vs_E9','reference','composite'),('composite_vs_native','native','composite')]:
            # The structural ownership gate applies only to A vs independent R.
            # Other comparisons are physical-cost readouts, not declarations of
            # protected equality between the two trajectories.
            indexed[name][m['identity']['clip'],m['identity']['seed']]=dict(baseline=metrics[from_],candidate=metrics[to],
                protected_values_equal=True)
    require(reader.payload_reads==16 and len(label_receipts)==16 and not torch.cuda.is_initialized(),'Exactly16 legal CPU-only label parses')
    clips=[r['clip'] for r in p['data']['development']];seeds={r['clip']:r['noise_seeds'] for r in p['data']['development']}
    comparisons={}
    for name,rows in indexed.items():
        core=_core(rows,clips,seeds);reg,diff=_costs(rows,'baseline','candidate')
        detail=dict(core=core,regressions=reg,all_cost_differences=diff,
            protection_gate='A_EQUALS_INDEPENDENT_R_VERIFIED_RAW' if name=='composite_vs_E9' else 'NOT_APPLICABLE_PHYSICAL_COMPARISON_ONLY',
            gate='DEVELOPMENT_SCREEN_PASS_ONLY' if not reg and all(x['passed'] for x in core) else 'JOINT_QUALITY_STOP')
        path=root/(name+'_complete_costs_v1.json');bounded_json(path,detail)
        comparisons[name]=dict(core=core,regression_count=len(reg),cost_coordinates=len(diff),gate=detail['gate'],
                              protection_gate=detail['protection_gate'],complete_detail_binding=file_binding(path))
    bounded_json(root/'quality_result_v1.json',dict(status='FROZEN_THREE_TRACK_FIXED16_AUTOMATIC_QUALITY_COMPLETE',
        protocol_sha256=digest(p),attempt_nonce=token['nonce'],comparisons=comparisons,metric_files=metric_files,
        development_label_reads=16,AD=0,updates=0,optimizer_instances=0,original_E140_STOP_unchanged=True,
        sufficient_training_or_unique_cause_established=False,default_promotion=False,independent_confirmation=False,queued_actions=[]))
    bounded_json(root/'scorer_status_v1.json',dict(status='COMPLETE_CPU_SCORE',labels=reader.payload_reads,
        protocol_sha256=digest(p),attempt_nonce=token['nonce'],CUDA_initialized=False))
