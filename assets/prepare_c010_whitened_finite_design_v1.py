"""One finite-scale calibration and disabled learning DESIGN; never a runner.

Reuses saved C31/C32 heads, H32 and already accepted Adam response magnitudes.
No parent, labels, neural forward, AD, optimizer or model parameter writes.
No direction, gain, learning-rate grid, quality or checkpoint selection.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require

OUT=ROOT/'logs/c010_whitened_finite_design_20261025'
TRAIN=ROOT/'logs/c010_C32_resource_ready_20261025T043205Z'
OLD=ROOT/'logs/c010_C32_DC_AC_real_20261025T051911Z/actual_run/worker_result_v1.json'
ADAM=ROOT/'logs/c010_C32_whitened_fresh_Adam_clipped_v2_20261025/analysis_result_v1.json'
GPU=ROOT/'logs/c010_whitened_zero_runtime_v2_20261025/fixed_GPU_result_handoff_v1.json'
QUALITY=ROOT/'logs/c010_C32_quality_real_20261025T044640Z'
SCHEMES=('fresh_unwhitened','fresh_symmetric_whitened')


def read(p):return json.loads(Path(p).read_text('utf-8'))


def check_bindings(plan):
    for b in plan['bindings']:require(file_binding(b['path'])==b,'Frozen design input changed: '+b['path'])


def freeze():
    worker=read(TRAIN/'actual_run/worker_result_v1.json');old=read(OLD);adam=read(ADAM);gpu=read(GPU)
    require(gpu['real_GPU_original_loss_connection_validated'] and gpu['new_V_parameters_still_zero'],'Completed zero-update GPU connection')
    require(adam['decision']=='LOCAL_FRESH_ADAM_COMPARISON_PASS_NOT_TRAINING_OR_QUALITY_ADMISSION','Existing fixed Adam direction accepted')
    inputs=[file_binding(p) for p in (Path(__file__),GPU,OLD,ADAM,TRAIN/'enabled_protocol_v1.json',TRAIN/'actual_run/worker_result_v1.json',
        QUALITY/'enabled_protocol_v1.json',QUALITY/'actual_run/quality_decision_v1.json',ROOT/'utils/c010_arm_zero_update_pipeline.py')]
    inputs += [worker['snapshots'][i]['binding'] for i in (31,32)]+[old['arrays_binding'],adam['arrays_binding']]
    OUT.mkdir(exist_ok=False)
    plan=dict(schema='c010_whitened_finite_design_rule_v1',bindings=inputs,
        heads=[worker['snapshots'][i] for i in (31,32)],cached_bridge_arrays=old['arrays_binding'],prior_Adam_responses=adam['arrays_binding'],
        anchor_rule='For each source average8 per-case free-frame mean-square of f32(H32)-f31(H32); B=max of4 source RMS values',
        LR_rule='For each scheme reuse old raw_output_RMS R_s, set one fixed eta=B/max_s(R_s); no later resizing or search',
        control='Same3096 split parameters, frozen C32 features/base, U identity vs V fixed symmetric roots; matched initial worst-source finite effect, not identical LR',
        interpretation='C31->C32 parameter change evaluated on fixed H32, not the exact hidden/input state during that historical update',
        finite_scale_is_a_heuristic=True,no_claim_of_future_step_bound=True,
        training_updates_per_scheme=32,monitor_steps=[0,8,16,32],fixed_endpoint=32,
        scientific_hyperparameter_candidates=1,schemes=list(SCHEMES),
        execution_enabled=False,execution_ready=False,training_authorized=False,
        parameter_updates_permitted=False,public_training_entrypoint=None,
        wall_seconds=90,RSS_bytes=1536<<20,output_bytes=16<<20,
        new_fields=0,new_AD=0,new_updates=0,optimizer_instances=0,label_payload_reads=0,queued_actions=[])
    bounded_json(OUT/'frozen_scale_rule_v1.json',plan);check_bindings(plan)
    print(json.dumps(dict(status='ONE_FINITE_SCALE_RULE_FROZEN',updates=0)))


def extract():
    start=time.monotonic();plan=read(OUT/'frozen_scale_rule_v1.json');check_bindings(plan)
    import psutil
    import numpy as np
    import torch
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    arrays={}
    for row in plan['heads']:
        bundle=torch.load(row['binding']['path'],map_location='cpu',weights_only=True,mmap=True)
        require(bundle['step']==row['step'] and _tree_hash(bundle['head'])==row['head_sha256'],'Saved small head content')
        keys=('layers.0.weight','layers.0.bias','layers.2.weight','layers.2.bias')
        require(set(bundle['head'])==set(keys),'Original four head tensors')
        for i,key in enumerate(keys):
            v=bundle['head'][key];require(v.device.type=='cpu' and v.dtype==torch.float32 and not v.requires_grad,'Saved CPU head tensor')
            arrays[f'step{row["step"]}_{i}']=v.numpy().copy()
        del bundle
    require(not torch.cuda.is_initialized(),'CPU small-artifact extraction only')
    require(time.monotonic()-start<plan['wall_seconds'] and psutil.Process().memory_info().rss<plan['RSS_bytes'],'Extraction budget')
    with (OUT/'saved_head_arrays_v1.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    check_bindings(plan)
    bounded_json(OUT/'extraction_receipt_v1.json',dict(status='BOUND_SMALL_HEAD_ARRAYS_EXTRACTED_NOT_LEARNING',
        arrays_binding=file_binding(OUT/'saved_head_arrays_v1.npz'),saved_Adam_container_parsed_but_not_used=True,
        optimizer_instances=0,moments_restored=False,new_fields=0,new_AD=0,new_updates=0,label_payload_reads=0,
        parent_weights_read=False,CUDA_initialized=False,elapsed_seconds=time.monotonic()-start))
    print(json.dumps(dict(status='SMALL_HEAD_EXTRACTION_COMPLETE',updates=0)))


def finite_response(np,h,weights):
    w1,b1,w2,b2=weights;p=h@w1.T+b1;a=p/(1+np.exp(-p))
    return a@w2.T+b2


def design():
    start=time.monotonic();plan=read(OUT/'frozen_scale_rule_v1.json');check_bindings(plan)
    import numpy as np
    import psutil
    ex=read(OUT/'extraction_receipt_v1.json');require(file_binding(ex['arrays_binding']['path'])==ex['arrays_binding'],'Extracted head archive')
    old=read(OLD);adam=read(ADAM);train=read(TRAIN/'enabled_protocol_v1.json');quality=read(QUALITY/'enabled_protocol_v1.json')
    per_source=[];responses={};maximum_c32_reconstruction_error=0.
    with np.load(ex['arrays_binding']['path'],allow_pickle=False) as heads,np.load(plan['cached_bridge_arrays']['path'],allow_pickle=False) as cache:
        weights={s:[heads[f'step{s}_{i}'].astype(np.float64) for i in range(4)] for s in (31,32)}
        require(all(np.array_equal(heads[f'step32_{i}'],cache[f'head_{i}']) for i in range(4)),'Same C32 weights as prior bridge')
        for row in old['source_results']:
            energies=[];i=row['source_index'];cases=[]
            for case in row['cases']:
                key=case['prefix'];h=cache[key+'_hidden'].astype(np.float64);n=case['known_prefix_frames']
                require(n in (0,20),'Actual free mask role')
                a=finite_response(np,h,weights[32]);b=finite_response(np,h,weights[31]);delta=a-b
                require(np.isfinite(delta).all(),'Finite historical parameter-change response')
                energy=float(np.mean(delta[:,n:]**2));energies.append(energy);responses[key+'_finite_delta']=delta
                maximum_c32_reconstruction_error=max(maximum_c32_reconstruction_error,float(np.max(np.abs(a-cache[key+'_residual']))))
                cases.append(dict(draw=case['draw'],known_prefix_frames=n,free_RMS=math.sqrt(energy)))
            require(len(energies)==8,'Eight equal-weight cached cases per source')
            per_source.append(dict(source_index=i,finite_step_free_RMS=math.sqrt(math.fsum(energies)/8),cases=cases))
    B=max(row['finite_step_free_RMS'] for row in per_source);require(math.isfinite(B) and B>0,'Observed nonzero finite anchor')
    rates={};scale_details={}
    for scheme in SCHEMES:
        raw=[row['measures'][scheme]['raw_output_RMS'] for row in adam['sources']]
        require(len(raw)==4 and all(math.isfinite(x) and x>0 for x in raw),'Reuse four prior Adam response magnitudes')
        rate=B/max(raw);rates[scheme]=rate
        scale_details[scheme]=dict(fixed_learning_rate=rate,prior_raw_RMS=raw,
            initial_calibration_response_RMS_by_source=[rate*x for x in raw],old_lr_ratio=rate/train['optimizer']['learning_rate'])
    with (OUT/'finite_anchor_arrays_v1.npz').open('xb') as f:np.savez_compressed(f,**responses)
    calibration=dict(status='FINITE_SCALE_CALIBRATION_COMPLETE_NOT_LEARNING_OR_QUALITY',anchor_B=B,
        anchor_by_source=per_source,scheme_scales=scale_details,maximum_FP64_C32_reconstruction_vs_saved_FP32=maximum_c32_reconstruction_error,
        arrays_binding=file_binding(OUT/'finite_anchor_arrays_v1.npz'),extraction_binding=file_binding(OUT/'extraction_receipt_v1.json'),
        no_loss_or_quality_used_to_choose_scale=True,no_grid_or_direction_recompute=True,
        no_exact_actual_training_step_or_future_bound_claim=True,new_fields=0,new_AD=0,new_updates=0,optimizer_instances=0,label_payload_reads=0)
    bounded_json(OUT/'finite_scale_result_v1.json',calibration)
    updates=[t for t in train['tasks'] if t['kind']=='original_update'];monitors=[t for t in train['tasks'] if t['kind']=='original_monitor' and t['step']==0]
    require(len(updates)==32 and [t['step'] for t in updates]==list(range(1,33)) and len(monitors)==4,'Exact existing32-step schedule')
    tasks=[]
    def add(scheme,kind,step,source,seeds,fields):
        tasks.append(dict(index=len(tasks),scheme=scheme,kind=kind,step=step,source_index=source,seeds=seeds,fields=fields))
    for m in monitors:add('shared_zero','monitor',0,m['source_index'],m['seeds'],8)
    for scheme in SCHEMES:
        for t in updates:
            add(scheme,'update',t['step'],t['source_index'],t['seeds'],8)
            if t['step'] in (8,16,32):
                for m in monitors:add(scheme,'monitor',t['step'],m['source_index'],m['seeds'],8)
    require(sum(t['fields'] for t in tasks)==736 and sum(t['kind']=='update' for t in tasks)==64,'Fixed complete training phase arithmetic')
    optimizer={k:v for k,v in train['optimizer'].items() if k not in ('learning_rate','parameters')}
    optimizer.update(parameters='new3096 coordinates only; frozen C32 base',initial_moments='fresh zero per scheme',clip_epsilon=1e-6,
        LR_fixed_for_each_scheme=rates,restore_parent_moments=False,restore_C32_moments=False)
    future=dict(schema='c010_whitened_finite_learning_design_v1',status='FIXED_DESIGN_ONLY_NOT_TRAINING_ADMISSION',
        execution_enabled=False,execution_ready=False,training_authorized=False,parameter_updates_permitted=False,entrypoint=None,
        base='Exact frozen C32 head and E9; both schemes start at the same function with zero new blocks',
        parameter_count_per_scheme=3096,schemes=list(SCHEMES),optimizer=optimizer,
        geometry='U uses identity roots; W uses the frozen unique SPD roots. Same DC/AC features and actual free masks; no capacity change',
        comparison_scope='Whitening with independently fixed equal worst-source initial effect units; rates differ by design, not a pure equal-LR claim',
        scale_binding=file_binding(OUT/'finite_scale_result_v1.json'),updates_per_scheme=32,endpoint=32,monitor_steps=[0,8,16,32],
        tasks=tasks,training_field_cap=736,training_VJP_cap=64,training_update_cap=64,
        training_limits=dict(owner_seconds=600,worker_seconds=540,watchdog_seconds=570,CPU_readback_seconds=60,
            worker_RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,minimum_available_host_bytes=12<<30,
            minimum_free_GPU_bytes=9<<30,minimum_free_output_disk_bytes=1<<30,output_bytes=128<<20,log_bytes=8<<20),
        operation_gate=dict(fixed_step=32,required='Both schemes must pass all4 source original-total-loss decreases >1e-5+1e-4*shared_zero_baseline',
            failure='OPTIMIZATION_INCONCLUSIVE_STOP; no quality phase, later checkpoint choice, LR/step extension or automatic retry'),
        snapshots='new parameters and full fresh Adam state at0..32 per scheme; no old34392-head optimizer interface reuse',
        observations='At shared0 and both32 monitor fields save H, base/DC/AC residuals, actual xt/time/prefix GT/mask and full predicted field, original nine losses; no extra neural call',
        physical_assessment=dict(separate_scope_required=True,execution_enabled=False,quality_cases_per_scheme=copy.deepcopy(quality['cases']),
            cases_total=32,field_cap=51200,updates=0,AD=0,optimizer_instances=0,
            owner_seconds=3600,worker_seconds=3480,watchdog_seconds=3540,CPU_scoring_seconds=120,
            original_quality_protocol_binding=file_binding(QUALITY/'enabled_protocol_v1.json'),
            unchanged_gate='Original E9 paired metrics parity, five source-aggregated core benefits>=5%, zero coordinate-cost regressions and exact168 protected coordinates',
            W_vs_U_rule='W core errors/jerk <=U in every core, strict improvement in at least1, no coordinate-cost regressions; all original E9 gates still required',
            C32='Report cached C32 comparison separately without rerunning C32 or selecting endpoints',
            label_scope='Only already-opened development support; generated before label scoring; no sealed outputs',
            independent_confirmation=False,naturalness='not measured',automatic_phase_start=False),
        interpretation=dict(W_pass_and_dominate_U='Supports this normalized finite-budget parameterization on opened support only',
            neither_pass='Does not prove target mismatch, insufficient capacity or inherent FM jitter; finite effect/learning/context remain unresolved',
            operation_fail='No sufficient optimization manipulation; no causal conclusion about objective'),
        no_quality_or_endpoint_selection=True,no_new_gain_or_step_grid=True,no_default_promotion=True,
        actual_updates=0,actual_fields=0,actual_AD=0,optimizer_instances=0,queued_actions=[])
    bounded_json(OUT/'disabled_learning_design_v1.json',future)
    check_bindings(plan)
    require('torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'Design calculation has no model/framework')
    require(time.monotonic()-start<plan['wall_seconds'] and psutil.Process().memory_info().rss<plan['RSS_bytes'],'Design CPU budget')
    print(json.dumps(dict(status=future['status'],B=B,fixed_learning_rates=rates,planned_training_fields=736,actual_updates=0)))


def verify():
    start=time.monotonic();plan=read(OUT/'frozen_scale_rule_v1.json');check_bindings(plan)
    import numpy as np
    result=read(OUT/'finite_scale_result_v1.json');design=read(OUT/'disabled_learning_design_v1.json');ex=read(OUT/'extraction_receipt_v1.json')
    for b in (result['arrays_binding'],ex['arrays_binding']):require(file_binding(b['path'])==b,'Calibration arrays unchanged')
    with np.load(ex['arrays_binding']['path'],allow_pickle=False) as weights,np.load(plan['cached_bridge_arrays']['path'],allow_pickle=False) as old,np.load(result['arrays_binding']['path'],allow_pickle=False) as saved:
        w={s:[weights[f'step{s}_{j}'].astype(np.float64) for j in range(4)] for s in (31,32)}
        largest=0.;elements=0;source_RMS=[]
        for row in result['anchor_by_source']:
            energies=[];i=row['source_index']
            for case in row['cases']:
                key=f'r{i}_d{case["draw"]}';h=old[key+'_hidden'].astype(np.float64)
                a={}
                for s in (31,32):
                    z=np.einsum('bti,oi->bto',h,w[s][0])+w[s][1]
                    a[s]=z/(1+np.exp(-z))
                # Alternate finite difference algebra avoids subtracting outputs.
                expected=np.einsum('bti,oi->bto',a[32]-a[31],w[32][2])+np.einsum('bti,oi->bto',a[31],w[32][2]-w[31][2])+(w[32][3]-w[31][3])
                actual=saved[key+'_finite_delta'];largest=max(largest,float(np.max(np.abs(expected-actual))));elements+=actual.size
                require(np.allclose(expected,actual,rtol=1e-7,atol=1e-12),'Independent finite step response')
                n=case['known_prefix_frames'];flat=expected[:,n:].reshape(-1).tolist()
                energies.append(math.fsum(x*x for x in flat)/len(flat))
            source_RMS.append(math.sqrt(math.fsum(energies)/8))
        B=max(source_RMS);require(abs(B-result['anchor_B'])<=1e-10*B,'Independent anchor units')
    adam=read(ADAM)
    for scheme in SCHEMES:
        raw=[row['measures'][scheme]['raw_output_RMS'] for row in adam['sources']]
        eta=design['optimizer']['LR_fixed_for_each_scheme'][scheme]
        require(abs(eta*max(raw)-B)<=1e-10*B and eta>0,'Same initial max effect units per scheme')
    tasks=design['tasks'];require(sum(t['fields'] for t in tasks)==736 and len(tasks)==92,'Task arithmetic')
    for scheme in SCHEMES:
        updates=[t for t in tasks if t['scheme']==scheme and t['kind']=='update']
        require(len(updates)==32 and all(sum(t['source_index']==i for t in updates)==8 for i in range(4)),'Both schemes identical source budget')
    require(design['physical_assessment']['field_cap']==32*1600 and all(design[k] is False for k in ('execution_enabled','execution_ready','training_authorized','parameter_updates_permitted')),'No execution admission')
    require(design['entrypoint'] is None and not design['queued_actions'] and 'torch' not in sys.modules,'No training runner or model')
    check_bindings(plan);require(time.monotonic()-start<90,'Readback time bound')
    bounded_json(OUT/'independent_design_readback_v1.json',dict(status='FINITE_SCALE_AND_DISABLED_DESIGN_READBACK_PASS_NOT_LEARNING',
        finite_response_elements=elements,maximum_alternate_algebra_absolute_difference=largest,
        independently_recomputed_anchor_B=B,planned_training_fields=736,planned_training_VJPs=64,planned_training_updates=64,
        planned_separate_quality_fields=51200,actual_fields=0,actual_AD=0,actual_updates=0,optimizer_instances=0,label_payload_reads=0,
        elapsed_seconds=time.monotonic()-start,design_binding=file_binding(OUT/'disabled_learning_design_v1.json'),queued_actions=[]))
    print(json.dumps(dict(status='FINITE_SCALE_DESIGN_READBACK_PASS',finite_elements=elements,max_difference=largest,actual_updates=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for mode in ('freeze','extract','design','verify'):g.add_argument('--'+mode,action='store_true')
    a=p.parse_args()
    if a.freeze:freeze()
    elif a.extract:extract()
    elif a.design:design()
    else:verify()
