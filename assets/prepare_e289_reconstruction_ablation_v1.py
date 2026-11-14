# -*- coding: utf-8 -*-
"""Prepare one new reconstruction arm and review actual saved output losses.

No launcher, checkpoint deserialization, model, CUDA or parameter updates here.
"""
from pathlib import Path
import ast,copy,importlib,importlib.abc,importlib.util,json,math,sys,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import experimental_rollout_pair_executor_v3 as p
from assets.experimental_rollout_component_recipe_e289_v1 import COMPONENTS,coefficients,weighted_objective
NS='logs/e289_reconstruction_preparation_20261014';OUT=ROOT/NS
NEW=['assets/experimental_rollout_component_recipe_e289_v1.py','assets/experimental_rollout_reconstruction_kernel_e289_v1.py','assets/experimental_rollout_archive_quality_e289_v1.py','assets/experimental_rollout_reconstruction_executor_e289_v1.py','assets/prepare_e289_reconstruction_ablation_v1.py']
def load(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
    return p.snapshot(NS+'/'+name)['binding']
def funcs(path):return {n.name:n for n in ast.walk(ast.parse((ROOT/path).read_bytes())) if isinstance(n,ast.FunctionDef)}
def verify_old(protocol):
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))

def prepare():
    p.common.framework_free();p.require(not OUT.exists(),'New preparation only');p.namespace('trial');old=p.load('protocol_v1.json');outcome=p.load('actual_outcome_v1.json');worker=p.load('worker_result_v1.json');verify_old(old)
    p.require(outcome['status']=='COMPLETE_REAL_PAIR_TRIAL' and outcome['optimizer_updates']==4 and all(x['status']=='LOCAL_REGRESSION_STOP' for x in worker['quality_comparisons'].values()),'Historical four-update result retained and closed')
    for path in NEW:compile((ROOT/path).read_bytes(),path,'exec',dont_inherit=True)
    a=funcs('assets/experimental_rollout_pair_executor_v3.py');b=funcs(NEW[3]);unchanged=[]
    for name in ('apply_collected','load_runtime','save','helpers'):
        p.require(ast.dump(a[name],include_attributes=False)==ast.dump(b[name],include_attributes=False),'Original actual initialization/Adam/B1/native helper AST unchanged');unchanged.append(name)
    ka=funcs('assets/experimental_rollout_pair64_kernel_v1.py')['collect_step'];kb=funcs(NEW[1])['collect_step']
    original_with=lambda n:next(x for x in ast.walk(n) if isinstance(x,ast.With) and any(isinstance(y,ast.Name) and y.id=='isolated_model_state' for y in ast.walk(x.items[0])))
    p.require(ast.dump(original_with(ka),include_attributes=False)==ast.dump(original_with(kb),include_attributes=False),'Complete original CFM VJP/BN capture/restoration branch unchanged')
    for path in (NEW[1],):
        p.require(not any(isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr in ('step','backward','Adam','save') for x in ast.walk(ast.parse((ROOT/path).read_bytes()))),'Collector cannot execute optimizer/update/archive')
    shared=copy.deepcopy(old['plan']['arms'][0]['shared']);p.require(shared['max_updates']==2 and coefficients('original_plus_rollout_reconstruction')==(.125,0.,0.,0.,.125,0.,0.,0.),'Two native reconstruction terms only, no normalization')
    arms=[dict(name='original_plus_rollout_reconstruction',shared=shared,rollout_coefficients=list(coefficients('original_plus_rollout_reconstruction')))]
    selected={'gesture_pose':.125,'face_reconstruction':.125}
    protected=[p.snapshot(p.NS+'/'+n)['binding'] for n in ('protocol_v1.json','worker_result_v1.json','actual_outcome_v1.json','raw_v1.npz','original_only_weights.pt','original_plus_rollout_weights.pt')]
    protected.extend([p.snapshot('logs/e287_local_pair_trial_review_20261014/author_review_v1.json')['binding'],p.snapshot('logs/e288_rollout_quality_tradeoff_20261014/descriptive_result_v1.json')['binding'],p.snapshot('logs/e288_rollout_quality_tradeoff_20261014/scipy_numpy_review_v1.json')['binding'],p.snapshot('article/thesis_draft.md')['binding']])
    sources=NEW+['utils/rollout_objectives.py','utils/rollout_stage0.py','utils/rollout_stage0_runtime.py','assets/experimental_rollout_pair_quality_v1.py','assets/diagnostic_live_rollout64_v1.py','assets/run_v5_rollout_stage0.py']
    plan=dict(status='CPU_PREPARED_ONE_NEW_ARM_WITH_FROZEN_HISTORICAL_REFERENCES',arms=arms,selected_components=selected,removed_components=[n for n in COMPONENTS if n not in selected],coefficient_origin='Existing0.125 on retained native terms, six others removed; no renormalization, norm tuning or new activity penalty',archived_raw_binding=worker['raw_binding'],archived_worker_binding=p.snapshot(p.NS+'/worker_result_v1.json')['binding'],historical_groups=['original_only','original_plus_rollout'],historical_groups_NOT_rerun=True,precision=shared['precision'],default_precision_changed=False,original_float32_gate='0/2 unchanged',pairing=dict(full_initial_model_Adam_content='Must exactly match both archived starts',initial_raw_trajectory_warm_history='Must reproduce complete bound E283/E284 initial bytes',ambient_RNG='Original states not exported; no historical global hash identity claim. New ambient144123, all used case-local stochastic factories use original fixed per-window/CFM seeds.',BN='Unchanged actual CFM captureB1/restoreB0/eval-rollout/clip/Adam step/commitB1 once',no_parameter_seed_or_checkpoint_search=True),work=dict(initial_field_calls=1800,update_field_calls=3402,final_field_calls=1800,complete_field_calls=7002,parameter_VJPs=4,max_actual_updates=2,all_actual_modules_expected_calls=7002),resources=dict(owner_seconds=1200,worker_seconds=1080,watchdog_seconds=1105,CUDA_bytes=6<<30,RSS_bytes=8<<30,metadata_bytes=32<<20,raw_uncompressed_reserve_bytes=24<<20,one_inference_weight_cap_bytes=3*(1<<29),free_host_before_start=16<<30,free_GPU_before_start=8<<30,free_disk_before_start=8<<30,proposed_three_fresh_arms_estimate_exceeds_existing20_minutes=True,no_cap_extension=True,unknown_new_kernel_time_and_peak=True),quality=dict(primary='New reconstruction group versus archived original-only baseline, same native metric path/GT/supports/zero tolerance',secondary='New group versus archived full8 only descriptive, cannot replace baseline guard or reopen closed full8 candidate',all_three_metric_arithmetic='CPU from complete actual raw arrays, same implementation',old_negative_replay='CPU historical full8 vs baseline must retain33/40 regressions',all_metrics=old['plan']['quality']['required_metrics'],rule='Any native profile regression -> STOP; no regression and at least one derivative error improvement -> local review required; otherwise no continuity improvement. No automatic expansion or quality promotion.',stages=[0,2],stop_on_runtime_error=True,partial_update_count='UNKNOWN/null if no complete worker result, plus certified stdout lower bound; no automatic retry',baseline_and_full_are_historical_not_contemporaneous=True),research_question='Does reconstruction-only rollout already show loss of activity, or is additional derivative block associated with greater loss in this fixed local treatment?',limitations=['One seen Scott source/one seed/two overlapping units; no significance/generalization/diversity/naturalness inference','Historical baseline and full8 outputs reused, not a new contemporaneous three-arm experiment','Removal changes total auxiliary weight and its global-clip/Adam interaction; not a scale-normalized loss comparison or attribution of an individual derivative term','New full model parameter VJP and actual update path not yet executed; CPU output cotangents do not prove them'],source_bindings=[p.snapshot(x)['binding'] for x in sources],protected_bindings=protected,optimizer_updates=0,training_authorized=False,execution_ready=False,quality_admission='NOT_EVALUATED',independent_review=False)
    OUT.mkdir();binding=save('proposal_v1.json',plan);review=dict(status='STDLIB_COMPONENT_ABLATION_PREPARATION_CHECKED',proposal_binding=binding,unchanged_AST_functions=unchanged,original_CFM_branch_AST_unchanged=True,new_kernel_compiled_only=True,framework_imported=False,checkpoint_deserializations=0,GPU=0,optimizer_updates=0,source_binding=p.snapshot(NEW[4])['binding'])
    print(json.dumps(dict(status=review['status'],binding=save('stdlib_preparation_review_v1.json',review)),ensure_ascii=False))

def review_output():
    p.namespace('trial');old=p.load('protocol_v1.json');verify_old(old);plan=load(NS+'/proposal_v1.json')
    for b in plan['source_bindings']+plan['protected_bindings']:p.require(p.snapshot(b['path'])['binding']==b,'Preparation and historical bindings unchanged')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU native output-only review')
    rows={x['binding']['path']:x for x in old['sources']};leaves={}
    for package in ('utils','datasets'):
        p.require(package not in sys.modules,'Fresh bound actual leaves');m=types.ModuleType(package);m.__package__=package;m.__path__=[];m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in rows:
        if path.split('/')[0] in ('utils','datasets') and path.endswith('.py'):
            name=path[:-3].replace('/','.');leaves[name[:-9] if name.endswith('.__init__') else name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];p.verify(rows[path]);m.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            p.require(name in leaves and target is None,'Frozen objective leaves only');path=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/path),loader=Loader(),submodule_search_locations=[] if path.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import compute_rollout_objectives
    from assets.experimental_rollout_archive_quality_e289_v1 import compare_saved_outputs
    material={x['role']:x['binding']['path'] for x in old['materials']}
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/plan['archived_raw_binding']['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files if not k.startswith(('sample_','buffer_value_'))}
    cases=[x['case'] for x in plan['arms'][0]['shared']['steps']];cotangents={};reviews=[]
    for case in cases:
        mode=case['mode'];start,stop=case['score_relative_frames']
        for stage in ('initial','original_only','original_plus_rollout'):
            pred=torch.from_numpy(raw[stage+'_'+mode+'_commit']).clone().requires_grad_(True)
            extras={} if mode=='cold_start' else dict(prediction_history=torch.from_numpy(raw[stage+'_'+mode+'_history']),target_history=torch.from_numpy(bank['gt_normalized'][0,10:30]).unsqueeze(0).double())
            objective=compute_rollout_objectives(pred,torch.from_numpy(bank['gt_normalized'][0,start:stop]).unsqueeze(0).double(),unit_kind=mode,dt=1/15,mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'],amplitude_block_frames=10,**extras)
            losses=objective['losses'];recon=weighted_objective(losses,'original_plus_rollout_reconstruction');full=weighted_objective(losses,'original_plus_rollout')
            direct_recon=losses['gesture_pose']*.125+losses['face_reconstruction']*.125;direct_full=None
            for loss in losses.values():direct_full=loss*.125 if direct_full is None else direct_full+loss*.125
            p.require(torch.equal(recon,direct_recon) and torch.equal(full,direct_full) and weighted_objective(losses,'original_only') is None,'Exact fixed scalar recipes; baseline has no auxiliary gradient')
            gr=torch.autograd.grad(recon,pred,retain_graph=True)[0];gf=torch.autograd.grad(full,pred,retain_graph=True)[0];reference=torch.autograd.grad(direct_recon,pred)[0]
            p.require(torch.equal(gr,reference) and torch.isfinite(gr).all() and torch.isfinite(gf).all() and gr.shape==gf.shape==pred.shape,'Actual full output cotangent parity and finite complete arrays')
            cotangents[stage+'_'+mode+'_reconstruction']=gr.detach().numpy().copy();cotangents[stage+'_'+mode+'_full8']=gf.detach().numpy().copy()
            reviews.append(dict(stage=stage,mode=mode,native_loss_terms={n:float(v.detach()) for n,v in losses.items()},selected=['gesture_pose','face_reconstruction'],reconstruction_scalar=float(recon.detach()),full8_scalar=float(full.detach()),output_cotangent_elements=gr.numel(),direct_reconstruction_cotangent_bitwise=True,full8_scalar_legacy_order_bitwise=True,history_detached=mode=='self_history'))
    # Real archived arrays used as a deliberate identity check, never a new arm's output.
    identity={}
    for case in cases:
        mode=case['mode']
        for key in ('commit',) if mode=='cold_start' else ('commit','warm','history'):identity['original_plus_rollout_reconstruction_'+mode+'_'+key]=raw['original_only_'+mode+'_'+key]
    scored=compare_saved_outputs(bank,cases,raw,identity,lambda:None)
    p.require(all(v['status']=='NO_LOCAL_CONTINUITY_IMPROVEMENT' and v['regression_count']==0 for v in scored['reconstruction_vs_archived_baseline'].values()),'Identity raw input is not a new quality improvement')
    p.require([scored['archived_full_vs_archived_baseline'][m]['regression_count'] for m in ('cold_start','self_history')]==[33,40],'All historical negative regressions retained')
    p.require(len(cotangents)==12 and not torch.cuda.is_initialized() and 'models' not in sys.modules,'No real model or GPU in CPU objective review')
    path=OUT/'CPU_output_cotangents_v1.npz'
    with path.open('xb') as f:np.savez_compressed(f,**cotangents)
    result=dict(status='PASS_REAL_OUTPUT_COMPONENT_SELECTION_CPU_ONLY',source_binding=p.snapshot(NEW[4])['binding'],proposal_binding=p.snapshot(NS+'/proposal_v1.json')['binding'],cotangent_binding=p.snapshot(NS+'/CPU_output_cotangents_v1.npz')['binding'],real_output_units=6,output_VJPs=18,raw_cotangent_arrays=12,reviews=reviews,identity_quality_checks={m:v['status'] for m,v in scored['reconstruction_vs_archived_baseline'].items()},archived_regression_counts={'cold_start':33,'self_history':40},new_model_parameter_VJPs=0,new_model_forward_calls=0,checkpoint_deserializations=0,CUDA_initialized=False,optimizer_updates=0,new_arm_quality_NOT_evaluated=True,full_kernel_GPU_unexecuted=True,independent_review=False)
    print(json.dumps(dict(status=result['status'],binding=save('CPU_output_objective_review_v1.json',result)),ensure_ascii=False))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--review-output']:review_output()
    else:raise SystemExit('Use --prepare or --review-output; no GPU execution options')
