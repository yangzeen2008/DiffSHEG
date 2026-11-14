"""Source + CPU feature tensor checks only. Never instantiate or call a model."""
from pathlib import Path
import ast
import hashlib
import json
import sys
import time
import types

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'logs/c010_known_expression_isolation_20261024'


def bind(path):
    raw=path.read_bytes()
    return dict(path=path.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    began=time.monotonic();assert not OUT.exists()
    from assets import c010_known_expression_input_ablation_v1 as adapter
    require=lambda condition,message: None if condition else (_ for _ in ()).throw(AssertionError(message))
    unit=adapter.method_unit();original=adapter.original_method()
    compile(unit,'known_region_source_only','exec')
    inserted=adapter.nodes(adapter.INSERTION);guards=adapter.nodes(adapter.GUARDS)
    expression_call=next(i for i,n in enumerate(unit.body[0].body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='exp_noise_t' for t in n.targets))
    injection_index=next(i for i,n in enumerate(unit.body[0].body) if adapter.dump(n)==adapter.dump(inserted[0]))
    concat_index=next(i for i,n in enumerate(unit.body[0].body) if adapter.dump(n)==adapter.dump(adapter.nodes(adapter.CONCAT)[0]))
    require(expression_call<injection_index and concat_index==injection_index+1,'Transform occurs after expression encoder and immediately before direct concat')
    captures=[ROOT/f'logs/e580_matched_recipe_pilot_retry1_20261020/x0_step240_seed{s}_capture_v1.npz' for s in (144123,244123)]
    paths=[Path(__file__),ROOT/'assets/c010_known_expression_input_ablation_v1.py',ROOT/'assets/e582_expression_input_ablation_v1.py',
        ROOT/'models/transformer.py',ROOT/'models/flow_matching.py',ROOT/'trainers/ddpm_beat_trainer.py',ROOT/'utils/prefix_conditioning.py',
        ROOT/'logs/c010_quality_priority_direction_20261024/current_handoff_and_result_v1.json',
        ROOT/'logs/c010_quality_priority_direction_20261024/priority_and_direction_v1.json',
        ROOT/'logs/c010_automatic_evaluation_20261024/current_handoff_and_result_v1.json',
        ROOT/'logs/e582_expression_route_CPU_20261021/CPU_result_v1.json',ROOT/'article/thesis_draft.md',ROOT/'article/experiment_results.md']+captures
    bindings=[bind(p) for p in paths]
    OUT.mkdir()
    save('CPU_plan_v1.json',dict(status='SOURCE_AND_FEATURE_TENSOR_ONLY_FROZEN',bindings=bindings,
        source='Reuse E582 source gate and insertion point, restore exact production AST, insert three explicit guards and one conditional feature transform.',
        tensor_scope='Two archived real mask/prefix sets ×fourwindows; deterministic synthetic detached B,T,51 features. These are NOT the model predicted expression conditions.',
        CPU_seconds=60,RSS_limit_bytes=1073741824,STOP_file='STOP.json',model_instantiations=0,model_forwards=0,
        weights_loaded=False,GPU_calls=0,training_updates=0,quality_evaluated=False,automatic_retries=False))
    with (OUT/'generated_method_source_v1.py').open('x',encoding='utf8') as f:f.write(ast.unparse(unit)+'\n')
    import numpy as np
    import torch
    import psutil
    torch.set_num_threads(1)
    peak=0;checks=[]
    def budget():
        nonlocal peak
        peak=max(peak,psutil.Process().memory_info().rss)
        require(time.monotonic()-began<60 and peak<1073741824 and not (OUT/'STOP.json').exists(),'CPU budget/STOP')
        require(not torch.cuda.is_initialized(),'CUDA never initialized')
    def exact(a,b):
        return a.dtype==b.dtype and a.shape==b.shape and a.detach().contiguous().numpy().tobytes()==b.detach().contiguous().numpy().tobytes()
    def check(name,condition):
        budget();require(condition,name);checks.append(dict(name=name,passed=True))
    check('production_AST_exact_after_removing_only_declared_insertions',adapter.dump(original)==adapter.dump(adapter.original_method()))
    feature_code=compile(ast.fix_missing_locations(ast.Module(body=inserted,type_ignores=[])),'actual_inserted_feature_block','exec')
    guard_code=compile(ast.fix_missing_locations(ast.Module(body=guards,type_ignores=[])),'actual_inserted_guards','exec')
    def run_feature(condition,mask,route):
        context=dict(self=types.SimpleNamespace(experimental_known_expression_route=route),expr_cond=condition,
                     expression_y={'outpainting_mask':mask},_c010_suppress_known_expression_feature=adapter.suppress_known_expression_feature)
        exec(feature_code,context)
        return context['expr_cond']
    for route,sqrt_alphas,recipe,prefix,accepted in [
        ('enabled',None,'x0',True,True),('suppress_known',None,'x0',True,True),
        (None,None,'x0',True,False),('zero',None,'x0',True,False),('suppress_known',object(),'x0',True,False),
        ('suppress_known',None,'velocity',True,False),('suppress_known',None,'x0',False,False)]:
        context=dict(self=types.SimpleNamespace(experimental_known_expression_route=route,opt=types.SimpleNamespace(fm_expression_condition=recipe,fm_prefix_condition=prefix)),sqrt_alphas=sqrt_alphas)
        try:exec(guard_code,context);success=True
        except ValueError:success=False
        check('explicit_guard_'+str((route,sqrt_alphas is None,recipe,prefix)),success==accepted)
    cases=[]
    for capture in captures:
        with np.load(capture,allow_pickle=False) as z:
            for wi in range(4):
                budget();mask_np=z['mask_'+str(wi)].copy();prefix=z['prefix_'+str(wi)].copy()
                require(mask_np.shape==prefix.shape==(8,34,192) and mask_np.dtype==bool,'Archived real prefix layout')
                history=torch.from_numpy(prefix.copy());history_before=history.clone()
                mask=torch.from_numpy(mask_np[...,141:].copy());mask_before=mask.clone()
                # Distinct values including negative/signed zero; no model or raw GT future used.
                values=np.arange(mask.numel(),dtype=np.float64).reshape(mask.shape)/307.-9
                values.flat[0]=-0.
                condition=torch.from_numpy(values.copy());condition_before=condition.clone()
                audio=torch.arange(8*34*128,dtype=torch.float64).reshape(8,34,128)/101
                audio_before=audio.clone()
                enabled=run_feature(condition,mask,'enabled');changed=run_feature(condition,mask,'suppress_known')
                reference=condition.numpy().copy();reference[mask_np[...,141:]]=0.
                check(f'{capture.stem}_w{wi}_enabled_identity',enabled is condition and exact(enabled,condition_before))
                check(f'{capture.stem}_w{wi}_unknown_exact',exact(changed[~mask],condition_before[~mask]))
                check(f'{capture.stem}_w{wi}_known_zero',torch.count_nonzero(changed[mask]).item()==0)
                check(f'{capture.stem}_w{wi}_independent_numpy_reference',changed.numpy().tobytes()==reference.tobytes())
                check(f'{capture.stem}_w{wi}_inputs_not_mutated',exact(history,history_before) and exact(mask,mask_before) and exact(condition,condition_before) and exact(audio,audio_before))
                cat=torch.cat((audio,changed),dim=-1)
                check(f'{capture.stem}_w{wi}_audio_lanes_exact',exact(cat[...,:128],audio_before))
                check(f'{capture.stem}_w{wi}_no_autograd_or_shape_change',not changed.requires_grad and changed.grad_fn is None and changed.shape==condition.shape and changed.dtype==condition.dtype)
                if wi==0:check(f'{capture.stem}_cold_entire_feature_exact',not mask.any().item() and exact(changed,condition_before))
                else:require(mask[:,:20].all().item() and not mask[:,20:].any().item(),'Actual known20 only')
                cases.append(dict(capture=capture.relative_to(ROOT).as_posix(),window_index=wi,batch=8,frames=34,channels=51,
                    known_coordinates=int(mask.sum()),unknown_coordinates=int((~mask).sum()),unknown_exact=True,history_exact=True,synthetic_feature_only=True))
    for dtype in (torch.float32,torch.float64):
        c=torch.tensor([[[-0.,1.,-2.]*17]*2],dtype=dtype);mask=torch.zeros_like(c,dtype=torch.bool);mask[:,0,::2]=True
        result=run_feature(c,mask,'suppress_known')
        check('elementwise_nonuniform_mask_'+str(dtype),exact(result[~mask],c[~mask]) and torch.count_nonzero(result[mask]).item()==0 and result.dtype==dtype)
    base=torch.zeros((1,2,51),dtype=torch.float32);mask=torch.zeros_like(base,dtype=torch.bool)
    invalid=[(base,mask.float()),(base,mask[:,:1]),(torch.zeros(1,2,50),torch.zeros(1,2,50,dtype=torch.bool)),
        (base.long(),mask),(base.clone().requires_grad_(True),mask)]
    for i,(c,m) in enumerate(invalid):
        try:adapter.suppress_known_expression_feature(c,m);rejected=False
        except (ValueError,TypeError):rejected=True
        check('invalid_tensor_contract_'+str(i),rejected)
    for b in bindings:require(bind(ROOT/b['path'])==b,'Bound input unchanged: '+b['path'])
    check('no_model_or_training_modules_imported',not any(name=='models' or name.startswith(('models.','trainers.','torch.optim')) for name in sys.modules))
    result=dict(status='PASS_CPU_SOURCE_AND_FEATURE_ISOLATION_ONLY',checks=checks,check_count=len(checks),archived_mask_cases=cases,
        model_instantiations=0,model_forwards=0,weights_loaded=False,backward_calls=0,optimizer_updates=0,GPU_calls=0,CUDA_initialized=False,
        production_files_unchanged=True,source_AST_restoration_exact=True,actual_expression_branch_output_compared=False,
        actual_model_output_or_quality_evaluated=False,
        scope='Actual archived masks and prefix bytes, synthetic detached feature tensors, exact AST source isolation. No fake network output, full-network execution or trained-checkpoint result.',
        limitations='Source location/restoration establishes no edited expression-encoder statement. It is not a runtime comparison of expression outputs, RNG, buffers or complete generated trajectories.',
        CPU_seconds=time.monotonic()-began,peak_RSS_bytes=peak,torch_version=torch.__version__,input_bindings=bindings)
    save('CPU_result_v1.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('checks','archived_mask_cases','input_bindings')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
