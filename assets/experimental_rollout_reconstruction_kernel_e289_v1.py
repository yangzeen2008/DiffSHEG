"""Real two-stage gradient collector for a proposed, isolated Float64 pair.

Library only: no optimizer construction/step, launcher, or checkpoint writer.
New reconstruction selection has CPU-output checks only; full parameter VJP
not yet executed. The owned runner must bind inputs and enforce its
fixed budget and separately consume B1 after successful gradient collection.
"""


def collect_step(model, sampler, opt, bank, case, *, arm, check, epoch=9):
    import gc
    import torch
    from models.transformer import UniDiffuser
    from assets.diagnostic_live_rollout64_v1 import (
        ActualFloat64Field, OriginalNoise64Flow,
        install_time_linear_bridges, actual_full_unit_objectives,
    )
    from assets.run_v5_rollout_stage0 import cfm_diagnostic_losses, case_features
    from utils.rollout_stage0 import run_stage0_rollout
    from utils.rollout_stage0_runtime import isolated_model_state, execution_state_hash
    from utils.rollout_objectives import COMPONENTS
    from torch.utils.checkpoint import set_checkpoint_early_stop

    from assets.experimental_rollout_component_recipe_e289_v1 import coefficients,weighted_objective
    recipe=coefficients(arm)
    if type(model) is not UniDiffuser or type(sampler) is not OriginalNoise64Flow:
        raise ValueError('Actual production model and original precision sampler required')
    parameters=list(model.named_parameters())
    if len(parameters)!=552 or sum(p.numel() for _,p in parameters)!=156042224:
        raise ValueError('Complete E9 architecture required')
    if any(not p.requires_grad or p.dtype!=torch.float64 or p.grad is not None for _,p in parameters):
        raise ValueError('Complete Double parameters and empty .grad required')
    cold=case['mode']=='cold_start'
    if case['mode'] not in ('cold_start','self_history') or case['source_index']!=0:
        raise ValueError('Predeclared Scott training units only')
    if case['window_indices']!=list(range(4) if cold else range(1,5)):
        raise ValueError('Original full four active windows required')
    if case['warmup_window_indices']!=([] if cold else [0]):
        raise ValueError('Original warmup ownership required')
    if case['score_relative_frames']!=([0,60] if cold else [30,70]):
        raise ValueError('Original complete objective support required')
    if case['entry_history_relative_frames']!=(None if cold else [10,30]):
        raise ValueError('Original separate true history required')
    if (opt.fm_prefix_frames,opt.fm_prefix_unconditional_prob,opt.fm_prefix_context_noise_std)!=(20,.2,.02):
        raise ValueError('Original CFM prefix policy required')
    check()
    entry=execution_state_hash(model,opt.device)
    b0={n:v.detach().clone() for n,v in model.named_buffers()}
    old_batch=opt.batch_size
    handles=[]
    original=None

    class OriginalCFMField(ActualFloat64Field):
        def generate_src_mask(self,*args):
            return self.real.generate_src_mask(*args)
        def forward(self,state,**conditions):
            if state.dtype!=torch.float32 or conditions['timesteps'].dtype!=torch.float32:
                raise ValueError('Original Float32 CFM factories required')
            return super().forward(state,**conditions)

    def unchanged_entry():
        if execution_state_hash(model,opt.device)!=entry:
            raise RuntimeError('Modes/options/RNG not restored')
        if any(not torch.equal(v,b0[n]) for n,v in model.named_buffers()):
            raise RuntimeError('Original B0 not restored before next stage')
        if any(p.grad is not None for _,p in parameters):
            raise RuntimeError('Collector may not write .grad')

    try:
        handles=install_time_linear_bridges(model)
        field=OriginalCFMField(model)
        opt.batch_size=4
        with isolated_model_state(model,seed=case['seed']+1000000,training=True,device=opt.device):
            gradients=None;losses=None
            try:
                losses,cfm_log=cfm_diagnostic_losses(field,sampler,opt,bank,case,epoch=epoch,device=opt.device)
                if len(cfm_log)!=10:
                    raise RuntimeError('Original nine terms and final scalar required')
                gradients=torch.autograd.grad(losses['original_total'],[p for _,p in parameters],allow_unused=True)
                b1={n:v.detach().cpu().clone() for n,v in model.named_buffers()}
                original=[]
                for (_,parameter),g in zip(parameters,gradients):
                    check()
                    if g is None or g.dtype!=torch.float64 or not torch.isfinite(g).all():
                        raise RuntimeError('Complete finite original gradient required')
                    original.append(g.detach().cpu().clone())
            finally:
                del gradients,losses
                gc.collect()
                if torch.cuda.is_initialized():torch.cuda.empty_cache()
        opt.batch_size=1
        unchanged_entry()
        rollout_log=None
        if any(recipe):
            result=None;objectives=None;weighted=None;gradients=None
            try:
                with set_checkpoint_early_stop(False):
                    result=run_stage0_rollout(sampler,ActualFloat64Field(model),case_features(bank,case,opt,opt.device),shape=(1,34,192),branch=case['mode'],mode='checkpoint',seed=case['seed'],device=opt.device,before_forward=check)
                    objectives=actual_full_unit_objectives(result,bank,case)
                if tuple(objectives['losses'])!=tuple(COMPONENTS):
                    raise RuntimeError('All eight original rollout losses in order required')
                weighted=weighted_objective(objectives['losses'],arm)
                rollout_log={n:float(v.detach()) for n,v in objectives['losses'].items()}
                gradients=torch.autograd.grad(weighted,[p for _,p in parameters],allow_unused=True)
                for j,g in enumerate(gradients):
                    check()
                    if g is None or g.dtype!=torch.float64 or not torch.isfinite(g).all():
                        raise RuntimeError('Complete finite rollout gradient required')
                    # Same per-parameter Double addition as E283/E284; no weight tuning.
                    original[j].add_(g.detach().cpu())
                    if not torch.isfinite(original[j]).all():
                        raise RuntimeError('Nonfinite total gradient')
            finally:
                del gradients,weighted,objectives,result
                gc.collect()
                if torch.cuda.is_initialized():torch.cuda.empty_cache()
        unchanged_entry()
        return dict(named_gradients=list(zip([n for n,p in parameters],original)),
                    original_post_forward_buffers=b1,original_loss_terms=cfm_log,
                    rollout_loss_terms=rollout_log,B0_restored=True,
                    parameter_vjps=1 if arm=='original_only' else 2,
                    expected_field_calls=1 if arm=='original_only' else (1601 if cold else 1801),
                    rollout_coefficients=list(recipe),
                    rollout_selected_components=[n for n,w in zip(COMPONENTS,recipe) if w],
                    optimizer_updates=0,quality='NOT_EVALUATED',runtime_admitted=False)
    finally:
        opt.batch_size=old_batch
        for handle in handles:handle.remove()
