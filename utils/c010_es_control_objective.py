"""New single-use objective readout. No model loading or optimizer writes.

Uses the original pair's snapshot/deadline guard and consumed flag, so calling
this readout also prevents a later legacy full-score readout on the same graph.
"""
import math

RECIPES = {'A_attraction': 'attraction', 'B_full_ES': 'score'}


def selected_head_gradients(pair, recipe):
    # Reject a typo before consuming the graph; never silently choose full ES.
    if type(recipe) is not str or recipe not in RECIPES:
        raise ValueError('Exact A_attraction or B_full_ES recipe required')
    import torch
    from utils.c010_conditional_endpoint_pair import ConditionalEndpointPair, _guard, require
    require(isinstance(pair, ConditionalEndpointPair), 'Original paired graph required')
    require(not pair.consumed, 'Pair gradient readout once only')
    # Once a readout attempt begins, even a failed derivative cannot be retried.
    pair.consumed = True
    _guard(pair.executor, pair.snapshot, pair.deadline, pair.cancelled)
    scalar = getattr(pair.terms, RECIPES[recipe])
    require(torch.is_tensor(scalar) and scalar.shape == () and scalar.requires_grad
            and scalar.dtype == torch.float32 and torch.isfinite(scalar),
            'One finite live FP32 objective required')
    params = tuple(p for p, _, _ in pair.snapshot)
    require(all(p.dtype == torch.float32 for p in params), 'FP32 residual required')
    # Exactly one VJP through the selected scalar, not subtraction of two VJPs.
    with torch.enable_grad():
        gradients = torch.autograd.grad(scalar, params, allow_unused=False)
    require(all(g.shape == p.shape and torch.isfinite(g).all()
                for g, p in zip(gradients, params)), 'Finite complete head derivatives required')
    _guard(pair.executor, pair.snapshot, pair.deadline, pair.cancelled)
    norm = float(torch.sqrt(sum(g.double().square().sum() for g in gradients)))
    require(math.isfinite(norm), 'Finite head gradient norm required')
    return dict(gradients=tuple(g.detach() for g in gradients), gradient_L2=norm,
                recipe=recipe, objective_attribute=RECIPES[recipe],
                counts_live=[dict(r['counts']) for r in pair.rollouts],
                optimizer_updates=0, vjp_calls=1,
                status='SELECTED_OBJECTIVE_DERIVATIVE_NOT_TRAINING_ADMISSION')
