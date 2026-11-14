"""Unexecuted checkpoint-free real-rollout adapter; no CLI or authorization issuer.

The separately authorized E380 owned worker must load/freeze real E9/E346/B1,
stream one unit parameter direction, enforce the shared clock/GPU caps, prove
all13 primal arrays and all28 existing adjoints, and durably save raw captures.
This module performs no work on import. Source audit is not operator coverage.
"""


def capture_dual_rollout(result, torch, forward_ad, require):
    """Unpack every live tensor before detach; only constant initial history is zero."""
    require(len(result['outputs']) == len(result['prefix_history']) == 4,
            'One complete cold-start four-window trajectory')
    primal, tangent, prefix_facts = {}, {}, []

    def take(value, name, *, constant_initial_prefix=False):
        p, t = forward_ad.unpack_dual(value)
        expected_dtype = torch.float32 if constant_initial_prefix else torch.float64
        require(p.dtype == expected_dtype and torch.isfinite(p).all().item(),
                'Preserve original float32 initial empty prefix; computed trajectories are Double')
        if t is None:
            require(constant_initial_prefix, 'Computed rollout tangent missing; never fill an unknown derivative with zero')
            t = torch.zeros_like(p)
        require(t.dtype == expected_dtype and t.shape == p.shape and torch.isfinite(t).all().item(), 'Complete finite tangent with original primal dtype')
        # Detach is allowed only after unpacking both members of the dual.
        primal[name] = p.detach().cpu().clone()
        tangent[name] = t.detach().cpu().clone()
        return t

    take(result['committed'], 'committed')
    for i, value in enumerate(result['outputs']):
        take(value, 'window_' + str(i))
    for i, prefix in enumerate(result['prefix_history']):
        mask_primal, mask_tangent = forward_ad.unpack_dual(prefix['outpainting_mask'])
        require(mask_primal.dtype == torch.bool and mask_tangent is None, 'Fixed masks cannot carry a parameter tangent')
        history_tangent = take(prefix['gt'], 'prefix_' + str(i), constant_initial_prefix=i == 0)
        if i == 0:
            require(not mask_primal.any().item() and not primal['prefix_0'].any().item()
                    and not history_tangent.any().item(), 'Only the initial empty prefix has a known zero tangent')
        else:
            # Original source takes 20 committed history frames ending before4 lookahead.
            require(torch.equal(tangent['prefix_' + str(i)][:, :20], tangent['window_' + str(i-1)][:, 10:30]),
                    'Generated-history tangent survives the exact20-frame CopySlices boundary')
        current_tangent = tangent['window_' + str(i)]
        require(torch.equal(current_tangent[mask_primal.cpu()], tangent['prefix_' + str(i)][mask_primal.cpu()]),
                'Known output tangent equals the generated-history tangent exactly')
        primal['mask_' + str(i)] = mask_primal.detach().cpu().clone()
        prefix_facts.append(dict(window=i, initial_constant=i == 0, generated_history_tangent_required=i > 0,
                                 known_primal_mask_has_no_tangent=True, known_tangent_identity_checked=True))
    require(len(primal) == 13 and len(tangent) == 9 and primal['committed'].shape == (1, 60, 192),
            'All13 original primal arrays plus nine floating tangent arrays')
    return primal, tangent, prefix_facts


def run_one_direction(*, model, sampler, features, primal_state, unit_parameter_direction,
                      device, seed, budget, source_probe, require, authorized_case, on_capture):
    """Future owned real-model entry; not invoked by the CPU audit.

    source_probe must include original full state/B1/RNG/options/object identities;
    all hashing/serialization and archived-point comparisons belong outside the
    live dual computation. Caller must save returned arrays before expensive
    subsequent review, marking them unadmitted until all checks pass.
    """
    require(authorized_case.get('explicit_human_case_authorized') is True
        and authorized_case.get('scope') == 'ONE_E346_EXISTING_DIRECTION_REAL_FORWARD_AD_SMOKE'
        and authorized_case.get('parameter_directions_authorized') == 1,
        'A new separately accepted actual-case scope and original owned budget are required')
    import torch
    from torch.autograd import forward_ad
    from torch.nn.utils.stateless import _reparametrize_module
    from torch.overrides import TorchFunctionMode
    from assets.diagnostic_live_rollout64_v1 import ActualFloat64Field, OriginalNoise64Flow, install_time_linear_bridges
    from utils.rollout_stage0 import run_stage0_rollout
    from utils.rollout_stage0_runtime import isolated_model_state

    budget()
    require(type(sampler) is OriginalNoise64Flow and torch.get_default_dtype() == torch.float32,
            'Original two-float32-draw diagnostic boundary; no sampler or factory substitution')
    parameters = dict(model.named_parameters()); buffers = dict(model.named_buffers())
    require(len(parameters) == 552 and len(buffers) == 8 and set(primal_state) == set(parameters) | set(buffers)
        and set(unit_parameter_direction) == set(parameters), 'Complete original named state and one552-tensor parameter direction')
    require(all(not module.training for module in model.modules()), 'Actual source already in fixed eval mode')
    for name in parameters:
        p, t = primal_state[name], unit_parameter_direction[name]
        require(p.dtype == t.dtype == torch.float64 and p.shape == t.shape == parameters[name].shape
            and p.device == t.device == torch.device(device) and not p.requires_grad and not t.requires_grad,
            'Exact detached Double E346 primals and unit direction; reverse graph disabled')
    entry = source_probe(); handles = []; captured = None
    noise_draws = []
    class ConstantNoiseGuard(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            value = func(*args, **({} if kwargs is None else kwargs))
            if func in (torch.randn, torch.randn_like):
                p, t = forward_ad.unpack_dual(value)
                require(t is None and p.dtype == torch.float32 and tuple(p.shape) == (1, 34, 192),
                        'Original raw float32 noise factories have no parameter tangent')
                noise_draws.append('image' if func is torch.randn else 'known')
            return value
    try:
        def constant_time_features(name, value):
            require(forward_ad.unpack_dual(value).tangent is None,
                    'Original sinusoidal time features have no parameter tangent')
        handles = install_time_linear_bridges(model, observe=constant_time_features)
        with torch.no_grad(), forward_ad.dual_level(), ConstantNoiseGuard():
            state = {name: primal_state[name] for name in buffers}
            state.update({name: forward_ad.make_dual(primal_state[name], unit_parameter_direction[name]) for name in parameters})
            with _reparametrize_module(model, state, tie_weights=True, strict=True):
                with isolated_model_state(model, seed=seed, training=False, device=device):
                    result = run_stage0_rollout(sampler, ActualFloat64Field(model), features, shape=(1, 34, 192),
                        branch='cold_start', mode='normal', seed=seed, device=device, before_forward=budget)
                require(result['counts']['forward_network_calls'] == 800, 'Exactly four full RK4/50 windows, no checkpoint replay')
                require(noise_draws == ['image', 'known'] * 4, 'All eight original raw noise draws remain constant and ordered')
                captured = capture_dual_rollout(result, torch, forward_ad, require)
                on_capture(captured)  # Durable UNADMITTED bytes before full post-run hashes.
                # These are extracted ordinary tensors, never live duals.
                del result
    finally:
        for handle in handles:
            handle.remove()
        require(source_probe() == entry, 'Original full source state/B1/RNG/options/object identities restored')
    budget()
    return dict(primal=captured[0], tangent=captured[1], prefix_facts=captured[2],
        forward_network_calls=800, reverse_backward_calls=0, optimizer_updates=0,
        compatibility_proven_only_if_executed_and_independently_reviewed=True)
