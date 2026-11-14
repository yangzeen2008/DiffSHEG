"""Same E521/full-history JVP; new direction requires owned full CPU reference."""
import hashlib,json,math,os
DESIGN_BINDING={'path': 'logs/e568_retained_Scott_pipeline_preparation_20261020/current_gradient_JVP_adapter_contract_v1.json', 'bytes': 70241, 'sha256': 'ad85035f52575393c4ae15f2eaa2d1c40ba0d85336ef6ecdfeabbc3fd9c82dbc'}

def design(root,require):
    value=json.loads(bound_bytes(root,DESIGN_BINDING,require))
    require(value['prospective_sign']==-1 and value['maximum_new_parameter_points']==0,'Only frozen mathematical current negative gradient, no point')
    return value

def stream_current_direction(*,root,np,torch,device,budget,require,common,reference):
    from assets.retained_Scott_reference_e568_v1 import materialize
    contract=design(root,require)
    return materialize(root=root,np=np,torch=torch,device=device,rows=contract['source_gradient_rows'],
        layout=contract['named_layout'],reference=reference,budget=budget,require=require,identity=common.identity,plain=common.plain)

def bound_bytes(root, binding, require):
    raw = (root / binding['path']).read_bytes()
    require(len(raw) == binding['bytes'] and hashlib.sha256(raw).hexdigest() == binding['sha256'],
            'Same frozen small input bytes: ' + binding['path'])
    return raw

def load_reference(*, root, np, require, case_id):
    """Only read the actual saved E521 reference, never an old-anchor substitute."""
    import io
    contract = design(root, require)
    selected = [x for x in contract['case_specs'] if x['case_id'] == case_id]
    require(len(selected) == 1, 'Exactly one fixed case reference')
    raw = bound_bytes(root, selected[0]['fixed_primal_reference_binding'], require)
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        result = {k[len('fixed_candidate_'):]: archive[k].copy() for k in archive.files}
    require(len(result) == 13 and result['committed'].shape == (1, 60, 192),
            'Exactly the13 fixed E521 reference arrays')
    return result

def validate_capture(*, np, primal, tangent, archived, require):
    """All real primals must be E521 bytes, including masks and prefix dtypes."""
    from assets.saved_output_proxy_e433_v1 import validate_capture as original_validation
    raw = {**{'primal_' + k: v for k, v in primal.items()},
           **{'tangent_' + k: v for k, v in tangent.items()}}
    return original_validation(np, raw, archived, require)

def run_same_point_direction(*,root,case_id,model,sampler,features,primal_state,unit_parameter_direction,
        direction_receipt,device,seed,budget,source_probe,require,construction,on_capture,reference):
    contract=design(root,require)
    expected=json.loads(bound_bytes(root,contract['fixed_parameter_construction_binding'],require))
    require(construction==expected,'Identical actual E521 construction, no repair or rescale')
    require(reference['full_raw_SHA_and_named_verified'] and not reference['prefix_only'] and reference['original_handle_closed']
        and reference['source_gradient_bindings']==[r['binding'] for r in contract['reference_gradient_rows']]
        and reference['normalizer']==contract['normalizer'],'Owned full reference for exact frozen source map and normalization')
    require(direction_receipt['direction_sign']==-1 and direction_receipt['full_SHA_verified'] and direction_receipt['original_handle_closed']
        and direction_receipt['source_gradient_bindings']==reference['direction_source_bindings']
        and direction_receipt['rounded_direction_named_digest']==reference['rounded_direction_named_digest'],'Actual rounded device tangent matches full CPU reference')
    contract=dict(contract,normalized_direction_named_digest=reference['rounded_direction_named_digest'])
    import numpy as np
    import torch
    from torch.autograd import forward_ad
    from torch.nn.utils.stateless import _reparametrize_module
    from torch.overrides import TorchFunctionMode
    from assets.diagnostic_live_rollout64_v1 import ActualFloat64Field, OriginalNoise64Flow, install_time_linear_bridges
    from assets.directional_response_forward_ad_e417_v1 import capture_dual_rollout
    from assets.fixed_parameter_combination_e466_v1 import parameter_named_digest
    from assets.probe_development_sampling_source_cost_v7 import nested_tensor_hash
    from utils.rollout_stage0 import run_stage0_rollout
    from utils.rollout_stage0_runtime import isolated_model_state

    budget()
    require(type(sampler) is OriginalNoise64Flow and torch.get_default_dtype() == torch.float32,
            'Original two-float32-draw diagnostic boundary; no sampler or factory substitution')
    parameters = dict(model.named_parameters()); buffers = dict(model.named_buffers())
    require(len(parameters) == 552 and len(buffers) == 8 and set(primal_state) == set(parameters) | set(buffers)
            and set(unit_parameter_direction) == set(parameters), 'Complete original state and one existing552-tensor tangent')
    require(all(not module.training for module in model.modules()), 'Actual source already in fixed eval mode')
    for name in parameters:
        p, t = primal_state[name], unit_parameter_direction[name]
        require(p.dtype == t.dtype == torch.float64 and p.shape == t.shape == parameters[name].shape
                and p.device == t.device == torch.device(device) and not p.requires_grad and not t.requires_grad,
                'Exact detached Double E521 primals and existing tangent; reverse graph disabled')
    catalog = json.loads(bound_bytes(root, contract['catalog_binding'], require))
    old_plan = json.loads(bound_bytes(root, contract['original_execution_plan_binding'], require))
    protocol = json.loads(bound_bytes(root, old_plan['original_runtime_protocol_binding'], require))
    selected = [x for x in contract['case_specs'] if x['case_id'] == case_id]
    require(len(selected) == 1 and seed == selected[0]['seed'], 'Same fixed case and per-window sampling seeds')
    require(nested_tensor_hash({name: primal_state[name] for name in buffers}, torch, check=budget)
            == protocol['B1_hash'], 'All eight original B1 temporary buffer bytes before JVP')
    layout = catalog['named_layout']
    require(parameter_named_digest(state=primal_state, layout=layout, budget=budget)
            == expected['candidate_parameter_named_digest'], 'Actual temporary primal parameter bytes equal E521')
    require(parameter_named_digest(state=unit_parameter_direction, layout=layout, budget=budget)
            == contract['normalized_direction_named_digest'], 'Actual device tangent tensors equal original normalized bytes')
    archived = load_reference(root=root, np=np, require=require, case_id=case_id)
    require(nested_tensor_hash(primal_state, torch, check=budget) == contract['fixed_point_state_hash'], 'Complete same E521 primal state before duals')
    versions = {k: v._version for k, v in primal_state.items()}
    # Snapshot temporary buffers too; restoring the source alone cannot prove this.
    buffer_bytes = {k: primal_state[k].detach().cpu().contiguous().numpy().tobytes() for k in buffers}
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
                on_capture(captured)  # Durable UNADMITTED bytes before expensive postchecks.
                primal = {k: v.numpy() for k, v in captured[0].items()}
                tangent = {k: v.numpy() for k, v in captured[1].items()}
                validate_capture(np=np, primal=primal, tangent=tangent, archived=archived, require=require)
                del result
    finally:
        for handle in handles:
            handle.remove()
        require(source_probe() == entry, 'Original full source state/B1/RNG/options/object identities restored')
    require({k: v._version for k, v in primal_state.items()} == versions,
            'All existing temporary parameter/buffer versions unchanged')
    require(parameter_named_digest(state=primal_state, layout=layout, budget=budget)
            == expected['candidate_parameter_named_digest'], 'Existing temporary E521 parameters unchanged after JVP')
    require(all(primal_state[k].detach().cpu().contiguous().numpy().tobytes() == value for k, value in buffer_bytes.items()),
            'All existing temporary buffers unchanged after JVP')
    require(nested_tensor_hash(primal_state, torch, check=budget) == contract['fixed_point_state_hash'], 'Complete same E521 primal state after duals')
    budget()
    return dict(primal=captured[0], tangent=captured[1], prefix_facts=captured[2],
                all13_actual_E521_arrays_exact=True, source_probe_restored=True,
                forward_network_calls=800, reverse_backward_calls=0, new_unique_parameter_points=0,
                new_gradient_directions=1, optimizer_updates=0,
                current_directional_responses_admitted=False, independent_current_CPU_review_required=True)
