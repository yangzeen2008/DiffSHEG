"""Same frozen E521 point, existing direction00 only; no work/ML on import.

This is an adapter, not a launcher. A future owned worker supplies the unchanged
E521 state, the fully checked existing tangent, durable unadmitted capture and
original budgets. CPU preparation never invokes this real-rollout entry.
"""
import hashlib
import json
import math
import os

DESIGN_BINDING = {'path': 'logs/e529_common_anchor_direction00_adapter_20261020/two_case_same_E521_direction00_design_v1.json', 'bytes': 6747, 'sha256': '5dbd3d2f0c728b791329424e975cec860069d39467e4cb066585b008f2a8661a'}


def bound_bytes(root, binding, require):
    raw = (root / binding['path']).read_bytes()
    require(len(raw) == binding['bytes'] and hashlib.sha256(raw).hexdigest() == binding['sha256'],
            'Same frozen small input bytes: ' + binding['path'])
    return raw


def design(root, require):
    value = json.loads(bound_bytes(root, DESIGN_BINDING, require))
    require(value['existing_direction_index'] == 0 and value['existing_sign'] == 1
            and value['execution_budget']['single_full_rollout_JVP'] == 1
            and value['execution_budget']['maximum_new_unique_parameter_points'] == 0,
            'Only the accepted same-point direction00 derivative design')
    return value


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


def stream_existing_direction(*, root, np, torch, device, budget, require, common):
    """Read existing direction00 with the original exact Float64 normalization.

    This does not create a new gradient/direction. It loads the same known vector
    into temporary tensors; the CPU preparation does not call this materializer.
    """
    from assets.fixed_parameter_combination_e466_v1 import normalized_chunk
    contract = design(root, require)
    catalog = json.loads(bound_bytes(root, contract['catalog_binding'], require))
    selected = catalog['directions'][0]
    require(selected == contract['existing_direction'] and selected['direction_sign'] == 1,
            'Exact original direction00, normalizer and positive orientation')
    layout = catalog['named_layout']; row = selected['raw_gradient']
    path = root / row['binding']['path']
    require(common.identity(common.plain(path)) == row['identity'], 'Existing raw map identity before open')
    raw_hash = hashlib.sha256(); named = hashlib.sha256(); normalized = hashlib.sha256()
    coordinates = 0; state = {}; norm_parts = []
    with path.open('rb', buffering=0) as f:
        require(common.identity(os.fstat(f.fileno())) == row['identity'], 'Original raw map handle identity')
        for item in layout:
            budget(); name = item['name']
            require(item['offset'] == coordinates and item['count'] == math.prod(item['shape']), 'Original named layout')
            header = name.encode() + str(tuple(item['shape'])).encode()
            named.update(header); normalized.update(header)
            tensor = torch.empty(tuple(item['shape']), dtype=torch.float64, device=device)
            flat = tensor.reshape(-1)
            for start in range(0, item['count'], 262144):
                budget(); count = min(262144, item['count']-start)
                value = np.fromfile(f, dtype='<f8', count=count)
                require(value.size == count and np.isfinite(value).all(), 'Complete existing raw tangent slice')
                raw_hash.update(memoryview(value).cast('B')); named.update(memoryview(value).cast('B'))
                actual = normalized_chunk(np, value, selected['raw_normalizer'], selected['direction_sign'], require)
                normalized.update(memoryview(actual).cast('B')); norm_parts.append(float(np.sum(actual*actual)))
                flat[start:start+count].copy_(torch.from_numpy(actual).to(device))
                coordinates += count
            state[name] = tensor
        require(coordinates == 156042224 and len(state) == 552 and not f.read(1), 'Full existing direction EOF/layout')
        require(common.identity(os.fstat(f.fileno())) == row['identity'], 'Existing opened map remains unchanged')
    require(common.identity(common.plain(path)) == row['identity'] and f.closed, 'Existing map path stable and handle closed')
    require(raw_hash.hexdigest() == row['binding']['sha256']
            and named.hexdigest() == selected['direction_raw_named_digest']
            and normalized.hexdigest() == contract['normalized_direction_named_digest'],
            'Actual full raw, named and normalized bytes equal historical direction00')
    return state, dict(existing_direction_index=0, sign=1, raw_normalization_sign=1, input_binding=row['binding'],
                       raw_sha256=raw_hash.hexdigest(), raw_named_digest=named.hexdigest(),
                       normalized_named_digest=normalized.hexdigest(), normalized_squared_norm=math.fsum(norm_parts),
                       coordinates=coordinates, named_parameters=552, full_SHA_verified=True,
                       original_handle_closed=True, new_gradient_directions=0, exported_maps=0)


def run_same_point_direction(*, root, case_id, model, sampler, features, primal_state, unit_parameter_direction,
                             direction_receipt, device, seed, budget, source_probe, require,
                             construction, on_capture):
    """One real full-history forward AD at the already fixed E521 parameter point.

    Existing E346 adjoint expectations cannot admit this measurement. Current
    native/primitive extraction and independent CPU review remain mandatory.
    """
    contract = design(root, require)
    expected = json.loads(bound_bytes(root, contract['fixed_parameter_construction_binding'], require))
    require(construction == expected,
            'Identical existing E521 temporary parameter construction; no repair/rescale')
    require(direction_receipt['existing_direction_index'] == 0 and direction_receipt['sign'] == 1
            and direction_receipt['raw_normalization_sign'] == 1
            and direction_receipt['input_binding'] == contract['existing_direction']['raw_gradient']['binding']
            and direction_receipt['normalized_named_digest'] == contract['normalized_direction_named_digest']
            and direction_receipt['full_SHA_verified'] and direction_receipt['original_handle_closed'],
            'The same fully verified existing direction00')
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
                new_gradient_directions=0, optimizer_updates=0,
                current_directional_responses_admitted=False, independent_current_CPU_review_required=True)
