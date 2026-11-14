"""One fixed E521 checkpoint pullback. No model, AD or IO on import."""
import hashlib, math, os


def run(*, root, np, torch, model, sampler, features, state, plan, protocol,
        budget, require, source_probe, output, save, digest):
    from torch.nn.utils.stateless import _reparametrize_module
    from torch.utils.checkpoint import set_checkpoint_early_stop
    from torch.overrides import TorchFunctionMode
    from assets.diagnostic_live_rollout64_v1 import ActualFloat64Field, install_time_linear_bridges
    from assets.individual_activity_pullback_bank_e310_v1 import individual_parameter_pullback
    from utils.rollout_stage0 import run_stage0_rollout
    from utils.rollout_stage0_runtime import isolated_model_state
    names = dict(model.named_parameters()); buffers = dict(model.named_buffers())
    require(len(names) == 552 and len(buffers) == 8 and set(state) == set(names) | set(buffers), 'Complete original state')
    require(digest(state) == plan['expected_point_state_hashes']['fixed_E521'], 'Exact current E521 before AD')
    require(all(not m.training for m in model.modules()), 'All source modules in eval mode')
    versions = {n: t._version for n, t in state.items()}
    entry = source_probe(); state_hash = digest(state)
    seeds = __import__('json').loads((root / plan['native4_seed_binding']['path']).read_bytes())
    case_index = plan['case_index']; label = ('Scott', 'Wayne')[case_index]
    seed = dict(seeds['cases'][case_index], fixed_point_state_hash=seeds['fixed_point_state_hash'])
    with np.load(root / seeds['array_binding']['path'], allow_pickle=False) as z:
        q = z[label+'_cotangent'].copy(); independent = z[label+'_independent_cotangent'].copy(); anchor = z[label+'_original_anchor_committed'].copy()
    with np.load(root / plan['case_specs'][case_index]['fixed_primal_reference_binding']['path'], allow_pickle=False) as z:
        reference = {k[len('fixed_candidate_'):]: z[k].copy() for k in z.files}
    require(seed['fixed_point_state_hash'] == state_hash and seed['case_id'] == plan['case']['case_id'], 'Seed current point and own case')
    require(q.shape == independent.shape == (1,60,192) and q.dtype == independent.dtype == np.float64
            and np.isfinite(q).all() and np.any(q) and np.all(np.abs(q-independent) <= 1e-10+1e-8*np.abs(independent)), 'Admitted full detached output seed')
    require(len(reference) == 13 and np.array_equal(anchor, reference['committed']), 'Saved q at current complete reference')
    for name in names:
        require(state[name].dtype == torch.float64 and not state[name].requires_grad and state[name].is_leaf, 'Detached temporary E521 parameter')
        state[name].requires_grad_(True)
    noise = []; bridges = []; calls = dict.fromkeys(('joint','audio','expression','gesture'), 0); observers = []
    def observer(name):
        def hook(module, args):
            budget(); require(not module.training, 'Eval through checkpoint forward and recomputation')
            calls[name] += 1; require(calls[name] <= 1600, 'At most800 checkpoint forward plus800 recomputation; no ordinary rerun')
        return hook
    class ConstantNoise(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            v = func(*args, **(kwargs or {}))
            if func in (torch.randn, torch.randn_like):
                require(not v.requires_grad and v.dtype == torch.float32 and tuple(v.shape) == (1,34,192), 'Original constant float32 noise draws')
                noise.append('image' if func is torch.randn else 'known')
            return v
    def constant_time(name, value): require(not value.requires_grad, 'Constant actual time features')
    for name, module in (('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)):
        observers.append(module.register_forward_pre_hook(observer(name)))
    try:
        bridges = install_time_linear_bridges(model, observe=constant_time)
        with _reparametrize_module(model, state, tie_weights=True, strict=True):
            params = list(model.named_parameters())
            require([n for n,t in params] == list(names) and all(t is state[n] for n,t in params), 'Actual temporary552 leaves installed')
            with isolated_model_state(model, seed=plan['case']['seed'], training=False, device=plan['device']), set_checkpoint_early_stop(False), ConstantNoise():
                result = run_stage0_rollout(sampler, ActualFloat64Field(model), features, shape=(1,34,192),
                    branch='cold_start', mode='checkpoint', seed=plan['case']['seed'], device=plan['device'], before_forward=budget)
                raw = {'committed': result['committed'].detach().cpu().numpy().copy()}
                for i in range(4):
                    raw['window_'+str(i)] = result['outputs'][i].detach().cpu().numpy().copy()
                    raw['prefix_'+str(i)] = result['prefix_history'][i]['gt'].detach().cpu().numpy().copy()
                    raw['mask_'+str(i)] = result['prefix_history'][i]['outpainting_mask'].detach().cpu().numpy().copy()
                require(set(raw) == set(reference) and all(raw[k].shape == reference[k].shape and raw[k].dtype == reference[k].dtype
                        and raw[k].tobytes() == reference[k].tobytes() for k in reference), 'Every13 current E521 array byte/dtype exact')
                require(calls == dict.fromkeys(calls,800) and noise == ['image','known']*4, 'Single original checkpoint forward and eight noise draws')
                flags = [x['gt'].requires_grad for x in result['prefix_history']]
                require(flags == plan['expected_internal_prefix_grad_flags'], 'Generated20-frame known-prefix gradients remain live')
                with (output/'checkpoint_primal_and_seed_v1.npz').open('xb') as f:
                    np.savez(f, **{'primal_'+k:v for k,v in raw.items()}, cotangent=q, independent_cotangent=independent)
                    f.flush(); os.fsync(f.fileno())
                save('checkpoint_capture_v1.json', dict(status='UNADMITTED_EXACT_CURRENT_CHECKPOINT_CAPTURE',all13_actual_E521_arrays_exact=True,
                    prefix_grad_flags=flags,forward_counts=dict(calls),linear_seed_reference=seed['linear_seed_dot_current_output']))
                committed = result['committed']; q_gpu = torch.from_numpy(q).to(committed.device)
                require(not q_gpu.requires_grad, 'No extra output AD or nonlinear metric computation')
                scalar = float((committed*q_gpu).sum().detach())
                require(abs(scalar-seed['linear_seed_dot_current_output']) <= 1e-10+1e-9*abs(seed['linear_seed_dot_current_output']), 'Linear q dot Y, never native4 violation scalar')
                pairs = individual_parameter_pullback(committed, params, q_gpu, retain_graph=False)
                require([n for n,g in pairs] == list(names) and calls == dict.fromkeys(calls,1600), 'One full pullback, exact1600 original fields per network')
                whole = hashlib.sha256(); named = hashlib.sha256(); connected = []; norms = []; offset = 0
                with (output/'native4_parameter_gradients.bin').open('xb', buffering=0) as f:
                    for item, (name,g) in zip(plan['named_layout'],pairs):
                        budget(); require(item['name'] == name and item['offset'] == offset, 'Original full named gradient order')
                        connected.append(g is not None)
                        value = np.zeros(item['shape'],dtype='<f8') if g is None else g.detach().cpu().contiguous().numpy()
                        require(list(value.shape) == item['shape'] and value.dtype == np.float64 and np.isfinite(value).all(), 'Finite full gradient tensor, disconnected explicitly recorded')
                        data = memoryview(value).cast('B'); whole.update(data); named.update(name.encode()+str(tuple(item['shape'])).encode()); named.update(data)
                        while data:
                            budget(); written=f.write(data); require(written and written>0, 'Complete raw map write'); data=data[written:]
                        norms.append(float(np.sum(value*value))); offset += value.size
                    f.flush(); os.fsync(f.fileno())
                require(offset == 156042224 and len(pairs) == 552 and (output/'native4_parameter_gradients.bin').stat().st_size == 1248337792, 'One full552-tensor/156M map')
                gradient = dict(raw_sha256=whole.hexdigest(),named_digest=named.hexdigest(),coordinates=offset,tensors=552,
                    connected_flags=connected,connected_tensors=sum(connected),provisional_squared_norm=math.fsum(norms))
                del pairs,result,committed,q_gpu
    finally:
        for h in bridges+observers: h.remove()
        for name in names: state[name].requires_grad_(False)
        require(source_probe() == entry, 'Original source bytes/B1/RNG/options/object identities/versions restored')
    require({n:t._version for n,t in state.items()} == versions and digest(state) == state_hash
            and all(t.grad is None for t in state.values()), 'Temporary full E521 unchanged, no accumulated gradients')
    require(noise == ['image','known']*4, 'Backward uses original checkpoint RNG without new noise factories')
    return dict(gradient=gradient,actual_counts=calls,prefix_grad_flags=flags,linear_seed_dot_output=scalar,
        temporary_point_hash=state_hash,source_probe_restored=True,temporary_point_unchanged=True,
        all13_actual_E521_arrays_exact=True,new_parameter_VJPs=1,new_output_AD_calls=0,new_unique_parameter_points=0,
        new_parameter_directions=0,optimizer_updates=0,quality='NOT_EVALUATED',parameter_gradient_admitted=False)
