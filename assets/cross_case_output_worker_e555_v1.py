"""One two-leaf CPU AD, or a fresh no-Torch readback, at the saved anchor."""
from fractions import Fraction as F
import math, os, sys, time


def run(p, plan, token, readback=False):
    from assets.worker_platform_cache_e390_v1 import install
    install(p.read(plan['platform_binding']['path'])['actual_metadata'], p.c.require)
    sys.path.insert(0, str(p.ROOT/'.venv/Lib/site-packages'))
    import numpy as np, psutil
    from scipy.spatial.transform import Rotation
    from assets.cross_case_output_geometry_e555_v1 import analytic_adjoint, torch_scalar
    from assets.common_anchor_direction01_e537_v1 import validate_capture
    need = p.c.require; began = time.monotonic(); process = psutil.Process(); peak = 0
    def budget():
        nonlocal peak
        peak = max(peak, process.memory_info().rss); p.deadline(token, p.OUT/'STOP.json')
        need(time.monotonic()-began < 90 and peak < 2 << 30, 'CPU90s/2GiB')
        need(not any(n.split('.')[0] in ('models', 'trainers') for n in sys.modules), 'No network model or trainer')
        if readback: need('torch' not in sys.modules, 'Independent readback has no Torch/AD')
    def arrays(binding):
        budget(); p.check(binding)
        with np.load(p.ROOT/binding['path'], allow_pickle=False) as z: return {k: z[k].copy() for k in z.files}
    design = p.read(plan['design_binding']['path']); rules = design['numeric_rules']; records = []
    for case in design['cases']:
        reference = arrays(case['array_bindings'][0]); bank = arrays(case['array_bindings'][1])
        archived = {k[len('fixed_candidate_'):]: v for k, v in reference.items()}
        need(len(archived) == 13, 'Original13 reference arrays')
        tangents = []
        for binding in case['array_bindings'][2:]:
            raw = arrays(binding)
            primal = {k[7:]: v for k, v in raw.items() if k.startswith('primal_')}
            tangent = {k[8:]: v for k, v in raw.items() if k.startswith('tangent_')}
            validate_capture(np=np, primal=primal, tangent=tangent, archived=archived, require=need)
            need(len(primal) == 13 and len(tangent) == 9, 'Each13 primals and9 tangent/history arrays')
            tangents.append(raw['tangent_committed'])
        y = archived['committed']; truth = bank['gt_normalized'][0, :60][None].astype(np.float64)
        need(y.shape == truth.shape == (1, 60, 192) and y.dtype == np.float64, 'Own current output and scoring target')
        responses = [p.read(b['path']) for b in case['response_bindings']]
        need(all(r['case_id'] == case['case_id'] for r in responses), 'Own case response identity')
        context = {r['metric']: r for r in responses[2]['current_branch_context']['native_guard_rows']}
        packet = dict(primitive_terms=case['primitive_terms'])
        analytic = analytic_adjoint(np, Rotation, y, truth, bank, packet, context, budget, need)
        expected_values = [t['actual_native_value'] for t in case['primitive_terms']]
        checks = []; term_pairs = []; slopes = []
        for i, (value, term) in enumerate(zip(analytic['primitive_values'], case['primitive_terms'])):
            want = term['actual_native_value']; limit = rules['value_abs']+rules['value_rel']*abs(want)
            need(abs(float(value)-want) <= limit, 'Every analytic true native value')
            checks.append(dict(term_index=i, expected=want, independent=float(value), numeric_limit=limit))
        for j, (v, response) in enumerate(zip(tangents, responses)):
            native = {r['metric']: r for r in response['native_rows']}; column = []
            for i, term in enumerate(case['primitive_terms']):
                want = native[term['key']]['plus_derivative']
                got = float(analytic['primitive_cotangents'][i].reshape(-1)@v.reshape(-1))
                limit = rules['primitive_slope_abs']+rules['primitive_slope_rel']*abs(want)
                need(abs(got-want) <= limit, 'All12 analytic native/JVP pairings')
                term_pairs.append(dict(term_index=i, direction_index=j, expected=want, independent=got, error=abs(got-want), numeric_limit=limit)); column.append(want)
            slopes.append(column)
        need(analytic['no_rotation_logs'] == (case['case_index'] == 1), 'Wayne face-only packet / Scott SO3 logs')
        if case['case_index'] == 1: need(analytic['minimum_principal_log_pi_gap'] is None, 'No fabricated rotation branch margin')
        expected_scalar = float(F(case['Float64_case_native_violation_exact']))
        scalar_limit = rules['value_abs']+rules['value_rel']*abs(expected_scalar)
        need(abs(analytic['scalar']-expected_scalar) <= scalar_limit, 'Own weighted native scalar')
        records.append(dict(case=case, y=y, truth=truth, bank=bank, context=context, packet=packet,
            analytic=analytic, tangents=tangents, slopes=slopes, value_checks=checks, term_pairs=term_pairs,
            expected_scalar=expected_scalar, scalar_limit=scalar_limit))
    if not readback:
        import torch
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
        need(not torch.cuda.is_initialized(), 'CPU-only output AD, no initialized CUDA')
        from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
        physical_leaves(p.read(plan['original_runtime_protocol_binding']['path']), budget)
        with torch.no_grad():
            for r in records:
                scalar, values = torch_scalar(torch, torch.from_numpy(r['y']), torch.from_numpy(r['truth']), r['bank'], r['packet'], r['context'], budget)
                for value, check in zip(values, r['value_checks']):
                    need(abs(float(value)-check['expected']) <= check['numeric_limit'], 'Every true native Torch forward value before AD')
                    check['torch'] = float(value)
                need(abs(float(scalar)-r['expected_scalar']) <= r['scalar_limit'], 'Both native case forward scalars before AD')
        p.save(p.OUT, 'pre_AD_four_values_and_twelve_pairings_v1.json', dict(status='PASS_NATIVE4_NO_AD_NUMERICAL_PREFLIGHT',
            cases=[dict(case_id=r['case']['case_id'], value_checks=r['value_checks'], native_JVP_pairs=r['term_pairs']) for r in records],
            original_primal_arrays_byte_exact=78, complete_tangent_arrays_validated=54, CPU_output_AD_calls=0))
        budget(); leaves = [torch.from_numpy(r['y'].copy()).requires_grad_(True) for r in records]
        scalar_terms = []; values_terms = []
        for leaf, r in zip(leaves, records):
            scalar, values = torch_scalar(torch, leaf, torch.from_numpy(r['truth']), r['bank'], r['packet'], r['context'], budget)
            scalar_terms.append(scalar); values_terms.append(values)
        scalar = scalar_terms[0]+scalar_terms[1]
        p.save(p.OUT, 'output_AD_call_consumed_v1.json', dict(maximum_calls=1, actual_call_index=1, input_output_leaves=2, owner_nonce=token['nonce']))
        gradients = torch.autograd.grad(scalar, tuple(leaves), create_graph=False, retain_graph=False, allow_unused=False)
        need(not torch.cuda.is_initialized(), 'No CUDA initialization after CPU AD')
        actual = [q.detach().numpy().copy() for q in gradients]
        actual_values = [values.detach().numpy().copy() for values in values_terms]
        actual_scalars = [float(s.detach()) for s in scalar_terms]
    else:
        worker = p.read(p.NS+'/CPU_worker_result_v1.json'); saved = arrays(worker['array_binding']); actual = []; actual_values = []; actual_scalars = []
        for label, r in zip(('Scott', 'Wayne'), records):
            for name, expected in (('original_anchor_committed', r['y']), ('independent_cotangent', r['analytic']['composite_cotangent']),
                                   ('independent_native_cotangents', r['analytic']['primitive_cotangents'])):
                got = saved[label+'_'+name]
                need(got.dtype == expected.dtype and got.shape == expected.shape and got.tobytes() == expected.tobytes(), 'Independent archive anchor / analytic cotangents byte exact')
            actual.append(saved[label+'_cotangent']); actual_values.append(saved[label+'_native_values'])
            actual_scalars.append(math.fsum(t['actual_signed_Float64_scalar_coefficient']*(float(v)-t['native_cap']) for t, v in zip(r['case']['primitive_terms'], actual_values[-1])))
    details = []; case_pairs = []; output_arrays = {}; eps = np.finfo(np.float64).eps; gamma = (11520*eps)/(1-11520*eps)
    for label, r, q, values, scalar in zip(('Scott', 'Wayne'), records, actual, actual_values, actual_scalars):
        budget(); aq = r['analytic']['composite_cotangent']; errors = np.abs(q-aq)
        limits = rules['normal_coordinate_abs']+rules['normal_coordinate_rel']*np.abs(aq)
        need(q.shape == (1, 60, 192) and q.dtype == np.float64 and np.isfinite(q).all() and np.all(errors <= limits), 'All23040 actual coordinates agree with independent transpose')
        need(np.array_equal(q[..., 141:], np.zeros_like(q[..., 141:])) if label == 'Scott' else np.array_equal(q[..., :141], np.zeros_like(q[..., :141])), 'Actual certificate output support is gesture-only Scott / face-only Wayne')
        need(abs(scalar-r['expected_scalar']) <= r['scalar_limit'], 'Actual own native scalar after AD/readback')
        weights = [t['actual_signed_Float64_scalar_coefficient'] for t in r['case']['primitive_terms']]; pairs = []
        for j, (v, slopes) in enumerate(zip(r['tangents'], r['slopes'])):
            exact = sum((F(w)*F(s) for w, s in zip(weights, slopes)), F(0)); want = float(exact)
            need(str(exact) == r['case']['Float64_weight_native_plus_moments_exact'][j], 'Frozen exact rounded per-case expected product')
            got_exact = sum((F(float(x))*F(float(y)) for x, y in zip(q.reshape(-1), v.reshape(-1))), F(0))
            independent_exact = sum((F(float(x))*F(float(y)) for x, y in zip(aq.reshape(-1), v.reshape(-1))), F(0))
            inherited = math.fsum(abs(w)*(rules['primitive_slope_abs']+rules['primitive_slope_rel']*abs(s)) for w, s in zip(weights, slopes))
            rounding = gamma*max(float(np.abs(q*v).sum()), float(np.abs(aq*v).sum())); limit = inherited+rounding
            error = max(abs(float(got_exact-exact)), abs(float(independent_exact-exact)))
            need(error <= limit, 'All6 actual and independent own-case composite/JVP products')
            pairs.append(dict(direction_index=j, expected_exact=str(exact), expected_float=want, output_AD_exact_product=str(got_exact),
                independent_exact_product=str(independent_exact), maximum_error=error, inherited_native_budget=inherited,
                accumulation_allowance=rounding, numeric_limit=limit))
        norm = float(np.square(q).sum()); need(math.isfinite(norm) and norm > 0, 'Each finite nonzero output seed; parameter gradient remains unknown')
        details.append(dict(case_id=r['case']['case_id'], coordinate_count=11520, value_checks=r['value_checks'], native_JVP_pairs=r['term_pairs'],
            composite_JVP_pairs=pairs, maximum_coordinate_error=float(errors.max()), maximum_coordinate_error_over_limit=float((errors/limits).max()),
            native_violation_scalar=scalar, expected_native_violation_exact=r['case']['Float64_case_native_violation_exact'],
            linear_seed_dot_current_output=float(q.reshape(-1)@r['y'].reshape(-1)), cotangent_squared_norm=norm,
            no_rotation_logs=r['analytic']['no_rotation_logs'], minimum_principal_log_pi_gap=r['analytic']['minimum_principal_log_pi_gap']))
        case_pairs.append(pairs)
        for key, value in dict(cotangent=q, independent_cotangent=aq, independent_native_cotangents=r['analytic']['primitive_cotangents'],
                               original_anchor_committed=r['y'], native_values=values).items(): output_arrays[label+'_'+key] = value
    combined = []
    for j in range(3):
        expected = sum((F(c[j]['expected_exact']) for c in case_pairs), F(0)); got = sum((F(c[j]['output_AD_exact_product']) for c in case_pairs), F(0))
        other = sum((F(c[j]['independent_exact_product']) for c in case_pairs), F(0)); limit = math.fsum(c[j]['numeric_limit'] for c in case_pairs)
        need(str(expected) == design['expected_combined_JVP_products_exact'][j] and max(abs(float(got-expected)), abs(float(other-expected))) <= limit,
             'All3 shared combined products preserve exact Float64 residuals, never zero-fill')
        combined.append(dict(direction_index=j, expected_exact=str(expected), output_AD_exact_product=str(got), independent_exact_product=str(other), numeric_limit=limit))
    if readback:
        for b in plan['input_bindings']: p.check(b)
        budget(); p.save(p.OUT, 'independent_arrays_and_pairs_readback_v1.json', dict(status='PASS_E555_FRESH_NO_TORCH_ARRAY_AND_ANALYTIC_READBACK',
            cases=details, combined_JVP_pairs=combined, source_array_binding=worker['array_binding'], original_primal_arrays_byte_exact=78,
            complete_tangent_arrays_validated=54, CPU_output_AD_calls=0, Torch_imported=False, CPU_seconds=time.monotonic()-began, CPU_peak_RSS_bytes=peak))
        return
    path = p.OUT/'two_case_native4_output_cotangent_arrays_v1.npz'
    with path.open('xb') as f:
        np.savez(f, **output_arrays); f.flush(); os.fsync(f.fileno())
    array_binding = p.bind(path.relative_to(p.ROOT).as_posix())
    with np.load(path, allow_pickle=False) as z:
        need(set(z.files) == set(output_arrays) and all(z[k].dtype == v.dtype and z[k].shape == v.shape and z[k].tobytes() == v.tobytes() for k, v in output_arrays.items()), 'All10 exclusive output archive arrays byte exact after write')
    seed = p.save(p.OUT, 'admitted_two_case_native4_output_seeds_v1.json', dict(status='ADMITTED_CPU_ONLY_TWO_CASE_NATIVE4_OUTPUT_SEEDS',
        array_binding=array_binding, design_binding=plan['design_binding'], fixed_point_state_hash=design['fixed_point_state_hash'],
        cases=details, combined_JVP_pairs=combined, joint_native_violation_scalar=math.fsum(actual_scalars),
        joint_linear_seed_dot_output=math.fsum(r['linear_seed_dot_current_output'] for r in details),
        CPU_output_AD_calls=1, new_parameter_VJPs=0, full_shared_parameter_gradient_unknown=True,
        future_GPU_uses_detached_case_seed_not_native_violation_scalar=True, new_parameter_direction_created=False))
    for b in plan['input_bindings']: p.check(b)
    budget(); p.save(p.OUT, 'CPU_worker_result_v1.json', dict(status='COMPLETE_TWO_CASE_NATIVE4_OUTPUT_COTANGENTS', seed_binding=seed,
        array_binding=array_binding, CPU_seconds=time.monotonic()-began, CPU_peak_RSS_bytes=peak, CPU_output_AD_calls=1,
        new_parameter_VJPs=0, new_GPU_calls=0, new_parameter_points=0, new_directions=0, optimizer_updates=0))
