"""One two-leaf CPU AD, or a fresh no-Torch readback, at the saved anchor."""
from fractions import Fraction as F
import math, os, sys, time

def validate_design_schema(plan,design,need):
    need(all(k in design for k in ('cases','expected_combined_four_JVP_products_exact','fixed_point_state_hash')), 'Required top-level design fields before any arrays/AD')
    need(len(design['expected_combined_four_JVP_products_exact'])==4 and len(design['cases'])==2,'Exactly four frozen expected combined products')
    need(all(k in plan['numeric_rules'] for k in ('value_abs','value_rel','normal_coordinate_abs','normal_coordinate_rel','primitive_slope_abs','primitive_slope_rel')), 'All original numerical rules')
    for i,case in enumerate(design['cases']):
        need(all(k in case for k in ('case_id','case_index','future_array_bindings','primitive_terms','Float64_case_violation_exact','Float64_case_four_JVP_moments_exact')), 'Every own-case field resolved before AD')
        need(case['case_index']==i and len(case['primitive_terms'])==(2 if i==0 else 3) and len(case['future_array_bindings'])==6 and len(case['Float64_case_four_JVP_moments_exact'])==4,'Own variable-term and four-capture schema')
        for term in case['primitive_terms']:
            need(all(k in term for k in ('key','kind','family','actual_value','reference_cap','actual_signed_Float64_scalar_coefficient','primitive_plus_slopes','current_metric_context')), 'All primitive postcheck fields fixed before AD')
            need(len(term['primitive_plus_slopes'])==4, 'Four original primitive slopes')



def run(p, plan, token, readback=False, preflight_only=False):
    from assets.worker_platform_cache_e390_v1 import install
    install(p.read(plan['platform_binding']['path'])['actual_metadata'], p.c.require)
    sys.path.insert(0, str(p.ROOT/'.venv/Lib/site-packages'))
    import numpy as np, psutil
    from scipy.spatial.transform import Rotation
    from assets.mixed_output_geometry_e565_v1 import analytic_adjoint, torch_scalar
    from assets.common_anchor_direction01_e537_v1 import validate_capture
    need = p.c.require; began = time.monotonic(); process = psutil.Process(); peak = 0
    def budget():
        nonlocal peak
        peak = max(peak, process.memory_info().rss); p.deadline(token, p.OUT/'STOP.json')
        need(time.monotonic()-began < (20 if readback else 120) and peak < 2 << 30, 'CPU120s/20s-readback/2GiB')
        need(not any(n.split('.')[0] in ('models', 'trainers') for n in sys.modules), 'No network model or trainer')
        if readback: need('torch' not in sys.modules, 'Independent readback has no Torch/AD')
    def arrays(binding):
        budget(); p.check(binding)
        with np.load(p.ROOT/binding['path'], allow_pickle=False) as z: return {k: z[k].copy() for k in z.files}
    design = p.read(plan['design_binding']['path']); rules = plan['numeric_rules']; records = []
    validate_design_schema(plan,design,need)
    for case in design['cases']:
        reference = arrays(case['future_array_bindings'][0]); bank = arrays(case['future_array_bindings'][1])
        archived = {k[len('fixed_candidate_'):]: v for k, v in reference.items()}
        need(len(archived) == 13, 'Original13 reference arrays')
        tangents = []
        for binding in case['future_array_bindings'][2:]:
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
        context = {r['metric']: r for r in responses[3]['current_branch_context']['native_guard_rows']}
        packet = dict(primitive_terms=case['primitive_terms'])
        analytic = analytic_adjoint(np, Rotation, y, truth, bank, packet, context, budget, need)
        expected_values = [t['actual_value'] for t in case['primitive_terms']]
        checks = []; term_pairs = []; slopes = []
        for i, (value, term) in enumerate(zip(analytic['primitive_values'], case['primitive_terms'])):
            want = term['actual_value']; limit = rules['value_abs']+rules['value_rel']*abs(want)
            need(abs(float(value)-want) <= limit, 'Every analytic true native value')
            checks.append(dict(term_index=i, expected=want, independent=float(value), numeric_limit=limit))
        for j, (v, response) in enumerate(zip(tangents, responses)):
            native = {r['metric']: r for r in response['native_rows']}; column = []
            for i, term in enumerate(case['primitive_terms']):
                source=native[term['key']] if term['kind']=='native' else next(row for row in response['primitive_rows'] if row['key']==term['key'])
                want=source['plus_derivative'];need(want==term['primitive_plus_slopes'][j] and source['minus_derivative']==-want,'Frozen signed own native/physical source response')
                got = float(analytic['primitive_cotangents'][i].reshape(-1)@v.reshape(-1))
                limit = rules['primitive_slope_abs']+rules['primitive_slope_rel']*abs(want)
                need(abs(got-want) <= limit, 'All20 analytic mixed primitive/JVP pairings')
                term_pairs.append(dict(term_index=i, direction_index=j, expected=want, independent=got, error=abs(got-want), numeric_limit=limit)); column.append(want)
            slopes.append(column)
        need(not analytic['no_rotation_logs'] and analytic['minimum_principal_log_pi_gap']>1e-8,'Both packets retain actual SO3 log branches')
        expected_scalar = float(F(case['Float64_case_violation_exact']))
        scalar_limit = rules['value_abs']+rules['value_rel']*abs(expected_scalar)
        need(abs(analytic['scalar']-expected_scalar) <= scalar_limit, 'Own weighted native scalar')
        records.append(dict(case=case, y=y, truth=truth, bank=bank, context=context, packet=packet,
            analytic=analytic, tangents=tangents, slopes=slopes, value_checks=checks, term_pairs=term_pairs,
            expected_scalar=expected_scalar, scalar_limit=scalar_limit))
    old_arrays=arrays(plan['old_seed_array_binding']);old_scott=old_arrays['Scott_cotangent'];scott=records[0]
    need(old_scott.shape==(1,60,192) and np.array_equal(old_scott[...,141:],np.zeros_like(old_scott[...,141:])),'Actual admitted old Scott seed has zero facial block')
    face_term=next(t for t in scott['case']['primitive_terms'] if t['family']=='native_face_extreme')
    own_scale=float(scott['bank']['face_std'][43]);expected_witness=face_term['actual_signed_Float64_scalar_coefficient']*own_scale
    need(own_scale>0 and expected_witness>0 and float(scott['analytic']['composite_cotangent'][0,9,184])==expected_witness,'Actual own-scale symbolic support witness realized analytically')
    witness=dict(case_id=scott['case']['case_id'],coordinate=1912,frame=9,feature_index=184,raw_channel=43,
        own_face_std=own_scale,expected_Float64_coordinate=expected_witness,old_Scott_facial_block_zero=True,
        named_Wayne_only_seed_blocks_zero_on_Scott_by_definition=True,parameter_information_still_unknown=True)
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
        p.save(p.OUT, 'pre_AD_five_values_and_twenty_pairings_v1.json', dict(status='PASS_MIXED5_NO_AD_NUMERICAL_PREFLIGHT',
            cases=[dict(case_id=r['case']['case_id'], value_checks=r['value_checks'], primitive_JVP_pairs=r['term_pairs']) for r in records],
            original_primal_arrays_byte_exact=104, complete_tangent_arrays_validated=72, CPU_output_AD_calls=0))
        if preflight_only:
            budget();p.save(p.OUT,'numerical_preflight_result_v1.json',dict(status='PASS_MIXED5_REAL_VALUES_AND20_PAIRS_BEFORE_AD',
                support_witness=witness,case_term_counts=[len(r['case']['primitive_terms']) for r in records],
                individual_pair_count=sum(len(r['term_pairs']) for r in records),CPU_output_AD_calls=0,
                CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,new_GPU_calls=0));return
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
        provisional={}
        for label,r,q,values in zip(('Scott','Wayne'),records,actual,actual_values):
            for key,value in dict(cotangent=q,independent_cotangent=r['analytic']['composite_cotangent'],
                independent_primitive_cotangents=r['analytic']['primitive_cotangents'],original_anchor_committed=r['y'],primitive_values=values).items():provisional[label+'_'+key]=value
        capture_path=p.OUT/'two_case_mixed5_output_cotangent_arrays_v1.npz'
        with capture_path.open('xb') as f:np.savez(f,**provisional);f.flush();os.fsync(f.fileno())
        p.save(p.OUT,'unadmitted_output_AD_capture_v1.json',dict(status='UNADMITTED_IMMEDIATE_OUTPUT_AD_CAPTURE',
            array_binding=p.bind(capture_path.relative_to(p.ROOT).as_posix()),CPU_output_AD_calls=1,postchecks_complete=False))

    else:
        worker = p.read(p.NS+'/CPU_worker_result_v1.json'); saved = arrays(worker['array_binding']); actual = []; actual_values = []; actual_scalars = []
        for label, r in zip(('Scott', 'Wayne'), records):
            for name, expected in (('original_anchor_committed', r['y']), ('independent_cotangent', r['analytic']['composite_cotangent']),
                                   ('independent_primitive_cotangents', r['analytic']['primitive_cotangents'])):
                got = saved[label+'_'+name]
                need(got.dtype == expected.dtype and got.shape == expected.shape and got.tobytes() == expected.tobytes(), 'Independent archive anchor / analytic cotangents byte exact')
            actual.append(saved[label+'_cotangent']); actual_values.append(saved[label+'_primitive_values'])
            actual_scalars.append(math.fsum(t['actual_signed_Float64_scalar_coefficient']*(float(v)-t['reference_cap']) for t, v in zip(r['case']['primitive_terms'], actual_values[-1])))
    details = []; case_pairs = []; output_arrays = {}; eps = np.finfo(np.float64).eps; gamma = (11520*eps)/(1-11520*eps)
    for label, r, q, values, scalar in zip(('Scott', 'Wayne'), records, actual, actual_values, actual_scalars):
        budget(); aq = r['analytic']['composite_cotangent']; errors = np.abs(q-aq)
        limits = rules['normal_coordinate_abs']+rules['normal_coordinate_rel']*np.abs(aq)
        need(q.shape == (1, 60, 192) and q.dtype == np.float64 and np.isfinite(q).all() and np.all(errors <= limits), 'All23040 actual coordinates agree with independent transpose')
        mask=np.zeros_like(q,dtype=bool)
        for term in r['case']['primitive_terms']:
            if term['family']=='native_face_extreme':
                for cell in term['active_branch']['active_cells']:mask[0,cell['frame'],141+cell['channel_index']]=True
            elif term['family']=='raw_face':
                line=term['physical_primitive_lineage'];mask[0,line['frame'],141+line['channel_index']]=True
            else:
                context=term['current_metric_context'];frames=range(*context['span']) if term['family']=='amplitude_energy' else sorted({f for stencil in context['stencils'] for f in stencil})
                coordinates=[3*j+k for j in term['group_indices'] for k in range(3)]
                mask[0,np.asarray(list(frames))[:,None],np.asarray(coordinates)[None,:]]=True
        need(np.array_equal(q[~mask],np.zeros_like(q[~mask])),'Exact observed mixed output support outside prescribed primitives is zero')
        if label=='Scott':
            observed=float(q[0,9,184]);limit=rules['normal_coordinate_abs']+rules['normal_coordinate_rel']*abs(expected_witness)
            need(observed>0 and abs(observed-expected_witness)<=limit,'Actual new positive face coordinate outside named old output-seed span')
            witness=dict(witness,actual_coordinate=observed,coordinate_limit=limit,actual_output_support_novelty_passed=True)
        need(abs(scalar-r['expected_scalar']) <= r['scalar_limit'], 'Actual own native scalar after AD/readback')
        weights = [t['actual_signed_Float64_scalar_coefficient'] for t in r['case']['primitive_terms']]; pairs = []
        for j, (v, slopes) in enumerate(zip(r['tangents'], r['slopes'])):
            exact = sum((F(w)*F(s) for w, s in zip(weights, slopes)), F(0)); want = float(exact)
            need(str(exact) == r['case']['Float64_case_four_JVP_moments_exact'][j], 'Frozen exact rounded per-case expected product')
            got_exact = sum((F(float(x))*F(float(y)) for x, y in zip(q.reshape(-1), v.reshape(-1))), F(0))
            independent_exact = sum((F(float(x))*F(float(y)) for x, y in zip(aq.reshape(-1), v.reshape(-1))), F(0))
            inherited = math.fsum(abs(w)*(rules['primitive_slope_abs']+rules['primitive_slope_rel']*abs(s)) for w, s in zip(weights, slopes))
            rounding = gamma*max(float(np.abs(q*v).sum()), float(np.abs(aq*v).sum())); limit = inherited+rounding
            error = max(abs(float(got_exact-exact)), abs(float(independent_exact-exact)))
            need(error <= limit, 'All8 actual and independent own-case composite/JVP products')
            pairs.append(dict(direction_index=j, expected_exact=str(exact), expected_float=want, output_AD_exact_product=str(got_exact),
                independent_exact_product=str(independent_exact), maximum_error=error, inherited_native_budget=inherited,
                accumulation_allowance=rounding, numeric_limit=limit))
        norm = float(np.square(q).sum()); need(math.isfinite(norm) and norm > 0, 'Each finite nonzero output seed; parameter gradient remains unknown')
        details.append(dict(case_id=r['case']['case_id'], coordinate_count=11520, value_checks=r['value_checks'], primitive_JVP_pairs=r['term_pairs'],
            composite_JVP_pairs=pairs, maximum_coordinate_error=float(errors.max()), maximum_coordinate_error_over_limit=float((errors/limits).max()),
            mixed_violation_scalar=scalar, expected_native_violation_exact=r['case']['Float64_case_violation_exact'],
            linear_seed_dot_current_output=float(q.reshape(-1)@r['y'].reshape(-1)), cotangent_squared_norm=norm,
            no_rotation_logs=r['analytic']['no_rotation_logs'], minimum_principal_log_pi_gap=r['analytic']['minimum_principal_log_pi_gap']))
        case_pairs.append(pairs)
        for key, value in dict(cotangent=q, independent_cotangent=aq, independent_primitive_cotangents=r['analytic']['primitive_cotangents'],
                               original_anchor_committed=r['y'], primitive_values=values).items(): output_arrays[label+'_'+key] = value
    combined = []
    for j in range(4):
        expected = sum((F(c[j]['expected_exact']) for c in case_pairs), F(0)); got = sum((F(c[j]['output_AD_exact_product']) for c in case_pairs), F(0))
        other = sum((F(c[j]['independent_exact_product']) for c in case_pairs), F(0)); limit = math.fsum(c[j]['numeric_limit'] for c in case_pairs)
        need(str(expected) == design['expected_combined_four_JVP_products_exact'][j] and max(abs(float(got-expected)), abs(float(other-expected))) <= limit,
             'All4 shared combined products preserve exact Float64 residuals, never zero-fill')
        combined.append(dict(direction_index=j, expected_exact=str(expected), output_AD_exact_product=str(got), independent_exact_product=str(other), numeric_limit=limit))
    if readback:
        for b in plan['input_bindings']: p.check(b)
        budget(); p.save(p.OUT, 'independent_arrays_and_pairs_readback_v1.json', dict(status='PASS_E565_FRESH_NO_TORCH_ARRAY_AND_ANALYTIC_READBACK',
            cases=details, combined_JVP_pairs=combined, actual_output_support_witness=witness, source_array_binding=worker['array_binding'], original_primal_arrays_byte_exact=104,
            complete_tangent_arrays_validated=72, CPU_output_AD_calls=0, Torch_imported=False, CPU_seconds=time.monotonic()-began, CPU_peak_RSS_bytes=peak))
        return
    path = p.OUT/'two_case_mixed5_output_cotangent_arrays_v1.npz'
    need(path.is_file(),'Immediate unadmitted original capture exists before late admission')
    array_binding = p.bind(path.relative_to(p.ROOT).as_posix())
    with np.load(path, allow_pickle=False) as z:
        need(set(z.files) == set(output_arrays) and all(z[k].dtype == v.dtype and z[k].shape == v.shape and z[k].tobytes() == v.tobytes() for k, v in output_arrays.items()), 'All10 exclusive output archive arrays byte exact after write')
    seed = p.save(p.OUT, 'admitted_two_case_mixed5_output_seeds_v1.json', dict(status='ADMITTED_CPU_ONLY_TWO_CASE_MIXED5_OUTPUT_SEEDS',
        array_binding=array_binding, design_binding=plan['design_binding'], fixed_point_state_hash=design['fixed_point_state_hash'],
        cases=details, combined_JVP_pairs=combined, actual_output_support_witness=witness, joint_mixed_violation_scalar=math.fsum(actual_scalars),
        joint_linear_seed_dot_output=math.fsum(r['linear_seed_dot_current_output'] for r in details),
        CPU_output_AD_calls=1, new_parameter_VJPs=0, full_shared_parameter_gradient_unknown=True,
        future_GPU_uses_detached_case_seed_not_mixed_violation_scalar=True, new_parameter_direction_created=False))
    for b in plan['input_bindings']: p.check(b)
    budget(); p.save(p.OUT, 'CPU_worker_result_v1.json', dict(status='COMPLETE_TWO_CASE_MIXED5_OUTPUT_COTANGENTS', seed_binding=seed,
        array_binding=array_binding, CPU_seconds=time.monotonic()-began, CPU_peak_RSS_bytes=peak, CPU_output_AD_calls=1,
        new_parameter_VJPs=0, new_GPU_calls=0, new_parameter_points=0, new_directions=0, optimizer_updates=0))
