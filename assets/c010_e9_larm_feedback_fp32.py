"""Compare FP32 attention responses to the frozen FP64 operator readout."""
import ast
import json
import math
import os
import time

from assets import c010_e9_larm_feedback_attention as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '1bae11bc947766346efe05d44c1f03eccf84c93dec4ce32726a641d9ff69b2ed'
OUT = ROOT / 'logs/c010_fm_e9_larm_feedback_fp32_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_FEEDBACK_ATTENTION_FP32_RESOLUTION'
LIMIT = 60


def operator(source):
    # Execute a private copy of the bound operator, with only precision and
    # tracing adapted. Keep the original scientific implementation untouched.
    class Precision(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'double':
                return ast.copy_location(ast.Call(func=ast.Attribute(value=node.func.value, attr='to', ctx=ast.Load()),
                                                   args=[ast.Name(id='dtype', ctx=ast.Load())], keywords=[]), node)
            return node

    node, = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'analyze']
    node.args.args.extend([ast.arg(arg='dtype'), ast.arg(arg='trace')])
    node = Precision().visit(node)
    for statement in node.body:
        if isinstance(statement, ast.Assign) and ast.unparse(statement.targets[0]) in ('state', 'cond'):
            statement.value = ast.Call(func=ast.Attribute(value=statement.value, attr='to', ctx=ast.Load()),
                                       args=[ast.Name(id='dtype', ctx=ast.Load())], keywords=[])
    for loop in ast.walk(node):
        if not isinstance(loop, ast.For):
            continue
        for i, statement in enumerate(loop.body):
            if isinstance(statement, ast.Assign) and ast.unparse(statement.targets[0]) == 'delta[cell]':
                loop.body.insert(i+1, ast.parse("trace[(t, cell)] = total.detach().to(torch.float64)").body[0])
                break
    # The FP32 decomposition uses a looser absolute roundoff check. Exclusion
    # and all equality checks remain exact, including the no-edit case.
    for call in ast.walk(node):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == 'allclose':
            for kw in call.keywords:
                if kw.arg == 'atol':
                    kw.value = ast.parse('1e-12 if dtype == torch.float64 else 2e-6', mode='eval').body
    namespace = dict(attention=prior.attention, pair=pair, TIMES=prior.TIMES, math=math)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), '<bound attention operator>', 'exec'), namespace)
    return namespace['analyze']


def compare(run, prefixes, slots, weights, reference, torch):
    rows = {}
    for i, bg in enumerate(prior.attention.BACKGROUNDS):
        trace64, trace32, trace_zero = {}, {}, {}
        control = run(prefixes, slots, {k: v.double() for k, v in weights.items()}, bg, torch, torch.float64, trace64)
        result = run(prefixes, slots, weights, bg, torch, torch.float32, trace32)
        run((prefixes[0], prefixes[0]), slots, weights, bg, torch, torch.float32, trace_zero)
        pair.require(set(trace64) == set(trace32) == set(trace_zero) and len(trace64) == 12
                     and all(not value.count_nonzero().item() for value in trace_zero.values()), 'Exact no-edit floor')
        diagnostics = {}
        for (t, cell), expected in trace64.items():
            observed = trace32[t, cell]
            baseline = reference[str(i)][str(t)]['cells'][f'{cell[0]}{cell[1]}']
            check = control[str(t)]['cells'][f'{cell[0]}{cell[1]}']
            for key in ('commit_energy', 'lookahead_energy'):
                pair.require(math.isclose(check[key], baseline[key], rel_tol=1e-8, abs_tol=1e-15), 'v907 FP64 parity')
            for region, section in (('commit', slice(0,10)), ('lookahead', slice(10,14))):
                a, b = expected[section].flatten(), observed[section].flatten()
                norm_a, norm_b = float(a.norm()), float(b.norm())
                rel = float((b-a).norm())/norm_a if norm_a else None
                cosine = float(a@b)/(norm_a*norm_b) if norm_a and norm_b else None
                diagnostics[f'{t}_{cell[0]}{cell[1]}_{region}'] = dict(expected_norm=norm_a, observed_norm=norm_b,
                    relative_vector_error=rel, cosine=cosine, max_abs_difference=float((b-a).abs().max()))
        nonzero = [x for x in diagnostics.values() if x['expected_norm']]
        rows[str(i)] = dict(fp32=result, diagnostics=diagnostics, max_relative_error=max(x['relative_vector_error'] for x in nonzero),
                            min_direction_cosine=min(x['cosine'] if x['cosine'] is not None else -1 for x in nonzero))
    checks = dict(entry_path_order=all(x['fp32']['1.0']['cells']['01']['commit_energy']>1e-12
        and x['fp32']['1.0']['cells']['10']['commit_energy']==0 and x['fp32']['0.5']['cells']['10']['commit_energy']>1e-12
        and x['fp32']['0.0']['path_cosine']>0 for x in rows.values()),
        all_vector_errors_below_one_percent=all(x['max_relative_error']<.01 for x in rows.values()),
        all_direction_cosines_above_point999=all(x['min_direction_cosine']>.999 for x in rows.values()))
    return dict(rows=rows, checks=checks, hypothesis_supported=all(checks.values()))


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v907')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    previous_claim = med.bound_json(state['claim'])
    pair.require(pair.file_hash(prior.__file__) == previous_claim['implementation_sha256'], 'Bound attention operator source')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=pair.file_hash(__file__), case=pair.CASE, window=2, times=prior.TIMES, backgrounds=prior.attention.BACKGROUNDS,
        hypothesis='FP32 preserves path timing and alignment, and every nonzero commit/lookahead response has relative L2 error below 1% and cosine above 0.999.',
        controls='FP64 v907 parity, FP32 same synthetic conditions cast from FP64, and exact FP32 no-edit replay.',
        costs=['commit and lookahead vector errors, path response and null readback', 'old motion costs retained'],
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, zero contrast, closure or time failure. Preserve STOP.'))
    try:
        for key in (*prior.fixture.prior.INHERITED, 'feedback_attention_first_stop'):
            pair.read_bound(state[key])
        states = {907: state}
        for version in range(906, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        rng = torch.get_rng_state()
        info = pair.admission()
        pair.source_check(info)
        _, _, factual, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                  med.current_run.factorial.OUT, states[837]['generation'], np)
        plan = med.bound_json(states[905]['result'])['design']
        pair.require(plan['draws'] == receipt['draws'][1], 'Bound next-window draw provenance')
        baseline = np.concatenate((own[:30], base[30:]), axis=0)
        native, changed, _ = prior.fixture.prefixes(factual, baseline, med.bound_json(states[845]['partial_target_free'])['stats'], plan, deps)
        hashes = med.bound_json(states[849]['result'])['selected_tensor_sha256']
        ckpt = torch.load(str(pair.read_bound(info['source_inputs']['parent'])), map_location='cpu', mmap=True, weights_only=False)
        pair.require((ckpt['ep'], ckpt['total_it']) == (9, 3010), 'Exact E9 parent')
        weights = {}
        for name, shape in prior.attention.SPECS.items():
            value = ckpt['encoder']['encoder_ges.'+name]
            pair.require(tuple(value.shape) == shape and value.dtype == torch.float32 and pair.array_hash(value) == hashes[name],
                         'Bound v849 tensor '+name)
            weights[name] = value.detach().clone()
        del value, ckpt
        result = compare(operator(open(prior.__file__, encoding='utf8').read()), (native, changed), plan['changed_prefix_indices'],
                         weights, med.bound_json(state['result'])['rows'], torch)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and torch.equal(rng, torch.get_rng_state()) and not torch.cuda.is_initialized(), 'Bounded CPU arithmetic')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_FEEDBACK_ATTENTION_FP32_RESOLUTION', **result,
            seconds=round(elapsed, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
