"""Two existing full-ES pair gradients at one unchanged E64; no optimizer."""
import argparse
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import (bounded_json, file_binding, require, make_token, python_command,
    WindowsJob, Identity, await_release, supervise_stage, watchdog, output_sizes)
from utils.c010_pinned_output_scan_v2 import FastLiveResourceGuard
DESIGN = ROOT/'logs/c010_E64_fixed_noise_gradient_comparison_design_20261027'
ORIGIN = ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z'
OUT = ROOT/'logs/c010_E64_fixed_noise_gradients_CPU_v2_20261027'
DEFAULT = OUT/'disabled_protocol_v1.json'
FLAGS = ('execution_enabled', 'execution_ready')
LIMITS = dict(owner_seconds=1200, worker_seconds=1080, watchdog_seconds=1140, CPU_scoring_seconds=120,
    worker_RSS_bytes=8 << 30, GPU_allocated_bytes=6 << 30, GPU_reserved_bytes=8 << 30,
    minimum_available_host_bytes=12 << 30, minimum_free_GPU_bytes=9 << 30,
    minimum_free_output_disk_bytes=1 << 30, output_bytes=64 << 20, log_bytes=8 << 20)


def read(path):
    return json.loads(Path(path).read_text('utf8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def build(path=DEFAULT):
    design = read(DESIGN/'disabled_comparison_design_v1.json')
    premise = read(DESIGN/'result_v1.json')
    require(premise['accepted_update_receipts'] == premise['distinct_actual_pair_seed_ids'] == 64, 'Actual accepted64 metadata premise')
    old = read(ORIGIN/'enabled_protocol_v1.json')
    paths = [Path(__file__), DESIGN/'disabled_comparison_design_v1.json', DESIGN/'result_v1.json',
             ORIGIN/'enabled_protocol_v1.json', ORIGIN/'actual_run/generation_result_v1.json',
             ROOT/'utils/c010_conditional_endpoint_pair.py', ROOT/'utils/c010_es_control_objective.py',
             ROOT/'utils/c010_es_bound_inputs.py', ROOT/'utils/c010_arm_dual_executor.py',
             ROOT/'assets/run_c010_E32_quality_v2.py']
    bindings = old['input_bindings']+[file_binding(p) for p in paths]+[design['parameter_metadata_copied_not_checkpoint_read']['binding']]
    bindings += [row['original_receipt_binding'] for row in design['draws']]
    return dict(schema='c010_E64_fixed_noise_raw_gradients_v1', protocol_file=str(Path(path).resolve()),
        execution_enabled=False, execution_ready=False, training_authorized=False,
        parent=old['parent'], source_bindings=old['parent_loader_source_bindings'], data=old['data'],
        endpoint=design['parameter_metadata_copied_not_checkpoint_read'], fixed_source_index=0,
        draws=design['draws'], field_cap=9600, AD_cap=2, updates=0, optimizer_instances=0,
        train_label_payload_reads=2, development_label_payload_reads=0, limits=LIMITS,
        input_bindings=list({b['path']: b for b in bindings}.values()),
        automatic_retry=False, automatic_extension=False, queued_actions=[])


def load(path=DEFAULT):
    p, expected = read(path), build(path)
    require(set(p) == set(expected) and all(p[k] == value for k, value in expected.items() if k not in FLAGS), 'Only explicit zero-update execution flags differ')
    require(all(type(p[k]) is bool for k in FLAGS), 'Typed flags')
    return p


def sources(p):
    require(p == load(p['protocol_file']), 'Exact two-fixed-noise gradient plan')
    for b in p['input_bindings']:
        require(file_binding(b['path']) == b, 'Bound source/input unchanged')


def admit(p, scope):
    require(all(p[k] is True for k in FLAGS), 'Disabled before release/model')
    require(file_binding(scope['path']) == scope and scope['bytes'] < 65536, 'Own bounded scope')
    s = read(scope['path'])
    require(s['schema'] == 'c010_E64_two_fixed_noise_gradients_start_v1' and s['source'] == 'direct_user_message'
            and s['user_instruction'] and s['intent'] == 'one_E64_same_state_two_existing_noise_pair_gradients'
            and s['protocol_sha256'] == digest(p) and s['limits'] == LIMITS
            and s['fields'] == 9600 and s['AD'] == 2 and s['updates'] == s['optimizer_instances'] == 0
            and s['train_labels'] == 2 and s['development_labels'] == 0
            and s['allow_retry'] is s['allow_extension'] is False, 'One named zero-update derivative observation only')


def journal_accounting(path):
    return dict(status='NO_COMPLETED_DERIVATIVES_INFERRED_FROM_MISSING_WORKER_RETURN', automatic_retry=False)


C = SimpleNamespace(digest=digest, read=read, journal_accounting=journal_accounting)
_owner = next(n for n in ast.parse((ROOT/'assets/run_c010_E32_quality_v2.py').read_text('utf8')).body
              if isinstance(n, ast.FunctionDef) and n.name == 'owned')
exec(compile(ast.fix_missing_locations(ast.Module(body=[_owner], type_ignores=[])), '<unchanged_owned_zero_update_lifecycle>', 'exec'), globals())


def worker(p, token, root, check):
    import io
    import numpy as np
    import torch
    from utils.c010_es_bound_inputs import load_original_parents, BoundInputs, checked_bytes
    from utils.c010_conditional_endpoint_pair import generate_conditional_endpoint_pair
    from utils.c010_es_control_objective import selected_head_gradients
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= LIMITS['minimum_free_GPU_bytes'], 'GPU floor')
    torch.cuda.reset_peak_memory_stats()
    fields = [0]; AD = 0; label_reads = 0; e = None; inputs = None; hooks = []; failure = None; saved = []
    unchanged = False; rng_unchanged = False
    with (root/'progress_v1.jsonl').open('x', encoding='utf8', buffering=1) as log:
        def event(row):
            log.write(json.dumps(row, allow_nan=False)+'\n')
        def field(*args):
            check(); require(fields[0] < 9600, 'Exact aggregate field cap before call')
            fields[0] += 1
        try:
            e = load_original_parents(dict(common=dict(parent=p['parent']), source_bindings=p['source_bindings']), check_budget=check)
            raw = checked_bytes(p['endpoint']['binding'], cap=2 << 20, check_budget=check)
            bundle = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
            require(bundle['step'] == 64 and _tree_hash(bundle['head']) == p['endpoint']['head_sha256'], 'Exact unchanged E64 head')
            e.residual.load_state_dict(bundle['head'], strict=True); del bundle, raw
            require(all(q.requires_grad and q.grad is None for q in e.residual.parameters()), 'Live head for read-only VJPs')
            params_before = _tree_hash(e.residual.state_dict())
            inputs = BoundInputs(p, check_budget=check, read_receipt=lambda row: None)
            source = p['data']['train'][0]
            features, identity = inputs.conditions(source, device=e.device)
            source_identity = {k: identity[k] for k in ('clip', 'source_speaker_id', 'window_indices')}
            cpu_rng = torch.get_rng_state().clone(); gpu_rng = torch.cuda.get_rng_state().clone()
            hooks = [m.register_forward_pre_hook(field) for m in (e.reference, e.candidate)]
            for index, draw in enumerate(p['draws']):
                begin_fields = fields[0]; loaded = [False]
                event(dict(event='pair_begin', index=index, pair_seed=draw['pair_seed'], fields=fields[0], AD=AD))
                def labels():
                    require(not loaded[0] and fields[0]-begin_fields == 3200, 'Training label once after complete pair')
                    loaded[0] = True
                    return inputs._label(source, identity)
                pair = generate_conditional_endpoint_pair(e, features, source_identity=source_identity,
                    pair_seed=draw['pair_seed'], load_labels=labels,
                    deadline_monotonic=token['worker_deadline'], cancelled=lambda: (root/'STOP').exists())
                values = {key: float(getattr(pair.terms, attr).detach()) for key, attr in
                          [('attraction', 'attraction'), ('repulsion', 'repulsion'), ('full_ES', 'score')]}
                require(fields[0]-begin_fields == 3200 and loaded[0], 'Two full forward rollouts before derivative')
                if index == 0:
                    require(values == draw['existing_scalar_values'], 'Exact original E64 monitor replay, not a new parameter point')
                require(AD < 2, 'Two derivatives only'); AD += 1
                gradient = selected_head_gradients(pair, 'B_full_ES')
                require(fields[0]-begin_fields == 4800 and gradient['vjp_calls'] == 1, 'One full-pair VJP and exact recomputation')
                arrays = {name: g.detach().cpu().numpy().copy() for name, g in zip(
                    ('layers.0.weight', 'layers.0.bias', 'layers.2.weight', 'layers.2.bias'), gradient['gradients'])}
                path = root/('raw_gradient_'+str(index)+'.npz')
                with path.open('xb') as stream:
                    np.savez_compressed(stream, **arrays)
                saved.append(dict(index=index, pair_seed=draw['pair_seed'], objective_values=values,
                    raw_gradient_L2=gradient['gradient_L2'], fields=fields[0]-begin_fields,
                    gradient_binding=file_binding(path), pair_receipt=pair.receipt))
                event(dict(event='pair_gradient_return', index=index, fields=fields[0], AD=AD, raw_gradient_L2=gradient['gradient_L2']))
                del pair, gradient, arrays
                require(_tree_hash(e.residual.state_dict()) == params_before
                    and all(q.grad is None for m in (e.reference, e.candidate, e.residual) for q in m.parameters()), 'Unchanged head and no .grad writes')
            label_reads = inputs.payload_reads
            rng_unchanged = torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(gpu_rng, torch.cuda.get_rng_state())
            unchanged = _tree_hash(e.residual.state_dict()) == params_before == p['endpoint']['head_sha256']
            unchanged = unchanged and model_hash(e.reference) == model_hash(e.candidate) == p['parent']['expected_model_state_sha256_from_archive']
            require(unchanged and rng_unchanged and (fields[0], AD, label_reads) == (9600, 2, 2), 'Exact immutable two-gradient observation')
            check()
        except BaseException as exc:
            failure = dict(type=type(exc).__name__, message=str(exc)); raise
        finally:
            label_reads = 0 if inputs is None else inputs.payload_reads
            for hook in hooks: hook.remove()
            bounded_json(root/'generation_result_v1.json', dict(status='TWO_FIXED_NOISE_GRADIENTS_COMPLETE_NOT_LEARNING' if failure is None else 'FIXED_NOISE_GRADIENT_OBSERVATION_STOP',
                protocol_sha256=digest(p), attempt_nonce=token['nonce'], failure=failure,
                fields=fields[0], AD_attempts=AD, completed_gradients=len(saved), saved=saved,
                updates=0, optimizer_instances=0, label_payload_reads=label_reads,
                development_label_payload_reads=0, states_unchanged=unchanged, global_rng_unchanged=rng_unchanged,
                peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(), peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
                automatic_retry=False, queued_actions=[]))


def score(p, root, check):
    import numpy as np
    g = read(root/'generation_result_v1.json')
    require(g['failure'] is None and (g['fields'], g['completed_gradients'], g['label_payload_reads']) == (9600, 2, 2)
            and g['states_unchanged'] and g['global_rng_unchanged'], 'Complete unchanged worker before CPU gradient readback')
    vectors = []
    for row in g['saved']:
        require(file_binding(row['gradient_binding']['path']) == row['gradient_binding'], 'Raw gradients binding')
        with np.load(row['gradient_binding']['path'], allow_pickle=False) as z:
            blocks = [z[name].astype(np.float64).ravel() for name in ('layers.0.weight', 'layers.0.bias', 'layers.2.weight', 'layers.2.bias')]
        vector = np.concatenate(blocks); require(vector.size == 34392 and np.isfinite(vector).all(), 'All original head coordinates')
        norm = float(np.linalg.norm(vector)); require(abs(norm-row['raw_gradient_L2']) < 1e-10+1e-10*norm, 'Original raw gradient norm')
        vectors.append(vector); check()
    a, b = vectors; average = (a+b)/2
    norm_a, norm_b, norm_m = (float(np.linalg.norm(x)) for x in (a, b, average))
    require(min(norm_a, norm_b, norm_m) > 0, 'Nonzero raw gradients and mean')
    def clip(x): return x*min(1., .5/(float(np.linalg.norm(x))+1e-6))
    mean_then_clip = clip(average); clip_then_mean = (clip(a)+clip(b))/2
    comparison = dict(status='RAW_NOISE_PAIR_GRADIENT_ESTIMATES_COMPARED_NOT_UPDATE_OR_QUALITY',
        raw_norms=[norm_a, norm_b], mean_raw_norm=norm_m, cosine=float(np.dot(a, b))/(norm_a*norm_b),
        norm_ratio=norm_a/norm_b, mean_cancellation_ratio=2*norm_m/(norm_a+norm_b),
        average_then_clip_norm=float(np.linalg.norm(mean_then_clip)), separately_clip_then_average_norm=float(np.linalg.norm(clip_then_mean)),
        clip_order_difference_norm=float(np.linalg.norm(mean_then_clip-clip_then_mean)),
        mean_never_written_to_parameters=True, objective_unchanged=True, current_state_unchanged=True,
        actual_fields=9600, actual_parameter_VJPs=2, updates=0, optimizer_instances=0,
        development_labels=0, two_estimates_not_population_variance=True, no_quality_admission=True,
        original_quality_STOP_unchanged=True, queued_actions=[])
    # Separate scalar arithmetic, independent of NumPy reduction order.
    fsum_dot = math.fsum(float(x)*float(y) for x, y in zip(a, b))
    fsum_norms = [math.sqrt(math.fsum(float(v)*float(v) for v in x)) for x in (a, b, average)]
    require(all(abs(x-y) < 1e-10+1e-10*abs(y) for x, y in zip(fsum_norms, [norm_a, norm_b, norm_m]))
            and abs(fsum_dot/(fsum_norms[0]*fsum_norms[1])-comparison['cosine']) < 1e-10, 'Independent fsum raw comparison')
    bounded_json(root/'gradient_comparison_v1.json', comparison)
    bounded_json(root/'CPU_analysis_receipt_v1.json', dict(status=comparison['status'],
        protocol_sha256=digest(p), attempt_nonce=g['attempt_nonce'], analysis_binding=file_binding(root/'gradient_comparison_v1.json'),
        no_optimizer_or_model_import=True, independent_fsum_norms_and_dot_pass=True))


def stage(p, path, sha, kind):
    token = await_release(path, sha, kind); admit(p, token['launch_scope']); sources(p)
    require(token['protocol_sha256'] == digest(p) and token['limits'] == p['limits'], 'Exact owned token')
    root = Path(token['output_dir']); job = WindowsJob(token['job_name'], open_existing=True)
    guard = FastLiveResourceGuard(token, job); last = [-math.inf]; started = time.monotonic()
    def check():
        now = time.monotonic(); require(now < token['worker_deadline'] and not (root/'STOP').exists(), 'Shared absolute bound/STOP')
        if kind == 'scorer': require(now-started < LIMITS['CPU_scoring_seconds'], 'CPU120s')
        if now-last[0] >= .25: guard.sample(); last[0] = now
        torch = sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            require(torch.cuda.max_memory_allocated() <= LIMITS['GPU_allocated_bytes'] and torch.cuda.max_memory_reserved() <= LIMITS['GPU_reserved_bytes'], 'GPU bounds')
    try:
        if kind == 'worker': worker(p, token, root, check)
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
            child = read(root/'worker_owner_receipt_v1.json')
            require(child['return_code'] == 0 and not Identity(**child['child']).alive(), 'Worker normally exited before CPU math')
            score(p, root, check); sources(p)
    finally: job.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for n in ('prepare', 'run', 'worker', 'scorer', 'watchdog'): mode.add_argument('--'+n, action='store_true')
    for n in ('protocol', 'out', 'scope', 'token'): parser.add_argument('--'+n, type=Path)
    parser.add_argument('--token-sha'); a = parser.parse_args()
    if a.prepare:
        require(not OUT.exists(), 'Exclusive new implementation')
        OUT.mkdir(exist_ok=False); bounded_json(DEFAULT, build()); sources(load())
        bounded_json(OUT/'implementation_binding_v1.json', dict(status='EXACT_TWO_EXISTING_DRAWS_ZERO_UPDATE_IMPLEMENTED_DISABLED',
            default_execution_enabled=False, scope_created=False, models=0, fields=0, AD=0, updates=0,
            old_lifecycle_suite_repeated=False, source_binding=file_binding(Path(__file__)), default_binding=file_binding(DEFAULT)))
        print('FIXED_NOISE_GRADIENT_OBSERVATION_IMPLEMENTED_DISABLED'); return
    p = load(a.protocol or DEFAULT)
    require(all(p[k] is True for k in FLAGS), 'Default disabled before model/output')
    if a.run:
        scope = file_binding(a.scope); admit(p, scope); sources(p)
        bounded_json(a.scope.with_name(a.scope.name+'.used.json'), dict(scope=scope, protocol_sha256=digest(p), automatic_retry=False))
        token = owned(p, a.out, scope); root = Path(token['output_dir']); sources(p)
        g, receipt = read(root/'generation_result_v1.json'), read(root/'CPU_analysis_receipt_v1.json')
        require(g['failure'] is None and g['completed_gradients'] == 2 and g['AD_attempts'] == 2
                and g['updates'] == g['optimizer_instances'] == 0 and g['fields'] == 9600
                and receipt['protocol_sha256'] == g['protocol_sha256'] == digest(p), 'Exact two-gradient chain')
        bounded_json(root/'completion_v1.json', dict(status='TWO_EXISTING_NOISE_ESTIMATES_COMPLETE_ZERO_UPDATES',
            fields=9600, AD=2, updates=0, optimizer_instances=0, train_label_reads=2, development_label_reads=0,
            resources_closed=True, protocol_sha256=digest(p), attempt_nonce=token['nonce'],
            quality_evaluated=False, automatic_extension=False, queued_actions=[],
            bindings=[file_binding(root/n) for n in ('generation_result_v1.json', 'CPU_analysis_receipt_v1.json',
                'gradient_comparison_v1.json', 'lifecycle_v1.json')]))
        print('TWO_FIXED_NOISE_GRADIENTS_COMPLETE_ZERO_UPDATES')
    elif a.worker or a.scorer: stage(p, a.token, a.token_sha, 'worker' if a.worker else 'scorer')
    else:
        t = read(a.token); admit(p, t['launch_scope']); require(t['protocol_sha256'] == digest(p), 'Own watchdog token')
        bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json', watchdog(a.token, a.token_sha))


if __name__ == '__main__': main()
