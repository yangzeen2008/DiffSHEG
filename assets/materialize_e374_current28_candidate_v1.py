# -*- coding: utf-8 -*-
"""One CPU stream export of the fixed E373 coefficients, with saved-byte review."""
from pathlib import Path
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c

SOURCE = 'assets/materialize_e374_current28_candidate_v1.py'
NS = 'logs/e374_current28_candidate_20261018'
OUT = ROOT / NS
N = 156042224


def read(path):
    return json.loads((ROOT / path).read_bytes())


def load(name):
    return read(NS + '/' + name)


def save(name, value):
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf8')
    c.require(len(raw) < 4 << 20, 'Small metadata receipt')
    with (OUT / name).open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return c.snapshot(NS + '/' + name)['binding']


def prepare():
    import shutil
    c.framework_free()
    c.require(not OUT.exists(), 'Unique fixed candidate export')
    base = 'logs/e373_current28_cpu_assessment_20261018/'
    req = read(base + 'next_CPU_unique_candidate_requirements_v1.json')
    outcome, delivered = read(base + 'actual_outcome_v1.json'), read(base + 'post_delivery_checks_v1.json')
    c.require(outcome['original_CPU_resources_closed'] and not outcome['errors']
              and delivered['status'] == 'PASS_E373_CPU_NUMERICAL_SOLUTION_DELIVERED', 'Accepted unique coefficients and closed CPU solver')
    for key in ('solution_binding', 'independent_native_review_binding', 'original_problem_binding', 'original_finite_validation_contract_binding'):
        c.require(c.snapshot(req[key]['path'])['binding'] == req[key], 'Exact fixed solution and native contract')
    proto = read('logs/e370_all_jerk_preparation_20261018/protocol_v1.json')
    materials = {r['role']: r for r in proto['materials']}
    inputs = dict(request=base + 'next_CPU_unique_candidate_requirements_v1.json', solution=req['solution_binding']['path'],
        independent=req['independent_native_review_binding']['path'], problem=req['original_problem_binding']['path'],
        finite_contract=req['original_finite_validation_contract_binding']['path'], protocol='logs/e370_all_jerk_preparation_20261018/protocol_v1.json',
        manifest=read(req['original_problem_binding']['path'])['parameter_information_manifest_binding']['path'])
    big = req['parameter_map_bindings_and_identities'] + [materials['anchor_delta']]
    c.require(len(big) == 21 and len({r['binding']['path'] for r in big}) == 21 and shutil.disk_usage(ROOT).free >= 8 << 30, '21 unique inputs and disk8GiB')
    for row in big + [materials[k] for k in ('checkpoint', 'raw_B1')]:
        c.require(c.identity(c.plain(ROOT / row['binding']['path'])) == row['identity'], 'Large input identity unchanged; full SHA inside owned export')
    for row in proto['protected']:
        c.verify(row)
    OUT.mkdir()
    sources = [c.snapshot(path) for path in dict.fromkeys([SOURCE, 'assets/probe_development_sampling_source_cost_v7.py'] + list(c.HELPERS))]
    b = save('materialization_plan_v1.json', dict(status='FROZEN_ONE_CURRENT28_CANDIDATE_CPU_EXPORT_NO_SOLVE',
        inputs={k: c.snapshot(v) for k, v in inputs.items()}, big_files=big,
        runtime_materials={k: materials[k] for k in ('checkpoint', 'config', 'raw_B1')}, protected=proto['protected'], sources=sources,
        CPU_seconds=180, parent_total_seconds=200, CPU_RSS_bytes=2 << 30, output_bytes=2 << 30,
        chunk_coordinates=262144, BLAS_threads=4, expected_coordinates=N, expected_input_bytes=21 * N * 8,
        maximum_candidate_exports=1, no_new_solve_or_rescaling=True,
        fixed_anchor_hash=req['current_anchor_hash'], derived_encoder_hash=proto['derived_encoder_hash'], B1_hash=proto['B1_hash'],
        semantics='One total displacement relative to original Double E9: E346_total + sum(fixed_alpha_i * current_gradient_i). Exact E373 coefficients, no scaling, new solve or alternate export. Actual runtime stays Float64; no Float32 conversion.',
        authorization=dict(direct_human_reply_confirmed=True, direct_human_reply='好按方案进行',
            scope='Bounded CPU export and readback of the unique solved candidate plus preparation of single-point validation; no GPU or actual network point.'),
        automatic_retries=0, new_GPU_calls=0, new_parameter_points=0, training_authorized=False))
    print(json.dumps(dict(status='PASS_E374_PREPARED', binding=b)), flush=True)


def worker():
    c.framework_free()
    began = time.monotonic()
    plan, consumed = load('materialization_plan_v1.json'), load('materialization_consumed_v1.json')
    c.require(os.environ.get('E374_NONCE') == consumed['nonce'] and os.getppid() == consumed['parent_pid'], 'Original CPU exporter identity')
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = str(plan['BLAS_threads'])
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, str(ROOT / '.venv/Lib/site-packages'))
    import numpy as np
    import torch
    import psutil
    torch.set_num_threads(1)
    process, peak = psutil.Process(), 0
    def budget():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        c.require(time.monotonic() - began < 180 and peak < 2 << 30 and not (OUT / 'STOP.json').exists(), 'CPU180sec/2GiB/STOP')
        c.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models', 'trainers', 'datasets') for n in sys.modules), 'No model import or CUDA initialization')
        c.require(sum(x.stat().st_size for x in OUT.iterdir() if x.is_file()) < 2 << 30, 'One candidate output cap2GiB')
    for row in plan['sources'] + plan['protected'] + list(plan['inputs'].values()):
        c.verify(row, budget)
    for row in plan['runtime_materials'].values():
        c.verify(dict(binding=row['binding'], identity=row['identity']), budget)
    get = lambda key: read(plan['inputs'][key]['binding']['path'])
    req, solution, manifest, problem = get('request'), get('solution'), get('manifest'), get('problem')
    alpha = np.array(solution['raw_gradient_coefficients'])
    H, W = np.array(manifest['current20_Gram']), np.array(manifest['recovery28_from_current20'])
    layout = manifest['named_layout']
    c.require(req['fixed_raw_gradient_coefficients'] == solution['raw_gradient_coefficients'] and alpha.shape == (20,)
              and solution['current_anchor_hash'] == plan['fixed_anchor_hash'] == manifest['current_gradient_anchor_hash']
              and [r['binding'] for r in plan['big_files'][:20]] == [r['binding'] for r in manifest['current20_maps']], 'Only original fixed coefficients and current20 maps')
    from assets.probe_development_sampling_source_cost_v7 import nested_tensor_hash
    checkpoint = torch.load(str(ROOT / plan['runtime_materials']['checkpoint']['binding']['path']), map_location='cpu', mmap=True, weights_only=True)
    config = read(plan['runtime_materials']['config']['binding']['path'])
    c.require(checkpoint['ep'] == 9 and checkpoint['config'] == config and nested_tensor_hash(checkpoint['encoder'], torch, check=budget) == c.ENCODER, 'Original actual E9 checkpoint identity')
    encoder = checkpoint['encoder']
    param_names = {r['name'] for r in layout}
    c.require(param_names <= set(encoder) and len(param_names) == 552 and len(set(encoder) - param_names) == 8, 'Original552 parameter names and eight buffers')
    with np.load(ROOT / plan['runtime_materials']['raw_B1']['binding']['path'], allow_pickle=False) as archive:
        B1 = {k[10:]: archive[k].copy() for k in archive.files if k.startswith('buffer_B1_')}
    c.require(set(B1) == set(encoder) - param_names and nested_tensor_hash({k: torch.from_numpy(v) for k, v in B1.items()}, torch, check=budget) == plan['B1_hash'], 'Exact original frozen B1 buffers')
    files, hashes, named = [], [hashlib.sha256() for _ in range(21)], [hashlib.sha256() for _ in range(20)]
    candidate_path = OUT / 'unique_current28_total_displacement.bin'
    written, count, cross, comp, norm_terms = hashlib.sha256(), 0, np.zeros(20), np.zeros(20), []
    try:
        for row in plan['big_files']:
            c.require(c.identity(c.plain(ROOT / row['binding']['path'])) == row['identity'], 'Original large input path/handle')
            files.append((ROOT / row['binding']['path']).open('rb', buffering=0))
        with candidate_path.open('xb') as output:
            for tensor in layout:
                for digest in named:
                    digest.update(tensor['name'].encode() + str(tuple(tensor['shape'])).encode())
                for offset in range(0, tensor['count'], plan['chunk_coordinates']):
                    budget()
                    n = min(plan['chunk_coordinates'], tensor['count'] - offset)
                    x = np.empty((21, n), dtype=np.float64)
                    for i, stream in enumerate(files):
                        data = memoryview(x[i]).cast('B')
                        c.require(stream.readinto(data) == len(data), 'Every original Float64 coordinate')
                        hashes[i].update(data)
                        if i < 20:
                            named[i].update(data)
                    c.require(np.isfinite(x).all(), 'All complete inputs finite')
                    delta = alpha @ x[:20]
                    total = x[20] + delta
                    raw = memoryview(total).cast('B')
                    c.require(output.write(raw) == len(raw), 'Complete unique displacement write')
                    written.update(raw)
                    add = x[:20] @ delta - comp
                    summed = cross + add
                    comp = (summed - cross) - add
                    cross = summed
                    norm_terms.append(float(delta @ delta))
                    count += n
            output.flush()
            os.fsync(output.fileno())
        c.require(count == N and all(stream.read(1) == b'' for stream in files), 'All21 complete inputs/EOF')
        for row, stream, digest in zip(plan['big_files'], files, hashes):
            budget()
            c.require(c.identity(os.fstat(stream.fileno())) == row['identity'] and c.identity(c.plain(ROOT / row['binding']['path'])) == row['identity']
                      and digest.hexdigest() == row['binding']['sha256'], 'All21 original complete SHAs and stable handles')
    finally:
        for stream in files:
            stream.close()
    c.require([digest.hexdigest() for digest in named] == [r['named_digest'] for r in manifest['current20_maps']], 'All20 full named tensor digests')
    expected = H @ alpha
    norm2 = math.fsum(norm_terms)
    c.require(np.allclose(cross, expected, atol=1e-8, rtol=1e-7) and math.isclose(math.sqrt(norm2), solution['parameter_displacement_norm'], abs_tol=1e-12, rel_tol=1e-7), 'Streamed products/norm reproduce exact fixed coefficient solution')
    candidate = dict(binding=dict(path=NS + '/' + candidate_path.name, bytes=N * 8, sha256=written.hexdigest()), identity=c.identity(c.plain(candidate_path)))
    save('candidate_export_receipt_v1.json', dict(status='EXPORTED_ONE_CANDIDATE_PENDING_READBACK', candidate=candidate,
        solution_binding=plan['inputs']['solution']['binding'], all21_input_SHAs_verified=True, admitted=False))
    # Read the saved bytes independently, including all maps and actual Double addition.
    selected = plan['big_files'] + [candidate]
    files, digests = [], [hashlib.sha256() for _ in selected]
    saved_cross, effective_cross, cc1, cc2 = np.zeros(20), np.zeros(20), np.zeros(20), np.zeros(20)
    terms, read_count = [], 0
    try:
        for row in selected:
            files.append((ROOT / row['binding']['path']).open('rb', buffering=0))
        for tensor in layout:
            base = encoder[tensor['name']].detach().cpu().double().contiguous().numpy().reshape(-1)
            c.require(base.size == tensor['count'], 'Original parameter shape/count')
            for offset in range(0, tensor['count'], plan['chunk_coordinates']):
                budget()
                n = min(plan['chunk_coordinates'], tensor['count'] - offset)
                x = np.empty((22, n), dtype=np.float64)
                for i, stream in enumerate(files):
                    raw = memoryview(x[i]).cast('B')
                    c.require(stream.readinto(raw) == len(raw), 'Full independent saved-byte readback')
                    digests[i].update(raw)
                c.require(np.isfinite(x).all(), 'Readback finite')
                delta = x[21] - x[20]
                actual_delta = (base[offset:offset+n] + x[21]) - (base[offset:offset+n] + x[20])
                error = actual_delta - delta
                add = x[:20] @ delta - cc1
                total = saved_cross + add
                cc1, saved_cross = (total - saved_cross) - add, total
                add = x[:20] @ actual_delta - cc2
                total = effective_cross + add
                cc2, effective_cross = (total - effective_cross) - add, total
                terms.append((float(delta @ delta), float(actual_delta @ actual_delta), float(error @ error), float(np.max(np.abs(error)))))
                read_count += n
        c.require(read_count == N and all(stream.read(1) == b'' for stream in files), 'Full saved bytes and all22 EOF')
        for row, stream, digest in zip(selected, files, digests):
            budget()
            c.require(c.identity(os.fstat(stream.fileno())) == row['identity'] and c.identity(c.plain(ROOT / row['binding']['path'])) == row['identity']
                      and digest.hexdigest() == row['binding']['sha256'], 'All22 readback full SHAs and identities')
    finally:
        for stream in files:
            stream.close()
    # Exact nested tensor state hashes without instantiating a model or running a field.
    by_name = {r['name']: r for r in layout}
    def state_hash(mode):
        digest = hashlib.sha256()
        digest.update(b'dict')
        with (ROOT / plan['big_files'][-1]['binding']['path']).open('rb') as anchor, candidate_path.open('rb') as saved:
            for name in sorted(encoder, key=lambda k: (type(k).__name__, str(k))):
                budget()
                digest.update(repr(('str', name)).encode())
                base = encoder[name].detach().cpu()
                value = base.double().contiguous().numpy() if base.is_floating_point() else base.contiguous().numpy()
                if mode != 'source':
                    if name in by_name:
                        tensor = by_name[name]
                        stream = anchor if mode == 'anchor' else saved
                        stream.seek(tensor['offset'] * 8)
                        delta = np.fromfile(stream, dtype=np.float64, count=tensor['count'])
                        c.require(delta.size == tensor['count'], 'Exact indexed complete displacement')
                        value = value + delta.reshape(tuple(tensor['shape']))
                    else:
                        value = B1[name]
                shape = tuple(value.shape)
                value = np.ascontiguousarray(value).reshape(shape)
                dtype = str(torch.from_numpy(value).dtype)
                digest.update(str((dtype, tuple(value.shape))).encode())
                digest.update(memoryview(value.reshape(-1)).cast('B'))
        return digest.hexdigest()
    source_hash, anchor_hash, candidate_hash = state_hash('source'), state_hash('anchor'), state_hash('candidate')
    c.require(source_hash == plan['derived_encoder_hash'] and anchor_hash == plan['fixed_anchor_hash'] and candidate_hash != anchor_hash,
              'Exact original Double source/E346 states reproduced; one unique candidate hash')
    f = np.array([r['native_chain_factor'] for r in problem['rows']])
    caps = np.array([r['original_native_cap'] for r in problem['rows']])
    expected_native = f * (W @ expected)
    saved_native, effective_native = f * (W @ saved_cross), f * (W @ effective_cross)
    c.require(np.max(np.abs((saved_native - expected_native) / caps)) <= 1e-8
              and np.max(np.abs((effective_native - expected_native) / caps)) <= 1e-8,
              'Independent saved-byte and actual Double-addition native products match numerical solution')
    saved_norm, effective_norm = math.sqrt(math.fsum(t[0] for t in terms)), math.sqrt(math.fsum(t[1] for t in terms))
    c.require(math.isclose(saved_norm, solution['parameter_displacement_norm'], abs_tol=1e-12, rel_tol=1e-7)
              and math.isclose(effective_norm, solution['parameter_displacement_norm'], abs_tol=1e-12, rel_tol=1e-7), 'Saved and actual Double-addition displacement norms verified')
    predictions = []
    for i, row in enumerate(problem['rows']):
        value = row['current_native_value'] + float(effective_native[i])
        predictions.append(dict(metric=row['metric'], effective_first_order_native_prediction=value,
            target_native_upper=row['predicted_native_upper'], cap_relative_upper_violation=max(0., (value - row['predicted_native_upper']) / caps[i]),
            actual_output_evaluated=False))
    for row in plan['sources'] + plan['protected'] + list(plan['inputs'].values()):
        c.verify(row, budget)
    for row in plan['big_files']:
        c.require(c.identity(c.plain(ROOT / row['binding']['path'])) == row['identity'], 'Original full inputs unchanged after export')
    budget()
    report = dict(status='PASS_E374_ONE_FIXED_CANDIDATE_FULL_EXPORT_READBACK_AND_DOUBLE_STATE_IDENTITY', candidate=candidate,
        solution_binding=plan['inputs']['solution']['binding'], fixed_raw_gradient_coefficients=alpha.tolist(), named_layout=layout,
        full_parameter_coordinates=N, all21_original_full_input_SHAs_verified=True, all20_named_parameter_map_digests_verified=True,
        all22_saved_readback_full_SHAs_verified=True, original_checkpoint_full_SHA_verified=True,
        streamed_raw_products=cross.tolist(), independent_saved_raw_products=saved_cross.tolist(), actual_Double_addition_raw_products=effective_cross.tolist(),
        fixed_solution_parameter_norm=solution['parameter_displacement_norm'], streamed_norm=math.sqrt(norm2),
        saved_byte_correction_norm=saved_norm, effective_Double_addition_correction_norm=effective_norm,
        Double_addition_roundoff_norm=math.sqrt(math.fsum(t[2] for t in terms)), Double_addition_roundoff_max_abs=max(t[3] for t in terms),
        max_effective_native_response_cap_relative_difference=float(np.max(np.abs((effective_native - expected_native) / caps))),
        effective_first_order_predictions=predictions, original_source_Double_hash=source_hash, E346_anchor_hash=anchor_hash,
        unique_candidate_state_hash=candidate_hash, B1_hash=plan['B1_hash'], actual_runtime_parameter_dtype='torch.float64', Float32_cast_used=False,
        model_module_instantiated=False, model_forward_calls=0, original_source_modified=False, one_fixed_export=True,
        new_LP_solves=0, new_QP_solves=0, new_GPU_calls=0, new_parameter_VJPs=0, new_actual_parameter_points=0, new_updates=0,
        new_candidate_files=1, finite_quality_certified=False, quality='LOCAL_REGRESSION_STOP', training_authorized=False, paper_files_edited=False,
        CPU_seconds=time.monotonic() - began, CPU_peak_RSS_bytes=peak)
    print(json.dumps(dict(status=report['status'], binding=save('materialization_review_v1.json', report), CPU_seconds=report['CPU_seconds'])), flush=True)


def run():
    c.framework_free()
    plan = load('materialization_plan_v1.json')
    c.require(not (OUT / 'materialization_consumed_v1.json').exists(), 'Single fixed export, no retry')
    nonce = uuid.uuid4().hex
    save('materialization_consumed_v1.json', dict(nonce=nonce, parent_pid=os.getpid(), direct_human_reply='好按方案进行',
        source_binding=c.snapshot(SOURCE)['binding'], automatic_retries=0, GPU_authorized=False))
    unused, jobs, closer, support = c.helpers()
    job, proc, cleanup, construction = None, None, None, None
    errors, began = [], time.monotonic()
    def budget():
        c.require(time.monotonic() - began < 200 and not (OUT / 'STOP.json').exists(), 'Independent parent200sec/STOP')
        if job is not None:
            members = job.members()
            c.require(len(members) <= 1 and sum(r['rss_bytes'] for r in members.values()) <= 2 << 30, 'Owned CPU count/RSS')
    try:
        try:
            job = jobs.create_owned_job(check=budget)
        except BaseException as exc:
            construction = exc
            raise
        with (OUT / 'materialization_stdout.txt').open('xb') as out, (OUT / 'materialization_stderr.txt').open('xb') as err:
            proc = subprocess.Popen([c.BASE, '-I', '-S', '-B', '-X', 'utf8', str(ROOT / SOURCE), '--worker'], cwd=ROOT,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES='', E374_NONCE=nonce), stdout=out, stderr=err, creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:
                budget()
                time.sleep(.1)
        c.require(proc.returncode == 0 and load('materialization_review_v1.json')['status'] == 'PASS_E374_ONE_FIXED_CANDIDATE_FULL_EXPORT_READBACK_AND_DOUBLE_STATE_IDENTITY', 'One fixed candidate fully exported and reviewed')
    except BaseException as exc:
        errors.append(dict(type=type(exc).__name__, message=str(exc)))
    finally:
        if construction is not None:
            try:
                job = jobs.recover_failed_job(construction)
            except BaseException as exc:
                errors.append(dict(type=type(exc).__name__, message=str(exc)))
        if job is not None:
            cleanup = support.cleanup_original(proc, job, closer.close_original_popen_handle,
                lambda stage, exc: errors.append(dict(stage=stage, type=type(exc).__name__, message=str(exc))))
        if cleanup is None or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:
            errors.append(dict(type='CleanupIncomplete', message='Original CPU Job and handle must close'))
    report = dict(status='PASS_E374_CPU_EXPORT_AND_ORIGINAL_RESOURCES_CLOSED' if not errors else 'E374_CPU_EXPORT_STOP_NO_RETRY',
        errors=errors, owned_cleanup=cleanup, parent_seconds=time.monotonic() - began, returncode=proc.returncode if proc else None,
        original_process_closed=bool(cleanup and cleanup['popen_close']['physical_handle_closed']), new_GPU_calls=0, new_updates=0, automatic_retries=0)
    print(json.dumps(dict(status=report['status'], binding=save('materialization_outcome_v1.json', report), errors=errors)), flush=True)
    return int(bool(errors))


if __name__ == '__main__':
    if sys.argv[1:] == ['--prepare']:
        prepare()
    elif sys.argv[1:] == ['--run']:
        sys.exit(run())
    elif sys.argv[1:] == ['--worker']:
        worker()
