# coding: utf-8
"""Add the admitted actual23rd response to the complete affine model. No solve."""
from pathlib import Path
from fractions import Fraction as F
import collections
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
from assets.consolidate_e409_affine21_v1 import selectors, observed

SOURCE = 'assets/consolidate_e430_affine23_v1.py'
NS = 'logs/e430_complete_affine23_20261018'
OUT = ROOT / NS
PRIOR = 'logs/e428_reference_first_direction23_preparation_20261018'


def read(path):
    return json.loads((ROOT/path).read_bytes())


def load(name):
    return read(NS+'/'+name)


def save(name, value):
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    c.require(len(raw) < 24 << 20, 'Bounded CPU model metadata')
    with (OUT/name).open('xb') as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def prepare():
    c.framework_free()
    c.require(not OUT.exists(), 'Fresh full23 model namespace')
    summary = read(PRIOR+'/actual_execution_summary_20261018_v1.json')
    scope_binding = summary['next_CPU_scope_binding']
    c.require(c.snapshot(scope_binding['path'])['binding'] == scope_binding, 'Accepted complete23 CPU scope')
    scope = read(scope_binding['path'])
    c.require(summary['status'] == 'PASS_E429_REAL_JVP31_AND23_DIRECTION_RESPONSES_ADMITTED'
              and summary['current_response_matrix_shape'] == [173,23]
              and scope['new_solves'] == scope['new_GPU_calls'] == 0, 'Actual23 admission and no-solve scope')
    for key, value in scope.items():
        if key.endswith('_binding') and isinstance(value, dict):
            c.require(c.snapshot(value['path'])['binding'] == value, 'Same admitted CPU input: '+key)
    prior_protocol = read(PRIOR+'/protocol_v1.json')
    roles = {x['role']: x['binding']['path'] for x in prior_protocol['materials']}
    old_review = read('logs/e421_complete_affine22_20261018/CPU_review_v1.json')
    paths = dict(scope=scope_binding['path'], registry=scope['admitted23_registry_binding']['path'],
        report=scope['actual_response_binding']['path'], old_model=scope['original22_model_binding']['path'],
        old_arrays=old_review['arrays_binding']['path'], certificate=roles['certificate'],
        packet=roles['certificate_packet'], contract=roles['protection_contract'],
        projection=summary['certificate_binding']['path'], independent_admission=scope['independent_admission_binding']['path'],
        old_subset=old_review['subset_binding']['path'], old_future=old_review['next_CPU_scope_binding']['path'])
    c.require(old_review['model_binding'] == scope['original22_model_binding']
              and c.snapshot(paths['old_arrays'])['binding'] == old_review['arrays_binding'],
              'Original22 serialized model/array pairing')
    model, report = read(paths['old_model']), read(paths['report'])
    chosen = selectors(report)
    families = collections.Counter()
    for row in model['primitive_rows']:
        base, slope = observed(row, chosen)
        c.require(base == row['base'] and math.isfinite(slope), 'Every real primitive input lookup')
        families[row['family']] += 1
    c.require(dict(families) == dict(MSE=96, amplitude_energy=56, transition_energy=2773, raw_face=3060),
              'All5985 actual primitive rows')
    OUT.mkdir()
    inputs = {key: c.snapshot(path) for key, path in paths.items()}
    save('CPU_plan_v1.json', dict(status='FROZEN_E430_CPU_FULL23_MODEL_NO_SOLVE', inputs=inputs,
        sources=[c.snapshot(path) for path in dict.fromkeys([SOURCE,
            'assets/finalize_e430_affine23_v1.py', 'assets/consolidate_e409_affine21_v1.py',
            'assets/finalize_e400_composite_output_v1.py', 'assets/prepare_e430_affine23_sources_v1.py']+list(c.HELPERS))],
        protected=prior_protocol['protected'], forbidden_parameter_paths=[x['binding']['path'] for x in
            read(PRIOR+'/CPU_reference_plan_v1.json')['parameter_maps']],
        worker_seconds=90, parent_seconds=110, CPU_RSS_bytes=2 << 30, output_bytes=64 << 20,
        full_parameter_map_reads=0, new_GPU_calls=0, new_network_calls=0, new_AD_calls=0,
        new_solves=0, new_parameter_points=0, new_updates=0, training_authorized=False))
    print('PASS_E430_REAL5985_LOOKUPS_READY_NO_SOLVE', flush=True)


def worker():
    c.framework_free()
    began = time.monotonic()
    plan, token = load('CPU_plan_v1.json'), load('CPU_consumed_v1.json')
    c.require(os.getppid() == token['parent_pid'] and os.environ.get('E430_NONCE') == token['nonce'],
              'Original owned CPU model worker')
    parameter_open_attempts = []
    forbidden = {str((ROOT/path).resolve()).casefold() for path in plan['forbidden_parameter_paths']}
    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            if os.path.abspath(os.fsdecode(args[0])).casefold() in forbidden:
                parameter_open_attempts.append(os.fsdecode(args[0]))
                raise RuntimeError('No parameter-map opens during CPU consolidation')
    sys.addaudithook(audit)
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    import psutil
    process, peak = psutil.Process(), 0
    def budget():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        c.require(time.monotonic()-began < 90 and peak < 2 << 30 and not (OUT/'STOP.json').exists(),
                  'CPU90 seconds/2GiB/STOP')
        c.require(not any(name.split('.')[0] in ('torch', 'models', 'datasets', 'trainers', 'scipy')
                          for name in sys.modules), 'No network, AD, GPU or solver')
        c.require(sum(path.stat().st_size for path in OUT.iterdir() if path.is_file()) < 64 << 20,
                  'CPU model output64MiB')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):
        c.verify(row, budget)
    get = lambda key: read(plan['inputs'][key]['binding']['path'])
    old_model, registry, report = get('old_model'), get('registry'), get('report')
    contract, selected = get('contract'), selectors(report)
    with np.load(ROOT/plan['inputs']['old_arrays']['binding']['path'], allow_pickle=False) as z:
        old = {key: z[key].copy() for key in z.files}
    plus, minus = (np.asarray(registry[key+'_response_rows'], dtype='<f8') for key in ('plus', 'minus'))
    c.require(plus.shape == minus.shape == (173,23) and registry['direction_indices'] == list(range(23)),
              'Actual native23 direction registry')
    for key, values in [('native_plus', plus), ('native_minus', minus)]:
        c.require(values[:,:22].tobytes() == old[key].tobytes(), 'Old22 native coefficient bits preserved')
    c.require(old['primitive_response'].shape == (5985,22)
              and old['conjunctive_matrix'].shape == (11970,22), 'Original22 array dimensions')
    c.require(old_model['native173_original_direct_guards'] == contract['native_guard_rows']
              and old_model['canonical42_original_direct_guards'] == contract['canonical42_direct_native_predicates'],
              'Same original173 and42 guard definitions')
    c.require(len(report['native_rows']) == 173, 'Complete actual native report')
    for row, guard in zip(report['native_rows'], contract['native_guard_rows']):
        c.require(row['metric'] == guard['metric'] and row['original_native_value'] == guard['E346_value']
                  and row['original_native_cap'] == guard['original_native_cap']
                  and row['currently_passed'] == guard['currently_passed'], 'Same anchor/native guards')
    column, families = [], collections.Counter()
    for row in old_model['primitive_rows']:
        budget()
        base, slope = observed(row, selected)
        c.require(base == row['base'] == float(old['primitive_base'][row['index']])
                  and math.isfinite(slope), 'Original base and actual23nd primitive slope')
        column.append(slope)
        families[row['family']] += 1
    c.require(len(column) == 5985 and dict(families) == dict(MSE=96, amplitude_energy=56,
              transition_energy=2773, raw_face=3060), 'All actual primitive families')
    A, C = np.empty((5985,23), dtype='<f8'), np.empty((11970,23), dtype='<f8')
    A[:,:22], A[:,22] = old['primitive_response'], column
    C[:,:22], C[0::2,22], C[1::2,22] = old['conjunctive_matrix'], column, -np.asarray(column)
    c.require(A[:,:22].tobytes() == old['primitive_response'].tobytes()
              and C[:,:22].tobytes() == old['conjunctive_matrix'].tobytes()
              and C[0::2].tobytes() == A.tobytes() and C[1::2].tobytes() == (-A).tobytes()
              and np.isfinite(A).all() and np.isfinite(C).all(), 'All old bits and complete upper/lower signs')
    model = dict(old_model, status='PREPARED_COMPLETE23_SURROGATE_NOT_SOLVED',
        direction_order=old_model['direction_order']+['negative_admitted23_term_composite_parameter_gradient'],
        original22_model_binding=plan['inputs']['old_model']['binding'],
        admitted23_registry_binding=plan['inputs']['registry']['binding'],
        additional_direction23_metadata=registry['new_direction'],
        additional_direction23_protection_binding=plan['inputs']['report']['binding'],
        original22_coefficient_bits_preserved=True, feasibility_status='NOT_ASSESSED')
    model_binding = save('primitive_affine_contract23_v1.json', model)
    with (OUT/'complete_response_arrays23_v1.npz').open('xb') as handle:
        np.savez(handle, native_plus=plus, native_minus=minus, primitive_base=old['primitive_base'],
            primitive_response=A, conjunctive_matrix=C, conjunctive_rhs=old['conjunctive_rhs'],
            original20_unit_parameter_Gram=old['original20_unit_parameter_Gram'])
        handle.flush()
        os.fsync(handle.fileno())
    arrays_binding = c.snapshot(NS+'/complete_response_arrays23_v1.npz')['binding']
    certificate, packet, expected = get('certificate'), get('packet'), get('projection')
    unpack = lambda value: F(int(value['numerator']), int(value['denominator']))
    pack = lambda value: dict(numerator=str(value.numerator), denominator=str(value.denominator))
    exact, machine, rhs = [F(0) for _ in range(23)], [F(0) for _ in range(23)], F(0)
    c.require(len(certificate['multipliers']) == len(packet['primitive_terms']) == 23, 'Current fixed23-term support')
    for term, weight, side in zip(packet['primitive_terms'], certificate['multipliers'], certificate['original_side_indices']):
        budget()
        y, i, sign = unpack(weight), side//2, 1 if side%2 == 0 else -1
        c.require(y >= 0 and side == term['original_side_index'] and i == term['primitive_index']
                  and sign == term['sign'] and model['primitive_rows'][i]['key'] == term['key'],
                  'Original physical certificate terms and side signs')
        for j in range(23):
            exact[j] += y*F(float(C[side,j]))
            machine[j] += F(term['actual_signed_Float64_scalar_coefficient'])*F(float(A[i,j]))
        rhs += y*F(model['conjunctive_rhs_exact'][side])
    c.require(all(x == 0 for x in exact[:22])
              and exact[22] == unpack(expected['exact_certificate_new_entry']) != 0
              and machine[22] == unpack(expected['actual_machine_coefficient_new_entry'])
              and rhs == unpack(certificate['weighted_original_RHS_exact']) < 0,
              'Current fixed certificate old22 exact zero/new23 nonzero on assembled arrays')
    replay_binding = save('assembled23_fixed_certificate_replay_v1.json', dict(
        status='PASS_FIXED23_TERM_CERTIFICATE_ON_ASSEMBLED23_COLUMNS',
        exact_projected_columns=[pack(x) for x in exact],
        machine_coefficient_projected_columns=[pack(x) for x in machine], weighted_original_RHS=pack(rhs),
        original22_exact_zero=True, new_column_projection=float(exact[22]),
        fixed_specific_certificate_invalidated=True, expanded_feasibility_unknown=True))
    subset = get('old_subset')
    c.require(len(subset['retained_side_indices']) == 9086
              and len(subset['removed_intrinsic_tangent_plane_sides']) == 2884
              and len(model['original1440_floor_links']) == 1440
              and len(model['existential_obligations']) == 7
              and sum(len(x['candidate_primitive_indices']) for x in model['existential_obligations']) == 13680,
              'All original sides/floor links/OR alternatives retained')
    subset_binding = save('prospective_retained9086_inputs23_v1.json', dict(subset,
        status='PREPARED_SAME9086_SCREEN23_NOT_SOLVED', original_model_binding=model_binding,
        original_arrays_binding=arrays_binding, original22_subset_binding=plan['inputs']['old_subset']['binding'],
        coefficient_count=23, no_new_side_exclusion=True))
    old_future = get('old_future')
    future = save('next_CPU_retained9086_feasibility23_scope_v1.json', dict(
        status='PREPARED_FUTURE_CPU_SAME9086_SCREEN23_NO_SOLVER_RUN',
        model_binding=model_binding, arrays_binding=arrays_binding, subset_binding=subset_binding,
        original22_scope_binding=plan['inputs']['old_future']['binding'],
        coefficient_count=23, full_original_sides=11970, retained_sides=9086,
        worker_seconds=90, parent_seconds=110, CPU_RSS_bytes=2 << 30,
        maximum_LP_calls=2, per_LP_seconds=25, solver_method=old_future['solver_method'],
        solver_options=old_future['solver_options'], scientific_tolerance=0,
        scope='Prepare and assess only the same9086 retained sides, now23 actual directions; no additional exclusion. Preserve full11970 model, every native/floor/upper/OR obligation. Zero objective, free coefficients, only positive power-of-two row scaling. Independently check exact returned residuals, all7 OR groups/13680 alternatives and negative energy predictions. Screen feasibility is not full affine/nonlinear feasibility. If infeasible, at most one optional dual LP with one exact rational certificate, support at most24 for23 columns, no pruning/search/retry. No finite point, GPU/network/AD, Gram/correction solve, radius/margin/witness search, update/training or holdout. Executor must first replay actual23 matrix rows, never synthetic callbacks.',
        solver_executor_ready=False, automatic_retries=0, no_automatic_followup=True,
        new_solves_this_turn=0, new_GPU_calls=0, new_AD_calls=0, new_parameter_points=0,
        new_updates=0, training_authorized=False))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):
        c.verify(row, budget)
    budget(); c.require(not parameter_open_attempts, 'No forbidden parameter-map open attempted')
    receipt = save('CPU_review_v1.json', dict(status='PASS_E430_COMPLETE23_MODEL_NO_SOLVE',
        model_binding=model_binding, arrays_binding=arrays_binding, certificate_replay_binding=replay_binding,
        subset_binding=subset_binding, next_CPU_scope_binding=future,
        CPU_seconds=time.monotonic()-began, CPU_peak_RSS_bytes=peak,
        native_shape=[173,23], primitive_shape=[5985,23], side_shape=[11970,23],
        original22_coefficient_bits_preserved=True, original_bounds_RHS_and_guards_unchanged=True,
        parameter_map_open_audit_hook_installed=True, parameter_map_opens=len(parameter_open_attempts), parameter_map_open_attempts=parameter_open_attempts,
        new_GPU_calls=0, new_AD_calls=0, new_network_calls=0, new_solves=0,
        new_parameter_points=0, new_updates=0, quality='147/173',
        feasibility_status='NOT_ASSESSED', training_authorized=False))
    print(json.dumps(dict(status='PASS_E430_COMPLETE23_MODEL_NO_SOLVE', receipt=receipt)), flush=True)


def run():
    c.framework_free()
    began = time.monotonic()
    plan = load('CPU_plan_v1.json')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):
        c.verify(row)
    nonce = uuid.uuid4().hex
    save('CPU_consumed_v1.json', dict(parent_pid=os.getpid(), nonce=nonce, automatic_retries=0))
    _, jobs, closer, support = c.helpers()
    proc = job = construction = cleanup = None
    errors = []
    def budget():
        c.require(time.monotonic()-began < 110 and not (OUT/'STOP.json').exists(), 'CPU110 parent/STOP')
        if job is not None:
            members = job.members()
            c.require(len(members) <= 1 and sum(x['rss_bytes'] for x in members.values()) < 2 << 30,
                      'Owned one CPU worker/2GiB')
    try:
        try:
            job = jobs.create_owned_job(check=budget)
        except BaseException as error:
            construction = error
            raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout, (OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc = subprocess.Popen([c.BASE, '-I', '-S', '-B', '-X', 'utf8', str(ROOT/SOURCE), '--worker'],
                cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES='', E430_NONCE=nonce),
                stdout=stdout, stderr=stderr, creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:
                budget()
                time.sleep(.1)
        c.require(proc.returncode == 0 and load('CPU_review_v1.json')['status']
                  == 'PASS_E430_COMPLETE23_MODEL_NO_SOLVE', 'Actual complete23 consolidation')
    except BaseException as error:
        errors.append(dict(type=type(error).__name__, message=str(error)))
    finally:
        if construction is not None:
            job = jobs.recover_failed_job(construction)
        if job is not None:
            cleanup = support.cleanup_original(proc, job, closer.close_original_popen_handle,
                lambda stage, error: errors.append(dict(stage=stage, message=str(error))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] \
                or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:
            errors.append(dict(type='CleanupIncomplete'))
    bound = save('CPU_outcome_v1.json', dict(status='PASS_E430_CPU_RESOURCES_CLOSED' if not errors else 'STOP_E430_NO_RETRY',
        errors=errors, owned_cleanup=cleanup, parent_seconds=time.monotonic()-began, new_solves=0, new_GPU_calls=0))
    print(json.dumps(dict(binding=bound, errors=errors)), flush=True)
    return int(bool(errors))


if __name__ == '__main__':
    if sys.argv[1:] == ['--prepare']:
        prepare()
    elif sys.argv[1:] == ['--run']:
        sys.exit(run())
    elif sys.argv[1:] == ['--worker']:
        worker()
    else:
        raise SystemExit('Explicit CPU-only modes')
