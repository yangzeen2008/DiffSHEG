"""Preserve E466 startup failure and prepare, never run, corrected E468.

The two bounded CPU subprocesses exercise actual isolated Python dependency
bootstrap statements, not model/rollout callbacks or a second parameter point.
"""
from pathlib import Path
import ast, copy, json, os, subprocess, sys, time

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed

NS = 'logs/e467_gpu_worker_bootstrap_fix_20261019'
OUT = ROOT / NS
SOURCE = 'assets/prepare_e467_gpu_bootstrap_fix_v1.py'
OLD = 'assets/execute_e466_real_fixed_point_v1.py'
NEW = 'assets/execute_e468_real_fixed_point_v1.py'
PREVIOUS = 'logs/e465_parameter_readiness_open_fix_20261019'
FAILED = 'logs/e466_real_fixed_point_20261019'


def read(path):
    return json.loads((ROOT / path).read_bytes())


def save(name, value):
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf8')
    with (OUT / name).open('xb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return c.snapshot(NS + '/' + name)['binding']


def bootstrap_statements(source):
    tree = ast.parse((ROOT / source).read_bytes())
    worker = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'gpu_worker')
    start = next(i for i, n in enumerate(worker.body)
                 if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                 and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == 'addaudithook')
    stop = next(i for i, n in enumerate(worker.body)
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'proc' for t in n.targets))
    return ast.Module(body=worker.body[start:stop], type_ignores=[])


def probe(which):
    """Exact original bootstrap statements in the same -I -S interpreter."""
    began = time.monotonic()
    c.framework_free()
    plan = read(PREVIOUS + '/prepared_real_fixed_point_execution_plan_v1.json')
    source = OLD if which == 'old' else NEW
    # Guard original model/data/map contents even if a future import changes.
    catalog = read(plan['direction_catalog_binding']['path'])
    protocol = read(plan['original_runtime_protocol_binding']['path'])
    blocked = {str((ROOT / r['binding']['path']).resolve()).casefold()
               for r in protocol['materials']}
    blocked.update(str((ROOT / r['raw_gradient']['binding']['path']).resolve()).casefold()
                   for r in catalog['directions'])
    material_reads = []

    def audit(event, args):
        if event == 'subprocess.Popen':
            raise RuntimeError('CPU bootstrap probe cannot create children')
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            name = str(Path(os.fsdecode(args[0])).resolve()).casefold()
            if name in blocked:
                material_reads.append(name)
                raise RuntimeError('CPU bootstrap probe cannot open original model/data/map contents')

    sys.addaudithook(audit)
    namespace = dict(plan=plan, read=read, require=c.require, ROOT=ROOT, sys=sys)
    # Extract only bootstrap statements; no arm() substitution or model mock.
    exec(compile(bootstrap_statements(source), source + ':actual-bootstrap-only', 'exec'), namespace)
    if which == 'old':
        raise RuntimeError('Old bootstrap unexpectedly reached psutil import')
    import psutil
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    import importlib
    # These are real helper modules; importing them does not call a model.
    importlib.import_module('assets.fixed_parameter_combination_e466_v1')
    importlib.import_module('assets.current28_native_gate_e375_v1')
    importlib.import_module('assets.saved_output_proxy_e433_v1')
    c.require(Path(psutil.__file__).is_relative_to(ROOT / '.venv/Lib/site-packages'), 'Real project psutil resolved')
    c.require(str(torch.__version__) == '2.1.0+cu121' and not torch.cuda.is_initialized(), 'Original Torch imported without CUDA initialization')
    c.require(not material_reads and not any(n.split('.')[0] in ('models', 'datasets', 'trainers') for n in sys.modules), 'No model/data/trainer or original material contents')
    print(json.dumps(dict(status='PASS_REAL_ISOLATED_FIXED_BOOTSTRAP_CPU_IMPORTS_ONLY',
        source_binding=c.snapshot(source)['binding'], psutil_path=psutil.__file__,
        versions=dict(psutil=psutil.__version__, numpy=np.__version__, torch=str(torch.__version__)),
        helper_imports_completed=True, CUDA_initialized=False, model_imported=False,
        original_material_reads=material_reads, actual_GPU_worker_executed=False,
        new_parameter_points=0, new_model_calls=0, new_optimizer_updates=0,
        seconds=time.monotonic()-began)), flush=True)


def main():
    c.framework_free()
    c.require(not OUT.exists() and not (ROOT / NEW).exists(), 'Fresh CPU-only repair namespace')
    old_scope = read(PREVIOUS + '/next_one_GPU_fixed_parameter_forward_scope_v1.json')
    old_plan = read(PREVIOUS + '/prepared_real_fixed_point_execution_plan_v1.json')
    for rows in (old_plan['sources'], old_plan['protected'], old_plan['small_inputs']):
        for row in rows:
            c.verify(row)
    outcome = read(FAILED + '/actual_outcome_v1.json')
    gpu = read(FAILED + '/GPU_owned_phase_outcome_v1.json')
    stderr = (ROOT / FAILED / 'GPU_stderr.txt').read_text('utf8')
    c.require(outcome['status'] == 'STOP_ONE_REAL_PARAMETER_POINT_NO_AUTOMATIC_RETRY'
              and outcome['actual_point_passed'] is None and closed(gpu['owned_cleanup'])
              and gpu['resources_closed'] and not gpu['owned_cleanup']['failure_facts'], 'Original failed attempt remains failed and native resources closed')
    c.require("ModuleNotFoundError: No module named 'psutil'" in stderr
              and not (ROOT / FAILED / 'fixed_parameter_construction_receipt_v1.json').exists()
              and not (ROOT / FAILED / 'candidate_output_capture_v1.json').exists(), 'Actual failure before candidate construction/output')
    old = (ROOT / OLD).read_text('utf8')
    fixed = old.replace('execute_e466_real_fixed_point_v1.py', 'execute_e468_real_fixed_point_v1.py')
    fixed = fixed.replace('logs/e466_real_fixed_point_20261019', 'logs/e468_real_fixed_point_20261019')
    fixed = fixed.replace(PREVIOUS, NS).replace('E466_NONCE', 'E468_NONCE').replace('E466_PHASE', 'E468_PHASE')
    needle = "    import psutil\n    proc=psutil.Process()"
    c.require(fixed.count(needle) == 1, 'One exact early dependency import site')
    fixed = fixed.replace(needle, "    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))\n" + needle, 1)
    compile(fixed, NEW, 'exec')
    # The only scientific worker-body change is adding the real dependency path
    # before psutil. Remove that statement and compare complete AST bodies.
    old_tree, new_tree = ast.parse(old), ast.parse(fixed)
    old_funcs = {n.name:n for n in old_tree.body if isinstance(n, ast.FunctionDef)}
    new_funcs = {n.name:n for n in new_tree.body if isinstance(n, ast.FunctionDef)}
    old_gpu, new_gpu = copy.deepcopy(old_funcs['gpu_worker']), copy.deepcopy(new_funcs['gpu_worker'])
    inserted = next(i for i,n in enumerate(new_gpu.body)
                    if isinstance(n, ast.Import) and any(a.name == 'psutil' for a in n.names)) - 1
    stmt = new_gpu.body.pop(inserted)
    c.require(ast.dump(old_gpu) == ast.dump(new_gpu) and isinstance(stmt, ast.Expr), 'Whole GPU body identical after removing sole path bootstrap fix')
    c.require(ast.dump(old_funcs['cpu_worker']) == ast.dump(new_funcs['cpu_worker'])
              and ast.dump(old_funcs['owned_phase']) == ast.dump(new_funcs['owned_phase']).replace('E468_NONCE','E466_NONCE').replace('E468_PHASE','E466_PHASE')
              and ast.dump(old_funcs['run']) == ast.dump(new_funcs['run']), 'CPU gates, owner budgets, stop/cleanup and no-retry logic unchanged')
    OUT.mkdir()
    with (ROOT / NEW).open('x', encoding='utf8', newline='\n') as f:
        f.write(fixed)
    failure_bindings = [c.snapshot(p.relative_to(ROOT).as_posix()) for p in sorted((ROOT / FAILED).iterdir()) if p.is_file()]
    stop = save('E466_actual_startup_stop_readback_v1.json', dict(
        status='E466_FAILED_BEFORE_FIRST_GPU_OR_MODEL_CALL', failed_attempt_files=failure_bindings,
        exact_exception="ModuleNotFoundError: No module named 'psutil'", source_line=30,
        cause='-I -S excludes site packages; psutil imported before project site-packages insertion',
        original_job_process_and_physical_handles_closed=True, worker_seconds=gpu['phase_seconds'],
        attempt_consumed=True, actual_parameter_points_constructed=0, actual_model_calls=0,
        CUDA_initialization_reached=False, CPU_quality_review_started=False,
        original_failed_source_preserved=True, automatic_actual_retries=0))
    probes = []
    for which in ('old', 'fixed'):
        began = time.monotonic()
        result = subprocess.run([c.BASE, '-I', '-S', '-B', '-X', 'utf8', str(ROOT / SOURCE), '--probe', which],
            cwd=ROOT, capture_output=True, text=True, encoding='utf8', timeout=60,
            creationflags=subprocess.CREATE_NO_WINDOW, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
        for stream in ('stdout', 'stderr'):
            with (OUT / (which + '_CPU_bootstrap_' + stream + '.txt')).open('x', encoding='utf8') as f:
                f.write(getattr(result, stream))
        if which == 'old':
            c.require(result.returncode != 0 and "ModuleNotFoundError: No module named 'psutil'" in result.stderr, 'Same real isolated interpreter reproduces old startup cause without model')
        else:
            c.require(result.returncode == 0, 'Corrected actual bootstrap and CPU imports succeeded: ' + result.stderr)
            report = json.loads(result.stdout)
            c.require(not report['CUDA_initialized'] and report['new_model_calls'] == 0 and report['new_parameter_points'] == 0, 'CPU-only import validation, not real-point retry')
        probes.append(dict(kind=which, returncode=result.returncode, seconds=time.monotonic()-began,
            stdout_binding=c.snapshot(NS+'/'+which+'_CPU_bootstrap_stdout.txt')['binding'],
            stderr_binding=c.snapshot(NS+'/'+which+'_CPU_bootstrap_stderr.txt')['binding']))
    tested = save('CPU_actual_isolated_bootstrap_review_v1.json', dict(
        status='PASS_OLD_FAILURE_REPRODUCED_FIXED_REAL_IMPORTS_PASS_CPU_ONLY', probes=probes,
        runtime_interpreter=c.BASE, flags=['-I','-S','-B','-X','utf8'], executor_binding=c.snapshot(NEW)['binding'],
        bootstrap_only=True, complete_GPU_worker_runtime_tested=False, complete_CPU_review_runtime_tested=False,
        all_scientific_worker_logic_unchanged=True, new_parameter_points=0, new_GPU_calls=0,
        new_optimizer_updates=0, automatic_actual_retries=0))
    plan = copy.deepcopy(old_plan)
    plan['sources'] += [c.snapshot(NEW), c.snapshot(SOURCE)]
    plan['small_inputs'] += failure_bindings + [c.snapshot(stop['path']), c.snapshot(tested['path'])]
    staged = save('prepared_real_fixed_point_execution_plan_v1.json', plan)
    scope = copy.deepcopy(old_scope)
    scope.update(status='PREPARED_E468_BOOTSTRAP_FIXED_ONE_REAL_POINT_NOT_RUN',
        prepared_execution_plan_binding=staged, executor_binding=c.snapshot(NEW)['binding'],
        previous_failed_attempt_binding=c.snapshot(FAILED+'/actual_outcome_v1.json')['binding'],
        previous_actual_stop_readback_binding=stop, CPU_bootstrap_test_binding=tested,
        scope=old_scope['scope'].replace('E466', 'E468').replace('Current E465', 'Current E467') +
        ' E466 consumed its attempt and stopped before psutil import; preserve that failure. E467 only fixes dependency bootstrap and exercises real CPU imports. Do not automatically launch E468 from this preparation or retry E466. Resume a separately named actual attempt only upon fresh user direction, keeping the original no-automatic-retry rule; no new minute authorization needed.')
    future = save('next_one_GPU_fixed_parameter_forward_scope_v1.json', scope)
    for rows in (plan['sources'], plan['protected'], plan['small_inputs']):
        for row in rows:
            c.verify(row)
    c.require(not (ROOT/'logs/e468_real_fixed_point_20261019').exists(), 'Preparation must not launch any new real point')
    save('preparation_summary_v1.json', dict(status='E467_CPU_BOOTSTRAP_REPAIR_AND_UNEXECUTED_E468_PREPARED',
        E466_stop_binding=stop, CPU_probe_binding=tested, next_scope_binding=future,
        old_failed_attempt_unchanged=True, actual_parameter_points=0, actual_GPU_calls=0,
        actual_GPU_runtime_exercised=False, automatic_actual_retry_performed=False,
        real_quality='147/173_NOT_REEVALUATED'))
    print(json.dumps(dict(status='E467_PREPARED_NOT_EXECUTED', next_scope_binding=future)), flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--probe':
        probe(sys.argv[2])
    elif sys.argv[1:] == ['--prepare']:
        main()
    else:
        raise SystemExit('Use --prepare for CPU-only preparation; no GPU execution entry here')
