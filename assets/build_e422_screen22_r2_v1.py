# coding: utf-8
"""Adapt the admitted bounded screen to actual22 columns; preserve solver rules."""
from pathlib import Path
from decimal import Decimal
import ast
import importlib
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c

BUILDER = 'assets/build_e422_screen22_r2_v1.py'
SOURCE = 'assets/assess_e422_screen22_r2_v1.py'
CERT = 'assets/certificate_exact_e422_r2_v1.py'
EXACT = 'assets/retained_screen_exact_e422_r2_v1.py'
NS = 'logs/e422_retained_screen22_20261018_r2'
OUT = ROOT / NS
PRE = 'logs/e421_complete_affine22_20261018/'


def read(path):
    return json.loads((ROOT/path).read_bytes())


def load(name):
    return read(NS+'/'+name)


def save(name, value):
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    c.require(len(raw) < 24 << 20, 'Bounded CPU JSON')
    with (OUT/name).open('xb') as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def preflight():
    c.framework_free()
    began = time.monotonic()
    plan = load('CPU_plan_v1.json')
    from assets.worker_platform_cache_e390_v1 import install
    install(load('platform_metadata_v1.json')['actual_metadata'], c.require)
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, str(ROOT/'.venv/Lib/site-packages'))
    import builtins
    import symtable
    import numpy as np
    certificate = importlib.import_module('assets.certificate_exact_e422_r2_v1')
    screen = importlib.import_module('assets.retained_screen_exact_e422_r2_v1')
    missing = []
    for module in (certificate, screen):
        def visit(table):
            for symbol in table.get_symbols():
                if symbol.is_global() and symbol.is_referenced() and symbol.get_name() not in module.__dict__ \
                        and not hasattr(builtins, symbol.get_name()):
                    missing.append(symbol.get_name())
            for child in table.get_children():
                visit(child)
        visit(symtable.symtable(Path(module.__file__).read_text('utf8'), module.__file__, 'exec'))
    c.require(not missing, 'Complete exact helper dependencies: '+str(missing))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):
        c.verify(row)
    get = lambda key: read(plan['inputs'][key]['binding']['path'])
    model, subset, old, projection = get('model'), get('subset'), get('old_certificate'), get('old_projection')
    kept = subset['retained_side_indices']
    with np.load(ROOT/plan['inputs']['arrays']['binding']['path'], allow_pickle=False) as z:
        C, A, base = z['conjunctive_matrix'][kept].copy(), z['primitive_response'].copy(), z['primitive_base'].copy()
    c.require(C.shape == (9086,22) and A.shape == (5985,22) and len(model['direction_order']) == 22,
              'Actual full22 dimensions')
    rhs = [model['conjunctive_rhs_exact'][side] for side in kept]
    positions = {side: i for i, side in enumerate(kept)}
    old_real = dict(support=[positions[side] for side in old['original_side_indices']], multipliers=old['multipliers'])
    def budget():
        c.require(time.monotonic()-began < 35 and not (OUT/'STOP.json').exists(), 'Real CPU preflight35/STOP')
    failed = certificate.verify_certificate(C, rhs, old_real, budget)
    c.require(failed['status'] == 'EXACT_CERTIFICATE_NOT_VALID'
              and not failed['all22_weighted_normals_exactly_zero']
              and failed['normalization_exact'] and failed['nonnegative'], 'Real old22-term certificate invalid in22 columns')
    reconstructed = certificate.reconstruct(C, rhs, old_real['support'], budget)
    c.require(reconstructed['status'] == 'UNRECONSTRUCTED_INCONSISTENT_EXACT_SUPPORT',
              'Actual old support has no normalized null vector across all22 coordinates')
    entry = sum((certificate.unpack(y)*certificate.F(float(C[i,21]))
                 for i,y in zip(old_real['support'],old_real['multipliers'])), certificate.F(0))
    c.require(entry == certificate.unpack(projection['exact_certificate_new_entry']) != 0,
              'Actual22nd column explicitly observed')
    baseline = screen.verify_returned_screen(base, A, model, kept, np.zeros(22), budget)
    c.require(baseline['all_retained_sides_checked'] and baseline['all7_OR_groups_checked']
              and baseline['all13680_OR_alternatives_checked'] and baseline['scientific_tolerance'] == 0,
              'Exact22 verifier exercised on original anchor, no new parameter point')
    c.require(not any(name.split('.')[0] in ('scipy', 'torch', 'models', 'datasets', 'trainers')
                      for name in sys.modules), 'Preflight did not import model or solver')
    budget()
    binding = save('CPU_preflight_v1.json', dict(status='PASS_REAL22_MATRIX_CERTIFICATE_AND_ORIGINAL_ANCHOR_REPLAY',
        actual_retained_shape=list(C.shape), actual_primitive_shape=list(A.shape),
        old_certificate_result=failed, old_actual_support_reconstruction=reconstructed,
        original_anchor_exact22_review=baseline, actual_new_column_projection_float=float(entry),
        unresolved_globals=missing, maximum_future_certificate_support=23,
        CPU_seconds=time.monotonic()-began, LP_calls=0, new_parameter_points=0, new_GPU_calls=0))
    print(json.dumps(dict(binding=binding, LP_calls=0)), flush=True)


def prepare():
    c.framework_free()
    c.require(not OUT.exists(), 'Fresh accepted22-variable screen')
    prior = read(PRE+'execution_summary_20261018_v1.json')
    scope_binding = prior['next_CPU_scope_binding']
    c.require(c.snapshot(scope_binding['path'])['binding'] == scope_binding
              and prior['feasibility_status'] == 'NOT_ASSESSED', 'Accepted CPU-only screen scope')
    req, consolidation = read(scope_binding['path']), read(PRE+'CPU_plan_v1.json')
    original_scope = read(req['original21_scope_binding']['path'])
    solver_binding = original_scope['original_solver_plan_binding']
    c.require(c.snapshot(solver_binding['path'])['binding'] == solver_binding, 'Frozen original solver plan')
    solver = read(solver_binding['path'])
    c.require(req['coefficient_count'] == 22 and req['retained_sides'] == 9086
              and req['maximum_LP_calls'] == 2 and req['per_LP_seconds'] == 25
              and req['worker_seconds'] == 90
              and req['solver_method'] == solver['solver_method']
              and req['solver_options'] == solver['solver_options'], 'Same fixed method/options and bounded22 scope')
    for key in ('model_binding', 'arrays_binding', 'subset_binding', 'original21_scope_binding'):
        bound = req[key]
        c.require(c.snapshot(bound['path'])['binding'] == bound, 'Fixed input binding: '+key)
    paths = dict(prior=PRE+'execution_summary_20261018_v1.json', requirements=scope_binding['path'],
        model=req['model_binding']['path'], arrays=req['arrays_binding']['path'], subset=req['subset_binding']['path'],
        old_certificate=consolidation['inputs']['certificate']['binding']['path'],
        old_projection=consolidation['inputs']['projection']['binding']['path'],
        independent_model=prior['independent_review_binding']['path'])
    for key, row in solver['inputs'].items():
        if key.startswith('solver_'):
            c.verify(row)
            paths[key] = row['binding']['path']
    for row in consolidation['sources']+consolidation['protected']:
        c.verify(row)
    OUT.mkdir()
    from assets.worker_platform_cache_e390_v1 import collect
    save('platform_metadata_v1.json', dict(actual_metadata=collect()))
    sources = [c.snapshot(path) for path in dict.fromkeys([SOURCE, BUILDER, CERT, EXACT,
        'assets/worker_platform_cache_e390_v1.py']+list(c.HELPERS))]
    save('CPU_plan_v1.json', dict(status='FROZEN_E422_SAME9086_SCREEN22_COEFFICIENTS',
        inputs={key:c.snapshot(path) for key,path in paths.items()}, sources=sources,
        protected=consolidation['protected'], worker_seconds=90, parent_seconds=110,
        CPU_RSS_bytes=2 << 30, output_bytes=32 << 20, coefficient_count=22,
        maximum_LP_calls=2, per_LP_seconds=25, maximum_certificate_support=23,
        automatic_retries=0, direct_human_reply='按方案继续推进主线',
        solver_method=req['solver_method'], solver_options=req['solver_options'], primary=req['scope'],
        scientific_tolerance=0, new_GPU_calls=0, new_model_calls=0, new_network_calls=0,
        new_parameter_points=0, new_updates=0, training_authorized=False,
        sealed_holdout_authorized=False, no_automatic_followup_solve_point_GPU_or_training=True))
    _, jobs, closer, support = c.helpers()
    job = proc = construction = cleanup = None
    errors = []
    began = time.monotonic()
    def budget():
        c.require(time.monotonic()-began < 45 and not (OUT/'STOP.json').exists(), 'Preflight parent45/STOP')
        if job is not None:
            members = job.members()
            c.require(len(members) <= 1 and sum(x['rss_bytes'] for x in members.values()) < 2 << 30,
                      'One actual CPU preflight/2GiB')
    try:
        try:
            job = jobs.create_owned_job(check=budget)
        except BaseException as error:
            construction = error
            raise
        with (OUT/'preflight_stdout.txt').open('xb') as out, (OUT/'preflight_stderr.txt').open('xb') as err:
            proc = subprocess.Popen([c.BASE, '-I', '-S', '-B', '-X', 'utf8', str(ROOT/SOURCE), '--preflight'],
                cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdout=out, stderr=err, creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:
                budget()
                time.sleep(.1)
        c.require(proc.returncode == 0, 'Actual22 matrix preflight complete')
    except BaseException as error:
        errors.append(dict(type=type(error).__name__, message=str(error)))
    finally:
        if construction is not None:
            job = jobs.recover_failed_job(construction)
        if job is not None:
            cleanup = support.cleanup_original(proc,job,closer.close_original_popen_handle,
                lambda stage,error:errors.append(dict(stage=stage,message=str(error))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed']
              and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],
              'Actual preflight original Job/handle closed')
    save('preflight_process_v1.json', dict(errors=errors, owned_cleanup=cleanup, parent_seconds=time.monotonic()-began))
    c.require(not errors, 'Complete real22 preflight: '+str(errors))
    ready = save('launch_ready_v1.json', dict(status='PASS_REAL22_PREFLIGHT_NO_LP_RUN',
        plan_binding=c.snapshot(NS+'/CPU_plan_v1.json')['binding'],
        preflight_binding=c.snapshot(NS+'/CPU_preflight_v1.json')['binding']))
    print(json.dumps(dict(status='READY_E422_SAME_SCREEN22_VARIABLES', binding=ready)), flush=True)


def build():
    c.framework_free()
    original = read('logs/e410_retained_screen21_20261018_r2/CPU_plan_v1.json')
    for row in original['sources']:
        c.verify(row)
    class Dimensions(ast.NodeTransformer):
        def visit_keyword(self,node):
            if node.arg == 'all21_weighted_normals_exactly_zero':
                node.arg = 'all22_weighted_normals_exactly_zero'
            return self.generic_visit(node)
        def visit_Constant(self,node):
            if type(node.value) is int and node.value in (21,22):
                return ast.copy_location(ast.Constant(value={21:22,22:23}[node.value]),node)
            if isinstance(node.value,str):
                return ast.copy_location(ast.Constant(value=node.value.replace('all21_weighted_normals_exactly_zero',
                    'all22_weighted_normals_exactly_zero').replace('actual21','actual22').replace('All21','All22')),node)
            return node
    for oldpath, newpath in [('assets/certificate_exact_e410_r2_v1.py',CERT),
                             ('assets/retained_screen_exact_e410_v1.py',EXACT)]:
        tree = Dimensions().visit(ast.parse((ROOT/oldpath).read_bytes()))
        source = '# coding: utf-8\n'+ast.unparse(ast.fix_missing_locations(tree))+'\n'
        if newpath == CERT:
            c.require('all22_weighted_normals_exactly_zero=zero' in source
                      and 'all21_weighted_normals_exactly_zero' not in source,
                      'Actual returned keyword and consumed22 field both adapted')
        with (ROOT/newpath).open('x',encoding='utf8',newline='\n') as handle:
            handle.write(source)
    old = (ROOT/'assets/assess_e410_screen21_r2_v1.py').read_text('utf8')
    tree = ast.parse(old)
    worker = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name == 'worker')
    worker_source = ast.get_source_segment(old,worker)
    c.require('32 << 21' in worker_source, 'Known historical output-cap dimension artefact')
    worker_source = worker_source.replace('32 << 21','32 << 20')
    worker_tree = Dimensions().visit(ast.parse(worker_source))
    worker_source = ast.unparse(ast.fix_missing_locations(worker_tree))
    header = old[:old.index('def prepare():')]
    runner = old[old.index('def run():'):]
    source = header+'\nfrom assets.build_e422_screen22_r2_v1 import prepare, preflight\n\n'+worker_source+'\n\n'+runner
    source = source.replace('assets/assess_e410_screen21_r2_v1.py',SOURCE)
    source = source.replace('assets/retained_screen_exact_e410_v1.py',EXACT)
    source = source.replace('logs/e410_retained_screen21_20261018_r2',NS)
    source = source.replace('from assets.certificate_exact_e410_r2_v1 import reconstruct',
                            'from assets.certificate_exact_e422_r2_v1 import reconstruct')
    source = source.replace('from assets.retained_screen_exact_e410_v1 import verify_returned_screen',
                            'from assets.retained_screen_exact_e422_r2_v1 import verify_returned_screen')
    source = source.replace('E410','E422').replace('Frozen actual21 preflight','Frozen actual22 preflight')
    ast.parse(source)
    with (ROOT/SOURCE).open('x',encoding='utf8',newline='\n') as handle:
        handle.write(source)
    prepare()


if __name__ == '__main__':
    build()
