# coding: utf-8
"""Prepare the real23-term CPU output derivative with cached physical adjoints."""
from pathlib import Path
import ast
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c

BUILDER = 'assets/prepare_e424_output23_v1.py'
SOURCE = 'assets/build_e424_output23_v1.py'
GEOMETRY = 'assets/composite_output_geometry_e424_v1.py'
NS = 'logs/e424_certificate23_output_cotangent_20261018'
OUT = ROOT/NS
PRE = 'logs/e423_certificate23_information_20261018/'


def read(path):
    return json.loads((ROOT/path).read_bytes())


def load(name):
    return read(NS+'/'+name)


def save(name,value):
    raw = (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    c.require(len(raw) < 24 << 20,'Bounded CPU metadata')
    with (OUT/name).open('xb') as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def prevent_parameter_reads():
    def audit(event,args):
        if event == 'open' and isinstance(args[0],(str,bytes,os.PathLike)):
            c.require(not os.fsdecode(args[0]).lower().endswith(('.bin','.pt','.pth','.tar')),
                      'CPU output-only stage cannot open parameter/model files')
    sys.addaudithook(audit)


def prepare():
    c.framework_free()
    c.require(not OUT.exists(),'Fresh one23-term output-only run')
    prior = read(PRE+'execution_summary_20261018_v1.json')
    scope_binding = prior['next_CPU_scope_binding']
    c.require(c.snapshot(scope_binding['path'])['binding'] == scope_binding,'Accepted CPU23 output-only scope')
    req = read(scope_binding['path'])
    old_plan = read(PRE+'CPU_plan_v1.json')
    paths = dict(prior=PRE+'execution_summary_20261018_v1.json',scope=scope_binding['path'])
    for role,key in [('packet','composite_packet_binding'),('bank','bank_binding'),('contract','original_contract_binding'),
                     ('original_protocol','original_reference_scope_binding'),('information','independent_information_binding'),
                     ('eye','eye_witness_binding'),('registry','existing22_registry_binding')]:
        bound = req[key]
        c.require(c.snapshot(bound['path'])['binding'] == bound,'Original accepted physical input: '+role)
        paths[role] = bound['path']
    c.require(len(req['original22_capture_bindings']) == 22
              and req['maximum_CPU_output_gradient_evaluations'] == 1 and req['worker_seconds'] == 90,
              'Exactly22 real captures and one CPU-output AD evaluation')
    for j,item in enumerate(req['original22_capture_bindings']):
        bound = item['binding']
        c.require(item['index'] == j and c.snapshot(bound['path'])['binding'] == bound,'Genuine actual22 capture SHA')
        paths['capture%02d'%j] = bound['path']
    model_binding = read(paths['packet'])['original_model_binding']
    c.require(c.snapshot(model_binding['path'])['binding'] == model_binding,'Original full22 physical model')
    paths['model'] = model_binding['path']
    for j,(packet_key,seed_binding,review_path) in enumerate(zip(('old_packet','new_packet'),req['old_output_seed_bindings'],
            ('logs/e400_composite_output_cotangent_20261018/CPU_review_v1.json',
             'logs/e412_certificate22_output_cotangent_20261018/CPU_review_v1.json'))):
        packet_binding = old_plan['inputs'][packet_key]['binding']
        old_review = read(review_path)
        c.require(c.snapshot(seed_binding['path'])['binding'] == seed_binding
                  and old_review['output_cotangent_binding'] == seed_binding
                  and c.snapshot(packet_binding['path'])['binding'] == packet_binding
                  and c.snapshot(old_review['complete_review_binding']['path'])['binding'] == old_review['complete_review_binding'],
                  'Prior independent physical-cache bindings and complete source review')
        paths['cache_seed%d'%j] = seed_binding['path']
        paths['cache_packet%d'%j] = packet_binding['path']
        paths['cache_review%d'%j] = old_review['complete_review_binding']['path']
    protocol = read(paths['original_protocol'])
    sources = [c.snapshot(path) for path in dict.fromkeys([SOURCE,GEOMETRY,BUILDER,
        'assets/composite_output_geometry_e412_v1.py','assets/worker_platform_cache_e390_v1.py',
        'assets/audit_e376_saved_anchor_fixed_point_v1.py','assets/probe_e376_saved_anchor_fixed_point_v1.py']+list(c.HELPERS))]
    for path in ('utils/rollout_objectives.py','utils/deployment_contract.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py'):
        row = next(row for row in protocol['sources'] if row['binding']['path'] == path)
        c.verify(row)
        sources.append(row)
    for row in old_plan['sources']+old_plan['protected']:
        c.verify(row)
    numeric = req['inherited_numeric_limits']
    original_numeric = read('logs/e412_certificate22_output_cotangent_20261018/CPU_plan_v1.json')
    c.require(all(original_numeric[key] == value for key,value in numeric.items()),'Original inherited numeric limits unchanged')
    OUT.mkdir()
    from assets.worker_platform_cache_e390_v1 import collect
    save('platform_metadata_v1.json',dict(actual_metadata=collect()))
    save('CPU_plan_v1.json',dict(status='FROZEN_E424_SINGLE23_TERM_OUTPUT_AD_22_REAL_JVPS',
        inputs={key:c.snapshot(path) for key,path in paths.items()},sources=sources,protected=old_plan['protected'],
        worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2 << 30,output_bytes=32 << 20,
        maximum_CPU_autograd_calls=1,independent_analytic_primitive_formulas=23,cached_primitive_adjoints=19,
        uncached_energy_adjoints=3,independent_raw_coordinate_adjoints=1,actual_LP_calls=0,new_network_VJPs=0,
        new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,
        scientific_tolerance=0,automatic_retries=0,training_authorized=False,sealed_holdout_authorized=False,
        scope=req['scope'],**numeric))
    _,jobs,closer,support = c.helpers()
    job = proc = construction = cleanup = None
    errors = []
    began = time.monotonic()
    def budget():
        c.require(time.monotonic()-began < 45 and not (OUT/'STOP.json').exists(),'Preflight parent45/STOP')
        if job is not None:
            members = job.members()
            c.require(len(members) <= 1 and sum(row['rss_bytes'] for row in members.values()) < 2 << 30,'One CPU preflight/2GiB')
    try:
        try:
            job = jobs.create_owned_job(check=budget)
        except BaseException as error:
            construction = error
            raise
        with (OUT/'preflight_stdout.txt').open('xb') as out,(OUT/'preflight_stderr.txt').open('xb') as err:
            proc = subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--preflight'],cwd=ROOT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:
                budget()
                time.sleep(.1)
        c.require(proc.returncode == 0,'Actual23 primitives/22 captures/cache/raw-coordinate preflight completed')
    except BaseException as error:
        errors.append(dict(type=type(error).__name__,message=str(error)))
    finally:
        if construction is not None:
            job = jobs.recover_failed_job(construction)
        if job is not None:
            cleanup = support.cleanup_original(proc,job,closer.close_original_popen_handle,
                lambda stage,error:errors.append(dict(stage=stage,message=str(error))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed']
              and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],
              'Original preflight CPU Job/handle physically closed')
    save('preflight_process_v1.json',dict(errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began))
    c.require(not errors,'Real CPU preflight: '+str(errors))
    ready = save('launch_ready_v1.json',dict(status='PASS_E424_REAL23_SCALARS_506_PAIRS_NO_OUTPUT_AD',
        plan_binding=c.snapshot(NS+'/CPU_plan_v1.json')['binding'],preflight_binding=c.snapshot(NS+'/CPU_preflight_v1.json')['binding']))
    print(json.dumps(dict(status='READY_E424_ONE_CPU_OUTPUT_AD',binding=ready)),flush=True)


def preflight():
    c.framework_free()
    prevent_parameter_reads()
    began = time.monotonic()
    plan = load('CPU_plan_v1.json')
    from assets.worker_platform_cache_e390_v1 import install
    install(load('platform_metadata_v1.json')['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    import torch
    import psutil
    from scipy.spatial.transform import Rotation
    from assets.composite_output_geometry_e424_v1 import torch_scalar,analytic_adjoint,load_cache
    torch.set_num_threads(1)
    def budget():
        c.require(time.monotonic()-began < 35 and psutil.Process().memory_info().rss < 2 << 30,'CPU preflight35/2GiB')
        c.require(not torch.cuda.is_initialized() and not any(name.split('.')[0] in ('models','trainers')
                  for name in sys.modules),'No CUDA or network import')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):
        c.verify(row,budget)
    get = lambda key:read(plan['inputs'][key]['binding']['path'])
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(get('original_protocol'),budget)
    packet,model = get('packet'),get('model')
    native = {row['metric']:row for row in get('contract')['native_guard_rows']}
    c.require(len(packet['primitive_terms']) == 23 and len(packet['actual_rounded_coefficient_projected_expectation_exact']) == 22,
              'Actual23 terms and22 measured directions')
    with np.load(ROOT/plan['inputs']['bank']['binding']['path'],allow_pickle=False) as z:
        bank = {key:z[key].copy() for key in z.files}
    captures,first,count = [],None,0
    for j in range(22):
        budget()
        with np.load(ROOT/plan['inputs']['capture%02d'%j]['binding']['path'],allow_pickle=False) as z:
            primal = {key:z[key].copy() for key in z.files if key.startswith('primal_')}
            v = z['tangent_committed'].copy()
        if first is None:
            first = primal
        c.require(len(primal) == 13 and set(primal) == set(first) and v.shape == (1,60,192)
                  and v.dtype == np.float64 and np.isfinite(v).all(),'Original22 capture dimensions/types')
        for key,value in first.items():
            c.require(primal[key].dtype == value.dtype and primal[key].shape == value.shape
                      and primal[key].tobytes() == value.tobytes(),'All286 original primal arrays bit-identical')
            count += 1
        captures.append(v)
    y,truth = first['primal_committed'],bank['gt_normalized'][0,:60][None].astype(np.float64)
    cache = load_cache(np,y,packet,plan,ROOT,read,budget,c.require)
    with torch.no_grad():
        scalar,values = torch_scalar(torch,torch.from_numpy(y),torch.from_numpy(truth),bank,packet,native,budget)
    c.require(not scalar.requires_grad and not values.requires_grad,'No differentiated graph in preflight')
    analytic = analytic_adjoint(np,Rotation,y,truth,bank,packet,native,budget,c.require,cache=cache)
    c.require(analytic['primitive_cotangents'].shape == (23,1,60,192),'Complete actual independent23 primitive adjoints')
    checks = []
    for i,term in enumerate(packet['primitive_terms']):
        expected = model['primitive_rows'][term['primitive_index']]['base']
        limit = plan['value_abs']+plan['value_rel']*abs(expected)
        c.require(max(abs(float(values[i])-expected),abs(float(analytic['primitive_values'][i])-expected)) <= limit,
                  'All original23 physical scalar values')
        for j,v in enumerate(captures):
            observed = float(analytic['primitive_cotangents'][i].reshape(-1)@v.reshape(-1))
            want = term['original22_primitive_response'][j]
            tolerance = plan['primitive_slope_abs']+plan['primitive_slope_rel']*abs(want)
            c.require(abs(observed-want) <= tolerance,'All506 real analytic primitive/JVP pairs')
            checks.append(dict(term_index=i,direction_index=j,absolute_error=abs(observed-want),numeric_limit=tolerance))
    eye = get('eye')
    c.require(float(analytic['composite_cotangent'].reshape(-1)[1110]).hex()
              == float(eye['new_machine_scalar_output_component_float']).hex(),'Actual analytic eye component matches independent structural witness')
    budget()
    bound = save('CPU_preflight_v1.json',dict(status='PASS_E424_REAL23_SCALARS_506_PAIRS_CACHE_AND_EYE_NO_AD',
        CPU_seconds=time.monotonic()-began,CPU_RSS_bytes=psutil.Process().memory_info().rss,
        original_primal_arrays=count,primitive_values_checked=23,analytic_pairs_checked=506,pairs=checks,
        primitive_origins=analytic['primitive_origins'],cached_primitive_count=19,uncached_energy_count=3,
        raw_coordinate_count=1,analytic_eye_component=float(analytic['composite_cotangent'].reshape(-1)[1110]),
        output_autograd_calls=0,new_network_VJPs=0,new_GPU_calls=0,parameter_file_opens_forbidden=True,
        original_limits_unchanged=True))
    print(json.dumps(dict(binding=bound,output_autograd_calls=0)),flush=True)


def build():
    c.framework_free()
    old_plan = read('logs/e412_certificate22_output_cotangent_20261018/CPU_plan_v1.json')
    for row in old_plan['sources']:
        c.verify(row)
    old = (ROOT/'assets/build_e412_output22_v1.py').read_text('utf8')
    tree = ast.parse(old)
    node = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name == 'worker')
    worker = ast.get_source_segment(old,node).replace('32 << 21','32 << 20')
    replacements = {
        'original21_primitive_response':'original22_primitive_response',
        'original22_primitive_value_checks':'original23_primitive_value_checks',
        'independent462_primitive_direction_checks':'independent506_primitive_direction_checks',
        'original21_real_JVP_pairings':'original22_real_JVP_pairings',
        'all_coordinates_primitives_and21_real_JVP_review_v1.json':'all_coordinates_primitives_and22_real_JVP_review_v1.json'}
    def labels(text):
        for a,b in replacements.items():
            text = text.replace(a,b)
        return text
    class Dimensions(ast.NodeTransformer):
        def visit_keyword(self,node):
            if node.arg is not None:
                node.arg = labels(node.arg)
            return self.generic_visit(node)
        def visit_Constant(self,node):
            if type(node.value) is int and node.value in (21,22):
                return ast.copy_location(ast.Constant(value={21:22,22:23}[node.value]),node)
            if isinstance(node.value,str):
                return ast.copy_location(ast.Constant(value=labels(node.value)),node)
            return node
    worker = ast.unparse(ast.fix_missing_locations(Dimensions().visit(ast.parse(worker))))
    worker = worker.replace('from assets.composite_output_geometry_e412_v1 import torch_scalar, analytic_adjoint',
                            'from assets.composite_output_geometry_e424_v1 import torch_scalar, analytic_adjoint, load_cache')
    marker = '    leaf = torch.from_numpy(anchor.copy()).requires_grad_(True)'
    c.require(worker.count(marker) == 1,'Unique actual output-leaf boundary')
    worker = worker.replace(marker,'    cache = load_cache(np, anchor, packet, plan, ROOT, read, budget, c.require)\n'+marker)
    call = 'analytic_adjoint(np, Rotation, anchor, truth, bank, packet, native, budget, c.require)'
    c.require(worker.count(call) == 1,'Unique actual independent adjoint boundary')
    worker = worker.replace(call,call[:-1]+', cache=cache)')
    marker = "    aq = independent['composite_cotangent']"
    worker = worker.replace(marker,
        "    save('actual_primitive_cache_reuse_v1.json', dict(primitive_origins=independent['primitive_origins'], cached_primitive_count=19, uncached_energy_count=3, raw_coordinate_count=1))\n"
        "    eye = get('eye')\n"
        "    c.require(float(q.reshape(-1)[1110]).hex() == float(independent['composite_cotangent'].reshape(-1)[1110]).hex() == float(eye['new_machine_scalar_output_component_float']).hex(), 'Actual output AD eye derivative matches structural witness exactly')\n"+marker)
    worker = worker.replace('    began = time.monotonic()', '    prevent_parameter_reads()\n    began = time.monotonic()',1)
    header = old[:old.index('def prepare():')]
    runner = old[old.index('def run():'):]
    source = header+'\nfrom assets.prepare_e424_output23_v1 import prepare, preflight, prevent_parameter_reads\n\n'+worker+'\n\n'+runner
    source = source.replace('assets/build_e412_output22_v1.py',SOURCE)
    source = source.replace('assets/composite_output_geometry_e412_v1.py',GEOMETRY)
    source = source.replace('logs/e412_certificate22_output_cotangent_20261018',NS)
    source = source.replace('E412','E424')
    source_tree = ast.parse(source)
    calls = [node for node in ast.walk(source_tree) if isinstance(node,ast.Call)
             and ast.unparse(node.func) == 'torch.autograd.grad']
    c.require(len(calls) == 1 and 'original21_primitive_response' not in source
              and 'independent506_primitive_direction_checks' in source,
              'Exactly one output-AD call and complete actual22/23 field adaptation')
    with (ROOT/SOURCE).open('x',encoding='utf8',newline='\n') as handle:
        handle.write(source)
    prepare()


if __name__ == '__main__':
    build()
