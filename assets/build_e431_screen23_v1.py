# coding: utf-8
"""Build the actual23-column bounded CPU screen from the admitted22-column path."""
from pathlib import Path
from decimal import Decimal
import ast,importlib,json,os,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
BUILDER='assets/build_e431_screen23_v1.py';SOURCE='assets/assess_e431_screen23_v1.py'
CERT='assets/certificate_exact_e431_v1.py';EXACT='assets/retained_screen_exact_e431_v1.py'
FINAL='assets/finalize_e431_screen23_v1.py'
NS='logs/e431_retained_screen23_20261018';OUT=ROOT/NS;PRE='logs/e430_complete_affine23_20261018/'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded CPU metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def rename(text):
    replacements={'logs/e422_retained_screen22_20261018_r2':NS,'logs/e421_complete_affine22_20261018/':PRE,
        'build_e422_screen22_r2_v1':'build_e431_screen23_v1','assess_e422_screen22_r2_v1':'assess_e431_screen23_v1',
        'certificate_exact_e422_r2_v1':'certificate_exact_e431_v1','retained_screen_exact_e422_r2_v1':'retained_screen_exact_e431_v1',
        'E422':'E431','all22_weighted_normals_exactly_zero':'all23_weighted_normals_exactly_zero',
        'original21_scope_binding':'original22_scope_binding','original_anchor_exact22_review':'original_anchor_exact23_review',
        'actual22':'actual23','Actual22':'Actual23','All22':'All23','all22':'all23','full22':'full23',
        'complete22':'complete23','Complete22':'Complete23','SCREEN22':'SCREEN23','MATRIX22':'MATRIX23',
        'EXACT22':'EXACT23','REAL22':'REAL23','22 columns':'23 columns','22-column':'23-column',
        '22-variable':'23-variable','22nd':'23rd','bounded22':'bounded23','COEFFICIENTS22':'COEFFICIENTS23'}
    import re
    pattern='|'.join(re.escape(k) for k in sorted(replacements,key=len,reverse=True))
    return re.sub(pattern,lambda m:replacements[m[0]],text).replace('23nd','23rd').replace('old22-term','old23-term').replace('Exact22 verifier','Exact23 verifier')

class Dimensions(ast.NodeTransformer):
    def visit_Constant(self,node):
        if type(node.value) is int and node.value in (21,22,23):return ast.copy_location(ast.Constant(node.value+1),node)
        if isinstance(node.value,str):return ast.copy_location(ast.Constant(rename(node.value)),node)
        return node
    def visit_keyword(self,node):
        node=self.generic_visit(node)
        if node.arg:node.arg=rename(node.arg)
        return node

def adapt(text):return ast.unparse(ast.fix_missing_locations(Dimensions().visit(ast.parse(rename(text)))))+'\n'

def original_solver_lineage(req):
    """Follow only the frozen original scope links, validating every hop."""
    bound=req['original22_scope_binding'];seen=set();chain=[]
    while True:
        c.require(bound['path'] not in seen and len(seen)<8,'Finite acyclic original solver lineage');seen.add(bound['path'])
        c.require(c.snapshot(bound['path'])['binding']==bound,'Frozen historical solver-scope SHA');chain.append(bound)
        scope=read(bound['path'])
        if 'original_solver_plan_binding' in scope:
            solver_binding=scope['original_solver_plan_binding'];break
        keys=[k for k in ('original22_scope_binding','original21_scope_binding') if k in scope]
        c.require(len(keys)==1,'One explicit original solver lineage link');bound=scope[keys[0]]
    c.require(c.snapshot(solver_binding['path'])['binding']==solver_binding,'Original solver plan SHA')
    return solver_binding,chain

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh same9086/23-variable namespace')
    prior=read(PRE+'execution_summary_20261018_v1.json');sb=prior['next_CPU_scope_binding'];c.require(c.snapshot(sb['path'])['binding']==sb and prior['feasibility_status']=='NOT_ASSESSED','Accepted bounded CPU screen scope')
    req=read(sb['path']);consolidation=read(PRE+'CPU_plan_v1.json');solver_binding,chain=original_solver_lineage(req);solver=read(solver_binding['path'])
    c.require(req['coefficient_count']==23 and req['retained_sides']==9086 and req['maximum_LP_calls']==2 and req['per_LP_seconds']==25 and req['worker_seconds']==90 and req['solver_method']==solver['solver_method'] and req['solver_options']==solver['solver_options'],'Unchanged original method/options, actual23 scope')
    for key in ('model_binding','arrays_binding','subset_binding','original22_scope_binding'):
        b=req[key];c.require(c.snapshot(b['path'])['binding']==b,'Fixed actual input: '+key)
    paths=dict(prior=PRE+'execution_summary_20261018_v1.json',requirements=sb['path'],model=req['model_binding']['path'],arrays=req['arrays_binding']['path'],subset=req['subset_binding']['path'],old_certificate=consolidation['inputs']['certificate']['binding']['path'],old_projection=consolidation['inputs']['projection']['binding']['path'],independent_model=prior['independent_review_binding']['path'],original_solver_plan=solver_binding['path'])
    for j,b in enumerate(chain):paths['solver_scope_lineage_%d'%j]=b['path']
    for key,row in solver['inputs'].items():
        if key.startswith('solver_'):c.verify(row);paths[key]=row['binding']['path']
    for row in consolidation['sources']+consolidation['protected']:c.verify(row)
    OUT.mkdir()
    from assets.worker_platform_cache_e390_v1 import collect
    save('platform_metadata_v1.json',dict(actual_metadata=collect()))
    sources=[c.snapshot(path) for path in dict.fromkeys([SOURCE,BUILDER,CERT,EXACT,FINAL,'assets/worker_platform_cache_e390_v1.py']+list(c.HELPERS))]
    save('CPU_plan_v1.json',dict(status='FROZEN_E431_SAME9086_SCREEN23_COEFFICIENTS',inputs={key:c.snapshot(path) for key,path in paths.items()},sources=sources,protected=consolidation['protected'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=32<<20,coefficient_count=23,maximum_LP_calls=2,per_LP_seconds=25,maximum_certificate_support=24,automatic_retries=0,direct_human_reply='按方案继续推进主线',solver_method=req['solver_method'],solver_options=req['solver_options'],primary=req['scope'],scientific_tolerance=0,new_GPU_calls=0,new_model_calls=0,new_network_calls=0,new_parameter_points=0,new_updates=0,training_authorized=False,sealed_holdout_authorized=False,no_automatic_followup_solve_point_GPU_or_training=True))
    _,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<45 and not (OUT/'STOP.json').exists(),'CPU preflight parent45/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(x['rss_bytes'] for x in members.values())<2<<30,'One preflight CPU process2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'preflight_stdout.txt').open('xb') as out,(OUT/'preflight_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--preflight'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Actual23 matrix preflight complete')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:job=jobs.recover_failed_job(construction)
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,e:errors.append(dict(stage=stage,message=str(e))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Real preflight resources closed')
    save('preflight_process_v1.json',dict(errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began));c.require(not errors,'Actual23 preflight: '+str(errors))
    ready=save('launch_ready_v1.json',dict(status='PASS_REAL23_PREFLIGHT_NO_LP_RUN',plan_binding=c.snapshot(NS+'/CPU_plan_v1.json')['binding'],preflight_binding=c.snapshot(NS+'/CPU_preflight_v1.json')['binding']))
    print(json.dumps(dict(status='READY_E431_SAME_SCREEN23_VARIABLES',binding=ready)),flush=True)

def preflight():
    # Generated from the real22 input preflight, retaining every exact check.
    return _real_preflight()

def _real_preflight():
    c.framework_free()
    began = time.monotonic()
    plan = load('CPU_plan_v1.json')
    from assets.worker_platform_cache_e390_v1 import install
    install(load('platform_metadata_v1.json')['actual_metadata'], c.require)
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, str(ROOT / '.venv/Lib/site-packages'))
    import builtins
    import symtable
    import numpy as np
    certificate = importlib.import_module('assets.certificate_exact_e431_v1')
    screen = importlib.import_module('assets.retained_screen_exact_e431_v1')
    missing = []
    for module in (certificate, screen):

        def visit(table):
            for symbol in table.get_symbols():
                if symbol.is_global() and symbol.is_referenced() and (symbol.get_name() not in module.__dict__) and (not hasattr(builtins, symbol.get_name())):
                    missing.append(symbol.get_name())
            for child in table.get_children():
                visit(child)
        visit(symtable.symtable(Path(module.__file__).read_text('utf8'), module.__file__, 'exec'))
    c.require(not missing, 'Complete exact helper dependencies: ' + str(missing))
    for row in plan['sources'] + plan['protected'] + list(plan['inputs'].values()):
        c.verify(row)
    get = lambda key: read(plan['inputs'][key]['binding']['path'])
    (model, subset, old, projection) = (get('model'), get('subset'), get('old_certificate'), get('old_projection'))
    kept = subset['retained_side_indices']
    with np.load(ROOT / plan['inputs']['arrays']['binding']['path'], allow_pickle=False) as z:
        (C, A, base) = (z['conjunctive_matrix'][kept].copy(), z['primitive_response'].copy(), z['primitive_base'].copy())
    c.require(C.shape == (9086, 23) and A.shape == (5985, 23) and (len(model['direction_order']) == 23), 'Actual full23 dimensions')
    rhs = [model['conjunctive_rhs_exact'][side] for side in kept]
    positions = {side: i for (i, side) in enumerate(kept)}
    old_real = dict(support=[positions[side] for side in old['original_side_indices']], multipliers=old['multipliers'])

    def budget():
        c.require(time.monotonic() - began < 35 and (not (OUT / 'STOP.json').exists()), 'Real CPU preflight35/STOP')
    failed = certificate.verify_certificate(C, rhs, old_real, budget)
    c.require(failed['status'] == 'EXACT_CERTIFICATE_NOT_VALID' and (not failed['all23_weighted_normals_exactly_zero']) and failed['normalization_exact'] and failed['nonnegative'], 'Real old23-term certificate invalid in23 columns')
    reconstructed = certificate.reconstruct(C, rhs, old_real['support'], budget)
    c.require(reconstructed['status'] == 'UNRECONSTRUCTED_INCONSISTENT_EXACT_SUPPORT', 'Actual old support has no normalized null vector across all23 coordinates')
    entry = sum((certificate.unpack(y) * certificate.F(float(C[i, 22])) for (i, y) in zip(old_real['support'], old_real['multipliers'])), certificate.F(0))
    c.require(entry == certificate.unpack(projection['exact_certificate_new_entry']) != 0, 'Actual23rd column explicitly observed')
    baseline = screen.verify_returned_screen(base, A, model, kept, np.zeros(23), budget)
    c.require(baseline['all_retained_sides_checked'] and baseline['all7_OR_groups_checked'] and baseline['all13680_OR_alternatives_checked'] and (baseline['scientific_tolerance'] == 0), 'Exact23 verifier exercised on original anchor, no new parameter point')
    c.require(not any((name.split('.')[0] in ('scipy', 'torch', 'models', 'datasets', 'trainers') for name in sys.modules)), 'Preflight did not import model or solver')
    budget()
    binding = save('CPU_preflight_v1.json', dict(status='PASS_REAL23_MATRIX_CERTIFICATE_AND_ORIGINAL_ANCHOR_REPLAY', actual_retained_shape=list(C.shape), actual_primitive_shape=list(A.shape), old_certificate_result=failed, old_actual_support_reconstruction=reconstructed, original_anchor_exact23_review=baseline, actual_new_column_projection_float=float(entry), unresolved_globals=missing, maximum_future_certificate_support=24, CPU_seconds=time.monotonic() - began, LP_calls=0, new_parameter_points=0, new_GPU_calls=0))
    print(json.dumps(dict(binding=binding, LP_calls=0)), flush=True)

def build():
    c.framework_free();oldplan=read('logs/e422_retained_screen22_20261018_r2/CPU_plan_v1.json')
    for row in oldplan['sources']:c.verify(row)
    texts={}
    for old,new in [('assets/certificate_exact_e422_r2_v1.py',CERT),('assets/retained_screen_exact_e422_r2_v1.py',EXACT)]:
        text='# coding: utf-8\n'+adapt((ROOT/old).read_text('utf8'))
        if new==CERT:
            tree=ast.parse(text);tree.body[0].value=ast.Constant('Exact original rational certificate algorithm for23 variables/24 equations; no support search.')
            text='# coding: utf-8\n'+ast.unparse(ast.fix_missing_locations(tree))+'\n'
        texts[new]=text
    # The dictionary keyword is executable API, not merely a descriptive string.
    tree=ast.parse(texts[CERT]);keywords={n.arg for n in ast.walk(tree) if isinstance(n,ast.keyword)}
    c.require('all23_weighted_normals_exactly_zero' in keywords and 'all22_weighted_normals_exactly_zero' not in keywords,'Actual certificate return keyword matches new23 consumers')
    old=(ROOT/'assets/assess_e422_screen22_r2_v1.py').read_text('utf8');text=adapt(old)
    text=text.replace("PRE = 'logs/e409_complete_affine21_20261018/'", "PRE = '"+PRE+"'")
    text=text.replace('    began = time.monotonic()\n    plan = load',"    began = time.monotonic()\n    prohibited_parameter_opens=[]\n    def parameter_audit(event,args):\n        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):\n            prohibited_parameter_opens.append(os.fsdecode(args[0]));raise RuntimeError('No parameter/model file opens in CPU screen')\n    sys.addaudithook(parameter_audit)\n    plan = load",1)
    text=text.replace("report = dict(status='PASS_E431_BOUNDED_RELAXED_SCREEN_COMPLETED',", "c.require(not prohibited_parameter_opens,'No parameter/model open attempted')\n    report = dict(parameter_map_open_attempts=prohibited_parameter_opens,status='PASS_E431_BOUNDED_RELAXED_SCREEN_COMPLETED',")
    texts[SOURCE]='# coding: utf-8\n'+text
    for path,value in texts.items():ast.parse(value);c.require(not (ROOT/path).exists(),'Fresh E431 runtime source: '+path)
    for path,value in texts.items():
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(value)
    prepare()

if __name__=='__main__':build()
