# -*- coding: utf-8 -*-
"""One bounded CPU assessment of the uniformly relaxed affine screen."""
from pathlib import Path
from decimal import Decimal
import ast,json,os,subprocess,sys,time,uuid,warnings
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/assess_e410_screen21_r2_v1.py';EXACT='assets/retained_screen_exact_e410_v1.py'
NS='logs/e410_retained_screen21_20261018_r2';OUT=ROOT/NS
PRE='logs/e409_complete_affine21_20261018/'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'Bounded JSON output')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh accepted21-variable screen')
    prior=read(PRE+'execution_summary_20261018_v1.json');binding=prior['next_CPU_scope_binding']
    c.require(c.snapshot(binding['path'])['binding']==binding and prior['feasibility_status']=='NOT_ASSESSED','Accepted prepared21 screen, not a repeated solve')
    req=read(binding['path']);old=read(PRE+'CPU_plan_v1.json');old_solver=read(req['original_solver_plan_binding']['path'])
    c.require(req['coefficient_count']==21 and req['retained_sides']==9086 and req['maximum_LP_calls']==2 and req['per_LP_seconds']==25 and req['worker_seconds']==90,'Exactly accepted21-variable screen scope')
    for key in ('model_binding','arrays_binding','subset_binding','original_solver_plan_binding'):
        value=req[key];c.require(c.snapshot(value['path'])['binding']==value,'Accepted original input SHA')
    c.require(req['solver_method']==old_solver['solver_method'] and req['solver_options']==old_solver['solver_options'],'Inherited frozen solver options, no retuning')
    paths=dict(prior=PRE+'execution_summary_20261018_v1.json',requirements=binding['path'],model=req['model_binding']['path'],arrays=req['arrays_binding']['path'],subset=req['subset_binding']['path'],old_certificate=old['inputs']['old_certificate']['binding']['path'],old_projection=old['inputs']['new_projection']['binding']['path'],independent_model=prior['independent_review_binding']['path'],preparation_failure='logs/e410_retained_screen21_20261018/preflight_process_v1.json')
    for key,row in old_solver['inputs'].items():
        if key.startswith('solver_'):c.verify(row);paths[key]=row['binding']['path']
    sources=[c.snapshot(path) for path in dict.fromkeys([SOURCE,EXACT,'assets/certificate_exact_e410_r2_v1.py','assets/build_e410_screen21_v1.py','assets/repair_e410_preflight_field_v1.py','assets/worker_platform_cache_e390_v1.py']+list(c.HELPERS))]
    for row in old['sources']+old['protected']:c.verify(row)
    for path in (SOURCE,EXACT,'assets/certificate_exact_e410_r2_v1.py'):ast.parse((ROOT/path).read_bytes())
    OUT.mkdir()
    from assets.worker_platform_cache_e390_v1 import collect
    save('platform_metadata_v1.json',dict(actual_metadata=collect()))
    save('CPU_plan_v1.json',dict(status='FROZEN_E410_SAME9086_SCREEN21_COEFFICIENTS',inputs={key:c.snapshot(path) for key,path in paths.items()},sources=sources,protected=old['protected'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=32<<20,coefficient_count=21,maximum_LP_calls=2,per_LP_seconds=25,maximum_certificate_support=22,automatic_retries=0,direct_human_reply='按方案继续推进主线',solver_method=req['solver_method'],solver_options=req['solver_options'],primary=req['scope'],new_GPU_calls=0,new_model_calls=0,new_network_calls=0,new_parameter_points=0,new_updates=0,training_authorized=False,sealed_holdout_authorized=False,scientific_tolerance=0,no_automatic_followup_solve_point_GPU_or_training=True))
    result=subprocess.run([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--preflight'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,encoding='utf8',timeout=45)
    save('preflight_process_v1.json',dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require(result.returncode==0,'Actual21-column preflight: '+result.stderr[-2000:])
    ready=save('launch_ready_v1.json',dict(status='PASS_REAL21_COLUMN_NEGATIVE_CONTROL_NO_LP_RUN',plan_binding=c.snapshot(NS+'/CPU_plan_v1.json')['binding'],preflight_binding=c.snapshot(NS+'/CPU_preflight_v1.json')['binding']))
    print(json.dumps(dict(status='READY_E410_SAME_SCREEN21_VARIABLES',binding=ready)),flush=True)

def preflight():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json')
    from assets.worker_platform_cache_e390_v1 import install
    install(load('platform_metadata_v1.json')['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import builtins,importlib,symtable
    import numpy as np
    certificate_module=importlib.import_module('assets.certificate_exact_e410_r2_v1')
    screen_module=importlib.import_module('assets.retained_screen_exact_e410_v1')
    missing=[]
    for module in (certificate_module,screen_module):
        def visit(table):
            for symbol in table.get_symbols():
                if symbol.is_global() and symbol.is_referenced() and symbol.get_name() not in module.__dict__ and not hasattr(builtins,symbol.get_name()):missing.append(symbol.get_name())
            for child in table.get_children():visit(child)
        visit(symtable.symtable(Path(module.__file__).read_text('utf8'),module.__file__,'exec'))
    c.require(not missing,'No missing extracted helper dependencies: '+str(missing))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    get=lambda key:read(plan['inputs'][key]['binding']['path'])
    model=get('model');subset=get('subset');kept=subset['retained_side_indices'];old=get('old_certificate');projection=get('old_projection')
    with np.load(ROOT/plan['inputs']['arrays']['binding']['path'],allow_pickle=False) as z:C=z['conjunctive_matrix'][kept].copy();A=z['primitive_response'].copy()
    c.require(C.shape==(9086,21) and A.shape==(5985,21) and len(model['direction_order'])==21,'Actual21-dimensional complete arrays')
    rhs=[model['conjunctive_rhs_exact'][side] for side in kept];positions={side:i for i,side in enumerate(kept)}
    old_real=dict(support=[positions[side] for side in old['original_side_indices']],multipliers=old['multipliers'])
    def budget():c.require(time.monotonic()-began<35,'Bounded real preflight35sec')
    failed=certificate_module.verify_certificate(C,rhs,old_real,budget)
    c.require(failed['status']=='EXACT_CERTIFICATE_NOT_VALID' and not failed['all21_weighted_normals_exactly_zero'] and failed['normalization_exact'] and failed['nonnegative'],'Old actual certificate must fail because of the real21st column')
    # Add one real retained matrix row with zero weight only as a dimensional
    # boundary check. It is not reconstructed, solved, or proposed as evidence.
    extra=next(i for i in range(len(rhs)) if i not in old_real['support'])
    padded=dict(support=old_real['support']+[extra],multipliers=old_real['multipliers']+[certificate_module.pack(certificate_module.F(0))])
    failed22=certificate_module.verify_certificate(C,rhs,padded,budget)
    c.require(len(padded['support'])==22 and failed22==failed,'22-support verification preserves the genuine negative control; no new certificate')
    entry=sum((certificate_module.unpack(y)*certificate_module.F(float(C[i,20])) for i,y in zip(old_real['support'],old_real['multipliers'])),certificate_module.F(0))
    c.require(entry==certificate_module.unpack(projection['exact_certificate_new_entry'])!=0,'Actual final column explicitly contributes, never ignored')
    c.require(not any(name.split('.')[0] in ('scipy','torch','models','trainers','datasets') for name in sys.modules),'Preflight did not import a solver or model')
    binding=save('CPU_preflight_v1.json',dict(status='PASS_ACTUAL21_COLUMN_CERTIFICATE_NEGATIVE_CONTROL_AND22_SUPPORT_BOUNDARY',actual_retained_shape=list(C.shape),actual_primitive_shape=list(A.shape),old_certificate_result=failed,zero_padded22_support_control_result=failed22,actual_new_column_projection_float=float(entry),unresolved_globals=missing,CPU_seconds=time.monotonic()-began,LP_calls=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0))
    print(json.dumps(dict(binding=binding,LP_calls=0)),flush=True)


def worker():
    c.framework_free()
    began = time.monotonic()
    plan = load('CPU_plan_v1.json')
    token = load('CPU_consumed_v1.json')
    c.require(os.getppid() == token['parent_pid'] and os.environ.get('E410_NONCE') == token['nonce'], 'Original owned screen worker')
    from assets.worker_platform_cache_e390_v1 import install
    install(load('platform_metadata_v1.json')['actual_metadata'], c.require)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[k] = '1'
    sys.path.insert(0, str(ROOT / '.venv/Lib/site-packages'))
    import numpy as np, psutil, scipy
    from scipy.optimize import linprog
    from assets.certificate_exact_e410_r2_v1 import reconstruct
    from assets.retained_screen_exact_e410_v1 import verify_returned_screen
    proc = psutil.Process()
    peak = 0
    calls = []

    def budget():
        nonlocal peak
        peak = max(peak, proc.memory_info().rss)
        c.require(time.monotonic() - began < 90 and peak < 2 << 30 and (not (OUT / 'STOP.json').exists()), 'CPU90sec/2GiB/STOP')
        c.require(not any((n.split('.')[0] in ('torch', 'models', 'trainers', 'datasets') for n in sys.modules)), 'No framework or model import')
        c.require(sum((p.stat().st_size for p in OUT.iterdir() if p.is_file())) < 32 << 21, 'Output32MiB')
    for row in plan['sources'] + plan['protected'] + list(plan['inputs'].values()):
        c.verify(row, budget)
    model = read(plan['inputs']['model']['binding']['path'])
    subset = read(plan['inputs']['subset']['binding']['path'])
    kept = subset['retained_side_indices']
    intrinsic = {2 * r['index'] + 1 for r in model['primitive_rows'] if r['family'] in ('MSE', 'amplitude_energy', 'transition_energy') and Decimal(r['lower_exact']) == 0}
    c.require(len(intrinsic) == 2884 and kept == sorted(set(range(11970)) - intrinsic) and (len(kept) == 9086), 'Uniform original algebraic subset, no result-dependent exclusions')
    c.require(subset['all_original_native173_guards'] == model['native173_original_direct_guards'] and subset['all_original42_guards'] == model['canonical42_original_direct_guards'] and (subset['original1440_floor_links'] == model['original1440_floor_links']) and (subset['original7_existential_obligations'] == model['existential_obligations']) and (subset['original_two_stronger_local_targets'] == model['retained_two_local_targets']), 'All original direct gates, floors, ORs and stronger targets retained')
    with np.load(ROOT / plan['inputs']['arrays']['binding']['path'], allow_pickle=False) as z:
        fullC = z['conjunctive_matrix'].copy()
        fulld = z['conjunctive_rhs'].copy()
        A = z['primitive_response'].copy()
        base = z['primitive_base'].copy()
    c.require(fullC.shape == (11970, 21) and A.shape == (5985, 21), 'Full original array dimensions')
    C = fullC[kept]
    d = fulld[kept]
    rhs = [model['conjunctive_rhs_exact'][i] for i in kept]
    magnitude = np.maximum(1.0, np.maximum(np.max(np.abs(C), axis=1), np.abs(d)))
    (unused, exp) = np.frexp(magnitude)
    scales = np.ldexp(np.ones(len(d)), -exp)
    Cs = C * scales[:, None]
    ds = d * scales
    c.require(np.isfinite(Cs).all() and np.isfinite(ds).all() and (scales > 0).all() and np.array_equal(Cs / scales[:, None], C) and np.array_equal(ds / scales, d), 'Exact positive binary row scaling')

    def solve(name, objective, **kwargs):
        budget()
        c.require(len(calls) < 2, 'At most two actual LP calls')
        save('LP_%d_started_v1.json' % (len(calls) + 1), dict(stage=name, options=plan['solver_options'], worker_elapsed=time.monotonic() - began))
        start = time.monotonic()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            r = linprog(objective, method=plan['solver_method'], options=plan['solver_options'], **kwargs)
        record = dict(stage=name, status=int(r.status), message=r.message, success=bool(r.success), seconds=time.monotonic() - start, iterations=int(r.nit), objective=None if r.fun is None else float(r.fun), warnings=[str(w.message) for w in caught])
        if r.x is not None:
            record['x'] = r.x.tolist()
        calls.append(record)
        save('LP_%d_result_v1.json' % len(calls), record)
        budget()
        return r
    primal = solve('retained9086_conjunctive_screen', np.zeros(21), A_ub=Cs, b_ub=ds, bounds=[(None, None)] * 21)
    certificate_binding = feasible_binding = None
    if primal.status == 0:
        exact = verify_returned_screen(base, A, model, kept, primal.x, budget)
        feasible_binding = save('exact_returned_screen_review_v1.json', dict(coefficients=primal.x.tolist(), **exact))
        classification = exact['status']
        OR_evaluation = 'ALL7_AND_ALL13680_CHECKED'
    elif primal.status == 2:
        dual = solve('optional_retained_screen_Farkas_certificate', ds, A_eq=np.vstack((Cs.T, np.ones((1, len(d))))), b_eq=np.r_[np.zeros(21), 1.0], bounds=(0, None))
        classification = 'RETAINED_SCREEN_INFEASIBLE_UNCERTIFIED'
        OR_evaluation = 'NO_FEASIBLE_CONJUNCTIVE_SCREEN_POINT_TO_CHECK_OR_GROUPS'
        if dual.status == 0 and dual.fun < 0:
            support = np.flatnonzero(dual.x > 0).tolist()
            certificate = reconstruct(C, rhs, support, budget)
            certificate['support_index_domain'] = 'Local retained9086 side order; original side indices recorded separately'
            if 'support' in certificate:
                certificate['original_side_indices'] = [kept[i] for i in certificate['support']]
            if certificate['status'] == 'EXACT_FARKAS_CERTIFICATE_VERIFIED':
                classification = 'EXACT_RETAINED_AFFINE_SCREEN_INFEASIBLE'
            certificate_binding = save('exact_retained_screen_Farkas_certificate_v1.json', certificate)
    else:
        classification = 'INCONCLUSIVE_SCREEN_SOLVER_DID_NOT_DECIDE'
        OR_evaluation = 'NO_FEASIBLE_CONJUNCTIVE_SCREEN_POINT_TO_CHECK_OR_GROUPS'
    for row in plan['sources'] + plan['protected'] + list(plan['inputs'].values()):
        c.verify(row, budget)
    budget()
    report = dict(status='PASS_E410_BOUNDED_RELAXED_SCREEN_COMPLETED', classification=classification, CPU_seconds=time.monotonic() - began, CPU_peak_RSS_bytes=peak, scipy_version=scipy.__version__, actual_LP_calls=len(calls), LP_summaries=[{k: v for (k, v) in r.items() if k != 'x'} for r in calls], certificate_binding=certificate_binding, returned_screen_review_binding=feasible_binding, OR_evaluation=OR_evaluation, retained_original_sides=9086, uniformly_removed_intrinsic_tangent_planes=2884, all7_ORs_and13680_candidates_preserved=True, original_native_gates_floors_local_targets_and_scientific_caps_unchanged=True, scientific_tolerance=0, no_nonlinear_or_full_squared_model_feasibility_infeasibility_or_quality_claim=True, new_GPU_calls=0, new_model_calls=0, new_network_derivatives=0, new_parameter_points=0, new_updates=0, original_quality='147/173', training_authorized=False, paper_files_edited=False, no_automatic_retry_or_additional_solve=True)
    print(json.dumps(dict(status=report['status'], classification=classification, binding=save('CPU_review_v1.json', report))), flush=True)
def run():
    c.framework_free();plan=load('CPU_plan_v1.json');ready=load('launch_ready_v1.json');c.require(c.snapshot(NS+'/CPU_plan_v1.json')['binding']==ready['plan_binding'] and c.snapshot(ready['preflight_binding']['path'])['binding']==ready['preflight_binding'],'Frozen actual21 preflight');c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One accepted bounded screen, no retry')
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce))
    unused,jobs,closer,support=c.helpers();job=proc=cleanup=construction=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'Original parent110sec/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(r['rss_bytes'] for r in members.values())<2<<30,'Single owned CPU worker/RSS')
    try:
        from assets.worker_platform_cache_e390_v1 import collect
        budget()
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E410_NONCE=nonce),stdout=out,stderr=err,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_review_v1.json')['status']=='PASS_E410_BOUNDED_RELAXED_SCREEN_COMPLETED','Actual bounded CPU screen complete')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    outcome=dict(status='PASS_E410_CPU_SCREEN_AND_RESOURCES_CLOSED' if not errors else 'E410_CPU_STOP_NO_RETRY',errors=errors,owned_cleanup=cleanup,
        parent_seconds=time.monotonic()-began,new_GPU_calls=0,new_updates=0,automatic_retries=0)
    print(json.dumps(dict(status=outcome['status'],binding=save('CPU_outcome_v1.json',outcome),errors=errors)),flush=True)
    return int(bool(errors))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--preflight']:preflight()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
    else:raise SystemExit('Use --prepare, --run or --worker')
