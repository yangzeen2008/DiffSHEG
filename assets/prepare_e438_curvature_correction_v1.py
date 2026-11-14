# coding: utf-8
"""Prepare one local CPU correction solve; preflight never calls an optimizer."""
from pathlib import Path
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e436_curvature_model_v1 as build
c=build.c;SOURCE='assets/prepare_e438_curvature_correction_v1.py';HELPER='assets/correction_problem_e438_v1.py'
NS='logs/e438_curvature_correction_preparation_20261019';OUT=ROOT/NS
SCOPE='logs/e437_curvature_model_readback_20261019/next_CPU_curvature_correction_preparation_scope_v1.json'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded JSON output')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh correction preparation');scope=read(SCOPE);old=build.prior.load('CPU_plan_v1.json')
    for k,b in scope.items():
        if k.endswith('_binding') and isinstance(b,dict):c.require(c.snapshot(b['path'])['binding']==b,'Admitted input SHA')
    dependency=['.venv/Lib/site-packages/scipy/optimize/_minimize.py','.venv/Lib/site-packages/scipy/optimize/_slsqp_py.py','.venv/Lib/site-packages/scipy/optimize/_slsqp.cp39-win_amd64.pyd']
    extras=[SOURCE,HELPER]+dependency
    for path in (SOURCE,HELPER):
        tree=ast.parse((ROOT/path).read_bytes());c.require(not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','make_dual','dual_level','step','lstsq') for n in ast.walk(tree)),'No AD/training or auxiliary fit')
    paths=[SCOPE]+[b['path'] for k,b in scope.items() if k.endswith('_binding') and isinstance(b,dict)]+['logs/e436_curvature_model_preparation_20261019/actual_CPU_review_v1.json','logs/e437_curvature_model_readback_20261019/CPU_review_v1.json']
    for row in old['sources']+old['protected']+list(old['inputs'].values()):c.verify(row)
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_ONE_MIXED_MODEL_CORRECTION_NO_SOLVE_PREFLIGHT',inputs=[c.snapshot(p) for p in dict.fromkeys(paths)],sources=old['sources']+[c.snapshot(p) for p in extras],protected=old['protected'],preflight_worker_seconds=90,preflight_parent_seconds=110,future_worker_seconds=180,future_parent_seconds=210,solver_seconds=120,CPU_RSS_bytes=2<<30,output_bytes=32<<20,solver='scipy.optimize.minimize/SLSQP',scipy_version='1.13.1',solver_options=dict(maxiter=100,ftol=1e-12,disp=False),maximum_solver_calls=1,solver_variables=23,conjunctive_sides=11970,OR_groups=7,total_solver_inequalities=11977,objective='minimize .5*sum_j((c_j-c_old_j)/sigma)^2; sigma is one exact power of two >= max(abs(c_old)); this is coefficient distance, not parameter displacement norm',coefficient_or_radius_bounds=None,constraint_scaling='fixed positive power-of-two per physical primitive from original bound/base/slope magnitudes; same scale for its lower and upper sides; OR scale fixed separately',OR_handling='dynamic max/min over ALL original alternatives; average exact tied affine row gradients; no witness index selected or stored',positive_lower_bounds='full original lower<=factor-energy or unmodeled-affine-energy<=upper; no lower plane exclusion and no negative-energy clipping',derivatives='explicit factor J.T residual and original affine rows; no numerical differentiation or AD',scientific_tolerance=0,preflight_solver_calls=0,automatic_retries=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0))
    return launch(False)

def worker(actual=False):
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');prefix='actual_' if actual else 'preflight_';token=load(prefix+'consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E438_NONCE')==token['nonce'],'Owned correction CPU worker')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter/checkpoint opens')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(build.prior.load('platform_metadata_v1.json')['actual_metadata'],c.require)
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil,scipy
    c.require(scipy.__version__==plan['scipy_version'],'Frozen installed SciPy version');process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.require(time.monotonic()-began<(180 if actual else 90) and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU time/RSS/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','trainers') for n in sys.modules),'No framework/network/AD/CUDA')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<32<<20,'Output32MiB')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    scope=read(SCOPE);old=build.prior.load('CPU_plan_v1.json');model=read(scope['original_full_model_binding']['path']);partial=read(scope['actual69_model_binding']['path']);coefficients=read(scope['original23_coefficients_binding']['path'])['x']
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    A=archive(scope['original_full_arrays_binding']['path'])['primitive_response'];factors=archive(scope['actual69_factor_binding']['path'])
    from assets.correction_problem_e438_v1 import Problem,exact_review
    problem=Problem(np,model,A,partial['rows'],factors,coefficients,budget,c.require);f,g,slack,jac,values,grad,OR=problem.evaluate(problem.z0)
    c.require(f==0 and not g.any() and slack.shape==(11977,) and jac.shape==(11977,23) and len(OR)==7 and sum(x['candidate_count'] for x in OR)==13680,'Real old-coefficient objective/all11977 constraints and Jacobian evaluated')
    checks=[];known=read('logs/e437_curvature_model_readback_20261019/all69_same_coefficient_factor_polynomial_proxy_replay_v1.json')['rows'];known={r['primitive_index']:r for r in known}
    for row in partial['rows']:
        i=row['primitive_index'];a=factors[f'anchor_residual_{i}'];J=factors[f'residual_jacobian_{i}'];n=row['normalization_denominator'];residual=a+J@np.asarray(coefficients,dtype=np.float64)
        limit=known[i]['fixed_prediction_numeric_bound'];c.require(abs(float(values[i])-known[i]['independent_fixed_factor_prediction'])<=limit,'All69 factor values match independently admitted model replay')
        for j in range(23):
            want=2*math.fsum(float(u)*float(v) for u,v in zip(J[:,j],residual))/n;got=float(grad[i,j]);numeric_limit=1e-8+1e-7*abs(want);c.require(abs(got-want)<=numeric_limit,'All1587 analytic factor gradients at the unchanged coefficient vector')
            checks.append(dict(primitive_index=i,direction_index=j,analytic_factor_gradient=got,independent_reduction=want,numeric_error=abs(got-want),numeric_limit=numeric_limit))
    modeled=set(problem.rows);affine=[i for i in range(5985) if i not in modeled];c.require(len(affine)==5916 and np.array_equal(grad[affine],A[affine]),'All5916 remaining affine Jacobian rows unchanged')
    c.require(np.array_equal(jac[:11970:2],-grad*problem.scale[:,None]*problem.sigma) and np.array_equal(jac[1:11970:2],grad*problem.scale[:,None]*problem.sigma),'Every original upper/lower sign and coefficient-unit chain rule')
    requested=coefficients;calls=0
    if actual:
        from scipy.optimize import minimize
        start=time.monotonic();save('actual_solver_started_v1.json',dict(method=plan['solver'],options=plan['solver_options'],maximum_calls=1,initial_coefficients_binding=scope['original23_coefficients_binding']))
        def solver_budget():budget();c.require(time.monotonic()-start<120,'Single solver120sec; no retry')
        def objective(z):solver_budget();return problem.evaluate(z)[0]
        def objective_jac(z):solver_budget();return problem.evaluate(z)[1]
        def constraints(z):solver_budget();return problem.evaluate(z)[2]
        def constraints_jac(z):solver_budget();return problem.evaluate(z)[3]
        result=minimize(objective,problem.z0.copy(),jac=objective_jac,method='SLSQP',constraints=[dict(type='ineq',fun=constraints,jac=constraints_jac)],options=plan['solver_options'],callback=lambda z:solver_budget());calls=1
        requested=(np.asarray(result.x,dtype=np.float64)*problem.sigma).tolist();c.require(len(requested)==23 and np.isfinite(requested).all(),'One actual returned finite coefficient vector')
        save('actual_solver_result_v1.json',dict(solver_calls=1,success=bool(result.success),status=int(result.status),message=str(result.message),iterations=int(result.nit),function_evaluations=int(result.nfev),Jacobian_evaluations=int(result.njev),objective=float(result.fun),seconds=time.monotonic()-start,returned_coefficients=requested,numeric_success_is_not_exact_or_real_admission=True))
    exact=exact_review(model,A,partial['rows'],factors,requested,budget)
    b=save(prefix+'exact_mixed_surrogate_review_v1.json',dict(coefficients=requested,new_candidate_coefficients=int(actual),**exact))
    if not actual:c.require(not exact['exact_mixed_surrogate_passed'],'Preflight must reject the known old candidate, never simulate success')
    with (OUT/(prefix+'real_constraint_values_and_jacobian_v1.npz')).open('xb') as f:np.savez(f,old_coefficients=np.asarray(coefficients),single_binary_coefficient_scale=np.asarray([problem.sigma]),old_constraint_slacks=slack,old_constraint_Jacobian=jac,primitive_binary_scales=problem.scale,OR_binary_scales=np.asarray(problem.OR_scale));f.flush();os.fsync(f.fileno())
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    budget();save(prefix+'CPU_review_v1.json',dict(status='PASS_E438_ONE_LOCAL_CPU_PROPOSAL_REVIEWED_NO_REAL_ADMISSION' if actual else 'PASS_E438_REAL_OLD_COEFFICIENT_PROPOSAL_PREFLIGHT_NO_SOLVE',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,solver_calls=calls,objective_at_old_coefficients=0,all11977_constraints_and_analytic_Jacobian_checked=True,all1587_factor_gradient_checks=checks,unchanged_affine_rows=5916,unknown_squared_curvature_rows=2856,all13680_OR_alternatives_checked=True,OR_endpoint_records=OR,old_coefficients_exactly_preserved_in_preflight=not actual,exact_review_binding=b,exact_surrogate_passed=exact['exact_mixed_surrogate_passed'],exact_side_violations=len(exact['violations']),negative_unmodeled_affine_energy_count=len(exact['negative_unmodeled_affine_energies']),parameter_map_open_attempts=attempts,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,real_quality_evaluated=False))

def launch(actual=False):
    c.framework_free();plan=load('CPU_plan_v1.json');prefix='actual_' if actual else 'preflight_'
    if actual:
        ready=load('startup_acceptance_v1.json');c.require(ready['status']=='PASS_E438_PREPARED_ONE_LOCAL_CORRECTION_NO_SOLVE' and c.snapshot(NS+'/CPU_plan_v1.json')['binding']==ready['plan_binding'],'Frozen accepted preparation')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    c.require(not (OUT/(prefix+'consumed_v1.json')).exists(),'One phase only, no retry');nonce=uuid.uuid4().hex;save(prefix+'consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<(210 if actual else 110) and not (OUT/'STOP.json').exists(),'Parent deadline/STOP')
        if job is not None:
            m=job.members();c.require(len(m)<=1 and sum(r['rss_bytes'] for r in m.values())<2<<30,'Single CPU2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/(prefix+'stdout.txt')).open('xb') as stdout,(OUT/(prefix+'stderr.txt')).open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--actual-worker' if actual else '--preflight-worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E438_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Original preparation/proposal worker completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original resources closed')
    save(prefix+'CPU_outcome_v1.json',dict(status='PASS_E438_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E438_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began));print(json.dumps(dict(status='PASS_E438_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E438_NO_RETRY',actual=actual,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:sys.exit(prepare())
    elif sys.argv[1:]==['--run']:sys.exit(launch(True))
    elif sys.argv[1:]==['--preflight-worker']:worker(False)
    elif sys.argv[1:]==['--actual-worker']:worker(True)
    else:raise SystemExit('Use --prepare or --run')
