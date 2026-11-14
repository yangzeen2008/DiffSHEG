# coding: utf-8
"""Freeze one Phase-I CPU experiment; --prepare uses two stored vectors only."""
from pathlib import Path
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e440_local_failure_v1 as prior
c=prior.c;SOURCE='assets/prepare_e441_feasibility_first_v1.py'
HELPER='assets/feasibility_problem_e441_v1.py'
NS='logs/e441_feasibility_first_preparation_20261019';OUT=ROOT/NS
SCOPE=prior.NS+'/next_CPU_feasibility_first_preparation_scope_v1.json'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded JSON')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh E441 preparation');scope=read(SCOPE);old=prior.proposal.load('CPU_plan_v1.json')
    for k,b in scope.items():
        if k.endswith('_binding') and isinstance(b,dict):c.require(c.snapshot(b['path'])['binding']==b,'Accepted preparation input')
    for row in old['inputs']+old['sources']+old['protected']:c.verify(row)
    dependencies=['.venv/Lib/site-packages/scipy/optimize/_minimize.py','.venv/Lib/site-packages/scipy/optimize/_lbfgsb_py.py','.venv/Lib/site-packages/scipy/optimize/_lbfgsb.cp39-win_amd64.pyd']
    extras=[SOURCE,HELPER]+dependencies
    tree=ast.parse((ROOT/HELPER).read_bytes());calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='minimize']
    c.require(len(calls)==1,'Exactly one frozen future minimize call site')
    call=calls[0];kw={k.arg:k.value for k in call.keywords}
    c.require(isinstance(kw['jac'],ast.Constant) and kw['jac'].value is True and kw['method'].value=='L-BFGS-B' and kw['bounds'].value is None,'One analytic unconstrained Phase-I method, no finite differences or radius')
    for path in (SOURCE,HELPER):
        tree=ast.parse((ROOT/path).read_bytes());c.require(not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','make_dual','dual_level','step','lstsq','svd') for n in ast.walk(tree)),'No AD/update/auxiliary fitting or spectral construction')
    paths=[SCOPE]+[b['path'] for k,b in scope.items() if k.endswith('_binding') and isinstance(b,dict)]+[prior.NS+'/two_existing_endpoint_diagnostics_v1.npz',prior.proposal.NS+'/actual_exact_mixed_surrogate_review_v1.json',prior.proposal.NS+'/preflight_real_constraint_values_and_jacobian_v1.npz']
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_E441_PHASE_I_PREPARATION_NO_SOLVE',inputs=old['inputs']+[c.snapshot(p) for p in dict.fromkeys(paths)],sources=old['sources']+[c.snapshot(p) for p in extras],protected=old['protected'],preflight_worker_seconds=90,preflight_parent_seconds=110,future_worker_seconds=180,future_parent_seconds=210,solver_seconds=120,CPU_RSS_bytes=2<<30,output_bytes=32<<20,solver='scipy.optimize.minimize/L-BFGS-B',scipy_version='1.13.1',solver_options=dict(maxiter=500,maxfun=3000,maxcor=10,maxls=30,ftol=1e-15,gtol=1e-12,disp=False),maximum_solver_calls=1,preflight_solver_calls=0,variables=23,total_scaled_slacks=11977,OR_alternatives=13680,initial_coefficients_binding=scope['returned_coefficients_binding'],scale_reference_coefficients_binding=scope['initial_coefficients_binding'],objective='Phi=.5*sum_i min(scaled_slack_i,0)^2 over ALL11977 constraints; gradient=min(slack,0) @ original_constraint_Jacobian',coefficient_distance='record original distance only; never blended with Phi',scaling='exactly original E438 binary coefficient/primitive/OR scales, constructed using original E431 vector; no recentering or scale refit at returned vector',constraint_handling='All constraints enter Phase-I objective, not hard constraints inside L-BFGS-B. Original exact acceptance separately requires every original side/OR/native173/canonical42/floor1440 to pass; no dropped or relaxed scientific gate.',OR_handling='dynamic extrema over ALL original alternatives, mean derivative of exactly tied active rows as existing heuristic; may be nonsmooth at ties, no general smoothness guarantee',nonconvex=True,unmodeled_affine_positivity_is_a_local_model_restriction=True,numerical_termination_is_not_scientific_acceptance=True,scientific_tolerance=0,coefficient_bounds=None,new_Gram_constructions=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,automatic_future_solve=False))
    return launch(False)

def worker(actual=False):
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');prefix='actual_' if actual else 'preflight_';token=load(prefix+'consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E441_NONCE')==token['nonce'],'Owned E441 worker')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter/checkpoint opens')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(prior.proposal.build.prior.load('platform_metadata_v1.json')['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil,scipy
    c.require(scipy.__version__==plan['scipy_version'],'Bound installed SciPy version');process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.require(time.monotonic()-began<(plan['future_worker_seconds'] if actual else plan['preflight_worker_seconds']) and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'Worker deadline/RSS/STOP')
        c.require(not any(k.split('.')[0] in ('torch','models','trainers') for k in sys.modules),'No framework/network/AD')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<plan['output_bytes'],'Output32MiB')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    scope=read(SCOPE);model=read(scope['original_full_model_binding']['path']);partial=read(scope['actual69_model_binding']['path']);x0=read(scope['initial_coefficients_binding']['path'])['x'];returned=read(scope['returned_coefficients_binding']['path'])['returned_coefficients']
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    A=archive(scope['original_full_arrays_binding']['path'])['primitive_response'];factors=archive(scope['actual69_factors_binding']['path'])
    from assets.correction_problem_e438_v1 import Problem,exact_review
    from assets.feasibility_problem_e441_v1 import PhaseI,solve_once
    problem=Problem(np,model,A,partial['rows'],factors,x0,budget,c.require);phase=PhaseI(problem,c.require)
    old_raw=archive(prior.proposal.NS+'/preflight_real_constraint_values_and_jacobian_v1.npz')
    c.require(problem.sigma==float(old_raw['single_binary_coefficient_scale'][0]) and np.array_equal(problem.scale,old_raw['primitive_binary_scales']) and np.array_equal(problem.OR_scale,old_raw['OR_binary_scales']),'All original scales reused bit-for-bit; no recentering')
    reference=archive(prior.NS+'/two_existing_endpoint_diagnostics_v1.npz');known=read(scope['two_endpoint_audit_binding']['path'])['endpoint_diagnostics'];preflight=[];raw={}
    for label,x in [('initial',x0),('returned',returned)]:
        z=np.asarray(x,dtype=np.float64)/problem.sigma;phi,g,state=phase.evaluate(z);distance,gd,s,J,values,grad,OR=state
        c.require(np.array_equal(s,reference[label+'_constraint_slacks']) and np.array_equal(J,reference[label+'_constraint_Jacobian']) and np.array_equal(g,reference[label+'_scaled_feasibility_gradient']),'Two existing endpoint slack/Jacobian/Phase-I gradient identical to E440 archive')
        reported=next(r for r in known if r['endpoint']==label);c.require(phi==reported['scaled_feasibility_objective'] and distance==reported['objective'],'Objective exact existing endpoint replay')
        checks=[]
        for j in range(23):
            products=[min(float(v),0.)*float(J[i,j]) for i,v in enumerate(s) if v<0];want=math.fsum(products);u=2.**-53;k=2*11977+8;limit=2*k*u/(1-k*u)*math.fsum(abs(v) for v in products)+8*math.ulp(want)
            c.require(abs(float(g[j])-want)<=limit,'Independent component reduction, numerical check only');checks.append(dict(direction=j,reported=float(g[j]),independent=want,numeric_bound=limit))
        c.require(len(OR)==7 and sum(r['candidate_count'] for r in OR)==13680,'All OR alternatives retained')
        preflight.append(dict(endpoint=label,Phi=phi,distance_diagnostic_only=distance,scaled_Linf=float(-np.minimum(s,0).min()),numeric_failed_slacks=int(np.count_nonzero(s<0)),gradient_norm=float(np.linalg.norm(g)),gradient_component_checks=checks,all7_OR_records=OR))
        raw[label+'_slacks']=s.copy();raw[label+'_Jacobian']=J.copy();raw[label+'_Phase_I_gradient']=g.copy();raw[label+'_z']=z.copy()
    c.require(problem.evaluations==2,'Preparation callbacks use exactly two existing vectors')
    requested=returned;calls=0
    if actual:
        start=time.monotonic();save('actual_solver_started_v1.json',dict(method=plan['solver'],options=plan['solver_options'],maximum_calls=1,initial_coefficients_binding=plan['initial_coefficients_binding'],scale_reference_binding=plan['scale_reference_coefficients_binding']))
        def solver_budget():budget();c.require(time.monotonic()-start<plan['solver_seconds'],'One CPU solver120sec; no retry')
        counts=dict(evaluations=0,iterations=0)
        with (OUT/'actual_solver_trace_v1.jsonl').open('x',encoding='utf8') as trace:
            def record(kind,z,phi,g,state):
                counts[kind]+=1;s=state[2];row=dict(kind=kind,index=counts[kind],seconds=time.monotonic()-start,z=[float(v) for v in z],Phi=phi,gradient=[float(v) for v in g],gradient_norm=float(np.linalg.norm(g)),distance_diagnostic_only=state[0],scaled_Linf=float(-np.minimum(s,0).min()),numeric_failed_slacks=int(np.count_nonzero(s<0)),OR_records=state[6])
                trace.write(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');trace.flush();solver_budget()
            result=solve_once(phase,np.asarray(returned)/problem.sigma,plan['solver_options'],solver_budget,lambda *args:record('evaluations',*args),lambda *args:record('iterations',*args));calls=1;os.fsync(trace.fileno())
        requested=(np.asarray(result.x,dtype=np.float64)*problem.sigma).tolist();c.require(len(requested)==23 and np.isfinite(requested).all(),'One finite returned coefficient vector')
        phi,g,state=phase.evaluate(result.x)
        save('actual_solver_result_v1.json',dict(solver_calls=1,success=bool(result.success),status=int(result.status),message=str(result.message),iterations=int(result.nit),function_evaluations=int(result.nfev),Jacobian_evaluations=int(result.njev),objective=float(result.fun),replayed_Phi=phi,returned_coefficients=requested,seconds=time.monotonic()-start,trace_counts=counts,positive_Phi_is_not_infeasibility_proof=True,zero_Phi_or_solver_success_is_not_exact_or_real_admission=True))
    exact=exact_review(model,A,partial['rows'],factors,requested,budget)
    b=save(prefix+'exact_mixed_surrogate_review_v1.json',dict(coefficients=requested,new_candidate_coefficients=int(actual),**exact))
    if not actual:
        previous=prior.proposal.load('actual_exact_mixed_surrogate_review_v1.json');c.require(exact=={k:v for k,v in previous.items() if k not in ('coefficients','new_candidate_coefficients')},'Known returned exact rejection reproduced unchanged')
        c.require(problem.evaluations==2 and not exact['exact_mixed_surrogate_passed'] and len(exact['violations'])==27,'Preflight rejects known failed returned point; no solve or new point')
    with (OUT/(prefix+'two_existing_endpoint_callbacks_v1.npz')).open('xb') as f:np.savez(f,**raw);f.flush();os.fsync(f.fileno())
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    budget();save(prefix+'CPU_review_v1.json',dict(status='PASS_E441_ONE_PHASE_I_CPU_EXPERIMENT_REVIEWED' if actual else 'PASS_E441_TWO_STORED_ENDPOINTS_NO_SOLVE_PREFLIGHT',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,solver_calls=calls,existing_endpoint_preflight=preflight,callback_unique_evaluations=problem.evaluations,exact_review_binding=b,exact_failed_sides=len(exact['violations']),exact_surrogate_passed=exact['exact_mixed_surrogate_passed'],diagnostic_arrays_binding=c.snapshot(NS+'/'+prefix+'two_existing_endpoint_callbacks_v1.npz',budget)['binding'],original_binary_coefficient_scale=problem.sigma,original_scales_identical=True,parameter_map_open_attempts=attempts,new_coefficients=int(actual),new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,real_quality='147/173_NOT_REEVALUATED'))

def launch(actual=False):
    c.framework_free();plan=load('CPU_plan_v1.json');prefix='actual_' if actual else 'preflight_'
    if actual:
        ready=load('startup_acceptance_v1.json');c.require(ready['status']=='PASS_E441_PHASE_I_EXECUTOR_PREPARED_NO_SOLVE' and c.snapshot(NS+'/CPU_plan_v1.json')['binding']==ready['plan_binding'],'Independently accepted frozen preparation')
        c.require(c.snapshot(NS+'/preflight_CPU_review_v1.json')['binding']==ready['preflight_review_binding'] and c.snapshot(NS+'/preflight_CPU_outcome_v1.json')['binding']==ready['preflight_outcome_binding'],'Accepted actual preflight evidence')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    c.require(not (OUT/(prefix+'consumed_v1.json')).exists(),'One phase only; no automatic retry');nonce=uuid.uuid4().hex;save(prefix+'consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<(plan['future_parent_seconds'] if actual else plan['preflight_parent_seconds']) and not (OUT/'STOP.json').exists(),'Parent deadline/STOP')
        if job is not None:
            m=job.members();c.require(len(m)<=1 and sum(r['rss_bytes'] for r in m.values())<plan['CPU_RSS_bytes'],'Single owned CPU worker2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/(prefix+'stdout.txt')).open('xb') as stdout,(OUT/(prefix+'stderr.txt')).open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--actual-worker' if actual else '--preflight-worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E441_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Original Phase-I worker completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original resources closed')
    status='PASS_E441_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E441_NO_RETRY';save(prefix+'CPU_outcome_v1.json',dict(status=status,errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began));print(json.dumps(dict(status=status,actual=actual,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:sys.exit(prepare())
    elif sys.argv[1:]==['--run']:sys.exit(launch(True))
    elif sys.argv[1:]==['--preflight-worker']:worker(False)
    elif sys.argv[1:]==['--actual-worker']:worker(True)
    else:raise SystemExit('Use --prepare or --run')
