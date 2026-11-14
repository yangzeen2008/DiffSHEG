# coding: utf-8
"""83-factor numerical precision preparation: only ftol changes; no optimizer call."""
from pathlib import Path
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import verify_e448_phase83_selected_result_v1 as prior
c=prior.c;SOURCE='assets/prepare_e449_phase83_precision_v1.py'
HELPER='assets/phase83_control_e447_v1.py'
NS='logs/e449_phase83_precision_preparation_20261019';OUT=ROOT/NS
SCOPE=prior.NS+'/next_CPU83_precision_refinement_preparation_scope_v1.json'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'Bounded JSON artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def selected_start(scope):
    outcome=read(scope['selected_solver_outcome_binding']['path']);checkpoint=read(scope['selected_checkpoint_binding']['path']);record=checkpoint['record']
    x0=read('logs/e431_retained_screen23_20261018/LP_1_result_v1.json')['x'];sigma=math.ldexp(1.,math.frexp(max(abs(float(v)) for v in x0))[1])
    c.require(outcome['selected_z']==record['z'] and outcome['selected_checkpoint_sequence']==record['sequence'] and [float(v)/sigma for v in outcome['selected_coefficients']]==record['z'],'Same selected E447 checkpoint in original binary units')
    return dict(coefficients=outcome['selected_coefficients'],z=record['z'],sigma=sigma,record=record)

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh83 Phase-I preparation');scope=read(SCOPE);old=prior.load('CPU_plan_v1.json')
    for k,b in scope.items():
        if k.endswith('_binding') and isinstance(b,dict):c.require(c.snapshot(b['path'])['binding']==b,'Accepted scope digest')
    for row in old['inputs']+old['sources']+old['protected']:c.verify(row)
    dependencies=['.venv/Lib/site-packages/scipy/optimize/'+n for n in ['_minimize.py','_lbfgsb_py.py','_lbfgsb.cp39-win_amd64.pyd','_optimize.py','_differentiable_functions.py']]+['.venv/Lib/site-packages/scipy/_lib/_util.py']
    extras=[SOURCE,HELPER,'assets/feasibility_problem_e441_v1.py','assets/mixed83_replay_e445_v1.py']+dependencies
    for path in extras:
        if path.endswith('.py'):compile((ROOT/path).read_bytes(),path,'exec')
    tree=ast.parse((ROOT/HELPER).read_bytes());calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='minimize']
    c.require(len(calls)==1,'One future optimizer call site');kw={k.arg:k.value for k in calls[0].keywords}
    c.require(kw['jac'].value is True and kw['method'].value=='L-BFGS-B' and kw['bounds'].value is None,'Analytic gradient, single installed method, no added box/radius')
    callbacks=ast.parse((ROOT/'.venv/Lib/site-packages/scipy/_lib/_util.py').read_bytes());fn=next(n for n in callbacks.body if isinstance(n,ast.FunctionDef) and n.name=='_call_callback_maybe_halt');handlers=[n for n in ast.walk(fn) if isinstance(n,ast.ExceptHandler)]
    c.require(len(handlers)==1 and isinstance(handlers[0].type,ast.Name) and handlers[0].type.id=='StopIteration','Installed callback dispatcher does not swallow dedicated RuntimeError deadline')
    for path in [SOURCE,HELPER]:
        t=ast.parse((ROOT/path).read_bytes());c.require(not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','step','make_dual','dual_level','lstsq','svd') for n in ast.walk(t)),'No AD/update/auxiliary fit')
    installed=(ROOT/'.venv/Lib/site-packages/scipy/optimize/_lbfgsb_py.py').read_text('utf8');c.require('factr = ftol / np.finfo(float).eps' in installed,'Installed wrapper maps ftol0 to factr0 without a positive-only check')
    independent=read(scope['independent_selected_review_binding']['path']);c.require(independent['status']=='PASS_E448_SELECTED83_CHECKPOINT_INDEPENDENT_EXACT_REVIEW' and independent['exact_failed_sides']==2,'Completed independent selected-point review')
    paths=[SCOPE,'logs/e431_retained_screen23_20261018/LP_1_result_v1.json',independent['gradient_readback_binding']['path'],'logs/e447_phase83_feasibility_preparation_20261019/CPU_plan_v1.json']+[b['path'] for k,b in scope.items() if k.endswith('_binding') and isinstance(b,dict)]
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_E449_PREPARATION_ONLY83_PHASE_I',inputs=old['inputs']+[c.snapshot(p) for p in dict.fromkeys(paths)],sources=old['sources']+[c.snapshot(p) for p in extras],protected=old['protected'],preflight_worker_seconds=180,preflight_parent_seconds=210,solver_seconds=600,future_worker_seconds=780,future_parent_seconds=840,review_reserve_seconds=120,CPU_RSS_bytes=2<<30,output_bytes=64<<20,solver='scipy.optimize.minimize/L-BFGS-B',scipy_version='1.13.1',solver_options=dict(maxiter=500,maxfun=3000,maxcor=10,maxls=30,ftol=0.,gtol=1e-12,disp=False),maximum_solver_calls=1,preflight_solver_calls=0,initial_coefficients_binding=scope['selected_solver_outcome_binding'],variables=23,modeled_squared_rows=83,unknown_squared_curvature_rows=2842,raw_face_affine_rows=3060,total_scaled_slacks=11977,OR_alternatives=13680,objective='Phi=.5*sum(min(all11977 original scaled slacks,0)^2); analytic gradient=min(slack,0) @ original Jacobian; original coefficient distance diagnostic only',constraint_handling='All11977 slacks enter objective; no hard bounds inside L-BFGS-B. Exact acceptance still requires ALL11970/native173/42/1440/7OR; local velocity target is preserved separately from original native cap.',scales='unchanged E431 binary coefficient unit and original E438 primitive/OR scales; no recentering',checkpoint_policy='fsync every trace record; fsync temporary checkpoint then atomic replace for initial/accepted iteration only; recover matching durable trace prefix, never last trial/best point',deadline_policy='Dedicated SoftDeadline caught around one minimize call. Retain last accepted checkpoint even with no normal solver return; exact review uses worker budget after solver soft limit. Other exceptions remain STOP; parent hard watchdog retained.',preflight_deadline_gate_seconds=0,preflight_deadline_test='Exercise actual expired clock gate and durable initial checkpoint recovery at the same existing point; do not call optimizer or simulate callbacks/iterations',scientific_tolerance=0,coefficient_bounds=None,nonconvex=True,OR_ties_may_be_nonsmooth=True,automatic_retries=0,automatic_future_solve=False,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0))
    baseline=read('logs/e447_phase83_feasibility_preparation_20261019/CPU_plan_v1.json')['solver_options'];current=load('CPU_plan_v1.json')['solver_options'];c.require({k for k in baseline if baseline[k]!=current[k]}=={'ftol'} and current['ftol']==0.,'Only numeric solver option changed is ftol; method/model/objective/scales unchanged')
    save('ftol_zero_source_compatibility_v1.json',dict(status='SOURCE_COMPATIBILITY_CHECK_NOT_OPTIMIZER_EXECUTION',installed_wrapper_binding=c.snapshot('.venv/Lib/site-packages/scipy/optimize/_lbfgsb_py.py')['binding'],installed_mapping='factr = ftol / np.finfo(float).eps',new_ftol=0.,derived_factr=0.,official_version='1.13.1',official_Fortran_url='https://raw.githubusercontent.com/scipy/scipy/v1.13.1/scipy/optimize/lbfgsb_src/lbfgsb.f',official_input_guard_line=1742,official_input_guard='factr < 0 is invalid; zero is permitted by this source check',actual_optimizer_compatibility_not_runtime_exercised=True,exact_floating_stagnation_may_still_stop=True,scientific_tolerance=0))
    return launch(False)

def worker(actual=False):
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');prefix='actual_' if actual else 'preflight_';token=load(prefix+'consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E449_NONCE')==token['nonce'],'Owned83 Phase-I worker')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter/checkpoint opens')
    sys.addaudithook(audit)
    from assets import prepare_e433_saved_output_proxy_v1 as cached
    from assets.worker_platform_cache_e390_v1 import install
    install(cached.load('platform_metadata_v1.json')['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil,scipy
    c.require(scipy.__version__==plan['scipy_version'],'Frozen installed SciPy');process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began<(plan['future_worker_seconds'] if actual else plan['preflight_worker_seconds']) and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'Worker hard deadline/RSS/STOP')
        c.require(not any(k.split('.')[0] in ('torch','models','trainers') for k in sys.modules),'No network/framework/AD')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<plan['output_bytes'],'Owned output quota')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    scope=read(SCOPE);model=read(scope['original_full_model_binding']['path']);partial=read(scope['actual83_model_binding']['path']);point=selected_start(scope);reference=point['record']
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    A=archive(scope['original_full_arrays_binding']['path'])['primitive_response'];old=archive(scope['existing69_factor_binding']['path']);added=archive(scope['new14_factor_binding']['path']);c.require(not set(old)&set(added),'Disjoint factor archives');factors=dict(old,**added)
    from assets.mixed83_replay_e445_v1 import problem83,exact83,accounting
    from assets.feasibility_problem_e441_v1 import PhaseI
    from assets.phase83_control_e447_v1 import AcceptedJournal,SolverClock,SoftDeadline,solve_once
    x0=read('logs/e431_retained_screen23_20261018/LP_1_result_v1.json')['x'];problem=problem83(np,model,A,partial['rows'],factors,x0,budget,c.require);phase=PhaseI(problem,c.require);z=np.asarray(point['coefficients'])/problem.sigma
    c.require(z.tolist()==point['z'] and problem.sigma==point['sigma'],'Exact stored starting vector and original binary coefficient unit')
    old_scales=archive(scope['original_scale_arrays_binding']['path']);c.require(np.array_equal(problem.scale,old_scales['primitive_binary_scales']) and np.array_equal(problem.OR_scale,old_scales['OR_binary_scales']),'All original binary scales identical')
    phi,g,state=phase.evaluate(z)
    c.require(phi==reference['Phi'] and np.array_equal(g,np.asarray(reference['gradient'])) and problem.evaluations==1 and state[6]==reference['OR_records'],'Real selected-point Phi/gradient/OR exactly match actual saved checkpoint')
    reviewed=read(scope['independent_selected_review_binding']['path']);gradient_records=read(reviewed['gradient_readback_binding']['path'])['rows'];known={(v['primitive_index'],v['direction_index']):v['independent_selected_point_gradient'] for v in gradient_records};checked=0
    for i in problem.rows:
        for j in range(23):
            want=known[i,j];c.require(abs(float(state[5][i,j])-want)<=1e-8+1e-7*abs(want),'All1909 genuine selected-point factor derivatives agree with independent prior readback');checked+=1
    c.require(checked==1909,'Complete83x23 fixed-point derivative checks')
    with (OUT/(prefix+'initial83_callbacks_v1.npz')).open('xb') as f:np.savez(f,coefficients=np.asarray(point['coefficients']),z=z,primitive_values=state[4],primitive_gradient=state[5],constraint_slacks=state[2],constraint_Jacobian=state[3],feasibility_gradient=g,primitive_binary_scales=problem.scale,OR_binary_scales=np.asarray(problem.OR_scale));f.flush();os.fsync(f.fileno())
    callback_binding=c.snapshot(NS+'/'+prefix+'initial83_callbacks_v1.npz',budget)['binding']
    selected=point['coefficients'];solver_calls=0;deadline_gate_checked=False;seed_record=None
    with AcceptedJournal(OUT,prefix,c.require) as journal:
        seed_record=journal.record('initial',z,phi,g,state)
        if actual:
            c.require(plan['future_worker_seconds']-(time.monotonic()-began)>=plan['solver_seconds']+plan['review_reserve_seconds'],'Enough hard-worker budget for600sec solver plus120sec reserved exact review')
            save('actual_solver_started_v1.json',dict(method=plan['solver'],options=plan['solver_options'],maximum_calls=1,solver_seconds=plan['solver_seconds'],initial_coefficients_binding=scope['selected_solver_outcome_binding']))
            clock=SolverClock(plan['solver_seconds'],budget)
            outcome=solve_once(phase,z,plan['solver_options'],clock,journal,c.require);solver_calls=1;selected=(np.asarray(outcome['selected_z'],dtype=np.float64)*problem.sigma).tolist()
            c.require(len(selected)==23 and np.isfinite(selected).all(),'Finite selected accepted checkpoint, no trial post-selection')
            outcome.update(solver_calls=1,solver_seconds=time.monotonic()-clock.started,selected_coefficients=selected,checkpoint_binding=c.snapshot(NS+'/'+prefix+'accepted_checkpoint_v1.json',budget)['binding'],trace_binding=c.snapshot(NS+'/'+prefix+'solver_trace_v1.jsonl',budget)['binding'])
            save('actual_solver_outcome_v1.json',outcome)
        else:
            # Real expired timer gate, same existing point; no fake optimizer,
            # fake iteration or substituted numerical callback is exercised.
            clock=SolverClock(plan['preflight_deadline_gate_seconds'],budget)
            try:clock.check()
            except SoftDeadline:deadline_gate_checked=True
            recovered=journal.recover()
            c.require(deadline_gate_checked and recovered==seed_record and recovered['z']==point['z'] and journal.iterations==journal.evaluations==0,'Expired gate recovers exact durable initial point, without solver or fictitious accepted iteration')
    if actual:
        exact=exact83(model,A,partial['rows'],factors,selected,budget,c.require)
        exact_binding=save('actual_exact83_review_v1.json',dict(coefficients=selected,**exact))
    else:
        exact=read(scope['selected_exact_review_binding']['path']);c.require(exact['coefficients']==point['coefficients'] and len(exact['violations'])==2 and not exact['exact_mixed_surrogate_passed'] and exact['modeled_squared_rows']==83 and exact['scientific_tolerance']==0,'Reuse already independently verified exact rejection under binding checks')
        exact_binding=scope['selected_exact_review_binding'];c.require(problem.evaluations==1 and solver_calls==0,'No optimizer or new coefficient evaluations during preparation')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    budget();save(prefix+'CPU_review_v1.json',dict(status='PASS_E449_ONE83_PHASE_I_RUN_AND_EXACT_REVIEW' if actual else 'PASS_E449_REAL83_START_PREFLIGHT_NO_OPTIMIZER',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,solver_calls=solver_calls,starting_existing_point_evaluations=1,model_callback_evaluations=problem.evaluations,starting_Phi=phi,starting_gradient=[float(v) for v in g],starting_gradient_norm=float(np.linalg.norm(g)),starting_scaled_Linf=reference['scaled_Linf'],original_scales_identical=True,counts=accounting(model,partial['rows'],c.require),callbacks_reference_binding=callback_binding,fixed_point_factor_derivative_checks=1909,exact_review_binding=exact_binding,exact_passed=exact['exact_mixed_surrogate_passed'],exact_failed_sides=len(exact['violations']),durable_checkpoint_binding=c.snapshot(NS+'/'+prefix+'accepted_checkpoint_v1.json',budget)['binding'],durable_trace_binding=c.snapshot(NS+'/'+prefix+'solver_trace_v1.jsonl',budget)['binding'],real_expired_timer_gate_exercised=deadline_gate_checked,optimizer_interruption_runtime_exercised=bool(actual and outcome['termination']=='SOFT_DEADLINE'),preflight_exact_review_reused=not actual,parameter_map_open_attempts=attempts,new_coefficients=int(actual and selected!=point['coefficients']),new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,real_quality='147/173_NOT_REEVALUATED'))

def launch(actual=False):
    c.framework_free();plan=load('CPU_plan_v1.json');prefix='actual_' if actual else 'preflight_'
    if actual:
        ready=load('startup_acceptance_v1.json');c.require(ready['status']=='PASS_E449_ONE83_PHASE_I_EXECUTOR_PREPARED_NO_SOLVE' and c.snapshot(NS+'/CPU_plan_v1.json')['binding']==ready['plan_binding'],'Frozen independently accepted83 preparation')
        for key in ['preflight_review_binding','preflight_outcome_binding','independent_review_binding']:c.require(c.snapshot(ready[key]['path'])['binding']==ready[key],'Accepted preparation evidence unchanged')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    c.require(not (OUT/(prefix+'consumed_v1.json')).exists(),'Once-only phase; no automatic repeat');nonce=uuid.uuid4().hex;save(prefix+'consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce))
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<(plan['future_parent_seconds'] if actual else plan['preflight_parent_seconds']) and not (OUT/'STOP.json').exists(),'Owned parent hard deadline/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(v['rss_bytes'] for v in members.values())<plan['CPU_RSS_bytes'],'One CPU worker2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/(prefix+'stdout.txt')).open('xb') as stdout,(OUT/(prefix+'stderr.txt')).open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--actual-worker' if actual else '--preflight-worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E449_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Owned83 Phase-I worker completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original owned resources closed')
    status='PASS_E449_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E449_PHASE_NO_AUTOMATIC_REPEAT'
    save(prefix+'CPU_outcome_v1.json',dict(status=status,errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began));print(json.dumps(dict(status=status,actual=actual,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:sys.exit(prepare())
    elif sys.argv[1:]==['--run']:sys.exit(launch(True))
    elif sys.argv[1:]==['--preflight-worker']:worker(False)
    elif sys.argv[1:]==['--actual-worker']:worker(True)
    else:raise SystemExit('Use --prepare or --run')
