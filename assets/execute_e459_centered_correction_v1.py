# coding: utf-8
"""One real center preflight, one SLSQP call, one selected exact83 review."""
from pathlib import Path
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/execute_e459_centered_correction_v1.py';HELPER='assets/centered_problem_e459_v1.py'
NS='logs/e459_centered_constraint_correction_20261019';OUT=ROOT/NS
SCOPE='logs/e458_span_left_arm_factor_20261019/next_one_CPU_centered_constraint_correction_scope_v1.json'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded correction artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

class Journal:
    def __init__(self):
        self.stream=(OUT/'solver_trace_v1.jsonl').open('xb');self.sequence=0;self.start=time.monotonic();self.counts=dict(objective=0,objective_jacobian=0,inequality=0,inequality_jacobian=0,accepted_callback=0)
    def record(self,kind,z,state):
        self.sequence+=1;r=dict(sequence=self.sequence,seconds=time.monotonic()-self.start,kind=kind,z=[float(v) for v in z],objective=float(state[0]),objective_gradient=[float(v) for v in state[1]],minimum_scaled_slack=float(min(state[2])),numeric_failed_slacks=sum(float(v)<0 for v in state[2]),OR_records=state[6],actual_callback_counts=dict(self.counts))
        raw=(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');self.stream.write(raw);self.stream.flush();os.fsync(self.stream.fileno())
        if kind in ('initial','accepted_callback'):
            value=dict(record=r,trace_end=self.stream.tell());temporary=OUT/'accepted_checkpoint_v1.tmp'
            with temporary.open('wb') as f:f.write((json.dumps(value,sort_keys=True,separators=(',',':'))+'\n').encode('utf8'));f.flush();os.fsync(f.fileno())
            os.replace(temporary,OUT/'accepted_checkpoint_v1.json')
        return r
    def recover(self):
        value=load('accepted_checkpoint_v1.json')
        with (OUT/'solver_trace_v1.jsonl').open('rb') as f:raw=f.read(value['trace_end'])
        c.require(raw.endswith(b'\n') and json.loads(raw.splitlines()[-1])==value['record'],'Last accepted/initial checkpoint bound to durable trace prefix')
        return value['record']

def independent_numeric_preflight(np,problem,model,A,rows,factors,centered,state,budget):
    x=list(centered['center_coefficients']);lookup={r['primitive_index']:r for r in rows};vs=[];gs=[];coordinates=0;grad_checks=0
    for i,row in enumerate(model['primitive_rows']):
        if i%16==0:budget()
        if i in lookup:
            a=centered['center_residual'] if i==44 else factors[f'anchor_residual_{i}'];J=centered['current_residual_jacobian'] if i==44 else factors[f'residual_jacobian_{i}'];n=lookup[i]['normalization_denominator']
            r=[float(v) for v in a] if i==44 else [float(v)+math.fsum(float(J[k,j])*x[j] for j in range(23)) for k,v in enumerate(a)]
            v=math.fsum(t*t for t in r)/n;g=[2*math.fsum(float(J[k,j])*t for k,t in enumerate(r))/n for j in range(23)];coordinates+=len(a);grad_checks+=23
        else:v=row['base']+math.fsum(float(A[i,j])*x[j] for j in range(23));g=[float(v) for v in A[i]]
        vs.append(v);gs.append(g)
        c.require(abs(float(state[4][i])-v)<=1e-10+1e-9*abs(v),'Independent same-center primitive value')
        c.require(all(abs(float(a)-b)<=1e-8+1e-7*abs(b) for a,b in zip(state[5][i],g)),'Independent all83/affine current gradients')
    slacks=[];jac=[]
    for i,row in enumerate(model['primitive_rows']):
        s=float(problem.scale[i]);v=vs[i]
        slacks.extend([(float(row['upper_exact'])-v)*s,(v-float(row['lower_exact']))*s]);jac.extend([[-t*s*problem.sigma for t in gs[i]],[t*s*problem.sigma for t in gs[i]]])
    for k,group in enumerate(model['existential_obligations']):
        ids=group['candidate_primitive_indices'];ge=group['operator']=='some_cell_ge';v=(max if ge else min)(vs[i] for i in ids);active=[i for i in ids if vs[i]==v];sign=1 if ge else -1;s=problem.OR_scale[k]
        slacks.append(sign*(v-float(group['bound_exact']))*s);jac.append([sign*math.fsum(gs[i][j] for i in active)/len(active)*s*problem.sigma for j in range(23)])
    for k,(v,g) in enumerate(zip(slacks,jac)):
        if k%128==0:budget()
        if k<11970:
            i=k//2;sv=(1e-10+1e-9*abs(vs[i]))*problem.scale[i];limits=[(1e-8+1e-7*abs(t))*problem.scale[i]*problem.sigma for t in gs[i]]
        else:
            group=model['existential_obligations'][k-11970];s=problem.OR_scale[k-11970];ids=group['candidate_primitive_indices'];sv=max(1e-10+1e-9*abs(vs[i]) for i in ids)*s
            # Permit a different extremal row only when scalar arithmetic gates
            # cannot distinguish it; this is numerical readback, not acceptance.
            extreme=(max if group['operator']=='some_cell_ge' else min)(vs[i] for i in ids);possible=[i for i in ids if abs(vs[i]-extreme)<=2*sv/s]
            limits=[max(abs((1 if group['operator']=='some_cell_ge' else -1)*gs[i][j]*s*problem.sigma-g[j])+(1e-8+1e-7*abs(gs[i][j]))*s*problem.sigma for i in possible) for j in range(23)]
        c.require(abs(float(state[2][k])-v)<=sv+8*math.ulp(v),'All11977 actual same-center slacks')
        c.require(all(abs(float(a)-b)<=lim+8*math.ulp(b) for a,b,lim in zip(state[3][k],g,limits)),'All11977x23 actual same-center analytic constraint Jacobian coordinates')
    c.require(coordinates==321198 and grad_checks==1909 and len(slacks)==11977,'Full83/11977/1909 callback coverage')
    return dict(primitive_values=5985,factor_coordinates=coordinates,factor_gradient_coordinates=grad_checks,inequality_rows=len(slacks),Jacobian_coordinates=11977*23,scientific_tolerance=0,numerical_readback_gates_do_not_relax_scientific_bounds=True)

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');scope=read(SCOPE);token=load('CPU_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E459_NONCE')==token['nonce'],'Original owned correction worker')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter maps/checkpoints')
        if event=='subprocess.Popen':raise RuntimeError('One correction worker forbids child processes')
    sys.addaudithook(audit);physical_plan=read(scope['original_physical_plan_binding']['path'])
    from assets.worker_platform_cache_e390_v1 import install
    install(read(physical_plan['platform_binding']['path'])['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,scipy,psutil
    c.require(scipy.__version__=='1.13.1','Installed frozen SciPy SLSQP version');process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.require(time.monotonic()-began<300,'CORRECTION_WORKER_WALL_LIMIT');c.require(peak<2<<30,'CORRECTION_WORKER_RSS_LIMIT');c.require(not (OUT/'STOP.json').exists(),'CORRECTION_EXPLICIT_STOP')
        c.require(not any(k.split('.')[0] in ('torch','models','trainers') for k in sys.modules),'No ML/network imports')
        c.require(sum(v.stat().st_size for v in OUT.iterdir() if v.is_file())<32<<20,'Correction output32MiB')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    model=read(scope['original_full_model_binding']['path']);partial=read(scope['actual83_model_binding']['path']);A=archive(scope['original_full_arrays_binding']['path'])['primitive_response'];factors={}
    for key in ('existing69_factor_binding','new14_factor_binding'):
        bank=archive(scope[key]['path']);c.require(not set(bank)&set(factors),'Disjoint original factor keys');factors.update(bank)
    centered=archive(scope['centered_factor_binding']['path']);original=read(scope['coefficient_binding']['path'])['coefficients'];c.require(list(centered['center_coefficients'])==original,'One unchanged center')
    from assets.centered_problem_e459_v1 import CenteredProblem,exact_centered
    from assets.mixed83_replay_e445_v1 import accounting
    counts=accounting(model,partial['rows'],c.require);problem=CenteredProblem(np,model,A,partial['rows'],factors,read(scope['scale_reference_coefficients_binding']['path'])['x'],centered,budget,c.require)
    scales=archive(scope['original_scale_arrays_binding']['path']);c.require(problem.sigma==float(scales['single_binary_coefficient_scale'][0])==.015625 and np.array_equal(problem.scale,scales['primitive_binary_scales']) and np.array_equal(problem.OR_scale,scales['OR_binary_scales']),'Original coefficient/row/OR scales unchanged')
    state=problem.evaluate(problem.z_center);c.require(state[0]==0 and not state[1].any(),'Distance objective exactly zero at original center')
    numeric=independent_numeric_preflight(np,problem,model,A,partial['rows'],factors,centered,state,budget)
    center_exact=exact_centered(model,A,partial['rows'],factors,original,centered,budget);ce=save('same_center_exact83_review_v1.json',center_exact)
    c.require([v['original_side_index'] for v in center_exact['violations']]==[88] and center_exact['passed_surrogate_native173']==172 and center_exact['passed_surrogate_canonical42']==41 and center_exact['passed_exact_floor1440']==1440 and all(g['passed'] for g in center_exact['all_OR_groups']),'Actual center reproduces exactly the one known physical guard failure before any solve')
    with (OUT/'same_center_callbacks_v1.npz').open('xb') as f:np.savez(f,coefficients=np.asarray(original),primitive_values=state[4],primitive_gradients=state[5],slacks=state[2],constraint_Jacobian=state[3],primitive_binary_scales=problem.scale,OR_binary_scales=np.asarray(problem.OR_scale));f.flush();os.fsync(f.fileno())
    preflight=save('same_center_runtime_preflight_v1.json',dict(status='PASS_REAL_CENTERED83_PREFLIGHT_BEFORE_OPTIMIZER',numeric_readback=numeric,exact_review_binding=ce,callback_binding=c.snapshot(NS+'/same_center_callbacks_v1.npz',budget)['binding'],original_scales_unchanged=True,counts=counts,solver_calls=0,new_coefficients=0))
    from scipy.optimize import minimize
    from assets.phase83_control_e447_v1 import SoftDeadline,SolverClock
    journal=Journal();journal.record('initial',problem.z_center,state);clock=SolverClock(120,budget)
    def call(kind,z,index):
        clock.check();journal.counts[kind]+=1;s=problem.evaluate(z);journal.record(kind,z,s);clock.check();return s[index]
    def accepted(z):
        clock.check();journal.counts['accepted_callback']+=1;journal.record('accepted_callback',z,problem.evaluate(z));clock.check()
    save('one_solver_started_v1.json',dict(solver=scope['solver'],options=scope['solver_options'],maximum_solver_calls=1,solver_seconds=120,preflight_binding=preflight))
    started=time.monotonic();termination='NORMAL_NUMERICAL_RETURN';normal=None
    try:
        result=minimize(lambda z:call('objective',z,0),problem.z_center.copy(),jac=lambda z:call('objective_jacobian',z,1),method='SLSQP',constraints=[dict(type='ineq',fun=lambda z:call('inequality',z,2),jac=lambda z:call('inequality_jacobian',z,3))],options=scope['solver_options'],callback=accepted)
        chosen=np.asarray(result.x,dtype=np.float64);selection=journal.record('normal_return',chosen,problem.evaluate(chosen));normal=dict(success=bool(result.success),status=int(result.status),message=str(result.message),nit=int(result.nit),nfev=int(result.nfev));last=journal.recover()
    except SoftDeadline as exc:
        termination='SOFT_DEADLINE';last=journal.recover();chosen=np.asarray(last['z']);selection=last;normal=None
    finally:journal.stream.close()
    selected=(chosen*problem.sigma).tolist();c.require(len(selected)==23 and all(math.isfinite(v) for v in selected),'Finite one selected normal-return or last-accepted vector')
    so=save('one_solver_outcome_v1.json',dict(solver_calls=1,termination=termination,normal_result=normal,solver_seconds=time.monotonic()-started,selected_z=chosen.tolist(),selected_coefficients=selected,selection_trace_sequence=selection['sequence'],selection_kind=selection['kind'],last_accepted_checkpoint_sequence=last['sequence'],actual_callback_counts=journal.counts,model_evaluations=problem.evaluations,coefficient_distance=.5*float((chosen-problem.z_center)@(chosen-problem.z_center)),numerical_success_is_not_scientific_admission=True))
    selected_binding=save('one_selected_coefficients_v1.json',dict(status='UNADMITTED_SELECTED_CENTERED83_CORRECTION',coefficients=selected,solver_outcome_binding=so,real_parameter_point=False))
    exact=exact_centered(model,A,partial['rows'],factors,selected,centered,budget);eb=save('one_selected_exact83_review_v1.json',exact)
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E459_ONE_CENTERED_CORRECTION_AND_FULL_EXACT_REVIEW_COMPLETED',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,preflight_binding=preflight,solver_outcome_binding=so,selected_coefficients_binding=selected_binding,selected_exact_review_binding=eb,solver_calls=1,selected_correction_vectors=1,exact_passed=exact['exact_mixed_surrogate_passed'],exact_failed_sides=len(exact['violations']),passed_native173=exact['passed_surrogate_native173'],passed_canonical42=exact['passed_surrogate_canonical42'],passed_floor1440=exact['passed_exact_floor1440'],OR_groups_passed=sum(g['passed'] for g in exact['all_OR_groups']),parameter_map_open_attempts=attempts,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,real_quality='147/173_NOT_REEVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'One fresh correction attempt, no retry');scope=read(SCOPE);prior=read(scope['centered_CPU_plan_binding']['path'])
    from assets.finalize_e431_screen23_v1 import closed
    outcome=read(scope['centered_CPU_outcome_binding']['path']);c.require(not outcome['errors'] and closed(outcome['owned_cleanup']),'Original centered factor worker closed')
    for key,b in scope.items():
        if key.endswith('_binding'):c.require(c.snapshot(b['path'])['binding']==b,'Frozen correction scope')
    for snap in prior['inputs']+prior['sources']+prior['protected']:c.verify(snap)
    c.require(scope['solver_options']==dict(maxiter=200,ftol=1e-14,disp=False) and scope['maximum_solver_calls']==1 and scope['solver_seconds']==120 and scope['worker_seconds']==300,'Original frozen single-call recipe')
    sources=[SOURCE,HELPER,'assets/correction_problem_e438_v1.py','assets/mixed83_replay_e445_v1.py','assets/phase83_control_e447_v1.py']
    for source in sources:compile((ROOT/source).read_bytes(),source,'exec')
    tree=ast.parse((ROOT/SOURCE).read_bytes());c.require(sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='minimize' for n in ast.walk(tree))==1,'Exactly one optimizer invocation in actual worker')
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_ONE_CENTERED83_PREFLIGHT_SLSQP_AND_EXACT_REVIEW',inputs=prior['inputs']+[c.snapshot(SCOPE)]+[c.snapshot(b['path']) for key,b in scope.items() if key.endswith('_binding')],sources=prior['sources']+[c.snapshot(s) for s in sources],protected=prior['protected'],worker_seconds=300,parent_seconds=330,solver_seconds=120,CPU_RSS_bytes=2<<30,output_bytes=32<<20,solver_options=scope['solver_options'],maximum_solver_calls=1,automatic_retries=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic();observations=dict(peak_member_count=0,peak_RSS_bytes=0,last_members={},violated_predicate=None)
    def budget():
        c.require(time.monotonic()-began<330,'CORRECTION_PARENT_WALL_LIMIT');c.require(not (OUT/'STOP.json').exists(),'CORRECTION_PARENT_STOP')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());observations.update(peak_member_count=max(observations['peak_member_count'],len(members)),peak_RSS_bytes=max(observations['peak_RSS_bytes'],rss),last_members=members)
            if len(members)>1:observations['violated_predicate']='MEMBER_COUNT';raise RuntimeError('CORRECTION_PARENT_MEMBER_COUNT_LIMIT')
            if rss>=2<<30:observations['violated_predicate']='RSS_BYTES';raise RuntimeError('CORRECTION_PARENT_RSS_LIMIT')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E459_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'One correction plus full exact review completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Correction native resources closed')
    result=dict(status='PASS_E459_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E459_NO_AUTOMATIC_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,parent_resource_observations=observations);save('CPU_outcome_v1.json',result);print(json.dumps(dict(status=result['status'],errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
