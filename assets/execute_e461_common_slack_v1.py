# coding: utf-8
"""One certified24 common-slack SLSQP call and original exact83/native review."""
from pathlib import Path
import ast,json,math,os,subprocess,sys,time,uuid
from fractions import Fraction as F
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/execute_e461_common_slack_v1.py';HELPER='assets/certified_problem_e461_v1.py'
NS='logs/e461_certified_common_slack_20261019';OUT=ROOT/NS
SCOPE='logs/e460_exact_boundary_arithmetic_20261019/next_one_CPU_certified_common_slack_execution_scope_v1.json'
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
        c.require(len(z)==24 and all(math.isfinite(float(v)) for v in z),'Finite actual24 journal/checkpoint')
        self.sequence+=1;r=dict(sequence=self.sequence,seconds=time.monotonic()-self.start,kind=kind,z=[float(v) for v in z],objective=float(state[0]),objective_gradient=[float(v) for v in state[1]],minimum_certified_h=float(min(state[2])),certified_failed_h=sum(float(v)<0 for v in state[2]),minimum_original_conservative_slack=min(v for _,s,v in state[4]['slacks']),original_exact_failed_slacks=sum(s<0 for _,s,v in state[4]['slacks']),OR_records=state[4]['OR'],actual_callback_counts=dict(self.counts))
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


def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');scope=read(SCOPE);token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E461_NONCE')==token['nonce'],'Original owned common-slack worker')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter maps/checkpoints')
        if event=='subprocess.Popen':raise RuntimeError('One CPU worker forbids child processes')
    sys.addaudithook(audit);physical_plan=read(scope['original_physical_plan_binding']['path'])
    from assets.worker_platform_cache_e390_v1 import install
    install(read(physical_plan['platform_binding']['path'])['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,scipy,psutil
    c.require(scipy.__version__=='1.13.1','Installed frozen SciPy SLSQP version');process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.require(time.monotonic()-began<1200,'COMMON_SLACK_WORKER_WALL_LIMIT');c.require(peak<2<<30,'COMMON_SLACK_WORKER_RSS_LIMIT');c.require(not (OUT/'STOP.json').exists(),'COMMON_SLACK_EXPLICIT_STOP')
        c.require(not any(k.split('.')[0] in ('torch','models','trainers') for k in sys.modules),'No ML/network imports')
        c.require(sum(v.stat().st_size for v in OUT.iterdir() if v.is_file())<32<<20,'Common-slack output32MiB')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    model=read(scope['original_full_model_binding']['path']);partial=read(scope['actual83_model_binding']['path']);A=archive(scope['original_full_arrays_binding']['path'])['primitive_response'];factors={}
    for key in ('existing69_factor_binding','new14_factor_binding'):
        bank=archive(scope[key]['path']);c.require(not set(bank)&set(factors),'Disjoint original factor keys');factors.update(bank)
    centered=archive(scope['centered_factor_binding']['path']);original=read(scope['coefficient_binding']['path'])['coefficients'];c.require(list(centered['center_coefficients'])==original,'One unchanged E452 expansion center')
    from assets.centered_problem_e459_v1 import CenteredProblem
    from assets.certified_problem_e461_v1 import CertifiedProblem,review_values,fraction_record
    from assets.certified_boundary_e460_v1 import down,upper_common_slack_bound
    from assets.mixed83_replay_e445_v1 import accounting
    counts=accounting(model,partial['rows'],c.require)
    numeric=CenteredProblem(np,model,A,partial['rows'],factors,read('logs/e431_retained_screen23_20261018/LP_1_result_v1.json')['x'],centered,budget,c.require)
    scales=archive(scope['original_scale_arrays_binding']['path']);c.require(numeric.sigma==float(scales['single_binary_coefficient_scale'][0])==.015625 and np.array_equal(numeric.scale,scales['primitive_binary_scales']) and np.array_equal(numeric.OR_scale,scales['OR_binary_scales']),'Original coefficient/row/OR scales unchanged')
    problem=CertifiedProblem(np,numeric,model,A,partial['rows'],factors,centered,budget,c.require)
    existing=read(scope['selected_coefficient_binding']['path'])['coefficients'];reference=read(scope['certified_callback_binding']['path']);margins=read(scope['all_margin_binding']['path'])
    u0=np.asarray([v/numeric.sigma for v in existing]+[min(v['conservative_float_slack'] for v in reference['rows'])]);state=problem.evaluate(u0);problem.pin(u0);energy=state[4]
    c.require(energy['coefficients']==existing==margins['coefficients'],'Preflight exactly archived E45923-vector')
    c.require(len(energy['slacks'])==11977 and state[3].shape==(11977,24),'Complete24-variable original constraints')
    for i,(index,value,converted) in enumerate(energy['slacks']):
        if i%128==0:budget()
        expected=reference['rows'][i];q=expected['exact_scaled_slack'];c.require(index==expected['original_constraint_index']==i and value==F(int(q['numerator']),int(q['denominator'])) and converted.hex()==expected['conservative_float_hex'],'Every exact original slack and directed conversion matches E460')
        h=F(float(state[2][i]));target=value-F(float(u0[23]));c.require(h<=target<F(math.nextafter(float(h),math.inf)),'All11977 direct subtraction directed certificates')
    c.require([i for i,s,v in energy['slacks'] if s<0]==[19,25,33,98] and min(state[2])>=0,'Original four deficits exposed; only auxiliary t makes initial epigraph feasible')
    for i,row in enumerate(margins['primitive_rows']):
        if i%64==0:budget()
        q=row['value_exact'];c.require(energy['values'][i]==F(int(q['numerator']),int(q['denominator'])),'All5985 exact energies reproduce independent E460')
        c.require(all(abs(float(a)-b)<=1e-8+1e-7*abs(b) for a,b in zip(energy['primitive_gradients'][i],row['gradient_in_original_coefficient_units'])),'All5985x23 analytic primitive responses numerical readback')
        expected=np.asarray(row['gradient_in_original_coefficient_units'])*numeric.scale[i]*numeric.sigma
        limits=(1e-8+1e-7*np.abs(row['gradient_in_original_coefficient_units']))*numeric.scale[i]*numeric.sigma
        c.require(np.all(np.abs(state[3][2*i,:23]+expected)<=limits) and np.all(np.abs(state[3][2*i+1,:23]-expected)<=limits),'All11970x23 original side derivatives')
    for k,g in enumerate(model['existential_obligations']):
        ge=g['operator']=='some_cell_ge';ids=g['candidate_primitive_indices'];extreme=(max if ge else min)(energy['values'][i] for i in ids);active=[i for i in ids if energy['values'][i]==extreme]
        expected=(1 if ge else -1)*np.mean([margins['primitive_rows'][i]['gradient_in_original_coefficient_units'] for i in active],axis=0)*numeric.sigma*numeric.OR_scale[k]
        limit=np.max([(1e-8+1e-7*np.abs(margins['primitive_rows'][i]['gradient_in_original_coefficient_units'])) for i in active],axis=0)*numeric.sigma*numeric.OR_scale[k]
        c.require(np.all(np.abs(state[3][11970+k,:23]-expected)<=limit),'All exact-active OR derivative coordinates')
    c.require(np.array_equal(state[3][:,23],-np.ones(11977)) and np.array_equal(state[1],np.asarray([0.]*23+[-1.])),'Actual auxiliary constraint/objective derivatives')
    initial_review=review_values(model,energy['values'],existing,budget);oldreview=read(scope['selected_exact_review_binding']['path'])
    c.require(initial_review==oldreview,'Full original exact/native169/canonical39/floor1440/OR7 preflight reproduces E459')
    preflight=save('same_existing_point_runtime_preflight_v1.json',dict(status='PASS_REAL_CERTIFIED24_PREFLIGHT_BEFORE_OPTIMIZER',primitive_values=5985,original_slacks=11977,Jacobian_coordinates=11977*24,original_exact_failed_sides=[19,25,33,98],passed_native173=169,passed_canonical42=39,passed_floor1440=1440,passed_OR7=7,initial_auxiliary_t=float(u0[23]),initial_minimum_h=float(min(state[2])),coefficient_scale=numeric.sigma,all_original_scales_unchanged=True,exact_interval_objective_upper_bound=fraction_record(upper_common_slack_bound(model,numeric.scale)),counts=counts,solver_calls=0,new_coefficient_vectors=0,scientific_tolerance=0,numerical_derivative_gates_do_not_relax_acceptance=True))
    from scipy.optimize import minimize
    from assets.phase83_control_e447_v1 import SoftDeadline,SolverClock
    journal=Journal();journal.record('initial',u0,state);clock=SolverClock(900,budget);problem.active_check=clock.check
    def call(kind,u,index):
        clock.check();journal.counts[kind]+=1;s=problem.evaluate(u);journal.record(kind,u,s);clock.check();return s[index]
    def accepted(u):
        clock.check();journal.counts['accepted_callback']+=1;s=problem.evaluate(u);journal.record('accepted_callback',u,s);problem.pin(u);clock.check()
    save('one_solver_started_v1.json',dict(solver=scope['solver'],options=scope['solver_options'],maximum_solver_calls=1,solver_seconds=900,preflight_binding=preflight))
    started=time.monotonic();termination='NORMAL_NUMERICAL_RETURN';normal=None
    try:
        result=minimize(lambda u:call('objective',u,0),u0.copy(),jac=lambda u:call('objective_jacobian',u,1),method='SLSQP',constraints=[dict(type='ineq',fun=lambda u:call('inequality',u,2),jac=lambda u:call('inequality_jacobian',u,3))],options=scope['solver_options'],callback=accepted)
        problem.active_check=None;chosen=np.asarray(result.x,dtype=np.float64);selection=journal.record('normal_return',chosen,problem.evaluate(chosen));normal=dict(success=bool(result.success),status=int(result.status),message=str(result.message),nit=int(result.nit),nfev=int(result.nfev),njev=int(result.njev));last=journal.recover()
    except SoftDeadline:
        problem.active_check=None;termination='SOFT_DEADLINE';last=journal.recover();chosen=np.asarray(last['z']);selection=last;normal=None
    finally:problem.active_check=None;journal.stream.close()
    selected=(chosen[:23]*numeric.sigma).tolist();c.require(len(selected)==23 and all(math.isfinite(v) for v in selected),'Finite one normal-return or accepted23-vector, no repair')
    so=save('one_solver_outcome_v1.json',dict(solver_calls=1,termination=termination,normal_result=normal,solver_seconds=time.monotonic()-started,selected_u24=chosen.tolist(),selected_coefficients=selected,auxiliary_t=float(chosen[23]),selection_trace_sequence=selection['sequence'],selection_kind=selection['kind'],last_accepted_checkpoint_sequence=last['sequence'],actual_callback_counts=journal.counts,completed_exact_energy_passes=problem.passes,exact_energy_seconds=problem.exact_seconds,coefficient_cache_hits=problem.cache_hits,numerical_success_is_not_scientific_admission=True))
    selected_binding=save('one_selected_coefficients_v1.json',dict(status='UNADMITTED_SELECTED_LOCAL_COMMON_SLACK_CANDIDATE',coefficients=selected,auxiliary_t=float(chosen[23]),solver_outcome_binding=so,real_parameter_point=False))
    energy=problem.energy(chosen);exact=review_values(model,energy['values'],selected,budget);eb=save('one_selected_exact83_review_v1.json',exact);t=F(float(chosen[23]));minimum=min(s for i,s,v in energy['slacks'])
    strict=t>0 and minimum>=t and exact['exact_mixed_surrogate_passed'];epigraph_failures=[i for i,s,v in energy['slacks'] if s<t]
    certificate=save('one_selected_original_slack_certificate_v1.json',dict(status='STRICT_LOCAL_INTERIOR_WITNESS' if strict else 'NO_STRICT_LOCAL_INTERIOR_WITNESS',auxiliary_t=fraction_record(t),minimum_original_exact_slack=fraction_record(minimum),strict_local_interior=strict,original_slacks_at_least_t=not epigraph_failures,failed_epigraph_rows=epigraph_failures,all11977_slacks=[dict(original_constraint_index=i,exact_scaled_slack=fraction_record(s),conservative_float_slack=v) for i,s,v in energy['slacks']],original_exact_review_binding=eb,physical_proxy_evaluated=False,real_quality_evaluated=False))
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E461_ONE_COMMON_SLACK_CALL_AND_FULL_EXACT_REVIEW_COMPLETED',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,preflight_binding=preflight,solver_outcome_binding=so,selected_coefficients_binding=selected_binding,selected_exact_review_binding=eb,strict_certificate_binding=certificate,solver_calls=1,selected_coefficient_vectors=1,strict_local_interior=strict,auxiliary_t=float(t),minimum_original_exact_slack=float(minimum),failed_epigraph_rows=epigraph_failures,exact_passed=exact['exact_mixed_surrogate_passed'],exact_failed_sides=len(exact['violations']),passed_native173=exact['passed_surrogate_native173'],passed_canonical42=exact['passed_surrogate_canonical42'],passed_floor1440=exact['passed_exact_floor1440'],OR_groups_passed=sum(g['passed'] for g in exact['all_OR_groups']),completed_exact_energy_passes=problem.passes,exact_energy_seconds=problem.exact_seconds,coefficient_cache_hits=problem.cache_hits,parameter_map_open_attempts=attempts,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,real_quality='147/173_NOT_REEVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'One fresh correction attempt, no retry');scope=read(SCOPE);prior=read(scope['arithmetic_CPU_plan_binding']['path'])
    from assets.finalize_e431_screen23_v1 import closed
    outcome=read(scope['arithmetic_CPU_outcome_binding']['path']);c.require(not outcome['errors'] and closed(outcome['owned_cleanup']),'Original centered factor worker closed')
    for key,b in scope.items():
        if key.endswith('_binding'):c.require(c.snapshot(b['path'])['binding']==b,'Frozen correction scope')
    for snap in prior['inputs']+prior['sources']+prior['protected']:c.verify(snap)
    c.require(scope['solver_options']==dict(maxiter=100,ftol=1e-12,disp=False) and scope['maximum_solver_calls']==1 and scope['solver_seconds']==900 and scope['worker_seconds']==1200 and scope['parent_seconds']==1260,'Original frozen single-call recipe')
    sources=[SOURCE,HELPER,'assets/certified_boundary_e460_v1.py','assets/centered_problem_e459_v1.py','assets/correction_problem_e438_v1.py','assets/mixed83_replay_e445_v1.py','assets/phase83_control_e447_v1.py']
    for source in sources:compile((ROOT/source).read_bytes(),source,'exec')
    tree=ast.parse((ROOT/SOURCE).read_bytes());c.require(sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='minimize' for n in ast.walk(tree))==1,'Exactly one optimizer invocation in actual worker')
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_ONE_CERTIFIED24_COMMON_SLACK_PREFLIGHT_SLSQP_EXACT_REVIEW',inputs=prior['inputs']+[c.snapshot(SCOPE)]+[c.snapshot(b['path']) for key,b in scope.items() if key.endswith('_binding')],sources=prior['sources']+[c.snapshot(s) for s in sources],protected=prior['protected'],worker_seconds=1200,parent_seconds=1260,solver_seconds=900,CPU_RSS_bytes=2<<30,output_bytes=32<<20,solver_options=scope['solver_options'],maximum_solver_calls=1,automatic_retries=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic();observations=dict(peak_member_count=0,peak_RSS_bytes=0,last_members={},violated_predicate=None)
    def budget():
        c.require(time.monotonic()-began<1260,'CORRECTION_PARENT_WALL_LIMIT');c.require(not (OUT/'STOP.json').exists(),'CORRECTION_PARENT_STOP')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());observations.update(peak_member_count=max(observations['peak_member_count'],len(members)),peak_RSS_bytes=max(observations['peak_RSS_bytes'],rss),last_members=members)
            if len(members)>1:observations['violated_predicate']='MEMBER_COUNT';raise RuntimeError('CORRECTION_PARENT_MEMBER_COUNT_LIMIT')
            if rss>=2<<30:observations['violated_predicate']='RSS_BYTES';raise RuntimeError('CORRECTION_PARENT_RSS_LIMIT')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E461_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'One correction plus full exact review completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Correction native resources closed')
    result=dict(status='PASS_E461_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E461_NO_AUTOMATIC_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,parent_resource_observations=observations);save('CPU_outcome_v1.json',result);print(json.dumps(dict(status=result['status'],errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
