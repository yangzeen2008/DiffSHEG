# coding: utf-8
"""Read-only exact/native-binary callback audit at one existing selected point."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/audit_e460_boundary_arithmetic_v1.py';HELPER='assets/certified_boundary_e460_v1.py'
NS='logs/e460_exact_boundary_arithmetic_20261019';OUT=ROOT/NS
SCOPE='logs/e459_centered_constraint_correction_20261019/next_CPU_exact_boundary_arithmetic_preparation_scope_v1.json'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded arithmetic artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator),float_diagnostic=float(v))

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');scope=read(SCOPE);token=load('CPU_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E460_NONCE')==token['nonce'],'Owned boundary arithmetic worker')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter maps/checkpoints')
        if event=='subprocess.Popen':raise RuntimeError('No child process in arithmetic audit')
    sys.addaudithook(audit);physical=read(scope['original_physical_plan_binding']['path'])
    from assets.worker_platform_cache_e390_v1 import install
    install(read(physical['platform_binding']['path'])['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.require(time.monotonic()-began<180,'ARITHMETIC_WORKER_WALL_LIMIT');c.require(peak<2<<30,'ARITHMETIC_WORKER_RSS_LIMIT');c.require(not (OUT/'STOP.json').exists(),'ARITHMETIC_EXPLICIT_STOP')
        c.require(not any(k.split('.')[0] in ('scipy','torch','models','trainers') for k in sys.modules),'No solver/ML imports')
        c.require(sum(v.stat().st_size for v in OUT.iterdir() if v.is_file())<32<<20,'Arithmetic output32MiB')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    model=read(scope['original_full_model_binding']['path']);partial=read(scope['actual83_model_binding']['path']);candidate=read(scope['selected_coefficient_binding']['path']);expected=read(scope['selected_exact_review_binding']['path']);x=candidate['coefficients'];xf=[F(v) for v in x];c.require(x==expected['coefficients'],'Existing selected E459 vector only')
    A=archive(scope['original_full_arrays_binding']['path'])['primitive_response'];factors={}
    for key in ('existing69_factor_binding','new14_factor_binding'):
        bank=archive(scope[key]['path']);c.require(not set(bank)&set(factors),'Disjoint old factors');factors.update(bank)
    centered=archive(scope['centered_factor_binding']['path']);center=read(scope['coefficient_binding']['path'])['coefficients'];dx=[a-F(b) for a,b in zip(xf,center)]
    from assets.centered_problem_e459_v1 import CenteredProblem
    reference=read('logs/e431_retained_screen23_20261018/LP_1_result_v1.json')['x'];problem=CenteredProblem(np,model,A,partial['rows'],factors,reference,centered,budget,c.require);state=problem.evaluate(np.asarray(x)/problem.sigma)
    scales=archive(scope['original_scale_arrays_binding']['path']);c.require(np.array_equal(problem.scale,scales['primitive_binary_scales']) and np.array_equal(problem.OR_scale,scales['OR_binary_scales']) and problem.sigma==.015625,'Original binary units retained')
    numeric_bad=[i for i,v in enumerate(state[2]) if v<0];c.require(numeric_bad==[] and min(state[2])==0,'Original reported all-nonnegative Float64 callbacks reproduced')
    lookup={r['primitive_index']:r for r in partial['rows']};values=[];gradients=[];factor_coordinates=0;gradient_checks=0;violations=[]
    for i,row in enumerate(model['primitive_rows']):
        if i%16==0:budget()
        if i in lookup:
            a=centered['center_residual'] if i==44 else factors[f'anchor_residual_{i}'];J=centered['current_residual_jacobian'] if i==44 else factors[f'residual_jacobian_{i}'];coords=dx if i==44 else xf;n=lookup[i]['normalization_denominator'];total=F(0);residuals=[]
            for k,base in enumerate(a):
                if k%256==0:budget()
                residual=F(float(base))+sum((F(float(J[k,j]))*v for j,v in enumerate(coords) if v),F(0));total+=residual*residual;residuals.append(float(residual))
            value=total/n;g=[2*math.fsum(float(J[k,j])*v for k,v in enumerate(residuals))/n for j in range(23)];factor_coordinates+=len(a);gradient_checks+=23
        else:value=F(row['base'])+sum((F(float(A[i,j]))*v for j,v in enumerate(xf)),F(0));g=[float(v) for v in A[i]]
        c.require(all(abs(float(a)-b)<=1e-8+1e-7*abs(b) for a,b in zip(state[5][i],g)),'Independent every original factor/affine current analytic response')
        values.append(value);gradients.append(g)
        for side,excess in ((2*i,value-F(D(row['upper_exact']))),(2*i+1,F(D(row['lower_exact']))-value)):
            if excess>0:violations.append(dict(original_side_index=side,key=row['key'],family=row['family'],excess_numerator=str(excess.numerator),excess_denominator=str(excess.denominator),excess_float=float(excess)))
    c.require(violations==expected['violations'] and factor_coordinates==321198 and gradient_checks==1909,'All original exact11970 sides and analytic responses independently reproduced')
    from assets.certified_boundary_e460_v1 import all_slacks,down,upper_common_slack_bound
    callback_started=time.monotonic();certified=all_slacks(model,values,problem.scale,problem.OR_scale);conversion_seconds=time.monotonic()-callback_started
    c.require([i for i,v,z in certified if z<0]==[19,25,33,98] and all(F(z)<=v for i,v,z in certified),'Certified original callbacks reveal exactly the four original failures')
    c.require(all((z<0)==(v<0) for i,v,z in certified),'No negative exact slack rounded to zero in certified preparation')
    balance=[];all_rows=[]
    for i,row in enumerate(model['primitive_rows']):
        if i%64==0:budget()
        exact=values[i];numeric=float(state[4][i]);scale=F(float(problem.scale[i]));energy_error=exact-F(numeric);response=gradients[i]
        all_rows.append(dict(primitive_index=i,key=row['key'],value_exact=pack(exact),numeric_value=numeric,lower_slack_exact=pack(exact-F(D(row['lower_exact']))),upper_slack_exact=pack(F(D(row['upper_exact']))-exact),gradient_in_original_coefficient_units=response,original_binary_scale=float(scale)))
        for side,bound_key,sign in ((2*i,'upper_exact',-1),(2*i+1,'lower_exact',1)):
            exact_bound=F(D(row[bound_key]));float_bound=float(row[bound_key]);bound_error=exact_bound-F(float_bound);numeric_slack=F(float(state[2][side]));algebraic_numeric=sign*(F(numeric)-F(float_bound))*scale;callback_rounding=numeric_slack-algebraic_numeric;exact_slack=sign*(exact-exact_bound)*scale
            c.require(exact_slack-numeric_slack==sign*(energy_error-bound_error)*scale-callback_rounding,'All11970 exact slack minus numerical callback error balances')
            if side in (19,25,33,88,98) or state[2][side]==0:
                balance.append(dict(original_side_index=side,key=row['key'],exact_scaled_slack=pack(exact_slack),old_numeric_scaled_slack=float(state[2][side]),certified_scaled_slack_down=certified[side][2],exact_energy_minus_numeric_energy=pack(energy_error),exact_bound_minus_float_bound=pack(bound_error),slack_subtraction_scaling_rounding=pack(callback_rounding),bound_float_ulp=math.ulp(float_bound),scientific_tolerance=0))
    OR=[]
    for k,g in enumerate(model['existential_obligations']):
        bound=F(D(g['bound_exact']));vs=[values[i] for i in g['candidate_primitive_indices']];count=sum(v>=bound for v in vs) if g['operator']=='some_cell_ge' else sum(v<=bound for v in vs)
        OR.append(dict(metric=g['metric'],operator=g['operator'],candidate_count=len(vs),satisfying_count=count,passed=count>0,witness_selected=False))
    c.require(OR==expected['all_OR_groups'] and sum(g['candidate_count'] for g in OR)==13680,'All original OR alternatives exact readback')
    width_bound=upper_common_slack_bound(model,problem.scale);c.require(width_bound>0,'Positive exact pair-interval upper bound for future common-slack objective')
    full=save('all_exact_margins_and_responses_at_existing_point_v1.json',dict(status='ALL_EXACT_MARGINS_AT_ONE_EXISTING_E459_VECTOR',coefficients=x,primitive_rows=all_rows,OR_groups=OR,new_coefficients=0))
    certified_binding=save('all11977_conservative_original_callback_values_v1.json',dict(status='PASS_ALL_ORIGINAL_CALLBACKS_DIRECTED_FROM_EXACT_SLACKS',rows=[dict(original_constraint_index=i,exact_scaled_slack=pack(v),conservative_float_slack=z,conservative_float_hex=z.hex()) for i,v,z in certified],certificate='Every returned Float64 slack is <= original exact slack; nonnegative returned slack certifies that original predicate, never native/physical/real admission by itself.',exact_negative_rows=[i for i,v,z in certified if v<0],conservative_negative_rows=[i for i,v,z in certified if z<0],conversion_seconds=conversion_seconds,new_scientific_margin=0,scientific_tolerance=0))
    diagnosis=save('exact_vs_float_callback_error_balances_v1.json',dict(status='PASS_ALL11970_ERROR_IDENTITIES_FOUR_FALSE_ZERO_CALLBACKS_IDENTIFIED',rows=balance,old_numeric_failed=0,exact_failed=4,certified_failed=4,all_original_bounds_and_scales_unchanged=True,conversion_rule='down(exact original scaled slack), with one nextafter if nearest conversion is above exact rational',callback_certification_is_not_optimizer_stopping_certification=True,no_sufficiency_claim_for_blind_retry_with_unchanged_ftol=True,full11970_error_identities=True))
    proposal=save('common_slack_feasibility_preparation_v1.json',dict(status='MATHEMATICAL_PREPARATION_ONLY_NO_AUXILIARY_POINT_OR_SOLVE',variables='original23 coefficient coordinates plus one future auxiliary scalar t',objective='maximize t',constraints='all original11977 scaled slacks(c) >= t; original positive binary scales retained',why_no_arbitrary_margin='t is optimized, never chosen as an empirical acceptance allowance; scientific acceptance remains all original exact predicates and zero tolerance',exact_objective_upper_bound=pack(width_bound),boundedness_identity='For every original primitive, s_upper+s_lower=scale*(upper-lower), hence any feasible common slack obeys t<=scale*(upper-lower)/2. No artificial radius, coefficient bounds, weights or margin cap are required.',current_original_slack_minimum=pack(min(v for i,v,z in certified)),no_strict_feasible_point_or_global_feasibility_claim=True,not_a_real_parameter_trust_region_or_model_admission=True,all_native173_canonical42_floors1440_OR7_still_mandatory=True,exact_callback_cost_includes_one_full_fraction_pass=True,only_slack_conversion_seconds=conversion_seconds,optimizer_not_run=True,new_coefficients=0))
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E460_EXISTING_POINT_BOUNDARY_ARITHMETIC_AUDIT',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,full_margin_binding=full,certified_callback_binding=certified_binding,error_diagnosis_binding=diagnosis,common_slack_preparation_binding=proposal,primitive_count=5985,original_sides=11970,OR_alternatives=13680,factor_gradient_coordinates=1909,old_numeric_failed_slacks=0,exact_failed_sides=4,conservative_failed_slacks=4,parameter_map_open_attempts=attempts,new_coefficients=0,new_directions=0,new_proxy_points=0,new_parameter_points=0,new_solver_calls=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,real_quality='147/173_NOT_REEVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh read-only arithmetic audit');scope=read(SCOPE);old=read('logs/e459_centered_constraint_correction_20261019/CPU_plan_v1.json')
    from assets.finalize_e431_screen23_v1 import closed
    outcome=read(scope['selected_CPU_outcome_binding']['path']);c.require(not outcome['errors'] and closed(outcome['owned_cleanup']),'Original SLSQP worker/resources closed')
    for key,b in scope.items():
        if key.endswith('_binding'):c.require(c.snapshot(b['path'])['binding']==b,'Original arithmetic-audit scope')
    for snap in old['inputs']+old['sources']+old['protected']:c.verify(snap)
    for source in [SOURCE,HELPER]:compile((ROOT/source).read_bytes(),source,'exec')
    tree=ast.parse((ROOT/SOURCE).read_bytes());c.require(not any(isinstance(n,ast.Call) and ((isinstance(n.func,ast.Name) and n.func.id in ('minimize','fixed_proxy','linprog')) or (isinstance(n.func,ast.Attribute) and n.func.attr in ('step','backward','make_dual','dual_level','solve','lstsq'))) for n in ast.walk(tree)),'No solver, point constructor or AD path')
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_ONE_SELECTED_POINT_READ_ONLY_ARITHMETIC',inputs=old['inputs']+[c.snapshot(SCOPE)]+[c.snapshot(b['path']) for key,b in scope.items() if key.endswith('_binding')],sources=old['sources']+[c.snapshot(SOURCE),c.snapshot(HELPER)],protected=old['protected'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,output_bytes=32<<20,automatic_retries=0,new_coefficients=0,new_solver_calls=0,new_GPU_calls=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic();observations=dict(peak_member_count=0,peak_RSS_bytes=0,last_members={},violated_predicate=None)
    def budget():
        c.require(time.monotonic()-began<210 and not (OUT/'STOP.json').exists(),'Arithmetic parent210sec/STOP')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());observations.update(peak_member_count=max(observations['peak_member_count'],len(members)),peak_RSS_bytes=max(observations['peak_RSS_bytes'],rss),last_members=members)
            if len(members)>1:observations['violated_predicate']='MEMBER_COUNT';raise RuntimeError('ARITHMETIC_PARENT_MEMBER_COUNT_LIMIT')
            if rss>=2<<30:observations['violated_predicate']='RSS_BYTES';raise RuntimeError('ARITHMETIC_PARENT_RSS_LIMIT')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E460_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Read-only boundary arithmetic audit completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Arithmetic native resources closed')
    result=dict(status='PASS_E460_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E460_NO_AUTOMATIC_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,parent_resource_observations=observations);save('CPU_outcome_v1.json',result);print(json.dumps(dict(status=result['status'],errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
