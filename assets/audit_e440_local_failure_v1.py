# coding: utf-8
"""Two stored endpoints only: constraint/derivative/feasibility-pressure audit."""
from pathlib import Path
from decimal import Decimal as D
import ast,collections,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e438_curvature_correction_v1 as proposal
c=proposal.c;SOURCE='assets/audit_e440_local_failure_v1.py'
NS='logs/e440_local_failure_audit_20261019';OUT=ROOT/NS
SCOPE='logs/e439_returned_correction_review_20261019/next_CPU_local_failure_audit_scope_v1.json'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded JSON output')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E440_NONCE')==token['nonce'],'Owned read-only endpoint audit')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter or checkpoint opens')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(proposal.build.prior.load('platform_metadata_v1.json')['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90sec/2GiB/STOP')
        c.require(not any(k.split('.')[0] in ('scipy','torch','models','trainers') for k in sys.modules),'No solver/framework/network imports')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    scope=read(SCOPE);model=read(scope['original_full_model_binding']['path']);partial=read(scope['actual69_model_binding']['path']);x0=read(scope['initial_coefficients_binding']['path'])['x'];solver=read(scope['returned_coefficients_binding']['path']);x1=solver['returned_coefficients']
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    A=archive(scope['original_full_arrays_binding']['path'])['primitive_response'];factors=archive(scope['actual69_factors_binding']['path'])
    from assets.correction_problem_e438_v1 import Problem
    problem=Problem(np,model,A,partial['rows'],factors,x0,budget,c.require);initial=problem.evaluate(problem.z0);returned=problem.evaluate(np.asarray(x1)/problem.sigma)
    c.require(problem.evaluations==2,'Exactly two already stored endpoint evaluations, no scan')
    dz=np.asarray(x1)/problem.sigma-problem.z0;dc=np.asarray(x1)-np.asarray(x0)
    c.require(initial[0]==0 and not initial[1].any() and returned[0]==solver['objective'],'Actual objective exactly reconstructed at original endpoints')
    modeled=set(problem.rows)
    def category(side):
        if side>=11970:return 'dynamic_OR'
        i=side//2;row=model['primitive_rows'][i];direction='upper' if side%2==0 else 'lower'
        if row['family']=='raw_face':return 'raw_face_'+direction
        if i in modeled:return 'factor_'+direction
        if direction=='upper':return 'unmodeled_affine_upper'
        return 'unmodeled_affine_zero_lower' if D(row['lower_exact'])==0 else 'unmodeled_affine_positive_lower'
    old_gradient={(r['primitive_index'],r['direction_index']):r['analytic_factor_gradient'] for r in proposal.load('preflight_CPU_review_v1.json')['all1587_factor_gradient_checks']}
    new_gradient={(r['primitive_index'],r['direction_index']):r['returned_factor_gradient'] for r in read('logs/e439_returned_correction_review_20261019/returned1587_factor_gradient_readbacks_v1.json')['rows']}
    stats=[];raw={};per_endpoint=[]
    for label,state,reference,exact_name in [('initial',initial,old_gradient,'preflight_exact_mixed_surrogate_review_v1.json'),('returned',returned,new_gradient,'actual_exact_mixed_surrogate_review_v1.json')]:
        budget();objective,g_obj,slack,jac,values,grad,OR=state;negative=np.minimum(slack,0);phi=.5*float(negative@negative);g_feas=negative@jac
        checks=0;worst=0.
        for i in modeled:
            for j in range(23):
                want=reference[i,j];error=abs(float(grad[i,j])-want);limit=1e-8+1e-7*abs(want);c.require(error<=limit,'All endpoint factor derivatives agree with independent stored readback');checks+=1;worst=max(worst,error/limit)
        remaining=[i for i in range(5985) if i not in modeled];c.require(np.array_equal(grad[remaining],A[remaining]),'All5916 affine derivatives unchanged at both endpoints')
        c.require(np.array_equal(jac[:11970:2],-grad*problem.scale[:,None]*problem.sigma) and np.array_equal(jac[1:11970:2],grad*problem.scale[:,None]*problem.sigma),'All11970 derivative side signs and common binary coefficient unit')
        exact=proposal.load(exact_name);groups={};violated=[]
        for side in np.flatnonzero(slack<0).tolist():
            kind=category(side);entry=groups.setdefault(kind,dict(numeric_failed_sides=0,scaled_L1=0.,scaled_squared_violation_objective=0.,maximum_scaled_violation=0.));v=-float(slack[side]);entry['numeric_failed_sides']+=1;entry['scaled_L1']+=v;entry['scaled_squared_violation_objective']+=.5*v*v;entry['maximum_scaled_violation']=max(entry['maximum_scaled_violation'],v)
            norm=float(np.linalg.norm(jac[side]));violated.append(dict(original_side_index=side,key=model['primitive_rows'][side//2]['key'] if side<11970 else model['existential_obligations'][side-11970]['metric'],category=kind,scaled_slack=float(slack[side]),scaled_Jacobian_norm=norm,zero_scaled_Jacobian=bool(not np.any(jac[side])),known_endpoint_displacement_slack_derivative=float(jac[side]@dz),not_a_tested_new_step_or_safe_direction=True))
        obj_norm=float(np.linalg.norm(g_obj));feas_norm=float(np.linalg.norm(g_feas));dot=float(g_obj@g_feas)
        stat=dict(endpoint=label,objective=objective,scaled_feasibility_objective=phi,scaled_L1_violation=float(-negative.sum()),scaled_max_violation=float(-negative.min()),numeric_failed_constraints=int(np.count_nonzero(slack<0)),independent_exact_failed_sides=len(exact['violations']),objective_gradient_norm=obj_norm,feasibility_gradient_norm=feas_norm,objective_gradient_dot_feasibility_gradient=dot,gradient_cosine=dot/(obj_norm*feas_norm) if obj_norm and feas_norm else None,objective_derivative_along_known_endpoint_displacement=float(g_obj@dz),feasibility_derivative_along_known_endpoint_displacement=float(g_feas@dz),all1587_factor_derivatives_checked=checks,maximum_factor_derivative_error_over_original_numeric_gate=worst,all7_OR_strictly_passing_at_endpoint=all(r['slack_raw']>0 for r in OR),OR_feasibility_penalty_at_endpoint=0. if all(r['slack_raw']>0 for r in OR) else None,violated_zero_Jacobian_rows=sum(r['zero_scaled_Jacobian'] for r in violated),group_contributions=groups,OR_endpoint_records=OR,unobserved_optimizer_iterates_not_inferred=True)
        stats.append(stat);per_endpoint.append(violated)
        raw[label+'_constraint_slacks']=slack.copy();raw[label+'_constraint_Jacobian']=jac.copy();raw[label+'_objective_gradient']=g_obj.copy();raw[label+'_scaled_feasibility_gradient']=g_feas.copy()
    all_slack_checks=[]
    for i,row in enumerate(model['primitive_rows']):
        if i%128==0:budget()
        linear_delta=float(initial[3][2*i]@dz);observed=float(returned[2][2*i]-initial[2][2*i])
        if i in modeled:
            J=factors[f'residual_jacobian_{i}'];dr=J@dc;norm_squared=math.fsum(float(v)*float(v) for v in dr)/problem.rows[i]['normalization_denominator'];remainder=-problem.scale[i]*norm_squared
        else:norm_squared=0.;remainder=0.
        error=abs(observed-linear_delta-remainder);limit=1e-8+1e-7*max(abs(observed),abs(linear_delta),abs(remainder))
        c.require(error<=limit,'All5985 known-endpoint upper slack changes follow original affine or factor-quadratic identity')
        if i in modeled:all_slack_checks.append(dict(primitive_index=i,key=row['key'],upper_scaled_slack_change=observed,upper_endpoint_linear_slack_change=linear_delta,nonnegative_existing_displacement_residual_square=norm_squared,upper_known_quadratic_remainder=remainder,numeric_identity_error=error,numeric_identity_limit=limit,lower_remainder_is_opposite=True,no_new_point_or_Gram=True))
    c.require(len(all_slack_checks)==69,'All69 existing endpoint quadratic changes checked')
    branch=[]
    for k,g in enumerate(model['existential_obligations']):
        ids=np.asarray(g['candidate_primitive_indices']);ge=g['operator']=='some_cell_ge';sets=[]
        for state in (initial,returned):
            v=state[4][ids];extreme=v.max() if ge else v.min();sets.append(set(ids[v==extreme].tolist()))
        branch.append(dict(metric=g['metric'],endpoint_active_sets_changed=sets[0]!=sets[1],initial_tied_count=len(sets[0]),returned_tied_count=len(sets[1]),active_cell_identifiers_not_persisted=True,intermediate_solver_path_unknown=True))
    with (OUT/'two_existing_endpoint_diagnostics_v1.npz').open('xb') as f:np.savez(f,**raw);f.flush();os.fsync(f.fileno())
    arrays_binding=c.snapshot(NS+'/two_existing_endpoint_diagnostics_v1.npz',budget)['binding']
    exact_counts=[]
    for name in ['preflight_exact_mixed_surrogate_review_v1.json','actual_exact_mixed_surrogate_review_v1.json']:
        counts=collections.Counter(category(row['original_side_index']) for row in proposal.load(name)['violations']);exact_counts.append(dict(snapshot=name,exact_failed_counts_by_group=dict(counts)))
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E440_READ_ONLY_TWO_ENDPOINT_FAILURE_AUDIT',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,original_solver_status=solver['status'],original_solver_call_count=1,existing_coefficient_endpoint_evaluations=problem.evaluations,endpoint_diagnostics=stats,endpoint_violated_rows=per_endpoint,exact_failed_group_counts=exact_counts,all69_endpoint_slack_curvature_identities=all_slack_checks,all7_OR_endpoint_branch_checks=branch,diagnostic_arrays_binding=arrays_binding,coefficient_binary_scale=problem.sigma,primitive_scale_min=float(problem.scale.min()),primitive_scale_max=float(problem.scale.max()),coefficient_distance_objective_is_not_a_feasibility_objective=True,scale_range_is_not_a_condition_number=True,original_SLSQP_merit_multipliers_and_internal_step_history_not_recorded=True,no_unique_cause_or_infeasibility_certificate=True,parameter_map_open_attempts=attempts,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,real_quality='147/173_NOT_REEVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh read-only endpoint audit');scope=read(SCOPE);old=proposal.load('CPU_plan_v1.json')
    for k,b in scope.items():
        if k.endswith('_binding') and isinstance(b,dict):c.require(c.snapshot(b['path'])['binding']==b,'Accepted scope binding')
    paths=[SCOPE]+[b['path'] for k,b in scope.items() if k.endswith('_binding') and isinstance(b,dict)]+['logs/e438_curvature_correction_preparation_20261019/preflight_CPU_review_v1.json','logs/e438_curvature_correction_preparation_20261019/preflight_exact_mixed_surrogate_review_v1.json','logs/e438_curvature_correction_preparation_20261019/actual_exact_mixed_surrogate_review_v1.json']
    for row in old['inputs']+old['sources']+old['protected']:c.verify(row)
    tree=ast.parse((ROOT/SOURCE).read_bytes());c.require(not any(isinstance(n,ast.Call) and ((isinstance(n.func,ast.Name) and n.func.id in ('minimize','linprog','fixed_proxy')) or (isinstance(n.func,ast.Attribute) and n.func.attr in ('solve','lstsq','make_dual','dual_level','backward','step','svd'))) for n in ast.walk(tree)),'No solver/new point/derivative acquisition or spectrum solve')
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_E440_TWO_SAVED_ENDPOINT_AUDIT_NO_SEARCH',inputs=old['inputs']+[c.snapshot(p) for p in dict.fromkeys(paths)],sources=old['sources']+[c.snapshot(SOURCE)],protected=old['protected'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,maximum_existing_endpoint_evaluations=2,automatic_retries=0,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'Parent110sec/STOP')
        if job is not None:
            m=job.members();c.require(len(m)<=1 and sum(r['rss_bytes'] for r in m.values())<2<<30,'Single CPU2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E440_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Read-only endpoint audit completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original resources closed')
    save('CPU_outcome_v1.json',dict(status='PASS_E440_AUDIT_AND_RESOURCES_CLOSED' if not errors else 'STOP_E440_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began));print(json.dumps(dict(status='PASS_E440_AUDIT_AND_RESOURCES_CLOSED' if not errors else 'STOP_E440_NO_RETRY',errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
