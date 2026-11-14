# coding: utf-8
"""Exact offline review of the last recorded accepted iterate after deadline; no solver."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import collections,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e441_feasibility_first_v1 as proposal
from assets.finalize_e400_composite_output_v1 import arrays
c=proposal.c;SOURCE='assets/review_e442_phase_I_result_v1.py'
NS='logs/e442_phase_I_execution_review_20261019';OUT=ROOT/NS

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded review artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E442_NONCE')==token['nonce'],'Original owned independent review')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No checkpoint/parameter-map opens')
    sys.addaudithook(audit);sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.framework_free();c.require(time.monotonic()-began<180 and peak<2<<30 and not (OUT/'STOP.json').exists(),'Independent CPU180sec/2GiB/STOP')
        c.require(not any(k.split('.')[0] in ('scipy','torch') for k in sys.modules),'No solver/framework/network/AD imports')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    scope=read(proposal.SCOPE);model=read(scope['original_full_model_binding']['path']);partial=read(scope['actual69_model_binding']['path']);factor=arrays(scope['actual69_factors_binding']['path']);A=arrays(scope['original_full_arrays_binding']['path'])['primitive_response'][1]
    initial_solver_result=read(scope['returned_coefficients_binding']['path']);sigma=proposal.load('preflight_CPU_review_v1.json')['original_binary_coefficient_scale']
    counts=dict(evaluations=0,iterations=0);first=last_iteration=last_evaluation=None;last_time=0.;maximum_trial_Phi=0.;minimum_evaluation_Phi=math.inf;all_OR_strict=True;maximum_OR_ties=0;iteration_Phi_increases=0;previous_iteration_Phi=None
    with (ROOT/proposal.NS/'actual_solver_trace_v1.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            budget();record=json.loads(line);kind=record['kind'];c.require(kind in counts,'Known durable trace record kind');counts[kind]+=1
            c.require(record['index']==counts[kind] and record['seconds']>=last_time and len(record['z'])==len(record['gradient'])==23 and all(math.isfinite(v) for v in record['z']+record['gradient']) and math.isfinite(record['Phi']) and record['Phi']>=0,'Finite full ordered evaluation/iteration trace')
            last_time=record['seconds'];norm=math.sqrt(math.fsum(float(v)*float(v) for v in record['gradient']));c.require(abs(norm-record['gradient_norm'])<=1e-12+1e-10*norm,'Independent stored Phase-I gradient norm')
            c.require(len(record['OR_records'])==7 and sum(r['candidate_count'] for r in record['OR_records'])==13680 and all(not r['witness_selected_or_persisted'] for r in record['OR_records']),'All OR alternatives at every recorded evaluation')
            all_OR_strict=all_OR_strict and all(r['slack_raw']>0 for r in record['OR_records']);maximum_OR_ties=max(maximum_OR_ties,max(r['tied_active_count'] for r in record['OR_records']))
            if first is None:first=record
            if kind=='evaluations':last_evaluation=record;maximum_trial_Phi=max(maximum_trial_Phi,record['Phi']);minimum_evaluation_Phi=min(minimum_evaluation_Phi,record['Phi'])
            else:
                if previous_iteration_Phi is not None and record['Phi']>previous_iteration_Phi:iteration_Phi_increases+=1
                previous_iteration_Phi=record['Phi'];last_iteration=record
    c.require(first and first['kind']=='evaluations' and first['z']==[v/sigma for v in initial_solver_result['returned_coefficients']],'Started at existing returned23 vector with original binary scale')
    c.require(last_iteration and last_iteration['seconds']<120 and counts['iterations']>0,'Last complete accepted iterate predates solver deadline; not last trial or best-point search')
    x=[float(v)*sigma for v in last_iteration['z']];c.require([v/sigma for v in x]==last_iteration['z'],'Exact binary representation conversion of an already evaluated point')
    point_binding=save('stored_last_accepted_iterate_v1.json',dict(status='EXISTING_TRACE_ITERATE_NOT_NORMAL_SOLVER_RETURN',trace_binding=c.snapshot(proposal.NS+'/actual_solver_trace_v1.jsonl')['binding'],record_kind='iterations',record_index=last_iteration['index'],seconds=last_iteration['seconds'],coefficients=x,z=last_iteration['z'],sigma=sigma,new_coefficients=0,convergence_established=False))
    trace_binding=save('independent_solver_path_review_v1.json',dict(status='PASS_RECORDED_PHASE_I_PATH_AFTER_DEADLINE',counts=counts,initial_Phi=first['Phi'],returned_Phi=last_iteration['Phi'],relative_squared_violation_reduction=1-last_iteration['Phi']/first['Phi'],initial_scaled_Linf=first['scaled_Linf'],returned_scaled_Linf=last_iteration['scaled_Linf'],initial_numeric_failed=first['numeric_failed_slacks'],returned_numeric_failed=last_iteration['numeric_failed_slacks'],returned_gradient_norm=last_iteration['gradient_norm'],returned_gradient=last_iteration['gradient'],all_OR_strict_at_recorded_points=all_OR_strict,maximum_OR_tied_active_count_at_recorded_points=maximum_OR_ties,accepted_iteration_Phi_increases=iteration_Phi_increases,maximum_trial_Phi=maximum_trial_Phi,minimum_trial_Phi=minimum_evaluation_Phi,no_unrecorded_continuum_path_claim=True,no_positive_minimum_infeasibility_or_zero_Phi_admission=True,solver_numeric_success_is_not_exact_acceptance=True,new_solver_calls=0,new_coefficients=0))
    xf=[F(v) for v in x];nz=[(j,v) for j,v in enumerate(xf) if v];lookup={row['primitive_index']:row for row in partial['rows']};values=[];violations=[];negative=[];gradient_checks=[];factor_coordinates=0
    for i,row in enumerate(model['primitive_rows']):
        if i%16==0:budget()
        if i in lookup:
            a=factor[f'anchor_residual_{i}'][1];J=factor[f'residual_jacobian_{i}'][1];n=lookup[i]['normalization_denominator'];total=F(0);numeric_residual=[]
            for k,base in enumerate(a):
                if k%512==0:budget()
                residual=F(float(base))+sum((F(float(J[k*23+j]))*v for j,v in nz),F(0));total+=residual*residual
                numeric_residual.append(float(base)+math.fsum(float(J[k*23+j])*x[j] for j in range(23)))
            value=total/n;linear=factor[f'linear_float64_{i}'][1];G=factor[f'Gram_float64_diagnostic_{i}'][1]
            for j in range(23):
                projected=2*math.fsum(float(J[k*23+j])*v for k,v in enumerate(numeric_residual))/n;polynomial=linear[j]+2*math.fsum(G[j*23+k]*x[k] for k in range(23));limit=1e-8+1e-7*abs(polynomial)
                c.require(abs(projected-polynomial)<=limit,'All1587 returned-vector factor derivatives agree with admitted quadratic coefficients')
                gradient_checks.append(dict(primitive_index=i,direction_index=j,returned_factor_gradient=projected,existing_polynomial_gradient=polynomial,numeric_error=abs(projected-polynomial),original_numeric_limit=limit))
            factor_coordinates+=len(a)
        else:value=F(row['base'])+sum((F(float(A[i*23+j]))*v for j,v in nz),F(0))
        values.append(value)
        if row['family']!='raw_face' and value<0:negative.append(dict(primitive_index=i,key=row['key'],value_float=float(value),unmodeled_curvature=True))
        for side,excess in ((2*i,value-F(D(row['upper_exact']))),(2*i+1,F(D(row['lower_exact']))-value)):
            if excess>0:violations.append(dict(original_side_index=side,key=row['key'],family=row['family'],excess_numerator=str(excess.numerator),excess_denominator=str(excess.denominator),excess_float=float(excess)))
    c.require(factor_coordinates==125403 and len(gradient_checks)==1587,'All69 factor values and1587 independent derivative reductions')
    OR=[]
    for g in model['existential_obligations']:
        budget();b=F(D(g['bound_exact']));vs=[values[i] for i in g['candidate_primitive_indices']];count=sum(v>=b for v in vs) if g['operator']=='some_cell_ge' else sum(v<=b for v in vs)
        OR.append(dict(metric=g['metric'],operator=g['operator'],candidate_count=len(vs),satisfying_count=count,passed=count>0,witness_selected=False))
    c.require(sum(g['candidate_count'] for g in OR)==13680,'Every original OR alternative, no selected witness')
    keyed={r['key']:r['index'] for r in model['primitive_rows']};raw=[r for r in model['primitive_rows'] if r['family']=='raw_face'];native=[];passed={}
    for g in model['native173_original_direct_guards']:
        budget();key=g['metric'];cap=F(g['original_native_cap']);kind=g['kind'];numeric=None
        if kind=='native_component_MSE':v=values[keyed[key]];ok=0<=v<=cap;numeric=float(v)
        elif kind=='native_absolute_amplitude_error':
            start,stop=g['span'];v=values[keyed[f'{g["amplitude_kind"]}/{g["group"]}/{start}:{stop}']];target=F(g['target_amplitude']);lo=max(F(0),target-cap);hi=target+cap;ok=v>=0 and lo*lo<=v<=hi*hi
            if v>=0:numeric=abs(math.sqrt(float(v))-g['target_amplitude'])
        elif kind=='native_maximum_adjacent_angle':
            vs=[values[r['index']] for r in model['primitive_rows'] if r['family']=='transition_energy' and key in r['lineage']['native_parent_metrics']];ok=bool(vs) and all(0<=v<=cap*cap for v in vs)
            if vs and all(v>=0 for v in vs):numeric=math.sqrt(float(max(vs)))
        else:
            c.require(kind=='native_absolute_face_extreme_error','Original native kind');vs=[values[r['index']] for r in raw if r['lineage']['channel_index'] in g['group_indices']];extreme=min(vs) if g['extreme']=='min' else max(vs);v=abs(extreme-F(g['target_extreme']));ok=v<=cap;numeric=float(v)
        passed[key]=ok;native.append(dict(metric=key,exact_real_mixed_surrogate_passed=ok,numeric_surrogate_value_diagnostic_only=numeric,original_cap=g['original_native_cap'],not_original_Float64_native_output_evaluation=True))
    canonical=[dict(region=g['region'],metric=g['metric'],mixed_surrogate_passed=passed[g['metric']]) for g in model['canonical42_original_direct_guards']];floors=sum(values[row['primitive_index']]>=F(row['original_floor']['required_raw_floor']) for row in model['original1440_floor_links'])
    c.require(len(native)==173 and len(canonical)==42 and len(model['original1440_floor_links'])==1440,'All original173 surrogate/42/floor1440')
    exact_pass=not violations and all(g['passed'] for g in OR) and all(passed.values()) and floors==1440
    exact_binding=save('last_accepted_exact_mixed_surrogate_review_v1.json',dict(status='EXACT_MIXED_SURROGATE_PASSED_ONLY_NOT_REAL_ADMISSION' if exact_pass else 'STORED_ITERATE_FAILS_EXACT_MIXED_SURROGATE',coefficients=x,point_binding=point_binding,full11970_sides_checked=True,violations=violations,negative_unmodeled_affine_energies=negative,all_OR_groups=OR,OR_alternatives_checked=13680,all173_surrogate_native_guards=native,canonical42_surrogate=canonical,passed_surrogate_native173=sum(passed.values()),passed_surrogate_canonical42=sum(r['mixed_surrogate_passed'] for r in canonical),passed_exact_floor1440=floors,exact_mixed_surrogate_passed=exact_pass,scientific_tolerance=0,unknown_squared_curvature_rows=2856,modeled_squared_rows=69,raw_face_affine_rows=3060,real_quality_evaluated=False,real_parameter_admitted=False,full_physical_output_proxy_review_still_required=True,convergence_established=False))
    initial=proposal.load('preflight_exact_mixed_surrogate_review_v1.json');oldbad={r['original_side_index']:r for r in initial['violations']};newbad={r['original_side_index']:r for r in violations};scales=arrays('logs/e438_curvature_correction_preparation_20261019/preflight_real_constraint_values_and_jacobian_v1.npz')['primitive_binary_scales'][1]
    profile=[]
    for side in sorted(set(oldbad)|set(newbad)):
        row=model['primitive_rows'][side//2];before=oldbad[side]['excess_float'] if side in oldbad else 0.;after=newbad[side]['excess_float'] if side in newbad else 0.
        profile.append(dict(original_side_index=side,key=row['key'],family=row['family'],side='upper' if side%2==0 else 'lower',modeled_factor_row=side//2 in lookup,old_excess=before,returned_excess=after,old_fixed_scale_excess=before*scales[side//2],returned_fixed_scale_excess=after*scales[side//2],old_failed=side in oldbad,returned_failed=side in newbad,comparison_has_different_physical_units=True))
    profile_binding=save('old_vs_returned_mixed_bound_profile_v1.json',dict(status='SAME_LOCAL_MODEL_BOUND_COMPARISON_NO_PHYSICAL_INFEASIBILITY_CLAIM',initial_failed_sides=len(oldbad),returned_failed_sides=len(newbad),persistent_failed_sides=len(set(oldbad)&set(newbad)),resolved_old_sides=sorted(set(oldbad)-set(newbad)),new_failed_sides=sorted(set(newbad)-set(oldbad)),rows=profile,unmodeled_affine_positivity_is_a_local_model_restriction=True,unknown_curvature_negative_affine_rows=negative))
    gradient_binding=save('returned1587_factor_gradient_readbacks_v1.json',dict(status='PASS_RETURNED_COEFFICIENT_FACTOR_DERIVATIVE_REPLAY',rows=gradient_checks,new_coefficients_or_solve_calls=0))
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E442_LAST_STORED_ACCEPTED_ITERATE_EXACTLY_REVIEWED',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,original_solver_calls=1,original_solver_status=None,original_solver_success=None,original_stopped_at_deadline=True,convergence_established=False,independent_solver_calls=0,stored_coefficients_binding=point_binding,exact_review_binding=exact_binding,independent_exact_side_checks=11970,independent_OR_alternatives=13680,independent_native_surrogate_count=173,independent_canonical_count=42,independent_floor_count=1440,returned1587_factor_gradient_checks=1587,exact_surrogate_passed=exact_pass,exact_failed_sides=len(violations),negative_unmodeled_affine_energies=len(negative),OR_groups_passed=sum(g['passed'] for g in OR),old_vs_returned_profile_binding=profile_binding,returned_gradient_binding=gradient_binding,solver_path_review_binding=trace_binding,parameter_map_open_attempts=attempts,real_quality='147/173_NOT_REEVALUATED',new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh last-stored-iterate offline review');old=proposal.load('CPU_plan_v1.json');out=proposal.load('actual_CPU_outcome_v1.json')
    c.require(out['status']=='STOP_E441_NO_RETRY' and out['errors'] and out['parent_seconds']<210,'Original single phase stopped and was not retried')
    c.require(not (proposal.OUT/'actual_solver_result_v1.json').exists() and not (proposal.OUT/'actual_CPU_review_v1.json').exists(),'No normal solver return or original completed exact review claimed')
    c.require('RuntimeError: One CPU solver120sec; no retry' in (proposal.OUT/'actual_stderr.txt').read_text('utf8'),'Recorded exact deadline stop reason')
    from assets.finalize_e431_screen23_v1 import closed
    c.require(closed(out['owned_cleanup']),'Original proposal worker exited and resources closed')
    paths=['logs/e438_curvature_correction_preparation_20261019/preflight_real_constraint_values_and_jacobian_v1.npz']+[proposal.NS+'/'+name for name in ['CPU_plan_v1.json','actual_solver_started_v1.json','actual_CPU_outcome_v1.json','actual_stderr.txt','actual_solver_trace_v1.jsonl','preflight_CPU_review_v1.json','preflight_exact_mixed_surrogate_review_v1.json','next_single_CPU_phase_I_execution_scope_v1.json','startup_acceptance_v1.json']]
    for row in old['inputs']+old['sources']+old['protected']:c.verify(row)
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_EXISTING_LAST_ACCEPTED_TRACE_POINT_OFFLINE_REVIEW',inputs=old['inputs']+[c.snapshot(path) for path in paths],sources=old['sources']+[c.snapshot(SOURCE)],protected=old['protected'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,automatic_retries=0,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<210 and not (OUT/'STOP.json').exists(),'Independent parent210sec/STOP')
        if job is not None:
            m=job.members();c.require(len(m)<=1 and sum(r['rss_bytes'] for r in m.values())<2<<30,'Single independent CPU2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E442_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Independent returned proposal exact review completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original native resources closed')
    save('CPU_outcome_v1.json',dict(status='PASS_E442_REVIEW_AND_RESOURCES_CLOSED' if not errors else 'STOP_E442_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began));print(json.dumps(dict(status='PASS_E442_REVIEW_AND_RESOURCES_CLOSED' if not errors else 'STOP_E442_NO_RETRY',errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
