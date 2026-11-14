# coding: utf-8
"""Independent review of ONE already returned local solver vector; no solver."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import collections,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e438_curvature_correction_v1 as proposal
from assets.finalize_e400_composite_output_v1 import arrays
c=proposal.c;SOURCE='assets/review_e439_returned_correction_v1.py'
NS='logs/e439_returned_correction_review_20261019';OUT=ROOT/NS

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded review artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E439_NONCE')==token['nonce'],'Original owned independent review')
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
    scope=read(proposal.SCOPE);model=read(scope['original_full_model_binding']['path']);partial=read(scope['actual69_model_binding']['path']);factor=arrays(scope['actual69_factor_binding']['path']);A=arrays(scope['original_full_arrays_binding']['path'])['primitive_response'][1]
    result=proposal.load('actual_solver_result_v1.json');saved=proposal.load('actual_exact_mixed_surrogate_review_v1.json');x=result['returned_coefficients'];c.require(x==saved['coefficients'] and len(x)==23 and all(math.isfinite(v) for v in x),'Exactly one original returned23 vector')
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
    c.require(violations==saved['violations'] and negative==saved['negative_unmodeled_affine_energies'] and factor_coordinates==125403 and len(gradient_checks)==1587,'Independent exact11970 sides and returned1587 gradients')
    OR=[]
    for g in model['existential_obligations']:
        budget();b=F(D(g['bound_exact']));vs=[values[i] for i in g['candidate_primitive_indices']];count=sum(v>=b for v in vs) if g['operator']=='some_cell_ge' else sum(v<=b for v in vs)
        OR.append(dict(metric=g['metric'],operator=g['operator'],candidate_count=len(vs),satisfying_count=count,passed=count>0,witness_selected=False))
    c.require(OR==saved['all_OR_groups'] and sum(g['candidate_count'] for g in OR)==13680,'Every original OR alternative, no selected witness')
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
    c.require(native==saved['all173_surrogate_native_guards'] and canonical==saved['canonical42_surrogate'] and floors==saved['passed_exact_floor1440'] and len(native)==173 and len(canonical)==42 and len(model['original1440_floor_links'])==1440,'Independent original173 surrogate/42/floor1440')
    exact_pass=not violations and all(g['passed'] for g in OR) and all(passed.values()) and floors==1440;c.require(exact_pass==saved['exact_mixed_surrogate_passed'] and saved['scientific_tolerance']==0 and not saved['real_parameter_admitted'],'No tolerance relaxation or real admission')
    initial=proposal.load('preflight_exact_mixed_surrogate_review_v1.json');oldbad={r['original_side_index']:r for r in initial['violations']};newbad={r['original_side_index']:r for r in violations};scales=arrays(proposal.NS+'/actual_real_constraint_values_and_jacobian_v1.npz')['primitive_binary_scales'][1]
    profile=[]
    for side in sorted(set(oldbad)|set(newbad)):
        row=model['primitive_rows'][side//2];before=oldbad[side]['excess_float'] if side in oldbad else 0.;after=newbad[side]['excess_float'] if side in newbad else 0.
        profile.append(dict(original_side_index=side,key=row['key'],family=row['family'],side='upper' if side%2==0 else 'lower',modeled_factor_row=side//2 in lookup,old_excess=before,returned_excess=after,old_fixed_scale_excess=before*scales[side//2],returned_fixed_scale_excess=after*scales[side//2],old_failed=side in oldbad,returned_failed=side in newbad,comparison_has_different_physical_units=True))
    profile_binding=save('old_vs_returned_mixed_bound_profile_v1.json',dict(status='SAME_LOCAL_MODEL_BOUND_COMPARISON_NO_PHYSICAL_INFEASIBILITY_CLAIM',initial_failed_sides=len(oldbad),returned_failed_sides=len(newbad),persistent_failed_sides=len(set(oldbad)&set(newbad)),resolved_old_sides=sorted(set(oldbad)-set(newbad)),new_failed_sides=sorted(set(newbad)-set(oldbad)),rows=profile,unmodeled_affine_positivity_is_a_local_model_restriction=True,unknown_curvature_negative_affine_rows=negative))
    gradient_binding=save('returned1587_factor_gradient_readbacks_v1.json',dict(status='PASS_RETURNED_COEFFICIENT_FACTOR_DERIVATIVE_REPLAY',rows=gradient_checks,new_coefficients_or_solve_calls=0))
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E439_ONE_RETURNED_LOCAL_PROPOSAL_INDEPENDENTLY_REVIEWED',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,original_solver_calls=1,original_solver_status=result['status'],original_solver_success=result['success'],independent_solver_calls=0,returned_coefficients_binding=c.snapshot(proposal.NS+'/actual_solver_result_v1.json')['binding'],exact_review_binding=c.snapshot(proposal.NS+'/actual_exact_mixed_surrogate_review_v1.json')['binding'],independent_exact_side_checks=11970,independent_OR_alternatives=13680,independent_native_surrogate_count=173,independent_canonical_count=42,independent_floor_count=1440,returned1587_factor_gradient_checks=1587,exact_surrogate_passed=exact_pass,exact_failed_sides=len(violations),negative_unmodeled_affine_energies=len(negative),OR_groups_passed=sum(g['passed'] for g in OR),old_vs_returned_profile_binding=profile_binding,returned_gradient_binding=gradient_binding,parameter_map_open_attempts=attempts,real_quality='147/173_NOT_REEVALUATED',new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh independent returned-vector review');old=proposal.load('CPU_plan_v1.json');review=proposal.load('actual_CPU_review_v1.json');out=proposal.load('actual_CPU_outcome_v1.json');solver=proposal.load('actual_solver_result_v1.json')
    c.require(out['status']=='PASS_E438_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and review['solver_calls']==solver['solver_calls']==1 and solver['seconds']<120 and review['CPU_seconds']<180 and out['parent_seconds']<210,'One original bounded solver and completed original exact review')
    from assets.finalize_e431_screen23_v1 import closed
    c.require(closed(out['owned_cleanup']),'Original proposal worker exited and resources closed')
    paths=[proposal.NS+'/'+name for name in ['CPU_plan_v1.json','actual_solver_result_v1.json','actual_solver_started_v1.json','actual_CPU_review_v1.json','actual_CPU_outcome_v1.json','actual_exact_mixed_surrogate_review_v1.json','actual_real_constraint_values_and_jacobian_v1.npz','preflight_exact_mixed_surrogate_review_v1.json','next_CPU_single_curvature_proposal_scope_v1.json']]
    for row in old['inputs']+old['sources']+old['protected']:c.verify(row)
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_READ_ONLY_INDEPENDENT_RETURNED_VECTOR_REVIEW',inputs=old['inputs']+[c.snapshot(path) for path in paths],sources=old['sources']+[c.snapshot(SOURCE)],protected=old['protected'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,automatic_retries=0,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<210 and not (OUT/'STOP.json').exists(),'Independent parent210sec/STOP')
        if job is not None:
            m=job.members();c.require(len(m)<=1 and sum(r['rss_bytes'] for r in m.values())<2<<30,'Single independent CPU2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E439_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Independent returned proposal exact review completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original native resources closed')
    save('CPU_outcome_v1.json',dict(status='PASS_E439_REVIEW_AND_RESOURCES_CLOSED' if not errors else 'STOP_E439_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began));print(json.dumps(dict(status='PASS_E439_REVIEW_AND_RESOURCES_CLOSED' if not errors else 'STOP_E439_NO_RETRY',errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
