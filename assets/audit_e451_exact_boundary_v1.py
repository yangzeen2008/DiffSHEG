# coding: utf-8
"""Read-only all-guard audit at the immutable E449 point; never forms a step."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import json, math, os, subprocess, sys, time, uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import verify_e450_phase83_precision_result_v1 as previous
from assets.finalize_e400_composite_output_v1 import arrays
c=previous.c
SOURCE='assets/audit_e451_exact_boundary_v1.py'
NS='logs/e451_exact_boundary_audit_20261019';OUT=ROOT/NS
SCOPE=previous.NS+'/next_CPU_exact_boundary_audit_scope_v1.json'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'Bounded audit artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def fraction(value):return dict(numerator=str(value.numerator),denominator=str(value.denominator),float_diagnostic=float(value))

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E451_NONCE')==token['nonce'],'Original owned audit')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No checkpoint/parameter-map opens')
    sys.addaudithook(audit);sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.framework_free()
        c.require(time.monotonic()-began<180 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU180sec/2GiB/STOP')
        c.require(not any(k.split('.')[0] in ('scipy','torch') for k in sys.modules),'No solver/framework imports')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    scope=read(SCOPE);model=read(scope['original_full_model_binding']['path']);partial=read(scope['actual83_model_binding']['path'])
    old=arrays(scope['existing69_factor_binding']['path']);added=arrays(scope['new14_factor_binding']['path'])
    c.require(not set(old)&set(added),'Disjoint residual archives');factor=dict(old,**added)
    A=arrays(scope['original_full_arrays_binding']['path'])['primitive_response'][1]
    scale=arrays(scope['original_scale_arrays_binding']['path']);sigma=float(scale['single_binary_coefficient_scale'][1][0]);scales=scale['primitive_binary_scales'][1]
    solver=read(scope['selected_solver_outcome_binding']['path']);checkpoint=read(scope['selected_checkpoint_binding']['path'])['record'];exact=read(scope['selected_exact_review_binding']['path']);x=solver['selected_coefficients'];xf=[F(v) for v in x]
    c.require(x==exact['coefficients'] and solver['selected_z']==checkpoint['z'] and x==[float(v)*sigma for v in checkpoint['z']],'Same existing point only')
    reviewed=read(scope['independent_selected_review_binding']['path']);derivative_binding=reviewed['gradient_readback_binding']
    c.require(c.snapshot(derivative_binding['path'],budget)['binding']==derivative_binding,'Frozen independent1909 derivatives')
    derivatives=read(derivative_binding['path']);lookup={r['primitive_index']:r for r in partial['rows']}
    deriv={(r['primitive_index'],r['direction_index']):r['independent_selected_point_gradient'] for r in derivatives['rows']}
    c.require(len(lookup)==83 and len(deriv)==1909 and sigma==.015625,'Original83 factors and coefficient units')
    nz=[(j,v) for j,v in enumerate(xf) if v];values=[];gradients=[];rows=[];sides=[];violations=[];negative=[];coordinates=0
    for i,row in enumerate(model['primitive_rows']):
        if i%16==0:budget()
        if i in lookup:
            anchor=factor[f'anchor_residual_{i}'][1];J=factor[f'residual_jacobian_{i}'][1];total=F(0)
            for k,base in enumerate(anchor):
                if k%512==0:budget()
                residual=F(float(base))+sum((F(float(J[k*23+j]))*v for j,v in nz),F(0));total+=residual*residual
            value=total/lookup[i]['normalization_denominator'];gradient=[deriv[i,j] for j in range(23)];coordinates+=len(anchor)
        else:
            value=F(row['base'])+sum((F(float(A[i*23+j]))*v for j,v in nz),F(0));gradient=[float(A[i*23+j]) for j in range(23)]
        values.append(value);gradients.append(gradient);lo=value-F(D(row['lower_exact']));hi=F(D(row['upper_exact']))-value;s=float(scales[i])
        if row['family']!='raw_face' and value<0:negative.append(i)
        rows.append(dict(primitive_index=i,key=row['key'],family=row['family'],value_exact=fraction(value),lower_slack_exact=fraction(lo),upper_slack_exact=fraction(hi),original_binary_scale=s,gradient_in_original_coefficient_units=gradient,derivative_source='E450_independent_fixed_point_factor_reduction' if i in lookup else 'original_affine_response'))
        for side,slack in ((2*i,hi),(2*i+1,lo)):
            sides.append(dict(original_side_index=side,primitive_index=i,key=row['key'],slack=slack,scaled_slack=slack*F(s),jacobian_z_Linf=max(abs(v)*s*sigma for v in gradient)))
            if slack<0:
                excess=-slack;violations.append(dict(original_side_index=side,key=row['key'],family=row['family'],excess_numerator=str(excess.numerator),excess_denominator=str(excess.denominator),excess_float=float(excess)))
    c.require(len(rows)==5985 and len(sides)==11970 and coordinates==321198 and violations==exact['violations'] and not negative,'Every original exact side at the one stored vector')
    OR=[]
    for k,g in enumerate(model['existential_obligations']):
        budget();ids=g['candidate_primitive_indices'];ge=g['operator']=='some_cell_ge';bound=F(D(g['bound_exact']));extreme=(max if ge else min)(values[i] for i in ids);active=[i for i in ids if values[i]==extreme];sign=1 if ge else -1;slack=sign*(extreme-bound)
        satisfying=sum(values[i]>=bound if ge else values[i]<=bound for i in ids)
        gradient=[sign*math.fsum(gradients[i][j] for i in active)/len(active) for j in range(23)]
        OR.append(dict(metric=g['metric'],operator=g['operator'],candidate_count=len(ids),satisfying_count=satisfying,passed=satisfying>0,slack_exact=fraction(slack),original_binary_scale=float(scale['OR_binary_scales'][1][k]),active_tied_count=len(active),fixed_point_gradient_in_original_coefficient_units=gradient,witness_selected=False))
    c.require(len(OR)==7 and sum(g['candidate_count'] for g in OR)==13680 and all(g['passed'] for g in OR),'All original OR alternatives, no new witness')
    keyed={r['key']:r['index'] for r in model['primitive_rows']};raw_faces=[r for r in model['primitive_rows'] if r['family']=='raw_face'];native=[]
    for g in model['native173_original_direct_guards']:
        budget();key=g['metric'];cap=F(g['original_native_cap']);kind=g['kind']
        if kind=='native_component_MSE':v=values[keyed[key]];ok=0<=v<=cap
        elif kind=='native_absolute_amplitude_error':
            start,stop=g['span'];v=values[keyed[f'{g["amplitude_kind"]}/{g["group"]}/{start}:{stop}']];target=F(g['target_amplitude']);lo=max(F(0),target-cap);hi=target+cap;ok=v>=0 and lo*lo<=v<=hi*hi
        elif kind=='native_maximum_adjacent_angle':
            vs=[values[r['index']] for r in model['primitive_rows'] if r['family']=='transition_energy' and key in r['lineage']['native_parent_metrics']];ok=bool(vs) and all(0<=v<=cap*cap for v in vs)
        else:
            c.require(kind=='native_absolute_face_extreme_error','Original native guard kind');vs=[values[r['index']] for r in raw_faces if r['lineage']['channel_index'] in g['group_indices']];extreme=(min if g['extreme']=='min' else max)(vs);ok=abs(extreme-F(g['target_extreme']))<=cap
        native.append(dict(metric=key,passed=ok))
    c.require([v['passed'] for v in native]==[v['exact_real_mixed_surrogate_passed'] for v in exact['all173_surrogate_native_guards']],'All173 exact guard decisions reproduced')
    floors=[dict(primitive_index=g['primitive_index'],slack_exact=fraction(values[g['primitive_index']]-F(g['original_floor']['required_raw_floor']))) for g in model['original1440_floor_links']]
    c.require(sum(F(int(v['slack_exact']['numerator']),int(v['slack_exact']['denominator']))>=0 for v in floors)==1439,'Original1440 floors')
    full=save('all_guard_exact_margins_and_fixed_point_responses_v1.json',dict(status='ALL_GUARDS_AT_EXISTING_E449_COEFFICIENTS_ONLY',coefficients=x,primitive_rows=rows,OR_groups=OR,native173=native,floors1440=floors,scientific_tolerance=0,new_coefficients=0,new_directions=0,new_solver_calls=0))
    def display(s):return dict(original_side_index=s['original_side_index'],key=s['key'],slack_exact=fraction(s['slack']),scaled_slack_exact=fraction(s['scaled_slack']),jacobian_z_Linf=s['jacobian_z_Linf'])
    positive=sorted((s for s in sides if s['slack']>0),key=lambda s:s['scaled_slack']);zeros=[display(s) for s in sides if s['slack']==0]
    debt=sides[8627];c.require(debt['original_side_index']==8627 and debt['key']=='raw_face/27/11' and len(violations)==1,'Named sole lower-side debt')
    row=model['primitive_rows'][4313];a=gradients[4313];raw=values[4313];lower=F(D(row['lower_exact']));numeric_raw=row['base']+math.fsum(v*t for v,t in zip(a,x));numeric_slack=(numeric_raw-float(row['lower_exact']))*float(scales[4313]);jac=[v*float(scales[4313])*sigma for v in a]
    u=2.**-53;gamma=47*u/(1-47*u);sum_absolute=abs(row['base'])+math.fsum(abs(v*t) for v,t in zip(a,x));forward_diagnostic=gamma*sum_absolute
    gradient=[numeric_slack*v for v in jac];observed=checkpoint['gradient'];differences=[abs(v-t) for v,t in zip(gradient,observed)]
    # Comparing two floating reductions uses arithmetic propagation only, never
    # a relaxation of any original scientific inequality.
    slack_reduction_bound=2*forward_diagnostic*float(scales[4313])+4*math.ulp(numeric_slack)
    gradient_gate=slack_reduction_bound*max(abs(v) for v in jac)+gamma*max(abs(v) for v in observed)
    c.require(max(differences)<=gradient_gate,'Sole remaining affine debt explains stored full objective gradient')
    actual_phi=.5*numeric_slack*numeric_slack
    c.require(abs(actual_phi-checkpoint['Phi'])<=abs(numeric_slack)*slack_reduction_bound+.5*slack_reduction_bound**2+gamma*actual_phi,'Sole affine debt explains full Phi')
    floor=[g for g in model['original1440_floor_links'] if g['primitive_index']==4313];c.require(len(floor)==1 and F(floor[0]['original_floor']['required_raw_floor'])==lower,'Same unchanged native/1440 floor threshold')
    diagnostic=save('remaining_affine_boundary_and_stopping_diagnosis_v1.json',dict(status='EXACT_DEBT_REMAINS_DESPITE_GTOL_STOP',primitive_index=4313,key=row['key'],lineage=row['lineage'],original_floor_lineage=floor[0],affine_base=row['base'],original_response_row=a,existing_coefficients=x,exact_raw_value=fraction(raw),exact_lower_bound=fraction(lower),exact_debt=fraction(lower-raw),fixed_coefficient_sigma=sigma,original_binary_row_scale=float(scales[4313]),numeric_raw_value=numeric_raw,numeric_scaled_slack=numeric_slack,full_Phi_from_sole_debt=actual_phi,full_gradient_from_sole_debt=gradient,journal_gradient_Linf=max(abs(v) for v in observed),largest_gradient_reconstruction_error=max(differences),nonzero_original_response_count=sum(v!=0 for v in a),raw_value_ulp=math.ulp(float(raw)),exact_debt_in_raw_value_ulps=float(lower-raw)/math.ulp(float(raw)),conservative_47_operation_forward_roundoff_diagnostic=forward_diagnostic,exact_debt_over_forward_roundoff_diagnostic=float(lower-raw)/forward_diagnostic,configured_gtol=1e-12,one_active_debt_scaled_threshold_implied_by_gtol=1e-12/max(abs(v) for v in jac),gradient_threshold_is_not_feasibility_tolerance=True,no_zero_gradient_or_global_stationarity_claim=True,no_rounding_excuse_or_bound_relaxation=True,new_step_or_coefficients_formed=False))
    margins=save('all_guard_margin_inventory_v1.json',dict(status='ALL_ORIGINAL_GUARDS_HAVE_MARGIN_RESPONSE_READBACK',exact_negative_sides=len(violations),exact_zero_sides=len(zeros),exact_positive_sides=len(positive),smallest_positive_scaled_sides=[display(s) for s in positive[:30]],exact_zero_side_rows=zeros,positive_sides_numerically_displaying_zero=sum(float(s['slack'])==0 for s in positive),all_other_sides_strictly_positive=not zeros and len(positive)==11969,original_OR_groups=OR,passed_native173=sum(g['passed'] for g in native),passed_floor1440=1439,all_guards_binding=full,no_safe_repair_claim_before_new_exact_review=True))
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E451_READ_ONLY_EXACT_BOUNDARY_AUDIT',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,existing_point_vectors_evaluated=1,exact_side_checks=11970,native_checks=173,floor_checks=1440,OR_groups=7,OR_alternatives=13680,exact_failed_sides=1,exact_positive_sides=len(positive),exact_zero_sides=len(zeros),factor_coordinates=coordinates,derivative_binding=derivative_binding,all_guard_binding=full,diagnosis_binding=diagnostic,margin_inventory_binding=margins,parameter_map_open_attempts=attempts,new_solver_calls=0,new_coefficients=0,new_directions=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,real_quality='147/173_NOT_REEVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh E451 audit');old=previous.load('CPU_plan_v1.json');previous_out=previous.load('CPU_outcome_v1.json')
    from assets.finalize_e431_screen23_v1 import closed
    c.require(not previous_out['errors'] and closed(previous_out['owned_cleanup']),'Previous review resources closed')
    for snap in old['inputs']+old['sources']+old['protected']:c.verify(snap)
    scope=read(SCOPE)
    for key,b in scope.items():
        if key.endswith('_binding'):c.require(c.snapshot(b['path'])['binding']==b,'Frozen E450 scope binding')
    inputs=old['inputs']+[c.snapshot(SCOPE),c.snapshot(previous.NS+'/CPU_review_v1.json')]
    inputs.append(c.snapshot(previous.load('CPU_review_v1.json')['gradient_readback_binding']['path']))
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_E451_READ_ONLY_BOUNDARY_AUDIT',inputs=inputs,sources=old['sources']+[c.snapshot(SOURCE)],protected=old['protected'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,automatic_retries=0,new_solver_calls=0,new_coefficients=0,new_GPU_calls=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<210 and not (OUT/'STOP.json').exists(),'Audit parent210sec/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(v['rss_bytes'] for v in members.values())<2<<30,'Single audit CPU2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E451_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Read-only exact audit completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Native audit resources closed')
    result=dict(status='PASS_E451_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E451_NO_AUTOMATIC_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began)
    save('CPU_outcome_v1.json',result);print(json.dumps(result),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
