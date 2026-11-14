# coding: utf-8
"""Independent exact review of one selected83-factor solver checkpoint; no optimizer."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import collections,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e447_phase83_feasibility_v1 as proposal
from assets.finalize_e400_composite_output_v1 import arrays
c=proposal.c;SOURCE='assets/verify_e448_phase83_selected_result_v1.py'
NS='logs/e448_phase83_selected_result_review_20261019';OUT=ROOT/NS

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded review artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E448_NONCE')==token['nonce'],'Original owned independent review')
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
    scope=read(proposal.SCOPE);model=read(scope['original_full_model_binding']['path']);partial=read(scope['actual83_model_binding']['path']);old_factor=arrays(scope['existing69_factor_binding']['path']);new_factor=arrays(scope['new14_factor_binding']['path']);c.require(not set(old_factor)&set(new_factor),'Disjoint old/new factor archive keys');factor=dict(old_factor,**new_factor);A=arrays(scope['original_full_arrays_binding']['path'])['primitive_response'][1]
    outcome=proposal.load('actual_solver_outcome_v1.json');checkpoint=proposal.load('actual_accepted_checkpoint_v1.json');saved=proposal.load('actual_exact83_review_v1.json');original_review=proposal.load('actual_CPU_review_v1.json');scale_arrays=arrays(scope['original_scale_arrays_binding']['path']);scales=scale_arrays['primitive_binary_scales'][1];sigma=float(scale_arrays['single_binary_coefficient_scale'][1][0]);x=outcome['selected_coefficients'];source_model=read(scope['actual83_model_binding']['path']);old69=read(source_model['existing69_model_binding']['path']);added={r['primitive_index'] for r in partial['rows']}-{r['primitive_index'] for r in old69['rows']}
    c.require(saved['coefficients']==x and x==[float(v)*sigma for v in outcome['selected_z']] and outcome['selected_z']==checkpoint['record']['z'],'One selected accepted checkpoint, exact binary coefficient conversion')
    trace_path=ROOT/proposal.NS/'actual_solver_trace_v1.jsonl';records=[];trace_end=0;sequence=evaluations=iterations=0;last_time=0.;initial=last_accepted=None;all_OR_strict=True;maximum_ties=0;Phi_increases=0;previous_accepted_Phi=None;checkpoint_seen=False
    with trace_path.open('rb') as stream:
        for line in stream:
            budget();trace_end+=len(line);entry=json.loads(line);sequence+=1;c.require(entry['sequence']==sequence and entry['seconds']>=last_time,'Ordered durable trace with contiguous sequence numbers');last_time=entry['seconds'];kind=entry['kind']
            c.require(len(entry['z'])==len(entry['gradient'])==23 and all(math.isfinite(float(v)) for v in entry['z']+entry['gradient']) and math.isfinite(entry['Phi']) and entry['Phi']>=0,'All genuine trace coordinates/gradients/Phi finite')
            if kind=='initial':c.require(sequence==1 and initial is None,'Exactly one initial trace point');initial=entry;last_accepted=entry;previous_accepted_Phi=entry['Phi']
            elif kind=='evaluation':evaluations+=1
            elif kind=='accepted_iteration':
                iterations+=1;Phi_increases+=int(entry['Phi']>previous_accepted_Phi);previous_accepted_Phi=entry['Phi'];last_accepted=entry
            else:raise RuntimeError('Unknown real trace event')
            c.require(entry['evaluations']==evaluations and entry['accepted_iterations']==iterations,'Evaluation/accepted-iteration counters match every trace event')
            c.require(len(entry['OR_records'])==7 and sum(v['candidate_count'] for v in entry['OR_records'])==13680 and all(not v['witness_selected_or_persisted'] for v in entry['OR_records']),'All original OR alternatives recorded at every event')
            all_OR_strict=all_OR_strict and all(v['slack_raw']>0 for v in entry['OR_records']);maximum_ties=max(maximum_ties,max(v['tied_active_count'] for v in entry['OR_records']))
            norm=math.sqrt(math.fsum(float(v)*float(v) for v in entry['gradient']));c.require(abs(norm-entry['gradient_norm'])<=1e-12+1e-10*norm,'Every stored gradient norm independently reduced')
            if trace_end==checkpoint['trace_end']:c.require(entry==checkpoint['record'],'Checkpoint entry matches actual trace prefix');checkpoint_seen=True
            records.append(entry)
    start_point=read(scope['stored_coefficients_binding']['path']);c.require(initial['z']==start_point['z'] and last_accepted==checkpoint['record'] and last_accepted['sequence']==outcome['selected_checkpoint_sequence'] and checkpoint_seen,'Latest accepted/initial checkpoint selected, never final trial or best-point scan')
    c.require(outcome['accepted_iterations']==iterations and outcome['function_evaluations']==evaluations and outcome['solver_calls']==1,'One actual solver call with complete journal counters')
    for key,path in [('checkpoint_binding','actual_accepted_checkpoint_v1.json'),('trace_binding','actual_solver_trace_v1.jsonl')]:c.require(c.snapshot(proposal.NS+'/'+path,budget)['binding']==outcome[key],'Selected solver outcome trace/checkpoint digests')
    c.require(outcome['termination'] in ('NORMAL_NUMERICAL_RETURN','SOFT_DEADLINE'),'Frozen outcome types only')
    if outcome['termination']=='SOFT_DEADLINE':c.require(not outcome['normal_solver_return'] and outcome['solver_success'] is None and outcome['solver_status'] is None,'Deadline is not a normal/converged result')
    else:c.require(outcome['normal_solver_return'] and outcome['library_iterations']==iterations,'Normal library iteration count matches accepted trace')
    path_binding=save('independent_selected_checkpoint_trace_review_v1.json',dict(status='PASS_ONE_SELECTED_CHECKPOINT_AND_FULL_REAL_TRACE',termination=outcome['termination'],normal_solver_return=outcome['normal_solver_return'],solver_success=outcome['solver_success'],solver_status=outcome['solver_status'],trace_records=sequence,evaluations=evaluations,accepted_iterations=iterations,initial_Phi=initial['Phi'],selected_Phi=last_accepted['Phi'],relative_squared_violation_reduction=1-last_accepted['Phi']/initial['Phi'],initial_scaled_Linf=initial['scaled_Linf'],selected_scaled_Linf=last_accepted['scaled_Linf'],selected_gradient_norm=last_accepted['gradient_norm'],initial_numeric_failed=initial['numeric_failed_slacks'],selected_numeric_failed=last_accepted['numeric_failed_slacks'],accepted_Phi_increases=Phi_increases,all_OR_strict_at_recorded_points=all_OR_strict,maximum_OR_tied_count=maximum_ties,no_continuum_path_claim=True,selected_last_accepted_not_best_or_trial=True,new_solver_calls=0,new_coefficients=0))
    numeric_values=[];gradient_matrix=[]
    anchor_checks=[]
    xf=[F(v) for v in x];nz=[(j,v) for j,v in enumerate(xf) if v];lookup={row['primitive_index']:row for row in partial['rows']};values=[];violations=[];negative=[];gradient_checks=[];factor_coordinates=0
    for i,row in enumerate(model['primitive_rows']):
        if i%16==0:budget()
        if i in lookup:
            a=factor[f'anchor_residual_{i}'][1];J=factor[f'residual_jacobian_{i}'][1];n=lookup[i]['normalization_denominator'];total=F(0);numeric_residual=[]
            for k,base in enumerate(a):
                if k%512==0:budget()
                residual=F(float(base))+sum((F(float(J[k*23+j]))*v for j,v in nz),F(0));total+=residual*residual
                numeric_residual.append(float(base)+math.fsum(float(J[k*23+j])*x[j] for j in range(23)))
            value=total/n;numeric_energy=math.fsum(v*v for v in numeric_residual)/n;numeric_values.append(numeric_energy);current_gradient=[]
            for j in range(23):
                projected=2*math.fsum(float(J[k*23+j])*v for k,v in enumerate(numeric_residual))/n;c.require(math.isfinite(projected),'Finite genuine selected-point factor derivative');current_gradient.append(projected)
                gradient_checks.append(dict(primitive_index=i,direction_index=j,independent_selected_point_gradient=projected))
                if i in added:
                    anchor=2*math.fsum(float(J[k*23+j])*float(v) for k,v in enumerate(a))/n;want=float(A[i*23+j]);gate=1e-8+1e-7*abs(want);c.require(anchor==float(factor[f'linear_float64_{i}'][1][j]) and abs(anchor-want)<=gate,'All322 added anchor factor/linear/original slope readbacks');anchor_checks.append(dict(primitive_index=i,direction_index=j,anchor_factor_slope=anchor,original_slope=want,numeric_limit=gate))
            factor_coordinates+=len(a);gradient_matrix.append(current_gradient)
        else:
            value=F(row['base'])+sum((F(float(A[i*23+j]))*v for j,v in nz),F(0));numeric_values.append(row['base']+math.fsum(float(A[i*23+j])*x[j] for j in range(23)));gradient_matrix.append([float(A[i*23+j]) for j in range(23)])
        values.append(value)
        if row['family']!='raw_face' and value<0:negative.append(dict(primitive_index=i,key=row['key'],value_float=float(value),unmodeled_curvature=True))
        for side,excess in ((2*i,value-F(D(row['upper_exact']))),(2*i+1,F(D(row['lower_exact']))-value)):
            if excess>0:violations.append(dict(original_side_index=side,key=row['key'],family=row['family'],excess_numerator=str(excess.numerator),excess_denominator=str(excess.denominator),excess_float=float(excess)))
    c.require(factor_coordinates==321198 and len(gradient_checks)==1909 and len(anchor_checks)==322 and violations==saved['violations'] and negative==saved['negative_unmodeled_affine_energies'],'Complete83 exact energies/11970 sides and1909 gradients/322 anchor slopes')
    OR=[]
    for g in model['existential_obligations']:
        budget();b=F(D(g['bound_exact']));vs=[values[i] for i in g['candidate_primitive_indices']];count=sum(v>=b for v in vs) if g['operator']=='some_cell_ge' else sum(v<=b for v in vs)
        OR.append(dict(metric=g['metric'],operator=g['operator'],candidate_count=len(vs),satisfying_count=count,passed=count>0,witness_selected=False))
    c.require(OR==saved['all_OR_groups'] and sum(g['candidate_count'] for g in OR)==13680,'Every original OR alternative, no selected witness')
    keyed={r['key']:r['index'] for r in model['primitive_rows']};raw_faces=[r for r in model['primitive_rows'] if r['family']=='raw_face'];native=[];passed={}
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
            c.require(kind=='native_absolute_face_extreme_error','Original native kind');vs=[values[r['index']] for r in raw_faces if r['lineage']['channel_index'] in g['group_indices']];extreme=min(vs) if g['extreme']=='min' else max(vs);v=abs(extreme-F(g['target_extreme']));ok=v<=cap;numeric=float(v)
        passed[key]=ok;native.append(dict(metric=key,exact_real_mixed_surrogate_passed=ok,numeric_surrogate_value_diagnostic_only=numeric,original_cap=g['original_native_cap'],not_original_Float64_native_output_evaluation=True))
    canonical=[dict(region=g['region'],metric=g['metric'],mixed_surrogate_passed=passed[g['metric']]) for g in model['canonical42_original_direct_guards']];floors=sum(values[row['primitive_index']]>=F(row['original_floor']['required_raw_floor']) for row in model['original1440_floor_links'])
    c.require(native==saved['all173_surrogate_native_guards'] and canonical==saved['canonical42_surrogate'] and floors==saved['passed_exact_floor1440'] and len(native)==173 and len(canonical)==42 and len(model['original1440_floor_links'])==1440,'Full independent exact173/42/floor1440 acceptance readback')
    exact_pass=not violations and all(g['passed'] for g in OR) and all(passed.values()) and floors==1440;c.require(exact_pass==saved['exact_mixed_surrogate_passed'] and saved['modeled_squared_rows']==83 and saved['unknown_squared_curvature_rows']==2842 and saved['raw_face_affine_rows']==3060 and saved['scientific_tolerance']==0,'Correct83 metadata and exact scientific gates')
    c.require(len(numeric_values)==len(gradient_matrix)==5985,'All83 factor and5902 affine values/gradients evaluated at selected checkpoint only')
    slacks=[];jacobian=[];slack_errors=[];jacobian_errors=[]
    # Numerical comparison bounds propagate the already fixed scalar-value and
    # derivative consistency gates. Scientific acceptance above is exact/zero.
    for i,row in enumerate(model['primitive_rows']):
        val=numeric_values[i];grad=gradient_matrix[i];e=1e-10+1e-9*abs(val);scale=float(scales[i]);upper=(float(row['upper_exact'])-val)*scale;lower=(val-float(row['lower_exact']))*scale
        for sign,s in [(-1,upper),(1,lower)]:
            slacks.append(s);jacobian.append([sign*v*scale*sigma for v in grad]);slack_errors.append(e*scale+8*math.ulp(s));jacobian_errors.append([(1e-8+1e-7*abs(v))*scale*sigma+8*math.ulp(sign*v*scale*sigma) for v in grad])
    for k,g in enumerate(model['existential_obligations']):
        ids=g['candidate_primitive_indices'];ge=g['operator']=='some_cell_ge';extreme=max(numeric_values[i] for i in ids) if ge else min(numeric_values[i] for i in ids);active=[i for i in ids if numeric_values[i]==extreme];sign=1 if ge else -1;scale=float(scale_arrays['OR_binary_scales'][1][k]);max_error=max(1e-10+1e-9*abs(numeric_values[i]) for i in ids)
        possible=[i for i in ids if abs(numeric_values[i]-extreme)<=2*max_error];avg=[math.fsum(gradient_matrix[i][j] for i in active)/len(active) for j in range(23)];s=sign*(extreme-float(g['bound_exact']))*scale
        slacks.append(s);jacobian.append([sign*v*scale*sigma for v in avg]);slack_errors.append(max_error*scale+8*math.ulp(s));jacobian_errors.append([(max(abs(gradient_matrix[i][j]-avg[j])+1e-8+1e-7*abs(gradient_matrix[i][j]) for i in possible))*scale*sigma+8*math.ulp(sign*avg[j]*scale*sigma) for j in range(23)])
    neg=[min(s,0.) for s in slacks];negative_errors=[e if s<=e else 0. for s,e in zip(slacks,slack_errors)];phi=.5*math.fsum(v*v for v in neg);u=2.**-53;k=2*11977+8;gamma=2*k*u/(1-k*u);phi_bound=.5*math.fsum(2*abs(v)*e+e*e for v,e in zip(neg,negative_errors))+gamma*phi+8*math.ulp(phi)
    c.require(abs(phi-last_accepted['Phi'])<=phi_bound,'Selected Phase-I Phi independently reduced under propagated original numerical gates')
    feasibility_checks=[]
    for j in range(23):
        products=[v*row[j] for v,row in zip(neg,jacobian)];want=math.fsum(products);bound=math.fsum(abs(v)*ej[j]+abs(row[j])*en+en*ej[j] for v,row,en,ej in zip(neg,jacobian,negative_errors,jacobian_errors))+gamma*math.fsum(abs(v) for v in products)+8*math.ulp(want);got=last_accepted['gradient'][j]
        c.require(abs(want-got)<=bound,'All23 selected-point Phase-I derivatives independently reconstructed from full factors/affine rows')
        feasibility_checks.append(dict(direction_index=j,independent_gradient=want,journal_gradient=got,numeric_propagation_bound=bound))
    reduction_binding=save('independent_selected_Phi_and_gradient_reduction_v1.json',dict(status='PASS_SELECTED_FULL11977_OBJECTIVE_AND23_GRADIENT_REDUCTIONS',independent_Phi=phi,journal_Phi=last_accepted['Phi'],numeric_propagation_bound=phi_bound,gradient_checks=feasibility_checks,uses_original_scalar_numerical_consistency_gates_only=True,scientific_acceptance_remains_exact_zero_tolerance=True))
    gradient_binding=save('all1909_fixed_point_factor_derivative_readbacks_v1.json',dict(status='INDEPENDENT1909_SELECTED_POINT_FACTORS_AND322_ANCHOR_SLOPES',rows=gradient_checks,added_anchor_checks=anchor_checks,new_Gram_constructions=0))
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E448_SELECTED83_CHECKPOINT_INDEPENDENT_EXACT_REVIEW',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,independent_selected_checkpoint_vectors=1,exact_side_checks=11970,OR_alternatives=13680,native_surrogate_checks=173,canonical_checks=42,floor_checks=1440,modeled_squared_rows=83,unknown_squared_curvature_rows=2842,raw_face_affine_rows=3060,factor_coordinates=321198,factor_derivatives_reduced=1909,added_anchor_slope_checks=322,Phi_independent=phi,exact_passed=exact_pass,exact_failed_sides=len(violations),negative_unmodeled_affine_energies=len(negative),OR_groups_passed=sum(v['passed'] for v in OR),gradient_readback_binding=gradient_binding,selected_path_binding=path_binding,selected_reduction_binding=reduction_binding,parameter_map_open_attempts=attempts,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,real_quality='147/173_NOT_REEVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh selected83-checkpoint independent review');old=proposal.load('CPU_plan_v1.json');review=proposal.load('actual_CPU_review_v1.json');out=proposal.load('actual_CPU_outcome_v1.json');solver=proposal.load('actual_solver_outcome_v1.json')
    c.require(out['status']=='PASS_E447_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and review['solver_calls']==solver['solver_calls']==1 and review['CPU_seconds']<780 and out['parent_seconds']<840,'One original83 optimization and completed exact review within frozen budgets')
    from assets.finalize_e431_screen23_v1 import closed
    c.require(closed(out['owned_cleanup']),'Original solver worker exited and physical resources closed')
    for row in old['inputs']+old['sources']+old['protected']:c.verify(row)
    paths=[proposal.NS+'/'+n for n in ['CPU_plan_v1.json','actual_CPU_review_v1.json','actual_CPU_outcome_v1.json','actual_solver_started_v1.json','actual_solver_outcome_v1.json','actual_exact83_review_v1.json','actual_solver_trace_v1.jsonl','actual_accepted_checkpoint_v1.json','next_one_CPU83_phase_I_execution_scope_v1.json']]
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_E448_ONE_SELECTED83_POINT_INDEPENDENT_EXACT_REVIEW',inputs=old['inputs']+[c.snapshot(path) for path in paths],sources=old['sources']+[c.snapshot(SOURCE)],protected=old['protected'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,automatic_retries=0,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<210 and not (OUT/'STOP.json').exists(),'Independent parent210sec/STOP')
        if job is not None:
            m=job.members();c.require(len(m)<=1 and sum(r['rss_bytes'] for r in m.values())<2<<30,'Single independent CPU2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E448_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Independent returned proposal exact review completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original native resources closed')
    save('CPU_outcome_v1.json',dict(status='PASS_E448_READBACK_AND_RESOURCES_CLOSED' if not errors else 'STOP_E448_NO_AUTOMATIC_REPEAT',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began));print(json.dumps(dict(status='PASS_E448_READBACK_AND_RESOURCES_CLOSED' if not errors else 'STOP_E448_NO_AUTOMATIC_REPEAT',errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
