"""Bounded CPU-only exact feasibility obstruction for six measured columns.

Enumerate seven-row circuits among eleven currently failed conjunctive guards.
Proof multipliers are not parameter coefficients. No optimizer, model or AD.
"""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from itertools import combinations
import json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
from assets.finalize_e400_composite_output_v1 import arrays
NS='logs/e489_six_current_column_feasibility_20261020';OUT=ROOT/NS
SOURCE='assets/analyze_e489_six_current_column_feasibility_v1.py'
PREVIOUS='logs/e488_same_point_direction13_20261020'


def read(path):return json.loads((ROOT/path).read_bytes())


def verify(b):c.require(c.snapshot(b['path'])['binding']==b,'Frozen CPU input '+b['path'])


def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'Bounded CPU artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def det(matrix):
    rows=[row[:] for row in matrix];value=F(1);dimension=len(rows)
    for column in range(dimension):
        pivot=next((i for i in range(column,dimension) if rows[i][column]),None)
        if pivot is None:return F(0)
        if pivot!=column:rows[pivot],rows[column]=rows[column],rows[pivot];value=-value
        diagonal=rows[column][column];value*=diagonal
        for i in range(column+1,dimension):
            ratio=rows[i][column]/diagonal
            rows[i]=[a-ratio*b for a,b in zip(rows[i],rows[column])]
    return value


def worker():
    c.framework_free();began=time.monotonic();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E489_NONCE')==token['nonce']
              and c.snapshot(NS+'/CPU_plan_v1.json')['binding']==token['plan_binding'],'Original owned CPU proof worker')
    sys.addaudithook(lambda event,args:c.require(event not in ('subprocess.Popen','socket.__new__'),'No CPU worker children or network'))
    def budget():
        c.require(time.monotonic()-began<90 and not (OUT/'STOP.json').exists(),'CPU proof90 seconds/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules),'CPU proof search cannot load model or GPU frameworks')
    for b in plan['input_bindings']:verify(b)
    current=read(plan['registry_binding']['path']);model=read(plan['model_binding']['path'])
    data=[read(b['path']) for b in plan['current_details_bindings']]
    c.require(current['point']['existing_direction_indices']==[6,21,9,20,1,13],'Only current measured columns')
    failed=[];slopes=[];slacks=[];all_sides=[];all_G=[];all_slacks=[]
    for i,row in enumerate(model['primitive_rows']):
        if i%128==0:budget()
        p=[d['primitive_rows'][i] for d in data];v=p[0]['value']
        c.require(all(r['index']==i and r['key']==row['key'] and r['value']==v for r in p)
                  and [r['plus_derivative'] for r in p]==current['primitive_plus_response_rows'][i], 'All5985 current registry responses and exact common base')
        for offset,sign,bound in ((0,1,'upper_exact'),(1,-1,'lower_exact')):
            side=2*i+offset;s=sign*(F(Decimal(row[bound]))-F(v));g=[-sign*F(r['plus_derivative']) for r in p]
            c.require(all(d['physical_sides'][side]['original_side_index']==side
                          and F(d['physical_sides'][side]['current_exact_slack'])==s
                          and F(d['physical_sides'][side]['plus_slack_derivative'])==g[j]
                          and d['physical_sides'][side]['failed']==(s<0) for j,d in enumerate(data)), 'All11970 original exact sides and six current responses')
            all_sides.append(dict(original_side_index=side,key=row['key'],current_exact_slack=str(s),failed=s<0))
            all_G.append(g);all_slacks.append(s)
            if s<0:
                failed.append(dict(original_side_index=side,key=row['key'],current_exact_slack=str(s),
                    exact_slack_derivatives=[str(x) for x in g],slack_derivatives=[float(x) for x in g]))
                slopes.append(g);slacks.append(s)
    c.require(len(failed)==11,'All eleven failed conjunctive sides retained')
    for i,guard in enumerate(model['native173_original_direct_guards']):
        p=[d['native_rows'][i] for d in data]
        c.require(all(r['metric']==guard['metric'] and r['original_cap']==guard['original_native_cap']
                      and r['current_E470_value']==p[0]['current_E470_value'] and r['current_passed']==p[0]['current_passed'] for r in p)
                  and [r['plus_derivative'] for r in p]==current['native_plus_response_rows'][i]
                  and [r['minus_derivative'] for r in p]==current['native_minus_response_rows'][i], 'All173 native bases/caps/signed current columns preserved')
    cursor=0
    for group in model['existential_obligations']:
        for i in group['candidate_primitive_indices']:
            if cursor%256==0:budget()
            value=F(data[0]['primitive_rows'][i]['value']);bound=F(Decimal(group['bound_exact']));le=group['operator']=='some_cell_le'
            s=bound-value if le else value-bound
            for j,d in enumerate(data):
                a=d['OR_alternatives'][cursor];g=F(current['primitive_plus_response_rows'][i][j])*(-1 if le else 1)
                c.require(a['primitive_index']==i and a['metric']==group['metric'] and F(a['exact_slack'])==s
                          and a['satisfied']==(s>=0) and F(a['plus_slack_derivative'])==g,'All original13680 OR alternatives retained; no witness chosen')
            cursor+=1
    c.require(cursor==13680,'Original existential coverage')
    certificates=[];enumerated=0
    for ids in combinations(range(11),7):
        budget();enumerated+=1
        raw=[F((-1)**i)*det([slopes[ids[j]] for j in range(7) if j!=i]) for i in range(7)]
        if all(x<=0 for x in raw):raw=[-x for x in raw]
        if not(all(x>=0 for x in raw) and sum(raw)>0):continue
        w=[x/sum(raw) for x in raw];residuals=[sum(w[i]*slopes[ids[i]][j] for i in range(7)) for j in range(6)]
        rhs=sum(w[i]*slacks[ids[i]] for i in range(7))
        c.require(residuals==[F(0)]*6,'Exact six-column annihilator')
        if rhs<0:
            certificates.append(dict(original_side_indices=[failed[i]['original_side_index'] for i in ids],
                exact_nonnegative_multipliers=[str(x) for x in w],multiplier_floats=[float(x) for x in w],
                exact_column_residuals=[str(x) for x in residuals],exact_weighted_base_slack=str(rhs),weighted_base_slack_float=float(rhs)))
    perform_full_dual(plan,began,budget,current,model,data,failed,all_sides,all_G,all_slacks,enumerated,certificates)


def exact_weights(g):
    """Refine only proof multipliers, never parameter coordinates."""
    count=len(g);matrix=[[g[i][j] for i in range(count)]+[F(0)] for j in range(6)]
    matrix.append([F(1)]*count+[F(1)]);rank=0;pivots=[]
    for column in range(count):
        pivot=next((i for i in range(rank,len(matrix)) if matrix[i][column]),None)
        if pivot is None:continue
        matrix[rank],matrix[pivot]=matrix[pivot],matrix[rank]
        value=matrix[rank][column];matrix[rank]=[x/value for x in matrix[rank]]
        for i in range(len(matrix)):
            if i!=rank:
                factor=matrix[i][column];matrix[i]=[x-factor*y for x,y in zip(matrix[i],matrix[rank])]
        pivots.append(column);rank+=1
    c.require(rank==count and all(any(row[:count]) or row[-1]==0 for row in matrix),'Unique consistent exact proof-support refinement')
    weights=[F(0)]*count
    for i,j in enumerate(pivots):weights[j]=matrix[i][-1]
    c.require(all(x>=0 for x in weights) and sum(weights)==1
              and all(sum(weights[i]*g[i][j] for i in range(count))==0 for j in range(6)), 'Exact nonnegative normalized proof and six zero residuals')
    return weights


def perform_full_dual(plan,began,budget,current,model,data,failed,sides,G,slacks,enumerated,certificates):
    c.require(enumerated==330 and not certificates,'Actual failed-only330 seven-side search found no full-rank obstruction; not a feasibility conclusion')
    search=save('failed_only_seven_side_search_v1.json',dict(
        status='NO_RANK6_SEVEN_SIDE_OBSTRUCTION_FOUND_NOT_FULL_FEASIBILITY',failed_side_indices=[r['original_side_index'] for r in failed],
        seven_side_subsets_enumerated=enumerated,found_certificates=0,full_original_model_feasible=None))
    original=read(plan['original_execution_plan_binding']['path'])
    from assets.worker_platform_cache_e390_v1 import install
    install(read(original['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,scipy
    from scipy.optimize import linprog
    protocol=plan['dual_protocol'];c.require(scipy.__version__==protocol['scipy_version'],'Frozen actual SciPy version')
    raw=np.asarray([[float(v) for v in row] for row in G],dtype=np.float64)
    base=np.asarray([float(v) for v in slacks],dtype=np.float64)
    scales=np.maximum(1.0,np.maximum(np.abs(base),np.max(np.abs(raw),axis=1)))
    scaled=raw/scales[:,None];column_scales=np.maximum(1e-12,np.max(np.abs(scaled),axis=0))
    equality=np.vstack([(scaled/column_scales).T,np.ones(len(sides),dtype=np.float64)])
    rhs=np.asarray([0.0]*6+[1.0]);objective=base/scales
    budget();started=time.monotonic()
    # Exactly one bounded numerical discovery call. Its variables are proof
    # multipliers for original sides; no parameter correction is computed.
    answer=linprog(objective,A_eq=equality,b_eq=rhs,bounds=(0,None),method=protocol['method'],options=protocol['options'])
    seconds=time.monotonic()-started;budget()
    support=np.flatnonzero(answer.x>0).tolist() if answer.x is not None else []
    nb=save('one_full_conjunction_dual_discovery_v1.json',dict(
        status='NUMERICAL_PROOF_SUPPORT_ONLY_NOT_EXACT_ADMISSION',protocol=protocol,numpy_version=np.__version__,scipy_version=scipy.__version__,
        solver_status=int(answer.status),solver_success=bool(answer.success),solver_message=str(answer.message),
        solver_iterations=int(answer.nit),solver_seconds=seconds,objective_float=float(answer.fun) if answer.fun is not None else None,
        strictly_positive_support_indices=support,support_multipliers=[float(answer.x[i]) for i in support],
        support_row_scales=[float(scales[i]) for i in support],column_scales=column_scales.tolist(),
        maximum_scaled_equality_residual=float(np.max(np.abs(equality@answer.x-rhs))) if answer.x is not None else None,
        minimum_solver_multiplier=float(np.min(answer.x)) if answer.x is not None else None,
        new_solver_calls=1,parameter_coordinate_variables=0,new_parameter_points=0,optimizer_updates=0,
        no_OR_choice_or_parameter_radius_required_for_necessary_conjunction_proof=True))
    refined=None;reason=None
    if answer.success and answer.fun is not None and answer.fun<0 and 0<len(support)<=7:
        try:
            weights=exact_weights([G[i] for i in support]);weighted=sum(weights[k]*slacks[i] for k,i in enumerate(support))
            c.require(weighted<0,'Strictly negative exact original weighted base slack')
            refined=(weights,weighted)
        except Exception as exc:reason=dict(type=type(exc).__name__,message=str(exc))
    else:reason=dict(message='Numerical result did not expose a negative proof support of at most7 sides')
    if refined is None:
        save('CPU_result_v1.json',dict(status='UNDECIDED_NO_EXACT_FULL_CONJUNCTION_CERTIFICATE_NO_POINT',failed_only_search_binding=search,
            numerical_discovery_binding=nb,exact_refinement_failure=reason,full_model_feasible=None,new_solver_calls=1,
            new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,optimizer_updates=0,CPU_seconds=time.monotonic()-began))
        return
    weights,weighted=refined
    rows=[dict(sides[i],exact_slack_derivatives=[str(v) for v in G[i]],proof_multiplier_exact=str(weights[k]),
               proof_multiplier_float=float(weights[k])) for k,i in enumerate(support)]
    passed=[r['original_side_index'] for r in rows if not r['failed']]
    cb=save('exact_full_conjunction_six_current_columns_obstruction_v1.json',dict(
        status='EXACT_INFEASIBILITY_OF_STORED_SIX_COLUMN_FULL_CONJUNCTION',registry_binding=plan['registry_binding'],
        numerical_discovery_binding=nb,failed_only_search_binding=search,current_existing_direction_indices=[6,21,9,20,1,13],
        selected_original_side_indices=support,rows=rows,exact_nonnegative_multipliers=[str(v) for v in weights],
        multiplier_floats=[float(v) for v in weights],exact_column_residuals=['0']*6,
        exact_weighted_base_slack=str(weighted),weighted_base_slack_float=float(weighted),
        currently_passed_sides_in_proof=passed,
        proof='Every feasible six-coordinate affine correction satisfies the selected original conjunctive inequalities. Their nonnegative exact weighted sum has six zero derivative coefficients and strictly negative base slack, a contradiction. This excludes every OR extension or coefficient radius in this stored affine model.',
        numerical_tolerance_not_used_for_scientific_acceptance=True,exact_refinement_used_original_unscaled_Fraction_coefficients=True,
        parameter_coordinates_never_computed=True,proof_multipliers_not_loss_weights_or_correction_coefficients=True,
        exact_for_stored_Float64_derivatives_and_exact_original_bounds_only=True,true_network_derivative_error_bounds_certified=False,
        global_nonlinear_infeasibility_claim=False,finite_step_infeasibility_claim=False,
        new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_solver_calls=1,optimizer_updates=0))
    old=arrays(plan['old_response_binding']['path'])['primitive_response'][1];projections=[]
    for j in range(23):
        v=sum(weights[k]*(1 if side%2 else -1)*F(old[(side//2)*23+j]) for k,side in enumerate(support))
        projections.append(dict(existing_direction_index=j,old_anchor_weighted_slack_slope_exact=str(v),old_anchor_weighted_slack_slope=float(v),
            current_column_available=j in (6,21,9,20,1,13)))
    best=max((r for r in projections if not r['current_column_available']),key=lambda r:abs(F(r['old_anchor_weighted_slack_slope_exact'])))
    selection=save('remaining17_old_projection_measurement_selection_v1.json',dict(
        status='OLD_ANCHOR_PRIORITY_ONLY_CURRENT_RESPONSE_UNKNOWN',certificate_binding=cb,all23_old_projections=projections,
        selection_rule='Largest absolute old projection among17 unmeasured existing columns; ties keep ascending original index',
        selected_existing_direction_index=best['existing_direction_index'],selected_old_projection=best,
        no_old_column_inserted_into_current_matrix=True,no_parameter_coefficient_or_step_selected=True))
    catalog=read(plan['catalog_binding']['path']);index=best['existing_direction_index']
    save('next_CPU_existing_direction_preparation_scope_v1.json',dict(
        status='PREPARE_ONE_EXISTING_DIRECTION_AFTER_EXACT_FULL_SIX_COLUMN_OBSTRUCTION',
        scope='CPU preparation/replay of one existing direction at unchanged E470, justified by the exact full-original-conjunction six-column obstruction including previously passed guards. Old projection only ranks an unknown current response. Preserve raw sign, positive existing orientation, original primal bytes, all native and physical guards, OR handling, resource lifecycle and independent review. Any real JVP is a separately accounted case after readiness and resource gates; existing user time authorization persists. No new parameter point, gradient direction, training/default/holdout change, or automatic retry.',
        certificate_binding=cb,selection_binding=selection,current_six_column_registry_binding=plan['registry_binding'],
        selected_existing_direction=catalog['directions'][index],existing_orientation=1,
        original_normalized_direction_named_digest=original['normalized_direction_named_digests'][index],
        input_bindings=[plan['registry_binding'],plan['current_admission_binding']],new_GPU_calls=0,new_parameter_points=0))
    for b in plan['input_bindings']:verify(b)
    budget();save('CPU_result_v1.json',dict(status='COMPLETE_EXACT_FULL_SIX_CURRENT_COLUMN_OBSTRUCTION_CPU_ONLY',
        certificate_binding=cb,selection_binding=selection,failed_only_search_binding=search,numerical_discovery_binding=nb,
        current_existing_columns=[6,21,9,20,1,13],original_native_rows=173,original_exact_sides=11970,original_OR_alternatives=13680,
        failed_only_seven_side_subsets_enumerated=330,failed_only_full_rank_certificates_found=0,
        full_system_proof_side_count=len(support),previously_passed_sides_in_proof=passed,next_existing_direction_index=index,
        CPU_seconds=time.monotonic()-began,same_point_quality='163/173_UNCHANGED_REJECTED',
        new_GPU_calls=0,new_model_calls=0,new_parameter_AD_calls=0,new_parameter_points=0,new_solver_calls=1,optimizer_updates=0))


def main():
    c.framework_free();c.require(not OUT.exists(),'One fresh E489 CPU proof only')
    original=read(PREVIOUS+'/execution_plan_v1.json');comparison=read(PREVIOUS+'/six_current_columns_comparison_result_v1.json')
    accepted=c.snapshot(PREVIOUS+'/next_CPU_six_current_column_feasibility_scope_v1.json')['binding']
    verify(accepted)
    accepted_scope=read(accepted['path'])
    c.require(accepted_scope['registry_binding']==comparison['registry_binding'] and accepted_scope['current_existing_direction_indices']==[6,21,9,20,1,13],'Accepted six-column CPU assessment')
    physical=read(original['physical_plan_binding']['path']);admission=c.snapshot(PREVIOUS+'/independent_six_column_extensions_readback_v1.json')['binding']
    details=[]
    for ns in ('logs/e475_same_point_direction06_20261020','logs/e477_same_point_direction21_20261020','logs/e479_same_point_direction09_20261020','logs/e482_same_point_direction20_20261020','logs/e485_same_point_direction01_20261020',PREVIOUS):
        for phase in ('GPU','CPU'):
            o=read(ns+'/'+phase+'_owned_phase_outcome_v1.json');c.require(not o['errors'] and closed(o['owned_cleanup']),'All previous owned phases closed')
        details.append(read(ns+'/CPU_review_v1.json')['details_binding'])
    inputs=[accepted,comparison['registry_binding'],admission,physical['inputs']['model']['binding'],physical['inputs']['arrays']['binding'],
        original['direction_catalog_binding'],c.snapshot(PREVIOUS+'/execution_plan_v1.json')['binding'],c.snapshot(SOURCE)['binding']]+details
    runtime=['.venv/Lib/site-packages/scipy/version.py','.venv/Lib/site-packages/scipy/optimize/_linprog.py','.venv/Lib/site-packages/scipy/optimize/_linprog_highs.py','.venv/Lib/site-packages/scipy/optimize/_highs/_highs_wrapper.cp39-win_amd64.pyd','assets/worker_platform_cache_e390_v1.py']
    inputs += [c.snapshot(path)['binding'] for path in runtime]+[original['platform_binding']]
    for b in inputs:verify(b)
    OUT.mkdir();pb=save('CPU_plan_v1.json',dict(scope='CPU-only exact failed-subset search then at most one full-conjunction proof-multiplier LP; no correction coefficient or parameter point.',accepted_scope_binding=accepted,
        input_bindings=inputs,registry_binding=comparison['registry_binding'],current_admission_binding=admission,
        model_binding=physical['inputs']['model']['binding'],old_response_binding=physical['inputs']['arrays']['binding'],
        catalog_binding=original['direction_catalog_binding'],original_execution_plan_binding=c.snapshot(PREVIOUS+'/execution_plan_v1.json')['binding'],
        current_details_bindings=details,CPU_worker_seconds=90,CPU_owner_seconds=110,CPU_RSS_cap_bytes=1<<30,
        seven_side_search_count=330,selection_rule='First failed-subset proof, otherwise exact verification of LP proof support',automatic_retries=0,dual_protocol=dict(method='highs-ds',scipy_version='1.13.1',maximum_calls=1,options=dict(time_limit=20.0,maxiter=10000,presolve=True,dual_feasibility_tolerance=1e-9,primal_feasibility_tolerance=1e-9),objective='min sum(lambda_i*slack_i/row_scale_i)',equalities='sum(lambda_i*G_ij/row_scale_i/column_scale_j)=0 for all6 columns; sum(lambda_i)=1',variable_bounds='proof multipliers [0,+infinity); no parameter variables',row_scaling='max(1,abs(slack),max(abs(G)))',column_scaling='max absolute row-scaled column entry, floor1e-12',candidate_support='All strictly positive solution entries; no threshold; require at most7',exact_admission='Refine original unscaled Fraction support; nonnegative, sum1, all6 residuals exactly0, exact weighted slack<0',OR_handling='No witness choice: conjunction proof excludes all OR extensions; otherwise undecided',scientific_guard_relaxation=0)))
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];peak=0;began=time.monotonic();nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=pb))
    def budget():
        nonlocal peak
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'CPU proof parent110/STOP')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());peak=max(peak,rss)
            c.require(len(members)<=1 and rss<1<<30,'One CPU proof worker/1GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--cpu-worker'],cwd=ROOT,
                env=dict(os.environ,E489_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Complete exact CPU proof')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    if not resources:errors.append(dict(message='CPU proof native cleanup incomplete'))
    save('CPU_owned_outcome_v1.json',dict(status='PASS_E489_EXACT_CPU_PROOF_RESOURCES_CLOSED' if not errors else 'STOP_E489_CPU_PROOF_NO_RETRY',
        errors=errors,owned_cleanup=cleanup,resources_closed=resources,peak_RSS_bytes=peak,owner_seconds=time.monotonic()-began))
    c.require(not errors,'CPU proof and closure completed');print(json.dumps(read(NS+'/CPU_result_v1.json')))


if __name__=='__main__':
    if sys.argv[1:]==['--cpu-worker']:worker()
    elif not sys.argv[1:]:main()
    else:raise SystemExit('One CPU exact proof only')
