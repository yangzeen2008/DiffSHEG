# -*- coding: utf-8 -*-
"""CPU compile49 known energy conditions; one partial feasibility witness only."""
from pathlib import Path
import collections,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/check_e328_dual_reference_feasibility_v1.py'
NS='logs/e328_dual_reference_feasibility_20261018';OUT=ROOT/NS

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Small CPU metadata only')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh bounded partial-constraint feasibility namespace')
    pre='logs/e327_finite_failure_attribution_20261018/';next_plan=read(pre+'next_CPU_reformulation_requirements_v1.json');final=read(pre+'final_delivery_verification_v1.json')
    c.require(final['status']=='PASS_CPU_ATTRIBUTION_REQUIREMENTS_AND_PRESERVATION','Actual saved-endpoint attribution completed')
    paths=dict(quality=next_plan['all173_quality_requirement_binding']['path'],activity=next_plan['all42_activity_requirement_binding']['path'],
        anchor_metrics='logs/e302_six_full_finite_20261014/metrics_native_v1.json',candidate_metrics='logs/e326_single_full42_candidate_20261018/metrics_native_v1.json',
        references='logs/e296_finite_points_20261014/metrics_native_v1.json',original_intervals='logs/e310_individual_intervals_20261015_r2/review_v1.json',
        Gram='logs/e324_full_parameter_geometry_20261018_r2/verified_stream_checkpoint_v1.json',geometry='logs/e324_full_parameter_geometry_20261018_r2/author_review_v1.json',
        old_solution='logs/e325_full42_bounded_correction_20261018/coefficient_solution_v1.json',old_proposal='logs/e305_restoration_proposal_20261015/proposal_review_v1.json',prior_review=pre+'author_review_v1.json',prior_final=pre+'final_delivery_verification_v1.json')
    for key,b in [('quality',next_plan['all173_quality_requirement_binding']),('activity',next_plan['all42_activity_requirement_binding'])]:c.require(c.snapshot(paths[key])['binding']==b,'Exact original dual-reference requirements')
    protected=read('logs/e325_full42_bounded_correction_20261018/CPU_plan_v1.json')['protected']
    for row in protected:c.verify(row)
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_PARTIAL_49_CONSTRAINT_COMPILER_AND_ONE_FEASIBILITY_QP',inputs={k:c.snapshot(v) for k,v in paths.items()},protected=protected,
        sources=[c.snapshot(x) for x in (SOURCE,'assets/dual_reference_constraints_e328_v1.py','assets/experimental_rollout_pair_quality_v1.py','assets/probe_e250_cold_sampling_cost_v2.py')],
        CPU_seconds=90,parent_timeout_seconds=110,CPU_RSS_bytes=1<<30,solver='One SLSQP minimum-norm activity QP with exact active-face polish and independent primal-dual certificate',solver_maxiter=1000,solver_ftol=1e-12,
        active_tolerance=1e-7,KKT_tolerance=1e-8,physical_tolerance=1e-10,rank_relative_tolerance=1e-10,maximum_small_matrix_parameter_solutions=1,
        existing_backward_preserving_radius_reused=True,original_scientific_tolerance=0,new_full_parameter_files=0,new_model_evaluations=0,new_GPU_calls=0,new_parameter_VJPs=0,new_updates=0,
        scope='Compile all173; preserve unknown rows explicitly; only49 known energy-band conditions can enter one CPU local feasibility witness. No finite-quality admission or full parameter-vector publication.',training_authorized=False,paper_files_edited=False))
    print(json.dumps(dict(status='PASS_PREPARED_PARTIAL_CPU_CONSTRAINT_CHECK',binding=binding)),flush=True)

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E328_NONCE')==load('run_consumed_v1.json')['nonce'],'One owned CPU worker')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    from scipy.optimize import minimize,LinearConstraint,nnls
    from assets.dual_reference_constraints_e328_v1 import compile_requirements,require_complete_parameter_coverage,amplitude_scope
    from assets.experimental_rollout_pair_quality_v1 import profile
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'CPU90sec/1GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','datasets','trainers') for n in sys.modules),'No model or CUDA framework')
    get=lambda k:read(plan['inputs'][k]['binding']['path'])
    quality=get('quality');activity=get('activity');geometry=get('geometry');Gram=get('Gram');keys=geometry['region_order'];anchor=get('anchor_metrics')['metrics']['six_full_group_proposed_point'];refs=get('references')['metrics'];candidate=get('candidate_metrics')['metrics']['restored_proposed_point'];old=get('old_solution')
    system=compile_requirements(quality,activity,anchor,keys);compiled=save('compiled_parameter_constraints_v1.json',system)
    denied=False
    try:require_complete_parameter_coverage(system)
    except ValueError as e:denied='missing criteria' in str(e)
    c.require(denied,'Incomplete full173 request must be rejected, never zero-filled')
    idx={k:i for i,k in enumerate(keys)};G=np.asarray(Gram['parameter_Gram']);c.require(np.array_equal(G,np.asarray(geometry['geometry']['parameter_Gram'])) and Gram['all42_canonical_named_hashes_verified'],'Reuse independently streamed original42 Gram')
    rows=system['known_energy_constraints'];F=np.zeros((49,42));anchor_e=np.array([r['energy'] for r in get('original_intervals')['interval_rows']]);target_e=np.zeros(42)
    for i,k in enumerate(keys):
        row=next(r for r in rows if r['region']==k);target_e[i]=row['target_amplitude']**2
    checks=[]
    for i,r in enumerate(rows):
        for k,w in r['terms'].items():F[i,idx[k]]=w
        c.require(math.isclose(float(F[i]@anchor_e),r['anchor_energy'],abs_tol=1e-12,rel_tol=1e-9) and math.isclose(float(F[i]@target_e),r['target_amplitude']**2,abs_tol=1e-12,rel_tol=1e-9),'49 actual anchor/target weighted energy identities')
        for name,m in [('baseline',refs['baseline_B1']),('CFM',refs['CFM_proposed_point']),('anchor',anchor),('candidate',candidate)]:
            amp=amplitude_scope(r['metric'],m,'prediction');actual_error=abs(amp-r['target_amplitude']);energy=amp**2
            # Both forms are exact algebraically; record only rounding ambiguities at a boundary.
            amplitude_ok=actual_error<=r['required_maximum'];energy_ok=r['lower_energy']<=energy<=r['upper_energy'];edge=min(abs(energy-r['lower_energy']),abs(energy-r['upper_energy']))
            c.require(amplitude_ok==energy_ok or edge<=1e-12,'Equivalent original amplitude-error and energy-band conditions')
            checks.append(dict(metric=r['metric'],point=name,amplitude_gate=amplitude_ok,energy_gate=energy_ok,boundary_roundoff_ambiguity=amplitude_ok!=energy_ok))
    c.require(len(checks)==196,'All49 conditions checked against four real metric endpoints')
    H=F@G@F.T;row_norm=np.sqrt(np.diag(H));norms=np.sqrt(np.diag(G));R=G/np.outer(norms,norms);Q=np.linalg.solve(R,np.eye(42));eig=np.linalg.eigvalsh(H/np.outer(row_norm,row_norm));rank=int(np.count_nonzero(eig>plan['rank_relative_tolerance']*eig[-1]));c.require(rank==42 and eig[0]>-1e-9,'49 conditions share42 independent earned gradients')
    # Same mathematical problem for all49 rows, no scale/margin search.
    nearest=np.array([max(0.,r['lower_change']) if r['lower_change']>0 else min(0.,r['upper_change']) for r in rows]);scale=float(np.max(np.abs(nearest/row_norm)));c.require(scale>0,'Nontrivial partial feasibility problem')
    A=F*norms[None,:]/row_norm[:,None];l=np.array([r['lower_change'] for r in rows])/row_norm/scale;u=np.array([r['upper_change'] for r in rows])/row_norm/scale
    z0=(target_e-anchor_e)/norms/scale;c.require(np.min(A@z0-l)>-1e-10 and np.min(u-A@z0)>-1e-10,'Original GT energy vector is an algebraic feasibility witness for these49 bands')
    def objective(z):budget();return .5*float(z@Q@z),Q@z
    result=minimize(objective,z0,jac=True,method='SLSQP',constraints=[LinearConstraint(A,l,u)],options=dict(ftol=plan['solver_ftol'],maxiter=plan['solver_maxiter']))
    z=result.x;az=A@z;lower=np.abs(az-l)<=plan['active_tolerance'];upper=np.abs(az-u)<=plan['active_tolerance'];c.require(not np.any(lower&upper),'At most one active side per nonzero-width interval')
    S=np.concatenate((-A[lower],A[upper]),axis=0);b=np.r_[-l[lower],u[upper]];face=S@R@S.T;mu0=np.linalg.lstsq(face,-b,rcond=1e-12)[0];z=-R@S.T@mu0
    # NNLS only recovers a nonnegative dual representation of this same active face.
    mu,_=nnls(S.T,-Q@z);az=A@z;primal=max(0.,float((l-az).max()),float((az-u).max()));dual=max(0.,float(-mu.min()));station=float(np.abs(Q@z+S.T@mu).max());complement=float(np.abs(mu*(S@z-b)).max());objective_value=.5*float(z@Q@z);dual_value=float(-b@mu-.5*mu@face@mu);gap=objective_value-dual_value
    certificate=dict(primal=primal,dual=dual,stationarity=station,complementarity=complement,scaled_objective_gap=gap,scaled_primal_objective=objective_value,scaled_dual_objective=dual_value)
    c.require(all(abs(certificate[k])<=plan['KKT_tolerance'] for k in ('primal','dual','stationarity','complementarity','scaled_objective_gap')),'Independent partial-QP primal-dual optimality certificate')
    alpha=(Q@z)*scale/norms;responses=F@G@alpha;norm2=float(alpha@G@alpha);norm=math.sqrt(norm2);radius=old['maximum_correction_norm'];physical_violation=max(0.,max(r['lower_change']-p for r,p in zip(rows,responses)),max(p-r['upper_change'] for r,p in zip(rows,responses)))
    c.require(physical_violation<=plan['physical_tolerance'] and math.isclose(norm2,2*objective_value*scale**2,abs_tol=1e-12,rel_tol=1e-8),'All49 physical responses and parameter-norm equation')
    witness=save('local_activity_feasibility_witness_v1.json',dict(status='PARTIAL49_ACTIVITY_FEASIBLE_WITHIN_EXISTING_BACKWARD_BOUND' if norm<=radius else 'PARTIAL49_MINIMUM_NORM_EXCEEDS_EXISTING_BOUND',
        basis_region_order=keys,small_matrix_coefficients=alpha.tolist(),constraint_metric_order=[r['metric'] for r in rows],constraint_mapping=F.tolist(),physical_response_products=responses.tolist(),
        active_lower=[rows[i]['metric'] for i in np.flatnonzero(lower)],active_upper=[rows[i]['metric'] for i in np.flatnonzero(upper)],scaled_response=z.tolist(),scaled_lower=l.tolist(),scaled_upper=u.tolist(),response_scale=scale,active_signed_normals=S.tolist(),active_signed_bounds=b.tolist(),dual_multipliers=mu.tolist(),certificate=certificate,
        correction_norm=norm,maximum_existing_backward_preserving_norm=radius,within_existing_bound=norm<=radius,all49_max_physical_violation=physical_violation,
        conservative_CFM_total_product_upper=old['original_CFM_product']+old['original_CFM_covector_norm']*norm,conservative_joint_total_product_upper=old['original_joint_product']+old['original_joint_covector_norm']*norm,
        solver_success=bool(result.success),solver_message=str(result.message),solver_iterations=int(result.nit),maximum_parameter_solutions=1,full_parameter_file_created=False,
        full173_feasibility='NOT_CHECKABLE_MISSING124_EXPRESSIONS',finite_quality_certified=False,new_model_evaluations=0,new_updates=0,training_authorized=False))
    coverage=collections.Counter(r['metric'].split('/')[0] for r in system['unrepresented_quality_constraints']);unknown_failed=sum(r['current_failure'] for r in system['unrepresented_quality_constraints']);known_failed=sum(r['current_failure'] for r in rows)
    c.require(known_failed+unknown_failed==sum(r['current_failure'] for r in quality['requirements']),'Every current dual-reference failure accounted for')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_CPU_PARTIAL_CONSTRAINT_COMPILATION_AND_LOCAL_FEASIBILITY_CHECK',compiled_system_binding=compiled,local_feasibility_witness_binding=witness,known_condition_count=49,direct_existing_conditions=42,derived_face_conditions=7,known_gradient_rank=rank,unrepresented_condition_count=124,unrepresented_categories=dict(coverage),unrepresented_count_is_not_required_VJP_count=True,
        current_known_condition_failures=known_failed,current_unrepresented_condition_failures=unknown_failed,full173_incomplete_request_rejected=True,full173_parameter_coverage=False,all196_saved_endpoint_equivalence_checks=True,roundoff_boundary_ambiguities=sum(x['boundary_roundoff_ambiguity'] for x in checks),endpoint_checks=checks,
        partial49_minimum_correction_norm=norm,existing_backward_preserving_norm_bound=radius,partial49_within_existing_bound=norm<=radius,partial49_KKT_certificate=certificate,
        new_small_matrix_parameter_solutions=1,new_full_parameter_files=0,new_parameter_points=0,new_model_evaluations=0,new_GPU_calls=0,new_parameter_VJPs=0,new_updates=0,quality='LOCAL_REGRESSION_STOP',training_authorized=False,paper_files_edited=False,CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak,
        conclusion='Known49 activity-energy conditions are only part of the full173 gate. A partial feasible witness does not authorize materialization, model execution or training; unrepresented criteria remain mandatory and unresolved.')
    print(json.dumps(dict(status=report['status'],binding=save('author_review_v1.json',report),known=49,unknown=124,norm=norm,bound=radius,seconds=report['CPU_seconds'])),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'One bounded CPU feasibility run')
    nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',new_GPU_calls=0));proc=None;errors=[];closed=False;start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E328_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('author_review_v1.json')['status']=='PASS_CPU_PARTIAL_CONSTRAINT_COMPILATION_AND_LOCAL_FEASIBILITY_CHECK','Actual partial-constraint CPU completion')
    except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
            import ctypes
            from ctypes import wintypes
            k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetHandleInformation.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];k.GetHandleInformation.restype=wintypes.BOOL;h=int(proc._handle);flags=wintypes.DWORD();c.require(k.GetHandleInformation(h,ctypes.byref(flags)),'Original owned CPU handle');proc._handle.Close();ctypes.set_last_error(0);closed=not k.GetHandleInformation(h,ctypes.byref(flags)) and ctypes.get_last_error()==6 and bool(proc._handle.closed)
    c.require(closed,'Original CPU process handle physically closed');result=dict(status='PASS_CPU_PARTIAL_FEASIBILITY_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'CPU_PARTIAL_FEASIBILITY_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_closed=closed,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=result['status'],binding=save('actual_outcome_v1.json',result))),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
