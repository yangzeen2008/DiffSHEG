# -*- coding: utf-8 -*-
"""One bounded CPU minimum-norm QP for52 earned original conditions."""
from pathlib import Path
import json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/solve_e337_joint52_constraints_r2_v1.py';NS='logs/e337_joint52_constraints_20261018_r2';OUT=ROOT/NS

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Small CPU records only')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh single52-condition CPU QP');previous=read('logs/e334_joint51_constraints_20261018/CPU_plan_v1.json');latest=read('logs/e336_left_arm_seam_pose_parameter_20261018/execution_summary_20261018_v1.json')
    c.require(latest['status']=='PASS_ONE_REAL_LEFT_ARM_SEAM_POSE_PARAMETER_VJP_AND_CPU_REVIEW' and latest['original_GPU_job_closed'] and latest['original_process_handles_closed'],'Real pose gradient verified and owned GPU processes closed')
    paths={k:previous['inputs'][k]['binding']['path'] for k in ('quality','old_proposal','anchor_metrics')};paths.update(previous_attempt_outcome='logs/e337_joint52_constraints_20261018/actual_outcome_v1.json',previous_attempt_plan='logs/e337_joint52_constraints_20261018/CPU_plan_v1.json',prior_certificate='logs/e334_joint51_constraints_20261018/joint51_minimum_norm_certificate_v1.json',prior_summary='logs/e334_joint51_constraints_20261018/execution_summary_20261018_v1.json',new_review=latest['review_binding']['path'],new_manifest=latest['parameter_information_manifest_binding']['path'],new_summary='logs/e336_left_arm_seam_pose_parameter_20261018/execution_summary_20261018_v1.json',new_worker='logs/e336_left_arm_seam_pose_parameter_20261018/worker_result_v1.json',pose_proposal='logs/e335_left_arm_seam_pose_preflight_20261018/prospective_single_parameter_case_v1.json',prior_backward_bounds='logs/e325_full42_bounded_correction_20261018/coefficient_solution_v1.json')
    for key,b in (('new_review',latest['review_binding']),('new_manifest',latest['parameter_information_manifest_binding'])):c.require(c.snapshot(paths[key])['binding']==b,'Exact completed real45-row information')
    for row in previous['protected']:c.verify(row)
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_ONE_CPU_JOINT52_MINIMUM_NORM_QP',inputs={k:c.snapshot(v) for k,v in paths.items()},protected=previous['protected'],sources=[c.snapshot(x) for x in (SOURCE,'assets/review_e337_joint52_r2_v1.py','assets/probe_e250_cold_sampling_cost_v2.py')],CPU_seconds=90,parent_timeout_seconds=110,CPU_RSS_bytes=1<<30,solver='Exactly one SLSQP Euclidean-norm QP in Cholesky-whitened45 coordinates, followed by same-face equality polish and nonnegative dual representation',solver_maxiter=1000,solver_ftol=1e-12,active_tolerance=1e-7,KKT_tolerance=1e-8,physical_tolerance=1e-10,rank_sensitivity=[1e-8,1e-10,1e-12],maximum_QP_solves=1,total_QP_solves_including_serialization_failure=2,previous_attempt_repair='Only cast numpy.bool_ to bool for JSON output; identical optimization problem, tolerances and original radius.',scientific_tolerance=0,new_GPU_calls=0,new_parameter_points=0,new_full_parameter_files=0,new_updates=0,
        scope='Use the actual45-gradient Gram to solve52 original linearized conditions at minimum parameter correction norm; preserve the original Cauchy radius, independently certify primal/dual optimum. An orthogonal algebraic feasible seed is only an initialization. No complete parameter vector, model point, GPU, training or manuscript edits.'))
    print(json.dumps(dict(status='PASS_PREPARED_SINGLE_JOINT52_CPU_QP',binding=binding)),flush=True)

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E337_NONCE')==load('run_consumed_v1.json')['nonce'],'Original owned CPU run')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    from scipy.optimize import minimize,LinearConstraint,nnls
    from assets.review_e337_joint52_r2_v1 import review
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'CPU90sec/1GiB/STOP');c.require(not any(n.split('.')[0] in ('torch','models','datasets','trainers') for n in sys.modules),'No model or CUDA imports')
    get=lambda k:read(plan['inputs'][k]['binding']['path']);prior=get('prior_certificate');manifest=get('new_manifest');a=get('new_review');proposal=get('pose_proposal');quality=get('quality');G=np.asarray(manifest['parameter_Gram45'])
    c.require(manifest['anchor_hash']==a['anchor_hash']==proposal['anchor_hash'] and manifest['B1_hash']==a['B1_hash']==proposal['B1_hash'] and manifest['basis_labels']==prior['basis_labels']+[proposal['metric']],'Same fixed anchor/B1 and actual45 basis order')
    c.require(np.array_equal(G[:44,:44],np.asarray(prior['parameter_Gram44'])) and np.array_equal(G[:44,44],np.asarray(a['old44_parameter_cross_products'])) and G[44,44]==a['parameter_squared_norm'],'Actual complete-coordinate45 Gram')
    norms=np.sqrt(np.diag(G));R=G/np.outer(norms,norms);eig=np.linalg.eigvalsh(R);ranks={str(t):int(np.count_nonzero(eig>t*eig[-1])) for t in plan['rank_sensitivity']};c.require(all(v==45 for v in ranks.values()),'Earned45 normalized parameter gradients independent')
    F=np.zeros((52,45));F[:51,:44]=prior['constraint_mapping'];F[-1,-1]=1.;expression=proposal['constraint'];lo=np.array([float('-inf') if x is None else x for x in prior['lower_changes']]+[float('-inf')]);hi=np.r_[prior['upper_changes'],expression['upper_change']];metric_order=prior['metric_order']+[proposal['metric']];caps={r['metric']:r for r in quality['requirements']}
    for key in metric_order:c.require(caps[key]['scientific_tolerance']==0 and caps[key]['required_maximum']==min(caps[key]['original_B1_value'],caps[key]['original_CFM_value']),'Every original52 dual-reference cap unchanged')
    c.require(math.isclose(get('new_worker')['phase_receipts'][0]['metric_value'],expression['anchor_value'],abs_tol=1e-10) and expression['upper_change']==caps[proposal['metric']]['required_maximum']-expression['anchor_value'],'Original native pose upper-change requirement')
    # Construct a feasible seed in the new gradient component orthogonal to all
    # old44 gradients. It preserves every old51 linear response, including jerk.
    oldalpha=np.r_[prior['small_matrix_coefficients'],0.];cross=G[:44,44];proj=np.linalg.solve(R[:44,:44],cross/norms[:44]/norms[44]);residual=np.r_[-norms[44]*proj/norms[:44],1.];residual_norm2=float(residual@G@residual);c.require(residual_norm2>0,'Positive measured independent parameter component')
    correction=(hi[-1]-float(G[-1]@oldalpha))/residual_norm2;seed=oldalpha+correction*residual;seed_response=F@G@seed;seed_violation=max(0.,float((lo-seed_response).max()),float((seed_response-hi).max()));c.require(seed_violation<=plan['physical_tolerance'],'Algebraic seed satisfies every52 original linear constraint')
    seed_norm=math.sqrt(float(seed@G@seed));orthogonality_error=float(np.max(np.abs(G[:44]@(seed-oldalpha))))
    rownorm=np.sqrt(np.diag(F@G@F.T));nearest=np.where(lo>0,lo,np.where(hi<0,hi,0.));scale=float(np.max(np.abs(nearest/rownorm)));c.require(scale>0,'Deterministic numerical response scaling')
    L=np.linalg.cholesky(R);A=(F*norms[None,:])@L/rownorm[:,None];l=lo/rownorm/scale;u=hi/rownorm/scale;v0=L.T@(seed*norms)/scale;c.require(np.allclose(A@v0,seed_response/rownorm/scale,atol=1e-10,rtol=1e-9),'Whitened physical response identity')
    def objective(v):budget();return .5*float(v@v),v
    result=minimize(objective,v0,jac=True,method='SLSQP',constraints=[LinearConstraint(A,l,u)],options=dict(ftol=plan['solver_ftol'],maxiter=plan['solver_maxiter']))
    v=result.x;response_scaled=A@v;lower=np.abs(response_scaled-l)<=plan['active_tolerance'];upper=np.abs(response_scaled-u)<=plan['active_tolerance'];c.require(not np.any(lower&upper),'One active side per interval')
    S=np.r_[-A[lower],A[upper]];b=np.r_[-l[lower],u[upper]];face=S@S.T;mu0=np.linalg.lstsq(face,-b,rcond=1e-12)[0];v=-S.T@mu0;mu,_=nnls(S.T,-v);scaled_response=A@v;obj=.5*float(v@v);dual=float(-b@mu-.5*mu@face@mu)
    certificate=dict(primal=max(0.,float((l-scaled_response).max()),float((scaled_response-u).max())),stationarity=float(np.abs(v+S.T@mu).max()),complementarity=float(np.abs(mu*(S@v-b)).max()),dual_nonnegativity=max(0.,float(-mu.min())),objective_gap=obj-dual,primal_objective=obj,dual_objective=dual)
    c.require(max(abs(certificate[k]) for k in ('primal','stationarity','complementarity','dual_nonnegativity','objective_gap'))<=plan['KKT_tolerance'],'Single-QP active-face primal/dual certificate')
    alpha=np.linalg.solve(L.T,v)*scale/norms;response=F@G@alpha;norm2=float(alpha@G@alpha);norm=math.sqrt(norm2);violation=max(0.,float((lo-response).max()),float((response-hi).max()));radius=prior['original_radius'];c.require(violation<=plan['physical_tolerance'] and math.isclose(norm2,2*obj*scale**2,abs_tol=1e-12,rel_tol=1e-9) and norm<=seed_norm+1e-10,'All52 raw physical inequalities, norm identity and feasible-seed upper bound')
    independent=review(np,get,G,F,lo,hi,alpha,scale,lower,upper,mu,norm);independent_binding=save('independent_joint52_review_v1.json',independent)
    known=set(metric_order);pending=[r['metric'] for r in quality['requirements'] if r['metric'] not in known];c.require(len(known)==52 and len(pending)==121,'All173 original criteria retained with explicit missing121')
    details=[]
    for i,key in enumerate(metric_order):details.append(dict(metric=key,predicted_change=float(response[i]),lower_change=None if not np.isfinite(lo[i]) else float(lo[i]),upper_change=float(hi[i]),lower_slack=None if not np.isfinite(lo[i]) else float(response[i]-lo[i]),upper_slack=float(hi[i]-response[i]),active_lower=bool(lower[i]),active_upper=bool(upper[i])))
    witness=save('joint52_minimum_norm_solution_v1.json',dict(status='JOINT52_LOCAL_FEASIBLE_WITHIN_ORIGINAL_RADIUS' if norm<=radius else 'JOINT52_CERTIFIED_MINIMUM_EXCEEDS_ORIGINAL_RADIUS',basis_labels=manifest['basis_labels'],parameter_Gram45=G.tolist(),metric_order=metric_order,constraint_mapping=F.tolist(),lower_changes=[None if not np.isfinite(x) else float(x) for x in lo],upper_changes=hi.tolist(),small_matrix_coefficients=alpha.tolist(),physical_responses=response.tolist(),response_scale=scale,whitened_response=v.tolist(),active_lower=[metric_order[i] for i in np.flatnonzero(lower)],active_upper=[metric_order[i] for i in np.flatnonzero(upper)],dual_multipliers=mu.tolist(),certificate=certificate,correction_norm=norm,original_radius=radius,within_original_radius=norm<=radius,all52_constraints=details,pending_original_metrics=pending,new_QP_solves=1,new_full_parameter_files=0,new_parameter_points=0,finite_quality_certified=False))
    old_bounds=get('prior_backward_bounds');pose=expression['anchor_value']+float(response[-1]);old_pose=expression['anchor_value']+float(G[-1]@oldalpha)
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_CPU_JOINT52_MINIMUM_NORM_SOLVE_AND_CERTIFICATE',solution_binding=witness,independent_review_binding=independent_binding,known_original_conditions=52,pending_original_conditions=121,parameter_rank_sensitivity=ranks,minimum_correction_norm=norm,original_radius=radius,within_original_radius=norm<=radius,previous51_correction_norm=prior['correction_norm'],algebraic_seed_norm=seed_norm,algebraic_seed_max_violation=seed_violation,algebraic_seed_old44_response_error=orthogonality_error,old51_pose_linear_prediction=old_pose,new52_pose_linear_prediction=pose,original_pose_cap=expression['original_required_maximum'],new_pose_constraint_active=bool(upper[-1]),max_physical_linear_violation=violation,normalized_certificate=certificate,solver_success=bool(result.success),solver_iterations=int(result.nit),solver_message=str(result.message),
        conservative_CFM_product_upper=old_bounds['original_CFM_product']+old_bounds['original_CFM_covector_norm']*norm,conservative_joint_product_upper=old_bounds['original_joint_product']+old_bounds['original_joint_covector_norm']*norm,new_QP_solves=1,total_QP_solves_including_failed_attempt=2,execution_attempts=2,previous_attempt_failure='numpy.bool_ JSON serialization after solver and independent certificate checks',new_full_parameter_files=0,new_parameter_points=0,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_updates=0,full173_parameter_coverage=False,finite_quality_certified=False,quality='LOCAL_REGRESSION_STOP',training_authorized=False,paper_files_edited=False,CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak,
        interpretation='One jointly optimal small-matrix correction for52 original linearized conditions; radius admission is evaluated independently. Its complete156M-coordinate displacement and real output do not exist. Missing121 original quality criteria stay mandatory.')
    print(json.dumps(dict(status=report['status'],binding=save('author_review_v1.json',report),norm=norm,radius=radius,pose=pose,seconds=report['CPU_seconds'])),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'One bounded CPU feasibility run')
    nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',new_GPU_calls=0));proc=None;errors=[];closed=False;start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E337_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('author_review_v1.json')['status']=='PASS_CPU_JOINT52_MINIMUM_NORM_SOLVE_AND_CERTIFICATE','Actual52-condition single CPU solve and certificate')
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
    c.require(closed,'Original CPU process handle physically closed');result=dict(status='PASS_CPU_JOINT52_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'CPU_JOINT52_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_closed=closed,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=result['status'],binding=save('actual_outcome_v1.json',result))),flush=True);return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
