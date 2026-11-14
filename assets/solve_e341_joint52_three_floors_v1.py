# -*- coding: utf-8 -*-
"""One bounded CPU QP: original52 linear conditions plus three physical floors."""
from pathlib import Path
import json, math, os, subprocess, sys, time, uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/solve_e341_joint52_three_floors_v1.py';NS='logs/e341_joint52_three_floors_20261018';OUT=ROOT/NS

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Small CPU metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh one CPU joint52 plus three floors assessment');old=read('logs/e337_joint52_constraints_20261018_r2/CPU_plan_v1.json');latest=read('logs/e340_three_face_floors_parameter_20261018/execution_result_20261018_v1.json')
    c.require(latest['status']=='PASS_THREE_REAL_FACE_FLOOR_PARAMETER_VJPS_AND_FULL_CPU_REVIEW' and latest['original_GPU_and_outer_Jobs_empty_closed'] and latest['original_process_handles_physically_closed'],'Completed actual three maps/CPU review with original resources closed')
    paths={k:old['inputs'][k]['binding']['path'] for k in ('quality','old_proposal','prior_backward_bounds')}
    paths.update(joint52='logs/e337_joint52_constraints_20261018_r2/joint52_minimum_norm_solution_v1.json',joint52_summary='logs/e337_joint52_constraints_20261018_r2/execution_summary_20261018_v1.json',new_manifest=latest['parameter_information_manifest_binding']['path'],new_review=latest['review_binding']['path'],new_summary='logs/e340_three_face_floors_parameter_20261018/execution_result_20261018_v1.json',floors='logs/e338_face_min_preflight_20261018/exact_face_min_floor_obligations_v1.json')
    for key,b in (('new_manifest',latest['parameter_information_manifest_binding']),('new_review',latest['review_binding'])):c.require(c.snapshot(paths[key])['binding']==b,'Exact measured48 information and full49-file CPU certificate')
    manifest=read(paths['new_manifest']);c.require(c.snapshot(paths['floors'])['binding']==manifest['full_floors_binding'],'Exact full original range gate')
    for row in old['protected']:c.verify(row)
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_ONE_CPU_JOINT52_PLUS_THREE_FLOORS_QP',inputs={k:c.snapshot(v) for k,v in paths.items()},protected=old['protected'],sources=[c.snapshot(x) for x in (SOURCE,'assets/review_e341_joint52_three_floors_v1.py','assets/probe_e250_cold_sampling_cost_v2.py')],CPU_seconds=90,parent_timeout_seconds=110,CPU_RSS_bytes=1<<30,output_bytes=16<<20,solver='One SLSQP Euclidean-norm QP in Cholesky-whitened48 coordinates; same-active-face equality polish and nonnegative dual certificate, independently checked in raw physical units.',solver_maxiter=1000,solver_ftol=1e-12,active_tolerance=1e-7,KKT_tolerance=1e-8,physical_tolerance=1e-10,rank_sensitivity=[1e-8,1e-10,1e-12],maximum_QP_solves=1,scientific_tolerance=0,new_GPU_calls=0,new_parameter_points=0,new_full_parameter_files=0,new_updates=0,scope='Read only measured small matrices, evaluate old52 witness on three physical cells, assess minimum correction norm for unchanged52 plus three floor inequalities, retain original radius/all1440 floors/existential upper. No GPU, new VJP, full parameter displacement, finite model point, training or manuscript edit.'))
    print(json.dumps(dict(status='PASS_PREPARED_ONE_CPU_JOINT52_THREE_FLOORS',binding=binding)),flush=True)

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E341_NONCE')==load('run_consumed_v1.json')['nonce'],'Original owned CPU run')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    from scipy.optimize import minimize,LinearConstraint,nnls
    from assets.review_e341_joint52_three_floors_v1 import review
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'CPU90sec/1GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','datasets','trainers') for n in sys.modules),'No CUDA/model import');c.require(sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<plan['output_bytes'],'Output16MiB cap')
    get=lambda key:read(plan['inputs'][key]['binding']['path']);prior=get('joint52');manifest=get('new_manifest');a=get('new_review');floors=get('floors');cells=manifest['additional_cells'];G=np.asarray(manifest['parameter_Gram48']);knownG=np.asarray(prior['parameter_Gram45'])
    c.require(manifest['anchor_hash']==a['anchor_hash'] and manifest['B1_hash']==a['B1_hash'] and manifest['basis_labels'][:45]==prior['basis_labels'] and np.array_equal(G[:45,:45],knownG),'Exact measured48 basis extends unchanged joint52 parameter basis')
    c.require(manifest['named_layout']==a['named_layout'] and a['all49_full_input_SHAs_verified'] and a['passed_checks']==9 and np.array_equal(G,np.asarray(a['geometry']['parameter_Gram48'])),'Actual full-coordinate information; no large files reread')
    c.require(len(cells)==3 and cells==floors['currently_violating_cells'] and len(floors['all_lower_floor_records'])==1440,'Three fixed current violations and all1440 original floor records')
    norms=np.sqrt(np.diag(G));R=G/np.outer(norms,norms);eig=np.linalg.eigvalsh(R);ranks={str(t):int(np.count_nonzero(eig>t*eig[-1])) for t in plan['rank_sensitivity']};c.require(all(v==48 for v in ranks.values()),'Measured48 normalized parameter basis independent')
    F=np.zeros((55,48));F[:52,:45]=prior['constraint_mapping'];F[52:,45:]=np.eye(3);lo=np.r_[[float('-inf') if x is None else x for x in prior['lower_changes']],[floors['required_raw_floor']-r['anchor_value'] for r in cells]];hi=np.r_[[float('inf') if x is None else x for x in prior['upper_changes']],[float('inf')]*3]
    labels=prior['metric_order']+manifest['basis_labels'][45:];oldalpha=np.r_[prior['small_matrix_coefficients'],np.zeros(3)];old_response=F@G@oldalpha;old_predictions=[r['anchor_value']+float(old_response[52+i]) for i,r in enumerate(cells)]
    # An algebraic feasible seed uses only the measured new components orthogonal
    # to all old45 vectors. This is not an additional optimization or model point.
    normalized_cross=G[:45,45:]/np.outer(norms[:45],norms[45:]);projection=np.linalg.solve(R[:45,:45],normalized_cross);V=np.vstack([-projection*norms[45:][None,:]/norms[:45,None],np.eye(3)]);S=V.T@G@V;S=(S+S.T)/2
    c.require(float(np.linalg.eigvalsh(S)[0])>0,'Positive joint three-direction residual Gram');addition=V@np.linalg.solve(S,lo[-3:]-old_response[-3:]);seed=oldalpha+addition;seed_response=F@G@seed;seed_violation=max(0.,float(np.max(lo-seed_response)),float(np.max(seed_response-hi)));seed_norm=math.sqrt(float(seed@G@seed));c.require(seed_violation<=plan['physical_tolerance'],'One algebraic seed satisfies all unchanged52 and three floors')
    rownorm=np.sqrt(np.diag(F@G@F.T));nearest=np.where(lo>0,lo,np.where(hi<0,hi,0.));scale=float(np.max(np.abs(nearest/rownorm)));L=np.linalg.cholesky(R);A=(F*norms[None,:])@L/rownorm[:,None];l=lo/rownorm/scale;u=hi/rownorm/scale;v0=L.T@(seed*norms)/scale
    c.require(np.allclose(A@v0,seed_response/rownorm/scale,atol=1e-10,rtol=1e-9),'Whitened/raw physical seed response identity')
    def objective(v):budget();return .5*float(v@v),v
    result=minimize(objective,v0,jac=True,method='SLSQP',constraints=[LinearConstraint(A,l,u)],options=dict(ftol=plan['solver_ftol'],maxiter=plan['solver_maxiter']))
    scaled=A@result.x;lower=np.abs(scaled-l)<=plan['active_tolerance'];upper=np.abs(scaled-u)<=plan['active_tolerance'];c.require(not np.any(lower&upper),'One active side per interval')
    active=np.r_[-A[lower],A[upper]];b=np.r_[-l[lower],u[upper]];face=active@active.T;mu0=np.linalg.lstsq(face,-b,rcond=1e-12)[0];v=-active.T@mu0;mu,_=nnls(active.T,-v);scaled=A@v;obj=.5*float(v@v);dual=float(-b@mu-.5*mu@face@mu)
    certificate=dict(primal=max(0.,float(np.max(l-scaled)),float(np.max(scaled-u))),stationarity=float(np.abs(v+active.T@mu).max()),complementarity=float(np.abs(mu*(active@v-b)).max()),dual_nonnegativity=max(0.,float(-mu.min())),objective_gap=obj-dual,primal_objective=obj,dual_objective=dual)
    c.require(max(abs(certificate[k]) for k in ('primal','stationarity','complementarity','dual_nonnegativity','objective_gap'))<=plan['KKT_tolerance'],'Normalized primal/dual certificate for the single QP')
    alpha=np.linalg.solve(L.T,v)*scale/norms;response=F@G@alpha;norm2=float(alpha@G@alpha);norm=math.sqrt(norm2);violation=max(0.,float(np.max(lo-response)),float(np.max(response-hi)));radius=prior['original_radius']
    c.require(violation<=plan['physical_tolerance'] and math.isclose(norm2,2*obj*scale**2,abs_tol=1e-12,rel_tol=1e-9) and norm<=seed_norm+1e-10,'All55 raw physical bounds and minimum norm/feasible-seed identities')
    independent=review(np,get,G,F,lo,hi,alpha,scale,lower,upper,mu,norm);ind=save('independent_raw_joint52_three_floors_review_v1.json',independent)
    rows=[]
    for i,key in enumerate(labels):rows.append(dict(label=key,kind='original_linear_requirement' if i<52 else 'additional_physical_cell_lower_floor',predicted_change=float(response[i]),lower_change=None if not np.isfinite(lo[i]) else float(lo[i]),upper_change=None if not np.isfinite(hi[i]) else float(hi[i]),lower_slack=None if not np.isfinite(lo[i]) else float(response[i]-lo[i]),upper_slack=None if not np.isfinite(hi[i]) else float(hi[i]-response[i]),active_lower=bool(lower[i]),active_upper=bool(upper[i])))
    new_predictions=[r['anchor_value']+float(response[52+i]) for i,r in enumerate(cells)];upper_witness=[i for i,value in enumerate(new_predictions) if value<=floors['required_minimum_upper']]
    floor_rows=[dict(cell=r,old52_linear_prediction=old_predictions[i],old52_floor_slack=old_predictions[i]-floors['required_raw_floor'],new_linear_prediction=new_predictions[i],new_floor_slack=new_predictions[i]-floors['required_raw_floor'],new_upper_guard_slack=floors['required_minimum_upper']-new_predictions[i]) for i,r in enumerate(cells)]
    floor_review=save('three_floor_linear_response_review_v1.json',dict(status='THREE_MEASURED_CELL_LINEAR_RESPONSES_ONLY',cells=floor_rows,original_error_cap=floors['original_error_cap'],required_raw_floor=floors['required_raw_floor'],required_minimum_upper=floors['required_minimum_upper'],measured_cell_upper_witness_indices=upper_witness,not_an_equivalence_between_three_cells_and_full_range_gate=True,other1437_floor_predictions_not_checked=True,all1440_lower_floors_and_existential_upper_retained=True,full_floor_obligations_binding=plan['inputs']['floors']['binding'],native_finite_output_not_evaluated=True))
    solution=save('joint52_three_floors_minimum_norm_solution_v1.json',dict(status='LOCAL55_ROW_MINIMUM_WITHIN_ORIGINAL_RADIUS' if norm<=radius else 'LOCAL55_ROW_MINIMUM_EXCEEDS_ORIGINAL_RADIUS',basis_labels=manifest['basis_labels'],parameter_Gram48=G.tolist(),constraint_order=labels,constraint_mapping=F.tolist(),lower_changes=[None if not np.isfinite(x) else float(x) for x in lo],upper_changes=[None if not np.isfinite(x) else float(x) for x in hi],small_matrix_coefficients=alpha.tolist(),physical_responses=response.tolist(),response_scale=scale,active_lower=[labels[i] for i in np.flatnonzero(lower)],active_upper=[labels[i] for i in np.flatnonzero(upper)],dual_multipliers=mu.tolist(),normalized_certificate=certificate,correction_norm=norm,original_radius=radius,within_original_radius=bool(norm<=radius),all55_rows=rows,original_metric_rows=52,additional_physical_floor_rows=3,available_original_local_parameter_expressions=54,remaining_original_parameter_expressions=119,all173_original_quality_gates_retained=True,new_QP_solves=1,new_full_parameter_files=0,new_parameter_points=0,finite_quality_certified=False))
    oldbounds=get('prior_backward_bounds')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_CPU_JOINT52_THREE_FLOORS_MINIMUM_NORM_AND_CERTIFICATE',solution_binding=solution,independent_review_binding=ind,floor_review_binding=floor_review,minimum_correction_norm=norm,original_radius=radius,within_original_radius=bool(norm<=radius),old52_correction_norm=prior['correction_norm'],old52_floor_predictions=old_predictions,old52_floor_violations=[max(0.,floors['required_raw_floor']-x) for x in old_predictions],new_floor_predictions=new_predictions,measured_linear_upper_witness_indices=upper_witness,max_physical_linear_violation=violation,algebraic_seed_norm=seed_norm,algebraic_seed_max_violation=seed_violation,parameter_rank_sensitivity=ranks,normalized_certificate=certificate,solver_success=bool(result.success),solver_iterations=int(result.nit),solver_message=str(result.message),conservative_CFM_product_upper=oldbounds['original_CFM_product']+oldbounds['original_CFM_covector_norm']*norm,conservative_joint_product_upper=oldbounds['original_joint_product']+oldbounds['original_joint_covector_norm']*norm,original_metric_rows=52,additional_physical_floor_rows=3,all1440_lower_floors_and_existential_upper_retained=True,other1437_floor_predictions_not_checked=True,remaining_original_parameter_expressions=119,full173_parameter_coverage=False,new_QP_solves=1,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_full_parameter_files=0,new_parameter_points=0,new_updates=0,paper_files_edited=False,finite_quality_certified=False,quality='LOCAL_REGRESSION_STOP',training_authorized=False,CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak)
    print(json.dumps(dict(status=report['status'],binding=save('author_review_v1.json',report),norm=norm,radius=radius,within_radius=bool(norm<=radius),seconds=report['CPU_seconds'])),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'One bounded CPU joint assessment')
    nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',scope='CPU assessment of joint52 plus three floors; no GPU or model point',new_GPU_calls=0));proc=None;errors=[];closed=False;start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E341_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('author_review_v1.json')['status']=='PASS_CPU_JOINT52_THREE_FLOORS_MINIMUM_NORM_AND_CERTIFICATE','Actual bounded single CPU assessment and independent certificate')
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
    c.require(closed,'Original CPU process handle physically closed');result=dict(status='PASS_CPU_JOINT52_THREE_FLOORS_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'CPU_JOINT52_THREE_FLOORS_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_closed=closed,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=result['status'],binding=save('actual_outcome_v1.json',result))),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
