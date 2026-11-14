"""Bounded CPU margin ceiling and one alternative-direction witness; no model."""
from pathlib import Path
import json, math, os, subprocess, sys, time, uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/assess_e344_empirical_margin_v1.py'
REVIEW='assets/review_e344_empirical_margin_v1.py'
NS='logs/e344_empirical_margin_20261018';OUT=ROOT/NS

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Small metadata only')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh CPU margin assessment')
    prior=read('logs/e343_saved_fixed_point_attribution_20261018/CPU_plan_v1.json');summary=read('logs/e343_saved_fixed_point_attribution_20261018/execution_summary_20261018_v1.json')
    c.require(summary['all52_dual_reference_bound_contracts_match'] and summary['original_CPU_handle_closed'],'Completed saved endpoint attribution')
    paths={k:prior['inputs'][k]['binding']['path'] for k in ('solution','known48','quality','floors','actual_gate')}
    paths.update(contract=summary['review_bindings']['contract']['path'],floor_residuals=summary['review_bindings']['floors']['path'],partition=summary['review_bindings']['failures']['path'],previous_summary='logs/e343_saved_fixed_point_attribution_20261018/execution_summary_20261018_v1.json',requirements=summary['next_CPU_method_requirements_binding']['path'],measured_review='logs/e340_three_face_floors_parameter_20261018/author_review_v1.json',prior45='logs/e337_joint52_constraints_20261018_r2/joint52_minimum_norm_solution_v1.json')
    for row in prior['protected']:c.verify(row)
    for name in (SOURCE,REVIEW):compile((ROOT/name).read_bytes(),name,'exec')
    OUT.mkdir();b=save('CPU_plan_v1.json',dict(status='FROZEN_EMPIRICAL_ENVELOPE_CEILING_AND_ONE_INTERIOR_WITNESS',inputs={k:c.snapshot(v) for k,v in paths.items()},protected=prior['protected'],sources=[c.snapshot(v) for v in (SOURCE,REVIEW,'assets/saved_response_attribution_e343_v1.py','assets/probe_e250_cold_sampling_cost_v2.py')],CPU_seconds=90,parent_timeout_seconds=110,CPU_RSS_bytes=1<<30,output_bytes=16<<20,maximum_LP_solves=1,maximum_QP_solves=1,solver_maxiter=1000,solver_ftol=1e-12,KKT_tolerance=1e-8,physical_tolerance=1e-10,witness_fraction_of_LP_ceiling=.99,
        envelope_rule='Each of the55 scalar margins is the absolute saved E342 finite-minus-parameter-linear residual, independently recomputed from native saved endpoints. All finite lower/upper sides tighten by tau times that margin. This empirical symmetric envelope is a sensitivity scenario, not a certified remainder bound.',
        fixed_two_stage_rule='One LP maximizes tau in [0,1] in the full measured48 span, relaxing the original radius. Its dual is an upper bound even inside that radius. One minimum-norm QP at 0.99 times that ceiling gives an interior witness. If the witness is inside the original radius, bracket the radius-constrained maximum between that witness tau and the LP dual upper bound. No scan, tuning, rerun or candidate selection.',
        mandatory_acceptance='All original173 native caps at scientific tolerance0, all1440 physical floors and existential upper retained. Only52 original expressions plus3 auxiliary cells are modeled here. The119 unmodeled expressions,40 observed failures among them and switched min branch remain unresolved.',
        scientific_tolerance=0,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_full_parameter_files=0,new_parameter_points=0,new_updates=0,paper_files_edited=False,training_authorized=False))
    print(json.dumps(dict(status='PASS_PREPARED_CPU_EMPIRICAL_MARGIN',binding=b)),flush=True)

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E344_NONCE')==load('run_consumed_v1.json')['nonce'],'Original once-only CPU owner')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    from scipy.optimize import linprog,minimize,LinearConstraint,nnls
    from assets.review_e344_empirical_margin_v1 import reconstruct,review
    peak=0;proc=psutil.Process()
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'CPU90sec/1GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','datasets','trainers') for n in sys.modules),'No model/CUDA import');c.require(sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<plan['output_bytes'],'Output16MiB')
    get=lambda k:read(plan['inputs'][k]['binding']['path']);old=get('solution');G=np.asarray(old['parameter_Gram48']);F=np.asarray(old['constraint_mapping']);lo=np.array([-np.inf if x is None else x for x in old['lower_changes']]);hi=np.array([np.inf if x is None else x for x in old['upper_changes']])
    margins,contract_review=reconstruct(np,get,G,F,lo,hi);save('independent_native_contract_and_empirical_envelope_v1.json',contract_review)
    d=np.sqrt(np.diag(G));R=G/np.outer(d,d);L=np.linalg.cholesky(R);rn=np.sqrt(np.diag(F@G@F.T));s=float(old['response_scale']);A=(F*d[None,:])@L/rn[:,None];l=lo/rn/s;u=hi/rn/s;m=margins/rn/s
    lower=np.isfinite(l);upper=np.isfinite(u)
    B=np.vstack([np.column_stack([-A[lower],m[lower]]),np.column_stack([A[upper],m[upper]]),np.r_[np.zeros(48),1.],np.r_[np.zeros(48),-1.]])
    b=np.r_[-l[lower],u[upper],1.,0.];cost=np.r_[np.zeros(48),-1.]
    budget();lp=linprog(cost,A_ub=B,b_ub=b,bounds=[(None,None)]*49,method='highs',options=dict(maxiter=plan['solver_maxiter'],time_limit=30.,dual_feasibility_tolerance=1e-9,primal_feasibility_tolerance=1e-9));budget()
    c.require(lp.success,'One LP completed with an optimum');lam=-lp.ineqlin.marginals;tau=float(lp.x[-1]);dual_upper=float(b@lam)
    target=plan['witness_fraction_of_LP_ceiling']*tau;tl=l+target*m;tu=u-target*m
    oldv=L.T@(np.asarray(old['small_matrix_coefficients'])*d)/s
    seed=.99*lp.x[:48]+.01*oldv
    c.require(max(0.,float(np.max(tl-A@seed)),float(np.max(A@seed-tu)))<=plan['KKT_tolerance'],'Convex-combination feasible QP seed')
    def objective(v):budget();return .5*float(v@v),v
    qp=minimize(objective,seed,jac=True,method='SLSQP',constraints=[LinearConstraint(A,tl,tu)],options=dict(ftol=plan['solver_ftol'],maxiter=plan['solver_maxiter']))
    av=A@qp.x;al=np.isfinite(tl)&(np.abs(av-tl)<=1e-7);au=np.isfinite(tu)&(np.abs(av-tu)<=1e-7)
    S=np.r_[-A[al],A[au]];q=np.r_[-tl[al],tu[au]]
    # One same-face linear polish, not a second constrained optimization.
    v=-S.T@np.linalg.lstsq(S@S.T,-q,rcond=1e-12)[0];mu,_=nnls(S.T,-v,maxiter=10000)
    alpha=np.linalg.solve(L.T,v)*s/d;response=F@G@alpha;norm=math.sqrt(float(alpha@G@alpha));radius=float(old['original_radius'])
    cert=review(np,get,G,F,lo,hi,margins,A,l,u,m,B,b,cost,lp.x,lam,v,al,au,mu,target,s,alpha)
    certbinding=save('independent_LP_dual_and_QP_KKT_review_v1.json',cert)
    oldalpha=np.asarray(old['small_matrix_coefficients']);oldnorm=float(old['correction_norm']);cos=float(oldalpha@G@alpha)/(oldnorm*norm);angle=math.degrees(math.acos(max(-1.,min(1.,cos))))
    norm_inside=norm<=radius;rows=[];analytical=[]
    for i,key in enumerate(old['constraint_order']):
        if np.isfinite(lo[i]) and np.isfinite(hi[i]) and margins[i]>0:analytical.append(dict(label=key,individual_interval_tau_ceiling=float((hi[i]-lo[i])/(2*margins[i]))))
        rows.append(dict(label=key,original_lower=None if not np.isfinite(lo[i]) else float(lo[i]),original_upper=None if not np.isfinite(hi[i]) else float(hi[i]),empirical_absolute_remainder=float(margins[i]),interior_padding=float(target*margins[i]),linear_response=float(response[i]),lower_slack=None if not np.isfinite(lo[i]) else float(response[i]-lo[i]),upper_slack=None if not np.isfinite(hi[i]) else float(hi[i]-response[i])))
    upper_bound=min(1.,dual_upper);full_impossible=dual_upper<1.-plan['KKT_tolerance'];lower_bound=target if norm_inside else None
    binding=save('margin_ceiling_and_alternative_direction_v1.json',dict(status='EMPIRICAL_ENVELOPE_SENSITIVITY_ONLY',basis_labels=old['basis_labels'],small_matrix_witness_coefficients=alpha.tolist(),witness_linear_responses=response.tolist(),rows=rows,LP_tau_primal=tau,LP_tau_dual_upper=dual_upper,radius_constrained_tau_lower=lower_bound,radius_constrained_tau_upper=upper_bound,witness_tau=target,witness_norm=norm,original_radius=radius,within_original_radius=norm_inside,old_norm=oldnorm,norm_ratio_to_old=norm/oldnorm,angle_degrees_from_old=angle,individual_interval_ceilings=sorted(analytical,key=lambda x:x['individual_interval_tau_ceiling']),full_observed_absolute_envelope_infeasible_even_without_radius=full_impossible,certificate_binding=certbinding,all55_empirical_envelope_rows=True,finite_quality_certified=False,new_full_parameter_files=0,new_parameter_points=0,scope='The55-row surrogate tolerates any signed scalar perturbations within tau times the observed absolute envelope. No assertion that a new network direction stays inside this envelope. Small48 coefficients are a CPU algebraic witness only; no156M-coordinate file or model point.'))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_CPU_EMPIRICAL_MARGIN_CEILING_AND_ALTERNATIVE_WITNESS',solution_binding=binding,certificate_binding=certbinding,LP_tau_primal=tau,LP_tau_dual_upper=dual_upper,radius_constrained_tau_lower=lower_bound,radius_constrained_tau_upper=upper_bound,witness_tau=target,witness_norm=norm,original_radius=radius,within_original_radius=norm_inside,old_norm=oldnorm,angle_degrees_from_old=angle,full_observed_absolute_envelope_infeasible_even_without_radius=full_impossible,LP_iterations=int(lp.nit),QP_success=bool(qp.success),QP_iterations=int(qp.nit),QP_message=str(qp.message),original_metric_rows=52,auxiliary_floor_rows=3,remaining_original_expressions=119,observed_unmodeled_failures=40,switched_min_branch_unresolved=True,all173_original_caps_retained=True,all1440_floors_and_existential_upper_retained=True,original_actual_quality_failures=57,previous_real_E326_quality_failures=44,new_LP_solves=1,new_QP_solves=1,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_full_parameter_files=0,new_parameter_points=0,new_updates=0,paper_files_edited=False,training_authorized=False,finite_quality_certified=False,quality='LOCAL_REGRESSION_STOP',CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak)
    print(json.dumps(dict(status=report['status'],binding=save('author_review_v1.json',report),tau=tau,norm=norm,angle=angle,seconds=report['CPU_seconds'])),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'Once-only fixed CPU two-stage assessment')
    nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',scope='CPU alternative direction with empirical slack; one LP and one QP; no GPU or finite point'));proc=None;errors=[];closed=False;start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E344_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('author_review_v1.json')['status']=='PASS_CPU_EMPIRICAL_MARGIN_CEILING_AND_ALTERNATIVE_WITNESS','Actual fixed CPU assessment completed and certified')
    except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
            import ctypes
            from ctypes import wintypes
            k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetHandleInformation.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];k.GetHandleInformation.restype=wintypes.BOOL;h=int(proc._handle);flags=wintypes.DWORD();c.require(k.GetHandleInformation(h,ctypes.byref(flags)),'Original CPU handle');proc._handle.Close();ctypes.set_last_error(0);closed=not k.GetHandleInformation(h,ctypes.byref(flags)) and ctypes.get_last_error()==6 and bool(proc._handle.closed)
    c.require(closed,'Original owned CPU process handle physically closed');o=dict(status='PASS_CPU_MARGIN_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'CPU_MARGIN_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_closed=closed,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=o['status'],binding=save('actual_outcome_v1.json',o))),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
