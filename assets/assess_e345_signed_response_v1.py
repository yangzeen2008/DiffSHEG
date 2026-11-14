"""One CPU signed-response scenario, with an anchor-consistent secant model."""
from pathlib import Path
import json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/assess_e345_signed_response_v1.py';REVIEW='assets/review_e345_signed_response_v1.py'
NS='logs/e345_signed_response_20261018';OUT=ROOT/NS
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Small CPU metadata only')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh once-only signed-response scenario');prior=read('logs/e344_empirical_margin_20261018/CPU_plan_v1.json');previous=read('logs/e344_empirical_margin_20261018/actual_outcome_v1.json')
    c.require(previous['original_process_closed'] and not previous['errors'],'Previous CPU assessment completed')
    paths={k:r['binding']['path'] for k,r in prior['inputs'].items()}
    paths.update(margin_summary='logs/e344_empirical_margin_20261018/execution_summary_20261018_v1.json',method_decision='logs/e344_empirical_margin_20261018/next_method_decision_v1.json')
    for row in prior['protected']:c.verify(row)
    sources=[SOURCE,REVIEW,'assets/review_e344_empirical_margin_v1.py','assets/saved_response_attribution_e343_v1.py','assets/probe_e250_cold_sampling_cost_v2.py']
    for name in sources:compile((ROOT/name).read_bytes(),name,'exec')
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_ONE_ANCHOR_CONSISTENT_SIGNED_SECANT_QP',inputs={k:c.snapshot(v) for k,v in paths.items()},protected=prior['protected'],sources=[c.snapshot(v) for v in sources],CPU_seconds=90,parent_timeout_seconds=110,CPU_RSS_bytes=1<<30,output_bytes=16<<20,maximum_QP_solves=1,maximum_LP_solves=0,solver_maxiter=1000,solver_ftol=1e-12,KKT_tolerance=1e-8,physical_tolerance=1e-10,
        model='For scalar change i: h_i(delta)=g_i(delta)+r_i*q(delta)^2, q(delta)=<delta_old,delta>/||delta_old||^2. The55 signed r_i are measured from the one saved old real endpoint. This matches h(0)=0, Dh(0)=g and h(delta_old)=the saved endpoint changes; it is not an identified Hessian or validated new-direction response model.',
        fixed_scenario='Restrict q=1, and solve exactly one minimum-norm QP for original55 scalar bands centered at signed r, retaining padding gamma*abs(r) on every finite side. Add only intrinsic nonnegative scalar-energy lower bounds for the two MSE rows. No scalar scan, uncertainty fitting, candidate selection or retry.',innovation_fraction=.5,
        interpretation='gamma=0.5 is a predeclared sensitivity scenario, not a measured error bound. The old endpoint calibrates the model and cannot independently validate it. The new orthogonal correction has no measured finite response. Within-radius/KKT success never substitutes for full actual quality.',
        mandatory_acceptance='All173 strict native caps, all1440 physical floors and existential upper remain mandatory at scientific tolerance0. Only52 metric expressions plus3 auxiliary cells are modeled;119 unavailable expressions,40 observed failures among them and the switched minimum branch remain unresolved.',
        original_actual_failures=57,previous_real_failures=44,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_full_parameter_files=0,new_parameter_points=0,new_updates=0,paper_files_edited=False,training_authorized=False))
    print(json.dumps(dict(status='PASS_PREPARED_CPU_SIGNED_RESPONSE',binding=binding)),flush=True)

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E345_NONCE')==load('run_consumed_v1.json')['nonce'],'Original once-only CPU ownership')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    from scipy.optimize import minimize,LinearConstraint,nnls
    from assets.review_e344_empirical_margin_v1 import reconstruct
    from assets.review_e345_signed_response_v1 import review
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'CPU90sec/1GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','datasets','trainers') for n in sys.modules),'No GPU/model import');c.require(sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<plan['output_bytes'],'Output16MiB cap')
    get=lambda key:read(plan['inputs'][key]['binding']['path']);old=get('solution');G=np.asarray(old['parameter_Gram48']);F=np.asarray(old['constraint_mapping']);lo=np.array([-np.inf if x is None else x for x in old['lower_changes']]);hi=np.array([np.inf if x is None else x for x in old['upper_changes']])
    margins,contract=reconstruct(np,get,G,F,lo,hi);r=np.array([x['native_remainder'] for x in contract['rows']]);contract_binding=save('native_contract_and_signed_residuals_v1.json',contract)
    gamma=plan['innovation_fraction'];physical_lo=lo.copy();added=[]
    for i,row in enumerate(get('contract')['rows']):
        if row['representation']=='native_squared_error':physical_lo[i]=max(physical_lo[i],-row['anchor_scalar']);added.append(i)
    lower=physical_lo-r+gamma*margins;upper=hi-r-gamma*margins
    c.require(np.all(lower<=upper),'Fixed scenario individual bands nonempty')
    d=np.sqrt(np.diag(G));L=np.linalg.cholesky(G/np.outer(d,d));rn=np.sqrt(np.diag(F@G@F.T));s=float(old['response_scale']);A=(F*d[None,:])@L/rn[:,None];l=lower/rn/s;u=upper/rn/s;oldalpha=np.asarray(old['small_matrix_coefficients']);oldv=L.T@(oldalpha*d)/s;oldvnorm=float(np.linalg.norm(oldv));e=oldv/oldvnorm
    def objective(v):budget();return .5*float(v@v),v
    qp=minimize(objective,oldv,jac=True,method='SLSQP',constraints=[LinearConstraint(A,l,u),LinearConstraint(e[None,:],[oldvnorm],[oldvnorm])],options=dict(ftol=plan['solver_ftol'],maxiter=plan['solver_maxiter']))
    av=A@qp.x;al=np.isfinite(l)&(np.abs(av-l)<=1e-7);au=np.isfinite(u)&(np.abs(av-u)<=1e-7);S=np.r_[-A[al],A[au]];b=np.r_[-l[al],u[au]]
    M=np.r_[S,e[None,:]];rhs=np.r_[b,oldvnorm];v=-M.T@np.linalg.lstsq(M@M.T,-rhs,rcond=1e-12)[0]
    # Recover nonnegative inequality duals after projecting out the free equality dual.
    P=np.eye(48)-np.outer(e,e);mu,_=nnls(P@S.T,-P@v,maxiter=10000);nu=-float(e@(v+S.T@mu));alpha=np.linalg.solve(L.T,v)*s/d;response=F@G@alpha
    cert=review(np,get,plan,G,F,lo,hi,r,gamma,lower,upper,alpha,al,au,mu,nu,s,oldvnorm)
    cert_binding=save('independent_signed_QP_and_model_review_v1.json',cert)
    norm=math.sqrt(float(alpha@G@alpha));oldnorm=old['correction_norm'];cos=float(oldalpha@G@alpha)/(oldnorm*norm);angle=math.degrees(math.acos(max(-1.,min(1.,cos))));q=float(oldalpha@G@alpha)/float(oldalpha@G@oldalpha);model_response=response+r*q*q
    rows=[]
    for i,label in enumerate(old['constraint_order']):
        rows.append(dict(label=label,linear_change=float(response[i]),signed_calibration_residual=float(r[i]),model_change=float(model_response[i]),innovation_padding=float(gamma*margins[i]),padded_lower=None if not np.isfinite(lower[i]) else float(lower[i]),padded_upper=None if not np.isfinite(upper[i]) else float(upper[i]),model_lower_slack=None if not np.isfinite(physical_lo[i]) else float(model_response[i]-physical_lo[i]),model_upper_slack=None if not np.isfinite(hi[i]) else float(hi[i]-model_response[i])))
    solution=save('signed_response_CPU_witness_v1.json',dict(status='ANCHOR_CONSISTENT_SIGNED_RESPONSE_SENSITIVITY_ONLY',basis_labels=old['basis_labels'],small_matrix_witness_coefficients=alpha.tolist(),rows=rows,signed_residuals=r.tolist(),gamma=gamma,old_direction_projection=q,witness_norm=norm,original_radius=old['original_radius'],within_original_radius=bool(norm<=old['original_radius']),old_norm=oldnorm,angle_degrees_from_old=angle,orthogonal_displacement_norm=math.sqrt(max(0.,float((alpha-oldalpha)@G@(alpha-oldalpha)))),intrinsic_MSE_nonnegative_rows=added,contract_binding=contract_binding,certificate_binding=cert_binding,finite_quality_certified=False,new_model_outputs=0,new_full_parameter_files=0))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_CPU_SIGNED_RESPONSE_SCENARIO_AND_KKT',solution_binding=solution,contract_binding=contract_binding,certificate_binding=cert_binding,witness_norm=norm,original_radius=old['original_radius'],within_original_radius=bool(norm<=old['original_radius']),old_direction_projection=q,angle_degrees_from_old=angle,innovation_fraction=gamma,QP_success=bool(qp.success),QP_iterations=int(qp.nit),QP_message=str(qp.message),new_QP_solves=1,new_LP_solves=0,original_metric_expressions=52,auxiliary_floor_rows=3,remaining_original_expressions=119,observed_unmodeled_failures=40,current_real_metric_failures=57,previous_real_metric_failures=44,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_full_parameter_files=0,new_parameter_points=0,new_updates=0,finite_quality_certified=False,model_independently_validated=False,training_authorized=False,paper_files_edited=False,quality='LOCAL_REGRESSION_STOP',CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak)
    print(json.dumps(dict(status=report['status'],binding=save('author_review_v1.json',report),norm=norm,within_radius=report['within_original_radius'],angle=angle,seconds=report['CPU_seconds'])),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'One fixed CPU scenario only');nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',scope='One CPU signed secant-response scenario; no GPU, full parameter export or actual point'));proc=None;errors=[];closed=False;start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E345_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('author_review_v1.json')['status']=='PASS_CPU_SIGNED_RESPONSE_SCENARIO_AND_KKT','Actual CPU scenario and independent certificate')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
            import ctypes
            from ctypes import wintypes
            k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetHandleInformation.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];k.GetHandleInformation.restype=wintypes.BOOL;h=int(proc._handle);flags=wintypes.DWORD();c.require(k.GetHandleInformation(h,ctypes.byref(flags)),'Original CPU handle');proc._handle.Close();ctypes.set_last_error(0);closed=not k.GetHandleInformation(h,ctypes.byref(flags)) and ctypes.get_last_error()==6 and bool(proc._handle.closed)
    c.require(closed,'Original owned CPU handle physically closed');o=dict(status='PASS_CPU_SIGNED_RESPONSE_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'CPU_SIGNED_RESPONSE_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_closed=closed,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=o['status'],binding=save('actual_outcome_v1.json',o))),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
