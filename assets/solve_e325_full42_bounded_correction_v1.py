"""One CPU minimum-norm correction of the original42 activity intervals.

No model imports, parameter updates, GPU inference, or finite quality claim.
The saved vector is a displacement from theta0, not an updated checkpoint.
"""
from pathlib import Path
import hashlib,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/solve_e325_full42_bounded_correction_v1.py'
NS='logs/e325_full42_bounded_correction_20261018';OUT=ROOT/NS;N=156042224
PRE='logs/e324_full_parameter_geometry_20261018_r2'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<4<<20,'Small diagnostic metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh one-case correction namespace')
    prior=read(PRE+'/CPU_plan_v1.json');review=read(PRE+'/author_review_v1.json');outcome=read(PRE+'/actual_outcome_v1.json')
    c.require(outcome['status']=='PASS_CPU_GEOMETRY_AND_ORIGINAL_PROCESS_CLOSED' and review['all44_full_file_SHAs_verified'],'Actual full42 predecessor passed')
    paths=dict(checkpoint=PRE+'/verified_stream_checkpoint_v1.json',review=PRE+'/author_review_v1.json',outcome=PRE+'/actual_outcome_v1.json',
        intervals=prior['inputs']['intervals']['binding']['path'],bounds=prior['inputs']['bounds']['binding']['path'],design=prior['inputs']['design']['binding']['path'],
        manifest=prior['inputs']['manifest']['binding']['path'],old=prior['inputs']['old_Gram']['binding']['path'],anchor_review='logs/e305_restoration_physical_20261015/author_review_v1.json')
    for k in ('intervals','bounds','design','manifest','old_Gram'):c.verify(prior['inputs'][k])
    old=read(paths['old']);anchor=read(paths['anchor_review']);manifest=read(paths['manifest'])
    c.require(anchor['temporary_anchor_hash']==review['anchor_hash']==manifest['anchor_hash'],'Original theta1 anchor retained')
    big=[dict(role=x['role'],binding=x['binding'],identity=x['identity']) for x in prior['big_files'][:42]]
    for role,b in zip(('original_CFM','original_auxiliary','theta0_to_theta1'),old['input_bindings'][6:9]):
        st=c.plain(ROOT/b['path']);c.require(st.st_size==b['bytes']==8*N,'Original complete covectors/displacement');big.append(dict(role=role,binding=b,identity=c.identity(st)))
    for x in big:c.require(c.identity(c.plain(ROOT/x['binding']['path']))==x['identity'],'All original full files stable')
    protected=prior['protected']
    for row in protected:c.verify(row)
    OUT.mkdir();b=save('CPU_plan_v1.json',dict(status='FROZEN_ONE_FULL42_MINIMUM_NORM_CORRECTION',inputs={k:c.snapshot(v) for k,v in paths.items()},protected=protected,
        sources=[c.snapshot(x) for x in (SOURCE,'assets/individual_region_basis_e313_v1.py','assets/individual_activity_intervals_e310_v1.py','assets/probe_e250_cold_sampling_cost_v2.py')],big_files=big,
        objective='min_delta 0.5||delta||^2 subject to lower_rhs_i <= a_i.dot(delta) <= upper_rhs_i, all42 original intervals at theta1; no interval widening or margin search',
        step_bound='R=min(||v||,0.5*(-gCFM.dot(v))/||gCFM||,0.5*(-gjoint.dot(v))/||gjoint||); only materialize if ||delta||<=R. This preserves at least half the original theta0 backward descent by Cauchy; it is not a nonlinear trust-radius certificate.',
        solver='One scaled box QP in normalized row responses; L-BFGS-B followed by one exact free-variable active-face solve, independent primal/dual KKT certificate',
        solver_max_iterations=2000,solver_ftol=1e-15,solver_gtol=1e-11,active_face_tolerance=1e-7,KKT_tolerance=1e-8,scalar_abs=1e-10,scalar_rel=1e-7,
        joint_coefficient=.125,preserve_backward_fraction=.5,CPU_seconds=540,parent_timeout_seconds=560,CPU_RSS_bytes=2<<30,output_bytes=2<<30,BLAS_threads=4,chunk_coordinates=262144,
        maximum_parameter_solutions=1,maximum_materialized_displacements=1,parameter_coordinates=N,new_GPU_calls=0,new_parameter_VJPs=0,new_updates=0,
        paper_files_edited=False,quality='NOT_EVALUATED',finite_gate='Original42 activity checks and all173 quality metrics against the original references still required; no new model execution authorized here',training_authorized=False))
    print(json.dumps(dict(status='PASS_PREPARED_ONE_CPU_FULL42_CORRECTION',binding=b)),flush=True)

def solve(np,plan,G,rows,old,budget):
    from scipy.optimize import minimize
    norms=np.sqrt(np.diag(G));R=G/np.outer(norms,norms);Q=np.linalg.solve(R,np.eye(42))
    c.require(np.linalg.eigvalsh(R)[0]>1e-10,'Positive definite full42 operator')
    lo=np.array([r['lower_rhs'] for r in rows])/norms;hi=np.array([r['upper_rhs'] for r in rows])/norms
    scale=float(np.max(np.abs(np.clip(np.zeros(42),lo,hi))));c.require(scale>0 and np.all(lo<hi),'Nontrivial original interval QP')
    l=lo/scale;u=hi/scale;z0=np.clip(np.zeros(42),l,u)
    def objective(z):budget();return .5*float(z@Q@z),Q@z
    result=minimize(objective,z0,jac=True,bounds=list(zip(l,u)),method='L-BFGS-B',options=dict(maxiter=plan['solver_max_iterations'],ftol=plan['solver_ftol'],gtol=plan['solver_gtol'],maxls=50))
    z=result.x.copy();lower=np.abs(z-l)<=plan['active_face_tolerance'];upper=np.abs(z-u)<=plan['active_face_tolerance'];active=lower|upper;free=~active
    c.require(not np.any(lower&upper),'Unique active side')
    z[lower]=l[lower];z[upper]=u[upper]
    if np.any(free):z[free]=np.linalg.solve(Q[np.ix_(free,free)],-Q[np.ix_(free,active)]@z[active])
    q=Q@z;mu_l=np.where(lower,q,0.);mu_u=np.where(upper,-q,0.)
    station=q-mu_l+mu_u
    primal=max(0.,float(np.max(l-z)),float(np.max(z-u)));dual=max(0.,float(-mu_l.min()),float(-mu_u.min()));stationary=float(np.abs(station).max())
    complement=float(max(np.abs(mu_l*(z-l)).max(),np.abs(mu_u*(u-z)).max()))
    primal_value=.5*float(z@Q@z);dual_value=float(mu_l@l-mu_u@u-.5*(mu_l-mu_u)@R@(mu_l-mu_u));gap=primal_value-dual_value
    c.require(all(abs(v)<=plan['KKT_tolerance'] for v in (primal,dual,stationary,complement,gap)),'Independent primal,dual,stationarity,complementarity and objective-gap certificate')
    # Both factorizations must predict the same displacement coefficients.
    response=z*scale;alpha=q*scale/norms;alpha2=np.linalg.solve(np.linalg.cholesky(R).T,np.linalg.solve(np.linalg.cholesky(R),response))/norms
    c.require(np.allclose(alpha,alpha2,atol=1e-12,rtol=1e-8),'Independent Cholesky displacement coefficients')
    response2=G@alpha;norm2=float(alpha@G@alpha)
    c.require(np.allclose(response2,response*norms,atol=1e-12,rtol=1e-8) and math.isclose(norm2,2*primal_value*scale**2,abs_tol=1e-14,rel_tol=1e-8),'Raw Gram responses and parameter norm')
    gram=np.asarray(old['full_Gram_matrix']);joint=np.zeros(9);joint[6]=1.;joint[7]=plan['joint_coefficient']
    vnorm=math.sqrt(float(gram[8,8]));cfm_norm=math.sqrt(float(gram[6,6]));joint_norm=math.sqrt(float(joint@gram@joint));cfm_v=float(gram[6,8]);joint_v=float(joint@gram[:,8])
    c.require(cfm_v<0 and joint_v<0,'Original backward descent before correction')
    radius=min(vnorm,-plan['preserve_backward_fraction']*cfm_v/cfm_norm,-plan['preserve_backward_fraction']*joint_v/joint_norm)
    norm=math.sqrt(norm2);permitted=norm<=radius
    return dict(status='PASS_MINIMUM_NORM_ORIGINAL42_LOCAL_QP',region_order=[r['key'] for r in rows],coefficients=alpha.tolist(),response_products=response2.tolist(),
        normalized_response_scale=scale,scaled_response=z.tolist(),lower_dual=mu_l.tolist(),upper_dual=mu_u.tolist(),active_lower=[rows[i]['key'] for i in np.flatnonzero(lower)],active_upper=[rows[i]['key'] for i in np.flatnonzero(upper)],
        KKT=dict(primal=primal,dual=dual,stationarity=stationary,complementarity=complement,scaled_objective_gap=gap,scaled_primal_objective=primal_value,scaled_dual_objective=dual_value),
        solver=dict(success=bool(result.success),message=str(result.message),iterations=int(result.nit),one_active_face_polish=True),
        correction_squared_norm=norm2,correction_norm=norm,original_displacement_norm=vnorm,old_six_merit_correction_norm=math.sqrt(old['KKT_solution']['correction_squared_norm']),
        maximum_correction_norm=radius,within_backward_preserving_bound=permitted,
        original_CFM_product=cfm_v,original_joint_product=joint_v,original_CFM_covector_norm=cfm_norm,original_joint_covector_norm=joint_norm,
        conservative_CFM_upper_product=cfm_v+cfm_norm*norm,conservative_joint_upper_product=joint_v+joint_norm*norm,
        backward_covectors_at='Original theta0; this is not a new theta1 loss-gradient measurement',quality='NOT_EVALUATED',finite_step_feasibility_certified=False,original_173_quality_metrics_certified=False)

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E325_RUN_NONCE')==load('run_consumed_v1.json')['nonce'],'Original CPU worker only')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]=str(plan['BLAS_threads'])
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    from assets.individual_region_basis_e313_v1 import coefficient_matrices
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        c.require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'CPU deadline/RSS/STOP')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<plan['output_bytes'],'Output cap')
        c.require(not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules),'No model or training framework')
    get=lambda k:read(plan['inputs'][k]['binding']['path'])
    checkpoint=get('checkpoint');review=get('review');manifest=get('manifest');spec=get('design')['spec'];rows=get('intervals')['interval_rows'];bounds=get('bounds')['intervals'];old=get('old')
    G=np.asarray(checkpoint['parameter_Gram']);c.require(np.array_equal(G,np.asarray(review['geometry']['parameter_Gram'])) and checkpoint['all42_canonical_named_hashes_verified'],'Reuse actual SHA-verified small Gram')
    c.require([r['key'] for r in rows]==review['region_order']==spec['region_order'] and manifest['basis_order']==spec['basis_order'],'Fixed42 canonical order')
    for r in rows:
        b=bounds[r['key']];c.require(abs(b['lower_energy']-r['energy']-r['lower_rhs'])<1e-14 and abs(b['upper_energy']-r['energy']-r['upper_rhs'])<1e-14,'Original42 physical bounds')
    solution=solve(np,plan,G,rows,old,budget);solution_binding=save('coefficient_solution_v1.json',solution)
    print(json.dumps(dict(stage='ONE_QP_CERTIFIED',norm=solution['correction_norm'],bound=solution['maximum_correction_norm'],materialize=solution['within_backward_preserving_bound'])),flush=True)
    if not solution['within_backward_preserving_bound']:
        save('author_review_v1.json',dict(status='STOP_CORRECTION_EXCEEDS_BACKWARD_BOUND',solution_binding=solution_binding,candidate_created=False,new_parameter_solutions=1,new_parameter_points=0,new_updates=0,new_GPU_calls=0));return
    B,C=coefficient_matrices(spec,np);alpha=np.asarray(solution['coefficients']);raw_coefficient=C.T@alpha;raw_products=np.zeros(42);comp=np.zeros(42);sums=[];files=[];selected=plan['big_files'][:42]+[plan['big_files'][44]];digests=[hashlib.sha256() for _ in selected];written=hashlib.sha256();count=0
    candidate=OUT/'full42_corrected_displacement.bin'
    try:
        for item in selected:
            c.require(c.identity(c.plain(ROOT/item['binding']['path']))==item['identity'],'Stable original basis path');files.append((ROOT/item['binding']['path']).open('rb',buffering=0))
        with candidate.open('xb') as output:
            for offset in range(0,N,plan['chunk_coordinates']):
                budget();n=min(plan['chunk_coordinates'],N-offset);x=np.empty((43,n),dtype=np.float64)
                for i,f in enumerate(files):
                    buf=memoryview(x[i]).cast('B');c.require(f.readinto(buf)==len(buf),'Every complete native basis chunk');digests[i].update(buf)
                c.require(np.isfinite(x).all(),'Finite basis and original anchor displacement')
                delta=raw_coefficient@x[:42];total=x[42]+delta;buf=memoryview(total).cast('B');c.require(output.write(buf)==len(buf),'Complete candidate write');written.update(buf)
                add=x[:42]@delta-comp;t=raw_products+add;comp=(t-raw_products)-add;raw_products=t;sums.append(float(delta@delta));count+=n
                if count==n or count%(plan['chunk_coordinates']*100)==0:print(json.dumps(dict(stage='MATERIALIZE',coordinates=count,total=N,seconds=time.monotonic()-start)),flush=True)
            output.flush();os.fsync(output.fileno())
        c.require(count==N and all(f.read(1)==b'' for f in files),'All43 source inputs exact EOF')
        for f,item,h in zip(files,selected,digests):c.require(c.identity(os.fstat(f.fileno()))==item['identity'] and h.hexdigest()==item['binding']['sha256'],'Full43 source SHAs and original handles')
    finally:
        for f in files:f.close()
    actual_products=C@raw_products;actual_norm2=math.fsum(sums)
    c.require(np.allclose(actual_products,solution['response_products'],atol=plan['scalar_abs'],rtol=plan['scalar_rel']) and math.isclose(actual_norm2,solution['correction_squared_norm'],abs_tol=1e-12,rel_tol=1e-7),'Streamed full-coordinate42 responses and correction norm reproduce small QP')
    # Read the saved bytes back, independently measuring both old backward products.
    selected2=[dict(binding=dict(path=NS+'/'+candidate.name,bytes=8*N,sha256=written.hexdigest()),identity=c.identity(c.plain(candidate)))]+plan['big_files'][42:45]
    files=[];digests=[hashlib.sha256() for _ in selected2];terms=[]
    try:
        for item in selected2:files.append((ROOT/item['binding']['path']).open('rb',buffering=0))
        for offset in range(0,N,plan['chunk_coordinates']):
            budget();n=min(plan['chunk_coordinates'],N-offset);x=np.empty((4,n),dtype=np.float64)
            for i,f in enumerate(files):
                buf=memoryview(x[i]).cast('B');c.require(f.readinto(buf)==len(buf),'Complete saved-vector readback');digests[i].update(buf)
            c.require(np.isfinite(x).all(),'Finite saved-vector readback');delta=x[0]-x[3]
            terms.append([float(x[0]@x[1]),float(x[0]@x[2]),float(x[0]@x[0]),float(delta@delta),float(x[3]@x[1]),float(x[3]@x[2]),float(x[3]@x[3])])
        c.require(all(f.read(1)==b'' for f in files),'Saved-vector and covector exact EOF')
        for item,f,h in zip(selected2,files,digests):c.require(c.identity(os.fstat(f.fileno()))==item['identity'] and h.hexdigest()==item['binding']['sha256'],'Saved candidate SHA matches every expected written byte and original covector SHAs')
    finally:
        for f in files:f.close()
    measured=[math.fsum(t[i] for t in terms) for i in range(7)];cfm=measured[0];joint=cfm+plan['joint_coefficient']*measured[1]
    c.require(math.isclose(measured[3],actual_norm2,abs_tol=1e-12,rel_tol=1e-7),'Saved correction independently measured from total minus original v')
    gram=np.asarray(old['full_Gram_matrix'])
    for actual,expected in zip(measured[4:7],(gram[6,8],gram[7,8],gram[8,8])):c.require(math.isclose(actual,float(expected),abs_tol=1e-9,rel_tol=1e-8),'Original v and backward covectors independently reproduced')
    c.require(cfm<=solution['original_CFM_product']*.5 and joint<=solution['original_joint_product']*.5,'Actual saved total retains half original backward progress')
    physical_primal=max(0.,max(r['lower_rhs']-float(p) for r,p in zip(rows,actual_products)),max(float(p)-r['upper_rhs'] for r,p in zip(rows,actual_products)))
    c.require(physical_primal<=plan['scalar_abs'],'Original42 linearized interval checks')
    for item in plan['big_files']:c.require(c.identity(c.plain(ROOT/item['binding']['path']))==item['identity'],'All original full input paths unchanged')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    result=dict(status='PASS_ONE_FULL42_BOUNDED_CPU_CANDIDATE_ONLY',solution_binding=solution_binding,candidate_binding=selected2[0]['binding'],candidate_created=True,
        anchor_hash=manifest['anchor_hash'],B1_hash=manifest['B1_hash'],candidate_semantics='theta0 + saved_total; saved_total=v+delta, theta1=theta0+v',
        native_raw_basis_coefficients=raw_coefficient.tolist(),full_coordinates=N,fully_SHA_verified_original_inputs=45,saved_bytes_readback_SHA_verified=True,
        all42_streamed_products=actual_products.tolist(),all42_linearized_physical_bound_max_violation=physical_primal,
        saved_CFM_backward_product=cfm,saved_joint_backward_product=joint,saved_total_squared_norm=measured[2],saved_correction_squared_norm=measured[3],
        minimum_norm_certificate=solution['KKT'],CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak,new_parameter_solutions=1,new_materialized_displacements=1,
        new_parameter_points=0,new_GPU_calls=0,new_parameter_VJPs=0,new_updates=0,quality='NOT_EVALUATED',original_173_quality_metrics_certified=False,finite_step_feasibility_certified=False,training_authorized=False,paper_files_edited=False)
    print(json.dumps(dict(status=result['status'],binding=save('author_review_v1.json',result),seconds=result['CPU_seconds'])),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'One CPU candidate, no automatic retry')
    for row in plan['sources']+plan['protected']:c.verify(row)
    nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',automatic_retries=0))
    proc=None;errors=[];closed=False;start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E325_RUN_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
            save('owned_process_v1.json',dict(pid=proc.pid,parent_pid=os.getpid(),original_Popen_owned=True));print(json.dumps(dict(stage='CPU_WORKER_STARTED',pid=proc.pid)),flush=True);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0,'Actual CPU worker exit0');review=load('author_review_v1.json');c.require(review['status'] in ('PASS_ONE_FULL42_BOUNDED_CPU_CANDIDATE_ONLY','STOP_CORRECTION_EXCEEDS_BACKWARD_BOUND'),'Actual bounded result')
    except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
            import ctypes
            from ctypes import wintypes
            k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetHandleInformation.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];k.GetHandleInformation.restype=wintypes.BOOL
            original=int(proc._handle);flags=wintypes.DWORD();c.require(k.GetHandleInformation(original,ctypes.byref(flags)),'Original handle before close');proc._handle.Close();ctypes.set_last_error(0)
            closed=not k.GetHandleInformation(original,ctypes.byref(flags)) and ctypes.get_last_error()==6 and bool(proc._handle.closed)
    c.require(closed,'Original CPU process handle closed')
    result=dict(status='PASS_CPU_CASE_AND_ORIGINAL_PROCESS_CLOSED' if not errors else 'CPU_CASE_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_handle_closed=closed,automatic_retries=0,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=result['status'],binding=save('actual_outcome_v1.json',result))),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
