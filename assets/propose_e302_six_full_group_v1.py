"""One full-group nearest-point displacement; no optimizer or model execution.

Enumerate mathematical active sets of six double-sided linear constraints.
This is a convex projection solver, never finite-quality/step-size selection.
"""
from pathlib import Path
import itertools,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e301_multigroup_physical_v1 as p
NS='logs/e302_six_full_group_projection_20261014';OUT=ROOT/NS;SOURCE='assets/propose_e302_six_full_group_v1.py'
def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    data=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');p.require(len(data)<4<<20,'Small CPU projection report')
    with (OUT/name).open('xb') as f:f.write(data)
    return p.snapshot(NS+'/'+name)['binding']

def prepare():
    p.require(not OUT.exists(),'Fresh one-projection namespace');old=read('logs/e296_joint_B1_proposal_20261014/proposal_review_v1.json');w=read('logs/e296_original_cfm_B1_20261014/worker_result_v1.json')
    m=read('logs/e296_finite_points_20261014/metrics_native_v1.json')['metrics']['baseline_B1']['full_unit_amplitude'];groups=p.load('protocol_v1.json')['anatomical_groups']
    materials=[next(z for z in old['proposal_bindings'] if z['path'].endswith('/joint_B1_displacement.bin'))]+[z['binding'] for z in w['gradient_maps'] if z['label'] in ('original_CFM','B1_centered_auxiliary')]
    materials+=[p.snapshot(path)['binding'] for path in ('logs/e296_joint_B1_proposal_20261014/proposal_review_v1.json','logs/e296_finite_points_20261014/metrics_native_v1.json',p.NS+'/protocol_v1.json',p.NS+'/CPU_review_plan_r2.json','logs/e302_nested_physical_20261014_r2/protocol_v1.json','logs/e302_nested_physical_20261014_r2/CPU_review_plan_v1.json')]
    intervals=[]
    for group in groups:
        kind='face_temporal_std_coefficients' if group in ('mouth_jaw','other_face') else 'gesture_pairwise_rms_radians'
        A=m['prediction'][kind][group];B=m['target'][kind][group];error=abs(A-B);P=A*A;G=B*B
        lower=P if P<G else max(0.,B-error)**2;upper=P if P>G else (B+error)**2
        intervals.append(dict(group=group,prediction_energy=P,target_energy=G,energy_lower=lower,energy_upper=upper,linear_lower=lower-P,linear_upper=upper-P))
    for b in materials:p.require(p.snapshot(b['path'])['binding']==b,'Frozen original proposal/scalars/source inputs')
    OUT.mkdir();plan=dict(status='FROZEN_SIX_FULL_GROUP_NEAREST_POINT_RULE_BEFORE_NEW_GRADIENT_RESULTS',source_binding=p.snapshot(SOURCE)['binding'],material_bindings=materials,groups=groups,intervals=intervals,parameter_coordinates=156042224,
        source_displacement=materials[0],CFM_gradient=next(z['binding'] for z in w['gradient_maps'] if z['label']=='original_CFM'),centered_gradient=next(z['binding'] for z in w['gradient_maps'] if z['label']=='B1_centered_auxiliary'),
        required_gradient_status='MULTIGROUP_PHYSICAL_DERIVATIVE_CONTRACT_UNRESOLVED',gradient_review_path=p.NS+'/author_review_r2.json',required_derivative_checks=36,old32_of36_preserved=True,
        new_calibration_path='logs/e302_nested_physical_20261014_r2/author_review_v1.json',required_calibration_status='PASS_NESTED_SIX_GROUP_HIGHER_ORDER_DIAGNOSTICS_ONLY',required_new_higher_order_checks=54,
        new_input_rule='Old32/36 remains unresolved. Accept only this new, separate E302 input diagnostic with all54 frozen higher-order checks and exact same baseline/group review binding; no quality/curvature/global guarantee or old-plan consumption.',
        rule='Unique argmin_v 0.5*||v-u||^2 subject to all six L-P0 <= a_group.dot(v) <= U-P0. Accept a proposal only if nonzero and original CFM and fixed joint backward-covector products strictly negative. Otherwise NO_PROGRESS.',
        solver='Enumerate 3^6 none/lower/upper active assignments, solve normalized Gram active systems by NumPy lstsq(rcond=1e-12), require primal/dual/complementarity KKT; choose mathematical minimum distance. No quality outputs or candidate scale search.',
        normalized_primal_tolerance=1e-9,dual_tolerance=1e-10,complementarity_tolerance=1e-9,linear_system_tolerance=1e-9,coordinate_abs=1e-12,coordinate_rel=1e-10,scalar_abs=1e-10,scalar_rel=1e-8,
        fixed_joint_coefficient=.125,inference_scale=1.0,scale_fitted=False,weight_fitted=False,source_Adam_hash=old['source_Adam_hash_before'],source_Adam_count=1510,
        full_support_only=True,ten_frame_block_gradients=False,finite_gate='Existing 173 metrics at actual scale1 real parameter point versus same B1 and archived CFM; zero scientific comparison tolerance. Any regression stops. This program does not run the finite point or commit source/Adam.',
        CPU_seconds=240,CPU_RSS_bytes=2<<30,output_cap_bytes=2<<30,optimizer_updates=0,training_admitted=False)
    print(json.dumps(dict(status=plan['status'],binding=save('offline_plan_v1.json',plan))))

def run():
    started=time.monotonic();plan=read(NS+'/offline_plan_v1.json');p.require(not (OUT/'consumed_v1.json').exists(),'Single deterministic CPU projection')
    p.require(p.snapshot(SOURCE)['binding']==plan['source_binding'],'Frozen projection implementation')
    review=read(plan['gradient_review_path']);calibration=read(plan['new_calibration_path'])
    p.require(review['status']==plan['required_gradient_status'] and sum(review['passed_group_checks'].values())==32 and calibration['status']==plan['required_calibration_status'] and calibration['passed_higher_order_checks']==54 and calibration['old32_of36_status_preserved'] and calibration['baseline_full_raw_and_metrics_exact'] and calibration['original_group_review_binding']==p.snapshot(plan['gradient_review_path'])['binding'],'Explicit new E302 higher-order input contract, old32/36 preserved')
    maps={z['group']:z['binding'] for z in review['full_maps']};inputs=[maps[g] for g in plan['groups']]+[plan['CFM_gradient'],plan['centered_gradient'],plan['source_displacement']]
    for b in inputs+plan['material_bindings']:p.require(p.snapshot(b['path'])['binding']==b,'All exact full-coordinate sources')
    save('consumed_v1.json',dict(source_binding=plan['source_binding'],gradient_review_binding=p.snapshot(plan['gradient_review_path'])['binding'],new_calibration_binding=p.snapshot(plan['new_calibration_path'])['binding'],old32_of36_preserved=True,input_bindings=inputs))
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import psutil
    process=psutil.Process();peak=0;N=plan['parameter_coordinates'];size=65536;terms=[]
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);p.require(time.monotonic()-started<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'],'Bounded CPU projection')
        p.require(sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())<=plan['output_cap_bytes'],'CPU output cap')
    def openinputs():return [(ROOT/b['path']).open('rb') for b in inputs]
    def block(files,count):
        xs=[np.fromfile(f,dtype=np.float64,count=count) for f in files];p.require(all(x.size==count and np.isfinite(x).all() for x in xs),'Every physical/loss/proposal coordinate finite');return np.stack(xs)
    files=openinputs()
    try:
        for start in range(0,N,size):
            budget();x=block(files,min(size,N-start));terms.append(x@x.T)
        p.require(all(f.read(1)==b'' for f in files),'All full inputs EOF')
    finally:
        for f in files:f.close()
    gram=np.array([[math.fsum(float(x[i,j]) for x in terms) for j in range(9)] for i in range(9)]);del terms
    norms=np.sqrt(np.diag(gram)[:6]);p.require(np.isfinite(gram).all(),'Every complete Gram entry finite')
    if not bool((norms>0).all()):
        print(json.dumps(dict(binding=save('proposal_review_v1.json',dict(status='NO_PROGRESS_DEGENERATE_FULL_GROUP_GRADIENT',candidate_created=False,full_Gram_matrix=gram.tolist(),optimizer_updates=0,training_admitted=False)))));return
    G=gram[:6,:6]/norms[:,None]/norms[None,:];q=gram[:6,8]/norms;lo=np.array([z['linear_lower'] for z in plan['intervals']])/norms;hi=np.array([z['linear_upper'] for z in plan['intervals']])/norms
    p.require(float(np.linalg.eigvalsh(G).min())>=-1e-10,'Full group normalized Gram PSD within roundoff')
    solutions=[]
    for assignment in itertools.product((-1,0,1),repeat=6):
        budget();ids=np.flatnonzero(assignment);sign=np.asarray(assignment,dtype=np.float64)[ids];mu=np.zeros(len(ids))
        if len(ids):
            active=G[np.ix_(ids,ids)]*sign[:,None]*sign[None,:];b=np.where(sign>0,hi[ids],-lo[ids]);rhs=q[ids]*sign-b
            mu=np.linalg.lstsq(active,rhs,rcond=1e-12)[0]
            if float(np.max(np.abs(active@mu-rhs)))>plan['linear_system_tolerance'] or float(mu.min()) < -plan['dual_tolerance']:continue
        coefficient=np.zeros(6);coefficient[ids]=-sign*mu;product=q+G@coefficient
        primal=max(float(np.max(lo-product)),float(np.max(product-hi)));slack=np.where(sign>0,product[ids]-hi[ids],lo[ids]-product[ids]);complementarity=float(np.max(np.abs(mu*slack))) if len(ids) else 0.
        if primal>plan['normalized_primal_tolerance'] or complementarity>plan['complementarity_tolerance']:continue
        correction2=float(coefficient@G@coefficient);solutions.append(dict(assignment=list(assignment),coefficient=coefficient.tolist(),multipliers=mu.tolist(),normalized_primal_residual=primal,complementarity_residual=complementarity,correction_squared_norm=correction2))
    if not solutions:
        print(json.dumps(dict(binding=save('proposal_review_v1.json',dict(status='NO_KKT_CERTIFIED_PROJECTION',candidate_created=False,full_Gram_matrix=gram.tolist(),optimizer_updates=0,training_admitted=False)))));return
    solution=min(solutions,key=lambda z:z['correction_squared_norm']);coefficient=np.array(solution['coefficient'])/norms;full=np.r_[coefficient,0.,0.,1.]
    predicted=gram@full;norm2=float(full@gram@full);CFM=float(predicted[6]);joint=float(predicted[6]+.125*predicted[7]);progress=norm2>0 and CFM<0 and joint<0
    if not progress:
        print(json.dumps(dict(binding=save('proposal_review_v1.json',dict(status='NO_PROGRESS_ORIGINAL_BACKWARD_DESCENT',candidate_created=False,KKT_solution=solution,CFM_product=CFM,joint_product=joint,optimizer_updates=0,training_admitted=False)))));return
    candidate=OUT/'six_full_group_displacement.bin';files=openinputs();checked=0;maxerror=0.;over=0;products=[]
    try:
        with candidate.open('xb') as output:
            for start in range(0,N,size):
                budget();x=block(files,min(size,N-start));v=x[8].copy()
                for i in range(6):v+=coefficient[i]*x[i]
                expected=np.einsum('i,ij->j',full,x);error=np.abs(v-expected);maxerror=max(maxerror,float(error.max()));over+=int(np.count_nonzero(error>plan['coordinate_abs']+plan['coordinate_rel']*np.abs(expected)));checked+=v.size
                p.require(np.isfinite(v).all(),'Complete proposed displacement finite');output.write(memoryview(v).cast('B'))
        p.require(all(f.read(1)==b'' for f in files),'All projection inputs EOF')
    finally:
        for f in files:f.close()
    files=openinputs()
    try:
        with candidate.open('rb') as f:
            for start in range(0,N,size):
                budget();x=block(files,min(size,N-start));v=np.fromfile(f,dtype=np.float64,count=x.shape[1]);p.require(v.size==x.shape[1] and np.isfinite(v).all(),'Every saved projected coordinate');products.append(np.r_[x@v,float(v@v)])
            p.require(f.read(1)==b'' and all(f.read(1)==b'' for f in files),'All saved proposal/input EOF')
    finally:
        for f in files:f.close()
    saved=np.array([math.fsum(float(z[j]) for z in products) for j in range(10)]);p.require(checked==N and over==0 and all(math.isclose(float(v),float(e),abs_tol=plan['scalar_abs'],rel_tol=plan['scalar_rel']) for v,e in zip(saved,np.r_[predicted,norm2])),'Saved full coordinate form and complete scalar products')
    normalized=saved[:6]/norms;primal=max(float(np.max(lo-normalized)),float(np.max(normalized-hi)));p.require(primal<=plan['normalized_primal_tolerance'] and saved[6]<0 and saved[6]+.125*saved[7]<0 and saved[9]>0,'Saved proposal six strips and both strict backward products')
    for b in inputs+plan['material_bindings']:p.require(p.snapshot(b['path'])['binding']==b,'Every source unchanged after projection')
    budget();p.require('torch' not in sys.modules and 'models' not in sys.modules,'No GPU or model invocation')
    report=dict(status='SIX_FULL_GROUP_NEAREST_POINT_AND_BACKWARD_DESCENT_ONLY',plan_binding=p.snapshot(NS+'/offline_plan_v1.json')['binding'],source_binding=plan['source_binding'],gradient_review_binding=p.snapshot(plan['gradient_review_path'])['binding'],new_calibration_binding=p.snapshot(plan['new_calibration_path'])['binding'],old32_of36_preserved=True,input_bindings=inputs,proposal_binding=p.snapshot(NS+'/six_full_group_displacement.bin')['binding'],enumerated_active_assignments=729,KKT_certified_assignments=len(solutions),KKT_solution=solution,normalized_saved_primal_residual=primal,full_Gram_matrix=gram.tolist(),normalized_activity_Gram=G.tolist(),normalized_activity_Gram_eigenvalues=np.linalg.eigvalsh(G).tolist(),raw_activity_coefficients=coefficient.tolist(),groups=plan['groups'],intervals=plan['intervals'],saved_activity_products={g:float(saved[i]) for i,g in enumerate(plan['groups'])},saved_CFM_backward_product=float(saved[6]),saved_joint_backward_product=float(saved[6]+.125*saved[7]),saved_squared_displacement_norm=float(saved[9]),full_coordinate_checks=checked,coordinate_max_error=maxerror,coordinate_over_tolerance=over,nearest_point_strip_only_also_in_original_backward_descent_intersection=True,source_Adam_hash=plan['source_Adam_hash'],source_Adam_count_still1510=True,source_Adam_moments_not_committed=True,inference_scale_fixed=1.0,full_support_only=True,ten_frame_block_gradients=False,finite_quality_NOT_evaluated=True,candidate_displacement_created=True,candidate_checkpoint_created=False,optimizer_updates=0,committed_model_updates=0,cumulative_prior_actual_updates=6,quality='NOT_EVALUATED',training_admitted=False,no_scale_or_weight_search=True,independent_researcher=False,CPU_seconds=time.monotonic()-started,peak_CPU_RSS_bytes=peak)
    print(json.dumps(dict(status=report['status'],active=solution['assignment'],activity=report['saved_activity_products'],CFM=report['saved_CFM_backward_product'],joint=report['saved_joint_backward_product'],binding=save('proposal_review_v1.json',report))))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:run()
    else:print('DESCRIBE_ONLY_SINGLE_CPU_PROJECTION')
