# -*- coding: utf-8 -*-
"""CPU certificate extension: original49 energy bands plus one real jerk VJP."""
from pathlib import Path
import json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/check_e331_jerk_constraint_extension_v1.py'
NS='logs/e331_jerk_constraint_extension_20261018';OUT=ROOT/NS
METRIC='component_mse/face_jerk/seam/mouth_jaw'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Small CPU metadata only')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh CPU certificate-extension case')
    e328='logs/e328_dual_reference_feasibility_20261018/';e330='logs/e330_seam_jerk_parameter_20261018/'
    paths=dict(old_system=e328+'compiled_parameter_constraints_v1.json',old_witness=e328+'local_activity_feasibility_witness_v1.json',old_summary=e328+'execution_summary_20261018_v1.json',old_plan=e328+'CPU_plan_v1.json',old_final=e328+'final_delivery_verification_v1.json',
        new_review=e330+'author_review_v1.json',new_manifest=e330+'augmented43_parameter_information_manifest_v1.json',new_summary=e330+'execution_summary_20261018_v1.json',new_final=e330+'final_delivery_verification_v1.json',new_worker=e330+'worker_result_v1.json',
        output_constraints='logs/e329_real_output_cotangents_20261018/full173_output_constraint_manifest_v1.json',old_point_review='logs/e326_single_full42_candidate_20261018/author_review_v1.json')
    prior=read(paths['old_plan']);paths.update({k:prior['inputs'][k]['binding']['path'] for k in ('quality','Gram','geometry','old_solution','old_proposal','candidate_metrics','anchor_metrics')})
    a=read(paths['new_review']);summary=read(paths['new_summary']);old=read(paths['old_summary']);c.require(summary['status']=='PASS_ONE_REAL_SEAM_JERK_PARAMETER_VJP_AND_CPU_REVIEW' and a['passed_checks']==3 and a['new_independent_parameter_direction_verified'],'Completed real new parameter metric')
    for key,b in [('new_review',summary['review_binding']),('new_manifest',summary['parameter_information_manifest_binding']),('old_system',old['compiled_system_binding']),('old_witness',old['partial_witness_binding'])]:c.require(c.snapshot(paths[key])['binding']==b,'Previously delivered exact small artifacts')
    c.require(c.snapshot(paths['Gram'])['binding']==prior['inputs']['Gram']['binding'],'Original verified full42 Gram')
    protected=prior['protected']
    for row in protected:c.verify(row)
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_CPU_50_CONDITION_CERTIFICATE_EXTENSION_NO_NEW_SOLVE',inputs={k:c.snapshot(v) for k,v in paths.items()},protected=protected,
        sources=[c.snapshot(x) for x in (SOURCE,'assets/review_e331_jerk_certificate_v1.py','assets/experimental_rollout_pair_quality_v1.py','assets/probe_e250_cold_sampling_cost_v2.py')],
        CPU_seconds=60,parent_timeout_seconds=75,CPU_RSS_bytes=1<<30,KKT_tolerance=1e-8,physical_tolerance=1e-10,metric_value_abs_tolerance=1e-6,rank_relative_tolerance=1e-10,
        scientific_tolerance=0,maximum_new_QP_solves=0,maximum_new_parameter_vectors=0,new_GPU_calls=0,new_model_calls=0,new_updates=0,
        scope='Reuse the original certified49-band minimum-norm witness and dual; add exactly the verified seam mouth/jaw jerk upper bound. Independently verify50-row KKT in the actual43-gradient Gram and compare the old E325/E326 finite candidate. No solve, parameter-file materialization, GPU, training or manuscript edits.'))
    print(json.dumps(dict(status='PASS_PREPARED_CPU_50_CONDITION_EXTENSION',binding=binding)),flush=True)

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E331_NONCE')==load('run_consumed_v1.json')['nonce'],'Original owned CPU case')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    from assets.experimental_rollout_pair_quality_v1 import profile
    from assets.review_e331_jerk_certificate_v1 import independently_review
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'CPU60sec/1GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','trainers','datasets','scipy') for n in sys.modules),'No model, CUDA or optimization framework')
    get=lambda k:read(plan['inputs'][k]['binding']['path'])
    old=get('old_witness');system=get('old_system');a=get('new_review');new=get('new_manifest');quality=get('quality');geometry=get('geometry');keys=geometry['region_order'];G42=np.asarray(get('Gram')['parameter_Gram'])
    c.require(keys==old['basis_region_order']==system['region_order'] and np.array_equal(G42,np.asarray(geometry['geometry']['parameter_Gram'])) and new['anchor_hash']==a['anchor_hash']==geometry['anchor_hash'],'Exact region ordering, Gram and model anchor')
    c.require(new['old42_cross_products']==a['old42_parameter_cross_products'] and new['new_gradient_squared_norm']==a['parameter_squared_norm'] and new['additional_metric']==METRIC,'Same real new jerk gradient information')
    cross=np.asarray(a['old42_parameter_cross_products']);G=np.block([[G42,cross[:,None]],[cross[None,:],np.array([[a['parameter_squared_norm']]])]])
    norms=np.sqrt(np.diag(G));R=G/np.outer(norms,norms);eig=np.linalg.eigvalsh(R);c.require(np.count_nonzero(eig>plan['rank_relative_tolerance']*eig[-1])==43,'Actual43 independent normalized parameter gradients')
    cap=next(x for x in quality['requirements'] if x['metric']==METRIC);bound=cap['required_maximum'];c.require(cap['scientific_tolerance']==0 and bound==min(cap['original_B1_value'],cap['original_CFM_value']),'Unchanged original dual-reference jerk cap')
    output=next(x for x in get('output_constraints')['constraints'] if x['metric']==METRIC);anchor=profile(get('anchor_metrics')['metrics']['six_full_group_proposed_point'])[METRIC]
    c.require(math.isclose(anchor,output['anchor_value'],abs_tol=1e-6) and math.isclose(anchor,get('new_worker')['phase_receipts'][0]['metric_value'],abs_tol=1e-6) and output['original_required_maximum']==bound,'Saved native anchor, reviewed output expression and GPU scalar agree')
    rows=system['known_energy_constraints'];c.require(len(rows)==49 and len(system['quality_records'])==173,'Complete original condition inventory')
    F=np.zeros((50,43));index={k:i for i,k in enumerate(keys)}
    for i,row in enumerate(rows):
        for k,v in row['terms'].items():F[i,index[k]]=v
    F[-1,-1]=1.;c.require(np.array_equal(F[:49,:42],np.asarray(old['constraint_mapping'])),'Original49 expressions unchanged')
    lo=np.r_[[r['lower_change'] for r in rows],-np.inf];hi=np.r_[[r['upper_change'] for r in rows],bound-anchor];row_norm=np.sqrt(np.diag(F@G@F.T));scale=old['response_scale']
    alpha=np.r_[old['small_matrix_coefficients'],0.];response=F@G@alpha;A=F*norms[None,:]/row_norm[:,None];l=lo/row_norm/scale;u=hi/row_norm/scale;z=G@alpha/norms/scale;t=alpha*norms/scale
    S=np.pad(np.asarray(old['active_signed_normals']),((0,0),(0,1)));b=np.asarray(old['active_signed_bounds']);mu=np.asarray(old['dual_multipliers']);primal=max(0.,float(np.max(l-A@z)),float(np.max(A@z-u)));station=float(np.max(np.abs(t+S.T@mu)));complement=float(np.max(np.abs(mu*(S@z-b))));obj=.5*float(t@R@t);dual=float(-b@mu-.5*mu@(S@R@S.T)@mu);gap=obj-dual
    certificate=dict(primal=primal,stationarity=station,complementarity=complement,objective_gap=gap,dual_nonnegativity=max(0.,float(-mu.min())),primal_objective=obj,dual_objective=dual,added_jerk_multiplier=0.)
    c.require(max(abs(certificate[k]) for k in ('primal','stationarity','complementarity','objective_gap','dual_nonnegativity'))<=plan['KKT_tolerance'],'Original dual plus zero new multiplier certifies the full50-row optimum')
    physical_violation=max(0.,float(np.max(lo-response)),float(np.max(response-hi)));c.require(physical_violation<=plan['physical_tolerance'],'All50 physical linear constraints checked without relaxing caps')
    norm=math.sqrt(float(alpha@G@alpha));old_solution=get('old_solution');radius=old_solution['maximum_correction_norm'];c.require(math.isclose(norm,old['correction_norm'],abs_tol=1e-12) and norm<=radius,'Same minimum-norm witness within original radius')
    predicted=anchor+float(response[-1]);margin=bound-predicted;c.require(margin>0,'Jerk inequality strictly inactive at the old49 optimum')
    # This comparison uses an already executed different point; it cannot bound
    # curvature of the unexecuted dual-reference witness.
    previous_alpha=np.asarray(old_solution['coefficients']);previous_prediction=anchor+float(cross@previous_alpha);actual=profile(get('candidate_metrics')['metrics']['restored_proposed_point'])[METRIC]
    comparison=dict(candidate_source='E325/E326 previous single candidate',coefficient_source_binding=plan['inputs']['old_solution']['binding'],anchor_value=anchor,linear_prediction=previous_prediction,saved_actual_value=actual,required_maximum=bound,linear_violation=previous_prediction-bound,actual_violation=actual-bound,actual_minus_linear=actual-previous_prediction,linear_and_actual_both_fail=previous_prediction>bound and actual>bound,curvature_bound_for_new_witness=False)
    c.require(comparison['linear_and_actual_both_fail'],'Newly verified gradient predicts the previously observed finite jerk failure')
    pending=[r['metric'] for r in system['quality_records'] if r['metric'] not in {x['metric'] for x in rows} and r['metric']!=METRIC];c.require(len(pending)==123,'All123 still-unverified original constraints retained')
    certificate_binding=save('extended50_minimum_norm_certificate_v1.json',dict(status='EXISTING49_OPTIMUM_CERTIFIES50_LINEAR_CONDITIONS',basis_labels=keys+[METRIC],parameter_Gram43=G.tolist(),constraint_mapping=F.tolist(),metric_order=[r['metric'] for r in rows]+[METRIC],lower_changes=[r['lower_change'] for r in rows]+[None],upper_changes=hi.tolist(),small_matrix_coefficients=alpha.tolist(),physical_responses=response.tolist(),scaled_normals=A.tolist(),response_scale=scale,old_active_signed_normals_padded=S.tolist(),active_signed_bounds=b.tolist(),dual_multipliers=mu.tolist(),certificate=certificate,correction_norm=norm,original_radius=radius,known_constraint_count=50,pending_original_metrics=pending,new_QP_solves=0,new_full_parameter_files=0,new_parameter_points=0,finite_quality_certified=False))
    independently=independently_review(np,plan,get,alpha,G,F,certificate,comparison);budget()
    independent_binding=save('independent_certificate_review_v1.json',independently)
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();result=dict(status='PASS_CPU_50_CONSTRAINT_EXTENSION_AND_OLD_CANDIDATE_JERK_CHECK',certificate_binding=certificate_binding,independent_review_binding=independent_binding,known_original_conditions=50,unverified_original_conditions=123,parameter_gradient_rank=43,
        reused_witness_minimum_norm=norm,original_correction_norm_bound=radius,within_original_bound=True,jerk_anchor_value=anchor,jerk_linear_prediction=predicted,original_jerk_cap=bound,jerk_linear_slack=margin,jerk_constraint_active=False,new_jerk_basis_coefficient=0.,original49_dual_certificate_extended=True,certificate=certificate,previous_candidate_jerk=comparison,
        conservative_CFM_product_upper=old_solution['original_CFM_product']+old_solution['original_CFM_covector_norm']*norm,conservative_joint_product_upper=old_solution['original_joint_product']+old_solution['original_joint_covector_norm']*norm,
        new_QP_solves=0,new_full_parameter_files=0,new_parameter_points=0,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_updates=0,full173_parameter_coverage=False,remaining_unmeasured_selected_output_directions=74,quality='LOCAL_REGRESSION_STOP',training_authorized=False,paper_files_edited=False,CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak,
        interpretation='The verified jerk requirement is compatible with the dual-reference49 energy bands at the existing local optimum. Its gradient adds real information and predicts the old finite failure, but the optimum needs no component along the new independent direction. No finite-quality guarantee or full173 feasibility claim follows.')
    print(json.dumps(dict(status=result['status'],binding=save('author_review_v1.json',result),norm=norm,jerk_margin=margin,seconds=result['CPU_seconds'])),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'One bounded CPU feasibility run')
    nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',new_GPU_calls=0));proc=None;errors=[];closed=False;start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E331_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('author_review_v1.json')['status']=='PASS_CPU_50_CONSTRAINT_EXTENSION_AND_OLD_CANDIDATE_JERK_CHECK','Actual50-constraint CPU certificate extension')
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
    c.require(closed,'Original CPU process handle physically closed');result=dict(status='PASS_CPU_50_CONSTRAINT_ANALYSIS_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'CPU_50_CONSTRAINT_ANALYSIS_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_closed=closed,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=result['status'],binding=save('actual_outcome_v1.json',result))),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
