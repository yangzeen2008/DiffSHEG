# -*- coding: utf-8 -*-
"""CPU structural review of squared-energy tangent-plane restrictions, no solve."""
from pathlib import Path
from decimal import Decimal,localcontext
from fractions import Fraction as F
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/review_e396_nonnegative_energy_v1.py';GEOMETRY='assets/transition_square_geometry_e396_v1.py'
NS='logs/e396_nonnegative_energy_structure_20261018';OUT=ROOT/NS
PRE='logs/e395_complete_affine_feasibility_20261018/'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'Bounded JSON output')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def pack(x):return dict(numerator=str(x.numerator),denominator=str(x.denominator))
def unpack(x):return F(int(x['numerator']),int(x['denominator']))
def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh CPU structural review')
    old=read('logs/e394_complete_response_audit_20261018/CPU_plan_v1.json');prior=read(PRE+'execution_summary_20261018_v1.json')
    c.require(prior['classification']=='EXACT_CONJUNCTIVE_AFFINE_MODEL_INFEASIBLE','Actual preceding fixed affine conflict')
    paths=dict(prior=PRE+'execution_summary_20261018_v1.json',certificate=prior['exact_certificate_binding']['path'],
        conflict=prior['independent_conflict_review_binding']['path'],model='logs/e394_complete_response_audit_20261018/primitive_affine_contract_v1.json',
        registry=old['inputs']['registry']['binding']['path'],numeric=old['inputs']['numeric']['binding']['path'])
    protocol=read(old['inputs']['original_protocol']['binding']['path']);bank=next(r for r in protocol['materials'] if r['role']=='bank');paths['bank']=bank['binding']['path']
    c.require(c.snapshot(paths['bank'])['binding']==bank['binding'],'Original physical statistics bank')
    reg=read(paths['registry'])
    for entry in reg['original_column_reports']:
        i=entry['index'];b=entry['binding'];c.require(c.snapshot(b['path'])['binding']==b,'Original admitted protection report')
        report=read(b['path']);capture=report.get('original_raw_capture_binding',report.get('original_capture_binding'))
        c.require(c.snapshot(capture['path'])['binding']==capture,'Original admitted real response capture')
        paths['report%02d'%i]=b['path'];paths['capture%02d'%i]=capture['path']
    for row in old['sources']+old['protected']:c.verify(row)
    sources=[c.snapshot(x) for x in dict.fromkeys([SOURCE,GEOMETRY,'assets/worker_platform_cache_e390_v1.py']+list(c.HELPERS))]
    for x in (SOURCE,GEOMETRY):ast.parse((ROOT/x).read_bytes())
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_E396_SQUARED_ENERGY_STRUCTURAL_REVIEW_NO_SOLVE',
        inputs={k:c.snapshot(v) for k,v in paths.items()},sources=sources,protected=old['protected'],worker_seconds=90,parent_seconds=110,
        CPU_RSS_bytes=2<<30,output_bytes=32<<20,automatic_retries=0,direct_human_reply='好按方案进行',
        scope='Use original saved committed primals and twenty JVPs for the five certificate transition energies. Two analytic SO3 derivative paths. Exact rational residual-square factors, base/slope coupling differences, and fixed certificate polynomial identity. Classify all intrinsic zero-lower energy tangent planes by original algebra, never selected by observed solve outcomes. Prepare a relaxed necessary-screen scope only.',
        model_interpretation='||w+B*u||^2 is a residual-affine squared model, not actual network energy or its complete second-order Taylor model. Retain exact Float64 coefficient coupling errors, no scientific tolerance relaxation.',
        new_solves=0,new_GPU_calls=0,new_model_calls=0,new_network_derivatives=0,new_parameter_points=0,new_updates=0,
        coefficient_sign_weight_margin_or_radius_selection=False,training_authorized=False,sealed_holdout_authorized=False))
    print(json.dumps(dict(status='PASS_E396_CPU_SCOPE_AND_SAVED_INPUTS_FROZEN',binding=binding)),flush=True)
def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E396_NONCE')==token['nonce'],'Original owned CPU structural worker')
    from assets.worker_platform_cache_e390_v1 import install
    install(load('platform_metadata_v1.json')['actual_metadata'],c.require)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    from scipy.spatial.transform import Rotation
    from assets.transition_square_geometry_e396_v1 import selected_geometry
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90sec/2GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules) and 'scipy.optimize' not in sys.modules,'No network/framework or optimizer import')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<32<<20,'Output32MiB')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    get=lambda k:read(plan['inputs'][k]['binding']['path'])
    cert=get('certificate');conflict=get('conflict');model=get('model');numeric=get('numeric')
    selected=[r for r in conflict['conflict_rows'] if r['intrinsic_nonnegative_energy']]
    c.require(len(selected)==5 and all(r['family']=='transition_energy' and r['side']=='lower' for r in selected),'Exactly five originally certified zero-lower transition sides')
    captures=[];reports=[]
    for j in range(20):
        budget()
        with np.load(ROOT/plan['inputs']['capture%02d'%j]['binding']['path'],allow_pickle=False) as z:
            y=z['primal_committed'].copy();v=z['tangent_committed'].copy()
        c.require(y.shape==v.shape==(1,60,192) and y.dtype==v.dtype==np.float64 and np.isfinite(y).all() and np.isfinite(v).all(),'Real saved committed primal and complete JVP')
        if j==0:anchor=y
        else:c.require(np.array_equal(y,anchor),'Bit-identical committed original anchor across twenty actual directions')
        captures.append(v);reports.append(get('report%02d'%j))
    with np.load(ROOT/plan['inputs']['bank']['binding']['path'],allow_pickle=False) as z:std=np.maximum(z['aa_std'].astype(np.float64),.01);mean=z['aa_mean'].astype(np.float64)
    aa=(anchor[0,:,:141]*std+mean).reshape(60,47,3);dv=np.stack(captures)[:,0,:,:141]*std;dv=dv.reshape(20,60,47,3)
    endpoints=np.asarray([[aa[r['lineage']['frame_from'],r['lineage']['joint_index']],aa[r['lineage']['frame_to'],r['lineage']['joint_index']]] for r in selected])
    tangents=np.asarray([[[dv[j,r['lineage']['frame_from'],r['lineage']['joint_index']],dv[j,r['lineage']['frame_to'],r['lineage']['joint_index']]] for r in selected] for j in range(20)])
    geometry=selected_geometry(np,Rotation,endpoints,tangents,c.require);W=geometry['residual'];B=geometry['response']
    def error_limit(a,b,ab,rel,label):
        error=np.abs(a-b);limit=ab+rel*np.abs(b);c.require(np.all(error<=limit),label);return float(np.max(error/limit))
    primal_ratio=error_limit(W,geometry['independent_residual'],numeric['primitive_abs'],numeric['primitive_rel'],'Two original-output residual expressions')
    derivative_ratio=error_limit(B,geometry['independent_response'],numeric['primitive_abs'],numeric['primitive_rel'],'Two analytic log derivative paths')
    c.require(geometry['maximum_rotation_matrix_derivative_identity_error']<numeric['primitive_abs'],'Analytic Rodrigues and body-Jacobian derivative identity')
    identity_records=[];constant_delta=F(0);linear_delta=[F(0)]*20;weighted_Q=[[F(0)]*20 for unused in range(20)]
    coupling_base_max=0.;coupling_slope_max=0.;Qfloat=[]
    for k,row in enumerate(selected):
        budget();primitive=model['primitive_rows'][row['primitive_index']];w=[F(float(v)) for v in W[k]];b=[[F(float(v)) for v in br] for br in B[k]]
        e0=sum(v*v for v in w);ell=[2*sum(w[a]*b[a][j] for a in range(3)) for j in range(20)]
        Q=[[sum(b[a][i]*b[a][j] for a in range(3)) for j in range(20)] for i in range(20)]
        compiled=[]
        for j,report in enumerate(reports):
            old=next(r for r in report['peak_transitions'] if (r['frame_to'],r['joint_index'])==(row['lineage']['frame_to'],row['lineage']['joint_index']))
            c.require(old['energy']==primitive['base'] and old['energy_minus_derivative']==-old['energy_plus_derivative'],'Original selected energy/slope')
            compiled.append(old['energy_plus_derivative'])
        error_limit(np.asarray([float(e0)]),np.asarray([primitive['base']]),numeric['value_abs'],numeric['value_rel'],'Reconstructed base coupling within original numeric limits')
        error_limit(np.asarray([float(v) for v in ell]),np.asarray(compiled),numeric['slope_abs'],numeric['slope_rel'],'Reconstructed slope coupling within original numeric limits')
        de=e0-F(float(primitive['base']));dl=[v-F(float(old)) for v,old in zip(ell,compiled)]
        coupling_base_max=max(coupling_base_max,abs(float(de)));coupling_slope_max=max(coupling_slope_max,max(abs(float(v)) for v in dl))
        mult=unpack(row['multiplier']);constant_delta+=mult*de
        for i in range(20):
            linear_delta[i]+=mult*dl[i]
            for j in range(20):weighted_Q[i][j]+=mult*Q[i][j]
        qf=np.asarray([[float(v) for v in qr] for qr in Q]);Qfloat.append(qf);eigen=np.linalg.eigvalsh(qf)
        identity_records.append(dict(side_index=row['side_index'],key=row['key'],frame_from=row['lineage']['frame_from'],frame_to=row['lineage']['frame_to'],joint_index=row['lineage']['joint_index'],
            original_compiled_base=primitive['base'],exact_square_base=pack(e0),exact_square_linear_response=[pack(v) for v in ell],
            exact_Gram_upper_triangle=[pack(Q[i][j]) for i in range(20) for j in range(i,20)],
            exact_base_coupling_difference=pack(de),exact_slope_coupling_differences=[pack(v) for v in dl],
            Gram_diagnostic_eigenvalues=eigen.tolist(),PSD_by_exact_sum_of_three_squares=True,rank_at_most3_by_factorization=True,
            residual_norm_radians=float(np.linalg.norm(W[k])),
            interpretation='Tangent-plane nonnegativity is an additional finite-coefficient restriction, not the original identity that squared norm is nonnegative. No coefficient or step selected.'))
    gap=-unpack(cert['weighted_original_RHS_exact']);rhs=gap-constant_delta
    c.require(gap>0 and rhs>0,'Original strict affine contradiction and positive corrected polynomial RHS')
    qweighted=np.asarray([[float(v) for v in qr] for qr in weighted_Q]);eig=np.linalg.eigvalsh(qweighted)
    exact_binding=save('five_transition_square_and_certificate_identity_v1.json',dict(status='PASS_FIVE_ORIGINAL_RESIDUAL_SQUARE_FACTORIZATIONS_AND_CERTIFICATE_IDENTITY',rows=identity_records,
        original_certificate_gap_exact=pack(gap),weighted_base_coupling_difference_exact=pack(constant_delta),
        weighted_linear_coupling_difference_exact=[pack(v) for v in linear_delta],
        weighted_Gram_upper_triangle_exact=[pack(weighted_Q[i][j]) for i in range(20) for j in range(i,20)],
        corrected_necessary_RHS_exact=pack(rhs),
        formula='If only these five lower sides use exact ||w_i+B_i*u||^2 and all other original affine sides remain, every feasible u must satisfy u^T*(sum y_i B_i^T B_i)*u + (sum y_i delta_ell_i)^T*u >= original_gap - sum y_i delta_e_i.',
        certificate_multipliers_preserved_not_loss_weights=True,weighted_Gram_PSD_by_positive_sum_of_squares=True,weighted_Gram_rank_at_most15=True,
        original_affine_certificate_cannot_be_reused_as_proof_for_this_different_squared_model=True,
        no_claim_different_squared_model_is_feasible=True,all_coupling_differences_retained_not_zeroed=True,
        full_parameter_second_order_energy='0.5*d2E = B.T*B + sum_a w_a*d2w_a. The d2w terms include physical-transform curvature and original network/output second response. They are not available from twenty first JVPs and are not assumed zero.',
        no_new_coefficients_or_finite_points_or_radius=True))
    # A uniform algebraic classification, not a search for favorable constraints.
    removed=[];retained=[]
    for row in model['primitive_rows']:
        i=row['index'];retained.append(2*i)
        if row['family'] in ('MSE','amplitude_energy','transition_energy') and Decimal(row['lower_exact'])==0:
            removed.append(dict(side_index=2*i+1,key=row['key'],family=row['family'],reason='Intrinsic exact squared quantity is nonnegative by definition. Nonnegative tangent plane is an extra affine restriction. Proposal changes only this representation, never original finite native acceptance.'))
        else:retained.append(2*i+1)
    c.require(len(retained)+len(removed)==11970 and set(r['side_index'] for r in removed).isdisjoint(retained),'Complete mutually exclusive side accounting')
    c.require(all(r['side_index'] in {v['side_index'] for v in removed} for r in selected),'Five conflict sides covered by uniform rule')
    counts={}
    for r in removed:counts[r['family']]=counts.get(r['family'],0)+1
    subset=save('prospective_relaxed_affine_screen_inputs_v1.json',dict(status='PROPOSAL_ONLY_NOT_SOLVED',original_model_binding=plan['inputs']['model']['binding'],
        original_all_sides=11970,retained_side_indices=sorted(retained),removed_intrinsic_tangent_plane_sides=removed,removed_family_counts=counts,
        all_original_native173_guards=model['native173_original_direct_guards'],all_original42_guards=model['canonical42_original_direct_guards'],
        original1440_floor_links=model['original1440_floor_links'],original7_existential_obligations=model['existential_obligations'],
        original_two_stronger_local_targets=model['retained_two_local_targets'],scientific_tolerance=0,
        no_actual_finite_acceptance_constraint_removed=True,screen_is_a_relaxation_of_previous_affine_surrogate_not_a_nonlinear_feasibility_test=True,
        any_feasible_screen_coefficients_need_all_retained_sides_and_ORs_checked_no_quality_claim=True))
    future=save('next_CPU_relaxed_screen_scope_v1.json',dict(status='PREPARED_NOT_EXECUTED',subset_binding=subset,
        scope='One CPU necessary-screen assessment with the uniform intrinsic tangent-plane restriction removed. All nonzero amplitude lower gates, upper gates, raw face bounds/floors, existing local targets and all OR groups unchanged. No real point or nonlinear feasibility claim.',
        worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,maximum_LP_calls=2,per_LP_seconds=25,
        optional_second_only_for_exact_infeasibility_certificate=True,automatic_retries=0,zero_objective=True,
        solver_executor_implemented=False,scientific_tolerance=0,no_coefficient_norm_objective_or_step_selection=True,
        new_GPU_calls=0,new_network_derivatives=0,new_parameter_points=0,new_updates=0,training_authorized=False))
    with (OUT/'five_transition_residual_factors_v1.npz').open('xb') as f:
        np.savez(f,residual_base=W,residual_response=B,independent_base=geometry['independent_residual'],independent_response=geometry['independent_response'],Gram=np.asarray(Qfloat),weighted_Gram=qweighted)
        f.flush();os.fsync(f.fileno())
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_E396_CPU_STRUCTURAL_REVIEW_COMPLETED',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,
        original_real_direction_captures_reviewed=20,original_anchor_committed_arrays_bit_identical=True,selected_transitions=5,
        analytic_log_derivative_entries=300,two_analytic_primal_error_fraction=primal_ratio,two_analytic_derivative_error_fraction=derivative_ratio,
        maximum_matrix_derivative_identity_error=geometry['maximum_rotation_matrix_derivative_identity_error'],
        maximum_original_base_coupling_abs_error=coupling_base_max,maximum_original_slope_coupling_abs_error=coupling_slope_max,
        exact_square_and_polynomial_identity_binding=exact_binding,residual_factor_binding=c.snapshot(NS+'/five_transition_residual_factors_v1.npz')['binding'],
        original_affine_conflict_is_valid_but_not_proof_of_squared_model_infeasibility=True,nonzero_residuals_do_not_allow_missing_second_order_terms_to_be_assumed_zero=True,
        weighted_Gram_eigenvalues_for_diagnostics_only=eig.tolist(),removed_tangent_plane_count=len(removed),removed_by_family=counts,remaining_screen_sides=len(retained),
        relaxed_screen_input_binding=subset,future_CPU_scope_binding=future,all_original_scientific_and_finite_acceptance_gates_retained=True,
        actual_LP_calls=0,new_GPU_calls=0,new_model_calls=0,new_network_derivatives=0,new_parameter_points=0,new_updates=0,
        no_margin_radius_coefficient_weight_or_witness_selected=True,original_quality='147/173',training_authorized=False,paper_files_edited=False)
    print(json.dumps(dict(status=report['status'],binding=save('CPU_review_v1.json',report))),flush=True)
def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One bounded structural review, no retry')
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce))
    unused,jobs,closer,support=c.helpers();job=proc=cleanup=construction=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'Original parent110sec/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(r['rss_bytes'] for r in members.values())<2<<30,'Single owned CPU worker/RSS')
    try:
        from assets.worker_platform_cache_e390_v1 import collect
        save('platform_metadata_v1.json',dict(actual_metadata=collect()));budget()
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E396_NONCE=nonce),stdout=out,stderr=err,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_review_v1.json')['status']=='PASS_E396_CPU_STRUCTURAL_REVIEW_COMPLETED','Actual CPU structural review complete')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    outcome=dict(status='PASS_E396_CPU_REVIEW_AND_RESOURCES_CLOSED' if not errors else 'E396_CPU_STOP_NO_RETRY',errors=errors,owned_cleanup=cleanup,
        parent_seconds=time.monotonic()-began,actual_LP_calls=0,new_GPU_calls=0,new_updates=0,automatic_retries=0)
    print(json.dumps(dict(status=outcome['status'],binding=save('CPU_outcome_v1.json',outcome),errors=errors)),flush=True)
    return int(bool(errors))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
    else:raise SystemExit('Use --prepare, --run or --worker')
