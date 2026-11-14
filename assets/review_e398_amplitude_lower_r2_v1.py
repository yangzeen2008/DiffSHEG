# -*- coding: utf-8 -*-
"""Exact CPU comparison of native-amplitude and squared-energy affine gates."""
from pathlib import Path
from decimal import Decimal
from fractions import Fraction as F
import ast,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/review_e398_amplitude_lower_r2_v1.py';NS='logs/e398_amplitude_lower_structure_20261018_r2';OUT=ROOT/NS
PRE='logs/e397_relaxed_affine_screen_20261018/'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded JSON')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator))
def unpack(v):return F(int(v['numerator']),int(v['denominator']))
def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh bounded CPU structural namespace')
    prior=read(PRE+'execution_summary_20261018_v1.json');reqb=prior['next_CPU_structural_scope_binding'];c.require(c.snapshot(reqb['path'])['binding']==reqb,'Accepted next CPU structural scope')
    req=read(reqb['path']);old=read('logs/e394_complete_response_audit_20261018/CPU_plan_v1.json')
    paths=dict(prior_stop='logs/e398_amplitude_lower_structure_20261018/CPU_outcome_v1.json',prior_plan='logs/e398_amplitude_lower_structure_20261018/CPU_plan_v1.json',prior_source='assets/review_e398_amplitude_lower_v1.py',prior=PRE+'execution_summary_20261018_v1.json',scope=reqb['path'],model=req['original_model_binding']['path'],
        subset=req['original_screen_subset_binding']['path'],conflict=req['new_conflict_binding']['path'],certificate=prior['exact_certificate_binding']['path'],
        contract=old['inputs']['contract']['binding']['path'],registry=old['inputs']['registry']['binding']['path'],numeric=old['inputs']['numeric']['binding']['path'])
    for binding in (req['original_model_binding'],req['original_screen_subset_binding'],req['new_conflict_binding'],prior['exact_certificate_binding']):c.require(c.snapshot(binding['path'])['binding']==binding,'Fixed actual evidence binding')
    reg=read(paths['registry'])
    for r in reg['original_column_reports']:
        b=r['binding'];c.require(c.snapshot(b['path'])['binding']==b,'Original admitted real-direction report');paths['report%02d'%r['index']]=b['path']
    for r in old['sources']+old['protected']:c.verify(r)
    ast.parse((ROOT/SOURCE).read_bytes());OUT.mkdir()
    b=save('CPU_plan_v1.json',dict(status='FROZEN_E398_NATIVE_AMPLITUDE_ENERGY_STRUCTURE_NO_SOLVE',
        inputs={k:c.snapshot(v) for k,v in paths.items()},sources=[c.snapshot(x) for x in dict.fromkeys([SOURCE]+list(c.HELPERS))],protected=old['protected'],
        worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=32<<20,automatic_retries=0,
        direct_human_reply='按方案继续推进主线',scope=req['scope'],technical_repair='R1 stopped because the checker compared an already-clipped lower bound against unclipped T-cap for15 zero-lower intervals. R2 only compares the original lower bound with max(0,T-cap); original bounds, data, exact algebra, scope and CPU limits unchanged. R1 source/plan/outcome preserved and bound.',CPU_code_repair_attempt_count=1,
        method='Exact rational arithmetic over frozen binary64 constants/derivatives and exact interval strings. Audit all56 amplitude intervals and1120 known derivatives. Compare energy interval linearization with amplitude interval linearization, retaining base and derivative coupling errors. Algebraically transport the existing fixed certificate to a precisely defined chain-consistent amplitude-affine model without optimization. Separately inspect whether the same multipliers cancel directly stored native Float64 slopes. No near-zero residual used as exact proof.',
        reference_amplitude_model='For each primitive E, A is original current_amplitude; delta_A=(stored dE dot u)/(2*A). This is a specified chain-consistent affine model. Direct native Float64 amplitude slopes are separately compared; no identity with physical nonlinear amplitude is asserted.',
        actual_LP_calls=0,new_GPU_calls=0,new_model_calls=0,new_network_derivatives=0,new_parameter_points=0,new_updates=0,
        no_new_coefficient_sign_weight_margin_radius_or_witness_selection=True,training_authorized=False,sealed_holdout_authorized=False))
    print(json.dumps(dict(status='PASS_E398_SCOPE_AND_ORIGINAL_INTERVALS_FROZEN',binding=b)),flush=True)
def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E398_NONCE')==token['nonce'],'Original owned scalar review worker')
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import psutil
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90sec/2GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','numpy','scipy','models','trainers','datasets') for n in sys.modules),'No model/framework/numeric solver import')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<32<<20,'Output32MiB')
    for r in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(r,budget)
    get=lambda k:read(plan['inputs'][k]['binding']['path'])
    model=get('model');subset=get('subset');contract=get('contract');numeric=get('numeric');scope=get('scope');conflict=get('conflict');certificate=get('certificate')
    reports=[get('report%02d'%j) for j in range(20)];metrics={r['metric']:i for i,r in enumerate(reports[0]['native_rows'])}
    native={r['metric']:r for r in contract['native_guard_rows']};selected_sides={r['original_side_index'] for r in scope['selected_genuine_lower_rows']}
    energy_rows=[r for r in model['primitive_rows'] if r['family']=='amplitude_energy'];c.require(len(energy_rows)==56,'All56 original amplitude primitives')
    audit=[];references={};positive_lower=0;max_base=F(0);max_derivative=F(0)
    for row in energy_rows:
        budget();m=row['lineage']['native'];n=native[m];A=F(float(n['current_amplitude']));T=F(float(n['target_amplitude']));cap=F(float(n['original_native_cap']))
        original_L=F(Decimal(n['exact_real_lower_amplitude']));L=max(F(0),original_L);U=F(Decimal(n['exact_real_upper_amplitude']));E=F(float(row['base']))
        c.require(A>0 and original_L==max(F(0),T-cap) and U==T+cap and F(Decimal(row['lower_exact']))==L*L and F(Decimal(row['upper_exact']))==U*U,'Exact real amplitude/energy interval identity, original caps')
        if L>0:positive_lower+=1;c.require(2*row['index']+1 in subset['retained_side_indices'],'Every positive lower gate retained')
        else:c.require(2*row['index']+1 not in subset['retained_side_indices'],'No intrinsic zero lower plane reintroduced')
        eps=E-A*A;max_base=max(max_base,abs(eps));lower_shift=((A-L)*(A-L)-eps)/(2*A);upper_shift=((U-A)*(U-A)-eps)/(2*A)
        c.require((L*L-E)/(2*A)-(L-A)==lower_shift and (U*U-E)/(2*A)-(U-A)==upper_shift,'Independent exact first-order threshold shift identities')
        ell=[];native_dA=[];coupling=[]
        for j,report in enumerate(reports):
            r=report['native_rows'][metrics[m]];branch=r['branch'];p=report['amplitude_energy_primitives'][row['key']]
            c.require(r['original_native_value']==n['E346_value'] and r['original_native_cap']==n['original_native_cap'] and p['value']==row['base']
                and branch['type']=='positive_amplitude_native_abs' and branch['abs_sign'] in (-1,1) and not branch['at_abs_kink'],'Original smooth native abs branch and same anchor/caps')
            e=F(float(p['slope']));a=F(float(r['plus_unit_direction_derivative']))/branch['abs_sign'];delta=e-2*A*a
            err=abs(float(e/(2*A)-a));limit=numeric['slope_abs']+numeric['slope_rel']*abs(float(a))
            c.require(err<=limit and abs(branch['amplitude']-float(A))<=numeric['value_abs']+numeric['value_rel']*abs(float(A)),'Original numeric chain agreement; exact discrepancies kept')
            ell.append(e);native_dA.append(a);coupling.append(delta);max_derivative=max(max_derivative,abs(delta))
        scaled_upper=2*A*(U-A);scaled_lower=2*A*(A-L)
        c.require(scaled_upper-(U*U-E)==eps-(U-A)*(U-A) and scaled_lower-(E-L*L)==(A-L)*(A-L)-eps,'Exact RHS conversion, no threshold selection')
        record=dict(primitive_index=row['index'],key=row['key'],native_metric=m,original_A=float(A),original_target=float(T),original_cap=float(cap),
            lower_amplitude_exact=pack(L),upper_amplitude_exact=pack(U),original_compiled_energy=float(E),base_coupling_E_minus_A_squared_exact=pack(eps),
            positive_lower_gate=L>0,selected_in_three_lower_review=(2*row['index']+1 in selected_sides),
            native_amplitude_lower_change_exact=pack(L-A),energy_implied_lower_change_exact=pack((L*L-E)/(2*A)),
            energy_minus_native_lower_threshold_exact=pack(lower_shift),energy_minus_native_lower_threshold_float=float(lower_shift),
            native_amplitude_upper_change_exact=pack(U-A),energy_implied_upper_change_exact=pack((U*U-E)/(2*A)),
            energy_minus_native_upper_threshold_exact=pack(upper_shift),
            amplitude_upper_RHS_in_original_energy_slope_units_exact=pack(scaled_upper),amplitude_lower_RHS_in_original_energy_slope_units_exact=pack(scaled_lower),
            derivative_coupling_dE_minus_2A_native_dA_exact=[pack(v) for v in coupling],
            reference_chain_amplitude_derivatives_exact=[pack(v/(2*A)) for v in ell],direct_native_amplitude_derivatives_exact=[pack(v) for v in native_dA],
            finite_gate_requires_original_native_absolute_error=True)
        audit.append(record);references[row['index']]=dict(A=A,ell=ell,native_dA=native_dA,upper=scaled_upper,lower=scaled_lower)
    c.require(positive_lower==41 and len(selected_sides)==3 and sum(r['selected_in_three_lower_review'] for r in audit)==3,'All41 positive gates, all15 intrinsic zero cases, selected3')
    audit_binding=save('all56_native_amplitude_energy_interval_review_v1.json',dict(status='PASS_EXACT_INTERVAL_AND_CHAIN_SHIFT_REVIEW',rows=audit,
        all56_original_intervals_preserved=True,positive_lower_count=41,intrinsic_zero_lower_count=15,original_derivative_pairs_checked=1120,
        maximum_E_minus_A_squared_abs=float(max_base),maximum_dE_minus_2A_native_dA_abs=float(max_derivative),
        generic_exact_coherent_formula='If E=A^2 exactly, energy-derived lower threshold exceeds native amplitude lower threshold by (A-L)^2/(2A); upper threshold exceeds native amplitude upper threshold by (U-A)^2/(2A). Actual frozen base coupling eps=E-A^2 is subtracted in both numerators and retained explicitly.',
        finite_interval_equivalence_does_not_imply_affine_model_equivalence=True))
    # Keep original multipliers. This is identity checking, not a new LP or a
    # search for multipliers. Chain model normals use unchanged original dE.
    primitive_rows=model['primitive_rows'];rows=[];old_normals=[F(0)]*20;direct_normals=[F(0)]*20;new_rhs=F(0);old_rhs=F(0)
    for side,y_pack in zip(certificate['original_side_indices'],certificate['multipliers']):
        budget();y=unpack(y_pack);r=primitive_rows[side//2];sgn=1 if side%2==0 else -1;b_old=F(Decimal(model['conjunctive_rhs_exact'][side]))
        if r['family']=='amplitude_energy':
            ref=references[r['index']];b_new=ref['upper'] if side%2==0 else ref['lower'];ell=ref['ell'];direct=[2*ref['A']*v for v in ref['native_dA']]
        else:
            b_new=b_old;ell=[]
            for report in reports:
                if r['family']=='MSE':value=report['native_rows'][metrics[r['key']]]['plus_unit_direction_derivative']
                else:
                    c.require(r['family']=='transition_energy','Observed certificate family');t=r['lineage'];value=next(p['energy_plus_derivative'] for p in report['peak_transitions'] if (p['frame_to'],p['joint_index'])==(t['frame_to'],t['joint_index']))
                ell.append(F(float(value)))
            direct=ell
        for j in range(20):old_normals[j]+=y*sgn*ell[j];direct_normals[j]+=y*sgn*direct[j]
        old_rhs+=y*b_old;new_rhs+=y*b_new
        rows.append(dict(original_side_index=side,key=r['key'],family=r['family'],side='upper' if side%2==0 else 'lower',
            fixed_multiplier=y_pack,original_RHS_exact=pack(b_old),chain_amplitude_RHS_exact=pack(b_new),RHS_shift_exact=pack(b_new-b_old)))
    c.require(all(v==0 for v in old_normals) and old_rhs==unpack(certificate['weighted_original_RHS_exact'])<0,'Original certificate exactly rechecked against real reports')
    direct_zero=all(v==0 for v in direct_normals)
    classification='SAME_CERTIFICATE_PROVES_CHAIN_AMPLITUDE_AFFINE_INFEASIBLE' if new_rhs<0 else 'OLD_CERTIFICATE_DOES_NOT_PROVE_CHAIN_AMPLITUDE_AFFINE_INFEASIBILITY'
    transfer=save('fixed_certificate_amplitude_transport_review_v1.json',dict(status='PASS_FIXED_CERTIFICATE_ALGEBRA_WITHOUT_NEW_SOLVE',classification=classification,
        rows=rows,all20_chain_reference_weighted_normals_exactly_zero=True,old_weighted_RHS_exact=pack(old_rhs),chain_amplitude_weighted_RHS_exact=pack(new_rhs),
        chain_amplitude_weighted_RHS_float=float(new_rhs),direct_native_float_weighted_normals_exact=[pack(v) for v in direct_normals],
        direct_native_float_normals_exactly_zero=direct_zero,direct_native_float_normal_max_abs=max(abs(float(v)) for v in direct_normals),
        same_certificate_valid_for_direct_native_float_model=(direct_zero and new_rhs<0),
        nonzero_small_normal_residual_not_treated_as_proof_with_unbounded_coefficients=True,
        reference_model='Amplitude interval affine model with A=current_amplitude and dA=stored_energy_slope/(2*A); each row multiplied by positive 2*A. Constants use original L,U. It is a specified scalar reference, not finite nonlinear amplitude.',
        fixed_multipliers_not_loss_weights_or_new_search=True,actual_LP_calls=0,original_finite_native_gates_unchanged=True))
    geometry=save('positive_norm_lower_geometry_v1.json',dict(status='ALGEBRAIC_GEOMETRY_REVIEW_NO_NEW_POINT',
        all_positive_lower_count=41,selected_three_positive_lower_keys=[r['key'] for r in audit if r['selected_in_three_lower_review']],
        original_gate='||r|| >= L, with L>0, is exterior of a ball and nonconvex; it is a genuine lower gate, not intrinsic zero nonnegativity.',
        supporting_plane='With nonzero current residual r0 and unit n0=r0/||r0||, n0^T*(r0+B*u)>=L implies ||r0+B*u||>=L by Cauchy-Schwarz. The converse need not hold: the plane is sufficient but not necessary for this residual-affine norm lower gate.',
        full_energy='||r0+B*u||^2 = ||r0||^2 + 2*r0^T*B*u + ||B*u||^2. This residual-affine square is not the full second-order physical-network expansion; r0^T*d2r terms are missing.',
        no_amplitude_lower_bound_removed=True,no_norm_orientation_witness_or_step_selected=True,
        conclusion='Neither changing scalar coordinates nor a single supporting plane establishes actual nonlinear feasibility. Keep original native finite gates and separate proxy infeasibility, subspace limits and nonlinear response.',
        new_GPU_calls=0,new_network_derivatives=0,new_parameter_points=0,new_solves=0))
    for r in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(r,budget)
    budget();report=dict(status='PASS_E398_BOUNDED_CPU_AMPLITUDE_STRUCTURE_COMPLETED',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,
        classification=classification,all56_interval_review_binding=audit_binding,fixed_certificate_transport_binding=transfer,positive_norm_geometry_binding=geometry,
        genuine_positive_lower_count=41,intrinsic_zero_lower_count=15,known_derivative_pairs_checked=1120,selected_lower_sides=sorted(selected_sides),
        same_certificate_direct_native_float_valid=(direct_zero and new_rhs<0),all_original_native_gates_and_scientific_caps_unchanged=True,
        actual_LP_calls=0,new_GPU_calls=0,new_model_calls=0,new_network_derivatives=0,new_parameter_points=0,new_updates=0,
        no_new_weights_coefficient_orientation_margin_radius_or_witness=True,original_quality='147/173',training_authorized=False,paper_files_edited=False)
    print(json.dumps(dict(status=report['status'],classification=classification,binding=save('CPU_review_v1.json',report))),flush=True)
def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One bounded review, no retry')
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce))
    unused,jobs,closer,support=c.helpers();job=proc=cleanup=construction=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'Original parent110sec/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(r['rss_bytes'] for r in members.values())<2<<30,'Single owned CPU worker/RSS')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E398_NONCE=nonce),stdout=out,stderr=err,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_review_v1.json')['status']=='PASS_E398_BOUNDED_CPU_AMPLITUDE_STRUCTURE_COMPLETED','Actual bounded CPU review completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    outcome=dict(status='PASS_E398_CPU_REVIEW_AND_RESOURCES_CLOSED' if not errors else 'E398_CPU_STOP_NO_RETRY',errors=errors,owned_cleanup=cleanup,
        parent_seconds=time.monotonic()-began,actual_LP_calls=0,new_GPU_calls=0,new_updates=0,automatic_retries=0)
    print(json.dumps(dict(status=outcome['status'],binding=save('CPU_outcome_v1.json',outcome),errors=errors)),flush=True)
    return int(bool(errors))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
    else:raise SystemExit('Use --prepare, --run or --worker')
