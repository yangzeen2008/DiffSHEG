"""Bounded CPU consolidation of admitted responses; no model or optimizer import."""
from pathlib import Path
import ast,json,math,os,subprocess,sys,time,uuid
from decimal import Decimal,localcontext
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/audit_e394_complete_response_v1.py'
NS='logs/e394_complete_response_audit_20261018';OUT=ROOT/NS
REG='logs/e392_final_direction_batch_20261018/admitted_native_projected_columns_v1.json'
STATUS='PASS_E394_COMPLETE_RESPONSE_AND_PRIMITIVE_MODEL_AUDITED'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'Bounded JSON output')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh CPU-only audit namespace')
    reg=read(REG);prior=read('logs/e392_final_direction_batch_20261018/actual_execution_result_20261018_v1.json')
    c.require(prior['complete_original20_projected_columns'] and reg['direction_indices']==list(range(20))
        and not reg['remaining_unknown_direction_indices'],'All twenty actual admitted columns')
    paths=dict(registry=REG,admission='logs/e392_final_direction_batch_20261018/actual_execution_result_20261018_v1.json',
        contract='logs/e378_proposal_protection_20261018_v2/prospective_output_protection_contract_v1.json',
        manifest='logs/e370_all_jerk_preparation_20261018/fixed48_current20_and_recovered28_information_v1.json',
        normal_spec='logs/e379_directional_response_feasibility_20261018_v2/archived_normals_and_adjoint_expectations_v1.json',
        original_protocol='logs/e380_one_direction_preparation_20261018_v3/protocol_v1.json',
        numeric='logs/e383_saved_direction_protection_20261018_v2/CPU_plan_v1.json')
    for r in reg['original_column_reports']:
        c.require(c.snapshot(r['binding']['path'])['binding']==r['binding'],'Admitted complete report SHA')
        paths['column%02d'%r['index']]=r['binding']['path']
    old=read('logs/e392_final_direction_batch_20261018/batch_protocol_v1.json')
    sources=[c.snapshot(x) for x in dict.fromkeys([SOURCE,'assets/worker_platform_cache_e390_v1.py']+list(c.HELPERS))]
    for r in old['protected']:c.verify(r)
    ast.parse((ROOT/SOURCE).read_bytes());OUT.mkdir()
    b=save('CPU_plan_v1.json',dict(status='FROZEN_COMPLETE_RESPONSE_CPU_AUDIT_NO_SOLVE',inputs={k:c.snapshot(v) for k,v in paths.items()},
        sources=sources,protected=old['protected'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=64<<20,
        direct_human_reply='好按方案进行',automatic_retries=0,new_GPU_calls=0,new_model_calls=0,new_solves=0,
        new_parameter_points=0,new_updates=0,training_authorized=False,sealed_holdout_authorized=False,
        scope='Check admitted twenty-column alignment, 560 original adjoints, static native branches, smooth primitive identities, bounds and all seven OR groups. Assemble original-cap primitive affine data. SVD is diagnostic only. No coefficient, sign, weight, margin, radius, point or optimizer selection. Prepare a future CPU feasibility protocol only.'))
    print(json.dumps(dict(status='PASS_E394_CPU_AUDIT_FROZEN',binding=b)),flush=True)
def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E394_NONCE')==token['nonce'],'Original owned CPU child')
    from assets.worker_platform_cache_e390_v1 import install
    install(load('platform_metadata_v1.json')['actual_metadata'],c.require)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90sec/2GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','trainers','datasets','scipy') for n in sys.modules),'No framework, model or solver import')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<64<<20,'Output64MiB')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    get=lambda key:read(plan['inputs'][key]['binding']['path'])
    reg=get('registry');contract=get('contract');spec=get('normal_spec');manifest=get('manifest');numeric=get('numeric');original=get('original_protocol')
    reports=[get('column%02d'%i) for i in range(20)];base=reports[0];native=contract['native_guard_rows'];metrics=reg['metric_order'];idx={m:i for i,m in enumerate(metrics)}
    c.require(metrics==[r['metric'] for r in native] and len(idx)==173 and spec['current20_basis_order']==manifest['current28_metrics'][:20],'Original metric and direction order')
    plus=np.asarray(reg['plus_response_rows']);minus=np.asarray(reg['minus_response_rows'])
    c.require(plus.shape==minus.shape==(173,20) and np.isfinite(plus).all() and np.isfinite(minus).all(),'Complete finite actual response matrix')
    D=lambda v:Decimal.from_float(float(v))
    residuals=dict(known28_max_abs=0.,known28_max_fraction_of_limit=0.,MSE_identity_max_fraction=0.,energy_identity_max_fraction=0.)
    def near(a,b,ab,rel,label):
        error=abs(float(a)-float(b));limit=ab+rel*max(abs(float(a)),abs(float(b)))
        c.require(error<=limit,label);return error/limit
    def static(row,omit):return {k:v for k,v in row.items() if k not in omit}
    static_branches=[static(r['branch'],{'energy_slope'}) for r in base['native_rows']]
    for j,report in enumerate(reports):
        budget();rows=report['native_rows'];c.require(len(rows)==173 and [r['metric'] for r in rows]==metrics,'All original native rows')
        c.require(len(report['canonical42'])==42 and len(report['peak_transitions'])==2773 and len(report['raw_face_coordinates'])==3060
            and len(report['original1440_floors'])==1440 and len(report['existential_obligations'])==7,'Full atomic coverage per column')
        c.require(all(g['maximum_error_over_numeric_limit']<=1 for g in report['geometry_checks']),'Admitted independent geometry')
        for i,(r,old) in enumerate(zip(rows,native)):
            c.require(r['original_native_value']==old['E346_value'] and r['original_native_cap']==old['original_native_cap']
                and r['currently_passed']==old['currently_passed'] and plus[i,j]==r['plus_unit_direction_derivative']
                and minus[i,j]==r['minus_unit_direction_derivative'] and static(r['branch'],{'energy_slope'})==static_branches[i],
                'Same anchor/caps/branches and exact registry entries')
            near(r['plus_unit_direction_derivative'],r['independent_plus_derivative'],numeric['slope_abs'],numeric['slope_rel'],'Independent plus slope')
            near(r['minus_unit_direction_derivative'],r['independent_minus_derivative'],numeric['slope_abs'],numeric['slope_rel'],'Independent minus slope')
        c.require(sum(r['known28_adjoint_error'] is not None for r in rows)==28,'Twenty-eight admitted adjoints per column')
        for i,m in enumerate(spec['metric_order']):
            actual=plus[idx[m],j];want=spec['expected_native_adjoint_response'][i][j]
            error=abs(actual-want);limit=original['adjoint_abs_tolerance']+original['adjoint_rel_tolerance']*abs(want)
            c.require(error<=limit,'Original indexed adjoint tolerance')
            residuals['known28_max_abs']=max(residuals['known28_max_abs'],error)
            residuals['known28_max_fraction_of_limit']=max(residuals['known28_max_fraction_of_limit'],error/limit)
        with localcontext() as ctx:
            ctx.prec=60
            for row in native:
                if row['kind']=='native_component_MSE':
                    terms=row['exact_same_anchor_support_terms'];want=sum(D(rows[idx[t['metric']]]['plus_unit_direction_derivative'])*Decimal(t['weight_numerator'])/Decimal(t['weight_denominator']) for t in terms)
                    ratio=near(plus[idx[row['metric']],j],want,numeric['slope_abs'],numeric['slope_rel'],'Exact support-weight MSE derivative identity')
                    residuals['MSE_identity_max_fraction']=max(residuals['MSE_identity_max_fraction'],ratio)
                elif row['kind']=='native_absolute_amplitude_error' and row['group']=='face':
                    key='%s/%s/%d:%d'%(row['amplitude_kind'],row['group'],*row['span']);energies=report['amplitude_energy_primitives']
                    for field in ('value','slope'):
                        want=sum(D(energies[t['energy_key']][field])*Decimal(t['weight_numerator'])/Decimal(t['weight_denominator']) for t in row['exact_same_span_energy_terms'])
                        ratio=near(energies[key][field],want,numeric['slope_abs'],numeric['slope_rel'],'Face energy identity, never mean absolute errors')
                        residuals['energy_identity_max_fraction']=max(residuals['energy_identity_max_fraction'],ratio)
        for r,old in zip(report['canonical42'],base['canonical42']):
            c.require(static(r,{'plus_native_derivative','minus_native_derivative'})==static(old,{'plus_native_derivative','minus_native_derivative'})
                and r['plus_native_derivative']==plus[idx[r['metric']],j] and r['minus_native_derivative']==minus[idx[r['metric']],j],'Original42 native guards')
        c.require(all(r['future_witness_not_frozen'] for r in report['existential_obligations']),'No future witness fixed')
    # Assemble smooth primitive quantities. Bounds are strings representing original
    # binary64 bounds, or their exact real squares; final native gates stay mandatory.
    primitive=[];values=[];responses=[];lower=[];upper=[]
    stronger={r['metric']:r['local_prediction_upper'] for r in contract['existing_two_measured_passing_no_worsening_targets_retained']}
    c.require(len(stronger)==2,'Only two already declared stronger local targets')
    def add(key,family,value,response,lo,hi,lineage):
        c.require(len(response)==20 and all(math.isfinite(v) for v in response) and math.isfinite(value) and lo<=hi,'Finite aligned primitive interval')
        i=len(primitive);primitive.append(dict(index=i,key=key,family=family,base=value,lower_exact=str(lo),upper_exact=str(hi),lineage=lineage))
        values.append(value);responses.append(response);lower.append(lo);upper.append(hi);return i
    with localcontext() as ctx:
        ctx.prec=240
        for row in native:
            m=row['metric']
            if row['kind']=='native_component_MSE':
                cap=min(row['proposal_required_native_upper'],stronger.get(m,math.inf))
                add(m,'MSE',row['E346_value'],plus[idx[m]].tolist(),Decimal(0),D(cap),dict(native=m,original_cap=row['original_native_cap'],retained_local_upper=stronger.get(m)))
            elif row['kind']=='native_absolute_amplitude_error':
                key='%s/%s/%d:%d'%(row['amplitude_kind'],row['group'],*row['span']);p=base['amplitude_energy_primitives'][key]
                c.require(all(report['amplitude_energy_primitives'][key]['value']==p['value'] for report in reports),'Identical amplitude energy base')
                add(key,'amplitude_energy',p['value'],[r['amplitude_energy_primitives'][key]['slope'] for r in reports],
                    max(Decimal(0),Decimal(row['exact_real_lower_amplitude']))**2,Decimal(row['exact_real_upper_amplitude'])**2,dict(native=m,direct_native_finite_gate_mandatory=True))
        for k,(r,guard) in enumerate(zip(base['peak_transitions'],contract['conjunctive_peak_transition_rows'])):
            c.require((r['frame_to'],r['joint_index'],r['original_cap'],r['native_parents'])==(guard['frame_to'],guard['joint_index'],guard['effective_native_angle_cap'],guard['native_parent_metrics']),'Peak transition binding')
            for report in reports:
                t=report['peak_transitions'][k]
                c.require(static(t,{'energy_plus_derivative','energy_minus_derivative','angle_plus_derivative','angle_minus_derivative'})==static(r,{'energy_plus_derivative','energy_minus_derivative','angle_plus_derivative','angle_minus_derivative'})
                    and t['energy_minus_derivative']==-t['energy_plus_derivative'] and t['smooth_energy_derivative_verified'],'All transition energies and formal opposite slope')
            add('transition/%d/%d'%(r['frame_to'],r['joint_index']),'transition_energy',r['energy'],[p['peak_transitions'][k]['energy_plus_derivative'] for p in reports],Decimal(0),D(r['original_cap'])**2,guard)
        face_index={}
        for k,(r,guard) in enumerate(zip(base['raw_face_coordinates'],contract['conjunctive_raw_face_coordinate_rows'])):
            c.require((r['frame'],r['channel_index'],r['effective_raw_lower'],r['effective_raw_upper'])==(guard['frame'],guard['channel_index'],guard['effective_raw_lower'],guard['effective_raw_upper']),'Raw face interval binding')
            for report in reports:
                t=report['raw_face_coordinates'][k]
                c.require(static(t,{'raw_coordinate_plus_derivative','raw_coordinate_minus_derivative','lower_slack_plus_derivative','upper_slack_plus_derivative'})==static(r,{'raw_coordinate_plus_derivative','raw_coordinate_minus_derivative','lower_slack_plus_derivative','upper_slack_plus_derivative'})
                    and t['raw_coordinate_minus_derivative']==-t['raw_coordinate_plus_derivative']
                    and t['lower_slack_plus_derivative']==t['raw_coordinate_plus_derivative'] and t['upper_slack_plus_derivative']==-t['raw_coordinate_plus_derivative'],'Raw coordinate plus/minus/slack consistency')
            face_index[(r['frame'],r['channel_index'])]=add('raw_face/%d/%d'%(r['frame'],r['channel_index']),'raw_face',r['value'],[p['raw_face_coordinates'][k]['raw_coordinate_plus_derivative'] for p in reports],D(r['effective_raw_lower']),D(r['effective_raw_upper']),guard)
        floor_links=[]
        for k,guard in enumerate(contract['original1440_other_face_floor_records']):
            i=face_index[(guard['frame'],guard['channel_index'])]
            c.require(lower[i]>=D(guard['required_raw_floor']),'Effective lower includes original floor')
            for j,report in enumerate(reports):
                f=report['original1440_floors'][k]
                c.require((f['frame'],f['channel_index'],f['required_raw_floor'])==(guard['frame'],guard['channel_index'],guard['required_raw_floor'])
                    and f['plus_slack_derivative']==responses[i][j] and f['minus_slack_derivative']==-responses[i][j],'Every original floor derivative retained')
            floor_links.append(dict(primitive_index=i,original_floor=guard))
        obligations=[]
        for guard in contract['existential_range_obligations']:
            alternatives=[face_index[(frame,ch)] for frame in range(60) for ch in guard['indices']]
            c.require(guard['operator'] in ('some_cell_ge','some_cell_le') and len(set(alternatives))==len(alternatives),'All existential alternatives, no chosen witness')
            for report in reports:
                r=next(r for r in report['existential_obligations'] if r['metric']==guard['metric'])
                c.require((r['operator'],r['original_bound'])==(guard['operator'],guard['bound']),'Original OR bound')
            obligations.append(dict(metric=guard['metric'],operator=guard['operator'],bound_exact=str(D(guard['bound'])),candidate_primitive_indices=alternatives,future_witness_selected=False))
        rhs=[]
        for v,lo,hi in zip(values,lower,upper):rhs.extend([hi-D(v),D(v)-lo])
    c.require(len(primitive)==5985 and len(rhs)==11970 and len(obligations)==7 and len(floor_links)==1440,'Complete primitive and conjunctive counts')
    budget();A=np.asarray(responses,dtype=np.float64);C=np.empty((11970,20),dtype=np.float64);C[0::2]=A;C[1::2]=-A
    norms=np.asarray(spec['unit_direction_norms']);G=np.asarray(manifest['current20_Gram'])/np.outer(norms,norms)
    c.require(G.shape==(20,20) and np.max(np.abs(np.diag(G)-1))<1e-12,'Original unit parameter Gram, no weight selected')
    c.require(np.max(np.abs(G-G.T))<1e-12 and np.isfinite(A).all(),'Symmetric Gram and finite compiled responses')
    eigen=np.linalg.eigvalsh(G);singular=np.linalg.svd(plus/np.asarray([r['original_native_cap'] for r in native])[:,None],compute_uv=False)
    c.require(eigen[0]>-1e-10,'Original Gram positive semidefinite within arithmetic tolerance')
    ties=[r['metric'] for r in base['native_rows'] if r['branch'].get('unique_active') is False]
    kinks=[r['metric'] for r in base['native_rows'] if r['branch'].get('at_abs_kink')]
    axis=[];failed=np.asarray([not r['currently_passed'] for r in native]);passed=~failed
    for j,m in enumerate(spec['current20_basis_order']):
        axis.append(dict(index=j,metric=m,orientations=[dict(orientation=sign,failed_decrease=int(np.sum((sign*plus[:,j]<0)&failed)),failed_increase=int(np.sum((sign*plus[:,j]>0)&failed)),passing_increase=int(np.sum((sign*plus[:,j]>0)&passed))) for sign in (1,-1)],selected=False))
    model=save('primitive_affine_contract_v1.json',dict(status='PREPARED_SURROGATE_ONLY_NOT_SOLVED',direction_order=spec['current20_basis_order'],
        primitive_rows=primitive,conjunctive_side_order='upper,+response then lower,-response for each primitive',conjunctive_rhs_exact=[str(v) for v in rhs],
        original1440_floor_links=floor_links,existential_obligations=obligations,canonical42_original_direct_guards=contract['canonical42_direct_native_predicates'],
        native173_original_direct_guards=native,retained_two_local_targets=contract['existing_two_measured_passing_no_worsening_targets_retained'],
        scientific_tolerance=0,finite_acceptance_requires_original_direct_native_173_42_1440_and_upper=True,
        energy_linearization_is_a_specified_affine_surrogate_not_finite_nonlinear_safety=True,no_radius_or_witness_selected=True))
    with (OUT/'complete_response_arrays_v1.npz').open('xb') as f:
        np.savez(f,native_plus=plus,native_minus=minus,primitive_base=np.asarray(values),primitive_response=A,conjunctive_matrix=C,
            conjunctive_rhs=np.asarray([float(v) for v in rhs]),unit_parameter_Gram=G)
        f.flush();os.fsync(f.fileno())
    arrays=c.snapshot(NS+'/complete_response_arrays_v1.npz')['binding']
    future=save('prospective_CPU_feasibility_scope_v1.json',dict(status='PREPARED_SCOPE_ONLY_NO_SOLVER_RUN',model_binding=model,arrays_binding=arrays,
        worker_seconds=90,parent_seconds=110,RSS_bytes=2<<30,maximum_LP_calls=2,per_LP_seconds=25,automatic_retries=0,
        first_stage='Zero-objective feasibility of all11970 conjunctive affine sides in original20 free coefficients. No QP or norm minimization. Solver numeric settings must be frozen before any run; scientific thresholds remain zero.',
        feasible_review='Independently recompute every conjunctive residual with exact original-bound strings and Decimal coefficient interpretation; check all seven existential groups over all13680 alternatives. A failing OR is INCONCLUSIVE, never full infeasibility. No witness preselection or automatic alternative search.',
        infeasible_review='At most one optional Farkas-certificate LP in same budget. Floating dual residual is not proof. Exact rational reconstruction, nonnegative multiplier check and exact cancellation plus negative RHS are required before any mathematical certificate claim; otherwise numerical INFEASIBLE_UNCERTIFIED.',
        limits='Only prepared affine surrogate in this twenty-direction span. No conclusion of nonlinear infeasibility, finite safety or quality gain. No Big-M without coefficient bounds. No radius inferred from old candidate errors.',
        solver_executor_implemented=False,LP_calls_this_turn=0,coefficient_or_sign_or_weight_or_margin_selected=False,
        new_parameter_point_materialization=False,automatic_GPU_or_training=False))
    report=dict(status=STATUS,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,native_shape=[173,20],known28_adjoint_checks=560,
        complete_original_order=True,original_native_quality_passed=147,native_quality_total=173,full_parameter_covectors_still28=True,
        residuals=residuals,native_plus_minus_max_oddness=float(np.max(np.abs(plus+minus))),native_tie_metrics=ties,native_abs_kink_metrics=kinks,
        peak_near_identity_count=sum(r['near_identity_norm_slope_not_admitted'] for r in base['peak_transitions']),
        primitive_rows=5985,conjunctive_sides=11970,OR_groups=7,OR_alternatives=sum(len(r['candidate_primitive_indices']) for r in obligations),
        original1440_floors_retained=True,Gram_eigenvalues=eigen.tolist(),native_cap_scaled_singular_values_for_diagnostics_only=singular.tolist(),
        diagnostic_rank_relative_cutoffs={str(t):int(np.sum(singular>singular[0]*t)) for t in (1e-8,1e-10,1e-12)},
        every_original_axis_both_signs_recorded_without_selection=axis,model_binding=model,arrays_binding=arrays,future_scope_binding=future,
        new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_solves=0,new_updates=0,training_authorized=False,
        no_feasibility_or_finite_quality_claim=True,paper_files_edited=False)
    c.require(report['OR_alternatives']==13680,'All original existential cells covered')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report['CPU_seconds']=time.monotonic()-began;report['CPU_peak_RSS_bytes']=peak
    print(json.dumps(dict(status=STATUS,binding=save('CPU_review_v1.json',report))),flush=True)
def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One CPU audit, no retry')
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce))
    unused,jobs,closer,support=c.helpers();job=proc=cleanup=construction=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'Original CPU parent110sec/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(r['rss_bytes'] for r in members.values())<2<<30,'Original single CPU worker/RSS')
    try:
        from assets.worker_platform_cache_e390_v1 import collect
        save('platform_metadata_v1.json',dict(actual_metadata=collect()));budget()
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E394_NONCE=nonce),stdout=out,stderr=err,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_review_v1.json')['status']==STATUS,'Complete CPU scientific audit')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    outcome=dict(status='PASS_E394_CPU_AUDIT_AND_RESOURCES_CLOSED' if not errors else 'E394_CPU_STOP_NO_RETRY',errors=errors,owned_cleanup=cleanup,
        parent_seconds=time.monotonic()-began,new_GPU_calls=0,new_solves=0,new_updates=0,automatic_retries=0)
    print(json.dumps(dict(status=outcome['status'],binding=save('CPU_outcome_v1.json',outcome),errors=errors)),flush=True)
    return int(bool(errors))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
    else:raise SystemExit('Use --prepare, --run or --worker')
