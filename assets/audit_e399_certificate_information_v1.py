# -*- coding: utf-8 -*-
"""Bounded CPU support-identity and derivative-information audit; no new VJP."""
from pathlib import Path
from fractions import Fraction as F
import ast,hashlib,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/audit_e399_certificate_information_v1.py';HELPER='assets/covector_support_e399_v1.py'
NS='logs/e399_certificate_information_20261018';OUT=ROOT/NS
PRE='logs/e398_amplitude_lower_structure_20261018_r2/'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded JSON')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator))
def unpack(v):return F(int(v['numerator']),int(v['denominator']))
def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh bounded information audit')
    prior=read(PRE+'execution_summary_20261018_v1.json');reqb=prior['next_CPU_information_scope_binding'];c.require(c.snapshot(reqb['path'])['binding']==reqb,'Accepted CPU information scope')
    req=read(reqb['path']);old=read(PRE+'CPU_plan_v1.json')
    paths=dict(prior=PRE+'execution_summary_20261018_v1.json',scope=reqb['path'],spec=req['existing28_spec_binding']['path'],
        model=req['original_model_binding']['path'],certificate=req['original_fixed_certificate_binding']['path'],chain=req['current_chain_transport_binding']['path'],
        contract=old['inputs']['contract']['binding']['path'],registry=old['inputs']['registry']['binding']['path'],
        manifest='logs/e370_all_jerk_preparation_20261018/fixed48_current20_and_recovered28_information_v1.json',
        map_authority='logs/e374_current28_candidate_20261018/materialization_plan_v1.json',
        original_numeric='logs/e380_one_direction_preparation_20261018_v3/protocol_v1.json')
    for b in (req['existing28_spec_binding'],req['original_model_binding'],req['original_fixed_certificate_binding'],req['current_chain_transport_binding']):c.require(c.snapshot(b['path'])['binding']==b,'Exact current evidence')
    for entry in read(paths['registry'])['original_column_reports']:
        b=entry['binding'];c.require(c.snapshot(b['path'])['binding']==b,'Original real projected report');paths['report%02d'%entry['index']]=b['path']
    for row in old['sources']+old['protected']:c.verify(row)
    for path in (SOURCE,HELPER):ast.parse((ROOT/path).read_bytes())
    OUT.mkdir();b=save('CPU_plan_v1.json',dict(status='FROZEN_E399_FORMAL_SUPPORT_INFORMATION_AUDIT_NO_VJP',
        inputs={k:c.snapshot(v) for k,v in paths.items()},sources=[c.snapshot(x) for x in dict.fromkeys([SOURCE,HELPER]+list(c.HELPERS))],protected=old['protected'],
        worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=32<<20,automatic_retries=0,direct_human_reply='按方案继续推进主线',
        scope=req['scope'],method='Exact formal mean-square support atoms; pairwise squared SO3 distances; facial population variance pair-difference identity. Sparse rational elimination against original20 raw scalar rows, check all28 recovery formulas. Formal nonmembership means no recovery under these audited universal identities, not full parameter-space independence. Preserve actual21 fixed certificate and all20 observed projected responses.',
        raw_large_maps='Verify archived bindings plus current file identity only; do not reread25GB or claim new full-map SHA verification.',
        actual_LP_calls=0,new_GPU_calls=0,new_model_calls=0,new_VJPs=0,new_network_derivatives=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,
        training_authorized=False,sealed_holdout_authorized=False))
    print(json.dumps(dict(status='PASS_E399_INPUTS_AND_FORMAL_IDENTITY_SCOPE_FROZEN',binding=b)),flush=True)
def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E399_NONCE')==token['nonce'],'Original owned CPU information worker')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import psutil
    from assets.covector_support_e399_v1 import known_features,primitive_features,build_basis,reduce_row,add_scaled
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90sec/2GiB/STOP')
        c.require(not any(n.split('.')[0] in ('numpy','scipy','torch','models','datasets','trainers') for n in sys.modules),'No model/framework/solver import')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<32<<20,'Output32MiB')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    get=lambda k:read(plan['inputs'][k]['binding']['path'])
    spec=get('spec');manifest=get('manifest');model=get('model');certificate=get('certificate');contract=get('contract');numeric=get('original_numeric')
    native={r['metric']:r for r in contract['native_guard_rows']};metrics=manifest['current28_metrics'];reports=[get('report%02d'%j) for j in range(20)]
    c.require(metrics==spec['metric_order'] and metrics[:20]==spec['current20_basis_order'] and manifest['recovery28_from_current20']==spec['recovery28_from_current20']
        and manifest['current_gradient_anchor_hash']==spec['anchor_hash'],'Original raw/native order, recovery and anchor')
    layout=manifest['named_layout'];position=0
    for row in layout:c.require(row['offset']==position and row['count']==math.prod(row['shape']),'Original named contiguous layout');position+=row['count']
    c.require(len(layout)==552 and position==156042224,'Full parameter layout count')
    authority=get('map_authority')['big_files'][:20];maps=[]
    for row,m in zip(authority,manifest['current20_maps']):
        budget();c.require(row['binding']==m['binding'] and c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Original map binding/current identity; content not reread')
        maps.append(dict(binding=row['binding'],identity_unchanged=True,new_full_SHA_read=False))
    originals=[known_features(m,native) for m in metrics[:20]];basis=build_basis(originals,budget);c.require(len(basis)==20,'Twenty independent rows in audited formal scalar identity system')
    recovery=[]
    for i,m in enumerate(metrics):
        budget();row=known_features(m,native);res,coeff=reduce_row(row,basis,20);c.require(not res,'All28 original information rows exactly recovered in formal support algebra')
        error=max(abs(float(v)-manifest['recovery28_from_current20'][i][j]) for j,v in enumerate(coeff));c.require(error<1e-12,'Original archived Float64 recovery agrees with exact support ratios')
        recovery.append(dict(metric=m,original_index=i,exact_raw20_support_coordinates=[pack(v) for v in coeff],maximum_archive_coordinate_abs_error=error,
            representation='Raw energy for index0, MSE for others; native chain factor separately retained',native_chain_factor=spec['native_chain_factors'][i]))
    known_adjoint_count=0
    for j,report in enumerate(reports):
        index={r['metric']:r for r in report['native_rows']}
        for k,m in enumerate(metrics):
            observed=index[m]['plus_unit_direction_derivative'];want=spec['expected_native_adjoint_response'][k][j]
            c.require(abs(observed-want)<=numeric['adjoint_abs_tolerance']+numeric['adjoint_rel_tolerance']*abs(want),'Original560 native adjoints retained');known_adjoint_count+=1
    aggregate={};recoverable=0;targets=[];known_coeff=[F(0)]*20;exact_projected=[F(0)]*20;float_projected=[F(0)]*20;terms=[]
    selected=certificate['original_side_indices'];multipliers=[unpack(v) for v in certificate['multipliers']]
    for side,y in zip(selected,multipliers):
        budget();row=model['primitive_rows'][side//2];sign=1 if side%2==0 else -1;features=primitive_features(row,native);res,coeff=reduce_row(features,basis,20)
        if not res:
            recoverable+=1
            known_coeff=[a+y*sign*b for a,b in zip(known_coeff,coeff)]
        add_scaled(aggregate,features,y*sign)
        slopes=[]
        for report in reports:
            if row['family']=='amplitude_energy':s=report['amplitude_energy_primitives'][row['key']]['slope']
            elif row['family']=='MSE':s=next(r['plus_unit_direction_derivative'] for r in report['native_rows'] if r['metric']==row['key'])
            else:
                t=row['lineage'];s=next(r['energy_plus_derivative'] for r in report['peak_transitions'] if (r['frame_to'],r['joint_index'])==(t['frame_to'],t['joint_index']))
            slopes.append(F(float(s)))
        machine=float(y*sign);rounded=F(machine)
        for j,s in enumerate(slopes):exact_projected[j]+=y*sign*s;float_projected[j]+=rounded*s
        sample=[dict(atom=list(k),coefficient=pack(res[k])) for k in sorted(res)[:3]]
        targets.append(dict(original_side_index=side,key=row['key'],family=row['family'],native_metric=row['lineage'].get('native',row['key']),
            exactly_recoverable_under_audited_identities=not res,raw20_coordinates=[pack(v) for v in coeff] if not res else None,
            formal_remaining_atom_count=len(res),formal_remaining_atom_sample=sample,
            not_a_proof_of_actual_parameter_independence_or_minimum_VJP_count=True))
        terms.append(dict(original_side_index=side,primitive_index=side//2,key=row['key'],family=row['family'],sign=sign,
            exact_certificate_multiplier=pack(y),actual_signed_Float64_scalar_coefficient=machine,
            exact_machine_coefficient_rounding_difference=pack(rounded-sign*y),original20_primitive_response=[float(v) for v in slopes],
            physical_primitive_lineage=row['lineage']))
    remainder,aggregate_coeff=reduce_row(aggregate,basis,20)
    c.require(recoverable==5 and all(v==0 for v in exact_projected) and bool(remainder),'Five certified recoveries, exact projected cancellation, formal aggregate recovery unresolved')
    h=hashlib.sha256()
    for key in sorted(remainder):
        h.update((json.dumps(list(key),separators=(',',':'))+'='+str(remainder[key].numerator)+'/'+str(remainder[key].denominator)+'\n').encode('ascii'))
    audit=save('exact_support_recovery_and_information_review_v1.json',dict(status='PASS_E399_EXACT_SUPPORT_RECOVERY_AND_PROJECTED_INFORMATION_AUDIT',
        formal_scalar_rank=20,current20_direct_maps=20,current28_information_rows=28,analytic_recovered_rows=8,
        all28_exact_support_recoveries=recovery,known560_adjoint_checks=known_adjoint_count,original_named_parameter_count=552,original_parameter_coordinates=156042224,
        original20_map_identity_observations=maps,raw_map_contents_rehashed_this_run=False,
        certificate21_target_rows=targets,certified_recoverable_target_count=5,no_certified_recovery_under_audited_identities_count=16,
        known_recoverable_part_raw20_covector_coordinates=[pack(v) for v in known_coeff],informational_covector_coordinates_not_a_new_parameter_direction=True,
        aggregate_formal_remainder_nonzero_atom_count=len(remainder),aggregate_formal_remainder_SHA256=h.hexdigest(),
        aggregate_formal_remainder_sample=[dict(atom=list(k),coefficient=pack(remainder[k])) for k in sorted(remainder)[:5]],
        formal_nonmembership_is_not_full_parameter_gradient_independence=True,full_parameter_aggregate_norm_and_orthogonal_part_remain_unknown=True,
        existing20_actual_projected_sum_exact=[pack(v) for v in exact_projected],
        all21_full_gradients_not_required_separately_and_no_16_VJP_lower_bound_claim=True))
    composite=save('prospective_single_composite_VJP_math_packet_v1.json',dict(status='MATH_AND_INPUT_PACKET_ONLY_NOT_AN_EXECUTABLE_GPU_PROTOCOL',
        original_model_binding=plan['inputs']['model']['binding'],original_certificate_binding=plan['inputs']['certificate']['binding'],original_anchor_hash=spec['anchor_hash'],
        primitive_terms=terms,scalar_definition='S(theta)=sum_j actual_signed_Float64_scalar_coefficient_j * primitive_j(Y_E346(theta)); constants omitted because they have zero parameter derivative. Use original complete forward-condition/generated-history reference and unchanged GT/statistics.',
        native_abs_or_max_derivatives_not_substituted_for_primitive_energy_derivatives=True,
        exact_rational_certificate_weights_projected_expectation_is_zero=True,
        actual_rounded_coefficient_projected_expectation_exact=[pack(v) for v in float_projected],
        actual_rounded_coefficient_projected_expectation_float=[float(v) for v in float_projected],
        expectation_uses_original20_actual_unit_direction_JVPs=True,rounding_residual_not_zero_filled=True,
        prospective_checks=['Same original E346 anchor, thirteen primal arrays and three live internal prefixes; physical scalar matches an independent CPU computation.',
            'CPU compute the single aggregate output cotangent first and pair with all20 saved JVPs; no new network acquisition at this stage.',
            'A later separately bounded full-reference VJP should produce one aggregate covector with552 named tensors/156042224 coordinates; compare all20 adjoints to actual rounded-coefficient expectations.',
            'Only after actual adjoint/state/resource admission may a separately scoped Gram projection/norm audit assess an out-of-span component; do not generate a direction or claim feasibility now.',
            'Any eventual new direction must reacquire its complete173 and atomic responses; finite quality remains original173/42/1440/OR gates.'],
        one_combined_VJP_not_one_field_evaluation=True,actual_GPU_runtime_memory_and_replay_cost_unknown=True,
        original_parameter_coordinate_count=156042224,prospective_Float64_map_bytes=1248337792,
        GPU_executor_implemented=False,GPU_budget_authorized=False,GPU_startup_checks_passed=False,
        new_VJPs=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,training_authorized=False))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_E399_BOUNDED_CPU_INFORMATION_AUDIT_COMPLETED',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,
        exact_support_information_binding=audit,prospective_composite_math_packet_binding=composite,
        current28_information_rows=28,direct_parameter_maps=20,analytic_recoveries=8,certificate_target_rows=21,certified_recoverable=5,not_certified_under_checked_identities=16,
        aggregate_formal_recovery_not_established=True,actual_full_parameter_aggregate_unknown=True,all20_projected_actual_certificate_sums_exact_zero=True,
        actual_machine_coefficients_expectation_max_abs=max(abs(float(v)) for v in float_projected),
        no_new_parameter_direction_or_full_map_materialized=True,actual_LP_calls=0,new_VJPs=0,new_GPU_calls=0,new_network_derivatives=0,new_parameter_points=0,new_updates=0,
        original_quality='147/173',training_authorized=False,paper_files_edited=False)
    print(json.dumps(dict(status=report['status'],binding=save('CPU_review_v1.json',report))),flush=True)
def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One bounded information review, no retry')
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
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E399_NONCE=nonce),stdout=out,stderr=err,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_review_v1.json')['status']=='PASS_E399_BOUNDED_CPU_INFORMATION_AUDIT_COMPLETED','Actual bounded information review complete')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    outcome=dict(status='PASS_E399_CPU_INFORMATION_AND_RESOURCES_CLOSED' if not errors else 'E399_CPU_STOP_NO_RETRY',errors=errors,owned_cleanup=cleanup,
        parent_seconds=time.monotonic()-began,new_VJPs=0,new_GPU_calls=0,new_updates=0,automatic_retries=0)
    print(json.dumps(dict(status=outcome['status'],binding=save('CPU_outcome_v1.json',outcome),errors=errors)),flush=True)
    return int(bool(errors))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
    else:raise SystemExit('Use --prepare, --run or --worker')
