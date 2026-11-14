# -*- coding: utf-8 -*-
"""Exact22-term information audit against20 raw maps plus the acquired composite."""
from pathlib import Path
from fractions import Fraction as F
import ast,hashlib,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.covector_support_e399_v1 import known_features,primitive_features,reduce_row,add_scaled
SOURCE='assets/audit_e411_certificate22_information_v1.py'
NS='logs/e411_certificate22_information_20261018';OUT=ROOT/NS
PRE='logs/e410_retained_screen21_20261018_r2/'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded JSON')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator))
def unpack(v):return F(int(v['numerator']),int(v['denominator']))

def build_basis(rows,check):
    width=len(rows);basis=[]
    for i,original in enumerate(rows):
        check();remaining,coeff=reduce_row(original,basis,width)
        if not remaining:continue
        pivot=min(remaining);scale=remaining[pivot];normal={key:value/scale for key,value in remaining.items()};comb=[-value/scale for value in coeff];comb[i]+=1/scale
        basis.append((pivot,normal,comb))
    return basis

def membership(row,basis,known):
    remaining,coeff=reduce_row(row,basis,len(known))
    if not remaining:return dict(recoverable=True,coordinates=[pack(v) for v in coeff],formal_remainder_atoms=0)
    atom=min(remaining);functional={atom:F(1)}
    # Pull back one remaining-coordinate functional through sparse elimination.
    # This produces an explicit at-most22-atom witness, not a rank heuristic.
    for pivot,normal,unused in reversed(basis):
        value=sum((weight*normal.get(key,F(0)) for key,weight in functional.items()),F(0))
        if value:
            updated=functional.get(pivot,F(0))-value
            if updated:functional[pivot]=updated
            elif pivot in functional:del functional[pivot]
    evaluate=lambda target:sum((weight*target.get(key,F(0)) for key,weight in functional.items()),F(0))
    c.require(all(evaluate(old)==0 for old in known) and evaluate(row)==remaining[atom]!=0,'Explicit functional annihilates all acquired formal rows and detects this target')
    h=hashlib.sha256()
    for key in sorted(remaining):h.update((json.dumps(list(key),separators=(',',':'))+'='+str(remaining[key].numerator)+'/'+str(remaining[key].denominator)+'\n').encode('ascii'))
    return dict(recoverable=False,coordinates=None,formal_remainder_atoms=len(remaining),formal_remainder_sha256=h.hexdigest(),witness=dict(terms=[dict(atom=list(key),coefficient=pack(value)) for key,value in sorted(functional.items())],target_value=pack(remaining[atom])),formal_nonmembership_is_not_parameter_Jacobian_independence=True)

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh bounded22-term information audit')
    previous=read(PRE+'execution_summary_20261018_v1.json');binding=previous['next_CPU_scope_binding'];c.require(c.snapshot(binding['path'])['binding']==binding,'Accepted read-only information scope');scope=read(binding['path'])
    for key,value in scope.items():
        if key.endswith('_binding') and isinstance(value,dict):c.require(c.snapshot(value['path'])['binding']==value,'Accepted original evidence binding: '+key)
    old=read('logs/e399_certificate_information_20261018/CPU_plan_v1.json');recent=read('logs/e409_complete_affine21_20261018/CPU_plan_v1.json')
    paths=dict(prior=PRE+'execution_summary_20261018_v1.json',scope=binding['path'],model=scope['original21_model_binding']['path'],arrays=scope['original21_arrays_binding']['path'],registry=scope['admitted21_registry_binding']['path'],certificate=scope['new_exact_certificate_binding']['path'],independent_conflict=scope['independent_conflict_binding']['path'],old_certificate=scope['previous20_exact_certificate_binding']['path'],manifest=scope['previous_parameter_information_manifest_binding']['path'],structure398=scope['previous_E398_structural_result_binding']['path'],old_seed=scope['old_composite_output_seed_binding']['path'],old_packet='logs/e399_certificate_information_20261018/prospective_single_composite_VJP_math_packet_v1.json',spec=old['inputs']['spec']['binding']['path'],map_authority=old['inputs']['map_authority']['binding']['path'],all21_map_authority='logs/e407_stable_native_reference_20261018_r2/CPU_plan_v1.json',stable28='logs/e407_stable_native_reference_20261018_r2/CPU_review_v1.json',old_raw21_scope='logs/e407_stable_native_reference_20261018_r2/execution_summary_20261018_v1.json')
    packet=read(paths['old_packet']);c.require(packet['original_model_binding']==read(paths['model'])['original20_model_binding'],'Old acquired composite scalar refers to the same original primitives')
    for row in old['sources']+recent['protected']:c.verify(row)
    ast.parse((ROOT/SOURCE).read_bytes());OUT.mkdir()
    plan=save('CPU_plan_v1.json',dict(status='FROZEN_E411_FORMAL21_BASIS22_CERTIFICATE_AUDIT',inputs={key:c.snapshot(path) for key,path in paths.items()},sources=[c.snapshot(path) for path in dict.fromkeys([SOURCE,'assets/covector_support_e399_v1.py','assets/finalize_e399_certificate_information_v1.py','assets/finalize_e400_composite_output_v1.py']+list(c.HELPERS))],protected=recent['protected'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=32<<20,maximum_LP_calls=0,full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,automatic_retries=0,training_authorized=False,method='Sparse exact universal scalar identities using all20 raw scalar supports plus the acquired composite with its actual Float64 weights. Explicit annihilating functionals prove formal nonmembership only. Never infer actual parameter-gradient independence or a minimum VJP count.'))
    print(json.dumps(dict(status='READY_E411_CPU90_INFORMATION_ONLY',binding=plan)),flush=True)

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E411_NONCE')==token['nonce'],'Owned exact information audit')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90/2GiB/STOP')
        c.require(not any(name.split('.')[0] in ('numpy','scipy','torch','models','datasets','trainers') for name in sys.modules),'No framework,AD,solver or model import')
        c.require(sum(path.stat().st_size for path in OUT.iterdir() if path.is_file())<32<<20,'Output32MiB')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    get=lambda key:read(plan['inputs'][key]['binding']['path'])
    model=get('model');registry=get('registry');certificate=get('certificate');manifest=get('manifest');spec=get('spec');old_packet=get('old_packet');native={row['metric']:row for row in model['native173_original_direct_guards']}
    c.require(len(certificate['original_side_indices'])==22 and registry['direction_indices']==list(range(21)) and spec['metric_order']==manifest['current28_metrics'] and spec['anchor_hash']==manifest['current_gradient_anchor_hash'],'Actual22-term certificate,21-direction registry and original anchor')
    authority=get('map_authority')['big_files'][:20];extra=get('all21_map_authority')['parameter_maps'][0];map_observations=[]
    c.require(extra['binding']==registry['new_direction']['source_gradient_binding'],'Previously acquired composite parameter map identity')
    for i,row in enumerate(authority+[extra]):
        budget();c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Archived large parameter map identity only; no full content read')
        if i<20:c.require(row['binding']==manifest['current20_maps'][i]['binding'],'Original20 raw map order and fixed SHA provenance')
        map_observations.append(dict(binding=row['binding'],identity_unchanged=True,new_full_SHA_read=False))
    layout=manifest['named_layout'];c.require(len(layout)==552 and sum(row['count'] for row in layout)==156042224,'Original parameter-layout scope')
    originals=[known_features(metric,native) for metric in manifest['current28_metrics'][:20]];basis20=build_basis(originals,budget);c.require(len(basis20)==20,'Original20 exact formal rank')
    old_composite={}
    for term in old_packet['primitive_terms']:
        budget();row=model['primitive_rows'][term['primitive_index']];c.require(row['key']==term['key'] and row['family']==term['family'],'Actual old composite primitive identity')
        add_scaled(old_composite,primitive_features(row,native),F(term['actual_signed_Float64_scalar_coefficient']))
    acquired=originals+[old_composite];basis21=build_basis(acquired,budget)
    c.require(len(basis21) in (20,21),'Formal scalar rank; never parameter-gradient rank')
    old_recovery=membership(old_composite,basis21,acquired);c.require(old_recovery['recoverable'],'Acquired21st scalar is included in the coverage basis')
    all28=[]
    for i,metric in enumerate(manifest['current28_metrics']):
        budget();target=known_features(metric,native);remaining,coords=reduce_row(target,basis20,20);c.require(not remaining,'All28 raw-support recipes retained')
        c.require(max(abs(float(value)-manifest['recovery28_from_current20'][i][j]) for j,value in enumerate(coords))<1e-12,'Archived raw20-to28 formula agrees')
        all28.append(dict(metric=metric,raw20_coordinates=[pack(value) for value in coords],native_chain_factor=spec['native_chain_factors'][i]))
    from assets.finalize_e400_composite_output_v1 import arrays
    data=arrays(plan['inputs']['arrays']['binding']['path']);A=data['primitive_response'][1];C=data['conjunctive_matrix'][1]
    c.require(data['primitive_response'][0]==(5985,21) and data['conjunctive_matrix'][0]==(11970,21),'Admitted21 actual projected response columns')
    targets=[];terms=[];aggregate_exact={};aggregate_machine={};exact=[F(0)]*21;machine=[F(0)]*21
    for side,y_raw in zip(certificate['original_side_indices'],certificate['multipliers']):
        budget();y=unpack(y_raw);sign=1 if side%2==0 else -1;row=model['primitive_rows'][side//2];features=primitive_features(row,native)
        remaining20,coords20=reduce_row(features,basis20,20);covered=membership(features,basis21,acquired);coefficient=float(sign*y);rounded=F(coefficient)
        add_scaled(aggregate_exact,features,sign*y);add_scaled(aggregate_machine,features,rounded)
        slopes=[A[row['index']*21+j] for j in range(21)]
        for j,value in enumerate(slopes):c.require(F(C[side*21+j])==sign*F(value),'Selected side/primitive response sign');exact[j]+=y*sign*F(value);machine[j]+=rounded*F(value)
        targets.append(dict(original_side_index=side,key=row['key'],family=row['family'],recoverable_from_raw20=not remaining20,coverage_with_acquired21=covered,new_information_from_acquired_composite=(bool(remaining20) and covered['recoverable'])))
        terms.append(dict(original_side_index=side,primitive_index=row['index'],key=row['key'],family=row['family'],sign=sign,exact_certificate_multiplier=y_raw,actual_signed_Float64_scalar_coefficient=coefficient,exact_machine_coefficient_rounding_difference=pack(rounded-sign*y),original21_primitive_response=slopes,physical_primitive_lineage=row['lineage']))
    c.require(all(value==0 for value in exact),'All21 exact certificate projections cancel')
    exact_coverage=membership(aggregate_exact,basis21,acquired);machine_coverage=membership(aggregate_machine,basis21,acquired)
    covered20=sum(row['recoverable_from_raw20'] for row in targets);covered21=sum(row['coverage_with_acquired21']['recoverable'] for row in targets)
    stable=get('stable28');c.require(stable['all_original28_passed'] and stable['native28_passed']==28,'Current stable-reference28 pairing result retained; do not use old unstable targets')
    audit=save('formal21_basis_certificate22_information_v1.json',dict(status='COMPLETE_E411_EXACT_FORMAL_COVERAGE_AUDIT_NOT_PARAMETER_INDEPENDENCE',formal_scalar_rank=len(basis21),direct_parameter_maps=21,original20_raw_maps=20,one_actual_machine_weight_composite_map=1,native_recovery_rows=28,analytic_recovery_rows=8,all28_raw_support_recipes=all28,large_map_identity_observations=map_observations,large_maps_not_reread=True,old_composite_formal_recipe=old_recovery,certificate22_target_rows=targets,recoverable_from_raw20=covered20,recoverable_with_acquired21=covered21,not_formally_recovered_with21=22-covered21,exact_certificate_aggregate_coverage=exact_coverage,actual_machine_scalar_aggregate_coverage=machine_coverage,actual_parameter_gradient_norm_or_out_of_span_component_unknown=True,formal_nonmembership_not_parameter_Jacobian_independence=True,no_minimum_additional_VJP_count_claim=True,original21_exact_projected_certificate=[pack(v) for v in exact],actual_rounded_coefficient_projected_expectation_exact=[pack(v) for v in machine]))
    packet=save('prospective_certificate22_composite_math_packet_v1.json',dict(status='FROZEN_22_TERM_MATH_INPUTS_ONLY_NO_NEW_COTANGENT_OR_VJP',original_model_binding=plan['inputs']['model']['binding'],original_certificate_binding=plan['inputs']['certificate']['binding'],original_anchor_hash=spec['anchor_hash'],primitive_terms=terms,known_basis='Original20 raw scalars plus the actually acquired21st composite with actual Float64 scalar weights, not exact old Farkas coefficients.',scalar_definition='S_new(theta)=sum_i actual_signed_Float64_scalar_coefficient_i * physical_primitive_i(Y_E346(theta)); constants have zero derivative. Reuse original complete forward condition/generated histories and fixed GT/statistics.',actual_rounded_coefficient_projected_expectation_exact=[pack(v) for v in machine],actual_rounded_coefficient_projected_expectation_float=[float(v) for v in machine],expectation_uses_all21_actual_unit_direction_JVPs=True,exact_rational_certificate_projection_is_zero_in21_columns=True,machine_rounding_residual_not_zero_filled=True,native_abs_max_derivatives_not_substituted_for_primitive_energy=True,full_parameter_aggregate_and_norm_unknown=True,prospective_checks=['First construct the single22-term output cotangent on saved CPU outputs and independently check all11520 coordinates and all21 genuine saved JVP pairings. This needs a new separately scoped CPU output-only AD stage.','Do not request22 separate parameter VJPs from formal nonmembership. Only one possible aggregate VJP is a future candidate; actual parameter novelty could still vanish.','Any eventual full-reference VJP must use exact actual rounded-coefficient expectations and the stable parameter product construction established by E406/E407; archived BLAS near-zero expectations cannot be reused as strict references.','Any acquired new parameter covector needs measured cost,552-tensor/156042224-coordinate coverage,state/resource closure and separate same-anchor information admission before any new direction/point/solve or training.'],prospective_Float64_map_bytes=1248337792,GPU_executor_implemented=False,GPU_budget_authorized=False,CPU_output_cotangent_not_computed=True,new_VJPs=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,training_authorized=False))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();review=save('CPU_review_v1.json',dict(status='COMPLETE_E411_CPU22_INFORMATION_AUDIT_NO_NEW_DERIVATIVE',information_binding=audit,composite_math_packet_binding=packet,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,current_direct_parameter_maps=21,current_native_rows=28,formal_scalar_rank=len(basis21),certificate_terms=22,recoverable_from_raw20=covered20,recoverable_with_acquired21=covered21,not_formally_recovered_with21=22-covered21,exact_aggregate_formally_recovered=exact_coverage['recoverable'],actual_machine_aggregate_formally_recovered=machine_coverage['recoverable'],actual_machine_projected_max_abs=max(abs(float(value)) for value in machine),full_parameter_aggregate_unknown=True,original_quality='147/173',full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_LP_calls=0,new_parameter_points=0,new_updates=0,training_authorized=False))
    print(json.dumps(dict(binding=review,recoverable=covered21,total=22)),flush=True)

def run():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One bounded information audit,no retry');nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,automatic_retries=0))
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[]
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'CPU parent110/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(row['rss_bytes'] for row in members.values())<2<<30,'One CPU worker2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E411_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_review_v1.json')['status']=='COMPLETE_E411_CPU22_INFORMATION_AUDIT_NO_NEW_DERIVATIVE','Complete22-term information audit')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    outcome=save('CPU_outcome_v1.json',dict(status='PASS_E411_INFORMATION_AND_RESOURCES_CLOSED' if not errors else 'STOP_E411_INFORMATION_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,new_GPU_calls=0,new_AD_calls=0,new_LP_calls=0))
    print(json.dumps(dict(binding=outcome,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
