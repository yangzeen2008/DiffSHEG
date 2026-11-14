# coding: utf-8
"""Read-only23-term information audit including the actual eye-coordinate gap."""
from pathlib import Path
from fractions import Fraction as F
import collections
import json
import math
import os
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.covector_support_e399_v1 import known_features, primitive_features as prior_features, reduce_row, add_scaled
from assets.audit_e411_certificate22_information_v1 import build_basis, membership

SOURCE = 'assets/audit_e423_certificate23_information_v1.py'
NS = 'logs/e423_certificate23_information_20261018'
OUT = ROOT / NS
PRE = 'logs/e422_retained_screen22_20261018_r2/'


def read(path):
    return json.loads((ROOT/path).read_bytes())


def load(name):
    return read(NS+'/'+name)


def save(name, value):
    raw = (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    c.require(len(raw) < 24 << 20, 'Bounded information metadata')
    with (OUT/name).open('xb') as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def pack(value):
    return dict(numerator=str(value.numerator),denominator=str(value.denominator))


def unpack(value):
    return F(int(value['numerator']),int(value['denominator']))


def features(row, native):
    if row['family'] == 'raw_face':
        line = row['lineage']
        return {('R',line['frame'],line['channel_index']):F(1)}
    return prior_features(row,native)


def coordinate_partial(row, target, native):
    """Structural derivative at the single coordinate; no output or parameter AD."""
    line, family = row['lineage'], row['family']
    frame, channel = target['frame'], target['channel_index']
    if family == 'raw_face':
        return line['raw_expression_scale'] if (line['frame'],line['channel_index']) == (frame,channel) else 0.
    if family == 'transition_energy':
        return 0.
    if family == 'MSE':
        guard = native[row['key']]
        if guard['component'].startswith('gesture') or channel not in guard['group_indices']:
            return 0.
        c.require(not any(frame in stencil for stencil in guard['stencils']),
                  'Single-coordinate analytic audit must not silently omit a dependent MSE')
        return 0.
    c.require(family == 'amplitude_energy','Original four primitive families')
    guard = native[line['native']]
    if guard['amplitude_kind'].startswith('gesture'):
        return 0.
    ids = native['component_mse/face_reconstruction/full/'+guard['group']]['group_indices']
    c.require(frame < guard['span'][0] or frame >= guard['span'][1] or channel not in ids,
              'Single-coordinate analytic audit must not silently omit a dependent variance')
    return 0.


def prepare():
    c.framework_free()
    c.require(not OUT.exists(),'Fresh CPU23 information namespace')
    prior = read(PRE+'execution_summary_20261018_v1.json')
    scope_binding = prior['next_CPU_scope_binding']
    c.require(c.snapshot(scope_binding['path'])['binding'] == scope_binding,'Accepted read-only23 information scope')
    scope = read(scope_binding['path'])
    for key,value in scope.items():
        if key.endswith('_binding') and isinstance(value,dict):
            c.require(c.snapshot(value['path'])['binding'] == value,'Frozen accepted input: '+key)
    previous = read(PRE+'CPU_plan_v1.json')
    paths = dict(scope=scope_binding['path'],prior=PRE+'execution_summary_20261018_v1.json',
        model=scope['original22_model_binding']['path'],arrays=scope['original22_arrays_binding']['path'],
        registry=scope['admitted22_registry_binding']['path'],certificate=scope['new_exact_certificate_binding']['path'],
        conflict=scope['independent_conflict_binding']['path'],previous_certificate=scope['previous22_exact_certificate_binding']['path'],
        map_plan=scope['acquired22_parameter_maps_plan_binding']['path'],
        manifest=scope['original20_parameter_information_manifest_binding']['path'],
        spec='logs/e379_directional_response_feasibility_20261018_v2/archived_normals_and_adjoint_expectations_v1.json',
        old_packet='logs/e399_certificate_information_20261018/prospective_single_composite_VJP_math_packet_v1.json',
        new_packet='logs/e411_certificate22_information_20261018/prospective_certificate22_composite_math_packet_v1.json',
        old_seed='logs/e400_composite_output_cotangent_20261018/one_composite_output_cotangent_v1.npz',
        new_seed='logs/e412_certificate22_output_cotangent_20261018/one_composite_output_cotangent_v1.npz',
        normals='logs/e348_derivative_acquisition_20261018/E346_same_anchor20_output_normals_v1.npz',
        old_map_review='logs/e401_composite_vjp_preparation_20261018/author_review_v1.json',
        new_map_review='logs/e414_clock35_repair_20261018/author_review_v1.json',
        old_map_protocol='logs/e401_composite_vjp_preparation_20261018/protocol_v1.json',
        new_map_protocol='logs/e414_clock35_repair_20261018/protocol_v1.json')
    for row in previous['sources']+previous['protected']:
        c.verify(row)
    OUT.mkdir()
    plan = save('CPU_plan_v1.json',dict(status='FROZEN_E423_READ_ONLY_FORMAL22_AND_ACTUAL_OUTPUT_COORDINATE_AUDIT',
        inputs={key:c.snapshot(path) for key,path in paths.items()},
        sources=[c.snapshot(path) for path in dict.fromkeys([SOURCE,'assets/finalize_e423_certificate23_information_v1.py',
            'assets/covector_support_e399_v1.py','assets/audit_e411_certificate22_information_v1.py',
            'assets/finalize_e399_certificate_information_v1.py','assets/finalize_e400_composite_output_v1.py']+list(c.HELPERS))],
        protected=previous['protected'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2 << 30,
        output_bytes=32 << 20,full_parameter_map_reads=0,maximum_LP_calls=0,new_GPU_calls=0,
        new_network_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,
        new_updates=0,training_authorized=False,
        method='Audit20 raw supports plus2 actual Float64-weight composite scalars. Formal nonmembership is not parameter independence. Separately test the actual stored22 output covectors at the selected eye coordinate, derive the new scalar component structurally, and retain all measured22 eye responses. No parameter/Gram solve or new derivative.'))
    print(json.dumps(dict(status='READY_E423_CPU_INFORMATION_ONLY',binding=plan)),flush=True)


def worker():
    c.framework_free()
    began = time.monotonic()
    plan, token = load('CPU_plan_v1.json'), load('CPU_consumed_v1.json')
    c.require(os.getppid() == token['parent_pid'] and os.environ.get('E423_NONCE') == token['nonce'],'Original owned CPU information worker')
    map_plan = read(plan['inputs']['map_plan']['binding']['path'])
    forbidden = {str((ROOT/row['binding']['path']).resolve()).casefold() for row in map_plan['parameter_maps']}
    blocked = []
    def audit(event,args):
        if event == 'open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path = os.path.abspath(os.fsdecode(args[0])).casefold()
            if path in forbidden or path.endswith(('.bin','.pt','.pth','.tar')):
                blocked.append(path)
                raise RuntimeError('No parameter/model file opens in CPU information audit')
    sys.addaudithook(audit)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import psutil
    process, peak = psutil.Process(), 0
    def budget():
        nonlocal peak
        peak = max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began < 90 and peak < 2 << 30 and not (OUT/'STOP.json').exists(),'CPU90/2GiB/STOP')
        c.require(not any(name.split('.')[0] in ('numpy','scipy','torch','models','datasets','trainers')
                          for name in sys.modules),'No model/framework/AD/solver import')
        c.require(sum(path.stat().st_size for path in OUT.iterdir() if path.is_file()) < 32 << 20,'Metadata32MiB')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):
        c.verify(row,budget)
    get = lambda key:read(plan['inputs'][key]['binding']['path'])
    model, registry, certificate, manifest, spec = get('model'),get('registry'),get('certificate'),get('manifest'),get('spec')
    native = {row['metric']:row for row in model['native173_original_direct_guards']}
    c.require(len(certificate['multipliers']) == 23 and registry['direction_indices'] == list(range(22))
              and spec['metric_order'] == manifest['current28_metrics'],'Same actual23 certificate/22 directions/native28 contract')
    maps = map_plan['parameter_maps']
    c.require(len(maps) == 22 and len(map_plan['named_layout']) == 552
              and sum(row['count'] for row in map_plan['named_layout']) == 156042224,'Original full22 map layout')
    observations = []
    for row in maps:
        budget()
        c.require(c.identity(c.plain(ROOT/row['binding']['path'])) == row['identity'],'Original full-map identity, no content read')
        observations.append(dict(binding=row['binding'],identity_unchanged=True,new_full_SHA_read=False))
    c.require([row['binding'] for row in maps[1:21]] == [row['binding'] for row in manifest['current20_maps']],
              'All20 original raw map identities and order')
    from assets.finalize_e400_composite_output_v1 import arrays
    old_seed, new_seed = arrays(plan['inputs']['old_seed']['binding']['path']),arrays(plan['inputs']['new_seed']['binding']['path'])
    c.require(old_seed['original_anchor_committed'][1].tobytes() == new_seed['original_anchor_committed'][1].tobytes(),
              'Both actually acquired composite output seeds share original anchor')
    raw20 = [known_features(metric,native) for metric in manifest['current28_metrics'][:20]]
    basis20 = build_basis(raw20,budget)
    c.require(len(basis20) == 20,'Original formal20 rank')
    acquired = list(raw20)
    for packet_key,seed,map_row,review_key,protocol_key in [
            ('old_packet',old_seed,maps[21],'old_map_review','old_map_protocol'),
            ('new_packet',new_seed,maps[0],'new_map_review','new_map_protocol')]:
        packet, map_review, map_protocol = get(packet_key),get(review_key),get(protocol_key)
        c.require(map_review['gradient_map']['binding'] == map_row['binding']
                  and next(row['binding'] for row in map_protocol['materials'] if row['role'] == 'output_seed')
                  == plan['inputs']['old_seed' if packet_key == 'old_packet' else 'new_seed']['binding'],
                  'Actual acquired parameter map is bound to this output seed')
        coefficients = seed['actual_scalar_coefficients'][1]
        c.require(len(coefficients) == len(packet['primitive_terms']),'All actual stored scalar coefficients')
        aggregate = {}
        for term,stored in zip(packet['primitive_terms'],coefficients):
            row = model['primitive_rows'][term['primitive_index']]
            c.require(row['key'] == term['key'] and row['family'] == term['family']
                      and float(stored).hex() == float(term['actual_signed_Float64_scalar_coefficient']).hex(),
                      'Actual physical scalar recipe and rounded machine weight')
            add_scaled(aggregate,features(row,native),F(stored))
        acquired.append(aggregate)
    basis22 = build_basis(acquired,budget)
    c.require(len(basis22) == 22,'Formal22 scalar support rank only, not parameter-gradient rank')
    recovery = []
    for i,metric in enumerate(manifest['current28_metrics']):
        budget()
        remaining,coeff = reduce_row(known_features(metric,native),basis20,20)
        c.require(not remaining and max(abs(float(v)-manifest['recovery28_from_current20'][i][j])
                  for j,v in enumerate(coeff)) < 1e-12,'All native28 audited raw-support recipes retained')
        recovery.append(dict(metric=metric,raw20_coordinates=[pack(v) for v in coeff],native_chain_factor=spec['native_chain_factors'][i]))
    data = arrays(plan['inputs']['arrays']['binding']['path'])
    A,C = data['primitive_response'][1],data['conjunctive_matrix'][1]
    c.require(data['primitive_response'][0] == (5985,22) and data['conjunctive_matrix'][0] == (11970,22),'Actual full22 primitive/side arrays')
    terms, targets, exact_aggregate, machine_aggregate = [],[],{},{}
    exact, machine = [F(0) for _ in range(22)],[F(0) for _ in range(22)]
    for side,y_raw in zip(certificate['original_side_indices'],certificate['multipliers']):
        budget()
        y,sign,row = unpack(y_raw),1 if side%2 == 0 else -1,model['primitive_rows'][side//2]
        target = features(row,native)
        remaining,_ = reduce_row(target,basis20,20)
        cover = membership(target,basis22,acquired)
        coefficient = float(sign*y)
        rounded = F(coefficient)
        add_scaled(exact_aggregate,target,sign*y)
        add_scaled(machine_aggregate,target,rounded)
        slopes = list(A[row['index']*22:(row['index']+1)*22])
        for j,value in enumerate(slopes):
            c.require(F(C[side*22+j]) == sign*F(value),'Every actual selected primitive and side sign')
            exact[j] += sign*y*F(value)
            machine[j] += rounded*F(value)
        targets.append(dict(original_side_index=side,key=row['key'],family=row['family'],
            recoverable_from_raw20=not remaining,coverage_with_acquired22=cover))
        terms.append(dict(original_side_index=side,primitive_index=row['index'],key=row['key'],family=row['family'],
            sign=sign,exact_certificate_multiplier=y_raw,actual_signed_Float64_scalar_coefficient=coefficient,
            exact_machine_coefficient_rounding_difference=pack(rounded-sign*y),
            original22_primitive_response=slopes,physical_primitive_lineage=row['lineage']))
    c.require(all(value == 0 for value in exact),'Original23 certificate exactly annihilates all22 measured columns')
    exact_cover, machine_cover = membership(exact_aggregate,basis22,acquired),membership(machine_aggregate,basis22,acquired)
    raw_terms = [term for term in terms if term['family'] == 'raw_face']
    c.require(len(raw_terms) == 1,'Observed one raw-face protection term')
    face_term = raw_terms[0]
    face_row = model['primitive_rows'][face_term['primitive_index']]
    line = face_row['lineage']
    index = line['normalized_output_index']
    c.require(index == 1110 and (line['frame'],line['channel_index']) == (5,9)
              and line['channel_name'] == 'eyeBlinkRight','Actual selected original eye coordinate')
    bank = arrays(plan['inputs']['normals']['binding']['path'])['normals']
    c.require(bank[0] == (20,1,60,192) and old_seed['cotangent'][0] == new_seed['cotangent'][0] == (1,60,192),
              'Actual20 raw output normals and2 acquired output cotangents')
    known_coordinate = [bank[1][j*11520+index] for j in spec['permutation_archive_rows_to_current20']]
    known_coordinate += [old_seed['cotangent'][1][index],new_seed['cotangent'][1][index]]
    c.require(len(known_coordinate) == 22 and all(value == 0 for value in known_coordinate),
              'Exact actual22 output-coordinate blind spot, not only formal atom names')
    partials = [coordinate_partial(model['primitive_rows'][term['primitive_index']],line,native) for term in terms]
    c.require(sum(value != 0 for value in partials) == 1,'Only the raw-coordinate term depends on this output coordinate')
    exact_coordinate = sum((F(term['actual_signed_Float64_scalar_coefficient'])*F(value)
                            for term,value in zip(terms,partials)),F(0))
    c.require(exact_coordinate != 0 and float(exact_coordinate) != 0,'Analytic new aggregate output component is nonzero')
    formal_atom = ('R',line['frame'],line['channel_index'])
    c.require(all(row.get(formal_atom,F(0)) == 0 for row in acquired)
              and exact_aggregate[formal_atom] != 0 and machine_aggregate[formal_atom] != 0,
              'Simple formal raw-coordinate annihilator detects both aggregate definitions')
    floors = [row for row in model['original1440_floor_links'] if row['primitive_index'] == face_row['index']]
    c.require(len(floors) == 1 and not exact_cover['recoverable'] and not machine_cover['recoverable'],
              'Original physical floor retained; both aggregate formal recovery gaps')
    eye_slopes = list(A[face_row['index']*22:(face_row['index']+1)*22])
    eye = save('actual_eye_coordinate_information_gap_v1.json',dict(
        status='EXACT_ACTUAL22_OUTPUT_COVECTORS_ZERO_AT_PROTECTED_EYE_COORDINATE',
        physical_primitive=face_row,original_floor_link=floors[0],
        normalized_output_index=index,existing22_output_covector_values=known_coordinate,
        original_raw_lower_margin_exact=pack(F(face_row['base'])-F(face_row['lower_exact'])),
        original_raw_lower_margin_float=face_row['base']-float(face_row['lower_exact']),
        new23_scalar_single_coordinate_partials=partials,
        new_machine_scalar_output_component_exact=pack(exact_coordinate),
        new_machine_scalar_output_component_float=float(exact_coordinate),
        existing22_actual_raw_eye_responses=eye_slopes,nonzero_existing_response_count=sum(value != 0 for value in eye_slopes),
        coordinate_evaluation_is_explicit_output_span_nonmembership_witness=True,
        no_actual_parameter_span_or_Jacobian_independence_claim=True,
        zero_objective_partial_does_not_mean_zero_network_response=True,
        no_new_output_cotangent_vector_or_parameter_direction_constructed=True,
        no_floor_removed_or_relaxed=True,not_a_unique_cause_or_minimality_claim=True))
    covered = sum(row['coverage_with_acquired22']['recoverable'] for row in targets)
    cached_ids = {term['primitive_index'] for packet_key in ('old_packet','new_packet')
                  for term in get(packet_key)['primitive_terms']}
    uncached = [dict(primitive_index=term['primitive_index'],key=term['key'],family=term['family'])
                for term in terms if term['primitive_index'] not in cached_ids]
    information = save('formal22_basis_certificate23_information_v1.json',dict(
        status='COMPLETE_FORMAL22_INFORMATION_AUDIT_WITH_ACTUAL_EYE_OUTPUT_WITNESS',
        formal_scalar_rank=22,direct_parameter_maps=22,original20_raw_maps=20,actual_machine_weight_composite_maps=2,
        all28_raw_support_recipes=recovery,map_identity_observations=observations,
        certificate23_target_rows=targets,recoverable_from_raw20=sum(row['recoverable_from_raw20'] for row in targets),
        recoverable_with_acquired22=covered,not_formally_recovered_with22=23-covered,
        exact_aggregate_coverage=exact_cover,actual_machine_aggregate_coverage=machine_cover,
        cached_output_primitive_count=23-len(uncached),uncached_output_primitives=uncached,
        actual_eye_output_witness_binding=eye,all22_exact_certificate_projections=[pack(v) for v in exact],
        actual_machine_projected_expectations_exact=[pack(v) for v in machine],
        formal_nonmembership_is_not_actual_parameter_independence=True,
        no_minimum_additional_VJP_count_claim=True,actual_new_parameter_norm_or_out_of_span_component_unknown=True))
    packet = save('prospective_certificate23_composite_math_packet_v1.json',dict(
        status='FROZEN23_TERM_MATH_PACKET_ONLY_NO_OUTPUT_OR_PARAMETER_AD',
        original_model_binding=plan['inputs']['model']['binding'],original_certificate_binding=plan['inputs']['certificate']['binding'],
        original_anchor_hash=spec['anchor_hash'],primitive_terms=terms,
        scalar_definition='Sum the recorded actual signed Float64 coefficients times the original physical primitives at E346, including raw_face[frame5,channel9]=mean+std*Y[flat1110]. Constants have zero derivative. Preserve original complete generated histories/GT/statistics.',
        actual_rounded_coefficient_projected_expectation_exact=[pack(v) for v in machine],
        actual_rounded_coefficient_projected_expectation_float=[float(v) for v in machine],
        expectation_uses_all22_actual_JVP_columns=True,machine_rounding_residuals_not_zero_filled=True,
        actual_eye_coordinate_witness_binding=eye,full_output_cotangent_not_computed=True,
        cached_output_primitive_count=23-len(uncached),uncached_output_primitives=uncached,
        full_parameter_gradient_and_new_parameter_information_unknown=True,
        GPU_executor_or_budget_authorized=False,new_AD_calls=0,new_parameter_directions=0,
        new_parameter_points=0,new_updates=0,training_authorized=False))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):
        c.verify(row,budget)
    budget()
    review = save('CPU_review_v1.json',dict(status='PASS_E423_CPU23_INFORMATION_AND_ACTUAL_OUTPUT_COORDINATE_AUDIT',
        information_binding=information,composite_math_packet_binding=packet,eye_witness_binding=eye,
        CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,direct_parameter_maps=22,
        certificate_terms=23,recoverable_with22=covered,formal_gaps_with22=23-covered,
        formal_scalar_rank=22,actual_eye_output_span_witness_verified=True,
        parameter_map_open_audit_hook_installed=True,parameter_file_open_attempts=blocked,
        actual_machine_projected_max_abs=max(abs(float(v)) for v in machine),
        original_quality='147/173',new_LP_calls=0,new_AD_calls=0,new_GPU_calls=0,new_network_calls=0,
        full_parameter_map_reads=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,training_authorized=False))
    print(json.dumps(dict(binding=review,covered=covered,total=23)),flush=True)


def run():
    c.framework_free()
    began = time.monotonic()
    plan = load('CPU_plan_v1.json')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):
        c.verify(row)
    nonce = uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,automatic_retries=0))
    _,jobs,closer,support = c.helpers()
    job = proc = construction = cleanup = None
    errors = []
    def budget():
        c.require(time.monotonic()-began < 110 and not (OUT/'STOP.json').exists(),'CPU parent110/STOP')
        if job is not None:
            members = job.members()
            c.require(len(members) <= 1 and sum(row['rss_bytes'] for row in members.values()) < 2 << 30,'One CPU worker/2GiB')
    try:
        try:
            job = jobs.create_owned_job(check=budget)
        except BaseException as error:
            construction = error
            raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc = subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],
                cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E423_NONCE=nonce),stdout=out,stderr=err,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:
                budget()
                time.sleep(.1)
        c.require(proc.returncode == 0 and load('CPU_review_v1.json')['status']
                  == 'PASS_E423_CPU23_INFORMATION_AND_ACTUAL_OUTPUT_COORDINATE_AUDIT','Actual information audit completed')
    except BaseException as error:
        errors.append(dict(type=type(error).__name__,message=str(error)))
    finally:
        if construction is not None:
            job = jobs.recover_failed_job(construction)
        if job is not None:
            cleanup = support.cleanup_original(proc,job,closer.close_original_popen_handle,
                lambda stage,error:errors.append(dict(stage=stage,message=str(error))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] \
                or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:
            errors.append(dict(type='CleanupIncomplete'))
    receipt = save('CPU_outcome_v1.json',dict(status='PASS_E423_CPU_INFORMATION_RESOURCES_CLOSED' if not errors else 'STOP_E423_NO_RETRY',
        errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,new_GPU_calls=0,new_AD_calls=0,new_LP_calls=0))
    print(json.dumps(dict(binding=receipt,errors=errors)),flush=True)
    return int(bool(errors))


if __name__ == '__main__':
    if sys.argv[1:] == ['--prepare']:
        prepare()
    elif sys.argv[1:] == ['--run']:
        sys.exit(run())
    elif sys.argv[1:] == ['--worker']:
        worker()
    else:
        raise SystemExit('CPU-only information audit modes')
