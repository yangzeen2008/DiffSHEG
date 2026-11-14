# -*- coding: utf-8 -*-
"""Prepare the last named failing derivative; no GPU execution or new point."""
from pathlib import Path
import ast
import json
import sys

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.build_e368_right_velocity_preparation_v1 import replace_once

SOURCE = 'assets/build_e370_all_jerk_preparation_v1.py'
NS = 'logs/e370_all_jerk_preparation_20261018'
OUT = ROOT / NS
OLD = 'logs/e368_right_velocity_preparation_20261018/'
PROBE = 'assets/probe_e370_all_jerk_v1.py'
AUDIT = 'assets/audit_e370_all_jerk_v1.py'
STREAM = 'assets/all_jerk_parameter_review_e370_v1.py'
SCALAR = 'assets/all_jerk_scalar_e370_v1.py'
COORD = 'logs/run_e370_all_jerk_pipeline_20261018_v1.py'
START = 'assets/start_e370_all_jerk_v1.py'
METRIC = 'component_mse/gesture_jerk/interior/all'
LABEL = 'all_jerk_interior'
FILE_BYTES = 1248337792
FULL_BYTES = 68 * FILE_BYTES


def read(path):
    return json.loads((ROOT / path).read_bytes())


def save(name, value):
    with (OUT / name).open('xb') as stream:
        stream.write((json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf8'))
    return c.snapshot(NS + '/' + name)['binding']


def rename(text):
    for old, new in [('e366', 'e370'), ('E366', 'E370'), ('left_acceleration', 'all_jerk'),
                     ('LEFT_ACCELERATION', 'ALL_JERK'), ('left_finger_acceleration_interior', LABEL),
                     ('one-left-acceleration', 'one-all-jerk'), ('all65', 'all68'), ('full65', 'full68'),
                     ('65-file', '68-file'), ('81141956480', str(FULL_BYTES)),
                     ('PASS_SEVENTEEN_E346_COVECTORS_AND_SEVEN_SUPPORT_RECOVERIES_CPU_REVIEW',
                      'PASS_TWENTY_E346_COVECTORS_AND_EIGHT_SUPPORT_RECOVERIES_CPU_REVIEW')]:
        text = text.replace(old, new)
    return text


def main():
    c.framework_free()
    c.require(not OUT.exists(), 'Unique CPU preparation, no GPU run')
    old = read(OLD + 'protocol_v1.json')
    actual = read(OLD + 'execution_result_20261018_v1.json')
    info = read(actual['parameter_information_manifest_binding']['path'])
    req_path = 'logs/e369_right_velocity_interaction_20261018/next_CPU_preparation_requirements_v1.json'
    req = read(req_path)
    c.require(actual['original_resources_closed'] and actual['current_direct_parameter_covectors'] == 19
              and actual['current_metric_derivative_coverage_after'] == 27
              and req['current_anchor_hash'] == info['current_gradient_anchor_hash'] == old['temporary_anchor_hash']
              and req['descriptive_priority']['direct_metrics'] == [METRIC], 'Accepted19 maps/27 rows and named all-body interior jerk scope')
    texts = {}
    gpu = rename((ROOT / 'assets/probe_e366_left_acceleration_v1.py').read_text('utf8'))
    gpu = gpu.replace('one E346 acceleration', 'one E346 all-body jerk')
    texts[PROBE] = gpu
    stream = (ROOT / 'assets/left_acceleration_parameter_review_e366_v1.py').read_text('utf8')
    stream = replace_once(stream, {
        '==65': '==68', 'range(17)': 'range(20)', 'np.zeros((65,17))': 'np.zeros((68,20))',
        'np.empty((65,n)': 'np.empty((68,n)', '65*coordinates*8': '68*coordinates*8',
        'cross.shape==(48,17) and H.shape==(17,17)': 'cross.shape==(48,20) and H.shape==(20,20)',
        'fixed48_plus_current17': 'fixed48_plus_current20', 'new17_are_covectors': 'new20_are_covectors'})
    stream = stream.replace('seventeen same-anchor', 'twenty same-anchor').replace('exact65-file', 'exact68-file').replace('Every65', 'Every68').replace('Fixed48/current17', 'Fixed48/current20')
    texts[STREAM] = stream
    cpu = rename((ROOT / 'assets/audit_e366_left_acceleration_v1.py').read_text('utf8'))
    cpu = replace_once(cpu, {
        'existing_current16': 'existing_current19', "existing['current16_maps']": "existing['current19_maps']",
        "existing['current16_Gram']": "existing['current19_Gram']",
        "existing['fixed48_to_current16_inner_products']": "existing['fixed48_to_current19_inner_products']",
        'len(existing)==16': 'len(existing)==19', 'expected_full_files=65': 'expected_full_files=68',
        'FROZEN_FIXED48_CURRENT17_FULL65_FILE_REVIEW_AND_SEVEN_RECOVERIES': 'FROZEN_FIXED48_CURRENT20_FULL68_FILE_REVIEW_AND_EIGHT_RECOVERIES',
        'H=products[48:65]': 'H=products[48:68]', 'H[:16,:16]': 'H[:19,:19]', 'cross[:,:16]': 'cross[:,:19]',
        "W=np.vstack([np.eye(17),np.pad(np.asarray(existing['recovery23_from_current16'])[16:23],((0,0),(0,1)))])":
        "W=np.vstack([np.eye(20),np.pad(np.asarray(existing['recovery27_from_current19'])[19:27],((0,0),(0,1)))])",
        "np.array_equal(W[17:24,:16],np.asarray(existing['recovery23_from_current16'])[16:23]) and not np.any(W[17:24,16:])":
        "np.array_equal(W[20:28,:19],np.asarray(existing['recovery27_from_current19'])[19:27]) and not np.any(W[20:28,19:])",
        "existing['current23_metrics'][16:23]": "existing['current27_metrics'][19:27]",
        'fixed48_current17_and_recovered24_information_v1.json': 'fixed48_current20_and_recovered28_information_v1.json',
        'ACTUAL_CURRENT17_COVECTORS_SEVEN_WEIGHTED_FULL_SUPPORT_DERIVATIVES': 'ACTUAL_CURRENT20_COVECTORS_EIGHT_WEIGHTED_FULL_SUPPORT_DERIVATIVES',
        'current17_maps=maps,current24_metrics=metrics,current17_Gram=H.tolist(),fixed48_to_current17_inner_products=cross.tolist(),recovery24_from_current17=W.tolist(),recovered24_Gram=(W@H@W.T).tolist(),fixed48_to_recovered24_inner_products=(cross@W.T).tolist()':
        'current20_maps=maps,current28_metrics=metrics,current20_Gram=H.tolist(),fixed48_to_current20_inner_products=cross.tolist(),recovery28_from_current20=W.tolist(),recovered28_Gram=(W@H@W.T).tolist(),fixed48_to_recovered28_inner_products=(cross@W.T).tolist()',
        'all_current17_maps=maps': 'all_current20_maps=maps', 'total_direct_current_covectors=17': 'total_direct_current_covectors=20',
        'recovered_current_parameter_derivatives=7': 'recovered_current_parameter_derivatives=8',
        'current_original_metric_derivative_coverage=24': 'current_original_metric_derivative_coverage=28',
        'current_failed_with_derivatives=23': 'current_failed_with_derivatives=26',
        'current_passing_with_derivatives=1': 'current_passing_with_derivatives=2',
        'unmeasured_failed_derivatives=3': 'unmeasured_failed_derivatives=0',
        'unmeasured_passing_derivatives=146': 'unmeasured_passing_derivatives=145',
        'PASS_ONE_ACCELERATION_NORMAL_NO_NEW_SUPPORT_RECOVERY_CPU': 'PASS_ONE_ALL_JERK_NORMAL_NO_NEW_SUPPORT_RECOVERY_CPU'})
    cpu = cpu.replace('actual16 current', 'actual19 current').replace('current16 anchor', 'current19 anchor').replace('accepted sixteen maps', 'accepted nineteen maps').replace('Every seventeen full', 'Every twenty full').replace('old48_and_current16', 'old48_and_current19').replace('Existing seven support identities', 'Existing eight support identities').replace('full reread reproduces E364 geometry', 'full reread reproduces E368 geometry').replace('native acceleration MSE', 'native all-body jerk MSE')
    texts[AUDIT] = cpu
    scalar = (ROOT / 'assets/left_acceleration_scalar_e366_v1.py').read_text('utf8')
    scalar = scalar.replace('left-finger interior acceleration', 'all-body interior jerk').replace('gesture_acceleration', 'gesture_jerk').replace('left_fingers', 'all')
    texts[SCALAR] = scalar
    for source, dest in [('logs/run_e366_left_acceleration_pipeline_20261018_v1.py', COORD), ('assets/start_e366_left_acceleration_v1.py', START)]:
        text = rename((ROOT / source).read_text('utf8')).replace("plan['expected_full_files']==65", "plan['expected_full_files']==68")
        text = text.replace('full65-stream', 'full68-stream').replace('CPU65-file', 'CPU68-file')
        texts[dest] = text
    baseline = (ROOT / 'assets/probe_e366_left_acceleration_v1.py').read_text('utf8')
    for begin, end in [('    def export_gradient(', '    def run_phase('), ("                require(digest(model.state_dict())==anchor_hash", '    for label,cls in')]:
        c.require(gpu[gpu.index(begin):gpu.index(end, gpu.index(begin))] == baseline[baseline.index(begin):baseline.index(end, baseline.index(begin))], 'Same real full export and original source/RNG/object restoration')
    for path, text in texts.items():
        ast.parse(text)
        c.require(not (ROOT / path).exists(), 'New source path')
    for path, text in texts.items():
        with (ROOT / path).open('x', encoding='utf8', newline='\n') as output:
            output.write(text)
    sources = [c.snapshot(path) for path in dict.fromkeys([r['binding']['path'] for r in old['sources']] + list(texts) + [SOURCE])]
    materials = [r for r in old['materials'] if r['role'] not in ('existing_current17', 'current_coverage', 'next_requirements')]
    for role, path in [('existing_current19', actual['parameter_information_manifest_binding']['path']),
                       ('current_coverage', 'logs/e369_right_velocity_interaction_20261018/current173_coverage_and_remaining1_v1.json'),
                       ('next_requirements', req_path)]:
        materials.append(dict(role=role, **c.snapshot(path)))
    for row in sources + materials + old['protected']:
        if row['binding']['bytes'] < 4 << 20:
            c.verify(dict(binding=row['binding'], identity=row['identity']))
        else:
            c.require(c.identity(c.plain(ROOT / row['binding']['path'])) == row['identity'], 'Large unchanged input identity; full SHA deferred to future owned case')
    normal = read(next(r['binding']['path'] for r in materials if r['role'] == 'normal_manifest'))
    index = normal['normal_order'].index(METRIC)
    row = normal['rows'][index]
    spec = dict(label=LABEL, metric=METRIC, normal_index=index, scalar_value=row['scalar_value'], representation=row['representation'], normal_sha256=row['output_normal_sha256'])
    historical_single = 'logs/e366_left_acceleration_preparation_20261018/execution_result_20261018_v1.json'
    single = read(historical_single)
    OUT.mkdir()
    cost = save('measured_cost_and_fixed_budget_v1.json', dict(
        status='MEASURED_HISTORY_FIXED15MIN_NOT_A_RUNTIME_GUARANTEE', previous_single_result_binding=c.snapshot(historical_single)['binding'],
        latest_full_review_result_binding=c.snapshot(OLD + 'execution_result_20261018_v1.json')['binding'],
        historical_one_VJP_GPU_parent_seconds=single['GPU_parent_seconds'], historical_CPU_seconds=actual['CPU_review_seconds'],
        previous_CPU_shape=[67, 19], prospective_CPU_shape=[68, 20], arithmetic_CPU_reference_seconds=actual['CPU_review_seconds'] * (68 * 20) / (67 * 19),
        proposed_shared_case_seconds=900, GPU_supervisor_seconds=660, independent_GPU_hard_stop_seconds=680,
        CPU_seconds=180, CPU_latest_owner_second=860, cleanup_reserve_seconds=40, field_calls_per_network=2400,
        new_full_map_bytes=FILE_BYTES, new_CPU_full_files=68, new_CPU_full_input_bytes=FULL_BYTES,
        new_VJPs=1, no_runtime_or_new_parameter_graph_guarantee=True))
    result = dict(old, status='PREPARED_ONE_E346_ALL_JERK_VJP_CPU_ONLY', sources=sources, materials=materials,
                  metric_specs=[spec], metric_order=[LABEL], VJP_order=[LABEL], VJP_retain_graph=[False],
                  existing_current19_maps=info['current19_maps'], existing_current19_metrics=info['current27_metrics'][:19],
                  measured_cost_budget_binding=cost, parameter_VJPs=1, unique_parameter_metrics=1, field_cap=2400,
                  expected_actual_field_calls=2400, expected_complete_parameter_files=1, expected_map_bytes=FILE_BYTES, expected_raw_arrays=28,
                  physical_preflight='CPU_ORIGINAL_PHYSICAL_MODULE_ONLY_GPU_GRAPH_STILL_PENDING',
                  selection_rule='Only all-body interior jerk at unchanged E346. One real VJP, no new support recovery; eight prior recoveries retained.',
                  prospective_scope='Future separately accepted900sec case: two forwards/one real VJP,68 full-file CPU review and original cleanup. CPU preparation never authorizes GPU, retries, later batches, solves, new points, updates or training.')
    for key in ('existing_current17_maps', 'existing_current17_metrics'):
        result.pop(key, None)
    binding = save('protocol_v1.json', result)
    print(json.dumps(dict(status=result['status'], binding=binding, GPU_started=False)), flush=True)


if __name__ == '__main__':
    main()
