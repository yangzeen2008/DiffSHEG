# -*- coding: utf-8 -*-
"""Prepare the named velocity pair using the accepted two-VJP lifecycle."""
from pathlib import Path
import ast
import json
import re
import sys

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c

SOURCE = 'assets/build_e368_right_velocity_preparation_v1.py'
NS = 'logs/e368_right_velocity_preparation_20261018'
OUT = ROOT / NS
OLD = 'logs/e366_left_acceleration_preparation_20261018/'
PROBE = 'assets/probe_e368_right_velocity_v1.py'
AUDIT = 'assets/audit_e368_right_velocity_v1.py'
STREAM = 'assets/right_velocity_parameter_review_e368_v1.py'
SCALAR = 'assets/right_velocity_scalar_e368_v1.py'
COORD = 'logs/run_e368_right_velocity_pipeline_20261018_v1.py'
START = 'assets/start_e368_right_velocity_v1.py'
METRICS = ['component_mse/gesture_velocity/seam/right_fingers',
           'component_mse/gesture_velocity/interior/right_fingers']
FULL = 'component_mse/gesture_velocity/full/right_fingers'
LABELS = ['right_finger_velocity_seam', 'right_finger_velocity_interior']
FILE_BYTES = 1248337792
FULL_BYTES = 67 * FILE_BYTES


def read(path):
    return json.loads((ROOT / path).read_bytes())


def save(name, value):
    with (OUT / name).open('xb') as stream:
        stream.write((json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf8'))
    return c.snapshot(NS + '/' + name)['binding']


def replace_once(text, changes):
    """Simultaneous exact-fragment replacement avoids dimension cascades."""
    for old in changes:
        c.require(old in text, 'Expected source fragment: ' + old[:120])
    pattern = re.compile('|'.join(re.escape(k) for k in sorted(changes, key=len, reverse=True)))
    return pattern.sub(lambda match: changes[match.group()], text)


def rename(text):
    return text.replace('e364', 'e368').replace('E364', 'E368').replace('acceleration', 'velocity').replace('ACCELERATION', 'VELOCITY')


def main():
    c.framework_free()
    c.require(not OUT.exists(), 'Unique CPU preparation; no GPU run')
    old = read(OLD + 'protocol_v1.json')
    actual = read(OLD + 'execution_result_20261018_v1.json')
    info = read(actual['parameter_information_manifest_binding']['path'])
    req_path = 'logs/e367_left_acceleration_interaction_20261018/next_CPU_preparation_requirements_v1.json'
    req = read(req_path)
    c.require(actual['original_resources_closed'] and actual['current_direct_parameter_covectors'] == 17
              and actual['current_metric_derivative_coverage_after'] == 24
              and req['current_anchor_hash'] == info['current_gradient_anchor_hash'] == old['temporary_anchor_hash']
              and req['descriptive_priority']['direct_metrics'] == METRICS, 'Accepted17 maps/24 rows and named velocity CPU scope')
    pair = read('logs/e364_right_acceleration_preparation_20261018/execution_result_20261018_v1.json')
    texts = {}
    gpu = rename((ROOT / 'assets/probe_e364_right_acceleration_v1.py').read_text('utf8'))
    texts[PROBE] = gpu
    stream = (ROOT / 'assets/right_acceleration_parameter_review_e364_v1.py').read_text('utf8')
    stream = replace_once(stream, {
        '==64': '==67', 'range(16)': 'range(19)', 'np.zeros((64,16))': 'np.zeros((67,19))',
        'np.empty((64,n)': 'np.empty((67,n)', '64*coordinates*8': '67*coordinates*8',
        'cross.shape==(48,16) and H.shape==(16,16)': 'cross.shape==(48,19) and H.shape==(19,19)',
        'fixed48_plus_current16': 'fixed48_plus_current19', 'new16_are_covectors': 'new19_are_covectors'})
    stream = stream.replace('sixteen same-anchor', 'nineteen same-anchor').replace('exact64-file', 'exact67-file').replace('Every64', 'Every67').replace('Fixed48/current16', 'Fixed48/current19')
    texts[STREAM] = stream
    cpu = rename((ROOT / 'assets/audit_e364_right_acceleration_v1.py').read_text('utf8'))
    cpu = replace_once(cpu, {
        'existing_current14': 'existing_current17', "existing['current14_maps']": "existing['current17_maps']",
        "existing['current14_Gram']": "existing['current17_Gram']",
        "existing['fixed48_to_current14_inner_products']": "existing['fixed48_to_current17_inner_products']",
        'len(existing)==14': 'len(existing)==17', 'expected_full_files=64': 'expected_full_files=67',
        '79893618688': str(FULL_BYTES), 'support_weights=[3/29,26/29]': 'support_weights=[3/59,56/59]',
        'FROZEN_FIXED48_CURRENT16_FULL64_FILE_REVIEW_AND_SEVEN_RECOVERIES': 'FROZEN_FIXED48_CURRENT19_FULL67_FILE_REVIEW_AND_EIGHT_RECOVERIES',
        'H=products[48:64]': 'H=products[48:67]', 'H[:14,:14]': 'H[:17,:17]', 'cross[:,:14]': 'cross[:,:17]',
        "W=np.vstack([np.eye(16),np.pad(np.asarray(existing['recovery20_from_current14'])[14:20],((0,0),(0,2))),[0.]*14+[3/29,26/29]])":
        "W=np.vstack([np.eye(19),np.pad(np.asarray(existing['recovery24_from_current17'])[17:24],((0,0),(0,2))),[0.]*17+[3/59,56/59]])",
        "np.array_equal(W[16:22,:14],np.asarray(existing['recovery20_from_current14'])[14:20]) and not np.any(W[16:22,14:])":
        "np.array_equal(W[19:26,:17],np.asarray(existing['recovery24_from_current17'])[17:24]) and not np.any(W[19:26,17:])",
        'fixed48_current16_and_recovered23_information_v1.json': 'fixed48_current19_and_recovered27_information_v1.json',
        'ACTUAL_CURRENT16_COVECTORS_SEVEN_WEIGHTED_FULL_SUPPORT_DERIVATIVES': 'ACTUAL_CURRENT19_COVECTORS_EIGHT_WEIGHTED_FULL_SUPPORT_DERIVATIVES',
        'current16_maps=maps,current23_metrics=metrics,current16_Gram=H.tolist(),fixed48_to_current16_inner_products=cross.tolist(),recovery23_from_current16=W.tolist(),recovered23_Gram=(W@H@W.T).tolist(),fixed48_to_recovered23_inner_products=(cross@W.T).tolist()':
        'current19_maps=maps,current27_metrics=metrics,current19_Gram=H.tolist(),fixed48_to_current19_inner_products=cross.tolist(),recovery27_from_current19=W.tolist(),recovered27_Gram=(W@H@W.T).tolist(),fixed48_to_recovered27_inner_products=(cross@W.T).tolist()',
        'all_current16_maps=maps': 'all_current19_maps=maps', 'total_direct_current_covectors=16': 'total_direct_current_covectors=19',
        'recovered_current_parameter_derivatives=7': 'recovered_current_parameter_derivatives=8',
        'current_original_metric_derivative_coverage=23': 'current_original_metric_derivative_coverage=27',
        'current_failed_with_derivatives=22': 'current_failed_with_derivatives=25',
        'current_passing_with_derivatives=1': 'current_passing_with_derivatives=2',
        'unmeasured_failed_derivatives=4': 'unmeasured_failed_derivatives=1',
        'unmeasured_passing_derivatives=146': 'unmeasured_passing_derivatives=145',
        'PASS_SIXTEEN_E346_COVECTORS_AND_SEVEN_SUPPORT_RECOVERIES_CPU_REVIEW': 'PASS_NINETEEN_E346_COVECTORS_AND_EIGHT_SUPPORT_RECOVERIES_CPU_REVIEW',
        'all64_full_input_SHAs_verified': 'all67_full_input_SHAs_verified',
        "existing['current20_metrics'][14:20]": "existing['current24_metrics'][17:24]"})
    cpu = cpu.replace('actual14 current', 'actual17 current').replace('current14 anchor', 'current17 anchor').replace('accepted fourteen maps', 'accepted seventeen maps').replace('Every sixteen full', 'Every nineteen full').replace('old48_and_current14', 'old48_and_current17').replace('Existing six support identities', 'Existing seven support identities').replace('full reread reproduces E362 geometry', 'full reread reproduces E366 geometry').replace('complete64-file', 'complete67-file').replace('full64_file', 'full67_file')
    texts[AUDIT] = cpu
    scalar = rename((ROOT / 'assets/right_acceleration_scalar_e364_v1.py').read_text('utf8'))
    texts[SCALAR] = scalar
    for source, dest in [('logs/run_e364_right_acceleration_pipeline_20261018_v1.py', COORD), ('assets/start_e364_right_acceleration_v1.py', START)]:
        text = rename((ROOT / source).read_text('utf8'))
        text = text.replace('79893618688', str(FULL_BYTES)).replace("plan['expected_full_files']==64", "plan['expected_full_files']==67")
        text = text.replace('full64-stream', 'full67-stream').replace('CPU64-file', 'CPU67-file').replace('all64_full_input_SHAs_verified', 'all67_full_input_SHAs_verified').replace('PASS_SIXTEEN_E346_COVECTORS_AND_SEVEN_SUPPORT_RECOVERIES_CPU_REVIEW', 'PASS_NINETEEN_E346_COVECTORS_AND_EIGHT_SUPPORT_RECOVERIES_CPU_REVIEW')
        texts[dest] = text
    baseline = (ROOT / 'assets/probe_e364_right_acceleration_v1.py').read_text('utf8')
    for begin, end in [('    def export_gradient(', '    def run_phase('), ("                require(digest(model.state_dict())==anchor_hash", '    for label,cls in')]:
        c.require(gpu[gpu.index(begin):gpu.index(end, gpu.index(begin))] == baseline[baseline.index(begin):baseline.index(end, baseline.index(begin))], 'Unchanged full export and original state/RNG/object restoration')
    for path, text in texts.items():
        ast.parse(text)
        c.require(not (ROOT / path).exists(), 'New isolated source path')
    for path, text in texts.items():
        with (ROOT / path).open('x', encoding='utf8', newline='\n') as stream_file:
            stream_file.write(text)
    sources = [c.snapshot(path) for path in dict.fromkeys([r['binding']['path'] for r in old['sources']] + list(texts) + [SOURCE])]
    materials = [r for r in old['materials'] if r['role'] not in ('existing_current16', 'current_coverage', 'next_requirements')]
    for role, path in [('existing_current17', actual['parameter_information_manifest_binding']['path']),
                       ('current_coverage', 'logs/e367_left_acceleration_interaction_20261018/current173_coverage_and_remaining3_v1.json'),
                       ('next_requirements', req_path)]:
        materials.append(dict(role=role, **c.snapshot(path)))
    for row in sources + materials + old['protected']:
        if row['binding']['bytes'] < 4 << 20:
            c.verify(dict(binding=row['binding'], identity=row['identity']))
        else:
            c.require(c.identity(c.plain(ROOT / row['binding']['path'])) == row['identity'], 'Large input identity; full SHA deferred to owned GPU+CPU case')
    normal = read(next(r['binding']['path'] for r in materials if r['role'] == 'normal_manifest'))
    specs = []
    for label, metric in zip(LABELS, METRICS):
        index = normal['normal_order'].index(metric)
        row = normal['rows'][index]
        specs.append(dict(label=label, metric=metric, normal_index=index, scalar_value=row['scalar_value'], representation=row['representation'], normal_sha256=row['output_normal_sha256']))
    OUT.mkdir()
    cost = save('measured_cost_and_fixed_budget_v1.json', dict(
        status='MEASURED_HISTORY_FIXED15MIN_NOT_A_RUNTIME_GUARANTEE',
        previous_pair_result_binding=c.snapshot('logs/e364_right_acceleration_preparation_20261018/execution_result_20261018_v1.json')['binding'],
        latest_full_review_result_binding=c.snapshot(OLD + 'execution_result_20261018_v1.json')['binding'],
        historical_two_VJP_GPU_parent_seconds=pair['GPU_parent_seconds'], historical_CPU_seconds=actual['CPU_review_seconds'],
        previous_CPU_shape=[65, 17], prospective_CPU_shape=[67, 19],
        arithmetic_CPU_reference_seconds=actual['CPU_review_seconds'] * (67 * 19) / (65 * 17),
        proposed_shared_case_seconds=900, GPU_supervisor_seconds=660, independent_GPU_hard_stop_seconds=680,
        CPU_seconds=180, CPU_latest_owner_second=860, cleanup_reserve_seconds=40, field_calls_per_network=3200,
        new_full_map_bytes=2 * FILE_BYTES, new_CPU_full_files=67, new_CPU_full_input_bytes=FULL_BYTES,
        new_VJPs=2, no_runtime_or_new_parameter_graph_guarantee=True))
    result = dict(old, status='PREPARED_TWO_E346_RIGHT_VELOCITY_VJPS_CPU_ONLY', sources=sources, materials=materials,
                  metric_specs=specs, metric_order=LABELS, VJP_order=LABELS, VJP_retain_graph=[True, False],
                  existing_current17_maps=info['current17_maps'], existing_current17_metrics=info['current24_metrics'][:17],
                  measured_cost_budget_binding=cost, parameter_VJPs=2, unique_parameter_metrics=2, field_cap=3200,
                  expected_actual_field_calls=3200, expected_complete_parameter_files=2, expected_map_bytes=2 * FILE_BYTES,
                  expected_raw_arrays=30, physical_preflight='CPU_ORIGINAL_PHYSICAL_MODULE_ONLY_GPU_GRAPH_STILL_PENDING',
                  selection_rule='Only right-finger velocity seam/interior at unchanged E346; preserve seven previous recoveries and add full velocity with3/59,56/59. Passing velocity seam still mandatory.',
                  prospective_scope='Future separately accepted900sec case: two forwards/two real VJPs,67 full-file CPU review and original cleanup. CPU preparation never authorizes GPU, retries, later batches, solve, new point, updates or training.')
    for key in ('existing_current16_maps', 'existing_current16_metrics'):
        result.pop(key, None)
    binding = save('protocol_v1.json', result)
    print(json.dumps(dict(status=result['status'], binding=binding, GPU_started=False)), flush=True)


if __name__ == '__main__':
    main()
