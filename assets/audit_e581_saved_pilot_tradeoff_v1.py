"""One CPU descriptive audit of the 64 completed E580 JSON scores; no model calls."""
from pathlib import Path
import ast
import hashlib
import json
import math
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
NS = 'logs/e581_saved_pilot_tradeoff_20261020'
SELF = 'assets/audit_e581_saved_pilot_tradeoff_v1.py'
HANDOFF = 'logs/e580_matched_pilot_bank_and_driver_20261020/current_handoff_and_result_v4.json'
START = time.monotonic()


def require(value, message):
    if not value:
        raise RuntimeError(message)


def budget():
    require(time.monotonic() - START < 60, 'CPU audit 60-second budget')


def bind(path):
    budget()
    raw = (ROOT / path).read_bytes()
    require(len(raw) < 2 << 20, 'Only small JSON/source inputs')
    return dict(path=path, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def check(binding):
    require(bind(binding['path']) == binding, 'Exact input identity: ' + binding['path'])


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf8'))


def save(name, value):
    budget()
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf8')
    require(len(raw) < 2 << 20, 'Small audit output')
    with (ROOT / NS / name).open('xb') as stream:
        stream.write(raw)
    return bind(NS + '/' + name)


def literal(path, name):
    for node in ast.parse((ROOT / path).read_text(encoding='utf8')).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError('Missing source literal ' + name)


def close(a, b, label):
    require(math.isfinite(a) and math.isfinite(b), 'Finite ' + label)
    # Numerical identity tolerance, not a scientific acceptance margin.
    require(math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12), 'Accounting identity: ' + label)


def mean(values):
    values = list(values)
    require(bool(values), 'Nonempty mean')
    return math.fsum(values) / len(values)


def main():
    out = ROOT / NS
    out.mkdir(exist_ok=False)
    handoff_binding = bind(HANDOFF)
    handoff = read(HANDOFF)
    require(handoff['status'] == 'COMPLETE_PILOT_NOT_PROMISING_ALL_RESOURCES_CLOSED', 'Completed E580 input')
    check(handoff['score_binding'])
    score = read(handoff['score_binding']['path'])
    require(score['cases'] == 64 and score['status'] == 'PILOT_NOT_PROMISING', 'Preserve full negative result')
    bindings = score['case_bindings']
    require(len(bindings) == 64, '64 immutable score cases')
    for item in bindings:
        check(item)
    rows = [read(item['path']) for item in bindings]
    require(all(len(r['native173']) == 173 and len(r['physical5985']) == 5985 for r in rows), 'Complete native scores')
    sources = sorted({r['source_index'] for r in rows})
    seeds = sorted({r['seed'] for r in rows})
    require(sources == list(range(8)) and seeds == [144123, 244123], 'Original source/seed bank')
    expected = {(recipe, step, seed, source) for recipe in ('x0', 'velocity') for step in (0, 240) for seed in seeds for source in sources}
    require({(r['recipe'], r['step'], r['seed'], r['source_index']) for r in rows} == expected, 'Exact fixed cross product')
    require(all(r['source_role'] == 'EXPOSED_DEVELOPMENT' for r in rows), 'Exposed development scope')
    clips = {}
    for source in sources:
        names = {r['clip'] for r in rows if r['source_index'] == source}
        require(len(names) == 1, 'Stable source names')
        clips[source] = names.pop()

    joints = literal('datasets/beat_bvh_layout.py', 'CANONICAL_SPINE_NECK_141_JOINTS')
    channels = literal('utils/deployment_contract.py', 'FACIAL_CHANNELS')
    # Execute only the inspected pure group function AST, without importing production frameworks.
    tree = ast.parse((ROOT / 'utils/rollout_objectives.py').read_text(encoding='utf8'))
    group_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_groups')
    env = {'FACIAL_CHANNELS': channels}
    exec(compile(ast.Module(body=[group_node], type_ignores=[]), 'production_groups_AST', 'exec'), env)
    groups, faces = env['_groups'](joints)
    used = [i for g, indexes in groups.items() if g != 'all' for i in indexes]
    require(len(used) == len(set(used)), 'Disjoint native joint groups')
    remainder = tuple(i for i in range(47) if i not in used)
    require(remainder and len(joints) == 47 and len(channels) == 51, 'Exact physical layout')
    joint_counts = {g: len(indexes) for g, indexes in groups.items() if g != 'all'}
    joint_counts['spine_neck_residual'] = len(remainder)
    face_counts = {g: len(faces[g]) for g in ('mouth_jaw', 'other_face')}
    require(sum(joint_counts.values()) == 47 and sum(face_counts.values()) == 51, 'Exhaustive partitions')

    def value(r, component, region, group):
        return r['original_metrics']['component_mse'][component][region][group]

    def residual(r, component, region):
        return (47 * value(r, component, region, 'all') - math.fsum(joint_counts[g] * value(r, component, region, g) for g in groups if g != 'all')) / len(remainder)

    checks = 0
    for r in rows:
        close(r['pose_RMS_radians'] ** 2, value(r, 'gesture_pose', 'full', 'all'), 'Original pose RMS')
        close(r['face_RMSE_coefficients'] ** 2, value(r, 'face_reconstruction', 'full', 'face'), 'Original face RMSE')
        for component, regions in r['original_metrics']['component_mse'].items():
            support = r['support'][component]
            f, i, s = (support[key]['committed_endpoints'] for key in ('full', 'interior', 'seam'))
            require(len(f) == len(set(f)) and not set(i).intersection(s) and set(f) == set(i).union(s), 'Disjoint temporal support')
            require(all(len(support[k]['committed_endpoints']) == support[k]['count'] for k in support), 'Actual support counts')
            require(support == rows[0]['support'][component], 'Identical support across all cases')
            for group in regions['full']:
                a = value(r, component, 'full', group)
                b = math.fsum(support[k]['count'] * value(r, component, k, group) for k in ('interior', 'seam')) / len(f)
                close(a, b, component + '/' + group + ' temporal partition')
                checks += 1
                for region in ('full', 'interior', 'seam'):
                    close(value(r, component, region, group), r['native173']['component_mse/' + component + '/' + region + '/' + group], 'Native173 match')
            for region in ('full', 'interior', 'seam'):
                if component.startswith('gesture_'):
                    require(residual(r, component, region) >= -1e-10 * max(1, value(r, component, region, 'all')), 'Nonnegative residual joint MSE')
                else:
                    close(value(r, component, region, 'face'), math.fsum(face_counts[g] * value(r, component, region, g) for g in face_counts) / 51, 'Face channel partition')

    def average(recipe, step, fn, only_source=None):
        indexes = sources if only_source is None else [only_source]
        means = []
        for source in indexes:
            cases = [r for r in rows if (r['recipe'], r['step'], r['source_index']) == (recipe, step, source)]
            require(len(cases) == 2, 'Two nested seeds per source')
            means.append(mean(fn(r) for r in cases))
        return mean(means)

    def comparison(fn, step=240, source=None):
        x, v = (average(recipe, step, fn, source) for recipe in ('x0', 'velocity'))
        return dict(x0=x, velocity=v, delta_x0_minus_velocity=x-v, ratio_x0_over_velocity=x/v if v > 0 else None)

    original = {}
    for field in ('pose_RMS_radians', 'face_RMSE_coefficients'):
        original[field] = {str(step): comparison(lambda r: r[field], step) for step in (0, 240)}
        score_field = 'pose' if field.startswith('pose') else 'face'
        for step in (0, 240):
            for recipe in ('x0', 'velocity'):
                frozen = next(s for s in score['source_equal_weight_summaries'] if (s['recipe'], s['step']) == (recipe, step))
                close(original[field][str(step)][recipe], frozen[score_field], 'Original aggregation unchanged')

    joint_table = {}
    for group, count in joint_counts.items():
        fn = (lambda r: residual(r, 'gesture_pose', 'full')) if group == 'spine_neck_residual' else (lambda r, g=group: value(r, 'gesture_pose', 'full', g))
        entry = comparison(fn)
        entry.update(joint_count=count, contribution_to_full_MSE_delta=count / 47 * entry['delta_x0_minus_velocity'], derived_by_subtraction=group == 'spine_neck_residual')
        joint_table[group] = entry
    pose_mse = comparison(lambda r: value(r, 'gesture_pose', 'full', 'all'))
    close(math.fsum(v['contribution_to_full_MSE_delta'] for v in joint_table.values()), pose_mse['delta_x0_minus_velocity'], 'Joint signed delta accounting')
    face_table = {}
    for group, count in face_counts.items():
        entry = comparison(lambda r, g=group: value(r, 'face_reconstruction', 'full', g))
        entry.update(channel_count=count, contribution_to_full_MSE_delta=count / 51 * entry['delta_x0_minus_velocity'])
        face_table[group] = entry
    face_mse = comparison(lambda r: value(r, 'face_reconstruction', 'full', 'face'))
    close(math.fsum(v['contribution_to_full_MSE_delta'] for v in face_table.values()), face_mse['delta_x0_minus_velocity'], 'Face signed delta accounting')

    temporal = {}
    for component in rows[0]['original_metrics']['component_mse']:
        group = 'all' if component.startswith('gesture_') else 'face'
        table = {}
        for region in ('full', 'interior', 'seam'):
            entry = comparison(lambda r, c=component, a=region, g=group: value(r, c, a, g))
            count = rows[0]['support'][component][region]['count']
            total = rows[0]['support'][component]['full']['count']
            entry.update(support_count=count, support_fraction=count/total, contribution_to_full_MSE_delta=count/total * entry['delta_x0_minus_velocity'])
            table[region] = entry
        close(table['interior']['contribution_to_full_MSE_delta'] + table['seam']['contribution_to_full_MSE_delta'], table['full']['delta_x0_minus_velocity'], component + ' aggregate temporal delta')
        temporal[component] = table

    source_table = []
    for source in sources:
        pose = comparison(lambda r: r['pose_RMS_radians'], source=source)
        face = comparison(lambda r: r['face_RMSE_coefficients'], source=source)
        mse = comparison(lambda r: value(r, 'gesture_pose', 'full', 'all'), source=source)
        source_table.append(dict(clip=clips[source], source_index=source, pose_RMS=pose, face_RMSE=face, pose_MSE=mse,
                                 contribution_to_full_MSE_delta=mse['delta_x0_minus_velocity']/8,
                                 joint_pose_MSE={g: comparison((lambda r: residual(r, 'gesture_pose', 'full')) if g == 'spine_neck_residual' else (lambda r, g=g: value(r, 'gesture_pose', 'full', g)), source=source) for g in joint_counts}))
    close(math.fsum(s['contribution_to_full_MSE_delta'] for s in source_table), pose_mse['delta_x0_minus_velocity'], 'Source signed delta accounting')
    for item in bindings:
        check(item)
    check(handoff_binding)
    check(handoff['score_binding'])
    require(not any(n in sys.modules for n in ('torch', 'numpy', 'scipy', 'models', 'datasets', 'trainers')), 'Framework-free, no data/model deserialization')
    source_bindings = [bind(path) for path in (SELF, 'utils/rollout_objectives.py', 'datasets/beat_bvh_layout.py', 'utils/deployment_contract.py')]
    result = dict(status='PASS_E581_EXISTING_OUTPUT_DESCRIPTIVE_ACCOUNTING', scientific_status_unchanged=score['status'],
                  input_handoff_binding=handoff_binding, score_binding=handoff['score_binding'], case_bindings=bindings,
                  source_bindings=source_bindings, case_count=64, temporal_partition_checks=checks,
                  joint_counts=joint_counts, residual_joint_names=[joints[i] for i in remainder], face_channel_counts=face_counts,
                  original_RMS_summaries=original, pose_MSE=pose_mse, face_MSE=face_mse, joint_pose_MSE=joint_table,
                  face_channel_MSE=face_table, temporal_component_MSE=temporal, sourcewise=source_table,
                  aggregation='Two seeds nested within each of eight equally weighted source clips; no window/frame pseudoreplication',
                  interpretation='Signed decomposition of mean MSE differences, not decomposition of original mean RMS, causal attribution, significance or an intervention',
                  next_action='Close the x0-superiority pilot branch; retain velocity comparison and the complete tradeoff. No extra GPU/training queued.',
                  new_GPU_calls=0, new_updates=0, new_generation=0, candidate_parameters_changed=False,
                  sealed_or_reserved_data_read=False, default_promotion=False, manuscript_edited=False,
                  CPU_seconds_before_output=time.monotonic()-START)
    output_binding = save('descriptive_tradeoff_v1.json', result)
    print(json.dumps(dict(status=result['status'], result=output_binding, pose_MSE=pose_mse, joints=joint_table,
                          face=face_table, temporal={k: temporal[k] for k in ('gesture_pose', 'face_reconstruction')},
                          original=original, seconds=time.monotonic()-START), ensure_ascii=False))


if __name__ == '__main__':
    main()
