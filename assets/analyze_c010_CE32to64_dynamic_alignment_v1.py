"""Actual finite dynamic-change alignment from saved outputs and scalar errors.

No target trajectory is read. Paired-reference projection is inferred from the
original two squared-error records and the newly measured finite jerk change.
This is neither an endpoint perturbation nor a realizable desired direction.
"""
import ast
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import bounded_json, file_binding, require
RUN = ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z'
OUT = ROOT/'logs/c010_CE32to64_dynamic_alignment_CPU_20261027'


def read(path):
    path = Path(path)
    require(path.stat().st_size < 8 << 20, 'Bounded metadata or saved scalar scores')
    return json.loads(path.read_text('utf8'))


def sign(value):
    return 'decrease' if value < 0 else 'increase' if value > 0 else 'equal'


def metrics(e32, e64, de, cross, error32, error64):
    require(min(e32, e64, de, error32, error64) > 0, 'Nondegenerate actual dynamic vectors')
    # Dot of the actually observed correction with the desired negative residual.
    paired_dot = (error32+de-error64)/2
    self_cosine = -cross/math.sqrt(e32*de)
    paired_cosine = paired_dot/math.sqrt(error32*de)
    require(max(abs(self_cosine), abs(paired_cosine)) <= 1+1e-8, 'Cauchy bounds in the original coordinate convention')
    return dict(E32_self_energy=e32, E64_self_energy=e64, increment_energy=de,
                E32_paired_error_energy=error32, E64_paired_error_energy=error64,
                self_cross_dot=cross, dot_increment_to_negative_paired_error=paired_dot,
                increment_RMS=math.sqrt(de), increment_over_E32_self_RMS=math.sqrt(de/e32),
                cosine_to_negative_E32_self_jerk=self_cosine,
                cosine_to_negative_E32_paired_reference_error=paired_cosine,
                self_RMS_relative_change_percent=100*(math.sqrt(e64/e32)-1),
                paired_error_RMS_relative_change_percent=100*(math.sqrt(error64/error32)-1),
                self_energy_change=e64-e32, paired_error_energy_change=error64-error32,
                category=sign(e64-e32)+'_self/'+sign(error64-error32)+'_paired_error')


def main():
    started = time.monotonic()
    require(not OUT.exists(), 'Exclusive actual finite increment analysis')
    p = read(RUN/'enabled_protocol_v1.json')
    w = read(RUN/'actual_run/generation_result_v1.json')
    require(w['failure'] is None and w['absolute_steps'] == dict(C=64, E=64), 'Completed original actual endpoints')
    old = {f: read(p['old_metrics'][f]['path'])['cases'] for f in ('C', 'E')}
    new = read(RUN/'actual_run/metrics_v1.json')['recipes']
    spectrum = ROOT/'assets/analyze_v5_physical_motion_spectrum.py'
    layout = ROOT/'datasets/beat_bvh_layout.py'
    paths = [Path(__file__), RUN/'enabled_protocol_v1.json', RUN/'actual_run/generation_result_v1.json',
             RUN/'actual_run/metrics_v1.json', spectrum, layout, ROOT/'utils/rollout_objectives.py',
             ROOT/'utils/c010_arm_screen_metrics.py',
             ROOT/'logs/c010_CE64_source_seed_joint_support_CPU_20261027/panel_v1.json']
    bindings = [file_binding(path) for path in paths]+list(p['stats'].values())+[p['old_metrics'][f] for f in ('C', 'E')]
    for family in ('C', 'E'):
        for cases in (p[family+'32_cases'], w['branches'][family]['quality_cases']):
            require(len(cases) == 16, 'All original cases retained')
            bindings += [case['arrays_binding'] for case in cases]
    bindings = list({b['path']: b for b in bindings}.values())
    for b in bindings:
        require(file_binding(b['path']) == b, 'Freeze saved actual outputs and original errors')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'plan_v1.json', dict(status='ACTUAL_INCREMENT_VS_SELF_AND_PAIRED_REFERENCE_ERROR_ONLY',
        bindings=bindings, families=['C', 'E'], cases=p['cases'], regions=['full', 'interior', 'seam'],
        formula='dot(deltaJ,-error32)=(error32_energy+deltaJ_energy-error64_energy)/2',
        no_GT_or_label_payload_reads=True, no_new_target=False,
        paired_reference_not_unique_valid_motion=True, no_static_endpoint_probe=True,
        no_candidate_or_gain_selection=True, no_new_seed=True, no_new_quality_gate=True,
        CPU_seconds=60, RSS_bytes=256 << 20, output_bytes=8 << 20,
        new_models=0, new_fields=0, new_AD=0, new_updates=0, new_labels=0))
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    def check():
        require(time.monotonic()-started < 60 and psutil.Process().memory_info().rss < 256 << 20, 'CPU60s/256MiB')
    helper_nodes = [n for n in ast.parse(spectrum.read_text('utf8')).body
                    if isinstance(n, ast.FunctionDef) and n.name in ('axis_angle_rotations', 'velocity')]
    require(len(helper_nodes) == 2, 'Exact original physical geometry helpers')
    ns = dict(np=np, Rotation=Rotation, math=math)
    exec(compile(ast.fix_missing_locations(ast.Module(body=helper_nodes, type_ignores=[])), str(spectrum), 'exec'), ns)
    names = ast.literal_eval(next(n.value for n in ast.parse(layout.read_text('utf8')).body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    joints = sorted({coord//3 for coord in p['arm_coordinates']})
    groups = {side: [i for i, joint in enumerate(joints) if names[joint].startswith(prefix)]
              for side, prefix in [('left_arm', 'L'), ('right_arm', 'R')]}
    require(all(len(ids) == 4 for ids in groups.values()), 'Four named joints per arm')
    mean = np.load(p['stats']['aa_mean']['path'], allow_pickle=False).astype(np.float64)
    std = np.maximum(np.load(p['stats']['aa_std']['path'], allow_pickle=False).astype(np.float64), .01)
    seam = np.array([any(t-3 < s <= t for s in (30, 40, 50)) for t in range(3, 60)])
    masks = dict(full=np.ones(57, dtype=bool), interior=~seam, seam=seam)
    def jerk(x, quaternion=False):
        if quaternion:
            aa = (x[:, :141]*std+mean).reshape(60, 47, 3)
            before = Rotation.from_rotvec(aa[:-1].reshape(-1, 3))
            after = Rotation.from_rotvec(aa[1:].reshape(-1, 3))
            velocity = (before.inv()*after).as_rotvec().reshape(59, 47, 3)*15
        else:
            rotations = ns['axis_angle_rotations'](x[:, :141], mean, std)
            velocity = ns['velocity'](rotations)*math.pi/180*15
        return np.diff(velocity[:, joints], n=2, axis=0)*15**2
    def energy(x):
        return float(np.mean(np.sum(x*x, axis=-1)))
    rows, vectors, physical_errors, original_errors = [], {}, [], []
    for family in ('C', 'E'):
        for spec, before, after, c32, c64 in zip(p['cases'], old[family], new[family],
                                               p[family+'32_cases'], w['branches'][family]['quality_cases']):
            check()
            identity = spec['identity']
            require(all({k: row[k] for k in identity} == identity for row in (before, after))
                    and c32['identity'] == c64['identity'] == identity, 'Original paired identity')
            require(before['baseline'] == after['baseline'], 'Same original E9 reference')
            for key in ('target_sha256', 'conditions_sha256', 'noise_sha256', 'measurement_definition'):
                require(before['candidate'][key] == after['candidate'][key], 'Same original score context')
            endpoints = []
            for case in (c32, c64):
                with np.load(case['arrays_binding']['path'], allow_pickle=False) as z:
                    point = z['candidate_committed'][0].astype(np.float64)
                require(point.shape == (60, 192), 'Actual unique committed frames')
                j, independent = jerk(point), jerk(point, True)
                physical_errors.append(float(np.max(np.abs(j-independent))))
                require(physical_errors[-1] < 1e-8, 'Equivalent quaternion/matrix jerk vectors')
                endpoints.append(j)
            j32, j64 = endpoints
            tag = family+'_case'+str(spec['index'])
            vectors[tag+'_J32'], vectors[tag+'_J64'] = j32, j64
            for region, mask in masks.items():
                for side, ids in groups.items():
                    a, b = j32[mask][:, ids], j64[mask][:, ids]
                    delta = b-a
                    e32, e64, de = energy(a), energy(b), energy(delta)
                    cross = float(np.mean(np.sum(a*delta, axis=-1)))
                    require(abs((e64-e32)-(2*cross+de)) < 1e-7, 'Actual finite vector energy identity')
                    field = 'gesture_jerk/'+region+'/'+side
                    paired_field = 'component_mse/'+field
                    for m, val in [(before['candidate'], e32), (after['candidate'], e64)]:
                        expected = m['self_motion'][field]['prediction_energy']
                        error = abs(val-expected)
                        original_errors.append(error)
                        require(error < 1e-7+1e-9*abs(expected), 'Original saved self-motion values preserved')
                    require(before['candidate']['self_motion'][field]['target_energy'] ==
                            after['candidate']['self_motion'][field]['target_energy'], 'Identical target energy')
                    err32 = before['candidate']['native173'][paired_field]
                    err64 = after['candidate']['native173'][paired_field]
                    values = metrics(e32, e64, de, cross, err32, err64)
                    rows.append(dict(family=family, index=spec['index'], identity=identity, region=region,
                                     side=side, **values))
    families = {}
    for family in ('C', 'E'):
        summary = {}
        for seed in (None, 1234, 4321):
            subset = [row for row in rows if row['family'] == family and row['region'] == 'interior'
                      and (seed is None or row['identity']['seed'] == seed)]
            arms = {}
            for side in groups:
                arm_rows = [row for row in subset if row['side'] == side]
                fields = ['E32_self_energy', 'E64_self_energy', 'increment_energy', 'self_cross_dot',
                          'E32_paired_error_energy', 'E64_paired_error_energy']
                means = [math.fsum(row[key] for row in arm_rows)/len(arm_rows) for key in fields]
                arms[side] = dict(cases=len(arm_rows), **metrics(*means),
                    case_categories=dict(Counter(row['category'] for row in arm_rows)),
                    increment_over_E32_self_RMS_range=[min(row['increment_over_E32_self_RMS'] for row in arm_rows),
                                                       max(row['increment_over_E32_self_RMS'] for row in arm_rows)])
            summary['all_original_seeds' if seed is None else str(seed)] = arms
        families[family] = summary
    with (OUT/'derived_actual_jerk_vectors_v1.npz').open('xb') as f:
        np.savez_compressed(f, **vectors, arm_joint_indices=np.array(joints),
                            joint_names=np.array([names[j] for j in joints]), interior_mask=~seam)
    bounded_json(OUT/'all_case_alignment_v1.json', dict(rows=rows, families=families,
        paired_reference_projection_is_algebraic_not_loaded_target=True))
    for b in bindings:
        require(file_binding(b['path']) == b, 'All original outputs, labels-free scores and source preserved')
    require(not any(n.split('.')[0] in ('torch', 'models', 'datasets', 'trainers') for n in sys.modules), 'No model, dataset, GT or checkpoint reader')
    check()
    result = dict(status='ACTUAL_FINITE_DYNAMIC_ALIGNMENT_TO_SELF_AND_ONE_PAIRED_REFERENCE_DESCRIBED',
        families=families, case_region_arm_rows=len(rows), original_self_energy_parity_max=max(original_errors),
        quaternion_matrix_jerk_parity_max=max(physical_errors),
        no_static_endpoint_probe=True, original_quality_STOP_unchanged=True,
        paired_GT_not_unique_valid_motion=True, independent_causal_target_effect=False,
        no_candidate_selected=True, new_models=0, new_fields=0, new_AD=0, new_updates=0,
        new_motion_generation=0, new_GT_or_label_payload_reads=0, automatic_extension=False, queued_actions=[],
        CPU_seconds=time.monotonic()-started, peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
        bindings=[file_binding(OUT/'plan_v1.json'), file_binding(OUT/'all_case_alignment_v1.json'),
                  file_binding(OUT/'derived_actual_jerk_vectors_v1.npz')])
    bounded_json(OUT/'result_v1.json', result)
    print(json.dumps(dict(status=result['status'], families=families, CPU_seconds=result['CPU_seconds']), ensure_ascii=True))


if __name__ == '__main__':
    main()
