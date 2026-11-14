"""Compare newly observed case1 with the existing case0 stage archive.

No endpoint probes, physical rescoring, model calls, targets, or parameter fit.
"""
import ast
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import bounded_json, file_binding, require
from utils.c010_E64_shadow_observer_v1 import weighted_project, project
OLD = ROOT/'logs/c010_E64_shadow_observation_single_20261026T201329Z'
POINTER = ROOT/'logs/c010_E64_existing_seed_contrast_CPU_20261027/launch_pointer_v1.json'
PANEL = ROOT/'logs/c010_CE64_source_seed_joint_support_CPU_20261027/panel_v1.json'


def read(p):
    p = Path(p)
    require(p.stat().st_size < 8 << 20, 'Bounded metadata')
    return json.loads(p.read_text('utf8'))


def main():
    started = time.monotonic()
    new = Path(read(POINTER)['run_root'])
    out = new/'two_existing_seed_analysis_v2'
    require(not out.exists(), 'Exclusive paired-seed stage analysis')
    sources = [(1234, OLD), (4321, new)]
    protocols = {seed: read(folder/'enabled_protocol_v1.json') for seed, folder in sources}
    generations = {seed: read(folder/'actual_run/generation_result_v1.json') for seed, folder in sources}
    for seed, folder in sources:
        require((folder/'actual_run/completion_v1.json').is_file(), 'Native observation complete before comparison')
        g = generations[seed]
        require(g['failure'] is None and g['fields'] == 1600 and g['same_hidden_checks'] == 800
                and g['arrays_equal_to_original'] == 34 and g['states_unchanged'], 'Exact untouched original replay')
    a, b = (protocols[seed] for seed in (1234, 4321))
    require({k: v for k, v in a['case']['identity'].items() if k != 'seed'} ==
            {k: v for k, v in b['case']['identity'].items() if k != 'seed'}, 'Same original source')
    require(all(a[key] == b[key] for key in ('parent', 'endpoint32', 'endpoint64', 'arm_coordinates', 'limits')),
            'Only existing noise branch differs, not endpoints/parent')
    paths = [Path(__file__), POINTER, PANEL, ROOT/'utils/c010_E64_shadow_observer_v1.py',
             ROOT/'utils/c010_E32_stage_observer_v1.py', ROOT/'datasets/beat_bvh_layout.py']
    for seed, folder in sources:
        paths += [folder/'enabled_protocol_v1.json']+[folder/'actual_run'/n for n in
                 ('generation_result_v1.json', 'stage_analysis_v1.json', 'completion_v1.json', 'trace_arrays_v1.npz')]
        p = protocols[seed]
        paths += [Path(p['case']['arrays_binding']['path']), Path(p['case32']['arrays_binding']['path']),
                  Path(p['case']['component_manifest_binding']['path'])]
    bindings = list({str(path): file_binding(path) for path in paths}.values())
    out.mkdir(exist_ok=False)
    plan = dict(status='PAIR_EXISTING_NOISE_BRANCHES_OBSERVED_HEAD_RESPONSES_ONLY', bindings=bindings,
                seeds=[1234, 4321], identity_without_seed={k: v for k, v in a['case']['identity'].items() if k != 'seed'},
                segments=[[0, 30], [30, 40], [40, 50], [50, 60]],
                readouts=['instantaneous DC/AC and cross-seed cosine', 'integrated direct increment',
                          'actual saved endpoint increment', 'endpoint-minus-direct remainder'],
                remainder_is_independently_measured_feedback=False,
                no_physics_rescoring=True, no_endpoint_perturbation=True, no_gain_selection=True,
                causal_component_effects=False, independent_confirmation=False,
                CPU_seconds=60, RSS_bytes=512 << 20, output_bytes=32 << 20,
                analysis_model_calls=0, analysis_updates=0, analysis_labels=0)
    bounded_json(out/'plan_v1.json', plan)
    import numpy as np
    import psutil
    def check():
        require(time.monotonic()-started < 60 and psutil.Process().memory_info().rss < 512 << 20, 'CPU60s/512MiB')
    names = ast.literal_eval(next(n.value for n in ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf8')).body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    arm = a['arm_coordinates']
    groups = {side: [i for i, coord in enumerate(arm) if names[coord//3].startswith(prefix)]
              for side, prefix in [('left_arm', 'L'), ('right_arm', 'R')]}
    groups['all_arms'] = list(range(24))
    fields, grids, times, direct, actual, outputs = {}, {}, {}, {}, {}, {}
    for seed, folder in sources:
        check()
        with np.load(folder/'actual_run/trace_arrays_v1.npz', allow_pickle=False) as z:
            fields[seed] = z['candidate_residual'].astype(np.float64)-z['candidate_shadow32'].astype(np.float64)
            grids[seed], times[seed] = z['solver_grid'], z['model_times']
        endpoints = []
        for key in ('case32', 'case'):
            with np.load(protocols[seed][key]['arrays_binding']['path'], allow_pickle=False) as z:
                endpoints.append(z['candidate_committed'][0][:, arm].astype(np.float64))
        actual[seed] = endpoints[1]-endpoints[0]
        direct[seed] = np.zeros((60, 24), dtype=np.float64)
    require(np.array_equal(grids[1234], grids[4321]) and np.array_equal(times[1234], times[4321]), 'Same original times/grid')
    h = np.diff(grids[1234].astype(np.float64)); rk = np.array([1., 2., 2., 1.])
    weights = np.abs(h)[:, None]*rk[None, :]/6
    rows = []
    def cosine(x, y):
        norm = float(np.linalg.norm(x)*np.linalg.norm(y))
        return None if norm == 0 else float(np.sum(x*y))/norm
    for w, (start, end) in enumerate(plan['segments']):
        local_start = 0 if w == 0 else 20
        window = {seed: fields[seed][w, :, :, local_start:30] for seed in plan['seeds']}
        for seed in plan['seeds']:
            d = window[seed]
            direct[seed][start:end] = (d*rk[None, :, None, None]*h[:, None, None, None]/6).sum(axis=(0, 1))
            outputs['seed%d_w%d_direct_field' % (seed, w)] = d
        for group, ids in groups.items():
            x, y = (window[seed][..., ids] for seed in plan['seeds'])
            mx, my = x.mean(axis=-2, keepdims=True), y.mean(axis=-2, keepdims=True)
            def weighted_cosine(u, v):
                dot = float(np.sum(weights*np.mean(u*v, axis=(-2, -1))))
                norm = math.sqrt(float(np.sum(weights*np.mean(u*u, axis=(-2, -1))))*
                                 float(np.sum(weights*np.mean(v*v, axis=(-2, -1)))))
                return None if norm == 0 else dot/norm
            row = dict(window=w, group=group, seed1234=weighted_project(x, weights, np),
                       seed4321=weighted_project(y, weights, np), cross_seed_cosine=weighted_cosine(x, y),
                       cross_seed_DC_cosine=weighted_cosine(mx, my), cross_seed_AC_cosine=weighted_cosine(x-mx, y-my))
            if group == 'all_arms':
                for seed in plan['seeds']:
                    original = read(dict(sources)[seed]/'actual_run/stage_analysis_v1.json')['windows'][w]['learned_increment_same_hidden']
                    for key, value in row['seed'+str(seed)].items():
                        require(abs(value-original[key]) < 1e-12, 'Original all-arm weighted projection preserved')
            rows.append(row)
    vectors = {}
    for seed in plan['seeds']:
        vectors['seed%d_direct' % seed] = direct[seed]
        vectors['seed%d_actual_increment' % seed] = actual[seed]
        vectors['seed%d_endpoint_remainder' % seed] = actual[seed]-direct[seed]
    def segment_ac(x):
        y = x.copy()
        for start, end in plan['segments']:
            y[start:end] -= y[start:end].mean(axis=0)
        return y
    vector_rows = []
    for name in ('direct', 'actual_increment', 'endpoint_remainder'):
        for group, ids in groups.items():
            x, y = (vectors['seed%d_%s' % (seed, name)][:, ids] for seed in plan['seeds'])
            ax, ay = segment_ac(x), segment_ac(y)
            vector_rows.append(dict(term=name, group=group,
                seed1234=dict(RMS=math.sqrt(float(np.mean(x*x))), segment_AC_RMS=math.sqrt(float(np.mean(ax*ax)))),
                seed4321=dict(RMS=math.sqrt(float(np.mean(y*y))), segment_AC_RMS=math.sqrt(float(np.mean(ay*ay)))),
                cross_seed_cosine=cosine(x, y), cross_seed_segment_AC_cosine=cosine(ax, ay)))
    with (out/'derived_observed_vectors_v1.npz').open('xb') as f:
        np.savez_compressed(f, **outputs, **vectors, weights=weights)
    case_rows = [row for row in read(PANEL)['cases'] if row['family'] == 'E' and row['source_index'] == 0]
    require([row['identity']['seed'] for row in case_rows] == plan['seeds'], 'Both original quality records, unselected')
    for binding in bindings:
        require(file_binding(binding['path']) == binding, 'All observed originals unchanged')
    require(not any(n.split('.')[0] in ('torch', 'models', 'trainers', 'datasets') for n in sys.modules), 'No model/GT reader')
    check()
    result = dict(status='TWO_EXISTING_NOISE_BRANCH_HEAD_RESPONSES_COMPARED_NOT_CAUSAL_OR_QUALITY',
        instantaneous_windows=rows, integrated_and_actual_vectors=vector_rows,
        existing_case_core=[dict(identity=row['identity'], core=row['core'], original_cost_regressions=row['original_cost_regressions']) for row in case_rows],
        remainder_not_independently_measured_feedback=True, original_quality_STOP_unchanged=True,
        actual_new_observation_fields=1600, actual_new_shadow_head32_calls=800,
        AD=0, updates=0, optimizer_instances=0, label_payload_reads=0, new_seeds=0,
        default_promotion=False, automatic_extension=False, queued_actions=[],
        CPU_seconds=time.monotonic()-started, peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
        bindings=[file_binding(out/'plan_v1.json'), file_binding(out/'derived_observed_vectors_v1.npz')])
    bounded_json(out/'result_v1.json', result)
    print(json.dumps(dict(status=result['status'], instantaneous_windows=rows,
                         integrated_and_actual_vectors=vector_rows, CPU_seconds=result['CPU_seconds']), ensure_ascii=True))


if __name__ == '__main__':
    main()
