"""Localize the completed common-direction candidate; saved CPU inputs only.

Reuse the AC study's SO(3) pair-energy secant allocation and interior jerk
allocation. Same exposed target caches; no sampling, torch, AD or edits.
"""
import ast
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import psutil
from scipy.spatial.transform import Rotation
from utils.c010_es_owned_process import bounded_json, file_binding, require
from utils.c010_forearm_cross_range_numpy_v1 import features, WEIGHTS, CELLS, training_pair2, FOREARMS

SOURCE = ROOT/'logs/c010_common_finite_real_20261026T002847Z'
OUT = ROOT/'logs/c010_common_saved_costs_v2_20261026'
SEGMENTS = ((0, 30), (30, 40), (40, 50), (50, 60))
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))


def verify(bindings):
    for b in bindings:
        require(file_binding(b['path']) == b, 'Bound saved input changed')


def main():
    started = time.monotonic()
    process = psutil.Process()
    peak = 0
    def check():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        require(time.monotonic()-started < 180 and peak < 2 << 30, 'Bounded CPU localization')
    handoff = read(SOURCE/'final_handoff_v1.json')
    require(handoff['range_supported_sources'] == 4 and handoff['native_regression_count'] == 21
            and handoff['resources_closed'] and handoff['committed_updates'] == 0, 'Completed saved experiment')
    verify(handoff['source_bindings'])
    p = read(SOURCE/'enabled_protocol_v1.json')
    score = read(SOURCE/'actual_run/CPU_readback_v1.json')['source_results']
    worker = read(SOURCE/'actual_run/worker_result_v1.json')
    tree = ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text(encoding='utf-8'))
    names = ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    joints = [i for i, n in enumerate(names) if n in tuple(s+k for s in ('L', 'R') for k in ('Shoulder', 'Arm', 'Arm1', 'Hand'))]
    selected = [names[j] for j in joints]
    groups = {side: [i for i, n in enumerate(selected) if n.startswith(prefix)]
              for side, prefix in (('left_arm', 'L'), ('right_arm', 'R'))}
    require(len(joints) == 8 and all(len(v) == 4 for v in groups.values()), 'Original arm layout')
    mask = np.array([not any(t-3 < s <= t for s in (30, 40, 50)) for t in range(3, 60)])
    times = np.arange(3, 60)[mask]
    require(len(times) == 48, 'Original interior jerk stencils')
    bindings = [file_binding(x) for x in (__file__, SOURCE/'final_handoff_v1.json',
        SOURCE/'enabled_protocol_v1.json', SOURCE/'actual_run/CPU_readback_v1.json',
        SOURCE/'actual_run/worker_result_v1.json', ROOT/'datasets/beat_bvh_layout.py',
        ROOT/'assets/analyze_c010_AC_saved_coupling_v2.py', ROOT/'utils/c010_forearm_cross_range_numpy_v1.py',
        ROOT/'utils/c010_es_owned_process.py', ROOT/'logs/c010_common_saved_costs_20261026/failure_v1.json')]
    cases = []
    for row, s, w in zip(p['cohort'], score, worker['cases']):
        require(row['identity'] == s['identity'], 'Original ordered cohort')
        b = w['manifest_binding']; verify([b]); m = read(b['path'])
        require(m['identity'] == row['identity'], 'Saved candidate identity')
        item = dict(index=row['index'], identity=row['identity'], baseline=row['baseline_arrays_binding'],
                    plus=m['arrays_binding'], statistics_and_features=row['cached_TRAIN_target_binding'])
        cases.append(item)
        bindings.extend([b, item['baseline'], item['plus'], item['statistics_and_features']])
    verify(bindings)
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'frozen_plan_v1.json', dict(inputs=bindings, cases=cases,
        new_information='Exact localization of the new common candidate21 native costs, not the prior AC substitution.',
        method='Original ordered pair SO3 energy secant allocation to whole-arm absolute error; original48 interior jerk stencils.',
        target_access='Reuse56 target amplitude scalars in original scoring JSON; parse4 existing exposed target-motion/statistics caches for original float64 range geometry. No new labels.',
        descriptive_only=True, new_quality_gates=0, CPU_seconds=180, RSS_bytes=2 << 30, output_bytes=32 << 20,
        model_calls=0, AD=0, updates=0, parameter_points_created=0, queued_actions=[]))
    saved = {}; amplitude_rows = []; jerk_rows = []; range_rows = []; checks = []; parity = []
    def equal(actual, expected, kind):
        e = abs(actual-expected)
        require(e <= 1e-10+1e-10*abs(expected), 'Original scalar/allocation parity: '+kind)
        parity.append(dict(kind=kind, error=e))
    for c, scored in zip(cases, score):
        check(); i = c['index']; pair = {}; jerk = {}
        with np.load(c['statistics_and_features']['path'], allow_pickle=False) as z:
            mean = z['mean'].astype(np.float64); std = np.maximum(z['std'].astype(np.float64), .01)
            target_features = features(training_pair2(z['target'], mean, std, names), FOREARMS)
        require(mean.shape == std.shape == (141,) and target_features.shape == (2, 6), 'Original cached units')
        for tag in ('baseline', 'plus'):
            with np.load(c[tag]['path'], allow_pickle=False) as z: x = z['candidate_committed'].copy()
            require(x.shape == (1, 60, 192) and x.dtype == np.float32 and np.isfinite(x).all(), 'Saved complete capture')
            aa = (x[0, :, :141].astype(np.float64)*std+mean).reshape(60, 47, 3)[:, joints]
            R = Rotation.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(60, 8, 3, 3)
            v = Rotation.from_matrix((R[:, None].swapaxes(-1, -2)@R[None, :]).reshape(-1, 3, 3)).as_rotvec().reshape(60, 60, 8, 3)
            pair[tag] = np.sum(v*v, axis=-1)
            velocity = Rotation.from_matrix((R[:-1].swapaxes(-1, -2)@R[1:]).reshape(-1, 3, 3)).as_rotvec().reshape(59, 8, 3)*15
            jerk[tag] = np.diff(velocity, n=2, axis=0)*225
            saved[f'c{i}_{tag}_pair2'] = pair[tag]; saved[f'c{i}_{tag}_jerk'] = jerk[tag]
        saved[f'c{i}_target_features'] = target_features
        for original in scored['native_rows']:
            a, b, side = original['start'], original['stop'], original['group']; ids = groups[side]
            A = {tag: float(np.sqrt(pair[tag][a:b, a:b][:, :, ids].mean())) for tag in pair}
            T = original['amplitude_radians']['target']
            for tag in pair:
                equal(A[tag], original['amplitude_radians'][tag], 'amplitude')
                equal(abs(A[tag]-T), original['absolute_GT_errors_radians'][tag], 'absolute_error')
            dA = A['plus']-A['baseline']; dError = abs(A['plus']-T)-abs(A['baseline']-T)
            equal(dError, original['plus_error_change'], 'original_delta')
            factor = dError/dA if dA != 0 else 0.
            # Each cell is contribution to this row's whole-arm absolute-error delta.
            delta = pair['plus'][a:b, a:b][:, :, ids]-pair['baseline'][a:b, a:b][:, :, ids]
            cells = factor*delta/((b-a)**2*len(ids)*(A['plus']+A['baseline']))
            segments = [(max(a, x), min(b, y)) for x, y in SEGMENTS if max(a, x) < min(b, y)]
            jc = []
            for k, j in enumerate(ids):
                cp = [[float(cells[x-a:y-a, u-a:v-a, k].sum()) for u, v in segments] for x, y in segments]
                jc.append(dict(joint=selected[j], error_contribution=float(cells[:, :, k].sum()), pair_contributions=cp))
            within = sum(float(cells[x-a:y-a, x-a:y-a].sum()) for x, y in segments)
            cross = float(cells.sum())-within
            equal(sum(j['error_contribution'] for j in jc), dError, 'amplitude_allocation')
            equal(within+cross, dError, 'within_cross_allocation')
            forearm = next(j['error_contribution'] for j in jc if j['joint'].endswith('Arm1'))
            harmful_mass = sum(max(0., j['error_contribution']) for j in jc)
            top = max(jc, key=lambda j:j['error_contribution'])
            amplitude_rows.append(dict(index=i, identity=c['identity'], side=side, span=[a, b], amplitudes=A,
                target_amplitude_reused=T, signed_errors={tag:A[tag]-T for tag in A}, error_delta=dError,
                regression=original['plus_error_change'] > 0, secant_factor=factor, segments=segments,
                within_error_contribution=within, cross_error_contribution=cross, forearm_error_contribution=forearm,
                other_joints_error_contribution=dError-forearm, joint_contributions=jc,
                largest_harmful_joint=top['joint'] if harmful_mass > 0 else None,
                forearm_share_of_positive_joint_mass=max(0., forearm)/harmful_mass if harmful_mass else None))
        for metric, ids in [('jerk_left', groups['left_arm']), ('jerk_right', groups['right_arm']), ('jerk_right_hand', [selected.index('RHand')])]:
            energy = {tag:float(np.mean(np.sum(jerk[tag][mask][:, ids]**2, axis=-1))) for tag in jerk}
            rms = {tag:math.sqrt(e) for tag, e in energy.items()}
            for tag in rms: equal(rms[tag], scored['metrics'][tag][metric], metric)
            cell = (np.sum(jerk['plus'][mask][:, ids]**2, axis=-1)-np.sum(jerk['baseline'][mask][:, ids]**2, axis=-1))/(48*len(ids)*sum(rms.values()))
            jc = []
            for k, j in enumerate(ids):
                jc.append(dict(joint=selected[j], RMS_contribution=float(cell[:, k].sum()),
                    segment_contributions=[float(cell[(times >= a)&(times < b), k].sum()) for a, b in SEGMENTS]))
            d = rms['plus']-rms['baseline']; equal(sum(j['RMS_contribution'] for j in jc), d, 'jerk_allocation')
            jerk_rows.append(dict(index=i, identity=c['identity'], metric=metric, energies=energy, RMS=rms,
                change=d, regression=metric in scored['decision']['metric_regressions'], joints=jc))
        f = {tag:features(pair[tag], selected) for tag in pair}
        loss_cells = {tag:.5*WEIGHTS[None, :]*(f[tag]-target_features)**2 for tag in pair}
        for tag in pair: equal(float(loss_cells[tag].sum()), scored['metrics'][tag]['range'], 'range')
        cells = []
        for j, name in enumerate(('LArm1', 'RArm1')):
            for k, (s, t) in enumerate(CELLS):
                cells.append(dict(joint=name, segment_pair=[list(SEGMENTS[s]), list(SEGMENTS[t])],
                    squared_feature_errors={tag:float(f[tag][j,k]-target_features[j,k]) for tag in pair},
                    loss_change=float(loss_cells['plus'][j,k]-loss_cells['baseline'][j,k])))
        change = scored['metrics']['plus']['range']-scored['metrics']['baseline']['range']
        equal(sum(c['loss_change'] for c in cells), change, 'range_allocation')
        range_rows.append(dict(index=i, identity=c['identity'], loss_change=change,
            improved_feature_cells=sum(c['loss_change'] < 0 for c in cells), worsened_feature_cells=sum(c['loss_change'] > 0 for c in cells), cells=cells))
    with (OUT/'derived_geometry_v1.npz').open('xb') as f: np.savez_compressed(f, **saved)
    failures = [r for r in amplitude_rows if r['regression']]
    require(len(amplitude_rows) == 56 and len(failures) == 21, 'Same original56 coordinates,21 regressions')
    summaries = []
    for i, c in enumerate(cases):
        rr = [r for r in failures if r['index'] == i]
        summaries.append(dict(index=i, identity=c['identity'], regressions=len(rr),
            block_regressions=sum(r['span'] != [0,60] for r in rr), full_regressions=sum(r['span'] == [0,60] for r in rr),
            forearm_largest_harmful_joint=sum(r['largest_harmful_joint'].endswith('Arm1') for r in rr),
            forearm_net_harmful=sum(r['forearm_error_contribution'] > 0 for r in rr),
            other_joints_net_harmful=sum(r['other_joints_error_contribution'] > 0 for r in rr),
            full_span_partitions=[dict(side=r['side'], delta=r['error_delta'], within=r['within_error_contribution'], cross=r['cross_error_contribution']) for r in amplitude_rows if r['index']==i and r['span']==[0,60]],
            amplitude_failures=[dict(side=r['side'],span=r['span'],delta=r['error_delta'],largest_harmful_joint=r['largest_harmful_joint'],forearm=r['forearm_error_contribution'],other=r['other_joints_error_contribution']) for r in rr]))
    check(); verify(bindings)
    require('torch' not in sys.modules, 'No torch/model/AD imports')
    result = dict(status='NEW_COMMON_CANDIDATE_SAVED_COST_LOCALIZATION_COMPLETE_NOT_REPAIR',
        joint_order=selected, groups=groups, segments=SEGMENTS, jerk_times=times.tolist(),
        amplitude_rows=amplitude_rows, jerk_rows=jerk_rows, range_rows=range_rows, summaries=summaries,
        parity_checks=len(parity), maximum_parity_error=max(x['error'] for x in parity),
        target_motion_member_reads=4, cached_target_statistics_archives=4, archived_target_amplitude_scalars_reused=56,
        target_geometry_recomputed=4, new_direct_label_payload_reads=0, development_label_payload_reads=0, sealed_label_payload_reads=0,
        new_geometry_tracks=8, new_model_calls=0, new_sampling=0, AD=0, updates=0, parameter_points_created=0,
        new_quality_gates=0, quality_STOP_unchanged=True, training_admitted=False,
        CPU_seconds=time.monotonic()-started, peak_RSS_bytes=peak,
        plan_binding=file_binding(OUT/'frozen_plan_v1.json'), geometry_binding=file_binding(OUT/'derived_geometry_v1.npz'), queued_actions=[])
    bounded_json(OUT/'analysis_result_v1.json', result)
    print(json.dumps({k:result[k] for k in ('status','CPU_seconds','peak_RSS_bytes','parity_checks','maximum_parity_error')}))
    print(json.dumps(summaries, ensure_ascii=False))


if __name__ == '__main__':
    main()
