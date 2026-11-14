"""GT-free numerical line-integral account of two saved actual endpoints.

The straight connection is an accounting convention, not an ODE rollout,
parameter path, candidate, gain choice, or independent causal decomposition.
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

OLD = ROOT/'logs/c010_E32_stage_trace_20261026/actual_run'
NEW = ROOT/'logs/c010_E64_shadow_observation_single_20261026T201329Z'
ACCOUNT = ROOT/'logs/c010_E64_shadow_difference_accounting_CPU_20261027'
LOCAL = ROOT/'logs/c010_E64_new_learning_AC_self_motion_CPU_20261027'
QUALITY = ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z'
OUT = ROOT/'logs/c010_E64_actual_increment_jerk_account_CPU_20261027'
H = 1e-5


def read(p):
    p = Path(p)
    require(p.stat().st_size < 8 << 20, 'Bounded saved JSON')
    return json.loads(p.read_text('utf8'))


def main():
    require(not OUT.exists(), 'Exclusive actual-increment account')
    start = time.monotonic()
    p = read(NEW/'enabled_protocol_v1.json')
    prior = read(LOCAL/'plan_v1.json')
    prior_result = read(LOCAL/'result_v1.json')
    account = read(ACCOUNT/'result_v1.json')
    require(prior['identity'] == account['identity'] == p['case']['identity'], 'One fixed case')
    require(prior_result['matrix_quaternion_direction_signs_identical'], 'Completed local predecessor')
    stats = read(QUALITY/'enabled_protocol_v1.json')['stats']
    spectrum = ROOT/'assets/analyze_v5_physical_motion_spectrum.py'
    layout = ROOT/'datasets/beat_bvh_layout.py'
    old_metrics = ROOT/'logs/c010_E32_authorized_single_20261026T060759Z/quality_actual/paired_metrics_v1.json'
    paths = [Path(__file__), NEW/'enabled_protocol_v1.json', LOCAL/'plan_v1.json', LOCAL/'result_v1.json',
             ACCOUNT/'result_v1.json', ACCOUNT/'scalar_readback_v1.json',
             ACCOUNT/'derived_difference_accounting_v1.npz',
             OLD/'capture/capture_arrays_v1.npz', NEW/'actual_run/capture/capture_arrays_v1.npz',
             old_metrics, QUALITY/'actual_run/metrics_v1.json', spectrum, layout]
    bindings = [file_binding(x) for x in paths] + list(stats.values())
    OUT.mkdir(exist_ok=False)
    plan = dict(status='SAVED_ACTUAL_ENDPOINT_STRAIGHT_CONNECTION_ACCOUNT_ONLY', identity=prior['identity'],
                bindings=bindings, segments=prior['segments'], quadrature_orders=[8, 16],
                normalized_FD_steps=[H, H/2], FD_atol=prior['FD_atol'], FD_rtol=prior['FD_rtol'],
                components=['learned_DC', 'learned_AC', 'context_DC', 'context_AC', 'arithmetic'],
                numerical_tolerance_source=str(LOCAL/'plan_v1.json'),
                path='x32 + t*(x64-x32), t in [0,1]; fixed numerical integration, no point selection',
                attribution_path_dependent=True, causal_component_effects=False,
                virtual_motion_export=False, new_candidate=False, gain_selection=False,
                amplitude_pose_costs='NOT_EVALUATED', CPU_seconds=60, RSS_bytes=256 << 20,
                output_bytes=8 << 20, new_models=0, new_fields=0, new_AD=0, new_updates=0, new_labels=0)
    bounded_json(OUT/'plan_v1.json', plan)
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation

    def check():
        require(time.monotonic()-start < 60 and psutil.Process().memory_info().rss < 256 << 20,
                'CPU60s/256MiB limit')

    for b in bindings:
        require(file_binding(b['path']) == b, 'Fixed input binding')
    helper_nodes = [n for n in ast.parse(spectrum.read_text('utf8')).body
                    if isinstance(n, ast.FunctionDef) and n.name in ('axis_angle_rotations', 'velocity')]
    require(len(helper_nodes) == 2, 'Exact original geometry helpers')
    ns = dict(np=np, Rotation=Rotation, math=math)
    exec(compile(ast.fix_missing_locations(ast.Module(body=helper_nodes, type_ignores=[])), str(spectrum), 'exec'), ns)
    names = ast.literal_eval(next(n.value for n in ast.parse(layout.read_text('utf8')).body
                                 if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and
                                 t.id == 'CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    arm = p['arm_coordinates']
    ids = {side: [j for j, name in enumerate(names) if 3*j in arm and name.startswith(prefix)]
           for side, prefix in [('left_arm', 'L'), ('right_arm', 'R')]}
    seam = np.array([any(t-3 < s <= t for s in (30, 40, 50)) for t in range(3, 60)])
    masks = dict(full=np.ones(57, dtype=bool), interior=~seam, seam=seam)
    metrics = ['gesture_jerk/'+region+'/'+side for side in ids for region in masks]
    mean = np.load(stats['aa_mean']['path'], allow_pickle=False).astype(np.float64)
    std = np.maximum(np.load(stats['aa_std']['path'], allow_pickle=False).astype(np.float64), .01)
    endpoints = []
    for path in [OLD/'capture/capture_arrays_v1.npz', NEW/'actual_run/capture/capture_arrays_v1.npz']:
        with np.load(path, allow_pickle=False) as z:
            endpoints.append(z['candidate_committed'][0].astype(np.float64))
    x32, x64 = endpoints
    require(x32.shape == x64.shape == (60, 192), 'Actual saved 60-frame endpoints')
    other = [i for i in range(192) if i not in arm]
    require(np.array_equal(x32[:, other], x64[:, other]), 'Non-arm coordinates unchanged')
    delta = x64-x32
    components = {key: np.zeros_like(x32) for key in plan['components']}
    with np.load(ACCOUNT/'derived_difference_accounting_v1.npz', allow_pickle=False) as z:
        for w, (a, b) in enumerate(plan['segments']):
            d = z['w%d_learned' % w].sum(axis=0)
            c = (z['w%d_head_response' % w]+z['w%d_parent_response' % w]).sum(axis=0)
            for prefix, v in [('learned', d), ('context', c)]:
                dc = np.broadcast_to(v.mean(axis=0), v.shape)
                components[prefix+'_DC'][a:b, arm] = dc
                components[prefix+'_AC'][a:b, arm] = v-dc
            components['arithmetic'][a:b, arm] = z['w%d_rounding' % w].sum(axis=0)
    closure = float(np.max(np.abs(sum(components.values())-delta)))
    require(closure < 1e-12, 'Saved field account equals actual endpoint increment')
    scales = {key: math.sqrt(float(np.mean(v[:, arm]**2))) for key, v in components.items()}
    require(all(v > 0 for v in scales.values()), 'Nonzero accounted components')

    def values(point, quaternion=False):
        check()
        if quaternion:
            aa = (point[:, :141]*std+mean).reshape(60, 47, 3)
            first = Rotation.from_rotvec(aa[:-1].reshape(-1, 3))
            last = Rotation.from_rotvec(aa[1:].reshape(-1, 3))
            velocity = (first.inv()*last).as_rotvec().reshape(59, 47, 3)*15
        else:
            rotations = ns['axis_angle_rotations'](point[:, :141], mean, std)
            velocity = ns['velocity'](rotations)*math.pi/180*15
        jerk = np.diff(velocity, n=2, axis=0)*15**2
        return np.array([math.sqrt(float(np.mean(np.sum(jerk[mask][:, group]**2, axis=-1))))
                         for group in ids.values() for mask in masks.values()])

    endpoints_values = [values(x) for x in endpoints]
    saved32 = read(old_metrics)['cases'][0]
    saved64 = read(QUALITY/'actual_run/metrics_v1.json')['recipes']['E'][0]
    parity = []
    for saved, val in zip([saved32, saved64], endpoints_values):
        require({k: saved[k] for k in p['case']['identity']} == p['case']['identity'], 'Original metric identity')
        for i, metric in enumerate(metrics):
            expected = math.sqrt(saved['candidate']['self_motion'][metric]['prediction_energy'])
            error = abs(val[i]-expected)
            require(error < 1e-7+1e-9*abs(expected), 'Both original endpoint metrics preserved')
            parity.append(error)
    records, integrals, numerical_bounds = [], {}, {}
    largest_physical_parity = 0.
    for order in plan['quadrature_orders']:
        nodes, weights = np.polynomial.legendre.leggauss(order)
        nodes, weights = (nodes+1)/2, weights/2
        integral = {key: np.zeros(6) for key in components}
        bound = np.zeros(6)
        for t, weight in zip(nodes, weights):
            anchor = x32+float(t)*delta
            for key, raw in components.items():
                unit = raw/scales[key]
                fd, secondary = [], []
                for step in plan['normalized_FD_steps']:
                    a, b = values(anchor+step*unit), values(anchor-step*unit)
                    qa, qb = values(anchor+step*unit, True), values(anchor-step*unit, True)
                    largest_physical_parity = max(largest_physical_parity, float(np.max(np.abs(a-qa))), float(np.max(np.abs(b-qb))))
                    require(largest_physical_parity < 1e-9, 'Matrix/quaternion values agree')
                    fd.append((a-b)/(2*step))
                    secondary.append((qa-qb)/(2*step))
                tolerance = plan['FD_atol']+plan['FD_rtol']*np.maximum(np.abs(fd[0]), np.abs(fd[1]))
                require(np.all(np.abs(fd[0]-fd[1]) <= tolerance), 'Two inherited FD resolutions agree')
                require(np.all(np.abs(fd[1]-secondary[1]) <= tolerance), 'Independent geometry derivative agreement')
                contribution = fd[1]*scales[key]
                integral[key] += float(weight)*contribution
                bound += float(weight)*tolerance*scales[key]
                records.append(dict(order=order, node=float(t), weight=float(weight), component=key,
                                    raw_scale=scales[key], derivative_h=fd[0].tolist(), derivative_half_h=fd[1].tolist(),
                                    quaternion_half_h=secondary[1].tolist(), contribution=contribution.tolist(),
                                    numerical_tolerance=tolerance.tolist()))
        integrals[str(order)] = {key: v.tolist() for key, v in integral.items()}
        numerical_bounds[str(order)] = bound.tolist()
    actual_change = endpoints_values[1]-endpoints_values[0]
    rows = []
    for i, name in enumerate(metrics):
        high = {key: integrals['16'][key][i] for key in components}
        low = {key: integrals['8'][key][i] for key in components}
        tol = numerical_bounds['16'][i]+numerical_bounds['8'][i]+1e-7
        order_difference = max(abs(high[k]-low[k]) for k in high)
        require(order_difference <= tol, 'Fixed quadratures numerically agree; no adaptive nodes')
        closure_error = abs(math.fsum(high.values())-float(actual_change[i]))
        require(closure_error <= tol, 'Finite metric change closes at inherited numerical resolution')
        rows.append(dict(metric=name, E32=float(endpoints_values[0][i]), E64=float(endpoints_values[1][i]),
                         actual_change=float(actual_change[i]), straight_connection_contributions=high,
                         quadrature_order_max_difference=order_difference, closure_absolute_error=closure_error,
                         numerical_agreement_tolerance=tol))
    bounded_json(OUT/'quadrature_readings_v1.json', dict(metrics=metrics, records=records,
                 integrals=integrals, numerical_bounds=numerical_bounds))
    for b in bindings:
        require(file_binding(b['path']) == b, 'All originals unchanged')
    require(not any(n.split('.')[0] in ('torch', 'models', 'trainers') for n in sys.modules), 'No model/checkpoint/AD imports')
    check()
    result = dict(status='ACTUAL_ENDPOINT_FINITE_JERK_CHANGE_NUMERICALLY_ACCOUNTED_NOT_CAUSAL_OR_CANDIDATE',
                  identity=p['case']['identity'], components_raw_RMS=scales, rows=rows,
                  endpoint_coordinate_closure_max=closure, original_metric_parity_max=max(parity),
                  matrix_quaternion_value_parity_max=largest_physical_parity,
                  fixed_quadrature_nodes=24, numerical_point_evaluations=len(records)*8+2,
                  attribution_path_dependent=True, no_component_removal_or_model_intervention=True,
                  amplitude_pose_costs='NOT_EVALUATED', original_quality_STOP_unchanged=True,
                  new_models=0, new_fields=0, new_AD=0, new_updates=0, new_labels=0,
                  queued_actions=[], automatic_extension=False,
                  CPU_seconds=time.monotonic()-start, peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
                  bindings=[file_binding(OUT/'plan_v1.json'), file_binding(OUT/'quadrature_readings_v1.json')])
    bounded_json(OUT/'result_v1.json', result)
    print(json.dumps(dict(status=result['status'], rows=rows, scales=scales, CPU_seconds=result['CPU_seconds'],
                         peak_RSS_bytes=result['peak_RSS_bytes']), ensure_ascii=True))


if __name__ == '__main__':
    main()
