"""Score a supplied 50-frame observation with explicit metric support."""
import math
import os
import time

from assets import c010_e9_larm_commit_feedback_admission as admission


pair, med, joint = admission.pair, admission.med, admission.joint
ROOT, CURRENT = admission.ROOT, admission.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_larm_feedback_partial_metric_support_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '88e4f7f81fb5be4b7ded39182ac8f32bde5a960d237d1dea211e05038d08cc79'
OUT = ROOT / 'logs/c010_fm_e9_larm_feedback_observed_score_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_FEEDBACK_OBSERVED_SCORE_FIXTURE'
LIMIT = 30


def score_observed(prediction, target, statistics, skeleton):
    """Return observed values and their supports, without issuing any gate receipt.

    The caller owns source authentication and the generation/label barrier.
    """
    from assets import c010_e9_larm_feedback_partial_metric_support as support_audit
    from utils import c010_arm_screen_metrics as metric

    deps = metric._dependencies()
    from utils.rollout_objectives import _amplitude

    np, torch = deps['np'], deps['torch']
    gate = metric.gate
    p = metric._array(prediction, (50, 192), 'prediction', np)
    t = metric._array(target, (50, 192), 'target', np)
    gate.require(isinstance(statistics, dict) and set(statistics) == set(metric.STATS), 'Four statistics required')
    stats = {key: metric._array(statistics[key], (141 if key.startswith('aa_') else 51,), key, np)
             for key in metric.STATS}
    gate.require((stats['aa_std'] >= 0).all() and (stats['face_std'] > 0).all(), 'Valid normalization scales')
    skeleton = metric._source(skeleton, deps['names'], np)
    fields = support_audit.analyze(gate, deps['support'], 50)['fields']
    dt = metric.DT
    dt_stats = dict(mean_axis_angle=stats['aa_mean'], std_axis_angle=stats['aa_std'],
                    face_mean=stats['face_mean'], face_std=stats['face_std'])
    rp, fp = deps['physical'](torch.from_numpy(p[None]), **dt_stats)
    rt, ft = deps['physical'](torch.from_numpy(t[None]), **dt_stats)
    ag, af = deps['temporal'](rp, fp, dt)
    tg, tf = deps['temporal'](rt, ft, dt)
    gestures, faces = deps['groups'](deps['names'])
    groups = gestures | faces
    gesture_error = [deps['rotation_log'](rp.transpose(-1, -2) @ rt).square().sum(-1)]
    gesture_error += [(a-b).square().sum(-1) for a, b in zip(ag, tg)]
    errors = dict(zip(gate.GESTURE_COMPONENTS + gate.FACE_COMPONENTS,
                      gesture_error + [(a-b).square() for a, b in zip(af, tf)]))
    orders = {name: i % 4 for i, name in enumerate(errors)}
    self_terms = {'gesture': (ag, tg), 'face': (af[1:], tf[1:])}
    angles = torch.linalg.vector_norm(ag[0], dim=-1) * dt
    amplitude = {}
    for span in (*gate.BLOCKS[:5], '0:50'):
        start, stop = map(int, span.split(':'))
        amplitude[span] = tuple(_amplitude(r[:, start:stop], f[:, start:stop], gestures, faces, stop-start, dt)[0]
                                for r, f in ((rp, fp), (rt, ft)))

    aa = [(value[:, :141] * np.maximum(stats['aa_std'], .01) + stats['aa_mean']).reshape(50, 47, 3)
          for value in (p, t)]
    nodes = [skeleton['joint_nodes'][deps['names'].index(name)] for name in ('LHand', 'RHand')]
    wrist_p, wrist_t = (deps['fk'](value, skeleton)[2][:, nodes] for value in aa)
    world_terms = [(wrist_p, wrist_t)] + [(np.diff(wrist_p, n=order, axis=0)/dt**order,
                                           np.diff(wrist_t, n=order, axis=0)/dt**order) for order in range(1, 4)]
    world_orders = {'position_RMS_error_cm': 0, 'speed_RMS_absolute_GT_error_m_s': 1,
                    'acceleration_RMS_absolute_GT_error_m_s2': 2, 'jerk_RMS_absolute_GT_error_m_s3': 3}

    def rms(value):
        return float(np.sqrt(np.square(value).sum(-1).mean()))

    def value_for(family, field, frames):
        head, *key = field.split('/')
        if family == 'self_motion':
            channel, derivative = head.split('_')
            order = ('velocity', 'acceleration', 'jerk').index(derivative) + 1
            index = [frame-order for frame in frames]
            values = []
            for arm in self_terms[channel]:
                square = arm[order-1][:, index][:, :, groups[key[1]]].square()
                values.append(float((square.sum(-1) if channel == 'gesture' else square).mean()))
            return dict(prediction_energy=values[0], target_energy=values[1])
        if family == 'world_hand_errors':
            hand = ('LeftHand', 'RightHand').index(key[1])
            if head in world_orders:
                order = world_orders[head]
                index = [frame-order for frame in frames]
                a, b = (x[index, hand] for x in world_terms[order])
                return abs(rms(a)-rms(b)) if order else rms(a-b)*100
            i, j = np.triu_indices(len(frames), 1)
            frames = np.asarray(frames)
            reduce = np.max if head.startswith('max_') else lambda x: np.sqrt(np.square(x).mean())
            a, b = (reduce(np.linalg.norm(x[frames[i], hand]-x[frames[j], hand], axis=-1)*100)
                    for x in (wrist_p, wrist_t))
            return float(abs(a-b))
        if family == 'segment_errors' or head == 'component_mse':
            component = head if family == 'segment_errors' else key[0]
            index = [frame-orders[component] for frame in frames]
            return float(errors[component][:, index][:, :, groups[key[-1]]].mean())
        if head == 'max_adjacent_angle_radians':
            return float(angles[:, [frame-1 for frame in frames]][:, :, gestures[key[1]]].max())
        if head == 'face_range_absolute_error':
            reduce = torch.min if key[1] == 'min' else torch.max
            return abs(float(reduce(fp[:, frames][:, :, faces[key[0]]]))-float(reduce(ft[:, frames][:, :, faces[key[0]]])))
        gate.require(head == 'amplitude_absolute_error', 'Unknown observed metric')
        span = f'{frames[0]}:{frames[-1]+1}'
        a, b = amplitude[span]
        return abs(a[key[2]][key[3]]-b[key[2]][key[3]])

    for family, rows in fields.items():
        for name, row in rows.items():
            frames = row['observed_frames']
            value = value_for(family, name, frames) if frames else None
            if value is not None:
                for scalar in value.values() if isinstance(value, dict) else (value,):
                    gate.number(scalar, name)
            row['value'] = value
    return dict(schema='c010_observed_50_metric_values_v1', observed_global=[0, 50], fields=fields)


def fixture(metric, deps):
    np = deps['np']
    names = list(deps['names'])
    nodes = [dict(name='FixtureRoot', parent=-1, offset=[0, 0, 0])]
    chain = {'LArm': 'LShoulder', 'LArm1': 'LArm', 'LHand': 'LArm1',
             'RArm': 'RShoulder', 'RArm1': 'RArm', 'RHand': 'RArm1'}
    indices = {}
    for name in names:
        parent = indices[chain[name]] if name in chain else 0
        indices[name] = len(nodes)
        nodes.append(dict(name=name, parent=parent, offset=[8, 2, 1]))
    skeleton = dict(offset_unit='centimeter', root_policy='fixed_zero_unmodeled_identity', model_joint_order=names,
                    joint_nodes=[indices[name] for name in names], nodes=nodes)
    stats = dict(aa_mean=np.linspace(-.03, .03, 141), aa_std=np.linspace(.005, .13, 141),
                 face_mean=np.linspace(.2, .6, 51), face_std=np.linspace(.3, .8, 51))
    frame, channel = np.arange(60)[:, None], np.arange(192)[None, :]
    target = .2*np.sin(.18*frame+.05*channel)
    native = target + .07*np.cos(.23*frame-.04*channel)
    changed = native.copy()
    changed[40:50, 78:81] += .07*np.sin(frame[40:50]*.49)
    changed[40:50, 141:] += .04*np.cos(frame[40:50]*.23+.1*channel[:, 141:])
    tail_changed = changed.copy()
    tail_changed[50:] += .45*np.sin(.71*frame[50:]+.1*channel)
    return (native, changed, tail_changed), target, stats, skeleton


def validate(metric, deps):
    np = deps['np']
    (native, changed, tail_changed), target, stats, skeleton = fixture(metric, deps)
    full = [metric.produce(p, target, stats, skeleton, conditions_sha256='1'*64, noise_sha256='2'*64)
            for p in (native, changed, tail_changed)]
    observed = [score_observed(p[:50], target[:50], stats, skeleton) for p in (native, changed, tail_changed)]
    pair.require(observed[1] == observed[2], 'Identical observed prefix gives identical scores')
    parity = [abs(row['value']-packet[family][field])
              for partial, packet in zip(observed, full)
              for family, rows in partial['fields'].items() for field, row in rows.items() if row['classification'] == 'exact']
    pair.require(len(parity) == 276 and max(parity) <= 1e-12, 'All complete fields match original producer')
    a, b = (item['fields'] for item in observed[:2])
    moved_exact = [key for family, rows in b.items() for key, row in rows.items()
                   if row['classification'] == 'exact' and row['value'] != a[family][key]['value']]
    pair.require(moved_exact and all('40:50' in key for key in moved_exact), 'Only observed new block affects exact fields')
    missing = [row for rows in b.values() for row in rows.values() if row['classification'] == 'missing']
    pair.require(len(missing) == 12 and all(row['value'] is None and not row['observed_frames'] for row in missing), 'Missing rows remain null')
    face = 'component_mse/face_jerk/seam/face'
    body = 'gesture_jerk/interior/left_arm'
    row = b['native173'][face]
    error = (changed[:50, 141:]-target[:50, 141:])*stats['face_std']
    direct = float(np.square(np.diff(error, n=3, axis=0)[np.asarray([30,31,32,40,41,42])-3]/metric.DT**3).mean())
    pair.require(row['observed_frames'] == [30,31,32,40,41,42] and math.isclose(row['value'], direct, rel_tol=1e-12) and
                 b['self_motion'][body]['classification'] == 'truncated', 'Truncated seam and interior values')
    altered_tail_fields = [key for family, rows in b.items() for key, row in rows.items()
                           if row['classification'] != 'exact' and full[1][family][key] != full[2][family][key]]
    pair.require(altered_tail_fields, 'Tail can change full scores without changing observed scores')
    try:
        score_observed(changed, target, stats, skeleton)
    except ValueError:
        rejected_60 = True
    else:
        rejected_60 = False
    pair.require(rejected_60, 'Only 50-frame inputs accepted')
    return dict(exact_parity_checks=len(parity), max_absolute_parity_error=max(parity), changed_exact_fields=len(moved_exact),
                missing_null_fields=len(missing), full_fields_changed_by_hidden_tail=len(altered_tail_fields),
                truncated_face_seam_fixture=dict(observed=row['value'], direct=direct, endpoints=row['observed_frames']),
                counts={family: len(rows) for family, rows in b.items()}, rejected_60=rejected_60)


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v911')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    source_claim = med.bound_json(state['claim'])
    for key in ('implementation', 'scorer', 'gate'):
        pair.read_bound(source_claim[key])
    med.bound_json(state['result'])
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        implementation=admission.digest(ROOT/'assets/c010_e9_larm_feedback_observed_score.py'),
        hypothesis='All 92 complete fields match the frozen scorer, hidden tail cannot change observed results, and all 12 absent costs are null.',
        controls='Deterministic synthetic skeleton and paired trajectories, exact common first 40 frames and a separate hidden-tail stress.',
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, metric parity, or time failure; preserve claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop'):
            pair.read_bound(state[key])
        deps = metric._dependencies()
        rng = deps['torch'].get_rng_state()
        result = validate(metric, deps)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and deps['torch'].equal(rng, deps['torch'].get_rng_state()) and
                     not deps['torch'].cuda.is_initialized(), 'Bounded deterministic CPU fixture')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_FEEDBACK_OBSERVED_SCORE_FIXTURE', **result,
            seconds=round(elapsed, 3), quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
