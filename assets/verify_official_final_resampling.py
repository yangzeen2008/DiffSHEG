"""E151 CPU-only audit: raw arrays, explicit quaternion algebra, frozen rules.

Does not import either E151 generator/analyser or the earlier scoring helpers.
Reads only the two already-open E149 sources and their frozen diagnostic outputs.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'bvh_output/official_diffsheg'
OUT = BASE / 'final_resampling_counterfactual_v1'
OLD = BASE / 'shared_speaker_replication_v1'
TRACE = BASE / 'official_jump_trace_v1'
SEEDS = (144123, 244123)
COUNTS = {'exact_elements': 0, 'close_elements': 0}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def exact(a, b):
    np.testing.assert_array_equal(a, b)
    COUNTS['exact_elements'] += int(np.size(a))


def close(a, b, label='', atol=1e-7):
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=atol, err_msg=label)
    COUNTS['close_elements'] += int(np.size(a))


def quat(vector):
    """Exponential map, scalar-last quaternion; no Rotation helper reuse."""
    v = np.asarray(vector, dtype=np.float64)
    theta = np.linalg.norm(v, axis=-1, keepdims=True)
    xyz = v * (.5 * np.sinc(theta / (2 * np.pi)))
    return np.concatenate((xyz, np.cos(theta / 2)), axis=-1)


def multiply(a, b):
    av, aw = a[..., :3], a[..., 3:]
    bv, bw = b[..., :3], b[..., 3:]
    return np.concatenate((aw*bv + bw*av + np.cross(av, bv), aw*bw-(av*bv).sum(-1, keepdims=True)), axis=-1)


def logarithm(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[..., 3:] < 0, -q, q)
    n = np.linalg.norm(q[..., :3], axis=-1, keepdims=True)
    angle = 2 * np.arctan2(n, q[..., 3:])
    scale = np.divide(angle, n, out=np.full_like(n, 2.), where=n > 1e-15)
    return q[..., :3] * scale


def between(a, b):
    qa, qb = quat(a), quat(b)
    inverse = qa.copy(); inverse[..., :3] *= -1
    return np.rad2deg(logarithm(multiply(inverse, qb)))


def rms(x, vector=False):
    squares = np.asarray(x, dtype=np.float64)**2
    return float(np.sqrt(np.mean(np.sum(squares, axis=-1) if vector else squares)))


def groups(names):
    arm_names = {'RShoulder', 'RArm', 'RArm1', 'RHand', 'LShoulder', 'LArm', 'LArm1', 'LHand'}
    result = {'all': list(range(47)), 'arm': [i for i, n in enumerate(names) if n in arm_names],
              'finger': [i for i, n in enumerate(names) if n.startswith(('LHand', 'RHand')) and n not in {'LHand', 'RHand'}]}
    for stem in ('arm', 'finger'):
        for side, prefix in (('left', 'L'), ('right', 'R')):
            result[side+'_'+stem] = [i for i in result[stem] if names[i].startswith(prefix)]
    assert len(result['arm']) == 8 and len(result['finger']) == 36
    return result


def scores(aa, face, gt, gtf, ids, offset):
    a, target = [np.asarray(x).reshape(-1, 47, 3) for x in (aa, gt)]
    length = len(a)
    pose = between(target, a)
    vel, gtvel = [between(x[:-1], x[1:])*15 for x in (a, target)]
    jerk, gtjerk = [(x[2:]-2*x[1:-1]+x[:-2])*225 for x in (vel, gtvel)]
    reference = np.arange(length) - np.arange(length) % 30
    amp, gtamp = [between(x[reference], x) for x in (a, target)]
    # A jerk stencil consists of four consecutive physical frames.
    boundary = np.zeros(length-3, dtype=bool)
    for start in range(length-3):
        boundary[start] = any(start+offset < point <= start+offset+3 for point in range(30, 180, 10))
    result = {}
    for name, indices in ids.items():
        row = {'pose_rms_deg': rms(pose[:, indices], True)}
        for name_, pred, truth, vector in (('speed_deg_s', vel, gtvel, False), ('jerk_deg_s3', jerk, gtjerk, False), ('amplitude_deg', amp, gtamp, True)):
            x, y = pred[:, indices], truth[:, indices]
            row[name_], row['gt_'+name_] = rms(x, vector), rms(y, vector)
            row[name_+'_ratio'] = row[name_]/max(row['gt_'+name_], 1e-12)
            row[name_+'_matched_error'] = rms(x-y, vector)
        for label, mask in (('boundary', boundary), ('interior', ~boundary)):
            if np.any(mask):
                x, y = jerk[mask][:, indices], gtjerk[mask][:, indices]
                row[label+'_jerk_ratio'] = rms(x)/max(rms(y), 1e-12)
                row[label+'_jerk_matched_error'] = rms(x-y)
        result[name] = row
    def face_speed(x): return (x[1:]-x[:-1])*15
    def face_jerk(x): return (x[3:]-3*x[2:-1]+3*x[1:-2]-x[:-3])*3375
    row = {'rmse': rms(face-gtf)}
    for metric, x, y in (('speed', face_speed(face), face_speed(gtf)), ('jerk', face_jerk(face), face_jerk(gtf)), ('amplitude', face-face[reference], gtf-gtf[reference])):
        row[metric], row['gt_'+metric] = rms(x), rms(y)
        row[metric+'_ratio'] = row[metric]/max(row['gt_'+metric], 1e-12)
        row[metric+'_matched_error'] = rms(x-y)
    result['face'] = row
    return result


def maxima(aa, ids, offset):
    aa = aa.reshape(-1, 47, 3)
    norm = np.linalg.norm(between(aa[:-1], aa[1:]), axis=-1)
    result = {}
    for name in ('arm', 'finger'):
        values = norm[:, ids[name]]
        frame, joint = np.unravel_index(np.argmax(values), values.shape)
        result[name] = {'degrees': float(values[frame, joint]), 'joint_index': ids[name][joint],
                        'relative_frames': [int(frame+offset), int(frame+offset+1)]}
    return result


def entry_scores(aa, face, gt, gtf, ids):
    av, gv = [between(x[:-1], x[1:])*15 for x in (aa.reshape(180, 47, 3), gt.reshape(180, 47, 3))]
    aj, gj = [(x[2:]-2*x[1:-1]+x[:-2])*225 for x in (av, gv)]
    fj, gf = [(x[3:]-3*x[2:-1]+3*x[1:-2]-x[:-3])*3375 for x in (face, gtf)]
    masks = {'affected_with_entry': np.arange(117, 177), 'native_seam120': np.array([117, 118, 119]), 'native_seam150': np.array([147, 148, 149])}
    out = {}
    for tag, take in masks.items():
        panel = {}
        for group in ('arm', 'finger', 'face'):
            pred, truth = (fj[take], gf[take]) if group == 'face' else (aj[take][:, ids[group]], gj[take][:, ids[group]])
            panel[group] = {'jerk_rms': rms(pred), 'gt_jerk_rms': rms(truth), 'matched_error': rms(pred-truth)}
        out[tag] = panel
    return out


def compare_tree(actual, expected, path=''):
    if isinstance(actual, dict):
        assert set(actual) == set(expected), path
        for key in actual: compare_tree(actual[key], expected[key], path+'/'+str(key))
    elif isinstance(actual, (str, bool)):
        assert actual == expected, path
    else:
        close(actual, expected, path)


def raw_truth(protocol, bank):
    checks = []
    for ci, source in enumerate(protocol['sources']):
        for path, digest in source['sha256'].items(): assert sha(ROOT/path) == digest, path
        path = ROOT/source['bvh']
        with path.open() as stream:
            skip = 0
            for line in stream:
                skip += 1
                if line.startswith('Frame Time:'):
                    dt = float(line.split(':')[1]); break
        motion = np.loadtxt(path, skiprows=skip)
        sample = np.rint((source['source_start_frame15']+np.arange(184))/(15*dt)).astype(int)
        angles = np.deg2rad(motion[sample][:, protocol['bvh_channels']]).reshape(184, 47, 3)
        # Intrinsic XYZ is qx*qy*qz. Reconstruct independently of Rotation.
        q = np.zeros((184, 47, 4)); q[..., 3] = 1
        for axis in range(3):
            v = np.zeros_like(angles); v[..., axis] = angles[..., axis]
            q = multiply(q, quat(v))
        delta = between(logarithm(q), bank['raw_gt_axis_angle'][ci].reshape(184, 47, 3))
        close(delta, np.zeros_like(delta), 'raw_bvh_rotation', atol=1e-8)
        payload = read(ROOT/source['face'])
        times = np.array([f['time'] for f in payload['frames']])
        values = np.array([f['weights'] for f in payload['frames']])
        query = (source['source_start_frame15']+np.arange(184))/15
        reconstructed = np.stack([np.interp(query, times, values[:, channel]) for channel in range(51)], axis=-1)
        close(reconstructed, bank['raw_gt_face'][ci], 'raw_face', atol=1e-12)
        checks.append({'clip': source['clip'], 'max_raw_rotation_error_deg': float(np.max(np.linalg.norm(delta, axis=-1))),
                       'max_raw_face_error': float(np.max(np.abs(reconstructed-bank['raw_gt_face'][ci])))})
    return checks


def frozen_tests(records, distances, sources):
    tests = []
    def emit(name, x, y, limit, kind='upper', strict=False):
        accepted = y < x if strict else (y <= limit+1e-8 if kind == 'upper' else y >= limit-1e-8)
        tests.append({'test': name, 'native': float(x), 'direct': float(y), 'limit': float(limit), 'kind': kind, 'pass': bool(accepted)})
    for native, direct in zip(records['native'], records['direct']):
        assert (native['clip'], native['seed']) == (direct['clip'], direct['seed'])
        prefix = native['clip']+'/'+str(native['seed'])
        for support in ('full180', 'affected60'):
            for group in ('arm', 'left_arm', 'right_arm', 'finger', 'left_finger', 'right_finger', 'face'):
                keys = ('rmse', 'jerk_matched_error') if group == 'face' else ('pose_rms_deg', 'jerk_deg_s3_matched_error')
                for metric in keys:
                    x, y = [r['panels'][support][group][metric] for r in (native, direct)]
                    emit(f'{prefix}/{support}/{group}/{metric}', x, y, x*1.05)
            for group in ('arm', 'finger'):
                x, y = [r['maximum_steps'][support][group]['degrees'] for r in (native, direct)]
                emit(f'{prefix}/{support}/{group}/max_step', x, y, x*1.05)
            for group in ('arm', 'finger', 'face'):
                keys = ('speed_ratio', 'amplitude_ratio') if group == 'face' else ('speed_deg_s_ratio', 'amplitude_deg_ratio')
                for metric in keys:
                    x, y = [abs(np.log(max(r['panels'][support][group][metric], 1e-30))) for r in (native, direct)]
                    emit(f'{prefix}/{support}/{group}/{metric}_distance', x, y, x+.05)
        for support in ('affected_with_entry', 'native_seam120', 'native_seam150'):
            for group in ('arm', 'finger', 'face'):
                for metric in ('jerk_rms', 'matched_error'):
                    x, y = [r['entry_and_seams'][support][group][metric] for r in (native, direct)]
                    emit(f'{prefix}/{support}/{group}/{metric}', x, y, x*1.05)
    for ci, source in enumerate(sources):
        for group in ('arm', 'finger', 'face'):
            x, y = distances['native'][ci][group], distances['direct'][ci][group]
            emit(source['clip']+'/two_seed_distance/'+group, x, y, x*.95, kind='lower')
    native, direct = [next(r for r in records[label] if r['seed'] == 244123 and r['clip'] == sources[1]['clip']) for label in ('native', 'direct')]
    emit('target/fixed_angle_halved', native['fixed_138_139_deg'], direct['fixed_138_139_deg'], native['fixed_138_139_deg']*.5)
    for name, field, key in (('max_arm_step', 'maximum_steps', 'degrees'), ('arm_jerk', 'panels', 'jerk_deg_s3')):
        x, y = [r[field]['affected60']['arm'][key] for r in (native, direct)]
        emit('target/'+name+'_decreased', x, y, np.nextafter(x, -np.inf), strict=True)
    return tests


def main():
    protocol, oldprotocol, metrics, decision, run = [read(path) for path in
        (OUT/'protocol.json', OLD/'protocol.json', OUT/'metrics.json', OUT/'decision.json', OUT/'run_report.json')]
    assert protocol['seeds'] == list(SEEDS) and protocol['sources'] == oldprotocol['sources']
    assert run['status'] == 'PASS' and run['training_updates'] == 0 and run['network_batch_calls'] == 172
    assert run['seconds'] < protocol['budget']['max_seconds'] and run['peak_allocated_mib'] < protocol['budget']['max_allocated_mib']
    for rel, digest in protocol['bindings'].items(): assert sha(ROOT/rel) == digest, rel
    assert sha(OLD/'inputs.npz') == oldprotocol['input_sha256']
    bank = dict(np.load(OLD/'inputs.npz', allow_pickle=False))
    archive = dict(np.load(OLD/'official_outputs.npz', allow_pickle=False))
    physical = dict(np.load(OUT/'physical_outputs.npz', allow_pickle=False))
    oldphysical = dict(np.load(OLD/'physical_outputs.npz', allow_pickle=False))
    assert sha(OUT/'physical_outputs.npz') == metrics['physical_sha256']
    source_checks = raw_truth(oldprotocol, bank)
    ids = groups(oldprotocol['joint_names']); forearm = oldprotocol['joint_names'].index('LArm1')
    records = {'native': [], 'direct': []}; decoded = {}; changes = []
    def decode(z):
        return (z[..., :141]*bank['official_aa_std']+bank['official_aa_mean'], z[..., 141:]*bank['official_face_std']+bank['official_face_mean'])
    for seed in SEEDS:
        item = next(r for r in run['runs'] if r['seed'] == seed)
        path = OUT/f'branches_{seed}.npz'; assert sha(path) == item['output_sha256']
        z = dict(np.load(path, allow_pickle=False)); trace = dict(np.load(TRACE/f'trace_{seed}.npz', allow_pickle=False)); old = archive['seed'+str(seed)]
        exact(z['fork_state'], trace['sample'][22])
        assert len(z['native_event_samples']) == 7 and len(z['direct_event_samples']) == 1
        for i, event in enumerate(protocol['native_events']):
            field = 'undo_sample' if event['type'] == 'undo' else 'sample'
            exact(z['native_event_samples'][i], trace[field][event['index']])
        for label in records:
            w4, w5 = z[label+'_window4'], z[label+'_window5']
            assert w4.shape == w5.shape == (2, 34, 192)
            exact(z[label+'_event_samples'][-1], w4)
            exact(z[label+'_history4'], old[:, 3, -4:]); exact(z[label+'_history5'], w4[:, -4:])
            prefix = np.concatenate([old[:, index, :30] for index in range(4)], axis=1)
            joined = np.concatenate((prefix, w4[:, :30], w5[:, :30]), axis=1)
            assert joined.shape == (2, 180, 192) and np.isfinite(joined).all()
            exact(joined[:, :120], prefix); exact(joined[:, 120:150], w4[:, :30]); exact(joined[:, 150:180], w5[:, :30])
            if label == 'native':
                exact(w4, old[:, 4]); exact(w5, old[:, 5])
                exact(joined, np.concatenate([old[:, index, :30] for index in range(6)], axis=1))
            aa, face = decode(joined); decoded[label, seed] = aa, face
            exact(aa, physical[f'{label}_{seed}_aa']); exact(face, physical[f'{label}_{seed}_face'])
            if label == 'native':
                exact(aa, oldphysical[f'official_{seed}_aa']); exact(face, oldphysical[f'official_{seed}_face'])
            for ci, source in enumerate(protocol['sources']):
                panels, maximum = {}, {}
                for support, data, take, offset in (('full180', joined[ci], slice(0, 180), 0), ('affected60', joined[ci, 120:], slice(120, 180), 120), ('window4_all34', w4[ci], slice(120, 154), 120), ('window5_all34', w5[ci], slice(150, 184), 150)):
                    a, f = decode(data)
                    panels[support] = scores(a, f, bank['raw_gt_axis_angle'][ci, take], bank['raw_gt_face'][ci, take], ids, offset)
                    maximum[support] = maxima(a, ids, offset)
                local = aa[ci].reshape(180, 47, 3)[138:140, forearm]
                row = {'clip': source['clip'], 'seed': seed, 'panels': panels, 'maximum_steps': maximum,
                       'fixed_138_139_deg': float(np.linalg.norm(between(local[0], local[1]))),
                       'entry_and_seams': entry_scores(aa[ci], face[ci], bank['raw_gt_axis_angle'][ci, :180], bank['raw_gt_face'][ci, :180], ids)}
                archived_row = next(r for r in metrics['per_clip_seed'][label] if r['clip'] == source['clip'] and r['seed'] == seed)
                compare_tree(row, archived_row, label+'/'+source['clip']+'/'+str(seed)); records[label].append(row)
        assert np.any(z['native_window4'] != z['direct_window4']) and np.any(z['native_window5'] != z['direct_window5'])
        for ci, source in enumerate(protocol['sources']):
            native, direct = decoded['native', seed], decoded['direct', seed]
            angle = np.linalg.norm(between(native[0][ci].reshape(180, 47, 3), direct[0][ci].reshape(180, 47, 3)), axis=-1)
            face_delta = np.abs(native[1][ci]-direct[1][ci])
            exact(angle[:120], np.zeros_like(angle[:120])) if np.all(angle[:120] == 0) else close(angle[:120], 0, atol=1e-12)
            exact(face_delta[:120], np.zeros_like(face_delta[:120]))
            changes.append({'clip': source['clip'], 'seed': seed, 'changed_pose_frames_after120': int(np.count_nonzero(np.any(angle[120:] > 1e-8, axis=-1))),
                            'max_pose_change_deg': float(angle.max()), 'max_face_change': float(face_delta.max()),
                            'window5_history_is_own_changed_window4': bool(np.any(z['direct_history5'][ci] != z['native_history5'][ci]))})
    distances = {}
    for label in records:
        (a, f), (b, h) = [decoded[label, seed] for seed in SEEDS]
        delta = between(a.reshape(2, 180, 47, 3), b.reshape(2, 180, 47, 3))
        distances[label] = [{**{name: rms(delta[ci][:, indices], True) for name, indices in ids.items()}, 'face': rms(f[ci]-h[ci])} for ci in range(2)]
        for ci in range(2): compare_tree(distances[label][ci], metrics['two_seed_distance'][label][ci], 'diversity')
    exact(physical['gt_aa'], bank['raw_gt_axis_angle'][:, :180]); exact(physical['gt_face'], bank['raw_gt_face'][:, :180])
    tests = frozen_tests(records, distances, protocol['sources'])
    assert len(tests) == 257 == decision['tests']
    for computed, stored in zip(tests, decision['all_tests']): compare_tree(computed, stored, 'decision/'+computed['test'])
    failures = [t for t in tests if not t['pass']]
    assert [t['test'] for t in failures] == [t['test'] for t in decision['failures']]
    status = 'CANDIDATE_FAIL_CLOSE_BRANCH' if failures else 'LOCAL_SCREEN_PASS_NOT_PROMOTION'
    assert decision['status'] == status and decision['training_admission'] == 'NO_GO' and decision['default_changed'] is False
    result = {'status': 'PASS', **COUNTS, 'numerical_elements_checked': sum(COUNTS.values()), 'decision_status': status,
              'decision_tests': len(tests), 'decision_failed': len(failures), 'decision_passed': len(tests)-len(failures),
              'native_two_windows_and_full180_exact': True, 'changed_branch_own_history_exact': True, 'first120_and_commit_ownership_exact': True,
              'native_event_trace_exact': True, 'raw_source_checks': source_checks, 'complete_trajectory_changes': changes,
              'entry_stencil_indices': [117, 176], 'native_seam_stencil_indices': {'120': [117, 118, 119], '150': [147, 148, 149]},
              'math': 'Explicit scalar-last quaternion exponential, Hamilton product and shortest logarithm; independent raw XYZ reconstruction and finite difference expressions.',
              'sha256': {name: sha(OUT/name) for name in ('protocol.json', 'run_report.json', 'metrics.json', 'decision.json', 'physical_outputs.npz', 'branches_144123.npz', 'branches_244123.npz')},
              'auditor_sha256': sha(__file__), 'cpu_only': True, 'training_updates': 0,
              'limits': 'Numerical and rule consistency only; no new inference, statistical independence or quality approval.'}
    (OUT/'independent_verification.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'numerical_elements_checked', 'decision_status', 'decision_tests', 'decision_failed', 'decision_passed')}), flush=True)


if __name__ == '__main__':
    main()
