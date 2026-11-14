"""Offline fidelity/dynamics/diversity comparison of the paired history screen."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from probe_v5_generated_history import OUT, ROOT, SEEDS
import local_v5_pilot as pilot

METRICS = ('rotation_geodesic_mse_rad2', 'arm_interior_jerk_rms_deg_per_frame3',
           'mouth_jaw_mse', 'upper_face_mse', 'expression_mse', 'gesture_speed_ratio_to_gt')


def compare_rows(candidate, baseline):
    keys = [(r['seed'], r['chain_start']) for r in baseline]
    if keys != [(r['seed'], r['chain_start']) for r in candidate]:
        raise ValueError('Unpaired evaluation rows')
    return {metric: {'lower': sum(c['metrics'][metric] < b['metrics'][metric] for c,b in zip(candidate,baseline)),
                     'equal': sum(c['metrics'][metric] == b['metrics'][metric] for c,b in zip(candidate,baseline)),
                     'total_pairs': len(keys)} for metric in METRICS}


def main():
    summary = json.loads((OUT / 'summary.json').read_text())
    assert summary['status'] == 'BOUNDED_SCREEN_COMPLETE_NOT_PILOT_APPROVAL'
    path = OUT / 'comparison.json'
    assert not path.exists()
    arms = summary['arms']
    result = {'scope': 'Four selected validation chains, two noise seeds, 200 unique committed physical frames. Lower jerk alone is not better motion.',
              'aggregate': {name: arm['aggregate'] for name,arm in arms.items()}, 'comparisons': {}}
    for reference in ('unmodified', 'gt_history'):
        candidate = arms['generated_gesture_history']; baseline = arms[reference]
        result['comparisons']['generated_vs_' + reference] = {
            'percent_change': {m: 100 * (candidate['aggregate'][m] / max(baseline['aggregate'][m],1e-12) - 1) for m in METRICS},
            'paired_directions': compare_rows(candidate['rows'],baseline['rows'])}
    arrays = np.load(OUT / 'outputs.npz', allow_pickle=False)
    stats = ROOT / 'data/BEAT/beat_cache' / pilot.CACHE / 'train'
    mean, std = np.load(stats/'axis_angle_mean.npy'), np.maximum(np.load(stats/'axis_angle_std.npy'),.01)
    def matrices(x):
        aa = (x[..., :141]*std + mean).reshape(-1,3)
        return Rotation.from_rotvec(aa).as_matrix().reshape(*x.shape[:-1],47,3,3)
    def angle_rms(a,b):
        values = Rotation.from_matrix((a.swapaxes(-1,-2) @ b).reshape(-1,3,3)).magnitude()
        return float(np.rad2deg(np.sqrt(np.mean(values**2))))
    target = arrays['target'][1:,:,20:30]
    gt = matrices(target)
    gt_dispersion = angle_rms(np.broadcast_to(gt[:,:,:1],gt.shape),gt)
    result['motion_extent'] = {'gt_within_window_rotation_extent_rms_deg': gt_dispersion}
    result['two_seed_output_diversity'] = {}
    for name in arms:
        rots = [matrices(arrays[f'{name}__{seed}'][1:,:,20:30]) for seed in SEEDS]
        spread = [angle_rms(np.broadcast_to(r[:,:,:1],r.shape),r) for r in rots]
        result['motion_extent'][name] = {'rotation_extent_rms_deg': float(np.mean(spread)),
                                         'ratio_to_gt': float(np.mean(spread))/max(gt_dispersion,1e-12)}
        result['two_seed_output_diversity'][name] = angle_rms(rots[0],rots[1])
    with path.open('x',encoding='utf-8') as stream: json.dump(result,stream,indent=2)
    print(json.dumps(result,indent=2))


if __name__ == '__main__': main()
