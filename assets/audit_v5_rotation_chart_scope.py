"""CPU-only chart-risk audit on already open E149 labels; no model calls."""
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / 'bvh_output/official_diffsheg/shared_speaker_replication_v1'
OUT = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA/foundation_audit_v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    protocol = json.loads((BANK / 'protocol.json').read_text(encoding='utf-8'))
    assert sha(BANK / 'inputs.npz') == protocol['input_sha256']
    with np.load(BANK / 'inputs.npz') as data:
        aa = (data['target_joined'][..., :141] * data['aa_std'] + data['aa_mean']).reshape(2, 184, 47, 3)
    assert np.isfinite(aa).all()
    assert np.max(np.linalg.norm(aa, axis=-1)) <= np.pi + 1e-6
    matrices = Rotation.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(2, 184, 47, 3, 3)
    relative = np.swapaxes(matrices[:, :-1], -2, -1) @ matrices[:, 1:]
    physical = np.rad2deg(np.linalg.norm(Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec(), axis=-1)).reshape(2, 183, 47)
    coordinate = np.rad2deg(np.linalg.norm(np.diff(aa, axis=1), axis=-1))
    per_clip = []
    for row, source in enumerate(protocol['sources']):
        time, joint = np.unravel_index(np.argmax(coordinate[row] - physical[row]), physical[row].shape)
        per_clip.append({'clip': source['clip'], 'coordinate_max_deg': float(coordinate[row].max()),
                         'physical_max_deg': float(physical[row].max()),
                         'coordinate_over180_with_physical_under30_count': int(((coordinate[row] > 180) & (physical[row] < 30)).sum()),
                         'minimum_radial_distance_to_pi_deg': float(np.rad2deg(np.min(abs(np.linalg.norm(aa[row], axis=-1) - np.pi)))),
                         'largest_coordinate_excess': {'relative_frame': int(time), 'joint': protocol['joint_names'][joint],
                                                       'coordinate_deg': float(coordinate[row, time, joint]), 'physical_deg': float(physical[row, time, joint])}})
    near_cut = Rotation.from_euler('y', [179.9, -179.9], degrees=True)
    vectors = near_cut.as_rotvec()
    shortest_delta = (near_cut[0].inv() * near_cut[1]).as_rotvec()
    intrinsic_mid = near_cut[0] * Rotation.from_rotvec(shortest_delta * 0.5)
    coordinate_mid = Rotation.from_rotvec(vectors.mean(axis=0))
    synthetic = {'coordinate_distance_deg': float(np.rad2deg(np.linalg.norm(vectors[1] - vectors[0]))),
                 'physical_distance_deg': float(np.rad2deg(np.linalg.norm(shortest_delta))),
                 'coordinate_vs_shortest_midpoint_distance_deg': float(np.rad2deg((coordinate_mid.inv() * intrinsic_mid).magnitude()))}
    np.testing.assert_allclose(list(synthetic.values()), [359.8, 0.2, 180.], atol=1e-9)
    report = {'status': 'CPU_AUDIT_COMPLETE', 'scope': 'E149 two already-open training clips, labels only; no claim about the full training distribution',
              'adjacent_rotation_pairs': int(physical.size), 'per_clip': per_clip, 'synthetic_chart_counterexample': synthetic,
              'interpretation': 'Chart risk is real mathematically; these two FM principal-label clips show no large-chart/small-physical event. Do not transfer the official legacy-chart diagnosis to current FM labels or declare geometry the proven dominant cause.',
              'training_updates': 0, 'model_calls': 0, 'gpu_used': False, 'reserved_or_sealed_outputs_read': False,
              'sha256': {str(path.relative_to(ROOT)): sha(path) for path in [Path(__file__), BANK / 'inputs.npz', BANK / 'protocol.json', ROOT / 'datasets/rotation_converter.py']}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'rotation_chart_scope.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': report['status'], 'pairs': physical.size, 'chart_events': sum(item['coordinate_over180_with_physical_under30_count'] for item in per_clip), 'synthetic': synthetic}))


if __name__ == '__main__':
    main()
