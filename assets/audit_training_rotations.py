"""Read-only canonical rotation audit over exactly the clips in a split manifest."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets import rotation_converter as rot
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS, CANONICAL_SPINE_NECK_141_LAYOUT_ID
from preprocess_beat import resample_bvh_motion


def run(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    signed = dict(manifest)
    signature = signed.pop('manifest_id')
    digest = hashlib.sha256(json.dumps(signed, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
    if (signature != digest or not manifest['clips']
            or manifest['clip_count'] != len(manifest['clips'])
            or manifest.get('gesture_layout') != CANONICAL_SPINE_NECK_141_LAYOUT_ID):
        raise ValueError('Split manifest identity/count is invalid')
    torch.set_num_threads(1)
    counts = np.zeros(47, dtype=np.int64)
    frames = 0
    max_coordinate = max_physical = 0.
    affected, failures = [], []
    for index, record in enumerate(manifest['clips']):
        try:
            source = ROOT / record['source']['motion_path']
            values, info = resample_bvh_motion(source, record['target_fps'], record['target_frames'])
            if not np.isfinite(values).all():
                raise ValueError('nonfinite motion')
            if info['source_frames'] != record['source']['motion_frames']:
                raise ValueError('source frame count differs from manifest')
            if info['source_fps'] != record['source']['motion_fps'] or record['target_fps'] != 15:
                raise ValueError('sampling rate differs from the canonical timeline')
            matrix = rot.euler_angles_to_matrix(torch.from_numpy(values).reshape(-1,47,3)*np.pi/180., 'XYZ')
            aa = rot.matrix_to_axis_angle(matrix)
            coordinate = (aa[1:] - aa[:-1]).norm(dim=-1) * 180 / np.pi
            physical = rot.matrix_to_axis_angle(matrix[:-1].transpose(-1,-2) @ matrix[1:]).norm(dim=-1)*180/np.pi
            branch = (coordinate > 180) & (physical < 30)
            per_joint = branch.sum(dim=0).numpy()
            counts += per_joint
            frames += len(values)
            max_coordinate = max(max_coordinate, coordinate.max().item())
            max_physical = max(max_physical, physical.max().item())
            if branch.any():
                affected.append({'clip': record['clip'], 'events': int(per_joint.sum()),
                                 'joints': {name: int(n) for name,n in zip(CANONICAL_SPINE_NECK_141_JOINTS, per_joint) if n}})
        except Exception as error:
            failures.append({'clip': record['clip'], 'error': str(error)})
        if (index+1) % 25 == 0 or index+1 == len(manifest['clips']):
            print(f"audited {index+1}/{len(manifest['clips'])}; branch_events={counts.sum()}; failed={len(failures)}", flush=True)
    return {'split': manifest['split'], 'manifest_id': signature,
            'expected_clips': len(manifest['clips']), 'audited_clips': len(manifest['clips'])-len(failures),
            'frames': frames, 'branch_events': int(counts.sum()),
            'joint_branch_events': dict(zip(CANONICAL_SPINE_NECK_141_JOINTS, map(int,counts))),
            'max_coordinate_step_degrees': max_coordinate, 'max_physical_step_degrees': max_physical,
            'affected_clips': affected, 'failures': failures,
            'requires_review_before_long_training': bool(failures or counts.sum())}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    path = Path(args.output)
    if path.exists():
        raise FileExistsError('Use a new report path to preserve historical evidence')
    result = run(args.manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('joint_branch_events','affected_clips','failures')},indent=2))
