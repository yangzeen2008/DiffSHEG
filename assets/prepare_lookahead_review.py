"""Prepare a canonical-layout, no-postprocessing four-way visual ablation."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

import analyze_full_validation_transitions as metrics
from prepare_full_validation_boundary_review import stitch_audio
from sync_v1_bvh_export import read_full_bvh, source_frames_at_15fps, rotation_error_degrees
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_CHANNELS

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'results/beat_34/test_on_val/beat_FM_aa_x0_aligned_sync_v2_root_pilot_v1/fixStart24'
GT = ROOT / 'results/beat_34/test_on_val_GT/beat_FM_aa_x0_aligned_sync_v2_root_pilot_v1/fixStart24/ckpt_e4_sequential_overlap24_rootpure_preflight_seq_gt_v1'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prediction-root', type=Path, required=True)
    parser.add_argument('--chain', type=int, default=0)
    args = parser.parse_args()
    output = ROOT / f'bvh_output/root_motion_validation/lookahead4_visual/chain_{args.chain}'
    output.mkdir(parents=True, exist_ok=True)
    matches = json.loads((ROOT / 'bvh_output/root_motion_validation/lookahead4_source_matches.json').read_text())
    _, source_id, start = matches[args.chain]
    source = ROOT / f'data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/{source_id.split("_")[0]}/{source_id}.bvh'
    hierarchy, source_motion, fps = read_full_bvh(source)
    source_frames = source_frames_at_15fps(source_motion, fps, start, 220)
    stats = ROOT / 'bvh_output/root_motion_validation/sync_v2_metadata/train/bvh_rot'
    mean, std = np.load(stats / 'bvh_mean.npy'), np.load(stats / 'bvh_std.npy')
    channels = np.array(CANONICAL_SPINE_NECK_141_CHANNELS)
    candidates = [
        ('GT', GT, 24, 0),
        ('OLD E16', OLD / 'BestPCK_e16_sequential_overlap24_convergence_pckbest_e16_rootpure_seq_v1', 24, 0),
        ('OLD E19', OLD / 'ckpt_e19_sequential_overlap24_convergence_e19_rootpure_seq_v1', 24, 0),
        ('LOOKAHEAD E4', args.prediction_root, 20, 4),
    ]
    errors = {}
    for i, (name, root, prefix, lookahead) in enumerate(candidates):
        windows, _ = metrics.load_windows(root / 'gesture')
        chains = metrics.chain_slices(root, GT, len(windows))
        metrics.OVERLAP, metrics.LOOKAHEAD = prefix, lookahead
        joined = metrics.stitch(windows, chains)[0][args.chain][:220]
        degrees = joined * std + mean
        if i == 0:
            errors['gt_to_source_rotation_deg'] = rotation_error_degrees(source_frames[:, channels], degrees)
            assert errors['gt_to_source_rotation_deg']['max'] < 0.001, errors
        # Translation and unmodelled bones use one fixed source pose for ALL
        # variants, including GT. No smoothing, speed cap or release is applied.
        full = np.repeat(source_frames[:1], len(degrees), axis=0)
        full[:, channels] = degrees
        full[:, 0] += (i - 1.5) * 110
        with (output / f'variant_{i}.bvh').open('w', encoding='utf-8', newline='\n') as handle:
            handle.writelines(hierarchy)
            handle.write(f'Frames: {len(full)}\nFrame Time: 0.06666667\n')
            np.savetxt(handle, full, fmt='%.7f')
    chunks = [sf.read(GT / f'audio/{i:05d}.wav', dtype='float32')[0]
              for i in range(args.chain * 20, (args.chain + 1) * 20)]
    audio, _ = stitch_audio(chunks)
    sf.write(output / 'audio.wav', audio[:round(220 / 15 * 16000)], 16000)
    metadata = {'labels': [x[0] for x in candidates], 'frames': 220, 'fps': 15,
                'source': source_id, 'source_start_frame_15fps': start, **errors,
                'visualization': 'canonical 141; unmodelled channels fixed; no postprocessing',
                'limitation': 'different training budgets; compare old E4 numerically for matched 5-epoch budget'}
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
