"""Same-sequence visual comparison; no motion postprocessing."""

import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf

from analyze_principal_validation import ROOT, OUT, OLD_ROOT, OLD_LOOKAHEAD, paths
import analyze_full_validation_transitions as metrics
from prepare_full_validation_boundary_review import stitch_audio
from sync_v1_bvh_export import read_full_bvh, source_frames_at_15fps, rotation_error_degrees
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_CHANNELS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chain", type=int, choices=range(5), required=True)
    parser.add_argument("--v5", action="store_true", help="Separate GT/v4/v5 visual artifacts; preserve historical v4 cases")
    args = parser.parse_args()
    gt, pred, _, stats = paths(require_teacher=False)
    variants = [("GT",gt,20,4), ("OLD PREFIX24 E4",OLD_ROOT,24,0),
                ("OLD LOOKAHEAD E4",OLD_LOOKAHEAD,20,4), ("PRINCIPAL V4 E4",pred,20,4)]
    output_root=OUT
    if args.v5:
        output_root=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
        completed=json.loads((output_root/'complete.json').read_text())
        if completed['status']!='METRICS_COMPLETE_NOT_QUALITY_APPROVAL':raise RuntimeError('Metrics incomplete')
        jobs=json.loads((output_root/'jobs.json').read_text())
        gt=Path(jobs[0]['root']);v5=Path(jobs[1]['root'])
        variants=[('GT',gt,20,4),('V4 E4',pred,20,4),('V5-A E4',v5,20,4)]
    case = output_root / "visual" / f"chain_{args.chain}"
    if (case / "metadata.json").exists():
        raise RuntimeError("Refusing to overwrite an existing visual case")
    case.mkdir(parents=True, exist_ok=True)
    matches = json.loads((ROOT / "bvh_output/root_motion_validation/lookahead4_source_matches.json").read_text())
    _, source_id, start = matches[args.chain]
    source = ROOT / f"data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/{source_id.split('_')[0]}/{source_id}.bvh"
    hierarchy, raw, fps = read_full_bvh(source)
    source_frames = source_frames_at_15fps(raw, fps, start, 220)
    mean, std = np.load(stats / "bvh_mean.npy"), np.load(stats / "bvh_std.npy")
    channels = np.array(CANONICAL_SPINE_NECK_141_CHANNELS)
    gt_error = None
    for index,(label,root,prefix,lookahead) in enumerate(variants):
        values,_ = metrics.load_windows(root / "gesture")
        chains = metrics.chain_slices(root, gt, len(values))
        metrics.OVERLAP,metrics.LOOKAHEAD = prefix,lookahead
        joined = metrics.stitch(values,chains)[0][args.chain][:220]
        if len(joined) != 220:
            raise RuntimeError("Unexpected visual timeline")
        degrees = joined*std+mean
        if index == 0:
            gt_error = rotation_error_degrees(source_frames[:,channels], degrees)
            if gt_error["max"] >= 0.001: raise RuntimeError(gt_error)
        full = np.repeat(source_frames[:1],len(degrees),axis=0)
        full[:,channels] = degrees
        full[:,0] += (index-(len(variants)-1)/2)*110
        with (case / f"variant_{index}.bvh").open("w",encoding="utf-8",newline="\n") as handle:
            handle.writelines(hierarchy)
            handle.write(f"Frames: {len(full)}\nFrame Time: 0.06666667\n")
            np.savetxt(handle,full,fmt="%.7f")
    audio=[]
    for i in range(args.chain*20,(args.chain+1)*20):
        chunk,rate=sf.read(gt / f"audio/{i:05d}.wav",dtype="float32")
        if rate != 16000: raise RuntimeError("Unexpected audio rate")
        audio.append(chunk)
    joined_audio,steps=stitch_audio(audio)
    sf.write(case / "audio.wav", joined_audio[:round(220/15*16000)],16000)
    metadata={"labels":[v[0] for v in variants],"frames":220,"fps":15,
              "source":source_id,"source_start_frame_15fps":start,"audio_steps":steps,
              "gt_to_source_rotation_deg":gt_error,
              "title":"PRINCIPAL V4 - MATCHED FIVE-EPOCH PILOTS - REAL TIME",
              "footer":"No smoothing or speed cap. Unmodelled root and legs held fixed.",
              "limitation":"All predictions roll their own prefixes. Single seed - not a final model ranking."}
    if args.v5:
        metadata['title']='V4 vs V5-A - MATCHED FIVE-EPOCH PILOTS - REAL TIME'
        metadata['label_positions']=[.5+(i-1)*110/485 for i in range(3)]
    (case / "metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(case)


if __name__ == "__main__":
    main()
