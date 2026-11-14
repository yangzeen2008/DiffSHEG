"""Prepare GT / original E4 / gesture-only candidate BVHs without motion filtering."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

import analyze_full_validation_transitions as metrics
from prepare_full_validation_boundary_review import stitch_audio
from sync_v1_bvh_export import read_full_bvh,source_frames_at_15fps,rotation_error_degrees
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_CHANNELS
from probe_v5_generated_history import BASE,ROOT


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--chain',type=int,choices=range(5),required=True)
    args=parser.parse_args()
    report=json.loads((BASE/'gesture_only_low_lr_full100/comparison.json').read_text())
    assert report['status']=='FULL100_REVIEW_COMPLETE_NOT_PRODUCTION_APPROVAL'
    variants=[('GT',Path(report['ground_truth_result'])),
              ('ORIGINAL E4',Path(report['baseline_result'])),
              ('GESTURE-ONLY LR 2E-5',Path(report['candidate_result']))]
    case=BASE/'gesture_only_low_lr_full100/visual'/f'chain_{args.chain}'
    if (case/'metadata.json').exists():
        raise FileExistsError(case/'metadata.json')
    case.mkdir(parents=True,exist_ok=True)
    matches=json.loads((ROOT/'bvh_output/root_motion_validation/lookahead4_source_matches.json').read_text())
    _,source_id,start=matches[args.chain]
    source=ROOT/f"data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/{source_id.split('_')[0]}/{source_id}.bvh"
    hierarchy,raw,fps=read_full_bvh(source)
    source_frames=source_frames_at_15fps(raw,fps,start,220)
    stats=ROOT/'data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train/bvh_rot'
    mean,std=np.load(stats/'bvh_mean.npy'),np.load(stats/'bvh_std.npy')
    channels=np.asarray(CANONICAL_SPINE_NECK_141_CHANNELS)
    gt_error=None
    gt=variants[0][1]
    for index,(label,root) in enumerate(variants):
        values,_=metrics.load_windows(root/'gesture')
        chains=metrics.chain_slices(root,gt,len(values))
        assert chains==[(i,i+20) for i in range(0,100,20)]
        metrics.OVERLAP,metrics.LOOKAHEAD=20,4
        joined=metrics.stitch(values,chains)[0][args.chain][:220]
        if len(joined)!=220:
            raise RuntimeError('Unexpected visual timeline')
        degrees=joined*std+mean
        if index==0:
            gt_error=rotation_error_degrees(source_frames[:,channels],degrees)
            if gt_error['max']>=.001:
                raise RuntimeError(gt_error)
        full=np.repeat(source_frames[:1],len(degrees),axis=0)
        full[:,channels]=degrees
        full[:,0]+=(index-1)*110
        with (case/f'variant_{index}.bvh').open('x',encoding='utf-8',newline='\n') as stream:
            stream.writelines(hierarchy)
            stream.write(f'Frames: {len(full)}\nFrame Time: 0.06666667\n')
            np.savetxt(stream,full,fmt='%.7f')
    audio=[]
    for i in range(args.chain*20,(args.chain+1)*20):
        chunk,rate=sf.read(gt/f'audio/{i:05d}.wav',dtype='float32')
        if rate!=16000:
            raise RuntimeError('Unexpected audio rate')
        audio.append(chunk)
    joined_audio,steps=stitch_audio(audio)
    sf.write(case/'audio.wav',joined_audio[:round(220/15*16000)],16000)
    metadata={'labels':[label for label,_ in variants],'frames':220,'fps':15,
              'source':source_id,'source_start_frame_15fps':start,
              'audio_steps':steps,'gt_to_source_rotation_deg':gt_error,
              'title':'GESTURE-ONLY LOW-LR SCREEN - PAIRED PURE OUTPUT',
              'footer':'No smoothing or speed cap. Unmodelled root and legs held fixed.',
              'limitation':'One seed / selected chain. Candidate is not a production model.',
              'label_positions':[.5+(i-1)*110/485 for i in range(3)]}
    (case/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(case)


if __name__=='__main__':
    main()
