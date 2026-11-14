"""Read-only five-chain paired diagnostic for the gesture-only screen candidate."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import analyze_full_validation_transitions as metrics
from diagnose_principal_jitter import matrices,velocity,rms
import local_v5_pilot as pilot
from probe_v5_generated_history import BASE


def main():
    folder=BASE/'gesture_only_low_lr_full100'
    target=folder/'per_chain.json'
    if target.exists():
        raise FileExistsError(target)
    complete=json.loads((folder/'comparison.json').read_text())
    assert complete['status']=='FULL100_REVIEW_COMPLETE_NOT_PRODUCTION_APPROVAL'
    paths={'gt':Path(complete['ground_truth_result']),
           'original_e4':Path(complete['baseline_result']),
           'gesture_only_low_lr':Path(complete['candidate_result'])}
    stats=pilot.ROOT/'data/BEAT/beat_cache'/pilot.CACHE/'train/bvh_rot'
    mean,std=np.load(stats/'bvh_mean.npy'),np.load(stats/'bvh_std.npy')
    arm_ids=[list(metrics.CANONICAL_SPINE_NECK_141_JOINTS).index(name)
             for name in metrics.ARM_JOINTS]
    chains=[(i,i+20) for i in range(0,100,20)]
    windows={}
    reference_names=None
    for label,path in paths.items():
        windows[label],names=metrics.load_windows(path/'gesture')
        assert reference_names is None or names==reference_names
        reference_names=names
        assert metrics.chain_slices(path,paths['gt'],100)==chains
    metrics.OVERLAP,metrics.LOOKAHEAD=20,4
    stitched={label:metrics.stitch(values,chains)[0] for label,values in windows.items()}
    gt_rot=[metrics.rotation_matrices(item[20:220],mean,std) for item in stitched['gt']]
    result={'scope':'Five matched validation chains, 200 new physical frames per chain; strict committed-window arm derivatives; pure output.',
            'chains':[],'limitations':'Single seed and five preselected chains; coefficient and SO(3) metrics are not a visual naturalness judgement.'}
    for index,(start,end) in enumerate(chains):
        item={'chain_index':index,'window_range':[start,end],
              'candidates':{}}
        gt_windows=matrices(windows['gt'][start:end],mean,std)
        gt_v=velocity(gt_windows[:,20:30])[:,:,arm_ids]
        gt_j=np.diff(gt_v,n=2,axis=1)
        for label in ('original_e4','gesture_only_low_lr'):
            rot=metrics.rotation_matrices(stitched[label][index][20:220],mean,std)
            relative=np.swapaxes(gt_rot[index],-1,-2)@rot
            angle=Rotation.from_matrix(relative.reshape(-1,3,3)).magnitude()
            prediction=matrices(windows[label][start:end],mean,std)
            v=velocity(prediction[:,20:30])[:,:,arm_ids]
            j=np.diff(v,n=2,axis=1)
            rolling_v=metrics.velocity_vectors(rot)[:,arm_ids]
            item['candidates'][label]={
                'rotation_mse_rad2':float(np.mean(angle**2)),
                'arm_interior_jerk_rms_deg_per_frame3':rms(j),
                'arm_interior_jerk_ratio_to_gt':rms(j)/rms(gt_j),
                'arm_interior_speed_ratio_to_gt':rms(v)/rms(gt_v),
                'arm_rolling_step_max_deg':float(np.max(np.linalg.norm(rolling_v,axis=-1)))}
        item['percent_change']={key:100*(item['candidates']['gesture_only_low_lr'][key]/
                                  item['candidates']['original_e4'][key]-1)
                                for key in ('rotation_mse_rad2','arm_interior_jerk_rms_deg_per_frame3',
                                            'arm_interior_speed_ratio_to_gt','arm_rolling_step_max_deg')}
        result['chains'].append(item)
    target.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
