"""Offline motion amplitude and joint-level jerk for the optimizer-state screen."""
import json
import numpy as np
from scipy.spatial.transform import Rotation

from probe_v5_adam_state import OUT, SCREEN, ROOT
import local_v5_pilot as pilot
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS


def main(extended=False,time_balance=False,gesture_only_low_lr=False,jerk_x4=False,
         isolated_low_t=False):
    destination=(OUT.parent/'gesture_only_low_t_screen/motion_analysis.json' if isolated_low_t else
                 OUT.parent/'gesture_only_jerk_x4_screen/motion_analysis.json' if jerk_x4 else
                 OUT.parent/'gesture_only_low_lr_screen/motion_analysis.json' if gesture_only_low_lr else
                 OUT.parent/'time_balance_screen/motion_analysis.json' if time_balance else
                 OUT.parent/'temporal_weight_screen/motion_analysis.json' if extended else
                 OUT/'motion_analysis.json')
    if destination.exists():
        raise FileExistsError(destination)
    report=json.loads((OUT/'report.json').read_text())
    assert report['status']=='BOUNDED_SCREEN_COMPLETE_NOT_PILOT_APPROVAL'
    root=ROOT/'data/BEAT/beat_cache'/pilot.CACHE/'train'
    mean=np.load(root/'axis_angle_mean.npy')
    std=np.maximum(np.load(root/'axis_angle_std.npy'),.01)
    original=np.load(SCREEN/'outputs.npz',allow_pickle=False)
    preserved=np.load(OUT/'outputs.npz',allow_pickle=False)
    np.testing.assert_array_equal(original['target'],preserved['target'])
    names=list(CANONICAL_SPINE_NECK_141_JOINTS)
    arms=[names.index(name) for name in ('RShoulder','RArm','RArm1','RHand','LShoulder','LArm','LArm1','LHand')]
    def rotations(raw):
        x=raw[1:,:,20:30,:141].reshape(-1,10,141)
        aa=(x*std+mean).reshape(-1,10,47,3)
        return Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(-1,10,47,3,3)
    def per_variant(raw):
        r=rotations(raw)
        relative=r[:,:-1].swapaxes(-1,-2)@r[:,1:]
        v=np.rad2deg(Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec()).reshape(-1,9,47,3)
        jerk=np.diff(v,n=2,axis=1)
        delta=r[:,:1].swapaxes(-1,-2)@r
        angle=np.rad2deg(Rotation.from_matrix(delta.reshape(-1,3,3)).magnitude()).reshape(-1,10,47)
        return {'arm_joint_jerk_rms':{name:float(np.sqrt(np.mean(jerk[:,:,i]**2))) for name,i in zip(
                    ('RShoulder','RArm','RArm1','RHand','LShoulder','LArm','LArm1','LHand'),arms)},
                'within_window_rotation_extent_rms_deg':float(np.sqrt(np.mean(angle**2))),
                'arm_within_window_rotation_extent_rms_deg':float(np.sqrt(np.mean(angle[...,arms]**2))),
                'arm_step_gt30_fraction':float((np.linalg.norm(v[:,:,arms],axis=-1)>30).mean()),
                'arm_step_gt60_fraction':float((np.linalg.norm(v[:,:,arms],axis=-1)>60).mean())}
    sources=[('unmodified',original),('gt_history',original),('preserved_adam',preserved)]
    if extended or time_balance or gesture_only_low_lr or jerk_x4 or isolated_low_t:
        diverse=np.load(OUT.parent/'optimizer_state_diverse_screen/outputs.npz',allow_pickle=False)
        candidate=np.load(OUT.parent/('gesture_only_low_t_screen' if isolated_low_t else
                                      'gesture_only_jerk_x4_screen' if jerk_x4 else
                                      'gesture_only_low_lr_screen' if gesture_only_low_lr else
                                      'time_balance_screen' if time_balance else
                                      'temporal_weight_screen')/'outputs.npz',allow_pickle=False)
        np.testing.assert_array_equal(original['target'],diverse['target'])
        np.testing.assert_array_equal(original['target'],candidate['target'])
        sources.extend([('unique_data',diverse),
                        ('gesture_only_low_t' if isolated_low_t else
                         'gesture_only_jerk_x4' if jerk_x4 else
                         'gesture_only_low_lr' if gesture_only_low_lr else
                         'time_balance' if time_balance else 'gesture_x4',candidate)])
    if jerk_x4 or isolated_low_t:
        control=np.load(OUT.parent/'gesture_only_low_lr_screen/outputs.npz',allow_pickle=False)
        np.testing.assert_array_equal(original['target'],control['target'])
        sources.append(('gesture_only_low_lr',control))
    result={'scope':'Same four validation chains, two seeds and 20 committed windows per seed; new frames 20:30 only; no model evaluation or sampling.',
            'target':per_variant(original['target']),
            'variants':{name:per_variant(np.concatenate([source[f'{name}__{seed}'] for seed in (1234,5678)],axis=1))
                        for name,source in sources}}
    with destination.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--extended']:
        main(extended=True)
    elif sys.argv[1:]==['--time-balance']:
        main(time_balance=True)
    elif sys.argv[1:]==['--gesture-only-low-lr']:
        main(gesture_only_low_lr=True)
    elif sys.argv[1:]==['--jerk-x4']:
        main(jerk_x4=True)
    elif sys.argv[1:]==['--isolated-low-t']:
        main(isolated_low_t=True)
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit('Usage: analyze_v5_adam_state.py [--extended|--time-balance|--gesture-only-low-lr|--jerk-x4|--isolated-low-t]')
