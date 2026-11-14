"""Offline localization of existing v4 jitter; no inference, training or filtering."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import analyze_full_validation_transitions as m
from analyze_principal_validation import ROOT, OUT, paths


def rms(x):
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))


def summary(x):
    return {"rms": rms(x), "median": float(np.median(x)),
            "p95": float(np.percentile(x, 95)), "max": float(np.max(x))}


def matrices(x, mean, std):
    return m.rotation_matrices(x.reshape(-1,141),mean,std).reshape(*x.shape[:2],47,3,3)


def velocity(rot):
    rel = np.swapaxes(rot[:,:-1],-1,-2) @ rot[:,1:]
    return np.rad2deg(Rotation.from_matrix(rel.reshape(-1,3,3)).as_rotvec()).reshape(*rel.shape[:-2],3)


def main():
    target = OUT / "jitter_localization.json"
    if target.exists():
        raise FileExistsError("Preserve existing diagnosis; use a separate version")
    gt_path,pred_path,teacher_path,stats = paths()
    paired = json.loads((OUT / "paired_rng_check.json").read_text())
    assert max(paired.values()) == 0
    mean,std = np.load(stats/'bvh_mean.npy'),np.load(stats/'bvh_std.npy')
    names = list(m.CANONICAL_SPINE_NECK_141_JOINTS)
    arms = [names.index(n) for n in m.ARM_JOINTS]
    chains = m.chain_slices(pred_path,gt_path,100)
    starts = [s for s,_ in chains]
    follow = np.array([i for i in range(100) if i not in starts])
    data,face,rots = {},{},{}
    ref_names = None
    sources = {}
    for label,path in [('gt',gt_path),('rolling',pred_path),('teacher',teacher_path)]:
        data[label],sample_names = m.load_windows(path/'gesture')
        face[label],face_names = m.load_windows(path/'expression')
        assert sample_names == face_names and (ref_names is None or sample_names == ref_names)
        ref_names = sample_names
        assert m.chain_slices(path,gt_path,100) == chains
        rots[label] = matrices(data[label],mean,std)
        digest = hashlib.sha256()
        for kind in ('gesture','expression'):
            for file in sorted((path/kind).glob('*.npy')):
                digest.update(file.name.encode()); digest.update(file.read_bytes())
        sources[label] = {"root": str(path.relative_to(ROOT)), "array_sha256":digest.hexdigest()}
    result = {"scope":"5 matched chains / 100 windows; local SO(3), degrees per frame, 15fps; no filtering",
              "sources":sources,"first_window_pairing":paired,"within_window":{},
              "rolling_seams":{},"prefix_distribution":{},"loss_scale":{},
              "limits":["Single seed and five-epoch checkpoint, not proof of final convergence",
                        "Teacher has GT in BOTH modalities; cannot identify which modality causes drift",
                        "Exported Euler is converted to rotations; no Euler angle subtraction",
                        "Scalar loss fractions do not establish parameter gradient dominance"]}
    for label,rot in rots.items():
        # Strict segment interior: every derivative stencil lies in generated frames 20:30.
        v = velocity(rot[:,20:30]); j = np.diff(v,n=2,axis=1)
        full_v = velocity(rot)
        item = {"arm_interior_jerk_rms":rms(j[:,:,arms]),
                "arm_interior_speed_rms":rms(v[:,:,arms]),
                "first_windows_arm_interior_jerk_rms":rms(j[starts][:,:,arms]),
                "later_windows_arm_interior_jerk_rms":rms(j[follow][:,:,arms]),
                "expression_interior_jerk_rms":rms(np.diff(face[label][:,20:30],n=3,axis=1)),
                "arm_speed_by_generated_offset_0_to_13": [rms(full_v[:,19+k,arms]) for k in range(14)],
                "per_joint_interior_jerk_rms":dict(zip(names,map(float,np.sqrt(np.mean(j*j,axis=(0,1,3))))))}
        if label != 'gt':
            gtj = np.diff(velocity(rots['gt'][:,20:30]),n=2,axis=1)
            excess = np.mean(j*j,axis=(0,1,3))-np.mean(gtj*gtj,axis=(0,1,3))
            item['top_joint_excess_jerk_energy'] = [
                {"joint":names[i],"excess_mean_square":float(excess[i]),
                 "ratio_to_gt":item['per_joint_interior_jerk_rms'][names[i]] /
                    max(result['within_window']['gt']['per_joint_interior_jerk_rms'][names[i]],1e-12)}
                for i in np.argsort(excess)[::-1][:12]]
            error = np.rad2deg(Rotation.from_matrix((np.swapaxes(rot,-1,-2)@rots['gt']).reshape(-1,3,3)).magnitude()).reshape(100,34,47)
            item['arm_pose_error_mean_deg_by_chain_position'] = error[:,20:30,arms].reshape(5,20,10,len(arms)).mean(axis=(0,2,3)).tolist()
        result['within_window'][label] = item
    for label in ('rolling','teacher'):
        for key in ('arm_interior_jerk_rms','arm_interior_speed_rms','first_windows_arm_interior_jerk_rms',
                    'later_windows_arm_interior_jerk_rms','expression_interior_jerk_rms'):
            result['within_window'][label][key+'_ratio_to_gt'] = result['within_window'][label][key]/result['within_window']['gt'][key]
    m.OVERLAP,m.LOOKAHEAD = 20,4
    for label in ('gt','rolling'):
        seqs = m.stitch(data[label],chains)[0]
        chunks = {k:[] for k in ('speed_seam','speed_inside','jerk_seam','jerk_inside')}
        for seq in seqs:
            v = m.velocity_vectors(m.rotation_matrices(seq,mean,std)); t = np.arange(1,len(seq))
            chunks['speed_seam'].append(v[(t>=30)&(t%10==0)][:,arms])
            chunks['speed_inside'].append(v[(t>=30)&(t%10!=0)][:,arms])
            j = np.diff(v,n=2,axis=0); t = np.arange(3,len(seq))
            chunks['jerk_seam'].append(j[(t>=30)&(t%10<=2)][:,arms])
            chunks['jerk_inside'].append(j[(t>=30)&(t%10>2)][:,arms])
        result['rolling_seams'][label] = {k:{'rms':rms(np.concatenate(v)),
           'frame_count':sum(len(x) for x in v),'energy':float(sum(np.sum(x*x) for x in v))} for k,v in chunks.items()}
    aa_std = np.maximum(np.load(stats.parent/'axis_angle_std.npy'),.01).reshape(47,3)
    clean = Rotation.from_matrix(rots['gt'][follow,:20].reshape(-1,3,3)).as_rotvec().reshape(95,20,47,3)
    perturbation = np.random.default_rng(1234).normal(size=clean.shape)*aa_std*.02
    noisy_rot = Rotation.from_rotvec((clean+perturbation).reshape(-1,3)).as_matrix().reshape(95,20,47,3,3)
    for label,rot in [('training_noise_simulation',noisy_rot),('actual_rolling_prefix',rots['rolling'][follow,:20])]:
        rel = np.swapaxes(rots['gt'][follow,:20],-1,-2)@rot
        err = np.rad2deg(Rotation.from_matrix(rel.reshape(-1,3,3)).magnitude()).reshape(95,20,47)
        result['prefix_distribution'][label] = {'all_joint_angle_error_deg':summary(err),
                                                'arm_angle_error_deg':summary(err[:,:,arms])}
    last = [line for line in (ROOT/'logs/train_beat_FM_aa_principal_v4_lookahead4_pilot_v1.log').read_text(errors='replace').splitlines() if 'loss_model_pred:' in line][-1]
    loss = {k:float(v) for k,v in re.findall(r'(loss_\w+|final_loss):\s*([\d.]+)',last)}
    result['loss_scale'] = {'last_logged_step':750,'weighted_scalars':loss,
        'all_temporal_fraction_of_total':sum(loss[k] for k in ('loss_vel_rec','loss_acc_rec','loss_jerk_rec','loss_temporal_tail'))/loss['final_loss'],
        'jerk_fraction_of_total':loss['loss_jerk_rec']/loss['final_loss']}
    target.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('sources','within_window')},indent=2))
    for label,item in result['within_window'].items():
        print(label,json.dumps(item,indent=2))


if __name__ == '__main__':
    main()
