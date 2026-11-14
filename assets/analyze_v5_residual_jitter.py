"""Localize residual arm jitter in matched 100-window pure outputs; no filtering."""
import json
from pathlib import Path

import numpy as np

import analyze_full_validation_transitions as metrics
from diagnose_principal_jitter import matrices, velocity, rms
import local_v5_pilot as pilot
from probe_v5_generated_history import BASE


def reversal_counts(v, joint):
    a=v[:,:-1,joint]
    b=v[:,1:,joint]
    na=np.linalg.norm(a,axis=-1)
    nb=np.linalg.norm(b,axis=-1)
    active=(na>=1.0)&(nb>=1.0)
    cosine=np.sum(a*b,axis=-1)/np.maximum(na*nb,1e-12)
    reversed_steps=active&(cosine<=-0.3)
    return {'active_pairs':int(active.sum()),
            'opposing_pairs':int(reversed_steps.sum()),
            'opposing_rate_among_active':float(reversed_steps.sum()/active.sum()) if active.any() else None}


def main():
    folder=BASE/'gesture_only_low_lr_full100'
    output=folder/'residual_jitter.json'
    if output.exists():
        raise FileExistsError(output)
    bound=json.loads((folder/'comparison.json').read_text())
    assert bound['status']=='FULL100_REVIEW_COMPLETE_NOT_PRODUCTION_APPROVAL'
    roots={'gt':Path(bound['ground_truth_result']),
           'original_e4':Path(bound['baseline_result']),
           'gesture_only_low_lr':Path(bound['candidate_result'])}
    stats=pilot.ROOT/'data/BEAT/beat_cache'/pilot.CACHE/'train/bvh_rot'
    mean,std=np.load(stats/'bvh_mean.npy'),np.load(stats/'bvh_std.npy')
    joint_names=list(metrics.CANONICAL_SPINE_NECK_141_JOINTS)
    arm_names=list(metrics.ARM_JOINTS)
    arms=[joint_names.index(name) for name in arm_names]
    chains=[(i,i+20) for i in range(0,100,20)]
    windows={}
    rotations={}
    vel={}
    jerks={}
    expected_names=None
    for label,root in roots.items():
        windows[label],names=metrics.load_windows(root/'gesture')
        assert expected_names is None or names==expected_names
        expected_names=names
        assert metrics.chain_slices(root,roots['gt'],100)==chains
        rotations[label]=matrices(windows[label],mean,std)
        vel[label]=velocity(rotations[label][:,20:30])
        jerks[label]=np.diff(vel[label],n=2,axis=1)
    result={'scope':'100 paired windows, strict committed region [20,30) and stitched 20+10+4; local SO(3) angular derivatives in degrees/frame; no smoothing.',
            'joint_groups':{},'rolling':{},'top_candidate_windows':[],
            'top_candidate_regressions':[],
            'limits':['Angular jerk and reversal are operational jitter proxies, not perceived naturalness.',
                      'One seed / five selected chains; high-frequency motion can also be intentional gesture.']}
    for name,joint in zip(arm_names,arms):
        row={}
        for label in roots:
            j=jerks[label][:,:,joint]
            row[label]={'interior_jerk_rms':rms(j),
                        'interior_jerk_p95_vector_norm':float(np.percentile(np.linalg.norm(j,axis=-1),95)),
                        'speed_rms':rms(vel[label][:,:,joint]),
                        'reversal':reversal_counts(vel[label],joint)}
        row['candidate_jerk_ratio_to_gt']=row['gesture_only_low_lr']['interior_jerk_rms']/row['gt']['interior_jerk_rms']
        row['candidate_jerk_change_vs_original_pct']=100*(row['gesture_only_low_lr']['interior_jerk_rms']/row['original_e4']['interior_jerk_rms']-1)
        result['joint_groups'][name]=row
    metrics.OVERLAP,metrics.LOOKAHEAD=20,4
    for label,values in windows.items():
        seam=[];interior=[]
        for sequence in metrics.stitch(values,chains)[0]:
            j=np.diff(metrics.velocity_vectors(metrics.rotation_matrices(sequence,mean,std)),n=2,axis=0)
            last_frame=np.arange(3,len(sequence))
            seam.append(j[(last_frame>=30)&(last_frame%10<=2)][:,arms])
            interior.append(j[(last_frame>=30)&(last_frame%10>2)][:,arms])
        result['rolling'][label]={'seam_arm_jerk_rms':rms(np.concatenate(seam)),
                                   'interior_arm_jerk_rms':rms(np.concatenate(interior))}
    gt_window=np.sqrt(np.mean(jerks['gt'][:,:,arms]**2,axis=(1,2,3)))
    original_window=np.sqrt(np.mean(jerks['original_e4'][:,:,arms]**2,axis=(1,2,3)))
    candidate_window=np.sqrt(np.mean(jerks['gesture_only_low_lr'][:,:,arms]**2,axis=(1,2,3)))
    rows=[]
    for index in range(100):
        rows.append({'window_index':index,'chain_index':index//20,'window_in_chain':index%20,
                     'gt_arm_jerk_rms':float(gt_window[index]),
                     'original_arm_jerk_rms':float(original_window[index]),
                     'candidate_arm_jerk_rms':float(candidate_window[index]),
                     'candidate_ratio_to_gt':float(candidate_window[index]/max(gt_window[index],1e-12)),
                     'candidate_change_vs_original_pct':float(100*(candidate_window[index]/max(original_window[index],1e-12)-1))})
    result['top_candidate_windows']=sorted(rows,key=lambda item:item['candidate_arm_jerk_rms'],reverse=True)[:12]
    result['top_candidate_regressions']=sorted(rows,key=lambda item:item['candidate_arm_jerk_rms']-item['original_arm_jerk_rms'],reverse=True)[:12]
    output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'rolling':result['rolling'],
                      'joint_jerk_ratios_to_gt':{name:item['candidate_jerk_ratio_to_gt'] for name,item in result['joint_groups'].items()},
                      'top_candidate_windows':result['top_candidate_windows'][:5],
                      'top_candidate_regressions':result['top_candidate_regressions'][:5]},indent=2))


if __name__=='__main__':
    main()
