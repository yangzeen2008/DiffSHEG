"""Independent matrix-based readback and static figure; no model/producer imports."""
from pathlib import Path
import ast
import hashlib
import json
import sys
import zipfile
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'logs/c010_training_rollout_gap_20261022'
HIST = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/full_cache_lr_pair_v1'


def load(p):
    return json.loads(Path(p).read_text('utf-8'))


def save(name, data):
    with (OUT/name).open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def scalar_rms(a):
    return float(np.sqrt(np.mean(np.asarray(a,dtype=float)**2)))


def matrix_angles(a,b):
    shape = np.broadcast_shapes(a.shape,b.shape)
    aa = np.array(np.broadcast_to(a,shape),copy=True).reshape(-1,3)
    bb = np.array(np.broadcast_to(b,shape),copy=True).reshape(-1,3)
    ma,mb = Rotation.from_rotvec(aa).as_matrix(),Rotation.from_rotvec(bb).as_matrix()
    # atan2(sin,cos) retains precision near identity while using explicit matrices.
    rel=ma.transpose(0,2,1)@mb
    skew=np.stack((rel[:,2,1]-rel[:,1,2],rel[:,0,2]-rel[:,2,0],rel[:,1,0]-rel[:,0,1]),axis=-1)/2
    cosine=(np.trace(rel,axis1=1,axis2=2)-1)/2
    return np.rad2deg(np.arctan2(np.linalg.norm(skew,axis=1),cosine)).reshape(shape[:-1])


def main():
    result=load(OUT/'result_v1.json')
    for b in result['input_bindings']:
        raw=(ROOT/b['path']).read_bytes()
        assert len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256'],b['path']
    with zipfile.ZipFile(HIST/'source_snapshot.zip') as z:
        tree=ast.parse(z.read('datasets/beat_bvh_layout.py').decode('utf-8-sig'))
    assignment=next(n for n in tree.body if isinstance(n,ast.Assign) and any(
        isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets))
    names=ast.literal_eval(assignment.value)
    arms=[names.index(n) for n in ('RShoulder','RArm','RArm1','RHand','LShoulder','LArm','LArm1','LHand')]
    rng=np.random.default_rng(220226)
    angle_diff,noise_diff,norm_diff=[],[],[]
    checked=[]
    with np.load(ROOT/'logs/c010_reported_motion_localization_20261022/localized_arrays_v1.npz',allow_pickle=False) as arrays:
        for si,bankpath in [(3,'paired_diagnostic_v1'),(5,'shared_speaker_replication_v1')]:
            with np.load(ROOT/f'bvh_output/official_diffsheg/{bankpath}/inputs.npz',allow_pickle=False) as bank:
                std=bank['aa_std'].astype(float).reshape(47,3)
                mean=bank['aa_mean'].astype(float).reshape(47,3)
                bi=3 if si==3 else 1
                normalized_target=bank['target'][bi,:4,:,:141].astype(float).reshape(4,34,47,3)
            gt=arrays[f's{si}_GT_None_axis_angle']
            for seed in (144123,244123):
                generated=arrays[f's{si}_E9_{seed}_axis_angle']
                for wi,boundary in enumerate((30,40,50),1):
                    h=generated[boundary-20:boundary]
                    g=normalized_target[wi,:20]*std+mean
                    assert np.max(np.abs(g-gt[boundary-20:boundary]))<1e-6
                    row=next(r for r in result['history_rows'] if (r['source_index'],r['seed'],r['window_index'])==(si,seed,wi))
                    value=scalar_rms(matrix_angles(h,g)[:,arms])
                    perturb=rng.normal(0,.02,(64,20,141)).reshape(64,20,47,3)*std
                    calibration=scalar_rms(matrix_angles(g[None]+perturb,g[None])[:,:,arms])
                    normalized=scalar_rms(((h-g)/std)[:,arms])/.02
                    angle_diff.append(abs(value-row['arm_SO3_GT_RMS_deg']))
                    noise_diff.append(abs(calibration-row['noise_calibration_arm_SO3_RMS_deg']))
                    norm_diff.append(abs(normalized-row['arm_normalized_coordinate_RMS_over_nominal_context_std']))
        for row in result['unconditional_first_window']:
            si,seed=row['source_index'],row['seed']
            points=arrays[f's{si}_E9_{seed}_positions'][:30]
            truth=arrays[f's{si}_GT_None_positions'][:30]
            hands=[]
            for j,name in ((1,'LeftHand'),(2,'RightHand')):
                # Recurrence is independent of np.diff(...,n=2) in the main audit.
                acc=(points[2:,j]-2*points[1:-1,j]+points[:-2,j])*225
                ref=(truth[2:,j]-2*truth[1:-1,j]+truth[:-2,j])*225
                a=float(np.sqrt(np.mean(np.einsum('ij,ij->i',acc,acc))))
                g=float(np.sqrt(np.mean(np.einsum('ij,ij->i',ref,ref))))
                ratio=a/g
                expected=row['left_hand_acceleration_GT_ratio' if j==1 else 'right_hand_acceleration_GT_ratio']
                assert abs(ratio-expected)<1e-10
                steps=points[1:,j]-points[:-1,j]
                eligible=(np.linalg.norm(steps[:-1],axis=1)>.01)&(np.linalg.norm(steps[1:],axis=1)>.01)
                reversals=eligible&(np.einsum('ij,ij->i',steps[:-1],steps[1:])<0)
                hands.append(dict(joint=name,acceleration_RMS_m_s2=a,GT_acceleration_RMS_m_s2=g,
                    GT_ratio=ratio,reversals_over90deg_both_steps_over1cm=int(reversals.sum()),
                    eligible_reversal_pairs=int(eligible.sum())))
            checked.append(dict(source_index=si,seed=seed,first30frames_hands=hands))
    assert max(angle_diff)<1e-10 and max(noise_diff)<1e-10 and max(norm_diff)<1e-10
    assert not any(m in sys.modules for m in ('torch','bpy','models','trainers'))
    save('independent_readback_v1.json',dict(status='SAVED_JOINED_ARRAY_MATRIX_READBACK_PASS',
        arm_SO3_RMS_max_abs_error_deg=max(angle_diff),noise_calibration_SO3_RMS_max_abs_error_deg=max(noise_diff),
        normalized_RMS_ratio_max_abs_error=max(norm_diff),contexts_checked=12,
        unconditional_first_window=checked,
        limitations='Independent formulas and joined-array source, same SciPy rotation library. Not an independent model experiment. Large ratios may involve quiet GT; absolute acceleration and reversal support are retained.',
        input_bindings_unchanged=True,new_updates=0,new_model_calls=0,weights_loaded=0))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    clip_names={3:'Lawrence6',5:'Lawrence108'}
    labels=[f"{clip_names[r['source_index']]} / {r['seed']} / w{r['window_index']}" for r in result['history_rows']]
    fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
    x=np.arange(12)
    axes[0].bar(x-.18,[r['arm_SO3_GT_RMS_deg'] for r in result['history_rows']],.36,label='Saved generated history vs corresponding GT')
    axes[0].bar(x+.18,[r['noise_calibration_arm_SO3_RMS_deg'] for r in result['history_rows']],.36,label='Training IID .02 context perturbation')
    axes[0].set_ylabel('Arm local rotation RMS (degrees)')
    axes[0].set_xticks(x,labels,rotation=75,fontsize=7)
    axes[0].set_title('Different context scales; not a motion correctness test')
    axes[0].legend(fontsize=7)
    hand_labels=[];pred=[];gt=[]
    for r in checked:
        for h in r['first30frames_hands']:
            hand_labels.append(f"{clip_names[r['source_index']]} / {r['seed']} / {h['joint'][0]}")
            pred.append(h['acceleration_RMS_m_s2']);gt.append(h['GT_acceleration_RMS_m_s2'])
    y=np.arange(8)
    axes[1].bar(y-.18,pred,.36,label='Saved first window')
    axes[1].bar(y+.18,gt,.36,label='Corresponding GT')
    axes[1].set_xticks(y,hand_labels,rotation=75,fontsize=7)
    axes[1].set_ylabel('World hand acceleration RMS (m/s²)')
    axes[1].set_title('First30 frames: no cross-window seam present')
    axes[1].legend(fontsize=7)
    fig.suptitle('Two exposed clips, one speaker, four tracks; descriptive CPU audit')
    for suffix in ('png','pdf'):
        p=OUT/f'context_and_first_window_v1.{suffix}'
        assert not p.exists()
        fig.savefig(p,dpi=170)
    print(json.dumps(dict(status='READBACK_PASS',contexts=12,angle_max_error=max(angle_diff),
        noise_max_error=max(noise_diff),first_windows=checked),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
