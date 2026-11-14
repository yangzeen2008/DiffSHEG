"""E139: archived E138 first-window/joint/time localization; no network calls."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation
import run_v5_memorization_benchmark as b
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = b.BASE / 'late_gesture_isolation_v3'
OUT = b.BASE / 'gesture_regression_v1'
STARTS = (0, 1000, 2000, 3000, 4000)
PHASES = {'first': [0], 'early': list(range(1, 5)),
          'middle': list(range(5, 10)), 'late': list(range(10, 20))}


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def decompose(v):
    # v: chains, windows, committed frames, joints, xyz, in degrees.
    mean = v.mean(axis=2, keepdims=True)
    mse = np.square(v).sum(-1).mean()
    bias = np.square(mean).sum(-1).mean()
    shape = np.square(v-mean).sum(-1).mean()
    np.testing.assert_allclose(mse, bias+shape, rtol=1e-12, atol=1e-10)
    return {'rms_deg': float(np.sqrt(mse)), 'mean_residual_energy_deg2': float(bias),
            'centered_residual_energy_deg2': float(shape), 'mean_energy_fraction': float(bias/mse)}


def main():
    OUT.mkdir(exist_ok=False)
    report, summary, protocol = [read(SOURCE / p) for p in ('report.json', 'summary.json', 'protocol.json')]
    assert read(SOURCE/'verification.json')['status'] == 'PASS'
    assert sha(SOURCE/'evaluation_data.npz') == report['evaluation_data_sha256']
    for name, digest in protocol['source_hashes'].items():
        assert sha(ROOT/name) == digest, name
    bank = dict(np.load(SOURCE/'evaluation_data.npz', allow_pickle=False))
    gt = b.rotations(bank['target'], bank)
    target = gt[:, :, 20:30]
    names = b.CANONICAL_SPINE_NECK_141_JOINTS
    models, vectors, hashes = {}, {}, {}
    for model in ('e9', 'gesture_only'):
        models[model], vectors[model] = {}, {}
        for mode in ('teacher', 'rolling'):
            path = SOURCE/f'{model}_{mode}.npy'
            hashes[path.name] = sha(path)
            assert hashes[path.name] == report['evaluation'][model]['outputs'][mode]
            pred = np.load(path, allow_pickle=False)
            rotation = b.rotations(pred, bank)
            rel = target.swapaxes(-1,-2) @ rotation[:, :, 20:30]
            vec = np.rad2deg(Rotation.from_matrix(rel.reshape(-1,3,3)).as_rotvec()).reshape(5,20,10,47,3)
            vectors[model][mode] = vec
            result = {}
            for group, ids in (('arm', b.ARMS), ('finger', b.FINGERS)):
                x = vec[..., ids, :]
                global_result = decompose(x)
                np.testing.assert_allclose(global_result['rms_deg'], summary['models'][model][mode]['global'][group+'_pose_rms_deg'], rtol=1e-10)
                result[group] = {'global': global_result,
                    'chain_window_rms': np.sqrt(np.square(x).sum(-1).mean(axis=(2,3))).tolist(),
                    'joint_rms': {names[j]: float(np.sqrt(np.square(vec[...,j,:]).sum(-1).mean())) for j in ids},
                    'phases': {k: decompose(x[:, idx]) for k,idx in PHASES.items()},
                    'chains': [{'start': start, 'phases': {k: decompose(x[ci:ci+1,idx]) for k,idx in PHASES.items()},
                        'joint_rms': {names[j]: float(np.sqrt(np.square(vec[ci,...,j,:]).sum(-1).mean())) for j in ids}}
                        for ci,start in enumerate(STARTS)]}
            # Timeline of physical arm jerk within each committed segment.
            vel = b.velocity(rotation[:,:,20:30])
            jerk = np.diff(vel,n=2,axis=2)[...,b.ARMS,:]
            gt_jerk = np.diff(b.velocity(target),n=2,axis=2)[...,b.ARMS,:]
            result['arm_jerk_by_chain_window'] = np.sqrt(np.square(jerk).mean(axis=(2,3,4))).tolist()
            result['gt_arm_jerk_by_chain_window'] = np.sqrt(np.square(gt_jerk).mean(axis=(2,3,4))).tolist()
            result['chain4000_arm_joint_jerk'] = {
                names[j]: {'pred': float(np.sqrt(np.square(np.diff(vel[4],n=2,axis=1)[:,:,j,:]).mean())),
                           'gt': float(np.sqrt(np.square(np.diff(b.velocity(target[4]),n=2,axis=1)[:,:,j,:]).mean()))}
                for j in b.ARMS}
            models[model][mode] = result
        np.testing.assert_array_equal(vectors[model]['teacher'][:,0], vectors[model]['rolling'][:,0])
    attribution = {}
    for mode in ('teacher', 'rolling'):
        old, new = [vectors[m][mode][..., b.FINGERS,:] for m in ('e9','gesture_only')]
        delta = np.square(new).sum(-1) - np.square(old).sum(-1)
        first = float(delta[:,0].sum()/delta.sum())
        mean_delta = decompose(new)['mean_residual_energy_deg2']-decompose(old)['mean_residual_energy_deg2']
        total_delta = float(delta.mean())
        per_joint = delta.sum(axis=(0,1,2))
        attribution[mode] = {'delta_mse_deg2': total_delta, 'first_window_signed_energy_share': first,
            'mean_residual_delta_deg2': mean_delta,
            'centered_residual_delta_deg2': total_delta-mean_delta,
            'per_joint_delta_deg2': {names[j]:float(per_joint[k]/(5*20*10)) for k,j in enumerate(b.FINGERS)},
            'clips_late_more_error_than_early': {m: sum(
                models[m][mode]['finger']['chains'][c]['phases']['late']['rms_deg'] >
                models[m][mode]['finger']['chains'][c]['phases']['early']['rms_deg'] for c in range(5))
                for m in models}}
    result = {'experiment': 'E-139', 'status': 'ARCHIVED_DIAGNOSIS_COMPLETE',
        'input_hashes': hashes, 'data_sha256': report['evaluation_data_sha256'],
        'source_sha256': sha(Path(__file__)), 'models': models, 'finger_energy_change': attribution,
        'new_model_windows': 0, 'optimizer_updates': 0, 'sealed_outputs_read': False,
        'support': 'Five known validation development clips/four speakers, one seed, 20 overlapping windows, frames20:30 only.',
        'limits': 'Post-hoc localization, no causal attribution or gate change. Mean/centered terms decompose log(GT^-1 prediction) in local joint coordinates, not independently correctable errors. Signed energy shares may exceed 0..1. GT is not the unique valid gesture.'}
    (OUT/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for ci,start in enumerate(STARTS):
        ax=axes.flat[ci]
        for model,color in (('e9','#566477'),('gesture_only','#c06b2b')):
            for mode,style in (('teacher','--'),('rolling','-')):
                ax.plot(np.arange(20)*10/15,models[model][mode]['finger']['chain_window_rms'][ci],style,color=color,label=f'{model} {mode}')
        ax.set(title=f'Clip start {start}',xlabel='Committed window offset (s)',ylabel='Finger rotation RMS (degrees)')
        ax.grid(alpha=.2)
    axes.flat[5].axis('off');axes.flat[5].legend(*axes.flat[0].get_legend_handles_labels(),loc='center')
    fig.suptitle('E138 hand regression: all five known clips, same seed; no new inference')
    fig.savefig(OUT/'finger_timelines.png',dpi=140);fig.savefig(OUT/'finger_timelines.pdf');plt.close(fig)
    print(json.dumps({'phases':{m:{mode:models[m][mode]['finger']['phases'] for mode in models[m]} for m in models},
                      'energy': attribution},indent=2),flush=True)


if __name__ == '__main__':
    main()
