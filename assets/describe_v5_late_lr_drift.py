"""Post-hoc CPU description of E095 saved chains; no model execution or new gate."""
import hashlib
import json
from pathlib import Path

import analyze_v5_late_lr_pair as a
import numpy as np
import torch
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt


def main():
    torch.set_num_threads(2)
    out = a.OUT
    report = a.read(out / 'report.json')
    assert a.read(out / 'verification.json')['status'] == 'PASS'
    assert report['status'] == 'COMPLETE_PENDING_OFFLINE_METRICS'
    bank = dict(np.load(out / 'evaluation_data.npz', allow_pickle=False))
    assert a.r.digest(out / 'evaluation_data.npz') == report['evaluation_data_sha256']
    target = a.b.rotations(bank['target'], bank)
    summary = a.read(out / 'summary.json')
    results = {}
    for label in a.LABELS:
        results[label] = {}
        for mode in a.MODES:
            path = out / (label + '_' + mode + '.npy')
            assert a.r.digest(path) == report['evaluation'][label]['outputs'][mode]
            pred = np.load(path, allow_pickle=False)
            rotation = a.b.rotations(pred, bank)
            relative = target[:, :, 20:30].swapaxes(-1, -2) @ rotation[:, :, 20:30]
            degrees = np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()).reshape(5, 20, 10, 47)
            errors = {
                'arm_pose_rms_deg': degrees[..., a.b.ARMS],
                'finger_pose_rms_deg': degrees[..., a.b.FINGERS],
                'face_rmse': (pred[:, :, 20:30, 141:] - bank['target'][:, :, 20:30, 141:]) * bank['face_std'],
            }
            cases = {}
            for key, error in errors.items():
                # Pool squared errors on equal support, never average RMS values.
                chain_window_mse = np.mean(np.square(error), axis=(2, 3), dtype=np.float64)
                cases[key] = {
                    'window_rms': np.sqrt(np.mean(chain_window_mse, axis=0)).tolist(),
                    'chain_window_rms': np.sqrt(chain_window_mse).tolist(),
                    'first5_rms': float(np.sqrt(np.mean(chain_window_mse[:, :5]))),
                    'last5_rms': float(np.sqrt(np.mean(chain_window_mse[:, -5:]))),
                    'global_rms': float(np.sqrt(np.mean(chain_window_mse))),
                }
                expected = summary['models'][label][mode]['global'][key]
                assert np.isclose(cases[key]['global_rms'], expected, rtol=1e-10, atol=1e-10)
            results[label][mode] = cases
    description = {
        'scope': 'Post-hoc descriptive timelines after control metrics were observed; no admission, significance, or causal mechanism claim.',
        'extra_training_or_sampling': 0,
        'support': 'Same five known chains, all20 windows, ten committed frames/window. First/last5 are descriptive quarters; full curves and every chain are retained.',
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_file': Path(__file__).relative_to(a.r.ROOT).as_posix(),
        'input_output_hashes': {k: report['evaluation'][k]['outputs'] for k in a.LABELS},
        'models': results,
    }
    a.r.write('drift_description.json', description)
    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor='white')
    names = {'e9': '起点 E9', 'control': 'E14 维持 LR', 'low_lr': 'E14 降低 LR'}
    colors = {'e9': '#87919d', 'control': '#327fb8', 'low_lr': '#be5681'}
    times = (np.arange(20) * 10 + 4.5) / 15
    for ax, key, title in zip(axes, ('arm_pose_rms_deg', 'face_rmse'), ('手臂姿态 RMS（度）', '全脸系数 RMSE')):
        for label in a.LABELS:
            for mode in a.MODES:
                ax.plot(times, results[label][mode][key]['window_rms'],
                        color=colors[label], linestyle='-' if mode == 'rolling' else '--',
                        label=names[label] + (' · 自身历史' if mode == 'rolling' else ' · 真实历史'))
        ax.set_title(title)
        ax.set_xlabel('生成后的时间（秒；不含初始历史）')
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(fontsize=8, ncol=2, frameon=False)
    fig.suptitle('E9 之后降 LR：连续生成误差的时间分布', fontsize=15)
    fig.text(.5, .015, '同五条已知验证链的等支持 RMS · 事后描述 · 全部20窗 · 曲线不能单独证明误差来源', ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .045, 1, .93])
    fig.savefig(out / 'drift_description.png', dpi=160)
    plt.close(fig)
    print(json.dumps({label: {mode: {key: {'first5': value['first5_rms'], 'last5': value['last5_rms']} for key, value in cases.items()} for mode, cases in modes.items()} for label, modes in results.items()}, indent=2))


if __name__ == '__main__':
    main()
