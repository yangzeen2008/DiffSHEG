"""Describe saved endpoint8 changes only; no new motion, gradients or training.

Keep the prior strict STOP. Signed amplitudes reuse the ordered/self-inclusive
SO3 pair convention. Common right-increment energy is an output descriptor,
not a causal attribution to an objective term or proof of smoothing.
"""
from pathlib import Path
import ast
import hashlib
import json
import math
import os
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'logs/c010_arm_eight_update_screen_20261025/actual_run'
DATA = ROOT / 'logs/c010_arm_opened_bank_adapter_20261024/export_v3/scoring'
OUT = ROOT / 'logs/c010_arm_screen_tradeoff_20261025'
COMPONENTS = ('gesture_pose', 'gesture_velocity', 'gesture_acceleration', 'gesture_jerk')


def read(path):
    return json.loads(Path(path).read_text('utf8'))


def binding(path):
    path = Path(path)
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def checked(b):
    actual = binding(b['path'])
    if actual != b:
        raise ValueError('Changed analysis input: ' + b['path'])
    return Path(b['path'])


def save(name, value):
    with (OUT / name).open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    started = time.monotonic()
    if OUT.exists():
        raise ValueError('Exclusive descriptive analysis output required')
    OUT.mkdir()
    manifest = read(SOURCE / 'capture_manifest_v1.json')
    labels = read(DATA / 'manifest_v1.json')
    gate = read(SOURCE / 'gate_result_inclusive_timing_v2.json')
    if gate['gate_decision'] != 'REGRESSION_STOP' or len(manifest['cases']) != 16:
        raise ValueError('One complete stopped screen required')
    inputs = [binding(Path(__file__)), binding(SOURCE / 'capture_manifest_v1.json'),
              binding(SOURCE / 'paired_metrics_v1.json'), binding(DATA / 'manifest_v1.json'),
              binding(ROOT / 'datasets/beat_bvh_layout.py'),
              binding(SOURCE / 'gate_result_inclusive_timing_v2.json')]
    for step in (0, 4, 8):
        inputs.append(binding(SOURCE / f'monitor_{step}_v1.json'))
    for case in manifest['cases']:
        inputs.append(case['arrays_binding'])
        row, = [r for r in labels['cases'] if r['identity'] == case['identity']]
        inputs.append(dict(path=str(DATA / row['path']), bytes=row['bytes'], sha256=row['sha256']))
    plan = dict(status='FROZEN_SAVED_OUTPUT_DESCRIPTIVE_PLAN', input_bindings=inputs,
        scope='The completed endpoint8 screen only; all16 cases and both arms, no case/threshold/recipe search',
        diagnostics=['Scalar training loss value shares at fixed0/4/8; never gradient shares',
                     'Signed SO3 pairwise amplitude at full60 and six fixed10-frame blocks',
                     'Geodesic endpoint displacement, first/later and common local right-increment energy share'],
        pair_convention='All ordered frame pairs, including self; mean over pairs and four arm joints, then sqrt',
        common_component='For delta[t,j]=Log(Rbaseline[t,j]^T Rcandidate[t,j]), mean over t for each j; energy fraction of that algebraic constant component',
        checks='New signed amplitude reproduces the already recorded absolute error; not a rescore of other profiles',
        tolerance=dict(rtol=1e-8, atol=1e-8), prior_gate_decision=gate['gate_decision'],
        new_model_calls=0, new_optimizer_updates=0, new_generated_motion=0,
        no_counterfactual_motion=True, no_gradient_export=True, no_new_quality_gate=True,
        no_automatic_training_extension=True, budget_seconds=180)
    save('descriptive_plan_v1.json', plan)
    import numpy as np
    from scipy.spatial.transform import Rotation
    tree = ast.parse((ROOT / 'datasets/beat_bvh_layout.py').read_text('utf8'))
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == 'CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets))
    names = ast.literal_eval(node.value)
    groups = {side + '_arm': [names.index(prefix + suffix) for suffix in ('Shoulder', 'Arm', 'Arm1', 'Hand')]
              for side, prefix in (('left', 'L'), ('right', 'R'))}
    prior = {(r['clip'], r['seed']): r for r in read(SOURCE / 'paired_metrics_v1.json')['cases']}
    for b in inputs:
        checked(b)
    amplitudes, displacements, deviations = [], [], []

    def rotations(motion, stats):
        aa = (motion[:, :141] * np.maximum(stats['aa_std'], .01) + stats['aa_mean']).reshape(60, 47, 3)
        return Rotation.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(60, 47, 3, 3)

    def amplitude(matrix):
        relative = np.swapaxes(matrix[:, None], -1, -2) @ matrix[None, :]
        logs = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()
        return float(np.sqrt(np.square(logs).sum(-1).mean()))

    for case in manifest['cases']:
        if time.monotonic() - started > 180:
            raise TimeoutError('Bounded CPU descriptive analysis expired')
        ident = case['identity']
        row, = [r for r in labels['cases'] if r['identity'] == ident]
        label = read(DATA / row['path'])
        stats = {k: np.asarray(v, dtype=np.float64) for k, v in label['statistics'].items()}
        with np.load(case['arrays_binding']['path'], allow_pickle=False) as z:
            baseline = rotations(z['reference_committed'][0].astype(np.float64), stats)
            candidate = rotations(z['candidate_committed'][0].astype(np.float64), stats)
        truth = rotations(np.asarray(label['target'], dtype=np.float64), stats)
        old = prior[ident['clip'], ident['seed']]
        for arm, ids in groups.items():
            b, c, g = (r[:, ids] for r in (baseline, candidate, truth))
            for start, stop in [(0, 60)] + [(i, i + 10) for i in range(0, 60, 10)]:
                ba, ca, ga = [amplitude(m[start:stop]) for m in (b, c, g)]
                scope = 'full' if stop - start == 60 else 'block'
                key = f'amplitude_absolute_error/{scope}/{start}:{stop}/gesture_pairwise_rms_radians/{arm}'
                for name, actual in (('baseline', abs(ba - ga)), ('candidate', abs(ca - ga))):
                    expected = old[name]['native173'][key]
                    deviations.append(abs(actual - expected))
                    if not np.isclose(actual, expected, rtol=1e-8, atol=1e-8):
                        raise ValueError('Signed amplitude disagrees with original error: ' + key)
                amplitudes.append(dict(**ident, arm=arm, scope=scope, start=start, stop=stop,
                    baseline_radians=ba, candidate_radians=ca, target_radians=ga,
                    baseline_signed_GT_difference=ba-ga, candidate_signed_GT_difference=ca-ga,
                    change_radians=ca-ba, baseline_over_GT=ba/ga if ga else None,
                    candidate_over_GT=ca/ga if ga else None,
                    baseline_under_GT=ba < ga, amplitude_decreased=ca < ba,
                    absolute_GT_error_increased=abs(ca-ga) > abs(ba-ga)))
            delta = Rotation.from_matrix((np.swapaxes(b, -1, -2) @ c).reshape(-1, 3, 3)).as_rotvec().reshape(60, 4, 3)
            energy = float(np.square(delta).sum(-1).mean())
            mean_delta = delta.mean(axis=0)
            common_energy = float(np.square(mean_delta).sum(-1).mean())
            displacements.append(dict(**ident, arm=arm,
                RMS_radians=math.sqrt(energy), maximum_radians=float(np.linalg.norm(delta, axis=-1).max()),
                first30_RMS_radians=float(np.sqrt(np.square(delta[:30]).sum(-1).mean())),
                later30_RMS_radians=float(np.sqrt(np.square(delta[30:]).sum(-1).mean())),
                right_increment_mean_energy=common_energy, right_increment_total_energy=energy,
                common_right_increment_energy_fraction=common_energy/energy if energy else None))
    train = {}
    for step in (0, 4, 8):
        rows = read(SOURCE / f'monitor_{step}_v1.json')['cases']
        means = {k: math.fsum(r['components'][k] for r in rows)/4 for k in COMPONENTS}
        total = math.fsum(means.values())
        train[str(step)] = dict(component_means=means, scalar_value_shares={k: v/total for k, v in means.items()})
    decrease = {k: .125 * (train['0']['component_means'][k]-train['8']['component_means'][k]) for k in COMPONENTS}
    full = [r for r in amplitudes if r['scope'] == 'full']
    summary = {}
    for arm in groups:
        a = [r for r in full if r['arm'] == arm]
        d = [r for r in displacements if r['arm'] == arm]
        summary[arm] = dict(cases=len(a), baseline_under_GT_cases=sum(r['baseline_under_GT'] for r in a),
            amplitude_decreased_cases=sum(r['amplitude_decreased'] for r in a),
            under_GT_and_decreased_cases=sum(r['baseline_under_GT'] and r['amplitude_decreased'] for r in a),
            signed_crossings=sum((r['baseline_signed_GT_difference'] < 0) != (r['candidate_signed_GT_difference'] < 0) for r in a),
            mean_amplitude_baseline=math.fsum(r['baseline_radians'] for r in a)/16,
            mean_amplitude_candidate=math.fsum(r['candidate_radians'] for r in a)/16,
            mean_amplitude_target=math.fsum(r['target_radians'] for r in a)/16,
            endpoint_displacement_RMS_degrees=180/math.pi*math.sqrt(math.fsum(r['RMS_radians']**2 for r in d)/16),
            endpoint_displacement_max_degrees=180/math.pi*max(r['maximum_radians'] for r in d),
            common_right_increment_energy_fraction=math.fsum(r['right_increment_mean_energy'] for r in d)/math.fsum(r['right_increment_total_energy'] for r in d))
    result = dict(status='SAVED_OUTPUT_DESCRIPTIVE_ANALYSIS_COMPLETE', summary=summary,
        amplitude_rows=amplitudes, displacement_rows=displacements, training_scalar_values=train,
        training_scalar_loss_decrease_contributions=decrease,
        jerk_share_of_scalar_loss_decrease=decrease['gesture_jerk']/math.fsum(decrease.values()),
        maximum_signed_amplitude_absolute_error_readback_difference=max(deviations),
        new_model_calls=0, new_optimizer_updates=0, new_generated_motion=0,
        prior_quality_gate_unchanged='REGRESSION_STOP', independent_confirmation=False,
        causal_objective_attribution=False, gradient_share_measured=False,
        no_new_training_recipe_selected=True, wall_seconds=time.monotonic()-started)
    if 'torch' in sys.modules or any(n.split('.')[0] in ('models', 'trainers') for n in sys.modules):
        raise ValueError('Pure NumPy/SciPy descriptive boundary violated')
    for b in inputs:
        checked(b)
    save('descriptive_result_v1.json', result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('amplitude_rows','displacement_rows','training_scalar_values')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
