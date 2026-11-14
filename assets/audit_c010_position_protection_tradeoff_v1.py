"""Read saved scalar inputs directly, validate paired counts with Decimal.

Also checks the approximation K=R in the position triangle identity against
the original R score, without opening labels, arrays, or running a producer.
"""
import hashlib
import json
from collections import Counter
from decimal import Decimal, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_position_protection_tradeoff_CPU_20261102'
PANEL = ROOT / 'logs/c010_position_anchor_contrast_CPU_20261031'
FINITE = ROOT / 'logs/c010_reference_hand_pose_finite_CPU_20261027'
RUN = ROOT / 'logs/c010_frozen_field_quality_repair_single_20261026T222047Z/actual_run'


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def main():
    assert not (OUT / 'failure_v1.json').exists()
    p, result = (read(OUT / n) for n in ('plan_v1.json', 'result_v1.json'))
    for b in p['inputs']:
        raw = Path(b['path']).read_bytes()
        assert len(raw) == b['bytes'] and hashlib.sha256(raw).hexdigest() == b['sha256']
    oscores = read(PANEL / 'scoring_result_v1.json')['cases']
    D = lambda x: Decimal(str(x))
    max_position_K_R_cm = 0.
    max_geometry_energy_approximation_cm2 = 0.
    original_R_bindings, case_world_regressions = [], []
    all_counts, all_side_counts = {}, {}
    with localcontext() as ctx:
        ctx.prec = 50
        for support in ('full', 'seam', 'interior'):
            counts, side_counts, pk, po, ek, eo = Counter(), Counter(), [], [], [], []
            for i, record in enumerate(oscores):
                o = record['metrics']
                km = read(FINITE / f'case_{i:02d}_metrics_v1.json')
                k = km['metrics']
                rp = RUN / f'case_{i:02d}_metrics_v1.json'
                rraw = rp.read_bytes()
                r = json.loads(rraw)['tracks']['reference']
                assert record['identity'] == km['identity']
                assert r['target_sha256'] == k['target_sha256'] == o['target_sha256']
                if support == 'full':
                    original_R_bindings.append(dict(path=str(rp), bytes=len(rraw), sha256=hashlib.sha256(rraw).hexdigest()))
                arm_pose_k, arm_pose_o, arm_position_k, arm_position_o = [], [], [], []
                for arm, hand in (('left_arm', 'LeftHand'), ('right_arm', 'RightHand')):
                    posekey = f'component_mse/gesture_pose/{support}/{arm}'
                    poskey = f'position_RMS_error_cm/{support}/{hand}'
                    a, b = D(k['native173'][posekey]), D(o['native173'][posekey])
                    c, d = D(k['world_hand_errors'][poskey])**2, D(o['world_hand_errors'][poskey])**2
                    side_counts[('O_pose_lower' if b < a else 'K_pose_lower') + '__' + ('O_position_lower' if d < c else 'K_position_lower')] += 1
                    arm_pose_k.append(a); arm_pose_o.append(b)
                    arm_position_k.append(c); arm_position_o.append(d)
                    max_position_K_R_cm = max(max_position_K_R_cm, abs(k['world_hand_errors'][poskey]-r['world_hand_errors'][poskey]))
                    if support == 'full':
                        g = next(g for g in result['geometry'] if g['index'] == i and g['side'] == arm.split('_')[0])
                        assert g['O_error_cm'] == o['world_hand_errors'][poskey]
                        exact_change = d-D(r['world_hand_errors'][poskey])**2
                        max_geometry_energy_approximation_cm2 = max(max_geometry_energy_approximation_cm2,
                            abs(float(exact_change)-g['error_energy_O_minus_R_cm2']))
                a, b = sum(arm_pose_k)/2, sum(arm_pose_o)/2
                c, d = sum(arm_position_k)/2, sum(arm_position_o)/2
                quadrant = ('O_pose_lower' if b < a else 'K_pose_lower') + '__' + ('O_position_lower' if d < c else 'K_position_lower')
                counts[quadrant] += 1
                row = next(row for row in result['cases'] if row['index'] == i and row['support'] == support)
                assert row['quadrant'] == quadrant
                assert abs(float(b-a)-row['pose_O_minus_K_MSE']) < 1e-14
                assert abs(float(d.sqrt()-c.sqrt())-row['position_O_minus_K_cm']) < 1e-12
                pk.append(a); po.append(b); ek.append(c); eo.append(d)
                if support == 'full':
                    actual = [w for w in result['world_differences'] if w['index'] == i]
                    assert len(actual) == 52
                    for w in actual:
                        assert w['K'] == k['world_hand_errors'][w['metric']] and w['O'] == o['world_hand_errors'][w['metric']]
                        assert abs(float(D(w['O'])-D(w['K']))-w['O_minus_K']) < 1e-10
                    case_world_regressions.append(dict(index=i, quadrant=quadrant,
                        O_higher_world_coordinates=sum(w['O'] > w['K'] for w in actual),
                        K_higher_world_coordinates=sum(w['K'] > w['O'] for w in actual)))
            summary = result['summary'][support]
            assert dict(counts) == summary['quadrants'] and dict(side_counts) == summary['arm_case_quadrants']
            for key, value in [('pose_K_RMS', (sum(pk)/16).sqrt()), ('pose_O_RMS', (sum(po)/16).sqrt()),
                               ('position_K_RMS_cm', (sum(ek)/16).sqrt()), ('position_O_RMS_cm', (sum(eo)/16).sqrt())]:
                assert abs(float(value)-summary[key]) < 1e-12
            all_counts[support], all_side_counts[support] = dict(counts), dict(side_counts)
    assert max_position_K_R_cm < 1e-9
    assert max_geometry_energy_approximation_cm2 < 1e-7
    both = [c for c in case_world_regressions if c['quadrant'] == 'O_pose_lower__O_position_lower']
    assert len(both) == 7
    out = dict(status='SAVED_SCORE_PAIRED_TRADEOFF_DECIMAL_READBACK_PASS',
        case_support_checks=48, arm_support_checks=96, world_coordinate_checks=832, pooled_RMS_checks=12,
        quadrants=all_counts, arm_quadrants=all_side_counts,
        maximum_position_K_R_score_difference_cm=max_position_K_R_cm,
        maximum_scalar_energy_identity_K_R_approximation_cm2=max_geometry_energy_approximation_cm2,
        original_R_score_bindings=original_R_bindings, case_world_regressions=case_world_regressions,
        two_endpoint_better_cases=7,
        two_endpoint_better_cases_with_other_world_regressions=sum(c['O_higher_world_coordinates']>0 for c in both),
        new_labels=0, new_arrays=0, metric_producer_calls=0, model_calls=0, updates=0, queued_actions=[])
    with (OUT / 'independent_readback_v1.json').open('x', encoding='utf8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({k:v for k,v in out.items() if k not in ('original_R_score_bindings','case_world_regressions')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
