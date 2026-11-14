"""Saved-score paired K/O tradeoff, without labels, motions, or model calls.

Distinguishes preserving R position from reducing paired GT position error.
No candidate, gate, weight, threshold selection, or new full metric production.
"""
import hashlib
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / 'logs/c010_position_anchor_contrast_CPU_20261031'
FINITE = ROOT / 'logs/c010_reference_hand_pose_finite_CPU_20261027'
OUT = ROOT / 'logs/c010_position_protection_tradeoff_CPU_20261102'


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def binding(p):
    raw = p.read_bytes()
    return dict(path=str(p), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def save(name, value):
    with (OUT / name).open('x', encoding='utf8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


def quadrant(pose_delta, position_delta):
    # O minus K: negative is lower error. Exact zero retained separately.
    if pose_delta == 0 or position_delta == 0:
        return 'one_or_both_exactly_equal'
    return ('O_pose_lower' if pose_delta < 0 else 'K_pose_lower') + '__' + (
        'O_position_lower' if position_delta < 0 else 'K_position_lower')


def main():
    started = time.monotonic()
    assert not OUT.exists(), 'Single diagnostic output; never overwrite/retry in place'
    inputs = [Path(__file__), PANEL / 'scoring_result_v1.json', PANEL / 'result_v1.json',
              PANEL / 'independent_readback_v1.json', PANEL / 'final_handoff_v1.json',
              FINITE / 'generation_result_v1.json', FINITE / 'quality_result_v1.json']
    inputs += [FINITE / f'case_{i:02d}_metrics_v1.json' for i in range(16)]
    bound = [binding(p) for p in inputs]
    OUT.mkdir()
    save('plan_v1.json', dict(
        status='SAVED_SCORE_POSITION_PRESERVATION_VS_PAIRED_ERROR', inputs=bound,
        question='Does O position departure actually increase paired GT position error relative to K?',
        population='All original 16 exposed development cases, 8 sources x 2 seeds; no independent confirmation',
        fixed_comparison='O minus K, full/seam/interior; each arm and equal-arm combined; no choice by result',
        primary='Full combined arm pose MSE and pooled bilateral wrist position RMS error',
        secondary='All 52 saved world coordinates per case; retain exact signs and magnitudes',
        geometry_identity='eO^2-eR^2=d^2+2*inner(R-GT,O-R), using saved scalar distances only',
        geometry_boundary='Fixed-root diagnostic wrist origin, not orientation/contact/physical measurement',
        CPU_wall_seconds=30, output_bytes=4 << 20,
        new_labels=0, new_motions=0, metric_producer_calls=0, model_calls=0, updates=0,
        forbidden=['gate fitting', 'new reference choice', 'threshold search', 'candidate promotion', 'training'],
        queued_actions=[]))
    try:
        old_manifest = read(PANEL / 'final_handoff_v1.json')
        for b in old_manifest['artifacts']:
            assert binding(Path(b['path'])) == b
        score = read(PANEL / 'scoring_result_v1.json')
        panel = read(PANEL / 'result_v1.json')
        audit = read(PANEL / 'independent_readback_v1.json')
        kg = read(FINITE / 'generation_result_v1.json')
        kq = read(FINITE / 'quality_result_v1.json')
        assert binding(FINITE / 'generation_result_v1.json') == kq['generation_binding']
        assert len(score['cases']) == len(panel['cases']) == len(kg['cases']) == 16
        shifts = {(r['index'], r['side']): r for r in audit['wrist_position_shifts']}
        rows, sides, world, geometry = [], [], [], []
        for i, c in enumerate(score['cases']):
            assert time.monotonic() - started < 30
            krecord = read(FINITE / f'case_{i:02d}_metrics_v1.json')
            assert c['index'] == i and c['identity'] == krecord['identity'] == panel['cases'][i]['identity'] == kg['cases'][i]['identity']
            o, k = c['metrics'], krecord['metrics']
            assert o['target_sha256'] == k['target_sha256']
            assert o['conditions_sha256'] == k['conditions_sha256'] and o['noise_sha256'] == k['noise_sha256']
            for support in ('full', 'seam', 'interior'):
                pose = lambda m: math.fsum(m['native173'][f'component_mse/gesture_pose/{support}/{s}_arm'] for s in ('left', 'right')) / 2
                pos = lambda m: math.sqrt(math.fsum(m['world_hand_errors'][f'position_RMS_error_cm/{support}/{h}'] ** 2 for h in ('LeftHand', 'RightHand')) / 2)
                pd, wd = pose(o) - pose(k), pos(o) - pos(k)
                rows.append(dict(index=i, identity=c['identity'], support=support,
                    pose_K_MSE=pose(k), pose_O_MSE=pose(o), pose_O_minus_K_MSE=pd,
                    position_K_RMS_cm=pos(k), position_O_RMS_cm=pos(o), position_O_minus_K_cm=wd,
                    quadrant=quadrant(pd, wd)))
                for s, h in (('left', 'LeftHand'), ('right', 'RightHand')):
                    key = f'component_mse/gesture_pose/{support}/{s}_arm'
                    pk = f'position_RMS_error_cm/{support}/{h}'
                    a, b = o['native173'][key] - k['native173'][key], o['world_hand_errors'][pk] - k['world_hand_errors'][pk]
                    sides.append(dict(index=i, identity=c['identity'], side=s, support=support,
                        pose_O_minus_K_MSE=a, position_O_minus_K_cm=b, quadrant=quadrant(a, b)))
            for key, baseline in k['world_hand_errors'].items():
                candidate = o['world_hand_errors'][key]
                world.append(dict(index=i, metric=key, K=baseline, O=candidate, O_minus_K=candidate-baseline))
            for s, h, code in (('left', 'LeftHand', 'L'), ('right', 'RightHand', 'R')):
                sh = shifts[i, code]
                assert sh['clip'] == c['identity']['clip'] and sh['seed'] == c['identity']['seed']
                er = k['world_hand_errors'][f'position_RMS_error_cm/full/{h}']
                eo = o['world_hand_errors'][f'position_RMS_error_cm/full/{h}']
                d = sh['wrist_position_RMS_to_R_cm']
                # K equals R up to the recorded sub-picometre FK residual.
                # This scalar identity is diagnostic; its cosine depends on GT.
                cross = (eo*eo-er*er-d*d)/2
                cosine = cross/(er*d)
                assert d > 0 and er > 0 and abs(cosine) <= 1 + 1e-10
                geometry.append(dict(index=i, identity=c['identity'], side=s,
                    K_as_R_error_cm=er, O_error_cm=eo, O_to_R_distance_cm=d,
                    displacement_energy_cm2=d*d, inferred_cross_twice_cm2=2*cross,
                    error_energy_O_minus_R_cm2=eo*eo-er*er,
                    inferred_GT_residual_displacement_cosine=cosine,
                    interpretation='Toward GT' if cross < 0 else 'Away from GT',
                    GT_dependent_not_inference_signal=True))
        assert len(world) == 832 and len(rows) == 48 and len(sides) == 96
        count = lambda rr: {q: sum(r['quadrant'] == q for r in rr) for q in sorted({r['quadrant'] for r in rr})}
        summary = {}
        for support in ('full', 'seam', 'interior'):
            rr = [r for r in rows if r['support'] == support]
            summary[support] = dict(cases=16, quadrants=count(rr),
                pose_K_RMS=math.sqrt(math.fsum(r['pose_K_MSE'] for r in rr)/16),
                pose_O_RMS=math.sqrt(math.fsum(r['pose_O_MSE'] for r in rr)/16),
                position_K_RMS_cm=math.sqrt(math.fsum(r['position_K_RMS_cm']**2 for r in rr)/16),
                position_O_RMS_cm=math.sqrt(math.fsum(r['position_O_RMS_cm']**2 for r in rr)/16),
                arm_case_quadrants=count([r for r in sides if r['support'] == support]))
        sources = []
        for clip in dict.fromkeys(c['identity']['clip'] for c in score['cases']):
            rr = [r for r in rows if r['support'] == 'full' and r['identity']['clip'] == clip]
            assert len(rr) == 2
            sources.append(dict(clip=clip, cases=[r['index'] for r in rr], quadrants=count(rr),
                mean_pose_O_minus_K_MSE=math.fsum(r['pose_O_minus_K_MSE'] for r in rr)/2,
                mean_position_energy_O_minus_K_cm2=math.fsum(r['position_O_RMS_cm']**2-r['position_K_RMS_cm']**2 for r in rr)/2))
        assert all(binding(Path(b['path'])) == b for b in bound)
        save('result_v1.json', dict(status='SAVED16_POSITION_PROTECTION_TRADEOFF_COMPLETE_DIAGNOSTIC_ONLY',
            summary=summary, sources=sources, cases=rows, arm_cases=sides, geometry=geometry,
            world_costs=dict(total=832, O_lower=sum(r['O_minus_K']<0 for r in world),
                K_lower=sum(r['O_minus_K']>0 for r in world), equal=sum(r['O_minus_K']==0 for r in world)),
            world_differences=world, new_labels=0, new_motions=0, metric_producer_calls=0,
            model_calls=0, updates=0, old_scores_changed=False, no_new_rule=True,
            elapsed_seconds=time.monotonic()-started, queued_actions=[]))
        assert sum(p.stat().st_size for p in OUT.iterdir()) < 4 << 20
        print(json.dumps(dict(summary=summary, sources=sources), ensure_ascii=False))
    except Exception as exc:
        save('failure_v1.json', dict(status='STOP', error=repr(exc), queued_actions=[]))
        raise


if __name__ == '__main__':
    main()
