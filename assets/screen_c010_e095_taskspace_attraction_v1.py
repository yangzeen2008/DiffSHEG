"""Screen a proposed task-space distance using saved fixed geometries only.

This is attraction-distance screening, NOT an iid pair Energy Score or loss
implementation. No model, labels, metric producer or parameter operations.
"""
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'logs/c010_e095_local_regressions_CPU_20261102'
OUT = ROOT / 'logs/c010_e095_taskspace_attraction_CPU_20261102'


def read(p):
    return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p = Path(p)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(path=str(p), bytes=p.stat().st_size, sha256=h)


def write(name, value):
    with (OUT / name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    assert not OUT.exists(), 'Exclusive fixed screen, no overwrite/retry sweep'
    OUT.mkdir()
    began = time.monotonic()
    inputs = [Path(__file__), SOURCE / 'world_positions_and_bones_v1.npz', SOURCE / 'local_cells_v1.json',
              SOURCE / 'world_bone_gram_v1.json', SOURCE / 'independent_readback_v1.json', SOURCE / 'final_handoff_v1.json',
              ROOT / 'paper-workbench/records/2026-10-25-c010-conditional-distributional-objective.md',
              ROOT / 'paper-workbench/records/2026-10-25-c010-conditional-endpoint-pair.md',
              ROOT / 'paper-workbench/records/2026-10-27-c010-CE64-fixed-quality-recovered.md',
              ROOT / 'paper-workbench/records/2026-10-27-c010-reference-hand-pose-geometry.md',
              ROOT / 'paper-workbench/records/2026-10-26-c010-three-direction-guard-route-review.md']
    write('plan_v1.json', dict(status='FROZEN_BEFORE_NEW_TASKSPACE_DISTANCE_READOUT', inputs=[binding(p) for p in inputs],
        question='Does raw or temporally centered ordered hand-position distance detect the already exposed world-amplitude regressions?',
        scope='All28 fixed comparison cells: both candidates, both hands, six native10-frame blocks and full60; no new selection',
        proposed_route='Full physical-state plus ordered task-space embedding in a future same-condition distribution objective; original small arm-only ES is already executed and STOP',
        fixed_distances=['mean_t ||p_t-y_t||^2', '||(mean p)-(mean y)||^2',
                         'mean_t ||(p_t-mean p)-(y_t-mean y)||^2'],
        interpretation='Squared distances are component readouts of Euclidean attraction; sqrt preserves ordering per component. Do not sum blocks, fit weights, infer full ES score without iid repulsion, or call this quality.',
        primary=dict(model='low_lr', hand='RightHand', start=40, stop=50, reason='Previously exposed mismatch, fixed before screen'),
        rejection_rule='A decreased component distance alongside increased old world-amplitude cost is a counterexample to using distance decrease as sufficient local protection, not proof ES or all geometric objectives fail',
        constraints=dict(new_model_calls=0, new_sampling=0, label_payload_reads=0, parameter_updates=0,
                         new_metric_producer_calls=0, new_motion_generated=0, AD=0),
        CPU_seconds_cap=30, output_bytes_cap=2 << 20, queued_actions=[]))
    import numpy as np
    assert read(SOURCE / 'independent_readback_v1.json')['status'] == 'PASS'
    cells = read(SOURCE / 'local_cells_v1.json')['records']
    gram = read(SOURCE / 'world_bone_gram_v1.json')['records']
    positions = np.load(SOURCE / 'world_positions_and_bones_v1.npz', allow_pickle=False)
    rows = []
    for c in cells:
        node = next(r['nodes'][-1] for r in gram if r['hand'] == c['hand'])
        a, b = c['start'], c['stop']
        def distances(model):
            p = positions[model][a:b, node] * 100
            y = positions['gt'][a:b, node] * 100
            e = p - y
            centered = e - e.mean(axis=0)
            mean = float(np.dot(e.mean(axis=0), e.mean(axis=0)))
            total = float(np.mean(np.sum(e * e, axis=-1)))
            shape = float(np.mean(np.sum(centered * centered, axis=-1)))
            assert abs(total - mean - shape) < 1e-9
            return dict(raw_position_MSE_cm2=total, mean_residual_squared_cm2=mean,
                        centered_trajectory_MSE_cm2=shape)
        baseline, candidate = distances('e9'), distances(c['model'])
        delta = {k: candidate[k] - baseline[k] for k in baseline}
        rows.append(dict(model=c['model'], hand=c['hand'], start=a, stop=b,
            baseline=baseline, candidate=candidate, delta=delta,
            old_world_amplitude_error_increased=c['world_error_increased'],
            old_angular_amplitude_error_increased=c['angular_error_increased'],
            local_jerk_decreased=c['local_jerk_decreased'],
            old_world_amplitude_error_cm=dict(baseline=c['world_error_baseline'], candidate=c['world_error_candidate']),
            raw_attraction_decreased=delta['raw_position_MSE_cm2'] < 0,
            centered_attraction_decreased=delta['centered_trajectory_MSE_cm2'] < 0))
    summary = {}
    for model in ('control', 'low_lr'):
        r = [x for x in rows if x['model'] == model and x['stop'] - x['start'] == 10]
        bad = [x for x in r if x['old_world_amplitude_error_increased']]
        summary[model] = dict(native_cells=len(r), world_amplitude_regressions=len(bad),
            regressions_with_raw_distance_decrease=sum(x['raw_attraction_decreased'] for x in bad),
            regressions_with_centered_distance_decrease=sum(x['centered_attraction_decreased'] for x in bad),
            regressions_with_both_distance_decreases=sum(x['raw_attraction_decreased'] and x['centered_attraction_decreased'] for x in bad))
    primary = next(x for x in rows if x['model'] == 'low_lr' and x['hand'] == 'RightHand' and x['start'] == 40 and x['stop'] == 50)
    write('all28_taskspace_distance_cells_v1.json', dict(records=rows))
    result = dict(status='COMPLETE_FIXED_TASKSPACE_ATTRACTION_SCREEN_NOT_ES_OR_QUALITY',
        summary=summary, primary=primary,
        component_distance_decrease_is_sufficient_amplitude_protection=False if any(
            v['regressions_with_raw_distance_decrease'] or v['regressions_with_centered_distance_decrease'] for v in summary.values()) else None,
        full_distributional_objective_evaluated=False, repulsion_evaluated=False, block_weights_selected=False,
        prior_nonarm_26_scope_constraint_unchanged=True,
        actual=dict(new_model_calls=0, new_sampling=0, label_payload_reads=0, parameter_updates=0,
                    new_metric_producer_calls=0, new_motion_generated=0, AD=0),
        seconds=time.monotonic() - began, old_quality_STOP=True, queued_actions=[])
    write('screen_result_v1.json', result)
    assert result['seconds'] < 30 and sum(p.stat().st_size for p in OUT.iterdir()) < 2 << 20
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
