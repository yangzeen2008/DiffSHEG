"""Measure wrist D3 sensitivity to all stencils referencing one edited frame."""

import json
import math
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_wrist_d3_contiguous_support_sensitivity as adjacent

ROOT = adjacent.ROOT
SOURCE = adjacent.OUT / 'final_state.json'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_wrist_d3_edited_frame_support_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_WRIST_D3_EDITED_FRAME_SUPPORT'
EDITED_FRAMES = tuple(range(43, 47))
SUPPORTS = {t: tuple(range(t, t + 4)) for t in EDITED_FRAMES}
LIMIT_SECONDS = 15
COUNTS = dict(training_steps=0, full_model_calls=0, label_reads=0, quality_rows=0, transfer_bytes=0, trajectory_reads=0)


def read_bound(receipt):
    path = ROOT / receipt['path']
    if adjacent.binding(path) != receipt:
        raise ValueError(f'Published binding changed: {receipt["path"]}')
    return json.loads(path.read_bytes())


def evaluate(summary):
    count = summary['remaining_count'] + 1
    if count != 48 or summary['affected_count'] != 7:
        raise ValueError('Unexpected original interior support')
    rows = {row['endpoint']: row for row in summary['leave_one_out']}
    if len(summary['leave_one_out']) != 7 or sorted(rows) != list(range(43, 50)):
        raise ValueError('Unexpected affected endpoints')
    full_delta = summary['total_energy_delta']
    full = adjacent.energy_totals(summary['full_interior_rms_delta'], full_delta, count)
    removed = {}
    for endpoint, row in rows.items():
        remaining = adjacent.energy_totals(row['remaining_rms_delta'], row['remaining_energy_delta'], count - 1)
        old, new = (total - retained for total, retained in zip(full, remaining))
        if min(old, new) < -adjacent.TOLERANCE or not math.isclose(
                new - old, row['energy_delta'], abs_tol=adjacent.TOLERANCE, rel_tol=0):
            raise ValueError(f'Endpoint energy recovery does not close at {endpoint}')
        removed[endpoint] = (old, new)
    if not math.isclose(math.fsum(row['energy_delta'] for row in rows.values()), full_delta,
                        abs_tol=adjacent.TOLERANCE, rel_tol=0):
        raise ValueError('Affected endpoint differences do not close')

    results = []
    for frame, endpoints in SUPPORTS.items():
        kept_count = count - len(endpoints)
        old, new = (math.fsum([total, *(-removed[t][i] for t in endpoints)]) for i, total in enumerate(full))
        delta = math.fsum([full_delta, *(-rows[t]['energy_delta'] for t in endpoints)])
        if min(old, new) <= 0 or not math.isclose(new - old, delta, abs_tol=adjacent.TOLERANCE, rel_tol=0):
            raise ValueError(f'Four-endpoint omission does not close for edited frame {frame}')
        old_rms, new_rms = math.sqrt(old / kept_count), math.sqrt(new / kept_count)
        rms_delta = delta / kept_count / (old_rms + new_rms)
        results.append(dict(edited_frame=frame, endpoints=endpoints, remaining_count=kept_count,
                            remaining_energy_delta=delta, v973_remaining_rms=old_rms,
                            v1007_remaining_rms=new_rms, remaining_rms_delta=rms_delta,
                            reverses=rms_delta > adjacent.TOLERANCE,
                            tie=abs(rms_delta) <= adjacent.TOLERANCE))
    return results


def main():
    start = time.monotonic()
    state = json.loads(SOURCE.read_bytes())
    if state['next_single_unit'] != UNIT or state['active_run'] or adjacent.binding(adjacent.CURRENT)['sha256'] != state['current_sha256']:
        raise ValueError('Current work unit or active-run state changed')
    prior_claim = read_bound(state['claim'])
    OUT.mkdir()
    adjacent.write(OUT / 'claim.json', dict(
        unit=UNIT, source=adjacent.binding(SOURCE), endpoint_source=prior_claim['source_result'],
        implementation=adjacent.binding(Path(__file__)), edited_frames=EDITED_FRAMES,
        matched_omissions=SUPPORTS, coordinates=['world', 'relative', 'rotating'],
        full_count=48, remaining_count=44, reversal_threshold=adjacent.TOLERANCE,
        hypothesis='At least one edited-frame stencil omission reverses the rotating-coordinate wrist D3 ordering.',
        intervention='Omit matching metric stencils in both frozen predictions; no edit is undone.',
        resources=dict(cpu_threads=1, gpu=False, limit_seconds=LIMIT_SECONDS),
        stop='Stop on binding, support, finite-energy, closure or time failure. Preserve claim and STOP.',
        recovery='Use the existing result or STOP receipt; do not duplicate this run.', **COUNTS))
    try:
        prior = read_bound(state['result'])
        original = read_bound(prior_claim['source_result'])
        coordinates = original['coordinate_results']
        if set(coordinates) != {'world', 'relative', 'rotating'} or prior['prediction_hashes'] != original['prediction_hashes']:
            raise ValueError('Coordinate set or fixed prediction hashes changed')
        results = {key: evaluate(value) for key, value in coordinates.items()}
        reversals = [dict(coordinates=key, **row) for key, rows in results.items() for row in rows if row['reverses']]
        elapsed = time.monotonic() - start
        if elapsed > LIMIT_SECONDS:
            raise TimeoutError('Receipt analysis exceeded its time limit')
        adjacent.write(OUT / 'result.json', dict(
            status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_WRIST_D3_EDITED_FRAME_SUPPORT',
            case=original['case'], prediction_hashes=original['prediction_hashes'], coordinate_results=results,
            reversals=reversals, hypothesis_supported=any(row['reverses'] for row in results['rotating']),
            actual_coordination='UNKNOWN', actual_wrist_target_error='UNKNOWN', seconds=round(elapsed, 6), **COUNTS))
    except Exception as exc:
        adjacent.write(OUT / 'STOP.json', dict(reason=str(exc), retry=False))
        raise


if __name__ == '__main__':
    main()
