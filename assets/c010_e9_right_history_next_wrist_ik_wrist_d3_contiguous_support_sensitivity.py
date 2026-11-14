"""Check adjacent wrist D3 stencil omissions from the published endpoint receipts."""

import hashlib
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_wrist_d3_endpoint_robustness_LOCAL_20261113_v1/final_state.json'
CURRENT = ROOT / 'paper-workbench/C010_CURRENT.md'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_wrist_d3_contiguous_support_sensitivity_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_WRIST_D3_CONTIGUOUS_SUPPORT_SENSITIVITY'
LIMIT_SECONDS = 15
PAIRS = tuple(zip(range(43, 49), range(44, 50)))
TOLERANCE = 1e-8


def binding(path):
    data = path.read_bytes()
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def write(path, payload):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')


def energy_totals(delta_rms, delta_energy, count):
    """Invert the RMS difference and squared-energy difference on the same support."""
    if not math.isfinite(delta_rms) or abs(delta_rms) <= TOLERANCE:
        raise ValueError('Original RMS difference cannot identify both totals')
    rms_sum = delta_energy / count / delta_rms
    old_rms = (rms_sum - delta_rms) / 2
    new_rms = (rms_sum + delta_rms) / 2
    if not (math.isfinite(old_rms) and math.isfinite(new_rms) and min(old_rms, new_rms) > 0):
        raise ValueError('Invalid recovered RMS')
    old_energy = count * old_rms ** 2
    new_energy = count * new_rms ** 2
    if not math.isclose(new_energy - old_energy, delta_energy, abs_tol=TOLERANCE, rel_tol=0):
        raise ValueError('Squared-energy recovery does not close')
    return old_energy, new_energy


def evaluate(summary):
    support_count = summary['remaining_count'] + 1
    if support_count != 48 or summary['affected_count'] != 7:
        raise ValueError('Frozen support mismatch')
    total_delta = summary['total_energy_delta']
    full = energy_totals(summary['full_interior_rms_delta'], total_delta, support_count)
    removed = {}
    for row in summary['leave_one_out']:
        remain = energy_totals(row['remaining_rms_delta'], row['remaining_energy_delta'], support_count - 1)
        old, new = (total - remainder for total, remainder in zip(full, remain))
        if min(old, new) < -TOLERANCE or not math.isclose(new - old, row['energy_delta'], abs_tol=TOLERANCE, rel_tol=0):
            raise ValueError('Recovered single-endpoint energy does not close')
        removed[row['endpoint']] = (old, new, row['energy_delta'])
    if sorted(removed) != list(range(43, 50)) or not math.isclose(
            sum(row[2] for row in removed.values()), total_delta, abs_tol=TOLERANCE, rel_tol=0):
        raise ValueError('Affected endpoint energies do not close')
    rows = []
    for first, second in PAIRS:
        a, b = removed[first], removed[second]
        old_energy = full[0] - a[0] - b[0]
        new_energy = full[1] - a[1] - b[1]
        delta_energy = total_delta - a[2] - b[2]
        if min(old_energy, new_energy) <= 0 or not math.isclose(
                new_energy - old_energy, delta_energy, abs_tol=TOLERANCE, rel_tol=0):
            raise ValueError('Adjacent omission energies do not close')
        count = support_count - 2
        delta_rms = delta_energy / count / (math.sqrt(old_energy / count) + math.sqrt(new_energy / count))
        rows.append(dict(endpoints=[first, second], remaining_count=count,
                         remaining_energy_delta=delta_energy, remaining_rms_delta=delta_rms,
                         reverses=delta_rms > TOLERANCE, tie=abs(delta_rms) <= TOLERANCE))
    return rows


def main():
    started = time.monotonic()
    state = json.loads(SOURCE.read_bytes())
    if state['next_single_unit'] != UNIT or state['active_run'] or binding(CURRENT)['sha256'] != state['current_sha256']:
        raise ValueError('Current work unit or active-run state has changed')
    result_path = ROOT / state['result']['path']
    if binding(result_path) != state['result']:
        raise ValueError('Endpoint receipt binding has changed')
    counts = dict(training_steps=0, full_model_calls=0, label_reads=0, quality_rows=0, transfer_bytes=0)
    OUT.mkdir()
    write(OUT / 'claim.json', dict(
        source=binding(SOURCE), source_result=state['result'], implementation=binding(Path(__file__)),
        unit=UNIT, pairs=PAIRS, coordinates=['world', 'relative', 'rotating'], remaining_count=46,
        hypothesis='At least one matched adjacent omission reverses the wrist D3 RMS ordering.',
        input='v1014 published fixed-prediction endpoint receipt; no trajectory reads',
        stop='Exit on binding, nonfinite, support, closure, or time failure. Preserve claim and STOP.',
        recovery='Retain result or STOP at this path and resume only from the existing receipt.',
        resources=dict(cpu_threads=1, gpu=False, limit_seconds=LIMIT_SECONDS), **counts))
    try:
        source_result = json.loads(result_path.read_bytes())
        summaries = source_result['coordinate_results']
        if set(summaries) != {'world', 'relative', 'rotating'} or not source_result['hypothesis_supported']:
            raise ValueError('Unexpected v1014 coordinates or hypothesis status')
        coordinate_rows = {key: evaluate(value) for key, value in summaries.items()}
        reversals = [dict(coordinates=key, **row) for key, rows in coordinate_rows.items() for row in rows if row['reverses']]
        elapsed = time.monotonic() - started
        if elapsed > LIMIT_SECONDS:
            raise TimeoutError('Receipt analysis exceeded its time limit')
        write(OUT / 'result.json', dict(
            case=source_result['case'], status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_WRIST_D3_CONTIGUOUS_SUPPORT_SENSITIVITY',
            coordinate_results=coordinate_rows, reversals=reversals, hypothesis_supported=bool(reversals),
            prediction_hashes=source_result['prediction_hashes'], actual_coordination='UNKNOWN',
            actual_wrist_target_error='UNKNOWN', seconds=round(elapsed, 6), trajectory_reads=0, **counts))
    except Exception as exc:
        write(OUT / 'STOP.json', dict(reason=str(exc), retry=False))
        raise


if __name__ == '__main__':
    main()
