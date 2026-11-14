"""Replay two bilateral speed lags on common endpoints and leave-one-out subsets."""

import os
from pathlib import Path
import time

from assets import c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity as prior

pair, med, admission = prior.pair, prior.med, prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '0648bce8ffa772440a2f5dcdfff35cb84e85a3f8183f17b758bcce8ae8b8dbb6'
PRIOR_CODE_SHA = '98bfb01e85cb0d9c4c26f1502c54d9ae6a1ac83fd71162a8db929d5bc069d5db'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_coordination_lag_leverage_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_COORDINATION_LAG_LEVERAGE'
LAGS = (-2, -1)
TOL = 1e-12
LIMIT = 45


def correlation(right, left, np):
    row = prior.relation(right, left, 0, True, np)
    pair.require(row['coefficient'] is not None, 'Nonzero centered velocity energies')
    return row


def analyze(speeds, published, np):
    start, stop = prior.WINDOWS['next_window']
    endpoints = np.arange(start + 1, stop)
    shared = endpoints[np.isin(endpoints + LAGS[0], endpoints) & np.isin(endpoints + LAGS[1], endpoints)]
    pair.require(shared.tolist() == list(range(43, 50)), 'Seven common right endpoints')
    left = speeds[0][:, 1]
    pair.require(np.array_equal(left, speeds[1][:, 1]), 'Fixed left wrist envelope')
    changed = endpoints[speeds[0][:, 0] != speeds[1][:, 0]]
    pair.require(np.all(np.isin(changed, np.arange(43, 48))), 'Only frozen right position stencils can affect speed')

    def evaluate(sets):
        rows = {}
        for name, speed in zip(('fourfold', 'v973'), speeds):
            cells = {}
            for lag, support in zip(LAGS, sets):
                i = support - endpoints[0]
                cells[str(lag)] = dict(right_endpoints=support.tolist(), left_endpoints=(support + lag).tolist(),
                                       **correlation(speed[i, 0], left[i + lag], np))
            contrast = cells['-2']['coefficient'] - cells['-1']['coefficient']
            rows[name] = dict(lags=cells, minus2_minus1=contrast)
        b, c = [rows[k]['minus2_minus1'] for k in ('fourfold', 'v973')]
        return dict(**rows, contrast_delta=c-b, original_direction_flip=b < -TOL and c > TOL)

    unequal = evaluate([endpoints[np.isin(endpoints + lag, endpoints)] for lag in LAGS])
    for lag in LAGS:
        for name in ('fourfold', 'v973'):
            expected = published[str(lag)][name]['coefficient']
            pair.require(abs(unequal[name]['lags'][str(lag)]['coefficient'] - expected) <= TOL, 'Published v990 parity')
    matched = evaluate([shared, shared])
    omissions = []
    for frame in shared:
        retained = shared[shared != frame]
        row = evaluate([retained, retained])
        omissions.append(dict(removed_right_endpoint=int(frame), changed_right_speed=bool(frame in changed), **row))
    return dict(case='04000/1234', window=[start, stop], shared_right_endpoints=shared.tolist(),
                changed_right_speed_endpoints=changed.tolist(), unequal_support=unequal,
                shared_support=matched, leave_one_out=omissions,
                leave_one_out_flips=sum(row['original_direction_flip'] for row in omissions),
                hypothesis_supported=matched['original_direction_flip'] and all(row['original_direction_flip'] for row in omissions),
                actual_coordination='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(Path(prior.__file__)) == PRIOR_CODE_SHA,
                 'Frozen v990 and FK reconstruction')
    state = prior.prior.joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE),
        implementation=admission.digest(Path(__file__)), case='04000/1234', window=prior.WINDOWS['next_window'],
        lags=LAGS, support='Shared right endpoints 43 to 49; pair with lagged left endpoints; omit each right endpoint once.',
        hypothesis='The observed negative-to-positive change in r(-2)-r(-1) survives common support and all seven single-endpoint omissions.',
        tolerance=TOL, controls='Same v958 fourfold, v973 and fixed left wrist. Reproduce both v990 unequal-support coefficients.',
        dependence='Consecutive forward differences share position frames. Omissions are sensitivity checks without inference.',
        cpu_threads=1, limit_seconds=LIMIT, training_steps=0, full_model_calls=0, label_reads=0, transfer_bytes=0,
        stop='Stop on binding, parity, denominator, finiteness or wall-time failure; keep claim and STOP.',
        recovery='On technical failure diagnose against the same frozen inputs; no model or label fallback.'))
    try:
        published = med.bound_json(state['result'])['windows']['next_window']['rows']['wrist_speed']
        frozen = med.bound_json(med.bound_json(state['source_state'])['result'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        rng = torch.get_rng_state()
        sources = state['sidecar_artifacts']
        original = np.load(pair.read_bound(sources['base_float32.npy']), allow_pickle=False)
        candidate = np.load(pair.read_bound(sources['reference_float64.npy']), allow_pickle=False)
        stats = []
        for row in med.bound_json(prior.STATS)['stats']:
            path = ROOT / row['path']
            binding = dict(path=row['path'], sha256=row['sha256'], bytes=path.stat().st_size)
            stats.append(np.load(pair.read_bound(binding), allow_pickle=False).reshape(141))
        mean, std = stats[0], np.maximum(stats[1], .01)
        info = pair.admission()
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        control = prior.restore_fourfold(original, (mean, std), skeleton, deps)
        pair.require(pair.array_hash(candidate) == frozen['candidate_array_sha256']
                     and pair.array_hash(control) == frozen['fourfold_array_sha256'], 'Exact frozen predictions')
        hands = [skeleton['joint_nodes'][deps['names'].index(name)] for name in ('RHand', 'LHand')]
        lo, hi = prior.WINDOWS['next_window']
        tracks = [deps['fk']((motion[:, :141] * std + mean).reshape(60, 47, 3), skeleton)[2][lo:hi, hands]
                  for motion in (control, candidate)]
        pair.require(np.array_equal(tracks[0][:, 1], tracks[1][:, 1]) and all(np.isfinite(t).all() for t in tracks),
                     'Finite tracks and exact left control')
        speeds = [np.linalg.norm(np.diff(track, axis=0) / metric.DT, axis=-1) for track in tracks]
        result = analyze(speeds, published, np)
        elapsed = time.monotonic() - start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU-only run')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_COORDINATION_LAG_LEVERAGE',
            **result, seconds=round(elapsed, 3), quality_rows=0, full_model_calls=0,
            label_reads=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
