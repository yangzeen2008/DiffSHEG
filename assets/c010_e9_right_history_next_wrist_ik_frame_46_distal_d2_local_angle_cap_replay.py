"""Audit the motion costs of the angle-capped SO(3) witness."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_distal_d2_local_angle_cap as cap
from assets.c010_e9_right_history_next_wrist_ik_frame_46_distal_d2_rotation_bound_replay import replay

OUT, prior, pair, med, lock = cap.OUT, cap.prior, cap.pair, cap.med, cap.lock


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from utils import c010_arm_screen_metrics as metric

    state = prior.joint.read(cap.SOURCE)
    claim = prior.joint.read(OUT/'claim.json')
    pair.require(prior.admission.digest(cap.SOURCE)==claim['source'] and
                 pair.file_hash(prior.CURRENT)==state['current_sha256'] and claim['unit']==state['next_single_unit']
                 and not state['active_run'], 'Current claimed unit')
    candidate = prior.joint.read(OUT/'result.json')
    pair.require(candidate['outcome']=='FEASIBLE_WITNESS', 'Use only the capped witness')
    pair.save(OUT/'replay_claim.json', dict(parent_claim=prior.admission.digest(OUT/'claim.json'),
        witness=prior.admission.digest(OUT/'result.json'),implementation=prior.admission.digest(Path(__file__)),
        controls='Audit the one frozen capped witness with the existing v1021 motion cost replay.',
        limit_seconds=cap.LIMIT,cpu_threads=1,gpu=False,**cap.COUNTS))
    try:
        v1020 = med.bound_json(state['source_state'])
        v1019 = med.bound_json(v1020['source_state'])
        v1018 = med.bound_json(v1019['source_state'])
        v1017 = med.bound_json(v1018['source_state'])
        deps = metric._dependencies()
        torch = deps['torch']
        rng = torch.get_rng_state()
        first, second, stats, skeleton, _, _ = lock.base.load_inputs(med.bound_json(v1017['source_state']),metric,deps)
        output = replay(first, second, stats, skeleton, deps, metric, med.bound_json(v1019['result']),
                        {'best':candidate['candidate']}, med.bound_json(v1020['result']))
        elapsed = time.monotonic()-started
        pair.require(elapsed<=cap.LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded local CPU replay')
        pair.require(output['hand_local_delta_rad']<=cap.CAP+1e-12, 'Local angle cap verified by skeleton replay')
        pair.save(OUT/'replay_result.json',dict(seconds=round(elapsed,3),**output,**cap.COUNTS))
    except Exception as exc:
        pair.save(OUT/'replay_STOP.json',dict(reason=str(exc),retry=False))
        raise


if __name__=='__main__':
    main()
