"""Prepare a new bounded protocol; CPU arrays/JSON/hash checks only, no model entry."""
from pathlib import Path
import argparse
import copy
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import c010_known_expression_pair_protocol_v1 as p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    folder = (ROOT / args.out).resolve()
    p.require(folder.is_relative_to((ROOT / 'logs').resolve()), 'Output must be a new logs namespace')
    folder.mkdir(exist_ok=False)
    started = time.monotonic()
    checks = []
    def passed(name):
        checks.append(name)
    def rejects(name, operation):
        try:
            operation()
        except ValueError:
            passed(name)
        else:
            raise AssertionError('Expected rejection: ' + name)
    def save(name, value):
        with (folder / name).open('x', encoding='utf8', newline='\n') as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write('\n')
    try:
        plan = p.build_protocol()
        passed('480 original source bindings and exact checkpoint/config/bank/capture bindings')
        import numpy as np
        captures = []
        for evaluation in plan['baseline_captures']:
            with np.load(ROOT / evaluation['binding']['path'], allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            p.capture_contract(arrays)
            p.pair_capture_contract(arrays, arrays)
            captures.append(arrays)
            passed('archived ownership and identity-control seed ' + str(evaluation['seed']))
        with np.load(ROOT / plan['banks']['monitor_generation']['path'], allow_pickle=False) as archive:
            p.require(set(archive.files) == set(plan['generation_bank_allowlist']), 'Only original audio/style/stats bank')
            expected_shapes = dict(aud_feat=(8,4,34,128), pretrain_aud_feat=(8,4,34,1024), id=(8,4,1), indices=(8,4), aa_mean=(141,), aa_std=(141,), face_mean=(51,), face_std=(51,))
            for key, shape in expected_shapes.items():
                p.require(archive[key].shape == shape and np.isfinite(archive[key]).all(), 'Generation shape/finite ' + key)
            p.require(archive['indices'].tolist() == [r['window_indices'] for r in plan['sources']], 'Exact source order')
        passed('generation bank contains no motion/GT and exact original batch/source layout')
        pairs = [(p.read(b['path']), p.read(b['path'])) for b in plan['baseline_scores']]
        control = p.compare_scores(pairs)
        p.require(control['status'] == 'NO_JOINT_IMPROVEMENT_STOP' and control['native173_regressions'] == control['activity_regressions'] == 0, 'Self-pair cannot become improvement')
        passed('16 cached-score identity controls reuse 173 metrics without rescore or positive result')
        rejects('missing source rejected', lambda: p.compare_scores(pairs[:-1]))
        rejects('duplicate source rejected', lambda: p.compare_scores(pairs[:-1] + [pairs[0]]))
        altered = copy.deepcopy(pairs)
        altered[0][1]['seed'] += 1
        rejects('different seed rejected', lambda: p.compare_scores(altered))
        altered = copy.deepcopy(pairs)
        altered[0][1]['native173'].pop(next(iter(altered[0][1]['native173'])))
        rejects('incomplete metrics rejected', lambda: p.compare_scores(altered))
        altered = copy.deepcopy(pairs)
        altered[0][1]['face_RMSE_coefficients'] += 0.01
        rejects('face drift rejected', lambda: p.compare_scores(altered))
        altered = copy.deepcopy(pairs)
        altered[0][1]['activity_log_distance']['left_arm'] += 0.01
        p.require(p.compare_scores(altered)['status'] == 'REGRESSION_STOP', 'Arm cost cannot be hidden')
        passed('synthetic arm activity regression stops')
        altered = copy.deepcopy(pairs)
        altered[0][1]['activity_log_distance']['left_fingers'] = None
        p.require(p.compare_scores(altered)['status'] == 'UNRESOLVED_ACTIVITY_NO_POSITIVE_DECISION', 'Unresolved activity')
        passed('synthetic unresolved activity cannot pass')
        broken = {k: v.copy() for k,v in captures[0].items()}
        broken['prefix_2'][0,0,0] += 1
        rejects('borrowed/wrong history rejected', lambda: p.capture_contract(broken))
        broken = {k: v.copy() for k,v in captures[0].items()}
        broken['window_3'][0,33,141] += 1
        rejects('face drift in discarded lookahead rejected', lambda: p.pair_capture_contract(captures[0], broken))
        broken = {k: v.copy() for k,v in captures[0].items()}
        broken['window_0'][0,33,0] += 1
        rejects('cold-window drift in discarded lookahead rejected', lambda: p.pair_capture_contract(captures[0], broken))
        p.require(sum(row['field_calls'] for row in plan['schedule']) == 3200 and len(plan['schedule']) == 4, 'Exact 3200 fields')
        p.require([r['route'] for r in plan['schedule']] == ['enabled','enabled','suppress_known','suppress_known'], 'Replay gate before intervention')
        passed('four full own-history rollouts and exact baseline-first schedule')
        p.require(not any(name.split('.')[0] in ('torch','models','trainers') for name in sys.modules), 'No Torch/model/trainer import')
        passed('no Torch import, checkpoint deserialization, model or optimizer execution')
        # Rehash after reads; no write access to old artifacts was used.
        for b in plan['source_bindings'] + plan['baseline_scores'] + [plan['checkpoint']] + [r['binding'] for r in plan['baseline_captures']]:
            p.check(b)
        passed('all selected artifacts unchanged after CPU preparation')
        save('paired_inference_protocol_v1.json', plan)
        save('CPU_preparation_result_v1.json', dict(status='PASS_PREPARATION_ONLY', checks=checks, check_count=len(checks),
             seconds=time.monotonic()-started, original_sources_verified=480, cached_score_controls=16,
             new_quality_scores=0, model_instantiations=0, model_forwards=0, checkpoint_deserializations=0,
             Torch_imported=False, GPU_calls=0, backward_calls=0, optimizer_updates=0,
             synthetic_negative_checks_are_not_quality_evidence=True, GPU_execution_ready=False))
        print(json.dumps(dict(status='PASS_PREPARATION_ONLY', checks=len(checks), seconds=time.monotonic()-started,
                             out=str(folder), GPU_execution_ready=False), ensure_ascii=False))
    except BaseException as exc:
        save('failure_v1.json', dict(type=type(exc).__name__, message=str(exc), completed_checks=checks,
                                   model_execution=False))
        raise


if __name__ == '__main__':
    main()
