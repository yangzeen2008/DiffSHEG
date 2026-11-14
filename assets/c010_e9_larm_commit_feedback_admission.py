"""Bind the existing native next-window control and the one changed history."""
import json
import os
from pathlib import Path
import time

from assets import c010_e9_real_warm_larm_direction as axis_source


pair, med, joint, warm = axis_source.pair, axis_source.med, axis_source.joint, axis_source.warm
ROOT, CURRENT = axis_source.ROOT, axis_source.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_larm_output_observability_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '60d3cda95c72a3813a22bcfdb4b2a95e1e79443bad4278ab7fc4c6f14ce94621'
OUT = ROOT / 'logs/c010_fm_e9_larm_commit_feedback_admission_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_COMMIT_FEEDBACK_REPLAY_ADMISSION'
LIMIT = 60
INHERITED = ('prior_stop', 'deferred_complement', 'serialization_stop', 'first_attempt_stop', 'numerical_stop')


def digest(path):
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size, sha256=pair.file_hash(path))


def analyze(baseline, factual, features, receipt, states, observability, deps):
    np, rotation, names = (deps[k] for k in ('np', 'Rotation', 'names'))
    original = states[845]
    lifecycle, worker, loader = (med.bound_json(original[key]) for key in ('lifecycle', 'worker_exit', 'loader'))
    pair.require(original['all_identities_gone'] and lifecycle['gone'] and lifecycle['kernel_members'] == []
                 and lifecycle['exit_code'] == original['native_exit'] == 1
                 and worker['rng_restored'] and worker['flags_restored'] and worker['label_reads'] == 0,
                 'Complete right-arm capture precedes the separately recorded partial-run stop')
    old_claim = med.bound_json(original['claim'])
    pair.require(original['complete_new_captures'] == 1 and original['complete_windows'] == 5
                 and receipt['fields'] == 600 and receipt['label_reads'] == 0
                 and old_claim['rk4_steps'] == 50, 'Exact arm completion and RK4 identity')
    axis_record = med.bound_json(states[881]['result'])
    audit = med.bound_json(original['partial_target_free'])
    mean, std = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'], bytes=(ROOT/row['path']).stat().st_size)),
                         allow_pickle=False).reshape(141) for row in audit['stats']]
    scale = np.maximum(std, .01)
    index = names.index('LArm')
    dims, entry = slice(3*index, 3*index+3), slice(30, 33)
    relative = axis_source.relative_logs(baseline, factual, mean, std, deps)
    pair.require(np.array_equal(relative, np.asarray(axis_record['local_relative_logs'][0])), 'Exact v881 perturbation')
    axis = np.asarray(axis_record['axis'])
    rot = rotation.from_rotvec(baseline[entry, dims].astype(np.float64)*scale[dims]+mean[dims])
    residual = relative-(relative@axis)[:, None]*axis
    native_prefix = factual[20:40].copy()
    modified_prefix = native_prefix.copy()
    modified_prefix[10:13, dims] = ((rot*rotation.from_rotvec(residual)).as_rotvec()-mean[dims])/scale[dims]
    changed = np.argwhere(native_prefix != modified_prefix)
    pair.require(set(changed[:, 0]) == {10, 11, 12} and np.all((dims.start <= changed[:, 1]) & (changed[:, 1] < dims.stop))
                 and modified_prefix.dtype == np.float32 and np.array_equal(native_prefix[-7:], modified_prefix[-7:])
                 and np.array_equal(native_prefix[:, 141:], modified_prefix[:, 141:]), 'Only expected history slots change')
    draws = receipt['draws'][1]
    pair.require([draw[0] for draw in draws] == ['A', 'B']
                 and all(len(row) == 3 and row[1] == row[2] for row in draws), 'Recorded untouched next-window draws')
    pair.require(observability['first_warm']['edited_next_prefix_indices'] == [10,11,12], 'v904 mapping')
    limits = old_claim['limits']
    return dict(
        native_control=dict(capture=original['right_history_capture'], capture_receipt=original['right_history_receipt'],
            lifecycle=original['lifecycle'], worker_exit=original['worker_exit'], loader=original['loader'],
            cpu_encoder_sha256=loader['cpu_sha256'], cuda_encoder_sha256=loader['cuda_sha256'],
            total_worker_native_exit=lifecycle['exit_code'], all_identities_gone=True, provenance_ready=True,
            historically_persisted_window_prefix_hash=False, historically_persisted_uncommitted_tail=False),
        design=dict(case=receipt['case'], window_index=2, seed=1236, known_global=[20,40], common_saved_global=[30,40],
            decision_commit_global=[40,50], uncommitted_global=[50,54], changed_prefix_indices=[10,11,12],
            changed_channels=list(range(dims.start, dims.stop)), changed_value_count=len(changed),
            native_prefix_sha256=pair.array_hash(native_prefix), changed_prefix_sha256=pair.array_hash(modified_prefix),
            native_commit_sha256=pair.array_hash(factual[40:50]), common_saved_sha256=pair.array_hash(factual[:40]),
            conditions_sha256=receipt['conditions_sha256'],
            feature_hashes={k:pair.array_hash(value[2:3].copy()) for k,value in sorted(features.items())}, draws=draws,
            frozen_axis=axis_record['axis'], correction='v882 full axis removal, feedback only; no saved 30–39 edit',
            new_fields_cap=200, native_control_fields_reused=200, no_automatic_400_fallback=True),
        limits=dict(entry_ram_bytes=states[848]['resource_admission']['required_entry_bytes'],
            runtime_ram_bytes=limits['free_host_floor_bytes'], gpu_free_MiB=limits['free_gpu_floor_MiB'],
            gpu_allocated_cap_bytes=limits['gpu_allocated_cap_bytes'], gpu_reserved_cap_bytes=limits['gpu_reserved_cap_bytes'],
            rss_cap_bytes=limits['rss_cap_bytes'], free_disk_floor_bytes=limits['free_disk_floor_bytes'],
            output_cap_bytes=limits['output_cap_bytes'], worker_seconds=120, scorer_seconds=60, owner_seconds=240),
        scoring=dict(primary='Changed-only paired left-arm local D3 vector at endpoints 40–42 exceeds 1e-8 rad/s^3 at any element',
            windows='Compare common first 40 + generated 40–49 only. Score endpoints 40–49 with original physical axes and open target only after generation barrier.',
            required=['all original 289 axes and 72 diagnostics where defined, with masks/counts and explicitly missing later support',
                'world bilateral wrists and elbows, pose, amplitude, D1/D2/D3 and energy, expression and right-arm cross-effects',
                'first new seam adjacent angles, naturalness, coordination and contact as unknown unless separately measured',
                'wall and preprocessing seconds, CPU/RSS/VRAM, hard prefix, draw parity, RNG/flags, owner and worker exit'],
            artificial_seam_50_excluded=True, score_only_after_bound_complete_window_and_owner_exit=True),
        lifecycle=dict(priority='Original complement first', execution_budget_active=False, restart_after_partial_window=False,
            stop_on=['binding or noise failure', 'resource floor/cap', 'wall/field cap', 'hard-mask mismatch', 'nonfinite output', 'lifecycle/cleanup failure'],
            resume='Preserve STOP and counts. A complete verified window may only continue to scoring; a partial window cannot replay within this one-window cap.'))


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v904')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation=digest(Path(__file__)), hypothesis='The existing factual right-history capture provides the entire committed next-window control; only one new history window is required.',
        controls=['same factual saved prefix', 'native factual feedback', 'v882 LArm-only feedback'], case=pair.CASE,
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, isolation or time failure. Preserve STOP.'))
    try:
        for key in INHERITED:
            pair.read_bound(state[key])
        states = {904: state}
        for version in range(903, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np = deps['np']
        info = pair.admission()
        _, _, factual, features, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                  med.current_run.factorial.OUT, states[837]['generation'], np)
        baseline = np.concatenate((own[:30], base[30:]), axis=0)
        plan = analyze(baseline, factual, features, receipt, states, med.bound_json(state['result']), deps)
        pair.require(time.monotonic()-started <= LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU only')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_COMMIT_FEEDBACK_REPLAY_ADMISSION', **plan,
            seconds=round(time.monotonic()-started, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
