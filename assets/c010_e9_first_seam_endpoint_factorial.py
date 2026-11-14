"""Cross the retained endpoint with open first-free-frame captures, without labels."""
import os
import time

from assets import c010_e9_terminal_model_view as view


pair, med, joint = view.pair, view.med, view.joint
ROOT, CURRENT = view.ROOT, view.CURRENT
SOURCE = view.OUT / 'final_state.json'
SOURCE_SHA = '4c14bf5b4dd3caf2c087234978dbf17b869d4049799c00e0207a37d87a3fa3e5'
OUT = ROOT / 'logs/c010_fm_e9_first_seam_endpoint_factorial_LOCAL_20261112_v1'
LIMIT_SECONDS = 60


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Bound v854')
    previous = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == previous['current_sha256'], 'Live v854')
    pending = view.dual.attention.pending
    pair.read_bound(previous['prior_stop'])
    ready = med.bound_json(previous['deferred_complement'])
    pair.require(not pending.RUN.exists() and ready['ready_runner_sha256'] == pair.file_hash(pending.__file__), 'Bound pending complement runner')
    states = {854: previous}
    for version in range(853, 832, -1):
        states[version] = med.bound_json(states[version + 1]['source_state'])
    info = pair.admission()

    import psutil
    import subprocess

    ram = psutil.virtual_memory().available
    gpu = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                      text=True, timeout=8).strip())
    limits = info['proposed_contract']['limits']
    entry = pending.entry_requirement(info)
    pair.require(ram < entry, 'Complement release detected. Do not run the fallback.')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(source_sha256=SOURCE_SHA, implementation_sha256=pair.file_hash(__file__),
        sample=pair.CASE, endpoint_frame=29, first_free_frame=30, endpoints=['original', 'factual'],
        suffixes=['baseline_history', 'right_history', 'own_history'], cpu_thread_cap=1, limit_seconds=LIMIT_SECONDS,
        hypothesis='The right-history first-free frame lowers right-arm mean squared seam angle with the factual endpoint and raises it with the original endpoint.',
        scope='Target-free physical geometry only. No model call, label or sealed output.',
        recovery='Keep any STOP. Publish only six verified geometry cells.', available_ram_bytes=ram, required_ram_bytes=entry,
        available_gpu_MiB=gpu, required_gpu_MiB=limits['free_gpu_floor_MiB']))
    try:
        os.environ['OPENBLAS_NUM_THREADS'] = '1'
        import numpy as np
        from scipy.spatial.transform import Rotation

        base_receipt, = [row for row in med.bound_json(states[833]['new_capture_barrier'])['receipts'] if row['arm'] == 'baseline']
        own_receipt, = [row for row in med.bound_json(states[837]['generation'])['receipts'] if row['arm'] == med.ARM]
        condition = info['verified_conditions'][pair.CASE]['conditions_sha256']
        baseline = med.capture(joint.support.SOURCE, base_receipt, pair.CASE, condition, np)
        own = med.capture(med.current_run.factorial.OUT, own_receipt, pair.CASE, condition, np)
        capture = states[845]['right_history_capture']
        right = np.load(pair.read_bound(capture), allow_pickle=False)
        audit = med.bound_json(states[845]['partial_target_free'])
        receipt = med.bound_json(states[845]['right_history_receipt'])
        pair.require(right.shape == (60, 192) and right.dtype == np.float32 and np.isfinite(right).all()
                     and pair.array_hash(right) == receipt['committed_sha256']
                     and receipt == audit['capture'] and receipt['conditions_sha256'] == condition
                     and receipt['draws'] == own_receipt['draws'][1:] == base_receipt['draws'][1:]
                     and np.array_equal(right[:30], own[:30]), 'Bound right history and matched draws')
        scales = [np.load(pair.read_bound(row), allow_pickle=False) for row in (
            dict(path=item['path'], sha256=item['sha256'], bytes=(ROOT/item['path']).stat().st_size) for item in audit['stats'])]
        mean, std = (x.reshape(141) for x in scales)

        def rotations(trajectory, frame):
            raw = trajectory[frame, :141].astype(np.float64) * np.maximum(std, .01) + mean
            return Rotation.from_rotvec(raw.reshape(47, 3))

        anchors = {'original': baseline, 'factual': own}
        suffixes = {'baseline_history': baseline, 'right_history': right, 'own_history': own}
        rows = {}
        for key, endpoint in anchors.items():
            before = rotations(endpoint, 29)
            rows[key] = {}
            for name, tail in suffixes.items():
                seam = (before.inv() * rotations(tail, 30)).magnitude()
                rows[key][name] = dict(joint_angles=seam.tolist(), right_arm_mean_squared=float(np.square(seam[3:7]).mean()),
                    right_arm_max=float(seam[3:7].max()))
        effects = {key: data['right_history']['right_arm_mean_squared'] - data['baseline_history']['right_arm_mean_squared']
                   for key, data in rows.items()}
        pair.require(time.monotonic() - started <= LIMIT_SECONDS, '60-second CPU budget')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_FIRST_SEAM_ENDPOINT_FACTORIAL', rows=rows,
            effects_radians_squared=effects, interaction_radians_squared=effects['factual'] - effects['original'],
            hypothesis_supported=effects['factual'] < 0 < effects['original'], seconds=round(time.monotonic() - started, 3),
            full_model_calls=0, quality_rows=0, training_steps=0, label_reads=0, transfer_bytes=0,
            naturalness='UNKNOWN', coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
