"""Test whether the observed absolute amplitude costs identify error direction."""
import math
import os
import time

from assets import c010_e9_larm_feedback_observed_score as observed


admission, pair, med, joint = observed.admission, observed.pair, observed.med, observed.joint
ROOT, CURRENT = observed.ROOT, observed.CURRENT
SOURCE = observed.OUT / 'final_state.json'
SOURCE_SHA = '8a3fdb14451b44012ce461bcdc3e8d991710362b525970d6016acb880a1ca6b6'
OUT = ROOT / 'logs/c010_fm_e9_larm_feedback_amplitude_direction_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_FEEDBACK_WINDOW_AMPLITUDE_DIRECTION_AUDIT'
LIMIT = 30

LOCAL = ('native173', 'amplitude_absolute_error/block/40:50/gesture_pairwise_rms_radians/left_arm')
WRIST = (('world_hand_errors', 'pairwise_RMS_absolute_GT_error_cm/40:50/LeftHand'),
         ('world_hand_errors', 'max_pairwise_absolute_GT_error_cm/40:50/LeftHand'))


def compare(metric, deps):
    np = deps['np']
    _, _, _, skeleton = observed.fixture(metric, deps)
    stats = dict(aa_mean=np.zeros(141), aa_std=np.ones(141), face_mean=np.zeros(51), face_std=np.ones(51))
    arm_axis = 3*deps['names'].index('LArm')

    def motion(angle):
        values = np.zeros((50, 192), dtype=np.float64)
        values[40:45, arm_axis] = -angle
        values[45:50, arm_axis] = angle
        return values

    def read(prediction, target):
        return observed.score_observed(prediction, target, stats, skeleton)['fields']

    def value(rows, field):
        family, key = field
        item = rows[family][key]
        pair.require(item['classification'] == 'exact' and item['observed_frames'] == list(range(40, 50)), 'Exact block support')
        return item['value']

    target_angle = 0.25
    target, still = motion(target_angle), motion(0)
    truth = read(target, still)
    result = {}
    for mode, fields in (('local_linear_angle', (LOCAL,)), ('world_chord', WRIST)):
        midpoint = target_angle if mode == 'local_linear_angle' else math.sin(target_angle)
        angle_for = float if mode == 'local_linear_angle' else math.asin
        stages = {}
        for side, sign in (('under', -1), ('over', 1)):
            stages[side] = []
            for distance in (0.10, 0.04):
                angle = angle_for(midpoint + sign*distance)
                prediction = motion(angle)
                error = read(prediction, target)
                activity = read(prediction, still)
                stages[side].append((angle, error, activity))
        for field in fields:
            target_value = value(truth, field)
            rows = {}
            for side, sign in (('under', -1), ('over', 1)):
                entries = []
                for angle, error, activity in stages[side]:
                    predicted = value(activity, field)
                    signed = predicted-target_value
                    absolute = value(error, field)
                    pair.require(sign*signed > 0 and math.isclose(abs(signed), absolute, rel_tol=0, abs_tol=1e-12),
                                 'Signed residual agrees with original absolute field')
                    entries.append(dict(angle=angle, amplitude=predicted, signed_residual=signed, absolute_error=absolute))
                rows[side] = entries
            under, over = rows['under'], rows['over']
            pair.require(all(math.isclose(a['absolute_error'], b['absolute_error'], rel_tol=0, abs_tol=1e-12)
                             for a, b in zip(under, over)) and under[1]['amplitude'] > under[0]['amplitude'] and
                         over[1]['amplitude'] < over[0]['amplitude'] and under[1]['absolute_error'] < under[0]['absolute_error'],
                         'Identical improving absolute costs with opposite amplitude changes')
            result[field[1]] = dict(target_amplitude=target_value, witness=mode, **rows)
    return dict(fields=result, common_saved_frames=40, block=[40, 50], fields_with_ambiguous_direction=len(result))


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v912')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    pair.read_bound(med.bound_json(state['claim'])['implementation'])
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        implementation=admission.digest(ROOT/'assets/c010_e9_larm_feedback_amplitude_direction.py'),
        hypothesis='For each metric there is a matched absolute-error improvement with opposite signed residuals and opposite activity changes.',
        controls='Same fixed target and saved frames, two sign witnesses for each metric family, original observed scoring formulas.',
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, witness, or time failure; preserve claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop'):
            pair.read_bound(state[key])
        deps = metric._dependencies()
        result = compare(metric, deps)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_FEEDBACK_WINDOW_AMPLITUDE_DIRECTION_AUDIT', **result,
            seconds=round(elapsed, 3), quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
