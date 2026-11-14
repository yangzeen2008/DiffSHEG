"""Quantify full-window amplitude sensitivity to an unobserved shared tail."""
from fractions import Fraction as F
import math
import os
import time

from assets import c010_e9_larm_feedback_amplitude_direction as prior


admission, pair, med, joint = prior.admission, prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '3fc380361467ce4dd7143338d60851279637b17031ed5c8bea66973a2f349da1'
OUT = ROOT / 'logs/c010_fm_e9_larm_feedback_shared_tail_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_FEEDBACK_SHARED_TAIL_AMPLITUDE_SIGN_BOUND'
LIMIT = 30


def analyze(deps):
    from utils.rollout_objectives import _amplitude

    torch = deps['torch']
    history = [F('0.20')]*40
    a = [F('-0.10')]*5 + [F('0.10')]*5
    b = [F('0.15')]*5 + [F('0.25')]*5
    delta_sum = sum(b)-sum(a)
    delta_squares = sum(x*x for x in b)-sum(x*x for x in a)
    arm = deps['names'].index('LArm')

    def exact_squared(angles):
        size = len(angles)
        return 2*(size*sum(x*x for x in angles)-sum(angles)**2)/(4*size*size)

    def native_rms(angles):
        size = len(angles)
        values = torch.zeros((1, size, 192), dtype=torch.float64)
        values[0, :, 3*arm] = torch.tensor([float(x) for x in angles], dtype=torch.float64)
        z, o = values.new_zeros, values.new_ones
        r, f = deps['physical'](values, mean_axis_angle=z(141), std_axis_angle=o(141), face_mean=z(51), face_std=o(51))
        g, face_groups = deps['groups'](deps['names'])
        result = _amplitude(r, f, g, face_groups, size, 1/15)[0]['gesture_pairwise_rms_radians']['left_arm']
        pair.require(math.isclose(result**2, float(exact_squared(angles)), rel_tol=0, abs_tol=1e-14), 'Original metric parity')
        return result

    def row(h, common_tail, target):
        before, after = h+a+common_tail, h+b+common_tail
        size = len(before)
        numerator = size*delta_squares-delta_sum*(2*sum(h)+sum(a)+sum(b)+2*sum(common_tail))
        actual = exact_squared(after)-exact_squared(before)
        pair.require(actual == 2*numerator/(4*size*size), 'Exact square contrast closure')
        x, y, z = map(native_rms, (before, after, target))
        return dict(predicted_before=x, predicted_after=y, target=z,
                    signed_activity_change=y-x, signed_target_residual_before=x-z, signed_target_residual_after=y-z,
                    absolute_error_change=abs(y-z)-abs(x-z), squared_difference=str(actual), numerator=str(numerator))

    neutral_numerator = 60*delta_squares-delta_sum*(2*sum(history)+sum(a)+sum(b))
    crossing_mean = neutral_numerator/(20*delta_sum)
    low, high = F('-0.6'), F('0.6')
    target_tail = [F('0.9')]*10
    rows = dict(block=row([], [], b), observed=row(history, [], history+b),
                low_shared_tail=row(history, [low]*10, history+b+target_tail),
                high_shared_tail=row(history, [high]*10, history+b+target_tail),
                zero_crossing=row(history, [crossing_mean]*10, history+b+target_tail))
    pair.require(rows['block']['absolute_error_change'] < 0 and rows['high_shared_tail']['absolute_error_change'] > 0 and
                 rows['low_shared_tail']['signed_activity_change'] > 0 > rows['high_shared_tail']['signed_activity_change'] and
                 rows['zero_crossing']['squared_difference'] == '0', 'Frozen reversal and zero threshold')
    pair.require(max(abs(x-y) for x in history+a+b+target_tail+[low, high] for y in history+a+b+target_tail+[low, high]) < math.pi,
                 'Single axis principal-log branch')
    return dict(delta_sum=str(delta_sum), delta_sum_of_squares=str(delta_squares), history_sum=str(sum(history)),
                whole_numerator_intercept=str(neutral_numerator), whole_numerator_tail_mean_coefficient=str(-20*delta_sum),
                zero_crossing_tail_mean=str(crossing_mean), rows=rows, shared_tail_only=True)


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v913')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        implementation=admission.digest(ROOT/'assets/c010_e9_larm_feedback_shared_tail.py'),
        hypothesis='A common unobserved tail can flip the full-window signed amplitude change; a local amplitude-error gain can coexist with a full-window loss.',
        controls='Frozen common 40-frame history and two fixed 10-frame commits, common tail sensitivity with one fixed full target.',
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, exact identity, parity or time failure; preserve claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop'):
            pair.read_bound(state[key])
        deps = metric._dependencies()
        result = analyze(deps)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_FEEDBACK_SHARED_TAIL_AMPLITUDE_SIGN_BOUND', **result,
            seconds=round(elapsed, 3), quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
