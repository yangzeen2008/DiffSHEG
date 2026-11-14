"""Verify first-seam and interior support using the frozen local SO(3) metric."""
import os
import time

from assets import c010_e9_larm_commit_feedback_admission as admission


pair, med, joint = admission.pair, admission.med, admission.joint
ROOT, CURRENT = admission.ROOT, admission.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_larm_feedback_cancellation_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '686487831681fecb58ab1266681edc0bc75c3680f6014d841fa21f7fad336b99'
CONTRACT = admission.OUT / 'final_state.json'
CONTRACT_SHA = '5d2caf049b060df0cd6750d27cfb86585b8677febff105ac8cc9d889fa83507b'
OUT = ROOT / 'logs/c010_fm_e9_larm_feedback_d3_support_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_FEEDBACK_D3_ENDPOINT_SUPPORT_AUDIT'
LIMIT = 30


def analyze(metric, deps):
    np, torch = deps['np'], deps['torch']
    support = deps['support']('cold_start', 3)
    endpoints = support['endpoints']
    commit = (40 <= endpoints) & (endpoints < 50)
    seam = endpoints[commit & support['masks']['seam']].tolist()
    interior = endpoints[commit & support['masks']['interior']].tolist()
    pair.require(seam == [40, 41, 42] and interior == list(range(43, 50)), 'Actual D3 support')

    # Exact integer matrix on a common-axis small-angle subfamily.
    matrix = np.zeros((10, 10), dtype=np.int64)
    for endpoint in range(10):
        for offset, weight in enumerate((1, -3, 3, -1)):
            if endpoint >= offset:
                matrix[endpoint, endpoint-offset] = weight
    pair.require(np.array_equal(np.diag(matrix), np.ones(10)) and
                 not matrix[:3, 3:].any() and np.array_equal(np.diag(matrix[:3, :3]), np.ones(3)), 'Unit triangular')

    amplitude = 1e-4
    threshold = 1e-8
    late_pulse = np.zeros(10, dtype=np.int64)
    late_pulse[3] = 1
    entry_only = np.array([(n+1)*(n+2)//2 for n in range(10)])
    arm = deps['names'].index('LArm')

    def d3(angles):
        values = torch.zeros((1, 50, 192), dtype=torch.float64)
        values[0, 40:, 3*arm] = torch.from_numpy(angles * amplitude)
        zero, one = values.new_zeros, values.new_ones
        rotation, face = deps['physical'](values, mean_axis_angle=zero(141), std_axis_angle=one(141),
                                          face_mean=zero(51), face_std=one(51))
        gesture, _ = deps['temporal'](rotation, face, metric.DT)
        return gesture[2][0, 37:47, arm, 0]

    rows = {}
    for name, values in (('late_pulse', late_pulse), ('entry_only', entry_only)):
        exact = matrix @ values
        observed = d3(values)
        expected = torch.from_numpy(exact * amplitude / metric.DT**3)
        pair.require(torch.allclose(observed, expected, rtol=0, atol=1e-12), 'SO(3) metric matches exact witness')
        rows[name] = dict(rotation_amplitude_units=values.tolist(), d3_units=exact.tolist(), d3_rad_s3=observed.tolist(),
                          primary_trigger=bool(observed[:3].abs().max() > threshold),
                          interior_nonzero=bool(observed[3:].abs().max() > threshold))
    pair.require(rows['late_pulse']['primary_trigger'] is False and rows['late_pulse']['interior_nonzero'] is True and
                 rows['entry_only']['primary_trigger'] is True and rows['entry_only']['interior_nonzero'] is False,
                 'Both implications fail')
    delta = d3(late_pulse)[3:]
    before = delta.square().sum()
    energy_delta = {name: float((sign*delta+delta).square().sum() - before)
                    for name, sign in (('same_direction', 1), ('opposite_direction', -1))}
    pair.require(energy_delta['same_direction'] > 0 > energy_delta['opposite_direction'], 'Paired delta has no energy sign')
    return dict(seam=seam, interior=interior, exact_matrix=matrix.tolist(), seam_rank=3, seam_kernel_dimension=7,
                full_rank=10, witnesses=rows, paired_interior_energy_change=energy_delta,
                sample_spacing=metric.DT, threshold=threshold, witness_unit_radians=amplitude)


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(CONTRACT) == CONTRACT_SHA, 'Frozen states')
    state, contract = joint.read(SOURCE), joint.read(CONTRACT)
    plan = med.bound_json(contract['result'])
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    pair.require(plan['design']['decision_commit_global'] == [40, 50] and plan['scoring']['artificial_seam_50_excluded'] and
                 '40\u201342 exceeds 1e-8' in plan['scoring']['primary'] and not plan['lifecycle']['execution_budget_active'], 'Frozen design')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=admission.digest(CONTRACT),
        implementation=admission.digest(ROOT/'assets/c010_e9_larm_feedback_d3_support.py'),
        hypothesis='The seam trigger has seven unconstrained scalar commit degrees of freedom on the common-axis subfamily. '
                   'It is neither necessary nor sufficient for nonzero interior D3 response.',
        controls='Same saved 0..39 frames, 50 observed frames, LArm fixed-axis small rotation only, original metric and threshold.',
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, witness, or time failure; preserve STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop'):
            pair.read_bound(state[key])
        deps = metric._dependencies()
        result = analyze(metric, deps)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_FEEDBACK_D3_ENDPOINT_SUPPORT_AUDIT', **result,
            seconds=round(elapsed, 3), quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
