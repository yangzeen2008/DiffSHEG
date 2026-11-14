"""Bound the two-frame fixed-elbow edit under a shared arc-length budget."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_capped_direct_v1007_cost as direct

pair, med = direct.pair, direct.med
SOURCE = direct.audit.ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_capped_d2_d3_sphere_cap_LOCAL_20261113_v1/final_state.json'
OUT = direct.audit.ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_two_frame_wrist_derivative_leverage_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_TWO_FRAME_WRIST_DERIVATIVE_LEVERAGE'
FRAMES = (45, 46)
LIMIT = 45
OUTWARD = 1e-10


def analyze(inputs, previous, metric, deps):
    v1007, base, (mean, _, std), skeleton, anchors, *_ = inputs
    np, fk = deps['np'], deps['fk']
    frame = list(FRAMES)
    elbow_id, hand_id = (deps['names'].index(n) for n in ('RArm1', 'RHand'))
    elbow, hand = (skeleton['joint_nodes'][j] for j in (elbow_id, hand_id))
    parent = skeleton['nodes'][elbow]['parent']
    cols = slice(3*elbow_id, 3*elbow_id+3)

    def geometry(motion):
        raw = (motion[:, :141].astype(np.float64)*std+mean).reshape(60,47,3)
        return fk(raw, skeleton)[1:]

    world, points = geometry(base)
    world32, points32 = geometry(base.astype(np.float32))
    _, old = geometry(v1007)
    _, old32 = geometry(v1007.astype(np.float32))
    track, ref = points[:, hand], old[:, hand]
    radial = track[frame]-points[frame, elbow]
    lengths = np.linalg.norm(radial, axis=1)
    axes = radial/lengths[:, None]
    budget = previous['arc_cap_m']
    pair.require(budget == 50e-6 and abs(lengths[1]-previous['forearm_length_m'])<1e-12 and
                 np.allclose(radial[1],previous['radial_m'],atol=1e-14,rtol=0), 'Exact frozen geometry')

    # For any arc length s and unit tangent u, the chord is
    # L sin(s/L) u - L (1-cos(s/L)) axis. The overlap quadratic is PSD.
    # Drop that quadratic for a global lower bound, then use sum(s)<=budget
    # for both the linear leverage and the radial remainder.
    def bound_energy(baseline, gradients, matrix):
        projected = gradients-(gradients*axes).sum(1)[:,None]*axes
        gain = np.linalg.norm(projected, axis=1)
        radial_coeff = (gradients*axes).sum(1)
        inward_cost = np.maximum(radial_coeff,0)/(2*lengths)
        lower = baseline-budget*float(gain.max())-budget**2*float(inward_cost.max())
        pair.require(np.linalg.eigvalsh(matrix)[0] > 0,'Positive two-frame difference quadratic')
        return dict(baseline_energy=baseline, gradients=gradients.tolist(),
                    tangent_gradient_norm=gain.tolist(), radial_gradient=radial_coeff.tolist(),
                    quadratic_matrix=matrix.tolist(), quadratic_cross_coefficient=float(2*matrix[0,1]),
                    lower_energy=float(lower))

    # Uniform storage error of both edited frames and exact storage errors
    # elsewhere. This covers principal-axis-angle storage followed by the
    # same float64 kinematics, as in v1034 and v1035.
    u = np.finfo(np.float32).eps/2
    vec_error = float(np.linalg.norm(u*(np.pi+np.abs(mean[cols]))+np.finfo(np.float32).tiny*std[cols]))
    frame_errors = [float(np.linalg.norm(points32[t,elbow]-points[t,elbow])+
                    lengths[i]*(np.linalg.norm(world32[t,parent]-world[t,parent],ord=2)+vec_error))
                    for i,t in enumerate(frame)]
    pair.require(abs(frame_errors[1]-previous['edited_frame_rounding_upper_m'])<1e-15,
                 'Exact frame-46 rounding parity')
    rounding = points32[:,hand]-track
    rounding[frame] = 0
    impulses = np.eye(60)[:,frame]
    rows = {}
    for order,count in ((2,52),(3,48)):
        support = deps['support']('cold_start', order)
        inner = support['masks']['interior'].numpy()
        seam = support['masks']['seam'].numpy()
        pair.require(int(inner.sum())==count,'Exact segment support')

        def diff(x):
            return np.diff(x,n=order,axis=0)/metric.DT**order

        stencil = diff(impulses)
        pair.require(not stencil[seam].any(),'No edit crosses a seam')
        k = stencil[inner]
        value = diff(track)[inner]
        gradients = 2*k.T@value/count
        quadratic = k.T@k/count
        row = bound_energy(float(np.square(value).sum()/count),gradients,quadratic)
        parity = previous['thresholds'][str(order)]
        pair.require(np.allclose(gradients[1],parity['gradient'],atol=1e-10,rtol=0) and
                     abs(quadratic[1,1]-parity['quadratic'])<1e-8,'Single-frame parity')
        test = np.array([[1.,-2.,3.],[-2.,3.,1.]])*1e-6
        displaced = track+impulses@test
        predicted = row['baseline_energy']+float((gradients*test).sum())+float(np.sum(test*(quadratic@test)))
        observed = float(np.square(diff(displaced)[inner]).sum()/count)
        pair.require(abs(predicted-observed)<1e-9,'Exact overlap quadratic closure')
        minimum = float(np.sqrt(max(0.,row['lower_energy'])))
        rms_ref = float(np.linalg.norm(diff(ref)[inner])/np.sqrt(count))
        rms_ref32 = float(np.linalg.norm(diff(old32[:,hand])[inner])/np.sqrt(count))
        pair.require(abs(rms_ref-parity['reference_rms'])<1e-12 and
                     abs(rms_ref32-parity['float32_reference_rms'])<1e-12,'Exact threshold parity')
        rounding_upper = float((np.linalg.norm(diff(rounding)[inner])+
                                 np.linalg.norm(k,axis=0)@frame_errors)/np.sqrt(count)+OUTWARD)
        row.update(count=count, overlap_endpoints=support['endpoints'].numpy()[inner][np.all(k!=0,axis=1)].tolist(),
                   quadratic_replay_residual=abs(predicted-observed), reference_rms=rms_ref,
                   reference_float32_rms=rms_ref32, lower_rms=minimum,
                   float64_gap_lower=minimum-rms_ref-OUTWARD,
                   float32_storage_error_upper=rounding_upper,
                   float32_gap_lower=minimum-rms_ref32-rounding_upper-OUTWARD)
        rows[str(order)] = row

    amplitude = {}
    for lo,hi in ((40,50),(0,60)):
        i,j = np.triu_indices(hi-lo,1)
        i,j = i+lo,j+lo
        weights = impulses[j]-impulses[i]
        distances = track[j]-track[i]
        gradients = 2*weights.T@distances/len(i)
        quadratic = weights.T@weights/len(i)
        row = bound_energy(float(np.square(distances).sum()/len(i)),gradients,quadratic)
        span = f'{lo}:{hi}'
        minimum = float(100*np.sqrt(max(0.,row['lower_energy'])))
        pair.require(minimum>anchors[935]['rows'][span]['right']['target_interval_cm'][1],
                     'The full cap stays above the amplitude target')
        row['lower_rms_cm'] = minimum
        amplitude[span] = row
    excluded = any(row['float32_gap_lower']>0 for row in rows.values())
    return dict(outcome='JOINT_THRESHOLD_OUTSIDE_TWO_FRAME_BUDGET' if excluded else 'JOINT_FEASIBILITY_UNRESOLVED',
                hypothesis_supported=excluded,frames=list(FRAMES),total_arc_budget_m=budget,
                forearm_lengths_m=lengths.tolist(),radials_m=radial.tolist(),thresholds=rows,
                frame_rounding_upper_m=frame_errors,amplitude=amplitude,candidate_fk_replays=0)


def main():
    start = time.monotonic()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    state = direct.joint.read(SOURCE)
    pair.require(pair.file_hash(direct.audit.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Exact live unit')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=direct.audit.admission.digest(SOURCE),
        implementation=direct.audit.admission.digest(Path(__file__)),case='04000/1234',
        hypothesis='At least one v1007 wrist derivative threshold remains unreachable when frames 45 and 46 share 50 micrometers.',
        controls='Exact v1023 and v1007, fixed elbows and hand world orientations, same total arc budget and other frames.',
        support='52 D2 and 48 D3 endpoints, both amplitude windows and exact overlap quadratics.',
        resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT,optimizer_steps=0),
        total_arc_budget_m=50e-6,frames=list(FRAMES),outward_rms_allowance=OUTWARD,
        stop='Keep claim and STOP on binding, support, parity, geometry, finite, RNG or time failure.',
        recovery='Use the existing claim or result. Without a strict bound, leave feasibility open.',**direct.COUNTS))
    try:
        deps = metric._dependencies()
        torch = deps['torch']
        rng = torch.get_rng_state()
        anchor = state
        for _ in range(11):
            anchor = med.bound_json(anchor['source_state'])
        result = analyze(direct.load(anchor,metric,deps),med.bound_json(state['result']),metric,deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_TWO_FRAME_WRIST_DERIVATIVE_LEVERAGE',
            seconds=round(elapsed,3),naturalness='UNKNOWN',coordination='UNKNOWN',contact='UNKNOWN',
            original_neural_final_rng_flags='UNKNOWN_PRESERVED',**result,**direct.COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__=='__main__':
    main()
