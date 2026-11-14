"""Compute exact independent wrist D2 and D3 minima on the full frozen cap."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_capped_d2_d3_arc_threshold as arc

direct, pair, med = arc.direct, arc.pair, arc.med
SOURCE = arc.OUT / 'final_state.json'
OUT = direct.audit.ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_capped_d2_d3_sphere_cap_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_D2_D3_SPHERE_CAP'
LIMIT = 45


def analyze(inputs, old, metric, deps):
    ref, base, (mean, _, std), skeleton, *_ = inputs
    np, fk = deps['np'], deps['fk']
    frame = arc.reach.prior.FRAME
    elbow_id, wrist_id = [deps['names'].index(n) for n in ('RArm1','RHand')]
    elbow, wrist = [skeleton['joint_nodes'][j] for j in (elbow_id,wrist_id)]
    parent = skeleton['nodes'][elbow]['parent']
    cols = slice(3*elbow_id,3*elbow_id+3)

    def geometry(m):
        return fk((m[:,:141].astype(np.float64)*std+mean).reshape(60,47,3),skeleton)

    _, world, pos = geometry(base)
    _, native_world, native_pos = geometry(base.astype(np.float32))
    ref64 = geometry(ref)[2][:,wrist]
    ref32 = geometry(ref.astype(np.float32))[2][:,wrist]
    track = pos[:,wrist]
    radial = track[frame]-pos[frame,elbow]
    length = float(np.linalg.norm(radial))
    axis = radial/length
    cap = old['arc_cap_m']
    theta_max = cap/length
    pair.require(cap==arc.reach.ARC_CAP and abs(length-old['forearm_length_m'])<1e-12 and
                 0<theta_max<np.pi/2, 'Exact sphere geometry and support')
    u = np.finfo(np.float32).eps/2
    vec_error = float(np.linalg.norm(u*(np.pi+np.abs(mean[cols]))+np.finfo(np.float32).tiny*std[cols]))
    frame_error = float(np.linalg.norm(native_pos[frame,elbow]-pos[frame,elbow]) +
                        length*(np.linalg.norm(native_world[frame,parent]-world[frame,parent],ord=2)+vec_error))
    pair.require(abs(frame_error-old['edited_frame_rounding_upper_m'])<1e-15, 'Uniform rounding envelope parity')
    rounding = native_pos[:,wrist]-track
    rounding[frame] = 0
    impulse = np.zeros(60)
    impulse[frame] = 1
    rows = {}

    for order,count in ((2,52),(3,48)):
        support = deps['support']('cold_start',order)['masks']['interior'].numpy()
        pair.require(int(support.sum())==count,'Exact derivative support')

        def derivative(x):
            return np.diff(x,n=order,axis=0)[support]/metric.DT**order

        def energy(x):
            return float(np.square(x).sum()/count)

        series = derivative(track)
        stencil = derivative(impulse)
        g = 2*stencil@series/count
        k = float(stencil@stencil/count)
        tangent_g = g-axis*(axis@g)
        G = float(np.linalg.norm(tangent_g))
        radial_c = 2*k*length**2-float(g@radial)
        pair.require(G>0 and radial_c>0,'Nondegenerate closed-form radius minimizer')
        # For each radius the best azimuth is opposite the tangent gradient.
        # The radial derivative is -L*G*cos(theta) + C*sin(theta).
        theta = min(theta_max,float(np.arctan2(length*G,radial_c)))
        direction = -tangent_g/G
        delta = length*np.sin(theta)*direction - 2*np.sin(theta/2)**2*radial
        minimum = energy(series)-length*G*np.sin(theta)+2*radial_c*np.sin(theta/2)**2
        replay = track.copy()
        replay[frame] += delta
        pair.require(abs(energy(derivative(replay))-minimum)<1e-9 and
                     abs(np.linalg.norm(radial+delta)-length)<1e-12,'Analytic endpoint and exact Dk parity')
        rms = float(np.sqrt(minimum))
        old_row = old['thresholds'][str(order)]
        storage = float(np.sqrt(energy(derivative(rounding))) +
                        np.linalg.norm(stencil)*frame_error/np.sqrt(count)+arc.OUTWARD)
        exact_ref = float(np.sqrt(energy(derivative(ref64))))
        native_ref = float(np.sqrt(energy(derivative(ref32))))
        pair.require(rms<=old_row['minimum_rms']+arc.OUTWARD and
                     abs(storage-old_row['float32_storage_error_upper'])<1e-14 and
                     abs(exact_ref-old_row['reference_rms'])<1e-12 and
                     abs(native_ref-old_row['float32_reference_rms'])<1e-12,'v1034 reference and bound parity')
        rows[str(order)] = dict(count=count,gradient=g.tolist(),quadratic=k,baseline_energy=energy(series),
            tangent_gradient_norm=G,radial_coefficient=radial_c,minimum_rms=rms,
            optimal_arc_m=theta*length,optimal_direction=direction.tolist(),minimum_energy=minimum,
            reference_rms=exact_ref,float32_reference_rms=native_ref,float32_storage_error_upper=storage,
            float64_gap_lower=rms-exact_ref-arc.OUTWARD,float32_gap_lower=rms-native_ref-storage-arc.OUTWARD)
    excluded = any(row['float32_gap_lower']>0 for row in rows.values())
    return dict(outcome='JOINT_THRESHOLD_OUTSIDE_CAP' if excluded else 'JOINT_FEASIBILITY_UNRESOLVED',
                hypothesis_supported=excluded,thresholds=rows,arc_cap_m=cap,forearm_length_m=length,
                radial_m=radial.tolist(),edited_frame_rounding_upper_m=frame_error,candidate_fk_replays=0)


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
        hypothesis='At least one v1007 derivative threshold is unreachable anywhere in the frozen 50 micrometer spherical cap.',
        controls='Fixed v1023, v1007, frame 46 elbow, all other frames and metric supports; all azimuths in the cap.',
        quality='Exact independent radial/azimuth minima, verified direct derivative parity, uniform matched float32 storage bounds.',
        resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT,optimizer_steps=0),
        stop='Preserve claim and STOP on binding, support, finite, parity, RNG or time failure.',
        recovery='Resume the existing claim or result. If independent bounds do not exclude, keep joint feasibility open.',**direct.COUNTS))
    try:
        deps = metric._dependencies()
        torch = deps['torch']
        rng = torch.get_rng_state()
        anchor=state
        for _ in range(10):
            anchor=med.bound_json(anchor['source_state'])
        result=analyze(direct.load(anchor,metric,deps),med.bound_json(state['result']),metric,deps)
        elapsed=time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_D2_D3_SPHERE_CAP',
            seconds=round(elapsed,3),naturalness='UNKNOWN',coordination='UNKNOWN',contact='UNKNOWN',
            original_neural_final_rng_flags='UNKNOWN_PRESERVED',**result,**direct.COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__=='__main__':
    main()
