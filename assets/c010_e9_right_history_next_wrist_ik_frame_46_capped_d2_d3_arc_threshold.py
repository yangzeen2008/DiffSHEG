"""Certify the fixed wrist arc against both v1007 derivative thresholds."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_capped_d2_native_replay as native

reach, direct, pair, med = native.reach, native.direct, native.pair, native.med
SOURCE = native.OUT / 'final_state.json'
OUT = direct.audit.ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_capped_d2_d3_arc_threshold_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_D2_D3_ARC_THRESHOLD'
LIMIT = 45
OUTWARD = 1e-10


def analyze(inputs, previous, reach_result, native_result, metric, deps):
    ref, base, (mean, _, std), skeleton, _, _, _, _, _ = inputs
    np, fk = deps['np'], deps['fk']
    frame = reach.prior.FRAME
    names = deps['names']
    elbow_id, hand_id = (names.index(n) for n in ('RArm1', 'RHand'))
    elbow, hand = (skeleton['joint_nodes'][j] for j in (elbow_id, hand_id))
    parent = skeleton['nodes'][elbow]['parent']
    cols = slice(3*elbow_id,3*elbow_id+3)

    def geometry(motion):
        return fk((motion[:,:141].astype(np.float64)*std+mean).reshape(60,47,3),skeleton)

    arrays = {k:v.astype(np.float32) for k,v in (('v1023',base),('v1007',ref))}
    pair.require(all(pair.array_hash(v)==native_result['native_array_hashes'][k] for k,v in arrays.items()),
                 'Exact matched float32 controls')
    _, world, points = geometry(base)
    _, rounded_world, rounded_points = geometry(arrays['v1023'])
    reference = geometry(ref)[2][:,hand]
    reference32 = geometry(arrays['v1007'])[2][:,hand]
    radial = points[frame,hand]-points[frame,elbow]
    length = float(np.linalg.norm(radial))
    axis = radial/length
    shift = np.asarray(previous['replay']['wrist_shift_m'])
    tangent = shift-axis*(axis@shift)
    direction = tangent/np.linalg.norm(tangent)
    cap = reach.ARC_CAP
    pair.require(0<cap/length<np.pi/2, 'Frozen short arc')

    def delta(s):
        theta = s/length
        return length*np.sin(theta)*direction - 2*np.sin(theta/2)**2*radial

    pair.require(np.max(np.abs(delta(reach.prior.STEP_M)-shift))<1e-12 and
                 np.max(np.abs(delta(reach_result['replay']['arc_step_m'])-reach_result['replay']['shift_m']))<1e-12,
                 'Exact v1031 and v1032 arc checks')
    # The edited forearm's rotation is decoded from principal axis-angle.
    # Outside frame 46 the exact and rounded tracks equal their respective v1023 tracks.
    # Exponential-map perturbation bounds the induced rotation by the rotvec rounding.
    u = np.finfo(np.float32).eps/2
    rotvec_error = float(np.linalg.norm(u*(np.pi+np.abs(mean[cols]))+np.finfo(np.float32).tiny*std[cols]))
    parent_error = float(np.linalg.norm(rounded_world[frame,parent]-world[frame,parent],ord=2))
    elbow_error = float(np.linalg.norm(rounded_points[frame,elbow]-points[frame,elbow]))
    edited_frame_error = elbow_error+length*(parent_error+rotvec_error)
    rounding = rounded_points[:,hand]-points[:,hand]
    rounding[frame] = 0
    pulse = np.zeros(60)
    pulse[frame] = 1
    rows = {}
    for n,count in ((2,52),(3,48)):
        support = deps['support']('cold_start',n)
        mask = support['masks']['interior'].numpy()
        pair.require(mask.sum()==count, 'Frozen derivative support')

        def diff(x):
            return np.diff(x,n=n,axis=0)[mask]/metric.DT**n

        def energy(x):
            return float(np.square(x).sum()/count)

        stencil = diff(pulse)
        track = points[:,hand]
        derivative = diff(track)
        g = 2*stencil@derivative/count
        q = float(stencil@stencil/count)
        b = length*float(g@direction)
        c = 2*q*length**2-float(g@radial)
        # E(s)=E(0)+b sin(s/L)+c (1-cos(s/L)).
        monotone_upper = (b*np.cos(cap/length)+max(0.,c)*np.sin(cap/length))/length
        pair.require(b<0 and monotone_upper<-OUTWARD, 'Strict descent over the full frozen arc')

        def at(s):
            theta = s/length
            return energy(derivative)+b*np.sin(theta)+2*c*np.sin(theta/2)**2

        reached = reach_result['replay']['arc_step_m']
        ref_rms = np.sqrt(energy(diff(reference)))
        ref_native_rms = np.sqrt(energy(diff(reference32)))
        pair.require(abs(np.sqrt(at(reached))-ref_rms-reach_result['replay']['costs']['v1007'][str(n)]['wrist'])<1e-10,
                     'Exact v1032 threshold parity')
        end = at(cap)
        shifted = track.copy()
        shifted[frame] += delta(cap)
        pair.require(abs(end-energy(diff(shifted)))<1e-9, 'Exact endpoint energy replay')
        minimum = np.sqrt(end)
        rms_storage_bound = float(np.sqrt(energy(diff(rounding)))+
                                  np.linalg.norm(stencil)*edited_frame_error/np.sqrt(count)+OUTWARD)
        rows[str(n)] = dict(count=count,b=b,c=c,monotone_derivative_upper=float(monotone_upper),
            endpoint_energy=end,minimum_rms=float(minimum),reference_rms=float(ref_rms),
            float64_gap_lower=float(minimum-ref_rms-OUTWARD),
            float32_reference_rms=float(ref_native_rms),float32_storage_error_upper=rms_storage_bound,
            float32_gap_lower=float(minimum-ref_native_rms-rms_storage_bound-OUTWARD))
    impossible = any(row['float64_gap_lower']>0 for row in rows.values())
    pair.require(impossible, 'Threshold reachable: require a frozen candidate cost replay before publication')
    return dict(outcome='JOINT_THRESHOLD_OUTSIDE_ARC',arc_cap_m=cap,forearm_length_m=length,
                thresholds=rows,edited_frame_rounding_upper_m=edited_frame_error,
                base_candidate_rms_storage_rounding='BOUNDED',candidate_fk_replays=0)


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    from utils import c010_arm_screen_metrics as metric
    from assets import c010_e9_terminal_warm_window_owner as owner

    state=reach.prior.joint.read(SOURCE)
    pair.require(pair.file_hash(direct.audit.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Exact live unit')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=direct.audit.admission.digest(SOURCE),
        implementation=direct.audit.admission.digest(Path(__file__)),case='04000/1234',
        hypothesis='The frozen arc cannot reach both v1007 wrist D2 and D3 RMS thresholds.',
        controls='Exact v1023 base and v1007 reference, v1031 direction, frame 46, 52 D2 and 48 D3 endpoints.',
        arc_cap_m=reach.ARC_CAP,paired_rms_allowance=OUTWARD,
        resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT,new_searches=0),
        quality='Analytic endpoint and uniform matched float32 storage bound. No new motion if either threshold is excluded.',
        stop='Preserve claim and STOP on provenance, support, monotonicity, parity, RNG or time failure.',
        recovery='Reuse existing result or STOP. If thresholds are reached, audit one frozen candidate before publication.',
        **direct.COUNTS))
    try:
        deps=metric._dependencies()
        torch=deps['torch']
        rng=torch.get_rng_state()
        v1032=med.bound_json(state['source_state'])
        v1031=med.bound_json(v1032['source_state'])
        anchor=state
        for _ in range(9):
            anchor=med.bound_json(anchor['source_state'])
        result=analyze(direct.load(anchor,metric,deps),med.bound_json(v1031['result']),
                       med.bound_json(v1032['result']),med.bound_json(state['result']),metric,deps)
        elapsed=time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_D2_D3_ARC_THRESHOLD',
            seconds=round(elapsed,3),naturalness='UNKNOWN',coordination='UNKNOWN',contact='UNKNOWN',
            original_neural_final_rng_flags='UNKNOWN_PRESERVED',**result,**direct.COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__=='__main__':
    main()
