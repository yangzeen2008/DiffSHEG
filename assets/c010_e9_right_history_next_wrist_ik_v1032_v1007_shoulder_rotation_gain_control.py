"""Vary common shoulder rotation for two fixed wrist trajectories."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_capped_direct_v1007_cost as direct

ROOT = direct.audit.ROOT
pair, med, joint = direct.pair, direct.med, direct.joint
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_v1032_v1007_parent_frame_d2_d3_decomposition_LOCAL_20261113_v1/final_state.json'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_v1032_v1007_shoulder_rotation_gain_control_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_V1032_V1007_SHOULDER_ROTATION_GAIN_CONTROL'
GAINS = (0.0, 0.5, 1.0)
ANCHOR = 40
LIMIT = 45


def analyze(inputs, frozen, previous, metric, deps):
    ref, base, (mean, _, std), skeleton, *_ = inputs
    np, fk, rotation = (deps[k] for k in ('np','fk','Rotation'))
    arm = deps['groups'](deps['names'])[0]['right_arm']
    root, wrist = (skeleton['joint_nodes'][j] for j in (arm[1],arm[-1]))
    parent = skeleton['nodes'][root]['parent']
    edit = base.copy()
    cols = [3*j+k for j in arm[-2:] for k in range(3)]
    edit[46,cols] = frozen['normalized_edit']
    pair.require(pair.array_hash(edit)==frozen['prediction_sha256'],'Exact v1032 before storage')
    native = {k:v.astype(np.float32) for k,v in (('v1007',ref),('v1032',edit))}
    hashes = {k:pair.array_hash(v) for k,v in native.items()}
    pair.require(hashes==previous['prediction_hashes'] and
                 np.array_equal(native['v1007'][:,141:],native['v1032'][:,141:]),'Exact stored pair and common face')

    def geometry(m):
        return fk((m[:,:141].astype(np.float64)*std+mean).reshape(60,47,3),skeleton)[1:]

    ra,pa = geometry(native['v1007'])
    rb,pb = geometry(native['v1032'])
    R = ra[:,parent]
    t = pa[:,root]
    pair.require(np.array_equal(R,rb[:,parent]) and np.array_equal(t,pb[:,root]),
                 'Exact common shoulder rotation and root')
    w = np.stack((pa[:,wrist],pb[:,wrist]))
    u = np.einsum('ati,tij->atj',w-t,R)
    fixed = R[ANCHOR]
    log = rotation.from_matrix(fixed.T@R).as_rotvec()
    tracks = {}
    rotations = {}
    for gain in GAINS:
        turn = fixed@rotation.from_rotvec(gain*log).as_matrix()
        rotations[gain] = turn
        tracks[gain] = np.einsum('tij,atj->ati',turn,u)
    pair.require(np.max(np.abs(rotations[1.0]-R))<1e-12 and
                 np.max(np.abs(tracks[1.0]-(w-t)))<1e-12,'Full rotation restores root-relative tracks')

    output = {}
    for n,count in ((2,52),(3,48)):
        support = deps['support']('cold_start',n)
        inner, seam = (support['masks'][k].numpy() for k in ('interior','seam'))
        ends = support['endpoints'].numpy()[inner]
        pair.require(len(ends)==count,'Original derivative support')

        def diff(x):
            return np.diff(x,n=n,axis=1)/metric.DT**n

        def energy(x):
            return np.square(x).sum(axis=-1)

        local = diff(u)[:,inner]
        local_gap = energy(local[1])-energy(local[0])
        controls = {}
        for gain in GAINS:
            d = diff(tracks[gain])
            pair.require(np.array_equal(d[0,seam],d[1,seam]),'Exact paired seam derivatives')
            d = d[:,inner]
            f = np.einsum('tij,atj->ati',rotations[gain][ends],local)
            motion = d-f
            self_term = energy(motion[1])-energy(motion[0])
            cross = 2*((f[1]*motion[1]).sum(-1)-(f[0]*motion[0]).sum(-1))
            gap = energy(d[1])-energy(d[0])
            residual = float(np.max(np.abs(gap-local_gap-self_term-cross)))
            pair.require(residual<1e-8,'Exact endpoint rotation-energy decomposition')
            rms = np.sqrt(energy(d).mean(axis=1))
            controls[str(gain)] = dict(v1007=float(rms[0]),v1032=float(rms[1]),rms_gap=float(rms[1]-rms[0]),
                energy_gap=float(gap.sum()),self_sum=float(self_term.sum()),cross_sum=float(cross.sum()),
                closure_max=residual,endpoint_rows=[dict(endpoint=int(t),energy_gap=float(gap[j]),
                self_term=float(self_term[j]),cross_term=float(cross[j]))
                for j,t in enumerate(ends) if t in previous['results'][str(n)]['changed_endpoints']])
        earlier = previous['results'][str(n)]
        for g,k in (('0.0','rotating'),('1.0','relative')):
            pair.require(abs(controls[g]['rms_gap']-earlier['rms'][k]['gap'])<1e-10 and
                         abs(controls[g]['energy_gap']-earlier['energy_sums'][k])<1e-8,
                         'Exact v1037 endpoints of gain path')
        output[str(n)] = controls
    half = {k:rows['0.5']['rms_gap']>0 for k,rows in output.items()}
    return dict(results=output,prediction_hashes=hashes,half_gain_reverses=half,
                hypothesis_supported=all(half.values()),max_shoulder_rotation_rad=float(np.linalg.norm(log,axis=1).max()),
                fixed_face=True,fixed_local_wrist=True,fixed_seams=True)


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from utils import c010_arm_screen_metrics as metric
    from assets import c010_e9_terminal_warm_window_owner as owner

    state=joint.read(SOURCE)
    pair.require(pair.file_hash(direct.audit.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Current unit and no active model')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=direct.audit.admission.digest(SOURCE),
        implementation=direct.audit.admission.digest(Path(__file__)),case='04000/1234',
        hypothesis='Half of the observed common shoulder rotation suffices to reverse both local wrist D2 and D3 rankings.',
        controls='Exact matched float32 pair, fixed local wrist tracks, removed root translation, original 52/48 supports.',
        gains=list(GAINS),anchor_frame=ANCHOR,resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT,new_candidates=0),
        stop='Keep claim and STOP on binding, orientation, support, closure, RNG or time failure.',
        recovery='Continue from existing result or STOP.',**direct.COUNTS))
    try:
        deps=metric._dependencies()
        torch=deps['torch']
        rng=torch.get_rng_state()
        anchor=state
        for _ in range(13):
            anchor=med.bound_json(anchor['source_state'])
        v1032=state
        for _ in range(5):
            v1032=med.bound_json(v1032['source_state'])
        result=analyze(direct.load(anchor,metric,deps),med.bound_json(v1032['result'])['replay'],
                       med.bound_json(state['result']),metric,deps)
        elapsed=time.monotonic()-started
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_V1032_V1007_SHOULDER_ROTATION_GAIN_CONTROL',
            seconds=round(elapsed,3),actual_coordination='UNKNOWN',naturalness='UNKNOWN',contact='UNKNOWN',
            original_neural_final_rng_flags='UNKNOWN_PRESERVED',**result,**direct.COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__=='__main__':
    main()
