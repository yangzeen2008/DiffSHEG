"""Decompose matched wrist derivative gaps under shared shoulder motion."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_capped_direct_v1007_cost as direct

ROOT = direct.audit.ROOT
pair, med, joint = direct.pair, direct.med, direct.joint
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_two_frame_wrist_derivative_leverage_LOCAL_20261113_v1/final_state.json'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_v1032_v1007_parent_frame_d2_d3_decomposition_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_V1032_V1007_PARENT_FRAME_D2_D3_DECOMPOSITION'
LIMIT = 45
TOL = 1e-8


def analyze(inputs, frozen, native, metric, deps):
    ref, base, (mean, _, std), skeleton, *_ = inputs
    np, fk = deps['np'], deps['fk']
    arm = deps['groups'](deps['names'])[0]['right_arm']
    root, hand = [skeleton['joint_nodes'][j] for j in (arm[1],arm[3])]
    parent = skeleton['nodes'][root]['parent']
    edit = base.copy()
    cols = [3*j+k for j in arm[-2:] for k in range(3)]
    edit[46,cols] = frozen['normalized_edit']
    pair.require(pair.array_hash(edit)==frozen['prediction_sha256'],'Exact v1032 before storage')
    motions = {k:v.astype(np.float32) for k,v in (('v1007',ref),('v1032',edit))}
    hashes = {k:pair.array_hash(v) for k,v in motions.items()}
    pair.require(all(h==native['native_array_hashes'][k] for k,h in hashes.items()) and
                 np.array_equal(motions['v1007'][:,141:],motions['v1032'][:,141:]),
                 'Exact v1033 storage and shared face')

    def geometry(m):
        raw = (m[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
        return fk(raw,skeleton)[1:]

    ra, pa = geometry(motions['v1007'])
    rb, pb = geometry(motions['v1032'])
    R = ra[:,parent]
    t = pa[:,root]
    pair.require(np.array_equal(R,rb[:,parent]) and np.array_equal(t,pb[:,root]),
                 'Exactly shared time-varying shoulder rotation and root translation')
    w = np.stack((pa[:,hand],pb[:,hand]))
    v = w-t
    local = np.einsum('ati,tij->atj',v,R)
    pair.require(np.max(np.abs(np.einsum('ati,tji->atj',local,R)-v))<1e-12,'Coordinate reconstruction')
    results = {}
    for n,count in ((2,52),(3,48)):
        support = deps['support']('cold_start',n)
        mask = support['masks']['interior'].numpy()
        seam = support['masks']['seam'].numpy()
        ends = support['endpoints'].numpy()[mask]
        pair.require(len(ends)==count,'Original segment support')

        def diff(x):
            return np.diff(x,n=n,axis=-2)/metric.DT**n

        def energy(x):
            return np.square(x).sum(axis=-1)

        wd, vd, ld = (diff(x)[:,mask] for x in (w,v,local))
        td = diff(t)[mask]
        # Bring the local derivative to world axes with the common endpoint rotation.
        # The difference to the world-oriented root-relative derivative is the
        # within-stencil effect of time-varying rotation.
        fixed = np.einsum('ati,tji->atj',ld,R[ends])
        moving = vd-fixed
        translation = 2*np.einsum('ti,ti->t',td,vd[1]-vd[0])
        rotation_self = energy(moving[1])-energy(moving[0])
        rotation_cross = 2*((fixed[1]*moving[1]).sum(-1)-(fixed[0]*moving[0]).sum(-1))
        gaps = {k:energy(x[1])-energy(x[0]) for k,x in (('world',wd),('relative',vd),('rotating',ld))}
        closure = (gaps['world']-gaps['relative']-translation,
                   gaps['relative']-gaps['rotating']-rotation_self-rotation_cross)
        pair.require(max(float(np.max(np.abs(x))) for x in closure)<TOL,
                     'Both derivative energy identities close at every endpoint')
        pair.require(all(np.array_equal(diff(x)[0,seam],diff(x)[1,seam]) for x in (w,v,local)),
                     'Exact paired seams in all coordinate systems')
        rms = {}
        for k,x in (('world',wd),('relative',vd),('rotating',ld)):
            a,b = np.sqrt(energy(x).mean(axis=1))
            rms[k] = dict(v1007=float(a),v1032=float(b),gap=float(b-a))
        expect = native['modes']['float32']['costs']['v1007']['cartesian'][str(n)]['wrist']
        pair.require(abs(rms['world']['gap']-expect)<1e-10,'Exact v1033 world RMS difference')
        affected = np.any(wd[1]!=wd[0],axis=-1)
        parts = dict(**gaps,root_translation_cross=translation,shoulder_rotation_self=rotation_self,
                     shoulder_rotation_cross=rotation_cross)
        results[str(n)] = dict(count=count,rms=rms,energy_sums={k:float(x.sum()) for k,x in parts.items()},
            closure_max=[float(np.max(np.abs(x))) for x in closure],
            changed_endpoints=ends[affected].tolist(),
            endpoint_rows=[dict(endpoint=int(t),**{k:float(x[i]) for k,x in parts.items()})
                           for i,t in enumerate(ends)])
    return dict(prediction_hashes=hashes,results=results,common_root_and_rotation=True,fixed_face=True,fixed_seams=True,
        hypothesis_supported=all(row['rms'][k]['gap']>0 for row in results.values() for k in ('relative','rotating')))


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from utils import c010_arm_screen_metrics as metric
    from assets import c010_e9_terminal_warm_window_owner as owner

    state = joint.read(SOURCE)
    pair.require(pair.file_hash(direct.audit.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(),
                 'Exact current unit and no active model')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=direct.audit.admission.digest(SOURCE),
        implementation=direct.audit.admission.digest(Path(__file__)),case='04000/1234',
        hypothesis='The positive v1032-minus-v1007 D2 and D3 RMS differences survive both removal of common translation and expression in the rotating shoulder frame.',
        controls='Exact v1033 matched float32 arrays; 52 and 48 original interior endpoints; exact common shoulder and root.',
        decomposition='World-minus-root-relative energy is the shared translation cross term. Root-relative-minus-rotating energy decomposes into time-varying rotation self and cross terms after aligning at the endpoint orientation.',
        resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT,new_candidates=0),
        stop='Preserve claim and STOP on hash, support, closure, finite, RNG or time failure.',
        recovery='Continue from existing result or STOP.',**direct.COUNTS))
    try:
        deps = metric._dependencies()
        torch = deps['torch']
        rng = torch.get_rng_state()
        v1035 = med.bound_json(state['source_state'])
        v1034 = med.bound_json(v1035['source_state'])
        v1033 = med.bound_json(v1034['source_state'])
        v1032 = med.bound_json(v1033['source_state'])
        anchor = v1032
        for _ in range(8):
            anchor = med.bound_json(anchor['source_state'])
        result = analyze(direct.load(anchor,metric,deps),med.bound_json(v1032['result'])['replay'],
                         med.bound_json(v1033['result']),metric,deps)
        elapsed = time.monotonic()-started
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_V1032_V1007_PARENT_FRAME_D2_D3_DECOMPOSITION',
            seconds=round(elapsed,3),coordination='UNKNOWN',naturalness='UNKNOWN',contact='UNKNOWN',
            original_neural_final_rng_flags='UNKNOWN_PRESERVED',**result,**direct.COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__=='__main__':
    main()
