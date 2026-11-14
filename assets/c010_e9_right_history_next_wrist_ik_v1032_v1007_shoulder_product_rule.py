"""Identify shoulder rotation terms in wrist derivatives by a discrete product rule."""

import math
import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_capped_direct_v1007_cost as direct

ROOT = direct.audit.ROOT
pair, med, joint = direct.pair, direct.med, direct.joint
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_v1032_v1007_shoulder_rotation_gain_control_LOCAL_20261113_v1/final_state.json'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_v1032_v1007_shoulder_product_rule_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_V1032_V1007_SHOULDER_PRODUCT_RULE'
LIMIT = 45


def analyze(inputs, frozen, prior, metric, deps):
    ref, base, (mean, _, std), skeleton, *_ = inputs
    np, fk = deps['np'], deps['fk']
    arm = deps['groups'](deps['names'])[0]['right_arm']
    root, wrist = (skeleton['joint_nodes'][j] for j in (arm[1],arm[-1]))
    parent = skeleton['nodes'][root]['parent']
    edit = base.copy()
    cols = [3*j+k for j in arm[-2:] for k in range(3)]
    edit[46,cols] = frozen['normalized_edit']
    pair.require(pair.array_hash(edit)==frozen['prediction_sha256'], 'Exact v1032 candidate')
    motions = {k:v.astype(np.float32) for k,v in (('v1007',ref),('v1032',edit))}
    hashes = {k:pair.array_hash(v) for k,v in motions.items()}
    pair.require(hashes==prior['prediction_hashes'] and
                 np.array_equal(motions['v1007'][:,141:],motions['v1032'][:,141:]),
                 'Exact matched storage and face')

    def geometry(m):
        raw = (m[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
        return fk(raw,skeleton)[1:]

    rw,pw = geometry(motions['v1007'])
    re,pe = geometry(motions['v1032'])
    R = rw[:,parent]
    t = pw[:,root]
    pair.require(np.array_equal(R,re[:,parent]) and np.array_equal(t,pe[:,root]),
                 'Exact common shoulder rotation and root')
    tracks = np.stack((pw[:,wrist],pe[:,wrist]))-t
    u = np.einsum('ati,tij->atj',tracks,R)
    pair.require(np.max(np.abs(np.einsum('tij,atj->ati',R,u)-tracks))<1e-12,'Exact local/world reconstruction')

    rows = {}
    for order,count in ((2,52),(3,48)):
        support = deps['support']('cold_start',order)
        inner,seam = (support['masks'][k].numpy() for k in ('interior','seam'))
        ends = support['endpoints'].numpy()[inner]
        pair.require(len(ends)==count,'Original derivative support')
        terms = []
        for k in range(order+1):
            matrices = np.diff(R,n=k,axis=0)[order-k:]
            vectors = np.diff(u,n=order-k,axis=1)[:,:60-order]
            terms.append(math.comb(order,k)*np.einsum('tij,atj->ati',matrices,vectors)/metric.DT**order)
        full = np.diff(tracks,n=order,axis=1)/metric.DT**order
        max_residual = float(np.max(np.abs(sum(terms)-full)))
        pair.require(max_residual<1e-9 and all(np.array_equal(v[0,seam],v[1,seam]) for v in terms),
                     'Discrete product rule and matched seams')
        terms = [v[:,inner] for v in terms]

        def square(v):
            return np.square(v).sum(axis=-1)

        def gap(v):
            e = square(v)
            return e[1]-e[0]

        def cell(selected):
            v = sum(terms[i] for i in selected)
            e = square(v)
            a,b = np.sqrt(e.mean(axis=1))
            return dict(orders=list(selected),energy_gap=float(gap(v).sum()),rms_gap=float(b-a),
                        v1007_rms=float(a),v1032_rms=float(b))

        options = {
            'base':cell((0,)),
            'base_plus_first':cell((0,1)),
            'base_plus_higher':cell((0,*range(2,order+1))),
            'full':cell(tuple(range(order+1))),
        }
        old = prior['results'][str(order)]
        for name,gain in (('base','0.0'),('full','1.0')):
            pair.require(abs(options[name]['energy_gap']-old[gain]['energy_gap'])<1e-8 and
                         abs(options[name]['rms_gap']-old[gain]['rms_gap'])<1e-10,'Exact v1038 endpoint parity')

        parts = {f'self_{i}':gap(v) for i,v in enumerate(terms)}
        for i,a in enumerate(terms):
            for j in range(i+1,len(terms)):
                b = terms[j]
                parts[f'cross_{i}_{j}'] = 2*((a[1]*b[1]).sum(-1)-(a[0]*b[0]).sum(-1))
        residual = float(np.max(np.abs(sum(parts.values())-gap(full[:,inner]))))
        pair.require(residual<1e-8,'All pairwise energy terms close')
        rows[str(order)] = dict(count=count,controls=options,
            energy_sums={k:float(v.sum()) for k,v in parts.items()},
            vector_closure_max=max_residual,energy_closure_max=residual,
            endpoint_terms=[dict(endpoint=int(t),**{k:float(v[j]) for k,v in parts.items()})
                            for j,t in enumerate(ends)])
    flips = {k:v['controls']['base_plus_first']['rms_gap']>0 for k,v in rows.items()}
    return dict(results=rows,prediction_hashes=hashes,first_order_sufficient=flips,
                hypothesis_supported=all(flips.values()),common_shoulder=True,fixed_face=True,fixed_seams=True)


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from utils import c010_arm_screen_metrics as metric
    from assets import c010_e9_terminal_warm_window_owner as owner

    state = joint.read(SOURCE)
    pair.require(pair.file_hash(direct.audit.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Current unit and no active run')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=direct.audit.admission.digest(SOURCE),
        implementation=direct.audit.admission.digest(Path(__file__)),case='04000/1234',
        hypothesis='Adding only the first rotation-difference term reverses both wrist D2 and D3 rankings.',
        controls='Matched float32 pair, common shoulder rotation, no root translation, exact original supports.',
        algebra='Order k term: choose(n,k) times forward kth rotation difference at t-k times local (n-k)th difference starting at t-n.',
        cells=['base','base_plus_first','base_plus_higher','full'],
        resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT,new_candidates=0),
        stop='Keep claim and STOP on binding, support, parity, closure, finite, RNG or time failure.',
        recovery='Use the existing result or STOP.',**direct.COUNTS))
    try:
        deps = metric._dependencies()
        torch = deps['torch']
        rng = torch.get_rng_state()
        anchor = state
        for _ in range(14):
            anchor = med.bound_json(anchor['source_state'])
        v1032 = state
        for _ in range(6):
            v1032 = med.bound_json(v1032['source_state'])
        result = analyze(direct.load(anchor,metric,deps),med.bound_json(v1032['result'])['replay'],
                         med.bound_json(state['result']),metric,deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_V1032_V1007_SHOULDER_PRODUCT_RULE',
            seconds=round(elapsed,3),actual_coordination='UNKNOWN',naturalness='UNKNOWN',contact='UNKNOWN',
            original_neural_final_rng_flags='UNKNOWN_PRESERVED',**result,**direct.COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__=='__main__':
    main()
