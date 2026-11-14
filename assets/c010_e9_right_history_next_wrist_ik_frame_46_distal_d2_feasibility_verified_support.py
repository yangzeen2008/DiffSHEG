"""Bound the common-matrix relaxation for single-frame distal acceleration."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_forearm_hand_orientation_lock as lock

prior, pair, med = lock.prior, lock.pair, lock.med
OUT = lock.base.ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_distal_d2_feasibility_LOCAL_20261113_v3'
SOURCE = lock.OUT / 'final_state.json'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_DISTAL_D2_FEASIBILITY'
LIMIT = 45
MAXITER = 160
SCALE = .003
ALLOWANCE = 1e-9
COUNTS = lock.proximal.COUNTS


def bound(fixed, linear, design, quadratic, np):
    from scipy.optimize import minimize

    # q_i = k ||d_i||虏 + b_i路d_i, d_i = t_i + L_i y.
    def evaluate(weights):
        factors = np.sqrt(np.maximum(weights, 0))
        shifted = fixed + linear/(2*quadratic)
        matrix = (factors[:, None, None]*design).reshape(-1,9)
        rhs = -(factors[:, None]*shifted).ravel()
        witness, _, _, _ = np.linalg.lstsq(matrix,rhs,rcond=None)
        displacements = fixed + design@witness
        q = quadratic*np.square(displacements).sum(axis=1) + (linear*displacements).sum(axis=1)
        return witness, displacements, q

    n = len(fixed)

    def objective(w):
        _, _, q = evaluate(w)
        return -float(w@q), -q

    initial = np.full(n,1/n)
    opt = minimize(objective,initial,jac=True,method='SLSQP',bounds=[(1e-10,1.)]*n,
        constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda _:np.ones(n))],
        options=dict(maxiter=MAXITER,ftol=1e-12))
    choices = [initial]
    if np.isfinite(opt.x).all() and np.maximum(opt.x,0).sum()>0:
        weights = np.maximum(opt.x,0)
        choices.append(weights/weights.sum())
    certs = []
    for w in choices:
        y, displacement, q = evaluate(w)
        gradient = np.einsum('n,nij,ni->j',w,design,2*quadratic*displacement+linear)
        # Every proper rotation Q has entries in [-1,1]; y = (Q-I)/SCALE.
        lower = (-np.ones((3,3))-np.eye(3)).ravel()/SCALE
        upper = (np.ones((3,3))-np.eye(3)).ravel()/SCALE
        tangent_at_box_min = np.minimum(gradient*(lower-y),gradient*(upper-y)).sum()
        verified = float(w@q+tangent_at_box_min-ALLOWANCE)
        certs.append(dict(weights=w.tolist(),anchor=y.tolist(),node_energy_delta=q.tolist(),
            weighted_at_anchor=float(w@q),gradient=gradient.tolist(),box_tangent_lower=verified,
            maximum_node_energy_delta=float(q.max()),common_matrix_relaxation_witness=bool(q.max()<=-ALLOWANCE)))
    return dict(certificate=max(certs,key=lambda c:c['box_tangent_lower']),
                optimizer=dict(success=bool(opt.success),status=int(opt.status),iterations=int(opt.nit)),
                tested_certificates=certs)


def analyze(first, second, stats, skeleton, last, metric, deps):
    np, fk = deps['np'], deps['fk']
    mean, _, std = stats
    names = deps['names']
    frame = lock.FRAME
    elbow_id, wrist_id = (names.index(name) for name in ('RArm1','RHand'))
    wrist = skeleton['joint_nodes'][wrist_id]
    elbow = skeleton['joint_nodes'][elbow_id]
    elbow_cols, wrist_cols = [slice(3*j,3*j+3) for j in (elbow_id,wrist_id)]
    forearm = first.copy()
    forearm[frame,elbow_cols] = second[frame,elbow_cols]
    locked = forearm.copy()
    locked[frame,wrist_cols] = last['locked_hand_normalized']
    motions = dict(v973=first,forearm=forearm,locked=locked)
    pair.require({k:pair.array_hash(v) for k,v in motions.items()}==last['prediction_hashes'],
                 'Exact v1019 predictions')
    world, positions = {}, {}
    for key, motion in motions.items():
        _, world[key], positions[key] = fk((motion[:,:141]*std+mean).reshape(60,47,3),skeleton)
    pair.require(np.array_equal(positions['forearm'][:,[wrist,elbow]],positions['locked'][:,[wrist,elbow]]) and
                 np.array_equal(positions['v973'][:,elbow],positions['locked'][:,elbow]) and
                 np.array_equal(first[:,141:],locked[:,141:]), 'Fixed wrist, elbow and face controls')
    descendants = {wrist}
    for idx,node in enumerate(skeleton['nodes']):
        if node['parent'] in descendants:
            descendants.add(idx)
    fingers = sorted(descendants-{wrist})
    pair.require([skeleton['nodes'][i]['name'] for i in fingers]==last['descendant_names'],
                 'Exact published descendant order')
    support = deps['support']('cold_start',2)
    mask = support['masks']['interior'].numpy()
    base = positions['v973'][:,fingers]
    base_d2 = np.diff(base,n=2,axis=0)[mask]/metric.DT**2
    pulse = np.zeros(len(base))
    pulse[frame]=1
    stencil = np.diff(pulse,n=2)[mask]/metric.DT**2
    endpoint = support['endpoints'].numpy()[mask][stencil!=0]
    pair.require(len(stencil)==52 and endpoint.tolist()==[46,47,48], 'Exact D2 support and stencil')
    # World offsets rotate together because all descendant local rotations are fixed.
    offsets = base[frame]-positions['v973'][frame,wrist]
    shift = positions['locked'][frame,wrist]-positions['v973'][frame,wrist]
    fixed = np.broadcast_to(shift,offsets.shape)
    linear = 2*np.einsum('s,sni->ni',stencil,base_d2)/len(stencil)
    quadratic = float(stencil@stencil/len(stencil))
    design = (np.eye(3)[None,:,:,None]*offsets[:,None,None,:]).reshape(len(fingers),3,9)*SCALE
    parity = {}
    baseline_rms = np.sqrt(np.square(base_d2).sum(axis=2).mean(axis=0))
    for key in ('forearm','locked'):
        q = world[key][frame,wrist] @ world['v973'][frame,wrist].T
        y = (q-np.eye(3)).ravel()/SCALE
        displacement = fixed + design@y
        actual = positions[key][:,fingers]-base
        pair.require(np.max(np.abs(actual[frame]-displacement))<=1e-12 and
                     np.max(np.abs(np.delete(actual,frame,axis=0)))<=1e-12, 'Rigid displacement parity')
        modeled = quadratic*np.square(displacement).sum(axis=1)+(linear*displacement).sum(axis=1)
        direct = np.diff(positions[key][:,fingers],n=2,axis=0)[mask]/metric.DT**2
        measured = np.square(direct).sum(axis=2).mean(axis=0)-np.square(baseline_rms)
        rms_delta = np.sqrt(np.square(baseline_rms)+modeled)-baseline_rms
        old = last['derivative_costs']['2'][key]['finger_rms_delta']
        pair.require(np.allclose(modeled,measured,atol=1e-9,rtol=0) and
                     np.allclose(rms_delta,old,atol=1e-10,rtol=0),'Exact v1019 D2 parity')
        parity[key] = dict(max_energy_error=float(np.max(np.abs(modeled-measured))),
                           max_rms_error=float(np.max(np.abs(rms_delta-old))))
    result = bound(fixed,linear,design,quadratic,np)
    cert = result['certificate']
    pair.require(np.isfinite(cert['box_tangent_lower']) and min(cert['weights'])>=0 and
                 abs(sum(cert['weights'])-1)<1e-12, 'Finite convex certificate')
    result.update(parity=parity,d2_count=len(stencil),affected_endpoints=endpoint.tolist(),
        wrist_shift_m=shift.tolist(),descendant_names=last['descendant_names'],offsets=offsets.tolist(),
        linear=linear.tolist(),quadratic=quadratic,scale=SCALE,outward_allowance=ALLOWANCE,
        original_so3_infeasible=cert['box_tangent_lower']>0)
    return result


def main():
    start = time.monotonic()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    from utils import c010_arm_screen_metrics as metric
    from assets import c010_e9_terminal_warm_window_owner as owner

    state=prior.joint.read(SOURCE)
    pair.require(pair.file_hash(prior.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Current unit and no active model')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=prior.admission.digest(SOURCE),
        implementation=prior.admission.digest(Path(__file__)),
        first_stop=prior.admission.digest(lock.base.ROOT/'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_distal_d2_feasibility_LOCAL_20261113_v1/STOP.json'),
        second_stop=prior.admission.digest(lock.base.ROOT/'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_distal_d2_feasibility_LOCAL_20261113_v2/STOP.json'),case='04000/1234',frame=lock.FRAME,
        controls='Same v973 and v1019 forearm trajectory, same fixed distal local rotations, 28 descendants and full D2 support. Reproduce fixed-hand-local and world-lock controls.',
        hypothesis='No common hand orientation at frame 46 simultaneously avoids D2 energy increases in all 28 distal nodes.',
        relaxation='Replace the common proper rotation by a free matrix, with entry bounds implied by any rotation for the certificate.',
        pass_criterion='Positive outward nonnegative weighted quadratic tangent lower bound over the box. Otherwise SO(3) remains unknown.',
        resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT,optimizer_max_iterations=MAXITER),
        preserved='Fixed wrist amplitude, wrist D1-D3, elbow, face, seams and coordination proxies. Other measured costs from v1019 retained. No new quality score.',
        stop='Binding, parity, support, finite certificate, RNG or time failure; keep claim and STOP.',
        recovery='Resume from existing result or STOP, never launch a duplicate.',**COUNTS))
    try:
        last=med.bound_json(state['result'])
        v1018=med.bound_json(state['source_state'])
        v1017=med.bound_json(v1018['source_state'])
        deps=metric._dependencies()
        torch=deps['torch']
        rng=torch.get_rng_state()
        *inputs,_=lock.base.load_inputs(med.bound_json(v1017['source_state']),metric,deps)
        result=analyze(*inputs[:4],last,metric,deps)
        elapsed=time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded CPU with unchanged RNG')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_DISTAL_D2_FEASIBILITY',
            hypothesis_supported=result['original_so3_infeasible'],seconds=round(elapsed,3),
            naturalness='UNKNOWN',coordination='UNKNOWN',contact='UNKNOWN',exact_transfer='UNKNOWN',
            original_neural_final_rng_flags='UNKNOWN_PRESERVED',**result,**COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__ == '__main__':
    main()
