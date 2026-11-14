"""Frozen, CPU-only isometric window offsets and endpoint-change decomposition."""
from pathlib import Path
import hashlib, json, runpy, sys, time
import numpy as np
import psutil
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_CPU_isometry_feasibility_20261024'
BASE = ROOT / 'logs/c010_reported_motion_localization_20261022'
ODE = ROOT / 'logs/c010_actual_ODE_trace_20261022'
FOCUS = (0, 12, 25, 37, 49)
SEAMS = (30, 40, 50)
CAP_DEG = 2.0


def read(p): return json.loads(Path(p).read_text('utf8'))
def rms(x): return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))
def bind(p):
    p = Path(p); p = p if p.is_absolute() else ROOT / p
    raw = p.read_bytes()
    return dict(path=p.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
def check(b): assert bind(b['path']) == b, b['path']
def save(name, data):
    with (OUT / name).open('x', encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
def matrix(a): return Rotation.from_rotvec(a.reshape(-1, 3)).as_matrix().reshape(*a.shape[:-1], 3, 3)
def log(r): return Rotation.from_matrix(r.reshape(-1, 3, 3)).as_rotvec().reshape(*r.shape[:-2], 3)
def exp(v): return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(*v.shape[:-1], 3, 3)
def transpose(r): return np.swapaxes(r, -1, -2)


def offset_window(raw, b, arms):
    """One constant left SO(3) offset per arm joint, all ten free frames."""
    r = matrix(raw)
    target = r[b-1, arms] @ transpose(r[b-2, arms]) @ r[b-1, arms]
    desired = log(target @ transpose(r[b, arms]))
    norms = np.linalg.norm(desired, axis=-1, keepdims=True)
    applied = desired * np.minimum(1., np.deg2rad(CAP_DEG) / np.maximum(norms, 1e-15))
    result = raw.copy()
    result[b:b+10, arms] = log(exp(applied)[None] @ r[b:b+10, arms])
    assert np.array_equal(result[:b], raw[:b]) and np.array_equal(result[b+10:], raw[b+10:])
    return result, dict(desired_offset_degrees=np.rad2deg(norms[:, 0]).tolist(),
                        applied_offset_degrees=np.rad2deg(np.linalg.norm(applied, axis=-1)).tolist())


def hand_summary(metrics, changed, seams):
    # Additional tail supports include the untouched following frame(s).
    ends = [b+10 for b in seams if b+10 < 60]
    return dict(return_boundaries_frame0=ends)


def main():
    began = time.monotonic(); assert not OUT.exists()
    oldplan = read(ODE / 'execution_plan_v1.json')
    protected = [bind(ROOT / p) for p in ('article/thesis_draft.md', 'article/experiment_results.md',
        'models/flow_matching.py', 'logs/c010_coordination_pretest_protocol_retry1_20261021/protocol_v1.json')]
    prior = read(BASE / 'result_v1.json')
    # Bind all source/media inputs already recorded by the localization run.
    prior_bindings = prior.get('input_bindings', prior.get('bindings', []))
    protected += prior_bindings
    inputs = protected + [bind(ROOT / p) for p in (
        'assets/audit_c010_CPU_isometry_feasibility_v1.py',
        'assets/audit_c010_boundary_repair_feasibility_v1.py',
        'assets/localize_c010_reported_motion_v1.py',
        'assets/verify_c010_matched_history_alternatives_v1.py',
        'logs/c010_reported_motion_localization_20261022/localized_arrays_v1.npz',
        'logs/c010_actual_ODE_trace_20261022/endpoint_estimates_v1.npz',
        'logs/c010_actual_ODE_trace_20261022/next_CPU_feasibility_design_v1.json',
        'logs/c010_actual_ODE_trace_20261022/physical_stage_metrics_v1.json',
        'logs/c010_actual_ODE_trace_20261022/execution_plan_v1.json')]
    for group in oldplan['groups']:
        inputs.append(bind(ROOT / group['bank']))
        for seed in oldplan['seeds']:
            for wi in range(4):
                inputs.append(bind(ODE / f'runtime/trace_s{group["source_index"]}_seed{seed}_w{wi}_v1.npz'))
    sources = {}; groups_by_source = {}
    for si, name in ((3, 'Lawrence6'), (5, 'Lawrence108')):
        path = ROOT / f'logs/c010_E9_{name}_two_anchor_20261021/anchor_E1/render_plan_v1.json'
        inputs.append(bind(path)); source = read(path)['source']; sources[si] = source
        names = [source['nodes'][i]['name'] for i in source['joint_nodes']]
        arms = [names.index(n) for n in ('LeftShoulder','LeftArm','LeftForeArm','LeftHand','RightShoulder','RightArm','RightForeArm','RightHand')]
        torso = [names.index(n) for n in ('Spine','Neck','Neck1')]
        groups_by_source[si] = dict(all47=list(range(47)), arms8=arms, torso3=torso,
            fingers36=[i for i in range(47) if i not in arms+torso])
    inputs = list({b['path']: b for b in inputs}.values())
    for b in inputs: check(b)
    OUT.mkdir()
    save('execution_plan_v1.json', dict(status='FROZEN_BEFORE_CANDIDATES_AND_METRICS', input_bindings=inputs,
        sources=[3,5], seeds=[144123,244123], focus_stage_indices0=list(FOCUS), frames=60, fps=15,
        CPU_seconds=240, RSS_limit_bytes=1073741824, STOP_file='STOP.json',
        construction='Each new ten-frame free block receives one constant left rotation per eight arm joints. Desired first pose continues the previous local angular increment: target=R[b-1] R[b-2]^T R[b-1]. Q=target R[b]^T. Shortest rotvec Q capped at exactly2deg per joint, then left-multiplied into every free frame. Other39 joints, published prefix and future outside the block remain bitwise exact. No GT/future fitting, smoothing, optimization or length/radius sweep.',
        count='12 isolated one-window probes plus4 sequential combined postprocessing tracks; all retained. One fixed cap, no adaptive retries or best-candidate selection.',
        exact_invariant='Constant left multiplication preserves each joint all within-block pairwise SO3 distances and body angular increments. It does not guarantee hand FK dynamics, full-clip activity, pose to GT or safe next-window exit.',
        history='Each operation preserves every already published frame. Combined postprocessed earlier blocks differ from the archived model input to later blocks. These arrays are NOT a newly sampled closed-loop rollout.',
        decomposition='At all five previously fixed focus stages, per joint chordal Procrustes left offset aligns endpoint estimate to final on the free region (30frames first window,10 later). Report remaining rotation distance after constant bias removal. Independently regress final body angular increments onto estimated increments with one unconstrained scalar per joint: final-estimate=(alpha-1)*estimate + orthogonal residual. This is a descriptive vector identity, NOT a generated amplitude-normalized rotation candidate or a causal solver ablation. No GT enters either decomposition.',
        evaluation='Per joint pose/correction, first-frame full-clip activity, two-sided pairwise amplitude in all four blocks; FK seam/interior/untouched supports and isolated next-window exit peaks including b+10. Segment-interior retained separately. No validated naturalness threshold or promotion decision.',
        exclusions='No weights, torch, model/GPU call, optimizer, training, rendering, source replacement, default edits, manuscript edits, holdout or recruitment. Endpoint estimates not playable samples.',
        new_model_calls=0, new_updates=0))
    peak = 0
    def budget():
        nonlocal peak
        peak = max(peak, psutil.Process().memory_info().rss)
        assert time.monotonic()-began < 240 and peak < 1073741824 and not (OUT/'STOP.json').exists()
    helper = runpy.run_path(str(ROOT/'assets/localize_c010_reported_motion_v1.py'), run_name='CPU_math')
    scorer = runpy.run_path(str(ROOT/'assets/audit_c010_boundary_repair_feasibility_v1.py'), run_name='CPU_metrics')
    with np.load(BASE/'localized_arrays_v1.npz', allow_pickle=False) as z: arrays = {k:z[k] for k in z.files}
    output = {}; rows = []; controls = []
    for si in (3,5):
        source = sources[si]; groups = groups_by_source[si]; arms = groups['arms8']
        gt = arrays[f's{si}_GT_None_axis_angle']
        names = [source['nodes'][i]['name'] for i in source['joint_nodes']]
        for seed in (144123,244123):
            raw = arrays[f's{si}_E9_{seed}_axis_angle']; zero = np.zeros(60,dtype=bool)
            base, _ = scorer['measure'](raw,raw,gt,source,helper['fk'],groups,zero)
            controls.append(dict(source_index=si,seed=seed,metrics=base))
            output[f's{si}_{seed}_raw'] = raw
            combined = raw.copy(); offsets = []
            for b in SEAMS:
                budget(); one, applied = offset_window(raw,b,arms)
                combined, combined_applied = offset_window(combined,b,arms); offsets.append(combined_applied)
                changed = zero.copy(); changed[b:b+10] = True
                key = f's{si}_{seed}_probe{b}'; output[key] = one
                rows.append(evaluate(one,raw,gt,source,groups,changed,(b,),base,helper,scorer,
                    dict(source_index=si,seed=seed,kind='isolated',key=key,boundary_frame0=b,offsets=[applied]), names))
            changed = np.arange(60)>=30; key = f's{si}_{seed}_combined'; output[key] = combined
            rows.append(evaluate(combined,raw,gt,source,groups,changed,SEAMS,base,helper,scorer,
                dict(source_index=si,seed=seed,kind='combined',key=key,offsets=offsets), names))
    decomposition = []
    with np.load(ODE/'endpoint_estimates_v1.npz',allow_pickle=False) as estimates:
        for group in oldplan['groups']:
            si = group['source_index']; arms = groups_by_source[si]['arms8']
            with np.load(ROOT/group['bank'],allow_pickle=False) as bank:
                mean, std = bank['aa_mean'].astype(float), bank['aa_std'].astype(float)
            for seed in (144123,244123):
                for wi in range(4):
                    prefix = 20 if wi else 0; label = f's{si}_seed{seed}_w{wi}'
                    with np.load(ODE/f'runtime/trace_s{si}_seed{seed}_w{wi}_v1.npz',allow_pickle=False) as trace:
                        final = (trace['final'][prefix:30,:141].astype(float)*std+mean).reshape(-1,47,3)
                        tau = trace['solver_grid'].copy()
                    f = matrix(final); fv = log(transpose(f[:-1])@f[1:])
                    for step in FOCUS:
                        budget()
                        aa = (estimates[label+'_endpoint_estimates'][step,prefix:30,:141]*std+mean).reshape(-1,47,3)
                        e = matrix(aa); ev = log(transpose(e[:-1])@e[1:])
                        # Maximize sum trace(F^T Q E): nearest proper rotation to mean(F E^T).
                        m = np.mean(f@transpose(e),axis=0); u,_,vt = np.linalg.svd(m)
                        signs = np.ones((47,3)); signs[:,-1] = np.linalg.det(u@vt)
                        q = (u*signs[:,None,:])@vt
                        aligned = q[None]@e
                        before = np.rad2deg(np.linalg.norm(log(transpose(e)@f),axis=-1))
                        after = np.rad2deg(np.linalg.norm(log(transpose(aligned)@f),axis=-1))
                        den = np.sum(ev**2,axis=(0,2)); alpha = np.sum(ev*fv,axis=(0,2))/np.maximum(den,1e-30)
                        scale = (alpha[None,:,None]-1)*ev; residual = fv-alpha[None,:,None]*ev
                        delta = fv-ev
                        closure = float(np.max(np.abs(delta-scale-residual)))
                        orth = float(np.max(np.abs(np.sum(residual*ev,axis=(0,2)))))
                        parts = {}
                        for name,ids in groups_by_source[si].items():
                            total_energy = float(np.sum(delta[:,ids]**2)); shape_energy = float(np.sum(residual[:,ids]**2))
                            parts[name] = dict(endpoint_to_final_pose_RMS_deg=rms(before[:,ids]),
                                after_constant_offset_alignment_RMS_deg=rms(after[:,ids]),
                                alpha_per_joint=alpha[ids].tolist(),
                                increment_change_scale_energy_fraction=float(np.sum(scale[:,ids]**2))/max(total_energy,1e-30),
                                increment_change_shape_energy_fraction=shape_energy/max(total_energy,1e-30),
                                increment_change_RMS_deg_s=rms(np.rad2deg(delta[:,ids])*15),
                                scale_component_D2_increment_RMS_deg_s3=rms(np.rad2deg(np.diff(scale[:,ids],n=2,axis=0))*15**3),
                                shape_component_D2_increment_RMS_deg_s3=rms(np.rad2deg(np.diff(residual[:,ids],n=2,axis=0))*15**3))
                        decomposition.append(dict(source_index=si,seed=seed,window_index=wi,kind='conditional' if wi else 'first_window',
                            step_index0=step,tau=float(tau[step]),parts=parts,vector_identity_max_error=closure,orthogonality_max_error=orth))
    assert len(rows)==16 and len(decomposition)==80
    for b in inputs: check(b)
    assert not any(k in sys.modules for k in ('torch','bpy','models','trainers'))
    with (OUT/'candidate_arrays_v1.npz').open('xb') as f: np.savez(f,**output)
    save('result_v1.json',dict(status='CPU_ISOMETRY_AND_ENDPOINT_DECOMPOSITION_COMPLETE',input_bindings=inputs,controls=controls,
        candidates=rows,endpoint_decomposition=decomposition,array_binding=bind(OUT/'candidate_arrays_v1.npz'),
        elapsed_seconds=time.monotonic()-began,peak_RSS_bytes=peak,new_updates=0,new_model_calls=0,GPU_calls=0,
        default_changed=False,quality_accepted=False,manuscript_edited=False,
        limitations='Four existing tracks, two clips, one speaker. Fixed2deg is a diagnostic trust radius, not a perceptual threshold. Isometries preserve local rotation amplitude, not full-clip activity, hand trajectory amplitude or semantics. All candidates are offline postprocessing; no closed-loop or causal proof.'))
    print(json.dumps(dict(status='COMPLETE',seconds=time.monotonic()-began,peak_MiB=peak/2**20,
        rows=[dict(key=r['key'],ratios=r['hand_ratios'],arms_pose_delta=r['vs_raw']['arms8']['pose_RMS_delta_degrees'],
            block_ratios=r['vs_raw']['arms8']['committed_block_pairwise_amplitude_ratios'],
            full_activity_ratio=r['vs_raw']['arms8']['amplitude_from_first_ratio']) for r in rows]),indent=2))


def evaluate(candidate,raw,gt,source,groups,changed,seams,base,helper,scorer,identity,names):
    m,p = scorer['measure'](candidate,raw,gt,source,helper['fk'],groups,changed,seams=seams)
    comparison = scorer['comparisons'](m,base,groups)
    _,_,rawpos = helper['fk'](raw,source)
    node_ids = {n['name']:i for i,n in enumerate(source['nodes'])}
    rp = rawpos[:,[node_ids[n] for n in ('Head','LeftHand','RightHand')]]
    ratios = {}
    for order,field in ((2,'acceleration_m_s2'),(3,'jerk_m_s3')):
        ratios[field] = rms([m['position'][j][field]['seam']['RMS'] for j in ('LeftHand','RightHand')])/rms([base['position'][j][field]['seam']['RMS'] for j in ('LeftHand','RightHand')]) if len(seams)==3 else None
    # Recompute raw matching support for isolated probes; never compare one seam to three.
    base_local,_ = scorer['measure'](raw,raw,gt,source,helper['fk'],groups,np.zeros(60,dtype=bool),seams=seams)
    for field in ratios:
        ratios[field] = rms([m['position'][j][field]['seam']['RMS'] for j in ('LeftHand','RightHand')])/rms([base_local['position'][j][field]['seam']['RMS'] for j in ('LeftHand','RightHand')])
    exits = []
    for b in seams:
        exit_ = b+10
        if exit_>=60: continue
        row = dict(destination_frame0=exit_)
        for order,label in ((1,'speed'),(2,'acceleration'),(3,'jerk')):
            starts = np.arange(60-order); mask=(starts<exit_)&(starts+order>=exit_)
            d = np.linalg.norm(np.diff(p[:,1:],n=order,axis=0)*15**order,axis=-1)
            d0 = np.linalg.norm(np.diff(rp[:,1:],n=order,axis=0)*15**order,axis=-1)
            row[label] = dict(candidate_RMS=rms(d[mask]),raw_RMS=rms(d0[mask]),candidate_max=float(d[mask].max()),raw_max=float(d0[mask].max()))
        exits.append(row)
    distances = np.rad2deg(np.linalg.norm(log(transpose(matrix(candidate))@matrix(raw)),axis=-1))
    gt_dist = np.rad2deg(np.linalg.norm(log(transpose(matrix(candidate))@matrix(gt)),axis=-1))
    raw_gt = np.rad2deg(np.linalg.norm(log(transpose(matrix(raw))@matrix(gt)),axis=-1))
    joint_rows = [dict(name=n,correction_RMS_deg=rms(distances[:,j]),correction_max_deg=float(distances[:,j].max()),
        pose_GT_RMS_deg=rms(gt_dist[:,j]),raw_pose_GT_RMS_deg=rms(raw_gt[:,j])) for j,n in enumerate(names)]
    other = groups['torso3']+groups['fingers36']
    assert np.array_equal(candidate[:,other],raw[:,other])
    return dict(**identity,metrics=m,vs_raw=comparison,hand_ratios=ratios,exit_supports=exits,per_joint=joint_rows,
        first30_frames_bitwise_equal=bool(np.array_equal(candidate[:30],raw[:30])),other39_joints_bitwise_equal=True,
        untouched_position_supports_equal=bool(np.array_equal(p[~changed],rp[~changed])))


if __name__=='__main__': main()
