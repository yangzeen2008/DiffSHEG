"""E145: one frozen, CPU-only oracle target screen; never an inference filter.

The possible learned mechanism is a zero-initialized joint residual head using
audio, speaker, actual prefix and a frozen FM proposal. Only its label geometry
is tested here. GT-derived rotations are NOT an implemented/predictable head.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
import numpy as np
from scipy.spatial.transform import Rotation
import analyze_v5_hand_history_groups as a

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/hand_history_distribution_v1'
OUT = SOURCE.parent/'hand_residual_target_v1'
MODELS = ('e9', 'gesture_only')
SCRIPTS = ('assets/screen_v5_hand_residual_target.py', 'assets/verify_v5_hand_residual_target.py',
           'assets/analyze_v5_hand_history_groups.py', 'assets/run_v5_memorization_benchmark.py')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)


def freeze():
    assert not OUT.exists(), 'Never overwrite an experiment.'
    source_protocol = read(SOURCE/'protocol.json')
    source_verification = read(SOURCE/'verification.json')
    assert source_verification['status']=='PASS'
    assert source_verification['summary_sha256']==sha(SOURCE/'summary.json')
    protocol = {
        'experiment': 'E-145', 'status': 'FROZEN_BEFORE_CANDIDATE_OUTPUTS',
        'frozen_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Characterization-only target screen, no new labels, model calls, fit or rollout.',
        'mechanism': {
            'proposal': 'Frozen FM raw proposal using actual generated history; no history derivatives extrapolated.',
            'possible_head': 'A joint 108-output residual head, zero initialized, uses only audio/speaker, proposal and actual prefix. Prefix mean and centered sequence are separate input features. No GT or GT error is an inference input.',
            'label': 'c_j = cap_10deg(0.5 * mean_t log(R_GT[t,j] R_proposal[t,j]^-1)), t=20..29. One left rotation vector per finger joint.',
            'output_parameterization': 'R_out[t,j] = exp(w[t] c_j) R_proposal[t,j]; all nonfinger channels copied exactly.',
            'history_envelope': 'w=0 at t<=22; quintic smoothstep u=(t-22)/7 for 23<=t<=29; w=1 for 30..33.',
            'empty_history_envelope': 'w=1 on all 34 free frames; there is no committed prefix to protect.',
            'history_distribution': 'Use paired full joint histories already produced in E144; no iid noise or per-joint resampling. Capping can alter cross-joint correlations; report covariance similarity.',
            'interpretation': 'GT supplies privileged offline labels. Neither labels nor their score can be deployed or claimed as learned model quality. Static rotation does not model the centered error component.',
            'difference_from_E132': 'Correct an existing actual continuation with bounded static joint rotations; no end-of-horizon return to GT and no amplified history first/second derivatives.'},
        'parameters': {'residual_fraction': .5, 'max_rotation_degrees': 10., 'prefix_frames': 20,
                       'protected_free_frames': 3, 'ramp_end_frame': 29, 'total_frames': 34},
        'gates': {'pooled_finger_pose_reduction_min': .05,
                  'per_clip_and_side_pose_max_ratio': 1., 'first_window_pose_max_ratio': 1.,
                  'interior_jerk_and_matched_error_max_ratio': 1.05,
                  'activity_abs_log_distance_to_GT_max_increase': .05,
                  'entry_and_boundary_jerk': 'exact unchanged on all following windows',
                  'nonfinger_face_and_following_prefix': 'bitwise exact',
                  'all_gates_required_for_both_models': True,
                  'failure_rule': 'Stop this candidate. No alpha/cap/envelope tuning on these clips; do not read reserved clips.'},
        'resources': {'device': 'cpu', 'max_seconds': 90, 'new_model_windows': 0, 'optimizer_updates': 0},
        'characterize': [r for r in source_protocol['selected_clips'] if r['split']=='characterize'],
        'reserved_sources': [r['clip'] for r in source_protocol['selected_clips'] if r['split']=='reserved_check'],
        'reserved_sources_read': False, 'sealed_outputs_read': False,
        'input_hashes': {str(p.relative_to(ROOT)).replace('\\','/'): sha(p) for p in
                         [SOURCE/n for n in ('data.npz','e9.npy','gesture_only.npy','protocol.json','summary.json','verification.json')]},
        'source_hashes': {p: sha(ROOT/p) for p in SCRIPTS},
        'admission': 'Even a target pass does not admit training. Learnability, gradient/cost, reserved-source checks and actual closed-loop quality need distinct frozen protocols.'}
    OUT.mkdir()
    write(OUT/'protocol.json', protocol)
    print(json.dumps({'stage':protocol['status'], 'protocol_sha256':sha(OUT/'protocol.json')}, indent=2))


def envelope(has_history):
    if not has_history:
        return np.ones(34)
    u = np.clip((np.arange(34)-22)/7, 0, 1)
    return 10*u**3-15*u**4+6*u**5


def construct(proposal, target, bank):
    """Return oracle targets and paired correction vectors; never read extra data."""
    ids = a.b.FINGERS
    p, g = a.quaternion_array(proposal.astype(np.float64), bank), a.quaternion_array(target.astype(np.float64), bank)
    pr = Rotation.from_quat(p[...,20:30,ids,:].reshape(-1,4))
    gr = Rotation.from_quat(g[...,20:30,ids,:].reshape(-1,4))
    # Left correction, unlike E144's right residual used for descriptive error.
    error = (gr*pr.inv()).as_rotvec().reshape(4,16,10,len(ids),3)
    raw = .5*error.mean(axis=2)
    norm = np.linalg.norm(raw,axis=-1,keepdims=True)
    c = raw*np.minimum(1, np.deg2rad(10)/np.maximum(norm,1e-30))
    weights = np.stack([envelope(i>0) for i in range(16)])
    change = weights[None,:,:,None,None]*c[:,:,None]
    corrected = (Rotation.from_rotvec(change.reshape(-1,3))*
                 Rotation.from_quat(p[...,ids,:].reshape(-1,4))).as_rotvec().reshape(4,16,34,len(ids)*3)
    channels = np.array([3*j+k for j in ids for k in range(3)])
    result = proposal.astype(np.float64).copy()
    normalized = (corrected-bank['aa_mean'][channels])/np.maximum(bank['aa_std'][channels],.01)
    result[...,channels] = normalized
    # Preserve exact serialized identities instead of round-tripping rotations.
    result[:,1:,:23] = proposal[:,1:,:23]
    return result, raw, c


def feature_contract(proposal):
    # A future head can consume these two actual-prefix components jointly.
    hist = proposal[:,1:,:20,:141].astype(np.float64)
    mean = hist.mean(axis=2,keepdims=True)
    centered = hist-mean
    np.testing.assert_allclose(mean+centered,hist,atol=1e-14,rtol=0)
    return {'reconstruction_max_abs':float(np.max(np.abs(mean+centered-hist))),
            'mean_shape':list(mean.shape),'centered_shape':list(centered.shape),
            'zero_history_requires_explicit_mask':True,
            'joint_shuffle':False,'target_is_not_part_of_feature_contract':True,
            'head_not_implemented_or_fitted':True}


def panels(values, target, bank):
    values, target = values.astype(np.float64), target.astype(np.float64)
    return {
        'following': a.score(values[:,1:].reshape(-1,34,192),target[:,1:].reshape(-1,34,192),bank),
        'first': a.score(values[:,0],target[:,0],bank),
        'clips': [{'following':a.score(values[i,1:],target[i,1:],bank),
                   'first':a.score(values[i,:1],target[i,:1],bank)} for i in range(4)]}


def quality_gates(baseline, candidate):
    rows=[]
    def add(name, value, bound, ok):
        rows.append({'name':name, 'value':float(value), 'bound':float(bound), 'pass':bool(ok)})
    ratio = candidate['following']['finger']['pose_rms_deg']/baseline['following']['finger']['pose_rms_deg']
    add('pooled.finger.pose_ratio',ratio,.95,ratio<=.95+1e-10)
    supports=[('pooled',baseline,candidate)]+[(f'clip{i}',b,c) for i,(b,c) in enumerate(zip(baseline['clips'],candidate['clips']))]
    for label,b,c in supports:
        for group in ('finger','left_finger','right_finger'):
            for phase in ('first','following'):
                bg,cg=b[phase][group],c[phase][group]
                v=cg['pose_rms_deg']/max(bg['pose_rms_deg'],1e-12)
                add(f'{label}.{phase}.{group}.pose_ratio',v,1,v<=1+1e-10)
                for metric in ('speed','excursion'):
                    delta=abs(np.log(max(cg[metric+'_ratio'],1e-12)))-abs(np.log(max(bg[metric+'_ratio'],1e-12)))
                    add(f'{label}.{phase}.{group}.{metric}_log_distance_increase',delta,.05,delta<=.05+1e-10)
                for metric in ('jerk','jerk_matched_error'):
                    v=cg[metric]/max(bg[metric],1e-12)
                    add(f'{label}.{phase}.{group}.{metric}_ratio',v,1.05,v<=1.05+1e-10)
    return rows


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('mode',choices=('freeze','run'))
    args=parser.parse_args()
    if args.mode=='freeze':
        freeze(); return
    start=time.perf_counter()
    protocol=read(OUT/'protocol.json')
    assert not (OUT/'run_started.json').exists()
    for path,expected in {**protocol['input_hashes'],**protocol['source_hashes']}.items():
        assert sha(ROOT/path)==expected,path
    write(OUT/'run_started.json', {'utc':datetime.now(timezone.utc).isoformat(),'protocol_sha256':sha(OUT/'protocol.json')})
    bank=dict(np.load(SOURCE/'data.npz',allow_pickle=False)); target=bank['target']
    assert target.shape==(4,16,34,192)
    models={}; outputs={}
    finger_channels=[3*j+k for j in a.b.FINGERS for k in range(3)]
    other_channels=sorted(set(range(192))-set(finger_channels))
    for model in MODELS:
        base=np.load(SOURCE/(model+'.npy'),allow_pickle=False)
        values,raw,c=construct(base,target,bank)
        assert values.shape==base.shape and np.isfinite(values).all()
        np.testing.assert_array_equal(values[...,other_channels],base[...,other_channels])
        np.testing.assert_array_equal(values[:,1:,:23],base[:,1:,:23])
        assert np.max(np.linalg.norm(c,axis=-1))<=np.deg2rad(10)+1e-12
        # The zero-label control must leave every orientation unchanged.
        same,_,_=construct(base,base,bank)
        np.testing.assert_allclose(same,base,atol=2e-5,rtol=2e-5)
        b,candidate=panels(base,target,bank),panels(values,target,bank)
        gates=quality_gates(b,candidate)
        for clip in range(4):
            for group in ('finger','left_finger','right_finger','arm'):
                np.testing.assert_equal(candidate['clips'][clip]['following'][group]['boundary_jerk'], b['clips'][clip]['following'][group]['boundary_jerk'])
        corr_raw=np.cov(raw.reshape(-1,108),rowvar=False)
        corr_cap=np.cov(c.reshape(-1,108),rowvar=False)
        covariance_cosine=float(np.sum(corr_raw*corr_cap)/(np.linalg.norm(corr_raw)*np.linalg.norm(corr_cap)))
        models[model]={'baseline':b,'target':candidate,'gates':gates,
                       'failed_gates':[g for g in gates if not g['pass']],
                       'bounded_joint_fraction':float((np.linalg.norm(raw,axis=-1)>np.deg2rad(10)).mean()),
                       'raw_vs_capped_joint_covariance_cosine':covariance_cosine,
                       'prefix_feature_contract':feature_contract(base)}
        for suffix,arr in (('oracle',values),('raw_correction',raw),('bounded_correction',c)):
            path=OUT/(model+'_'+suffix+'.npy'); np.save(path,arr,allow_pickle=False)
            outputs[path.name]=sha(path)
        assert time.perf_counter()-start<protocol['resources']['max_seconds']
    status='TARGET_FAIL_STOP' if any(v['failed_gates'] for v in models.values()) else 'TARGET_ONLY_PASS_NOT_TRAINING_ADMISSION'
    result={'experiment':'E-145','status':status,'models':models,'elapsed_seconds':time.perf_counter()-start,
            'output_hashes':outputs,'protocol_sha256':sha(OUT/'protocol.json'),
            'new_model_windows':0,'optimizer_updates':0,'reserved_sources_read':False,'sealed_outputs_read':False,
            'actual_closed_loop_rollout':False,'learned_correction':False,
            'interpretation':'Offline GT-dependent targets on already characterized train clips. No learnability, model-quality or generalization claim.'}
    write(OUT/'summary.json',result)
    write(OUT/'status.json',{'stage':status,'active_model_work':False,'pending_independent_verification':True})
    print(json.dumps({'status':status,'elapsed_seconds':result['elapsed_seconds'],
                      'models':{k:{'failed':len(v['failed_gates']),'total':len(v['gates']),
                                   'finger_pose_before':v['baseline']['following']['finger']['pose_rms_deg'],
                                   'finger_pose_after':v['target']['following']['finger']['pose_rms_deg']} for k,v in models.items()}},indent=2))


if __name__=='__main__':
    main()
