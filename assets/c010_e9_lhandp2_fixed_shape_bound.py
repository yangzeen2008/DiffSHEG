"""Check the dynamic cost of one fixed-shape, wrist-invariant amplitude correction."""
import os
import time

from assets import c010_e9_warm_angular_amplitude_wrist_null_bound as prior


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT/'final_state.json'
SOURCE_SHA = 'edb31c4e4dc042a386864ea2893df6a464e03841f22f1b8f2eb903e1a777a116'
OUT = ROOT/'logs/c010_fm_e9_lhandp2_fixed_shape_bound_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_WARM_LHANDP2_FIXED_SHAPE_AMPLITUDE_BOUND'
LIMIT = 60
JOINT = 'LHandP2'
MAX_RAD = .25
GRID = 256
AMPLITUDE = 'native173/amplitude_absolute_error/block/30:40/gesture_pairwise_rms_radians/all'


def find_candidate(original, goal, stats, deps):
    np,torch = deps['np'],deps['torch']
    index = deps['names'].index(JOINT)
    dims = slice(3*index,3*index+3)
    norm = dict(mean_axis_angle=stats['aa_mean'].copy(),std_axis_angle=stats['aa_std'].copy(),
                face_mean=stats['face_mean'].copy(),face_std=stats['face_std'].copy())
    rot,_ = deps['physical'](torch.from_numpy(original[None,30:40].astype(np.float64)),**norm)
    q = rot[0,:,index].numpy()
    from scipy.spatial.transform import Rotation

    shape = np.zeros(10)
    u = np.linspace(0,1,6)
    shape[2:8] = (u*(1-u))**3
    shape /= shape.max()
    logs = Rotation.from_matrix(q[0].T@q).as_rotvec()
    covariance = np.cov(logs.T)
    eig,vec = np.linalg.eigh(covariance)
    pair.require(eig[-1]>0 and eig[-1]-eig[-2]>1e-10,'Nondegenerate principal axis')
    axis = vec[:,-1]
    axis *= 1 if axis[np.argmax(np.abs(axis))]>0 else -1

    def squared_energy(k):
        matrices = q@Rotation.from_rotvec(k*shape[:,None]*axis).as_matrix()
        pairwise = matrices[:,None].transpose(0,1,3,2)@matrices[None,:]
        return float(np.square(Rotation.from_matrix(pairwise.reshape(-1,3,3)).as_rotvec()).sum(-1).mean())

    current_energy = squared_energy(0)
    target_energy = current_energy+goal
    roots = []
    for sign in (-1,1):
        previous = 0.
        for sample in range(1,GRID+1):
            k = sign*MAX_RAD*sample/GRID
            if squared_energy(k)>=target_energy:
                lo,hi = abs(previous),abs(k)
                for _ in range(40):
                    middle = (lo+hi)/2
                    if squared_energy(sign*middle)>=target_energy:
                        hi = middle
                    else:
                        lo = middle
                roots.append(sign*hi)
                break
            previous = k
    pair.require(bool(roots),'Amplitude crossing inside frozen search range')
    root = min(roots,key=abs)
    output = original.copy()
    selected = np.flatnonzero(shape)
    matrices = q@Rotation.from_rotvec(root*shape[:,None]*axis).as_matrix()
    corrected = Rotation.from_matrix(matrices[selected]).as_rotvec()
    output[30+selected,dims] = (corrected-stats['aa_mean'][dims])/np.maximum(stats['aa_std'][dims],.01)
    return output,dict(axis=axis.tolist(),shape=shape.tolist(),grid_bracket_roots=roots,chosen_root_rad=root,
                       base_joint_squared_energy=current_energy,requested_joint_squared_energy=target_energy)


def evaluate(case, original, goal, cap, receipt, skeleton, labels, previous, metric, scorer):
    deps = metric._dependencies()
    np,torch = deps['np'],deps['torch']
    target,stats = med.C._target(labels,case)
    candidate,solver = find_candidate(original,goal,stats,deps)
    pair.require(goal<=cap and np.array_equal(original[:33],candidate[:33]) and np.array_equal(original[37:],candidate[37:])
                 and np.array_equal(original[:,141:],candidate[:,141:]),'Bound frame support and target capacity')
    skeleton = metric._source(skeleton,deps['names'],np)
    hands = [skeleton['joint_nodes'][deps['names'].index(name)] for name in ('LHand','RHand')]

    def wrists(value):
        aa = (value[:,:141].astype(np.float64)*np.maximum(stats['aa_std'],.01)+stats['aa_mean']).reshape(60,47,3)
        return deps['fk'](aa,skeleton)[2][:,hands]

    pair.require(np.array_equal(wrists(original),wrists(candidate)),'Both wrist positions held exactly')
    anchor = previous['packet']
    result = scorer.score_motion(candidate,target=target,statistics=stats,skeleton=skeleton,receipt=receipt,
                                 target_sha256=anchor['target_sha256'],metric=metric)
    changes = scorer.comparison(result,anchor)
    native = changes['cost_deltas']
    left = {key:value for key,value in native.items() if ('left_fingers' in key or '/LeftHand' in key)}
    finger = {component:changes['derivative']['gesture_'+str(order)]['left_fingers']['warm_mean_delta']
              for order,component in enumerate(('velocity','acceleration','jerk'),1)}
    norm = dict(mean_axis_angle=stats['aa_mean'].copy(),std_axis_angle=stats['aa_std'].copy(),
                face_mean=stats['face_mean'].copy(),face_std=stats['face_std'].copy())
    index = deps['names'].index(JOINT)

    def pose(value):
        rotation,_ = deps['physical'](torch.from_numpy(value[None,30:40].astype(np.float64)),**norm)
        return rotation[0,:,index]

    b,c,t = map(pose,(original,candidate,target))
    log = deps['rotation_log']
    base_error = float(log(b.transpose(-1,-2)@t).square().sum(-1).mean())
    new_error = float(log(c.transpose(-1,-2)@t).square().sum(-1).mean())
    local_energy = float(log(c[:,None].transpose(-1,-2)@c[None,:]).square().sum(-1).mean())
    joint.support.require_close(local_energy,solver['requested_joint_squared_energy'],'Reproduce requested local amplitude')
    amplitude_residual = native[AMPLITUDE]+previous['versus_none']['cost_deltas'][AMPLITUDE]
    pair.require(abs(amplitude_residual)<1e-8 and all(value==0 for key,value in native.items()
                 if 'face_' in key or 'mouth_jaw' in key or 'other_face' in key),'Aggregate recovery and exact expression')
    return dict(case=case,solver=solver,candidate_sha256=pair.array_hash(candidate),score=result,versus_v869=changes,
                signed_joint_pose_error_delta=new_error-base_error,warm_left_finger_derivative_deltas=finger,
                amplitude_residual_vs_original=amplitude_residual,left_hand_and_finger_cost_deltas=left,
                screened=bool(new_error<=base_error and finger['jerk']<=0 and all(value<=0 for value in left.values())))


def main():
    started=time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    pair.require(pair.file_hash(SOURCE)==SOURCE_SHA,'Bound v872')
    state=joint.read(SOURCE)
    from assets import c010_e9_terminal_warm_window_owner as owner
    from assets import c010_e9_terminal_warm_window_cost_boundary as scorer
    from assets import c010_e9_warm_right_local_boundary_extension as extension

    pair.require(state['next_single_unit']==UNIT and pair.file_hash(CURRENT)==state['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Live unit and no active run')
    pair.read_bound(state['prior_stop'])
    bounds=med.bound_json(state['result'])['rows']
    states={872:state}
    for version in range(871,832,-1):
        states[version]=med.bound_json(states[version+1]['source_state'])
    v869=states[869]
    saved=med.bound_json(v869['result'])['rows']
    hashes=med.bound_json(v869['candidates'])['sha256']
    info=pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        cases=prior.CASES,joint=JOINT,frames=[30,40],basis='normalized [u*(1-u)]^3 on frames 32–37',axis='principal axis of baseline joint logs',
        maximum_angle_rad=MAX_RAD,grid_per_sign=GRID,search='smallest absolute bracketed root of either sign, 40 bisections',
        hypothesis='Repair the added v869 aggregate angular gap in both samples, with both wrists unchanged and no new finger pose or jerk cost.',
        labels='Existing 04000 and 03000 targets for scalar bound and scoring. Axis and shape are independent of targets.',
        cost_fields=289,limit_seconds=LIMIT,cpu_threads=1,full_model_calls=0,training_steps=0,transfer_bytes=0,
        stop='Any source, bracket, metric closure or time failure. Preserve STOP.'))
    try:
        from assets import c010_e9_rhand_suffix_channel_oracle as oracle
        from utils import c010_arm_screen_metrics as metric

        deps=metric._dependencies()
        np=deps['np']
        captures={'03000':(oracle.transfer.CASE,oracle.load_pair(info,oracle.transfer.CASE,oracle.transfer.OUT,states[835]['generation'],med.current_run.OUT,states[838]['generation'],np),oracle.transfer.SOURCE),
                  '04000':(pair.CASE,oracle.load_pair(info,pair.CASE,joint.support.SOURCE,states[833]['new_capture_barrier'],med.current_run.factorial.OUT,states[837]['generation'],np),info['proposed_contract']['source_binding'])}
        with np.load(pair.read_bound(info['source_inputs']['loss_labels']),allow_pickle=False) as package:
            labels={key:package[key] for key in package.files}
        rows={}
        for key,(case,(base,own,receipt),source) in captures.items():
            candidate,_=extension.extension(base,own,deps['names'],np)
            pair.require(pair.array_hash(candidate)==hashes[key],'Exact v869 extension candidate')
            rows[key]=evaluate(case,candidate,bounds[key]['added_gap'],bounds[key]['capacities'][JOINT],receipt,
                               med.bound_json(source),labels,saved[key],metric,scorer)
        pair.require(time.monotonic()-started<=LIMIT and not deps['torch'].cuda.is_initialized(),'Bounded CPU evaluation')
        pair.save(OUT/'result.json',dict(status='COMPLETE_LHANDP2_FIXED_SHAPE_AMPLITUDE_BOUND',rows=rows,
            cases_passing=sum(row['screened'] for row in rows.values()),new_paired_cost_rows=578,label_pack_loads=1,
            seconds=round(time.monotonic()-started,3),full_model_calls=0,training_steps=0,transfer_bytes=0,
            naturalness='UNKNOWN',coordination='UNKNOWN',contact='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__=='__main__':
    main()
