"""Remove only the frozen LArm axis from the actual right-history output."""
import os
import time

from assets import c010_e9_real_warm_larm_direction as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'd035bfadfbcd5a9b079186dbebbfa8c668d26d1d8118d4764b460579f72cd1b6'
OUT = ROOT / 'logs/c010_fm_e9_real_warm_larm_direction_removal_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_REAL_WARM_LARM_DIRECTION_REMOVAL_CHECK'
LIMIT_SECONDS = 60


def analyze(baseline, right, axis_record, skeleton, mean, std, metric, deps, anchor):
    from scipy.spatial.transform import Rotation

    np, torch, names = deps['np'], deps['torch'], deps['names']
    joint_id = names.index('LArm')
    dims = slice(3*joint_id,3*joint_id+3)
    axis = np.asarray(axis_record['axis'])
    delta = prior.relative_logs(baseline,right,mean,std,deps)
    pair.require(np.array_equal(delta,np.asarray(axis_record['local_relative_logs'][0])), 'Frozen v881 relative logs')
    projection = (delta@axis)[:,None]*axis
    residual = delta-projection
    scale = np.maximum(std,.01)
    rotations = Rotation.from_rotvec(baseline[30:33,dims].astype(np.float64)*scale[dims]+mean[dims])
    arms = list(deps['groups'](names)[0]['left_arm'])
    nodes = [skeleton['joint_nodes'][names.index(name)] for name in ('LHand','RHand')]
    i,j = np.triu_indices(10,1)
    norm = dict(mean_axis_angle=mean,std_axis_angle=std,face_mean=np.zeros(51),face_std=np.ones(51))
    motions = {'baseline_history':baseline,'right_history':right}
    for key, value in (('remove_axis',residual),('keep_axis',projection),('remove_both',np.zeros_like(delta))):
        motion = right.copy()
        motion[30:33,dims] = ((rotations*Rotation.from_rotvec(value)).as_rotvec()-mean[dims])/scale[dims]
        motions[key] = motion

    def readout(motion):
        aa = (motion[30:40,:141].astype(np.float64)*scale+mean).reshape(10,47,3)
        xyz = deps['fk'](aa,skeleton)[2][:,nodes]*100
        rms = np.sqrt(np.square(xyz[i]-xyz[j]).sum(-1).mean(0))
        rot,face = deps['physical'](torch.from_numpy(motion[None,27:40].astype(np.float64)),**norm)
        angular,_ = deps['temporal'](rot,face,metric.DT)
        d3 = angular[2][0,:,arms].square().sum(-1).mean(-1)
        angle = torch.linalg.vector_norm(angular[0][0,2,arms],dim=-1)*metric.DT
        return xyz,dict(left_wrist_rms_cm=float(rms[0]),right_wrist_rms_cm=float(rms[1]),
                        left_cross_seam_d3=float(d3[:3].mean()),left_exit_d3=d3[3:6].tolist(),
                        left_warm_d3=d3.tolist(),left_first_seam_max_angle=float(angle.max()))

    readouts = {name:readout(value) for name,value in motions.items()}
    rows = {name:value[1] for name,value in readouts.items()}
    for name in ('baseline_history','right_history'):
        pair.require(abs(rows[name]['left_wrist_rms_cm']-anchor[name]['wrist_rms_cm']['left'])<2e-9,'v875 left wrist')
        joint.support.require_close(rows[name]['left_cross_seam_d3'],anchor[name]['arms']['left_arm']['cross_seam_d3'],'v875 left D3')
    side = np.ones(192,dtype=bool)
    side[dims] = False
    for name in ('remove_axis','keep_axis','remove_both'):
        changed = motions[name]
        pair.require(np.array_equal(changed[:30],right[:30]) and np.array_equal(changed[33:],right[33:])
                     and np.array_equal(changed[:,side],right[:,side]) and np.array_equal(readouts[name][0][:,1],readouts['right_history'][0][:,1]),
                     'Right side, expression, committed prefix and all later output held')
        same_joint = Rotation.from_rotvec(changed[30:33,dims].astype(np.float64)*scale[dims]+mean[dims])
        original = rotations*Rotation.from_rotvec(delta)
        rows[name]['change_from_right_history_peak_larm_rad'] = float((original.inv()*same_joint).magnitude().max())
        rows[name]['distance_from_baseline_peak_larm_rad'] = float((rotations.inv()*same_joint).magnitude().max())
    base,actual,removed = (rows[name] for name in ('baseline_history','right_history','remove_axis'))
    retained = {key:(removed[key]-base[key])/(actual[key]-base[key]) for key in ('left_wrist_rms_cm','left_cross_seam_d3')}
    return dict(rows=rows,residual_fraction=retained,exit_delta_axis_removed=[a-b for a,b in zip(removed['left_exit_d3'],actual['left_exit_d3'])],
                primary_supported=all(abs(value)<=.25 for value in retained.values()))


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    pair.require(pair.file_hash(SOURCE)==SOURCE_SHA,'Bound v881')
    state = joint.read(SOURCE)
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(state['next_single_unit']==UNIT and pair.file_hash(CURRENT)==state['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Live unit and no active model')
    pair.read_bound(state['prior_stop'])
    axis_record = med.bound_json(state['result'])
    states = {881:state}
    for version in range(880,832,-1):
        states[version] = med.bound_json(states[version+1]['source_state'])
    anchor = med.bound_json(states[875]['result'])['rows']
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        case=pair.CASE,joint='LArm',frames=[30,33],axis=axis_record['axis'],profiles=['baseline_history','right_history','remove_axis','keep_axis','remove_both'],
        hypothesis='Removing the frozen axis on the factual right-history output leaves at most 25 percent of each left-side raw cost.',
        costs=['left wrist RMS','left D3 endpoints 30–39','exit 33–35','left first seam angle','left upper-arm rotation distance'],
        cpu_threads=1,limit_seconds=LIMIT_SECONDS,label_reads=0,full_model_calls=0,training_steps=0,
        stop='Failed binding, invariance, anchor or time limit. Preserve STOP.'))
    try:
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np = deps['np']
        _,_,right,_,receipt = warm.verified_inputs(info,states,np)
        base,own,_ = warm.prior.oracle.load_pair(info,pair.CASE,joint.support.SOURCE,states[833]['new_capture_barrier'],
                                                 med.current_run.factorial.OUT,states[837]['generation'],np)
        baseline = np.concatenate((own[:30],base[30:]),axis=0)
        audit = med.bound_json(states[845]['partial_target_free'])
        pair.require(audit['capture']==receipt and np.array_equal(right[:,141:],baseline[:,141:]),'Bound captures and exact expression')
        mean,std = [np.load(pair.read_bound(dict(path=row['path'],sha256=row['sha256'],bytes=(ROOT/row['path']).stat().st_size)),
                           allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']),deps['names'],np)
        result = analyze(baseline,right,axis_record,skeleton,mean,std,metric,deps,anchor)
        pair.require(time.monotonic()-started<=LIMIT_SECONDS and not deps['torch'].cuda.is_initialized(),'Bounded CPU diagnostics')
        pair.save(OUT/'result.json',dict(status='COMPLETE_REAL_WARM_LARM_DIRECTION_REMOVAL_CHECK',**result,
            seconds=round(time.monotonic()-started,3),quality_rows=0,label_reads=0,full_model_calls=0,training_steps=0,
            transfer_bytes=0,naturalness='UNKNOWN',coordination='UNKNOWN',contact='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__=='__main__':
    main()
