"""Test one common SO(3) correction axis on the two observed LArm responses."""
import os
import time

from assets import c010_e9_real_warm_larm_temporal_support as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '6bde2b9f6980fe3348fa45c147072b0998b69f415a6fd74a114bf5ffc1f56059'
OUT = ROOT / 'logs/c010_fm_e9_real_warm_larm_direction_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_REAL_WARM_LARM_FIRST_THREE_DIRECTION_CHECK'
LIMIT = 60


def relative_logs(before, after, mean, std, deps):
    np, names = deps['np'], deps['names']
    from scipy.spatial.transform import Rotation

    joint_id = names.index('LArm')
    dims = slice(joint_id*3,joint_id*3+3)
    scale = np.maximum(std,.01)
    before_rotation, after_rotation = (Rotation.from_rotvec(x[30:33,dims].astype(np.float64)*scale[dims]+mean[dims])
                                       for x in (before,after))
    return (before_rotation.inv()*after_rotation).as_rotvec()


def measures(before, delta, projected, skeleton, mean, std, metric, deps, anchor):
    np, torch, names = deps['np'], deps['torch'], deps['names']
    from scipy.spatial.transform import Rotation

    left = list(deps['groups'](names)[0]['left_arm'])
    index = names.index('LArm')
    dims = slice(3*index,3*index+3)
    nodes = [skeleton['joint_nodes'][names.index(name)] for name in ('LHand','RHand')]
    i,j = np.triu_indices(10,1)
    scale = np.maximum(std,.01)
    norm = dict(mean_axis_angle=mean,std_axis_angle=std,face_mean=np.zeros(51),face_std=np.ones(51))
    base = before[27:40].astype(np.float64)
    r0 = Rotation.from_rotvec(base[3:6,dims]*scale[dims]+mean[dims])

    def measure(motion):
        aa = (motion[3:,:141]*scale+mean).reshape(10,47,3)
        positions = deps['fk'](aa,skeleton)[2][:,nodes]*100
        wrist = float(np.sqrt(np.square(positions[i,0]-positions[j,0]).sum(-1).mean()))
        rotation,face = deps['physical'](torch.from_numpy(motion[None]),**norm)
        angular,_ = deps['temporal'](rotation,face,metric.DT)
        d3 = angular[2][0,:,left].square().sum(-1).mean(-1)
        return positions[:,1],dict(wrist_rms_cm=wrist,cross_seam_d3=float(d3[:3].mean()),exit33_d3=float(d3[3]))

    control_right,control = measure(base)
    rows = {}
    for label,values in (('full',delta),('projected',projected),('orthogonal',delta-projected)):
        trial = base.copy()
        trial[3:6,dims] = ((r0*Rotation.from_rotvec(values)).as_rotvec()-mean[dims])/scale[dims]
        right,result = measure(trial)
        pair.require(np.array_equal(control_right,right) and np.array_equal(trial[:3],base[:3])
                     and np.array_equal(trial[:,141:],base[:,141:]),'Held right wrist, prefix and expression')
        rows[label] = {key:value-control[key] for key,value in result.items()}
    joint.support.require_close(rows['full']['wrist_rms_cm'],anchor['wrist_deltas_cm']['early'],'v880 full early wrist')
    expected = anchor['rows']['early']['cross_seam_d3']-anchor['rows']['none']['cross_seam_d3']
    joint.support.require_close(rows['full']['cross_seam_d3'],expected,'v880 full early D3')
    return dict(rows=rows,projected_energy_fraction=float(np.square(projected).sum()/np.square(delta).sum()),
                wrist_retained=rows['projected']['wrist_rms_cm']/rows['full']['wrist_rms_cm'],
                d3_retained=rows['projected']['cross_seam_d3']/rows['full']['cross_seam_d3'])


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE)==SOURCE_SHA,'Bound v880')
    state = joint.read(SOURCE)
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(state['next_single_unit']==UNIT and pair.file_hash(CURRENT)==state['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Live entry and no active model run')
    pair.read_bound(state['prior_stop'])
    anchor = med.bound_json(state['result'])['rows']
    states = {880:state}
    for version in range(879,832,-1):
        states[version] = med.bound_json(states[version+1]['source_state'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        case=pair.CASE,frames=[30,33],joint='LArm',axis_fit='First right singular vector of baseline-to-right local relative logs, held for right-to-own.',
        hypothesis='The frozen first-contrast axis retains at least 75 percent of both observed left wrist shrinkage and cross-seam D3 increase in each contrast.',
        controls=['unmodified','full','projected','orthogonal'],cpu_threads=1,limit_seconds=LIMIT,
        label_reads=0,full_model_calls=0,training_steps=0,stop='Failed source, closure or time check. Keep STOP.'))
    try:
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np = deps['np']
        _,_,right,_,receipt = warm.verified_inputs(info,states,np)
        base,own,_ = warm.prior.oracle.load_pair(info,pair.CASE,joint.support.SOURCE,states[833]['new_capture_barrier'],
                                                 med.current_run.factorial.OUT,states[837]['generation'],np)
        baseline = np.concatenate((own[:30],base[30:]),axis=0)
        pair.require(np.array_equal(right[:30],own[:30]) and np.array_equal(baseline[:,141:],own[:,141:])
                     and np.array_equal(right[:,141:],own[:,141:]),'Same retained prefix and expression')
        audit = med.bound_json(states[845]['partial_target_free'])
        pair.require(audit['capture']==receipt,'Exact open right-history audit')
        mean,std = [np.load(pair.read_bound(dict(path=row['path'],sha256=row['sha256'],bytes=(ROOT/row['path']).stat().st_size)),
                           allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']),deps['names'],np)
        first = relative_logs(baseline,right,mean,std,deps)
        second = relative_logs(right,own,mean,std,deps)
        basis = np.linalg.svd(first, full_matrices=False)[2][0]
        contrasts = (('baseline_to_right',baseline,first),('right_to_own',right,second))
        rows = {name:measures(before,delta,(delta@basis)[:,None]*basis,skeleton,mean,std,metric,deps,anchor[name])
                for name,before,delta in contrasts}
        cosine = np.sum(first*second,axis=1)/(np.linalg.norm(first,axis=1)*np.linalg.norm(second,axis=1))
        pair.require(time.monotonic()-started<=LIMIT and not deps['torch'].cuda.is_initialized(),'Bounded CPU diagnostics')
        pair.save(OUT/'result.json',dict(status='COMPLETE_REAL_WARM_LARM_DIRECTION_CHECK',rows=rows,axis=basis.tolist(),
            local_relative_logs=[first.tolist(),second.tolist()],same_frame_cosines=cosine.tolist(),
            primary_supported=all(min(row['wrist_retained'],row['d3_retained'])>=.75 for row in rows.values()),
            seconds=round(time.monotonic()-started,3),quality_rows=0,label_reads=0,full_model_calls=0,training_steps=0,
            transfer_bytes=0,naturalness='UNKNOWN',coordination='UNKNOWN',contact='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__=='__main__':
    main()
