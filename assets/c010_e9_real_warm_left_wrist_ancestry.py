"""Factor the left-wrist response of two real history contrasts at their FK outputs."""
import os
import time

from assets import c010_e9_real_warm_history_wrist_direction as prior
from assets import c010_e9_rhand_left_geometry_support as geometry


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT/'final_state.json'
SOURCE_SHA = '9935350d254ffe45ad9e6566363e3f203c6b3f36f12ec9c5d0a466078829f4ca'
OUT = ROOT/'logs/c010_fm_e9_real_warm_left_wrist_ancestry_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_REAL_WARM_HISTORY_LEFT_WRIST_ANCESTRY_ATTRIBUTION'
LIMIT = 60


def analyze(before, after, skeleton, mean, std, metric, deps, anchor):
    np, torch, names = deps['np'], deps['torch'], deps['names']
    arms = {side:set(geometry.wrist_ancestors(skeleton,names,side)) for side in ('L','R')}
    groups = {'local':arms['L']-arms['R'], 'shared':arms['L']&arms['R']}
    pair.require({key:{names[i] for i in ids} for key,ids in groups.items()}
                 == {'local':{'LShoulder','LArm','LArm1'},'shared':{'Spine'}},'Exact left FK ancestry')
    dims = {key:[3*i+axis for i in sorted(ids) for axis in range(3)] for key,ids in groups.items()}
    hands = [skeleton['joint_nodes'][names.index(name)] for name in ('LHand','RHand')]
    i,j = np.triu_indices(10,1)
    norm = dict(mean_axis_angle=mean,std_axis_angle=std,face_mean=np.zeros(51),face_std=np.ones(51))
    left_ids = list(deps['groups'](names)[0]['left_arm'])

    def measure(motion):
        aa = (motion[3:,:141].astype(np.float64)*np.maximum(std,.01)+mean).reshape(10,47,3)
        xyz = deps['fk'](aa,skeleton)[2][:,hands]*100
        rms = np.sqrt(np.square(xyz[i]-xyz[j]).sum(-1).mean(0))
        early,late = xyz[:3],xyz[3:]
        e,l = early.mean(0),late.mean(0)
        spread = np.square(early-e).sum(0).sum(-1)+np.square(late-l).sum(0).sum(-1)
        gap = e-l
        rot,face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)),**norm)
        angular,_ = deps['temporal'](rot,face,metric.DT)
        jerk = angular[2][0,:,left_ids].square().sum(-1).mean(-1)
        return xyz,dict(rms_cm=rms.tolist(),centroid_gap_squared_cm2=np.square(gap).sum(-1).tolist(),
                        spread_squared_cm2=spread.tolist(),left_cross_seam_d3=float(jerk[:3].mean()),
                        left_inside_warm_d3=float(jerk[3:].mean()))

    base = before[27:40].copy()
    variants = {'baseline':base}
    for label,keys in (('local',('local',)),('shared',('shared',)),('both',('local','shared'))):
        selected = [index for key in keys for index in dims[key]]
        trial = base.copy()
        trial[3:,selected] = after[30:40,selected]
        variants[label] = trial
    positions, rows = {}, {}
    for label,motion in variants.items():
        positions[label],rows[label] = measure(motion)
    factual,factual_row = measure(after[27:40])
    pair.require(np.array_equal(positions['both'][:,0],factual[:,0])
                 and np.array_equal(positions['local'][:,1],positions['baseline'][:,1]),
                 'All left position support restored, and right wrist held by local-only')
    joint.support.require_close(rows['both']['rms_cm'][0]-rows['baseline']['rms_cm'][0],anchor['rms_delta_cm'],'v877 left RMS closure')
    local = rows['local']['rms_cm'][0]-rows['baseline']['rms_cm'][0]
    shared = rows['shared']['rms_cm'][0]-rows['baseline']['rms_cm'][0]
    total = rows['both']['rms_cm'][0]-rows['baseline']['rms_cm'][0]
    interaction = total-local-shared
    return dict(rows=rows,factual=factual_row,local_left_rms_delta=local,shared_left_rms_delta=shared,
                full_left_rms_delta=total,interaction_left_rms_delta=interaction,retained_fraction=local/total,
                exact_right_wrist_local_only=True,exact_left_wrist_both=True)


def main():
    started=time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    pair.require(pair.file_hash(SOURCE)==SOURCE_SHA,'Bound v877')
    state=joint.read(SOURCE)
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(state['next_single_unit']==UNIT and pair.file_hash(CURRENT)==state['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Live entry and no active run')
    pair.read_bound(state['prior_stop'])
    anchor=med.bound_json(state['result'])
    states={877:state}
    for version in range(876,832,-1):
        states[version]=med.bound_json(states[version+1]['source_state'])
    info=pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        case=pair.CASE,frames=[30,40],steps=['baseline_to_right','right_to_own'],cells_per_step=4,
        hypothesis='Replacing only left local wrist ancestors retains at least 75 percent of the left wrist RMS decrease on both observed history contrasts.',
        limits=dict(cpu_threads=1,seconds=LIMIT),labels=0,training_steps=0,full_model_calls=0,
        stop='Failed ancestry, closure, or time limit. Keep STOP.'))
    try:
        from utils import c010_arm_screen_metrics as metric

        deps=metric._dependencies()
        np=deps['np']
        _,_,right,_,receipt=warm.verified_inputs(info,states,np)
        base,own,_=warm.prior.oracle.load_pair(info,pair.CASE,joint.support.SOURCE,states[833]['new_capture_barrier'],
                                               med.current_run.factorial.OUT,states[837]['generation'],np)
        control=np.concatenate((own[:30],base[30:]),axis=0)
        pair.require(np.array_equal(right[:30],own[:30]) and np.array_equal(control[:,141:],right[:,141:])
                     and np.array_equal(right[:,141:],own[:,141:]),'Held factual prefix and expression')
        audit=med.bound_json(states[845]['partial_target_free'])
        pair.require(audit['capture']==receipt,'Exact completed right-history audit')
        mean,std=[np.load(pair.read_bound(dict(path=row['path'],sha256=row['sha256'],bytes=(ROOT/row['path']).stat().st_size)),
                          allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton=metric._source(med.bound_json(info['proposed_contract']['source_binding']),deps['names'],np)
        rows={label:analyze(before,after,skeleton,mean,std,metric,deps,old)
              for label,before,after,old in zip(('baseline_to_right','right_to_own'),(control,right),(right,own),anchor['rows']['left']['stages'])}
        pair.require(time.monotonic()-started<=LIMIT and not deps['torch'].cuda.is_initialized(),'Bounded CPU FK')
        pair.save(OUT/'result.json',dict(status='COMPLETE_REAL_WARM_LEFT_WRIST_ANCESTRY_ATTRIBUTION',rows=rows,
            primary_supported=all(row['retained_fraction']>=.75 for row in rows.values()),factorial_cells=8,
            seconds=round(time.monotonic()-started,3),quality_rows=0,label_reads=0,full_model_calls=0,training_steps=0,
            transfer_bytes=0,naturalness='UNKNOWN',coordination='UNKNOWN',contact='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__=='__main__':
    main()
