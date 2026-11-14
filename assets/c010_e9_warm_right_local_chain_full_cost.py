"""Score the fixed three-joint, three-frame right-wrist ancestry intervention."""
import os
import time

from assets import c010_e9_terminal_warm_window_cost_boundary as score
from assets import c010_e9_warm_wrist_centroid_chain as prior


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '0d5e45c83b4a52c4cf4d9719a02f237818e55fc877c11d1e5fff49b701380499'
OUT = ROOT / 'logs/c010_fm_e9_warm_right_local_chain_full_cost_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_WARM_RIGHT_LOCAL_CHAIN_FULL_COST'
LIMIT = 60
JOINTS = ('RShoulder','RArm','RArm1')


def evaluate(case, base, own, receipt, labels, skeleton, physical, old, metric):
    deps = metric._dependencies()
    np, torch = deps['np'], deps['torch']
    names = deps['names']
    target, statistics = med.C._target(labels,case)
    statistics = {key:value.copy() for key,value in statistics.items()}
    pair.require(physical['groups']['right_local'] == list(JOINTS), 'Exact v866 right local group')
    dims = [3*names.index(name)+axis for name in JOINTS for axis in range(3)]
    control = np.concatenate((own[:30],base[30:]),axis=0)
    right = control.copy()
    right[30:33,dims] = own[30:33,dims]
    full = control.copy()
    full[30:33,:141] = own[30:33,:141]
    motions = {'none':control,'right_local':right,'full_pose':full}
    inputs = dict(target=target,statistics=statistics,skeleton=skeleton,receipt=receipt,target_sha256=old['target_sha256'],metric=metric)
    rows = {name:score.score_motion(value,**inputs) for name,value in motions.items()}
    for new, former in (('none','none'),('full_pose','both')):
        for key,value in old['rows'][former]['costs'].items():
            joint.support.require_close(rows[new]['costs'][key],value,'Exact v859 control cost')
    comparison = score.comparison(rows['right_local'],rows['none'])
    versus_full = score.comparison(rows['right_local'],rows['full_pose'])
    groups = deps['groups'](names)[0]
    norm = dict(mean_axis_angle=statistics['aa_mean'],std_axis_angle=statistics['aa_std'],
                face_mean=statistics['face_mean'],face_std=statistics['face_std'])

    def jerk(value):
        rot,face = deps['physical'](torch.from_numpy(value[None].astype(np.float64)),**norm)
        return deps['temporal'](rot,face,metric.DT)[0][2][0,27:37]

    truth = jerk(target)
    error = {}
    for name,motion in motions.items():
        prediction = jerk(motion)
        error[name] = {group:(prediction[:,list(groups[group])]-truth[:,list(groups[group])]).square().sum(-1).mean(-1).tolist()
                       for group in ('left_arm','right_arm')}
        if name == 'right_local':
            for group in ('left_arm','right_arm'):
                np.testing.assert_allclose(prediction[:3,list(groups[group])].square().sum(-1).mean(-1).numpy(),
                                           physical['rows']['001']['cross_seam_d3'][group],rtol=1e-10,atol=1e-9)
    deltas = {group:[v-b for v,b in zip(values,error['none'][group])] for group,values in error['right_local'].items()}
    pair.require(all(v == 0 for v in deltas['left_arm']) and comparison['warm_wrist_amplitude_error']['Left'] == 0
                 and all(value == 0 for key,value in comparison['cost_deltas'].items() if 'face_' in key or 'mouth_jaw' in key or 'other_face' in key),
                 'Exact held left local jerk, wrist amplitude and expression costs')
    amp = comparison['warm_wrist_amplitude_error']['Right']
    jerk_right = comparison['derivative']['gesture_3']['right_arm']['warm_mean_delta']
    angle = comparison['seam_max_angles']['30']['right_arm']
    pose = comparison['warm_pose']['right_arm']
    passes = amp < 0 and jerk_right < 0 and max(angle,pose,deltas['right_arm'][2]) <= 0
    changes = comparison['cost_deltas'].values()
    return dict(case=case,scores=rows,versus_none=comparison,versus_full=versus_full,endpoint_errors=error,
                endpoint_delta=deltas,gate_pass=passes,cost_counts=[sum(v<0 for v in changes),sum(v>0 for v in changes),sum(v==0 for v in changes)])


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE)==SOURCE_SHA,'Bound v866')
    state = joint.read(SOURCE)
    owner = prior.prior.prior.prior.owner
    pair.require(state['next_single_unit']==UNIT and pair.file_hash(CURRENT)==state['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Live source and no active run')
    pair.read_bound(state['prior_stop'])
    physical = med.bound_json(state['result'])['rows']
    states = {866:state}
    for version in range(865,832,-1):
        states[version] = med.bound_json(states[version+1]['source_state'])
    old = med.bound_json(states[859]['result'])['results']
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        cases=['03000','04000'],joints=JOINTS,frames=[30,33],controls=['none','full_pose'],packets=6,cost_fields=289,
        gate='Right wrist amplitude and scoped D3 GT error decrease. Right scoped pose, first seam max and endpoint 32 GT error do not increase. Left wrist amplitude, left D3 and expression remain exact.',
        cpu_threads=1,limit_seconds=LIMIT,label_pack_loads=1,full_model_calls=0,training_steps=0,transfer_bytes=0,
        stop='Failed binding, invariant or budget check. Retain STOP.'))
    try:
        from assets import c010_e9_rhand_suffix_channel_oracle as oracle
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np = deps['np']
        pair.read_bound(info['source_inputs']['metric_producer'])
        a = oracle.load_pair(info,oracle.transfer.CASE,oracle.transfer.OUT,states[835]['generation'],med.current_run.OUT,states[838]['generation'],np)
        b = oracle.load_pair(info,pair.CASE,joint.support.SOURCE,states[833]['new_capture_barrier'],med.current_run.factorial.OUT,states[837]['generation'],np)
        with np.load(pair.read_bound(info['source_inputs']['loss_labels']),allow_pickle=False) as package:
            labels = {key:package[key] for key in package.files}
        rows = {'03000':evaluate(oracle.transfer.CASE,*a,labels,med.bound_json(oracle.transfer.SOURCE),physical['03000'],old['03000'],metric),
                '04000':evaluate(pair.CASE,*b,labels,med.bound_json(info['proposed_contract']['source_binding']),physical['04000'],old['04000'],metric)}
        pair.require(time.monotonic()-started<=LIMIT and not deps['torch'].cuda.is_initialized(),'Bounded CPU scoring')
        pair.save(OUT/'result.json',dict(status='COMPLETE_WARM_RIGHT_LOCAL_CHAIN_FULL_COST',rows=rows,
            cases_passing=sum(row['gate_pass'] for row in rows.values()),packets=6,cost_fields=289,new_paired_cost_rows=2*289,
            seconds=round(time.monotonic()-started,3),label_pack_loads=1,full_model_calls=0,training_steps=0,transfer_bytes=0,
            naturalness='UNKNOWN',coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__=='__main__':
    main()
