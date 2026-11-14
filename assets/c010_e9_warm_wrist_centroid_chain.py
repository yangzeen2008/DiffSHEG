"""Factor the first-three-frame wrist response by disjoint FK ancestry groups."""
from itertools import product
import os
import time

from assets import c010_e9_rhand_left_geometry_support as geometry
from assets import c010_e9_warm_wrist_pair_support as prior


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '9a6415bcb269bf0f87c3dd6434f4c33bdd1dadbc8bfd76b766f9c679a0360b87'
OUT = ROOT / 'logs/c010_fm_e9_warm_wrist_centroid_chain_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_WARM_WRIST_CENTROID_CHAIN_SUPPORT'
LIMIT = 60
SIDES = ('Left','Right')


def evaluate(base, own, skeleton, scales, anchors, metric, deps):
    np, torch, names = deps['np'], deps['torch'], deps['names']
    skeleton = metric._source(skeleton,names,np)
    left,right = (set(geometry.wrist_ancestors(skeleton,names,side)) for side in ('L','R'))
    groups = {'shared':left&right,'left_local':left-right,'right_local':right-left}
    pair.require(all(groups.values()),'Three nonempty FK ancestry groups')
    channels = {key:[3*j+a for j in sorted(ids) for a in range(3)] for key,ids in groups.items()}
    control = np.concatenate((own[27:30],base[30:40]),axis=0)
    hands = [skeleton['joint_nodes'][names.index(key)] for key in ('LHand','RHand')]
    i,j = np.triu_indices(10,1)
    gesture = deps['groups'](names)[0]
    norm = dict(mean_axis_angle=scales[0],std_axis_angle=scales[1],face_mean=np.zeros(51),face_std=np.ones(51))

    def measure(motion):
        aa = (motion[3:,:141].astype(np.float64)*np.maximum(scales[1],.01)+scales[0]).reshape(10,47,3)
        wrist = deps['fk'](aa,skeleton)[2][:,hands]*100
        distance = np.square(wrist[i]-wrist[j]).sum(-1)
        gap = np.square(wrist[:3].mean(0)-wrist[3:].mean(0)).sum(-1)
        rotation,face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)),**norm)
        angular,_ = deps['temporal'](rotation,face,metric.DT)
        d3 = {}
        angles = {}
        for side in ('left_arm','right_arm'):
            ids = list(gesture[side])
            d3[side] = angular[2][0,:3,ids].square().sum(-1).mean(-1).tolist()
            angles[side] = float(torch.linalg.vector_norm(angular[0][0,2,ids],dim=-1).max()*metric.DT)
        return wrist,dict(rms_cm=np.sqrt(distance.mean(0)).tolist(),centroid_gap_squared_cm2=gap.tolist(),
                         first_seam_angle=angles,cross_seam_d3=d3)

    full = control.copy()
    full[3:6,:141] = own[30:33,:141]
    full_wrist,full_metrics = measure(full)
    positions,rows = {},{}
    for toggles in product((0,1),repeat=3):
        key = ''.join(str(bit) for bit in toggles)
        motion = control.copy()
        for bit,dims in zip(toggles,channels.values()):
            if bit:
                motion[3:6,dims] = own[30:33,dims]
        positions[key],rows[key] = measure(motion)
    pair.require(np.array_equal(positions['111'],full_wrist) and np.array_equal(positions['001'][:,0],positions['000'][:,0])
                 and np.array_equal(positions['010'][:,1],positions['000'][:,1]),'Exact FK support and opposite hand invariance')
    for index,side in enumerate(SIDES):
        for name,values in (('none',rows['000']),('both',rows['111'])):
            joint.support.require_close(values['rms_cm'][index],anchors[name][side]['rms_cm'],'Exact v865 world RMS')
    deltas = {key:{'rms_cm':[v-b for v,b in zip(row['rms_cm'],rows['000']['rms_cm'])],
                    'centroid_gap_squared_cm2':[v-b for v,b in zip(row['centroid_gap_squared_cm2'],rows['000']['centroid_gap_squared_cm2'])],
                    'cross_seam_d3':{side:[v-b for v,b in zip(values,rows['000']['cross_seam_d3'][side])]
                                    for side,values in row['cross_seam_d3'].items()},
                    'first_seam_angle':{side:v-rows['000']['first_seam_angle'][side] for side,v in row['first_seam_angle'].items()}}
              for key,row in rows.items()}
    fraction = deltas['001']['rms_cm'][1]/deltas['111']['rms_cm'][1]
    return dict(groups={key:[names[j] for j in sorted(ids)] for key,ids in groups.items()},rows=rows,deltas=deltas,
                full_pose_anchor=full_metrics,exact_left_positions_right_local=True,right_local_retained_fraction=fraction,
                primary_supported=fraction>=.75 and deltas['001']['rms_cm'][0]==0)


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE)==SOURCE_SHA,'Bound v865')
    state = joint.read(SOURCE)
    owner = prior.prior.prior.owner
    pair.require(state['next_single_unit']==UNIT and pair.file_hash(CURRENT)==state['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Live unit and no active run')
    pair.read_bound(state['prior_stop'])
    old = med.bound_json(state['result'])['rows']
    states = {865:state}
    for version in range(864,832,-1):
        states[version] = med.bound_json(states[version+1]['source_state'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        samples=['03000','04000'],cells=16,bit_order=['shared','left_local','right_local'],frames=[30,33],
        hypothesis='The right-only FK chain retains at least 75 percent of the full three-frame right wrist RMS reduction in both samples and preserves left positions exactly.',
        costs=['wrist RMS and centroid gaps','both arms seam maximum and D3'],limit_seconds=LIMIT,cpu_threads=1,
        stop='Source, identity or time failure. Preserve STOP.',full_model_calls=0,training_steps=0,label_reads=0))
    try:
        from assets import c010_e9_rhand_suffix_channel_oracle as oracle
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np = deps['np']
        audit = med.bound_json(states[845]['partial_target_free'])
        scales = [np.load(pair.read_bound(dict(path=x['path'],sha256=x['sha256'],bytes=(ROOT/x['path']).stat().st_size)),
                          allow_pickle=False).reshape(141) for x in audit['stats']]
        b30,o30,_ = oracle.load_pair(info,oracle.transfer.CASE,oracle.transfer.OUT,states[835]['generation'],med.current_run.OUT,states[838]['generation'],np)
        b40,o40,_ = oracle.load_pair(info,pair.CASE,joint.support.SOURCE,states[833]['new_capture_barrier'],med.current_run.factorial.OUT,states[837]['generation'],np)
        rows = {'03000':evaluate(b30,o30,med.bound_json(oracle.transfer.SOURCE),scales,old['03000'],metric,deps),
                '04000':evaluate(b40,o40,med.bound_json(info['proposed_contract']['source_binding']),scales,old['04000'],metric,deps)}
        pair.require(time.monotonic()-started<=LIMIT and not deps['torch'].cuda.is_initialized(),'Bounded CPU FK')
        pair.save(OUT/'result.json',dict(status='COMPLETE_WARM_WRIST_CENTROID_CHAIN_SUPPORT',rows=rows,
            cases_passing=sum(x['primary_supported'] for x in rows.values()),cells=16,seconds=round(time.monotonic()-started,3),
            label_reads=0,quality_rows=0,full_model_calls=0,training_steps=0,transfer_bytes=0,naturalness='UNKNOWN',coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__=='__main__':
    main()
