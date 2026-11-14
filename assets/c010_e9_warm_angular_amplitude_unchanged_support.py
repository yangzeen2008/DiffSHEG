"""Measure which unchanged joints make up the aggregate angular amplitude deficit."""
import os
import time

from assets import c010_e9_warm_angular_world_amplitude_conflict as prior


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT/'final_state.json'
SOURCE_SHA = 'fa95d2b1e522c3652e08013ad03784a1d3316747ce618507e75f8c6746b3ab09'
OUT = ROOT/'logs/c010_fm_e9_warm_angular_amplitude_unchanged_support_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_WARM_ANGULAR_AMPLITUDE_UNCHANGED_JOINT_SUPPORT'
LIMIT = 60


def analyze(case, control, labels, reference, deps):
    np, torch, names = deps['np'], deps['torch'], deps['names']
    target, stats = med.C._target(labels,case)
    norm = dict(mean_axis_angle=stats['aa_mean'].copy(),std_axis_angle=stats['aa_std'].copy(),
                face_mean=stats['face_mean'].copy(),face_std=stats['face_std'].copy())

    def squared_amplitude(value):
        rot,_ = deps['physical'](torch.from_numpy(value[None,30:40].astype(np.float64)),**norm)
        angles = deps['rotation_log'](rot[:,:,None].transpose(-1,-2)@rot[:,None,:])
        return angles.square().sum(-1).mean((0,1,2)).numpy()

    b,t = map(squared_amplitude,(control,target))
    base,target_rms = (float(np.sqrt(x.mean())) for x in (b,t))
    for value, key in ((base,'base'),(target_rms,'target')):
        joint.support.require_close(value,reference['angular_rms'][key],'Exact v870 amplitude anchors')
    gap = t-b
    output = {name:dict(base_rms=float(np.sqrt(p)),target_rms=float(np.sqrt(q)),gap_rad2=float(d),modified=name in prior.JOINTS)
              for name,p,q,d in zip(names,b,t,gap)}
    for name in prior.JOINTS:
        for field,other in (('base_rms','raw_base'),('target_rms','target')):
            joint.support.require_close(output[name][field],reference['joints'][name][other],'Exact changed joint anchor')
    joint.support.require_close(sum(row['gap_rad2'] for row in output.values())/47,target_rms**2-base**2,'Exact all-joint squared gap')
    return output


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    pair.require(pair.file_hash(SOURCE)==SOURCE_SHA,'Bound v870')
    state=joint.read(SOURCE)
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(state['next_single_unit']==UNIT and pair.file_hash(CURRENT)==state['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Live unit and no active run')
    pair.read_bound(state['prior_stop'])
    ref=med.bound_json(state['result'])['rows']
    states={870:state}
    for version in range(869,832,-1):
        states[version]=med.bound_json(states[version+1]['source_state'])
    info=pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        cases=['03000','04000'],frames=[30,40],joint_count=47,original_modified=prior.JOINTS,
        hypothesis='The unchanged joints below target in both cases account for at least 75 percent of the positive unchanged-joint squared amplitude gap in each case.',
        control='Keep modified-joint surplus and unchanged opposite-sign gaps in the exact total.',
        limit_seconds=LIMIT,cpu_threads=1,label_pack_loads=1,full_model_calls=0,training_steps=0,
        stop='Source, metric closure or budget failure. Preserve STOP.'))
    try:
        from assets import c010_e9_rhand_suffix_channel_oracle as oracle
        from utils import c010_arm_screen_metrics as metric

        deps=metric._dependencies()
        np=deps['np']
        a=oracle.load_pair(info,oracle.transfer.CASE,oracle.transfer.OUT,states[835]['generation'],med.current_run.OUT,states[838]['generation'],np)
        b=oracle.load_pair(info,pair.CASE,joint.support.SOURCE,states[833]['new_capture_barrier'],med.current_run.factorial.OUT,states[837]['generation'],np)
        with np.load(pair.read_bound(info['source_inputs']['loss_labels']),allow_pickle=False) as package:
            labels={key:package[key] for key in package.files}
        rows={key:analyze(case,np.concatenate((own[:30],base[30:]),axis=0),labels,ref[key],deps)
              for key,case,(base,own,_) in (('03000',oracle.transfer.CASE,a),('04000',pair.CASE,b))}
        stable=[name for name in deps['names'] if name not in prior.JOINTS and all(row[name]['gap_rad2']>0 for row in rows.values())]
        summary={}
        for key,row in rows.items():
            gap={name:v['gap_rad2'] for name,v in row.items()}
            positive=sum(value for name,value in gap.items() if name not in prior.JOINTS and value>0)
            common=sum(gap[name] for name in stable)
            summary[key]=dict(net_total_gap=sum(gap.values()),modified_net_gap=sum(gap[name] for name in prior.JOINTS),
                unchanged_net_gap=sum(value for name,value in gap.items() if name not in prior.JOINTS),unchanged_positive_gap=positive,
                stable_gap=common,stable_positive_share=common/positive,
                stable_ranked=sorted(stable,key=lambda name:gap[name],reverse=True))
        pair.require(time.monotonic()-started<=LIMIT and not deps['torch'].cuda.is_initialized(),'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_WARM_ANGULAR_AMPLITUDE_UNCHANGED_SUPPORT',rows=rows,summary=summary,
            stable_joints=stable,cases_supporting=sum(row['stable_positive_share']>=.75 for row in summary.values()),
            seconds=round(time.monotonic()-started,3),label_pack_loads=1,quality_rows=0,full_model_calls=0,training_steps=0,
            transfer_bytes=0,naturalness='UNKNOWN',coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__=='__main__':
    main()
