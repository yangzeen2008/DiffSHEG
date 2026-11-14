"""Resolve the native angular amplitude error of the fixed v869 extension."""
import os
import time

from assets import c010_e9_warm_right_local_boundary_extension as prior


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT/'final_state.json'
SOURCE_SHA = '2f4ce1f93365ef493d5b10fa8bf4dce1cd64b9b391d940d4ad1228c7fd19d439'
OUT = ROOT/'logs/c010_fm_e9_warm_angular_world_amplitude_conflict_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_WARM_RIGHT_LOCAL_ANGULAR_WORLD_AMPLITUDE_CONFLICT'
JOINTS = prior.prior.prior.JOINTS
KEY = 'native173/amplitude_absolute_error/block/30:40/gesture_pairwise_rms_radians/all'
LIMIT = 60


def evaluate(case, control, candidate, labels, saved, deps):
    np,torch,names = deps['np'],deps['torch'],deps['names']
    target,stats = med.C._target(labels,case)
    norm = dict(mean_axis_angle=stats['aa_mean'].copy(),std_axis_angle=stats['aa_std'].copy(),
                face_mean=stats['face_mean'].copy(),face_std=stats['face_std'].copy())

    def pair_energies(value):
        rot,_ = deps['physical'](torch.from_numpy(value[None,30:40].astype(np.float64)),**norm)
        return deps['rotation_log'](rot[:,:,None].transpose(-1,-2)@rot[:,None,:]).square().sum(-1)[0].numpy()

    before,after,truth = map(pair_energies,(control,candidate,target))
    diff = after-before
    indices = {name:names.index(name) for name in JOINTS}
    unaffected = [i for i in range(47) if i not in indices.values()]
    pair.require(np.count_nonzero(diff[:,:,unaffected])==0,'Unchanged joints exact')
    b,a,t = (float(np.sqrt(item.mean())) for item in (before,after,truth))
    error_delta = abs(a-t)-abs(b-t)
    joint.support.require_close(error_delta,saved['versus_none']['cost_deltas'][KEY],'Original native angular amplitude error delta')
    normalize = 100*47*(a+b)
    bands = (('original_three',slice(0,3)),('extension_four',slice(3,7)),('fixed_three',slice(7,10)))
    output = {}
    for name,index in indices.items():
        base,new,ref = (float(np.sqrt(value[:,:,index].mean())) for value in (before,after,truth))
        local = diff[:,:,index]
        cells = {}
        for i,(first,sel1) in enumerate(bands):
            for second,sel2 in bands[i:]:
                block = float(local[sel1,sel2].sum())
                if first!=second:
                    block += float(local[sel2,sel1].sum())
                cells[first+'__'+second] = block/normalize
        contribution = float(local.sum()/normalize)
        joint.support.require_close(sum(cells.values()),contribution,'Exact block-pair contribution')
        output[name] = dict(raw_base=base,raw_candidate=new,target=ref,base_signed=base-ref,candidate_signed=new-ref,
            local_abs_error_delta=abs(new-ref)-abs(base-ref),contribution_to_all_raw_delta=contribution,block_pair_contributions=cells)
    joint.support.require_close(sum(v['contribution_to_all_raw_delta'] for v in output.values()),a-b,'All-joint RMS closure')
    relevant = [v for v in output.values() if v['contribution_to_all_raw_delta']<0]
    return dict(angular_rms=dict(base=b,candidate=a,target=t,error_delta=error_delta),joints=output,
                world_wrist_error_delta_cm=saved['versus_none']['warm_wrist_amplitude_error']['Right'],
                under_amplitude_mechanism=b<t and a<t and bool(relevant) and all(v['base_signed']<0 for v in relevant))


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE)==SOURCE_SHA,'Bound v869')
    state = joint.read(SOURCE)
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(state['next_single_unit']==UNIT and pair.file_hash(CURRENT)==state['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Live unit and no active run')
    pair.read_bound(state['prior_stop'])
    candidate_ids = med.bound_json(state['candidates'])['sha256']
    original = med.bound_json(state['result'])['rows']
    states = {869:state}
    for version in range(868,832,-1):
        states[version] = med.bound_json(states[version+1]['source_state'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        cases=['03000','04000'],joints=JOINTS,frames=[30,40],ordered_pairs_including_self=100,
        hypothesis='In both cases the all-joint aggregate and every modified joint contributing to its raw amplitude decrease were already below target.',
        limit_seconds=LIMIT,cpu_threads=1,label_pack_loads=1,full_model_calls=0,training_steps=0,transfer_bytes=0,
        stop='Failed candidate SHA or native metric closure. Retain STOP.'))
    try:
        from assets import c010_e9_rhand_suffix_channel_oracle as oracle
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np = deps['np']
        sources = {
            '03000':(oracle.transfer.CASE,oracle.load_pair(info,oracle.transfer.CASE,oracle.transfer.OUT,states[835]['generation'],
                                   med.current_run.OUT,states[838]['generation'],np)),
            '04000':(pair.CASE,oracle.load_pair(info,pair.CASE,joint.support.SOURCE,states[833]['new_capture_barrier'],
                                   med.current_run.factorial.OUT,states[837]['generation'],np))}
        candidates = {}
        for key,(case,(base,own,_)) in sources.items():
            candidate,_ = prior.extension(base,own,deps['names'],np)
            pair.require(pair.array_hash(candidate)==candidate_ids[key],'Exact previously scored candidate')
            candidates[key] = case,np.concatenate((own[:30],base[30:]),axis=0),candidate
        with np.load(pair.read_bound(info['source_inputs']['loss_labels']),allow_pickle=False) as package:
            labels = {key:package[key] for key in package.files}
        rows = {key:evaluate(case,control,candidate,labels,original[key],deps) for key,(case,control,candidate) in candidates.items()}
        pair.require(time.monotonic()-started<=LIMIT and not deps['torch'].cuda.is_initialized(),'Bounded CPU arithmetic')
        pair.save(OUT/'result.json',dict(status='COMPLETE_WARM_ANGULAR_WORLD_AMPLITUDE_CONFLICT',rows=rows,
            cases_supporting=sum(row['under_amplitude_mechanism'] for row in rows.values()),seconds=round(time.monotonic()-started,3),
            quality_rows=0,label_pack_loads=1,full_model_calls=0,training_steps=0,transfer_bytes=0,naturalness='UNKNOWN',coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__=='__main__':
    main()
