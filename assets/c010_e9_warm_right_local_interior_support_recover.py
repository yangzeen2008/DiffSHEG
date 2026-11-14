"""Resolve the v867 interior derivative regressions by exit-stencil endpoint."""
import os
import time

from assets import c010_e9_warm_right_local_chain_full_cost as prior


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'f8f281ff373330abe23c81245e7ea17c71098aa8fd313c4aef1a177023cf524b'
OUT = ROOT / 'logs/c010_fm_e9_warm_right_local_interior_support_LOCAL_20261112_v2'
UNIT = 'C010_FM_E9_WARM_RIGHT_LOCAL_INTERIOR_STENCIL_SUPPORT'
LIMIT = 60
FIELDS = (('velocity','speed_RMS_absolute_GT_error_m_s'),('acceleration','acceleration_RMS_absolute_GT_error_m_s2'),
          ('jerk','jerk_RMS_absolute_GT_error_m_s3'))


def analyze(case, base, own, skeleton, label, saved, metric, deps):
    np,torch,names = deps['np'],deps['torch'],deps['names']
    skeleton = metric._source(skeleton,names,np)
    target,stats = med.C._target(label,case)
    dims = [3*names.index(name)+axis for name in prior.JOINTS for axis in range(3)]
    base = np.concatenate((own[:30],base[30:]),axis=0)
    local = base.copy()
    local[30:33,dims] = own[30:33,dims]
    ids = list(deps['groups'](names)[0]['right_arm'])
    node = skeleton['joint_nodes'][names.index('RHand')]
    norm = dict(mean_axis_angle=stats['aa_mean'].copy(),std_axis_angle=stats['aa_std'].copy(),
                face_mean=stats['face_mean'].copy(),face_std=stats['face_std'].copy())

    def geometry(value):
        rotation,face = deps['physical'](torch.from_numpy(value[None].astype(np.float64)),**norm)
        angular = deps['temporal'](rotation,face,metric.DT)[0]
        aa = (value[:,:141].astype(np.float64)*np.maximum(stats['aa_std'],.01)+stats['aa_mean']).reshape(60,47,3)
        return angular,deps['fk'](aa,skeleton)[2][:,node]

    angular0,wrist0 = geometry(base)
    angular1,wrist1 = geometry(local)
    angular_t,wrist_t = geometry(target)
    results = {}
    for order,(angular_field,wrist_field) in enumerate(FIELDS,1):
        support = deps['support']('cold_start',order)
        endpoint = support['endpoints'].numpy()
        mask = support['masks']['interior'].numpy()
        exit_mask = mask & (endpoint>=33) & (endpoint<33+order)
        other = mask & ~exit_mask
        errors = [(pred[order-1][0,:,ids]-angular_t[order-1][0,:,ids]).square().sum(-1).mean(-1).numpy()
                  for pred in (angular0,angular1)]
        angle_delta = errors[1]-errors[0]
        local_key = f'native173/component_mse/gesture_{angular_field}/interior/right_arm'
        world_key = f'world_hand_errors/{wrist_field}/interior/RightHand'
        changes = saved['versus_none']['cost_deltas']
        angle_mean = float(angle_delta[mask].mean())
        joint.support.require_close(angle_mean,changes[local_key],'Exact native local interior delta')
        magnitudes = [np.square(np.diff(pos,n=order,axis=0)/metric.DT**order).sum(-1) for pos in (wrist0,wrist1,wrist_t)]
        wrist_delta = magnitudes[1]-magnitudes[0]
        inside = other & (endpoint>=30) & (endpoint<33)
        unchanged = other & ~inside
        pair.require(np.count_nonzero(angle_delta[unchanged]) == np.count_nonzero(wrist_delta[unchanged]) == 0,
                     'All interior changes confined to inside or exit stencils')
        outside_exit_exact = np.count_nonzero(angle_delta[other]) == np.count_nonzero(wrist_delta[other]) == 0
        rms0,rms1,rms_t = (float(np.sqrt(value[mask].mean())) for value in magnitudes)
        signed_rms = wrist_delta / (int(mask.sum())*(rms0+rms1))
        joint.support.require_close(float(signed_rms[mask].sum()),rms1-rms0,'Exact signed RMS decomposition')
        world_error = abs(rms1-rms_t)-abs(rms0-rms_t)
        joint.support.require_close(world_error,changes[world_key],'Exact native world interior error')
        results[angular_field] = dict(endpoints=endpoint[exit_mask].tolist(),interior_count=int(mask.sum()),
            angle_delta_each=angle_delta[exit_mask].tolist(),angle_mean_delta=angle_mean,
            wrist_rms_before=rms0,wrist_rms_after=rms1,wrist_rms_target=rms_t,wrist_rms_error_delta=world_error,
            wrist_signed_rms_contribution_each=signed_rms[exit_mask].tolist(),
            inside_endpoints=endpoint[inside].tolist(),inside_angle_delta=angle_delta[inside].tolist(),
            inside_wrist_signed_rms_contribution=signed_rms[inside].tolist(),outside_exit_exact=outside_exit_exact)
    return results


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE)==SOURCE_SHA,'Bound v867')
    state = joint.read(SOURCE)
    owner = prior.prior.prior.prior.prior.owner
    pair.require(state['next_single_unit']==UNIT and pair.file_hash(CURRENT)==state['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Live unit with no active continuation')
    pair.read_bound(state['prior_stop'])
    failed = OUT.with_name(OUT.name[:-2]+'v1')
    stop_sha = '2d4f32d7d4a7a335b8c9ad1544bfb15716768f064b689532d30b17e8e67fe478'
    claim_sha = '62c2be339f54699733d4d87a37ba13916bf58fc2e8b2cadc57cc59fd4f1e4019'
    pair.require(pair.file_hash(failed/'STOP.json')==stop_sha and pair.file_hash(failed/'claim.json')==claim_sha
                 and not (failed/'result.json').exists(),'Bound first attempt rejection')
    old = med.bound_json(state['result'])['rows']
    states = {867:state}
    for version in range(866,832,-1):
        states[version] = med.bound_json(states[version+1]['source_state'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        cases=['03000','04000'],joints=prior.JOINTS,frames=[30,33],exit_endpoints=[[33,34],[33,35],[33,36]],
        hypothesis='All native right-arm and right-wrist interior derivative deltas are carried by the stencils crossing the exit of the replaced band.',
        prior_stop_sha256=stop_sha,prior_claim_sha256=claim_sha,
        limit_seconds=LIMIT,cpu_threads=1,open_label_packs=1,full_model_calls=0,training_steps=0,transfer_bytes=0,
        stop='Reject source or closure mismatch and preserve STOP.'))
    try:
        from assets import c010_e9_rhand_suffix_channel_oracle as oracle
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np = deps['np']
        b30,o30,_ = oracle.load_pair(info,oracle.transfer.CASE,oracle.transfer.OUT,states[835]['generation'],med.current_run.OUT,states[838]['generation'],np)
        b40,o40,_ = oracle.load_pair(info,pair.CASE,joint.support.SOURCE,states[833]['new_capture_barrier'],med.current_run.factorial.OUT,states[837]['generation'],np)
        with np.load(pair.read_bound(info['source_inputs']['loss_labels']),allow_pickle=False) as package:
            labels = {key:package[key] for key in package.files}
        rows = {'03000':analyze(oracle.transfer.CASE,b30,o30,med.bound_json(oracle.transfer.SOURCE),labels,old['03000'],metric,deps),
                '04000':analyze(pair.CASE,b40,o40,med.bound_json(info['proposed_contract']['source_binding']),labels,old['04000'],metric,deps)}
        pair.require(time.monotonic()-started<=LIMIT and not deps['torch'].cuda.is_initialized(),'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_WARM_RIGHT_LOCAL_INTERIOR_STENCIL_SUPPORT',rows=rows,
            reconstructed_original_deltas=12,primary_supported=all(v['outside_exit_exact'] for row in rows.values() for v in row.values()),seconds=round(time.monotonic()-started,3),label_pack_loads=1,
            quality_rows=0,full_model_calls=0,training_steps=0,transfer_bytes=0,naturalness='UNKNOWN',coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__=='__main__':
    main()
