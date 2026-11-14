"""Score the other already bracketed root of the fixed v873 finger shape."""
import os
import time
from unittest.mock import patch

from assets import c010_e9_lhandp2_fixed_shape_bound as prior


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT/'final_state.json'
SOURCE_SHA = 'b5fa8b1a5d2215db6fd53924037ff01ae8a52c817af0cf293aa859f0bca30a48'
OUT = ROOT/'logs/c010_fm_e9_lhandp2_fixed_shape_other_root_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_WARM_LHANDP2_FIXED_SHAPE_ROOT_CONFLICT_BOUND'
LIMIT = 60


def evaluate(case, candidate, bound, receipt, skeleton, labels, v869, root_row, metric, scorer):
    deps = metric._dependencies()
    np,torch = deps['np'],deps['torch']
    solver = root_row['solver']
    chosen = solver['chosen_root_rad']
    other, = [root for root in solver['grid_bracket_roots'] if root != chosen]
    pair.require(other*chosen<0 and abs(other)>abs(chosen) and abs(other)<=prior.MAX_RAD,'Use only the other frozen root')

    def frozen_candidate(original, goal, stats, actual_deps):
        from scipy.spatial.transform import Rotation

        pair.require(actual_deps is deps and goal==bound['added_gap'],'Same frozen amplitude target')
        index = deps['names'].index(prior.JOINT)
        dims = slice(3*index,3*index+3)
        norm = dict(mean_axis_angle=stats['aa_mean'].copy(),std_axis_angle=stats['aa_std'].copy(),
                    face_mean=stats['face_mean'].copy(),face_std=stats['face_std'].copy())
        rot,_ = deps['physical'](torch.from_numpy(original[None,30:40].astype(np.float64)),**norm)
        shape = np.asarray(solver['shape'])
        selected = np.flatnonzero(shape)
        pair.require(selected.tolist()==[3,4,5,6],'Same original shape support')
        q = rot[0,:,index].numpy()
        axis = np.asarray(solver['axis'])
        matrices = q@Rotation.from_rotvec(other*shape[:,None]*axis).as_matrix()
        corrected = Rotation.from_matrix(matrices[selected]).as_rotvec()
        output = original.copy()
        output[30+selected,dims] = (corrected-stats['aa_mean'][dims])/np.maximum(stats['aa_std'][dims],.01)
        return output,dict(solver,chosen_root_rad=other)

    with patch.object(prior,'find_candidate',frozen_candidate):
        result = prior.evaluate(case,candidate,bound['added_gap'],bound['capacities'][prior.JOINT],receipt,
                                skeleton,labels,v869,metric,scorer)
    result['versus_smaller_root'] = scorer.comparison(result['score'],root_row['score'])
    values = result['versus_v869']['cost_deltas'].values()
    result['cost_counts'] = [sum(v<0 for v in values),sum(v>0 for v in values),sum(v==0 for v in values)]
    return result


def main():
    started=time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    pair.require(pair.file_hash(SOURCE)==SOURCE_SHA,'Bound v873')
    state=joint.read(SOURCE)
    from assets import c010_e9_terminal_warm_window_owner as owner
    from assets import c010_e9_terminal_warm_window_cost_boundary as scorer
    from assets import c010_e9_warm_right_local_boundary_extension as extension

    pair.require(state['next_single_unit']==UNIT and pair.file_hash(CURRENT)==state['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Live unit and no active run')
    pair.read_bound(state['prior_stop'])
    pair.require(med.bound_json(state['claim'])['implementation_sha256']==pair.file_hash(prior.__file__),'Original fixed-shape scorer')
    old=med.bound_json(state['result'])['rows']
    states={873:state}
    for version in range(872,832,-1):
        states[version]=med.bound_json(states[version+1]['source_state'])
    bounds=med.bound_json(states[872]['result'])['rows']
    v869=med.bound_json(states[869]['result'])['rows']
    hashes=med.bound_json(states[869]['candidates'])['sha256']
    info=pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        cases=prior.prior.CASES,joint=prior.JOINT,frames=[33,37],trials=2,root_rule='Other v873 bracket only, no search.',
        hypothesis='The other fixed-shape root restores the same aggregate amplitude without increasing original screened finger costs in either case.',
        costs_per_contrast=289,limit_seconds=LIMIT,cpu_threads=1,label_pack_loads=1,full_model_calls=0,training_steps=0,
        stop='Failed frozen root, invariance or metric check. Keep STOP.'))
    try:
        from assets import c010_e9_rhand_suffix_channel_oracle as oracle
        from utils import c010_arm_screen_metrics as metric

        deps=metric._dependencies()
        np=deps['np']
        a=oracle.load_pair(info,oracle.transfer.CASE,oracle.transfer.OUT,states[835]['generation'],med.current_run.OUT,states[838]['generation'],np)
        b=oracle.load_pair(info,pair.CASE,joint.support.SOURCE,states[833]['new_capture_barrier'],med.current_run.factorial.OUT,states[837]['generation'],np)
        with np.load(pair.read_bound(info['source_inputs']['loss_labels']),allow_pickle=False) as package:
            labels={key:package[key] for key in package.files}
        rows={}
        for key,case,(base,own,receipt),source in (('03000',oracle.transfer.CASE,a,oracle.transfer.SOURCE),
                ('04000',pair.CASE,b,info['proposed_contract']['source_binding'])):
            candidate,_=extension.extension(base,own,deps['names'],np)
            pair.require(pair.array_hash(candidate)==hashes[key],'Exact v869 input')
            rows[key]=evaluate(case,candidate,bounds[key],receipt,med.bound_json(source),labels,v869[key],old[key],metric,scorer)
        pair.require(time.monotonic()-started<=LIMIT and not deps['torch'].cuda.is_initialized(),'Bounded CPU evaluation')
        pair.save(OUT/'result.json',dict(status='COMPLETE_LHANDP2_FIXED_SHAPE_ROOT_CONFLICT_BOUND',rows=rows,
            cases_passing=sum(row['screened'] for row in rows.values()),new_paired_cost_rows=578,label_pack_loads=1,
            seconds=round(time.monotonic()-started,3),full_model_calls=0,training_steps=0,transfer_bytes=0,
            naturalness='UNKNOWN',coordination='UNKNOWN',contact='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__=='__main__':
    main()
