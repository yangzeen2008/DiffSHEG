"""Identify the left wrist's exact FK support on the two current E9 pairs."""
import os
import sys
import time

from assets import c010_e9_rhand_suffix_channel_oracle as prior


pair,med,transfer,joint,C = prior.pair,prior.med,prior.transfer,prior.joint,prior.C
ROOT = pair.ROOT
OUT = ROOT/'logs/c010_fm_e9_rhand_left_geometry_support_LOCAL_20261112_v1'
SOURCE_SHA = '0767f7ae761e2e26e2548e713f892e914cc35aeae6ff45126e04b271fad733fe'
PROFILES = ('left_arm_only','ancestors_only','both')


def wrist_ancestors(source,names,side):
    indices = {node:i for i,node in enumerate(source['joint_nodes'])}
    node = source['nodes'][source['joint_nodes'][names.index(side+'Hand')]]['parent']
    result = []
    while node>=0:
        if node in indices:
            result.append(indices[node])
        node = source['nodes'][node]['parent']
    return tuple(reversed(result))


def replace(candidate,base,joints):
    dims = [3*i+axis for i in joints for axis in range(3)]
    motion = candidate.copy()
    motion[30:,dims] = base[30:,dims]
    return motion


def positions(motion,stats,source,deps):
    np = deps['np']
    raw = (motion[:,:141].astype(np.float64)*np.maximum(stats['aa_std'],.01)+stats['aa_mean']).reshape(60,47,3)
    return deps['fk'](raw,source)[2]


def pair_rms_change(base,candidate,target,np):
    start,stop = 30,40
    i,j = np.triu_indices(stop-start,1)
    edges = lambda v:(v[start+i]-v[start+j])*100
    b,c,t = (edges(value) for value in (base,candidate,target))
    rms = lambda v:float(np.sqrt(np.square(v).sum(-1).mean()))
    a,z,g = map(rms,(b,c,t))
    delta = c-b
    normalizer = a+z
    cross = float((2*b*delta).sum(-1).mean())/normalizer
    self_term = rms(delta)**2/normalizer
    joint.support.require_close(cross+self_term,z-a,'Signed FK amplitude change identity')
    return dict(baseline_rms=a,candidate_rms=z,target_rms=g,change=z-a,cross_contribution=cross,
                paired_energy_contribution=self_term,absolute_error_change=abs(z-g)-abs(a-g))


def analyze(case,values,original,active,source,label,metric,earlier):
    deps = metric._dependencies()
    np = deps['np']
    names = deps['names']
    source = metric._source(source,names,np)
    left = deps['groups'](names)[0]['left_arm']
    left_ancestry = wrist_ancestors(source,names,'L')
    right_ancestry = wrist_ancestors(source,names,'R')
    extra = tuple(i for i in left_ancestry if i not in left)
    mask = dict(left_arm_only=left,ancestors_only=extra,both=left+extra)
    b,c,arm = values
    target,stats = C._target(label,case)
    stats = {key:value.copy() for key,value in stats.items()}
    p_base,p_own,p_true = (positions(motion,stats,source,deps) for motion in (b,c,target))
    left_hand = source['joint_nodes'][names.index('LHand')]
    right_hand = source['joint_nodes'][names.index('RHand')]
    base,own = med.flatten(original),med.flatten(active)
    results = dict(modeled_left_position_ancestors=[names[i] for i in left_ancestry],
                   shared_modeled_position_ancestors=[names[i] for i in extra if i in right_ancestry],
                   added_non_left_ancestors=[names[i] for i in extra],profiles={})
    by_profile = {}
    for name,indices in mask.items():
        motion = replace(c,b,indices)
        pair.require(np.array_equal(motion[:30],c[:30]),'Exact first commit preserved')
        predicted = positions(motion,stats,source,deps)
        geometry = pair_rms_change(p_base[:,left_hand],predicted[:,left_hand],p_true[:,left_hand],np)
        if name=='both':
            pair.require(np.array_equal(predicted[30:,left_hand],p_base[30:,left_hand]),'All left position ancestry restored')
        packet = metric.produce(motion,target,stats,source,conditions_sha256=arm['conditions_sha256'],noise_sha256=C.digest(arm['draws']))
        pair.require(packet['target_sha256']==original['target_sha256']==active['target_sha256'],'Same original scorer target')
        cost = med.flatten(packet)
        pair.require(len(cost)==289 and cost.keys()==base.keys()==own.keys(),'All 289 score axes')
        delta = {k:cost[k]-base[k] for k in cost}
        if name!='ancestors_only':
            joint.support.require_close(delta[prior.LEFT_D3],earlier['profiles']['right_only']['versus_original_baseline'][prior.LEFT_D3],
                                        'Exact left local D3 baseline suffix')
        joint.support.require_close(geometry['absolute_error_change'],delta[prior.LEFT_AMP],'Exact original world amplitude error')
        by_profile[name] = cost
        results['profiles'][name] = dict(restored_joints=[names[i] for i in indices],packet=packet,
                  versus_baseline=delta,versus_candidate={k:cost[k]-own[k] for k in cost},left_world_amplitude=geometry,
                  right_wrist_max_position_change_cm=float(np.linalg.norm(predicted[30:,right_hand]-p_own[30:,right_hand],axis=-1).max()*100),
                  counts=dict(decreased=sum(v<0 for v in delta.values()),increased=sum(v>0 for v in delta.values()),equal=sum(v==0 for v in delta.values())))
    results['interaction'] = {k:by_profile['both'][k]-by_profile['left_arm_only'][k]-by_profile['ancestors_only'][k]+own[k] for k in base}
    left_only = results['profiles']['left_arm_only']['versus_baseline']
    results['criteria'] = dict(left_d3_not_regressed=left_only[prior.LEFT_D3]<=0,left_amplitude_not_regressed=left_only[prior.LEFT_AMP]<=0,
                               left_amplitude_exact_baseline=left_only[prior.LEFT_AMP]==0)
    return results


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    source_state = prior.OUT/'final_state.json'
    pair.require(pair.file_hash(source_state)==SOURCE_SHA,'Bound v843 source')
    latest = joint.read(source_state)
    pair.require(pair.file_hash(ROOT/'paper-workbench/C010_CURRENT.md')==latest['current_sha256'],'Current v843 entry')
    v842 = med.bound_json(latest['source_state']); v841 = med.bound_json(v842['source_state']); v840 = med.bound_json(v841['source_state'])
    v839 = med.bound_json(v840['source_state']); v838 = med.bound_json(v839['source_state']); v837 = med.bound_json(v838['source_state'])
    v836 = med.bound_json(v837['source_state']); v835 = med.bound_json(v836['source_state']); v834 = med.bound_json(v835['source_state']); v833 = med.bound_json(v834['source_state'])
    previous = med.bound_json(latest['result'])['results']
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
              hypothesis='Replacing only four left-arm suffix joints removes both repeated left-side regressions.',
              controls=PROFILES,replace_start=30,source_cases=[transfer.CASE,pair.CASE],original_costs=289,
              model_calls=0,label_pack_loads=1,retry=False))
    import numpy as np
    from utils import c010_arm_screen_metrics as metric

    a = prior.load_pair(info,transfer.CASE,transfer.OUT,v835['generation'],med.current_run.OUT,v838['generation'],np)
    b = prior.load_pair(info,pair.CASE,joint.support.SOURCE,v833['new_capture_barrier'],med.current_run.factorial.OUT,v837['generation'],np)
    inputs = info['source_inputs']
    pair.read_bound(inputs['metric_producer'])
    old30 = med.bound_json(v835['metrics'])['packets']['baseline']; new30 = med.bound_json(v838['metrics'])['packet']
    p40 = med.bound_json(v837['metrics'])['packets']
    with np.load(pair.read_bound(inputs['loss_labels']),allow_pickle=False) as z:
        label = {key:z[key] for key in z.files}
    results = {'03000':analyze(transfer.CASE,a,old30,new30,med.bound_json(transfer.SOURCE),label,metric,previous['03000']),
               '04000':analyze(pair.CASE,b,p40['c00'],p40['c10'],med.bound_json(info['proposed_contract']['source_binding']),label,metric,previous['04000'])}
    pair.require(not metric._dependencies()['torch'].cuda.is_initialized() and not any(
        n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU-only geometry')
    pair.save(OUT/'result.json',dict(status='COMPLETE_LEFT_GEOMETRY_SUPPORT',results=results,model_calls=0,training_steps=0,
              label_pack_loads=1,historical_capture_reads=0,oracle_packets=6,seconds=time.monotonic()-started,
              naturalness='UNKNOWN',coordination='UNKNOWN'))


if __name__=='__main__':
    main()
