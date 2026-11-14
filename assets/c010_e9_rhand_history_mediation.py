"""Score the fixed-baseline-history counterfactual for both current RHand runs."""
import json
import os
import sys
import time

from assets import c010_e9_tail_order_rhand_transfer as current_run


pair, transfer, joint, C = current_run.pair, current_run.transfer, current_run.joint, current_run.C
ROOT = pair.ROOT
OUT = ROOT/'logs/c010_fm_e9_rhand_history_mediation_LOCAL_20261112_v1'
STATE_SHA = 'ecb1cc4e2863cd88d0613c61ad09c76176ed423d0f286449bdfce9d4bc2ae487'
ARM = current_run.ARM


def bound_json(binding):
    return joint.read(pair.read_bound(binding))


def capture(folder, row, case, condition_sha, np):
    path = folder/f"{row['arm']}.npy"
    pair.require(row['case']==case and row['conditions_sha256']==condition_sha and row['label_reads']==0
                 and row['fields']==800 and pair.file_hash(path)==row['file_sha256'],'Bound current capture receipt')
    value = np.load(path,allow_pickle=False)
    pair.require(value.shape==(60,192) and value.dtype==np.float32 and np.isfinite(value).all()
                 and pair.array_hash(value)==row['committed_sha256'],'Bound current capture array')
    return value


def oracle_input(case, base_root, base_record, arm_root, arm_record, info, np):
    base, = [r for r in base_record['receipts'] if r['arm']=='baseline']
    arm, = [r for r in arm_record['receipts'] if r['arm']==ARM]
    pair.require(base_record['label_reads']==arm_record['label_reads']==0 and len(base['draws'])==len(arm['draws'])==4,
                 'Original capture barriers and four draws per branch')
    for index,((a,b),(ca,cb)) in enumerate(zip(base['draws'],arm['draws'])):
        pair.require(a[:2]==ca[:2] and b==cb and (a[2]==ca[2])==bool(index),'Only first-window effective A differs')
    sha = info['verified_conditions'][case]['conditions_sha256']
    baseline,candidate = (capture(folder,row,case,sha,np) for folder,row in ((base_root,base),(arm_root,arm)))
    oracle = np.concatenate((candidate[:30],baseline[30:]),axis=0)
    pair.require(np.array_equal(oracle[:30],candidate[:30]) and np.array_equal(oracle[30:],baseline[30:]),
                 'Preserve first commit and restore original suffix')
    with (OUT/f'{case}.npy').open('xb') as stream:
        np.save(stream,oracle,allow_pickle=False)
    return dict(baseline=baseline,candidate=candidate,oracle=oracle),arm,base


def flatten(packet):
    return {f'{family}/{key}':value for family in ('native173','segment_errors','world_hand_errors') for key,value in packet[family].items()}


def derivative_support(values,target,stats,deps,metric,packets):
    np,torch = deps['np'],deps['torch']
    options = dict(mean_axis_angle=stats['aa_mean'],std_axis_angle=stats['aa_std'],face_mean=stats['face_mean'],face_std=stats['face_std'])
    derivatives = {}
    for name,motion in {**values,'target':target}.items():
        rotation,face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)),**options)
        angular,linear = deps['temporal'](rotation,face,metric.DT)
        derivatives[name] = (angular[-1],linear[-1],torch.linalg.vector_norm(angular[0],dim=-1)*metric.DT)
    gesture,_ = deps['groups'](deps['names'])
    d3 = {}
    for group,ids in gesture.items():
        rows = {}
        for name in values:
            pred,truth = (derivatives[k][0][0,:,ids] for k in (name,'target'))
            errors = (pred-truth).square().sum(-1).mean(-1)
            joint.support.require_close(float(errors[27:].mean()),packets[name]['segment_errors'][f'gesture_jerk/later_30:60/{group}'],'Exact later jerk score')
            rows[name] = dict(first_cross_seam=float(errors[27:30].sum()/30),inside_suffix=float(errors[30:].sum()/30))
        d3[group] = {contrast:{band:rows[a][band]-rows[b][band] for band in rows[a]}
                     for contrast,(a,b) in dict(total=('candidate','baseline'),fixed_history=('oracle','baseline'),
                                               history_propagation=('candidate','oracle')).items()}
        pair.require(torch.equal(derivatives['oracle'][0][:,30:,ids],derivatives['baseline'][0][:,30:,ids]),
                     'Identical suffix-only derivative stencils')
    angles = {}
    right_ids = gesture['right_arm']
    for name in values:
        vector = derivatives[name][2][0,:,right_ids]
        absolute = {str(endpoint):float(vector[endpoint-1].max()) for endpoint in (30,40,50)}
        joint.support.require_close(max(absolute.values()),packets[name]['native173']['max_adjacent_angle_radians/seam/right_arm'],
                                    'Original maximum right-arm seam angle')
        angles[name] = absolute
    return d3,angles


def score_case(values, arm, target,stats, source,metric,old_packets,expected_delta):
    packet = metric.produce(values['oracle'],target,stats,source,conditions_sha256=arm['conditions_sha256'],noise_sha256=C.digest(arm['draws']))
    packets = {**old_packets,'oracle':packet}
    pair.require(len({x['target_sha256'] for x in packets.values()})==1,'Exact held target and source metadata')
    b,c,o = (flatten(packets[name]) for name in ('baseline','candidate','oracle'))
    pair.require(len(b)==289 and b.keys()==c.keys()==o.keys()==expected_delta.keys(),'Exact full cost fields')
    contrasts = dict(total={},fixed_history={},history_propagation={})
    for key,value in b.items():
        full,direct,history = c[key]-value,o[key]-value,c[key]-o[key]
        joint.support.require_close(full,expected_delta[key],'Original measured paired delta')
        joint.support.require_close(direct+history,full,'Exact full cost decomposition')
        if key.startswith('segment_errors/') and '/first_0:30/' in key:
            joint.support.require_close(direct,full,'Exact retained first-segment quality')
        contrasts['total'][key],contrasts['fixed_history'][key],contrasts['history_propagation'][key] = full,direct,history
    d3,angles = derivative_support(values,target,stats,metric._dependencies(),metric,packets)
    for contrast,row in d3['left_arm'].items():
        joint.support.require_close(sum(row.values()),contrasts[contrast]['segment_errors/gesture_jerk/later_30:60/left_arm'],'Left-arm later D3 closure')
    world='world_hand_errors/pairwise_RMS_absolute_GT_error_cm/30:40/LeftHand'
    joint.support.require_close(contrasts['fixed_history'][world],0,'Left-hand suffix-only amplitude is baseline')
    return dict(oracle_packet=packet,costs=contrasts,left_and_other_gesture_d3=d3,right_arm_seam_angles=angles,
                counts={key:dict(decrease=sum(v<0 for v in row.values()),increase=sum(v>0 for v in row.values()),equal=sum(v==0 for v in row.values()))
                        for key,row in contrasts.items()})


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    state = current_run.OUT/'final_state.json'
    pair.require(pair.file_hash(state)==STATE_SHA,'Bound v838 source')
    v838 = joint.read(state)
    pair.require(pair.file_hash(ROOT/'paper-workbench/C010_CURRENT.md')==v838['current_sha256'],'Current v838 entry')
    v837 = bound_json(v838['source_state']); v836 = bound_json(v837['source_state']); v835 = bound_json(v836['source_state'])
    v834 = bound_json(v835['source_state']); v833 = bound_json(v834['source_state'])
    pair.require(pair.file_hash(transfer.__file__)==current_run.factorial.GENERATOR_SHA,'Bound recurrence implementation')
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(source_sha256=STATE_SHA,implementation_sha256=pair.file_hash(__file__),
              control='Preserve RHand first commit; replace full second-window history with baseline and follow its recurrence.',
              hypothesis='Most repeated left-arm later jerk penalty disappears, and the first seam can retain or increase its own cost.',
              cases=['03000','04000'],suffix_start=30,first_cross_d3_endpoints=[30,31,32],all_costs=289,
              model_calls=0,label_pack_loads=1,retry=False))
    import numpy as np
    from utils import c010_arm_screen_metrics as metric

    a30 = oracle_input(transfer.CASE,transfer.OUT,bound_json(v835['generation']),current_run.OUT,bound_json(v838['generation']),info,np)
    a40 = oracle_input(pair.CASE,joint.support.SOURCE,bound_json(v833['new_capture_barrier']),current_run.factorial.OUT,bound_json(v837['generation']),info,np)
    inputs = info['source_inputs']
    pair.read_bound(inputs['metric_producer'])
    s30 = bound_json(transfer.SOURCE)
    s40 = bound_json(info['proposed_contract']['source_binding'])
    p30,b30 = bound_json(v838['metrics']),bound_json(v835['metrics'])
    p40 = bound_json(v837['metrics'])
    with np.load(pair.read_bound(inputs['loss_labels']),allow_pickle=False) as pack:
        labels = {key:pack[key] for key in pack.files}
    cases = {'03000':(transfer.CASE,a30,s30,dict(baseline=b30['packets']['baseline'],candidate=p30['packet']),p30['paired_costs']),
             '04000':(pair.CASE,a40,s40,dict(baseline=p40['packets']['c00'],candidate=p40['packets']['c10']),p40['cost_contrasts']['rhand_alone'])}
    results = {}
    for key,(case,(values,arm,base),source,packets,expected) in cases.items():
        target,stats = C._target(labels,case)
        stats = {name:value.copy() for name,value in stats.items()}
        results[key] = score_case(values,arm,target,stats,source,metric,packets,expected)
        results[key]['capture_binding'] = dict(baseline=base['file_sha256'],candidate=arm['file_sha256'],
                                                oracle=pair.file_hash(OUT/f'{case}.npy'))
    pair.require(not metric._dependencies()['torch'].cuda.is_initialized() and not any(
        n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU-only diagnostic')
    pair.save(OUT/'result.json',dict(status='COMPLETE_RHAND_HISTORY_MEDIATION',results=results,
              model_calls=0,training_steps=0,label_pack_loads=1,historical_capture_reads=0,prospective_capture_reads=4,
              oracle_metric_packets=2,costs_per_contrast=289,seconds=time.monotonic()-started,
              naturalness='UNKNOWN',coordination='UNKNOWN'))


if __name__=='__main__':
    main()
