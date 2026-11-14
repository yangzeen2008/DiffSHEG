# -*- coding: utf-8 -*-
"""All six already exposed E9 sources, fixed first60 frames, CPU only."""
from pathlib import Path
import hashlib,json,runpy,time,sys
import numpy as np
import psutil
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_E9_six_source_motion_20261021';OUT=ROOT/NS;START=time.monotonic()
SEEDS=(144123,244123);JOINTS=('Head','LeftHand','RightHand')


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    path=ROOT/p;h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())


def check(b):assert bind(b['path'])==b,b['path']


def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False)


def budget():
    assert time.monotonic()-START<120 and not (OUT/'STOP.json').exists()
    assert psutil.Process().memory_info().rss<512<<20


def hierarchy(path,channels):
    nodes=[];stack=[];pending=None;count=0
    with (ROOT/path).open(encoding='utf8') as f:
        for line in f:
            w=line.strip().split()
            if w==['MOTION']:break
            if not w:continue
            if w[0] in ('ROOT','JOINT') or w[:2]==['End','Site']:
                pending=len(nodes);nodes.append(dict(name=w[1] if w[0]!='End' else 'end_'+str(pending),parent=stack[-1] if stack else -1,channels=[],offset=None))
            elif w[0]=='{':stack.append(pending)
            elif w[0]=='}':stack.pop()
            elif w[0]=='OFFSET':nodes[stack[-1]]['offset']=[float(x) for x in w[1:]]
            elif w[0]=='CHANNELS':nodes[stack[-1]]['channels']=list(zip(w[2:],range(count,count+len(w[2:]))));count+=len(w[2:])
    assert count==228 and not stack
    joints=[next(i for i,n in enumerate(nodes) if [c[1] for c in n['channels']]==list(channels[k:k+3])) for k in range(0,141,3)]
    return dict(nodes=nodes,joint_nodes=joints)


def main():
    assert not OUT.exists() and psutil.virtual_memory().available>512<<20
    protocol_path='bvh_output/official_diffsheg/e9_six_source_cpu_summary_v1/protocol.json';protocol=read(protocol_path)
    card_b=protocol['inputs']['expanded_data_card'];check(card_b);card=read(card_b['path'])
    helper_path='assets/diagnose_c010_temporal_motion_v1.py';helper=runpy.run_path(str(ROOT/helper_path));fk=helper['fk'];metric=helper['metric']
    inputs=[bind('assets/audit_c010_E9_six_source_motion_v1.py'),bind(protocol_path),card_b,bind(helper_path),
            bind('logs/c010_existing_E9_motion_comparison_20261021/result_v1.json')]
    groups={};model_hashes=[]
    for group,experiment in [('E148','e172'),('E149','e169')]:
        completion_b=protocol['inputs'][experiment+'_runtime_completion'];check(completion_b);inputs.append(completion_b)
        completion=read(completion_b['path']);assert completion['completed'] and completion['state_unchanged'] and completion['replay_accepted']
        assert completion['model_hash_before']==completion['model_hash_after'];model_hashes.append(completion['model_hash_before'])
        meta=next(g for g in card['groups'] if g['group']==group);input_b=meta['input_bank'];check(input_b);inputs.append(input_b)
        archived=completion['inventory']['normalized_outputs.npz'];output_b=dict(archived,path=(Path(completion_b['path']).parent/'normalized_outputs.npz').as_posix());check(output_b);inputs.append(output_b)
        with np.load(ROOT/input_b['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in ('aa_mean','aa_std','face_mean','face_std','target_joined','raw_gt_axis_angle','raw_gt_face')}
        with np.load(ROOT/output_b['path'],allow_pickle=False) as z:pred=z['step_50'].copy()
        batch=4 if group=='E148' else 2
        assert pred.shape==(2,batch,16,34,192) and pred.dtype==np.float32 and np.isfinite(pred).all()
        assert np.array_equal(pred[:,:,1:,:20],pred[:,:,:-1,10:30])
        groups[group]=dict(bank=bank,pred=pred)
    assert len(set(model_hashes))==1
    for k in ('aa_mean','aa_std','face_mean','face_std'):assert np.array_equal(groups['E148']['bank'][k],groups['E149']['bank'][k])
    assert len(card['clips'])==6 and card['support']['fps']==15
    for c in card['clips']:
        path=c['bvh'].replace('\\','/');b=bind(path);assert b['sha256']==c['sha256'][c['bvh']];inputs.append(b)
    OUT.mkdir();save('plan_v1.json',dict(status='ALL_SIX_PREVIOUSLY_EXPOSED_SOURCES_FIXED_FIRST60',sources=[c['clip'] for c in card['clips']],source_count=6,
        speakers=4,seeds=list(SEEDS),physical_frame_range=[100,160],frames=60,fps=15,steps=50,solver='rk4',all_sources_retained=True,
        aggregation='Two seeds within source, then six sources equally. Do not pool independent-source support from overlapping windows or seeds.',
        scope='Read existing published E169/E172 outputs only; no new model generation, weights or holdout.',CPU_seconds=120,RSS_limit_bytes=512<<20,
        first60_selection='Fixed before loading new quality metrics, same first4 windows/0:30+20:30*3 for every source.'))
    rows=[];rotations=[];fidelity=[];identity=[];trajectories={};labels=[];replay=[];old=read('logs/c010_existing_E9_motion_comparison_20261021/result_v1.json')
    for s,c in enumerate(card['clips']):
        budget();g=groups[c['historical_group']];bank=g['bank'];bi=c['historical_batch_position'];source=hierarchy(c['bvh'].replace('\\','/'),card['identity']['bvh_channels']);indices={n['name']:i for i,n in enumerate(source['nodes'])}
        assert c['source_start_frame15']==100
        aa=bank['raw_gt_axis_angle'][bi,:60].reshape(60,47,3).astype(float);face=bank['raw_gt_face'][bi,:60].astype(float)
        normalized=bank['target_joined'][bi,:60].astype(float);reconstructed=(normalized[:,:141]*bank['aa_std'].astype(float)+bank['aa_mean'].astype(float)).reshape(-1,3)
        err=float(np.rad2deg((Rotation.from_rotvec(reconstructed).inv()*Rotation.from_rotvec(aa.reshape(-1,3))).magnitude()).max())
        fe=float(np.max(np.abs(normalized[:,141:]*bank['face_std'].astype(float)+bank['face_mean'].astype(float)-face)))
        assert err<.001 and fe<1e-6;identity.append(dict(source_index=s,clip=c['clip'],normalized_GT_vs_raw_rotation_max_degrees=err,face_max_error=fe))
        sequences=[dict(kind='GT',seed=None,aa=aa,face=face)]
        for si,seed in enumerate(SEEDS):
            raw=g['pred'][si,bi];joined=np.concatenate([raw[0,:30]]+[raw[w,20:30] for w in (1,2,3)]).astype(float)
            sequences.append(dict(kind='E9',seed=seed,aa=(joined[:,:141]*bank['aa_std'].astype(float)+bank['aa_mean'].astype(float)).reshape(60,47,3),
                                  face=joined[:,141:]*bank['face_std'].astype(float)+bank['face_mean'].astype(float)))
        for seq in sequences:
            common=dict(source_index=s,clip=c['clip'],kind=seq['kind'],seed=seq['seed']);local,world,pos=fk(seq['aa'],source)
            label=f"s{s}_{seq['kind']}_{seq['seed']}";labels.append(dict(label=label,**common));trajectories[label]=pos[:,[indices[j] for j in JOINTS]]
            for joint in JOINTS:
                m=metric(pos[:,indices[joint]]);rows.append(dict(**common,joint=joint,**m))
                if c['clip']=='4_lawrence_0_108_108' and seq['kind']=='E9':
                    prior=next(x for x in old['position_metrics'] if x['group']=='E9_existing' and x['seed']==seq['seed'] and x['joint']==joint)
                    delta=max(abs(m[k]-prior[k]) for k in ('median_step_m','max_step_m','rms_acceleration_m_s2'));assert delta<1e-12;replay.append(delta)
            for joint in ('Spine','Neck','Head','LeftArm','LeftForeArm','LeftHand','RightArm','RightForeArm','RightHand'):
                for space,ms in (('local_rotation',local[:,indices[joint]]),('global_rotation',world[:,indices[joint]])):
                    rot=Rotation.from_matrix(ms);step=np.rad2deg((rot[:-1].inv()*rot[1:]).magnitude())
                    rotations.append(dict(**common,joint=joint,space=space,median_step_degrees=float(np.median(step)),max_step_degrees=float(step.max())))
            predrot=Rotation.from_rotvec(seq['aa'].reshape(-1,3));refrot=Rotation.from_rotvec(aa.reshape(-1,3));angles=np.rad2deg((refrot.inv()*predrot).magnitude())
            anchor=np.broadcast_to(seq['aa'][0:1],seq['aa'].shape).copy();amplitude=np.rad2deg((Rotation.from_rotvec(anchor.reshape(-1,3)).inv()*predrot).magnitude())
            fidelity.append(dict(**common,pose_rotation_RMS_degrees=float(np.sqrt(np.mean(angles**2))),face_RMSE=float(np.sqrt(np.mean((seq['face']-face)**2))),
                local_rotation_amplitude_RMS_from_first_frame_degrees=float(np.sqrt(np.mean(amplitude**2)))))
    per_source=[]
    for s,c in enumerate(card['clips']):
        gt=next(x for x in fidelity if x['source_index']==s and x['kind']=='GT');pred=[x for x in fidelity if x['source_index']==s and x['kind']=='E9']
        e=dict(source_index=s,clip=c['clip'],joints={},GT_amplitude_degrees=gt['local_rotation_amplitude_RMS_from_first_frame_degrees'])
        for k in ('pose_rotation_RMS_degrees','face_RMSE','local_rotation_amplitude_RMS_from_first_frame_degrees'):e[k]=float(np.sqrt(np.mean([x[k]**2 for x in pred])))
        e['amplitude_GT_ratio']=e['local_rotation_amplitude_RMS_from_first_frame_degrees']/e['GT_amplitude_degrees']
        for j in JOINTS:
            gtrow=next(x for x in rows if x['source_index']==s and x['kind']=='GT' and x['joint']==j);pr=[x for x in rows if x['source_index']==s and x['kind']=='E9' and x['joint']==j]
            fields=('median_step_m','off_seam_median_step_m','max_step_m','path_length_m','rms_acceleration_m_s2','reversals_over_90deg_both_steps_over_1cm','eligible_pairs')
            means={k:float(np.mean([x[k] for x in pr])) for k in fields}
            e['joints'][j]=dict(GT={k:gtrow[k] for k in fields},E9_seed_mean=means,
                step_GT_ratio=means['median_step_m']/gtrow['median_step_m'],acceleration_GT_ratio=means['rms_acceleration_m_s2']/gtrow['rms_acceleration_m_s2'])
        per_source.append(e)
    summary=[]
    for j in JOINTS:
        fields=('median_step_m','off_seam_median_step_m','path_length_m','rms_acceleration_m_s2','reversals_over_90deg_both_steps_over_1cm')
        summary.append(dict(joint=j,sources=6,GT_source_equal_mean={k:float(np.mean([x['joints'][j]['GT'][k] for x in per_source])) for k in fields},
            E9_source_equal_mean={k:float(np.mean([x['joints'][j]['E9_seed_mean'][k] for x in per_source])) for k in fields},
            per_source_step_GT_ratio_range=[min(x['joints'][j]['step_GT_ratio'] for x in per_source),max(x['joints'][j]['step_GT_ratio'] for x in per_source)],
            per_source_acceleration_GT_ratio_range=[min(x['joints'][j]['acceleration_GT_ratio'] for x in per_source),max(x['joints'][j]['acceleration_GT_ratio'] for x in per_source)]))
    for b in inputs:check(b)
    assert not any(k in sys.modules for k in ('torch','models','trainers'))
    with (OUT/'trajectories_v1.npz').open('xb') as f:np.savez(f,**trajectories)
    save('result_v1.json',dict(status='COMPLETE_EXISTING_E9_SIX_SOURCE_FIRST60',input_bindings=inputs,source_count=6,speaker_count=4,generation_seeds=2,model_initializations=1,
        identity_checks=identity,position_metrics=rows,rotation_metrics=rotations,fidelity_metrics=fidelity,per_source=per_source,source_equal_summary=summary,trajectory_labels=labels,
        previous_Lawrence108_descriptor_replay_error=max(replay),output_binding=bind(NS+'/trajectories_v1.npz'),inputs_unchanged=True,
        limitations=['Six exposed development clips nested in four speakers; seeds/windows are not independent sources.',
          'Only fixed first60 frames of each180-frame legacy chain; no outcome-based crop selection.',
          'Different clips from current8 except Lawrence108. No causal or paired eight-source training comparison.',
          'Lower temporal descriptors do not establish naturalness, semantic fidelity or facial-gesture coordination.'],
        elapsed_seconds=time.monotonic()-START,RSS_bytes=psutil.Process().memory_info().rss,new_model_calls=0,new_updates=0,render_calls=0,weights_loaded=0,human_ratings=0,sealed_holdout_outputs_read=False))
    print(json.dumps(dict(status='COMPLETE_EXISTING_E9_SIX_SOURCE_FIRST60',summary=summary,per_source=[dict(clip=x['clip'],amplitude_GT_ratio=x['amplitude_GT_ratio'],hand_step_GT_ratios=[x['joints'][j]['step_GT_ratio'] for j in ('LeftHand','RightHand')]) for x in per_source],seconds=time.monotonic()-START)))


if __name__=='__main__':main()
