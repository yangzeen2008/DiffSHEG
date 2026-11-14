"""CPU-only forensic localization of saved motion behind feedback trials 1/4/8."""
from pathlib import Path
import collections,hashlib,json,runpy,shutil,subprocess,sys,time
import numpy as np
import psutil
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_reported_motion_localization_20261022'
FPS=15;SEEDS=(144123,244123);SEAMS=(30,40,50)
C=np.array([[1.,0,0],[0,0,-1],[0,1.,0]])
JOINTS={'Head':'Bip01 Head','LeftHand':'Bip01 L Hand','RightHand':'Bip01 R Hand'}

def read(p):return json.loads((ROOT/p).read_text('utf8'))
def binding(p):
    p=Path(p);q=p if p.is_absolute() else ROOT/p;raw=q.read_bytes()
    return dict(path=q.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def check(b):assert binding(b['path'])==b,b['path']
def save(name,data):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)

def fk(aa,source):
    n=len(aa);nodes=source['nodes'];local=np.tile(np.eye(3),(n,len(nodes),1,1))
    local[:,source['joint_nodes']]=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(n,47,3,3)
    world=np.empty_like(local);pos=np.zeros((n,len(nodes),3))
    for i,node in enumerate(nodes):
        parent=node['parent'];assert parent<i
        if parent<0:world[:,i]=local[:,i]
        else:
            world[:,i]=world[:,parent]@local[:,i]
            pos[:,i]=pos[:,parent]+np.einsum('tij,j->ti',world[:,parent],np.asarray(node['offset'])/100)
    return local,C@world@C.T,pos@C.T

def crossing(order):
    return np.array([any(i<b<=i+order for b in SEAMS) for i in range(60-order)])

def angular_step(matrices):
    r=Rotation.from_matrix(matrices)
    return np.rad2deg((r[:-1].inv()*r[1:]).magnitude())

def metrics(points):
    delta=np.diff(points,axis=0);step=np.linalg.norm(delta,axis=1);acc=np.diff(points,n=2,axis=0)*FPS**2
    jerk=np.diff(points,n=3,axis=0)*FPS**3;acc2=np.sum(acc*acc,axis=1);jerk2=np.sum(jerk*jerk,axis=1)
    eligible=(step[:-1]>.01)&(step[1:]>.01);reverse=(np.sum(delta[:-1]*delta[1:],axis=1)<0)&eligible
    sm=crossing(1);am=crossing(2);jm=crossing(3)
    def rms(a):return float(np.sqrt(np.mean(a)))
    def ratio(a,b):return float(a/b) if b else None
    return dict(step_cm=(step*100).tolist(),acceleration_m_s2=np.sqrt(acc2).tolist(),jerk_m_s3=np.sqrt(jerk2).tolist(),
        median_step_cm=float(np.median(step)*100),max_step_cm=float(step.max()*100),max_step_index=int(step.argmax()),
        RMS_acceleration=rms(acc2),RMS_interior_acceleration=rms(acc2[~am]),RMS_seam_acceleration=rms(acc2[am]),
        seam_acceleration_energy_fraction=ratio(acc2[am].sum(),acc2.sum()),RMS_jerk=rms(jerk2),RMS_interior_jerk=rms(jerk2[~jm]),
        seam_jerk_energy_fraction=ratio(jerk2[jm].sum(),jerk2.sum()),reversals_over90deg_both_steps_over1cm=int(reverse.sum()),eligible_reversal_pairs=int(eligible.sum()),
        seam_step_cm=(step[sm]*100).tolist(),top5_step_indices=np.argsort(-step,kind='stable')[:5].tolist(),
        top5_step_seam_count=int(sm[np.argsort(-step,kind='stable')[:5]].sum()),seam_step_count=int(sm.sum()),seam_acceleration_stencils=int(am.sum()),seam_jerk_stencils=int(jm.sum()))

def main():
    began=time.monotonic();assert not OUT.exists();assert psutil.virtual_memory().available>1<<30
    pubns='logs/c010_coordination_developer_20261022';feedbackns='logs/c010_coordination_supplied_session01_20261022'
    handoff=read(pubns+'/current_handoff_and_result_v1.json')
    for key in ['plan_binding','manifest_binding','scorer_binding']:check(handoff[key])
    feedback_handoff=read(feedbackns+'/current_handoff_and_result_v1.json')
    for b in feedback_handoff['bindings']:check(b)
    developer=read(pubns+'/execution_plan_v1.json');selected=[dict(trial_number=i+1,**t) for i,t in enumerate(developer['private_trials']) if i+1 in (1,4,8)]
    assert [(x['source_index'],x['anchor']) for x in selected]==[(3,1),(5,1),(3,2)]
    feedback=read(feedbackns+'/supplied_responses_v1.json');notes={r['trial_id']:r['display_issue'] for r in feedback['responses']}
    oldpath='logs/c010_E9_six_source_motion_20261021/result_v1.json';old=read(oldpath);check(read('logs/c010_E9_six_source_motion_20261021/current_handoff_and_result_v1.json')['result_binding']);check(old['output_binding'])
    manifestpath='logs/c010_E9_six_source_material_delivery_20261021/six_source_manifest_and_readback_v1.json';manifest=read(manifestpath)
    assert binding(manifestpath)['sha256']=='6d91283faf5ae150ead64f26a32dba86b5ae9b54f5028f86ae2178905fed5a73'
    bound={b['path'].replace('\\','/'):b for b in manifest['input_bindings']}
    inputs=[binding(Path(__file__)),binding(oldpath),old['output_binding'],binding(manifestpath),handoff['plan_binding'],handoff['manifest_binding']]+feedback_handoff['bindings']
    plans={};receipts={}
    for t in selected:
        original=next(x for x in manifest['trials'] if x['source_index']==t['source_index'] and x['anchor']==t['anchor'])
        check(original['render_plan']);rp=read(original['render_plan']['path']);ns=Path(original['render_plan']['path']).parent.as_posix();rb=bound[ns+'/render_receipt_v1.json'];check(rb)
        plans[(t['source_index'],t['anchor'])]=rp;receipts[(t['source_index'],t['anchor'])]=read(rb['path'])
        inputs+=[original['render_plan'],rp['payload_binding'],rb,rp['camera_binding']]
        inputs.extend(b for b in rp['input_bindings'] if b['path'].startswith('assets/') and b['path'].endswith('.py'))
        assert rp['source']['source_index']==t['source_index'] and rp['frames']==60 and rp['fps']==15
        assert rp['display_transfer']['head_scale']==1 and rp['display_transfer']['head_cap'] is None and not rp['display_transfer']['smoothing']
        for side in ('A','B'):assert rp[side]['condition']==('original' if t['original_side']==side else 'swapped')
    protocolpath='bvh_output/official_diffsheg/e9_six_source_cpu_summary_v1/protocol.json';protocol=read(protocolpath)
    oldbindings={b['path']:b for b in old['input_bindings']};check(oldbindings[protocolpath]);inputs.append(oldbindings[protocolpath]);cardb=protocol['inputs']['expanded_data_card'];check(cardb);inputs.append(cardb);card=read(cardb['path'])
    groups={}
    for group,exp in [('E148','e172'),('E149','e169')]:
        cb=protocol['inputs'][exp+'_runtime_completion'];check(cb);completion=read(cb['path']);assert completion['completed'] and completion['state_unchanged'] and completion['replay_accepted']
        assert completion['model_hash_before']==completion['model_hash_after']
        ib=next(g['input_bank'] for g in card['groups'] if g['group']==group);ob=dict(completion['inventory']['normalized_outputs.npz'],path=(Path(cb['path']).parent/'normalized_outputs.npz').as_posix())
        inputs.extend([cb,ib,ob]);groups[group]=(ib,ob)
    inputs+=manifest['protected_bindings'];inputs=list({b['path']:b for b in inputs}.values())
    for b in inputs:check(b)
    OUT.mkdir();save('execution_plan_v1.json',dict(status='FROZEN_BEFORE_LOCALIZATION',input_bindings=inputs,selected_trials=[dict(trial_number=t['trial_number'],trial_id=t['trial_id'],source_index=t['source_index'],anchor=t['anchor'],comment=notes[t['trial_id']]) for t in selected],
        scope='Existing two exposed source clips / same speaker / four unique motion tracks; report before any repair. No new generation, training, Blender execution or smoothing.',
        frames=60,fps=15,source_start_frame15=100,seam_destination_indices0=list(SEAMS),
        localization='All59 position steps,58 acceleration and57 jerk stencils per joint; select top5 steps for descriptive localization only, not a prospective test. Rank ancestor local SO3 steps at peak events without claiming additive causal attribution.',
        comparison='Saved raw GT and saved normalized RK4/50 outputs; reconstruct source FK and verify exact pre-render quaternions, cached trajectories and actual recorded rig positions. Compare previous uncommitted4-frame lookahead with next-window recomputation; no replacement or repair.',
        CPU_seconds=180,RSS_limit_bytes=1073741824,STOP_file='STOP.json',new_model_calls=0,new_updates=0,GPU_calls=0,new_render_calls=0))
    peak=0
    def budget():
        nonlocal peak
        peak=max(peak,psutil.Process().memory_info().rss)
        assert time.monotonic()-began<180 and peak<1073741824 and not (OUT/'STOP.json').exists(),'CPU/STOP'
    for group,(ib,ob) in groups.items():
        with np.load(ROOT/ib['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in ['aa_mean','aa_std','raw_gt_axis_angle']}
        with np.load(ROOT/ob['path'],allow_pickle=False) as z:pred=z['step_50'].copy()
        assert pred.shape==(2,4 if group=='E148' else 2,16,34,192) and np.array_equal(pred[:,:,1:,:20],pred[:,:,:-1,10:30])
        groups[group]=dict(bank=bank,pred=pred)
    with np.load(ROOT/old['output_binding']['path'],allow_pickle=False) as z:cached={k:z[k].copy() for k in z.files}
    arrays={};summaries=[];events=[];revisions=[];parity=[];side_map=[];angular=[];amplitudes=[]
    for si in (3,5):
        rp=plans[(si,1)];source=rp['source'];idx={n['name']:i for i,n in enumerate(source['nodes'])};joint_nodes=source['joint_nodes'];modeled={ni:j for j,ni in enumerate(joint_nodes)}
        clip=card['clips'][si];assert clip['global_clip_index']==si and clip['source_start_frame15']==100 and clip['clip']==rp['clip']
        group=groups[clip['historical_group']];bank=group['bank'];bi=clip['historical_batch_position'];gt=bank['raw_gt_axis_angle'][bi,:60].astype(float).reshape(60,47,3)
        with np.load(ROOT/rp['payload_binding']['path'],allow_pickle=False) as z:payload=z['quaternions'].copy()
        seqs=[('GT',None,gt,None)]
        for seedindex,seed in enumerate(SEEDS):
            window=group['pred'][seedindex,bi]
            joined=np.concatenate([window[0,:30]]+[window[w,20:30] for w in (1,2,3)]).astype(float)
            aa=(joined[:,:141]*bank['aa_std'].astype(float)+bank['aa_mean'].astype(float)).reshape(60,47,3)
            seqs.append(('E9',seed,aa,window))
        for kind,seed,aa,window in seqs:
            budget();local,world,pos=fk(aa,source);label=f's{si}_{kind}_{seed}'
            track=pos[:,[idx[j] for j in JOINTS]];err=float(np.max(np.abs(track-cached[label])));assert err<1e-12
            arrays[label+'_positions']=track;arrays[label+'_axis_angle']=aa
            reference=next((s for s in summaries if s['source_index']==si and s['kind']=='GT'),None)
            if kind=='E9':
                side=next(s for s in ('A','B') if rp[s]['gesture_seed']==seed);pi=0 if side=='A' else 1
                expected=Rotation.from_quat(np.roll(payload[pi],-1,axis=-1).reshape(-1,4)).as_matrix().reshape(world.shape)
                qe=float(np.max(np.abs(world-expected)));assert qe<1e-10
                rr=receipts[(si,1)];obs=sorted([r for r in rr['head_hand_observations'] if r['side']==('left' if side=='A' else 'right')],key=lambda r:r['frame']);assert [r['frame'] for r in obs]==list(range(1,61))
                display=np.array([[r['head_and_hands'][bone] for bone in JOINTS.values()] for r in obs]);arrays[label+'_display_positions']=display
                parity.append(dict(source_index=si,seed=seed,cached_position_max_error_m=err,payload_world_rotation_matrix_max_error=qe,recorded_render_max_angle_error_radians=rr['max_mapped_angle_error_radians']))
                for t in selected:
                    if t['source_index']==si:
                        other=plans[(si,t['anchor'])];s=next(s for s in ('A','B') if other[s]['gesture_seed']==seed)
                        side_map.append(dict(trial_number=t['trial_number'],source_index=si,seed=seed,side=s,anchor=t['anchor'],condition=other[s]['condition']))
                        otherobs=sorted([r for r in receipts[(si,t['anchor'])]['head_hand_observations'] if r['side']==('left' if s=='A' else 'right')],key=lambda r:r['frame'])
                        otherdisplay=np.array([[r['head_and_hands'][b] for b in JOINTS.values()] for r in otherobs]);assert np.max(np.abs(display-otherdisplay))<1e-12
            else:display=None
            amplitude=np.rad2deg((Rotation.from_rotvec(np.broadcast_to(aa[:1],aa.shape).reshape(-1,3)).inv()*Rotation.from_rotvec(aa.reshape(-1,3))).magnitude())
            amplitudes.append(dict(source_index=si,kind=kind,seed=seed,rotation_amplitude_RMS_from_first_frame_degrees=float(np.sqrt(np.mean(amplitude**2)))))
            summary=dict(source_index=si,clip=clip['clip'],kind=kind,seed=seed,joints={})
            for ji,j in enumerate(JOINTS):
                m=metrics(track[:,ji]);oldrow=next(x for x in old['position_metrics'] if x['source_index']==si and x['kind']==kind and x['seed']==seed and x['joint']==j)
                assert abs(m['median_step_cm']/100-oldrow['median_step_m'])<1e-12 and abs(m['RMS_acceleration']-oldrow['rms_acceleration_m_s2'])<1e-10
                if display is not None:
                    dm=metrics(display[:,ji]);m['display']=dm;m['display_to_source_step_median_ratio']=dm['median_step_cm']/m['median_step_cm'];m['source_vs_display_step_correlation']=float(np.corrcoef(m['step_cm'],dm['step_cm'])[0,1])
                    m['acceleration_GT_ratio']=m['RMS_acceleration']/reference['joints'][j]['RMS_acceleration'];m['interior_acceleration_GT_ratio']=m['RMS_interior_acceleration']/reference['joints'][j]['RMS_interior_acceleration']
                    m['display_vs_source_peak_step_index_difference']=dm['max_step_index']-m['max_step_index']
                summary['joints'][j]=m
                if kind=='E9':
                    ancestors=[];ni=source['nodes'][idx[j]]['parent']
                    while ni>=0:
                        if ni in modeled:ancestors.append(ni)
                        ni=source['nodes'][ni]['parent']
                    for rank,i in enumerate(m['top5_step_indices'],1):
                        drivers=sorted([dict(joint=source['nodes'][ni]['name'],local_SO3_step_degrees=float(angular_step(local[:,ni])[i])) for ni in ancestors],key=lambda x:-x['local_SO3_step_degrees'])
                        events.append(dict(source_index=si,seed=seed,joint=j,rank=rank,from_frame1=i+1,to_frame1=i+2,source_frame15_from=100+i,source_frame15_to=101+i,video_time_from_s=i/FPS,video_time_to_s=(i+1)/FPS,seam_crossing=(i+1 in SEAMS),source_step_cm=m['step_cm'][i],GT_step_cm=reference['joints'][j]['step_cm'][i],display_step_cm=m['display']['step_cm'][i],top_ancestor_local_rotation_steps=drivers[:4]))
            for name in ['Spine','Neck','Neck1','Head','LeftShoulder','LeftArm','LeftForeArm','LeftHand','RightShoulder','RightArm','RightForeArm','RightHand']:
                for space,rot in [('local',local[:,idx[name]]),('world',world[:,idx[name]])]:
                    steps=angular_step(rot);angular.append(dict(source_index=si,kind=kind,seed=seed,joint=name,space=space,step_degrees=steps.tolist(),max_degrees=float(steps.max()),max_step_index=int(steps.argmax()),median_degrees=float(np.median(steps))))
            if kind=='E9':
                for w,b in enumerate(SEAMS,1):
                    previous=window[w-1,29:34,:141].astype(float);recomputed=window[w,19:24,:141].astype(float);assert np.array_equal(previous[0],recomputed[0])
                    pa=(previous*bank['aa_std']+bank['aa_mean']).reshape(5,47,3);na=(recomputed*bank['aa_std']+bank['aa_mean']).reshape(5,47,3)
                    _,_,pp=fk(pa,source);_,_,np_=fk(na,source)
                    angle=np.rad2deg((Rotation.from_rotvec(pa[1:].reshape(-1,3)).inv()*Rotation.from_rotvec(na[1:].reshape(-1,3))).magnitude()).reshape(4,47)
                    revisions.append(dict(source_index=si,seed=seed,seam_destination_frame1=b+1,source_frame15=100+b,video_time_s=b/FPS,known_last_pose_exact=True,uncommitted_lookahead_vs_next_recompute_SO3_RMS_degrees=float(np.sqrt(np.mean(angle**2))),joints={j:dict(previous_uncommitted_first_step_cm=float(np.linalg.norm(pp[1,idx[j]]-pp[0,idx[j]])*100),actual_recomputed_first_step_cm=float(np.linalg.norm(np_[1,idx[j]]-np_[0,idx[j]])*100),first_future_revision_cm=float(np.linalg.norm(np_[1,idx[j]]-pp[1,idx[j]])*100)) for j in JOINTS}))
            summaries.append(summary)
    ffprobe=shutil.which('ffprobe');assert ffprobe;video_checks=[]
    public=read(pubns+'/public/trials.json');videos={t['trial_id']:t for t in public['trials']};mediaresult=read(pubns+'/media_result_v1.json');media_rows={r['trial_id']:r for r in mediaresult['rows']}
    for t in selected:
        budget();mb=media_rows[t['trial_id']]['video_binding'];check(mb)
        command=[ffprobe,'-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time,pkt_duration_time,key_frame','-of','json',str(ROOT/mb['path'])]
        p=subprocess.run(command,capture_output=True,check=True,timeout=20);frames=json.loads(p.stdout)['frames'];times=np.array([float(f['best_effort_timestamp_time']) for f in frames]);assert len(times)==60 and np.max(abs(times-np.arange(60)/FPS))<1e-6
        video_checks.append(dict(trial_number=t['trial_number'],video_binding=mb,frames=60,timestamp_max_error_s=float(np.max(abs(times-np.arange(60)/FPS))),timestamps_monotone=bool(np.all(np.diff(times)>0))))
    for b in inputs:check(b)
    assert not any(k in sys.modules for k in ['torch','bpy','models','trainers'])
    with (OUT/'localized_arrays_v1.npz').open('xb') as f:np.savez(f,**arrays)
    save('result_v1.json',dict(status='SAVED_TWO_SOURCE_FOUR_TRACK_LOCALIZATION_COMPLETE',input_bindings=inputs,selected_trial_side_map=side_map,source_start_frame15=100,fps=15,seam_destination_indices0=list(SEAMS),summaries=summaries,top_step_events=events,angular_metrics=angular,amplitudes=amplitudes,lookahead_recomputation_comparison=revisions,source_render_parity=parity,video_timestamp_checks=video_checks,array_binding=binding(OUT/'localized_arrays_v1.npz'),elapsed_seconds=time.monotonic()-began,peak_RSS_bytes=peak,new_model_calls=0,new_updates=0,GPU_calls=0,new_render_calls=0,weights_loaded=0,scope='Two exposed source clips from the same speaker, four generated motion tracks; trials1/8 repeat identical gesture tracks. Source FK root/unmodeled rotations fixed consistently with existing diagnostic rendering. No new model generation, intervention, repair, significance or generalization claim. Exact observer-reported instants were not supplied; event peaks are descriptive candidates, not confirmed fixation times.'))
    print(json.dumps(dict(status='COMPLETE',seconds=time.monotonic()-began,peak_MiB=peak/2**20,tracks=[dict(source_index=s['source_index'],seed=s['seed'],hands={j:{k:s['joints'][j][k] for k in ['max_step_cm','max_step_index','RMS_acceleration','interior_acceleration_GT_ratio','seam_acceleration_energy_fraction','reversals_over90deg_both_steps_over1cm']} for j in ['LeftHand','RightHand']}) for s in summaries if s['kind']=='E9']),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
