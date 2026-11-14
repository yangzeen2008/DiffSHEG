"""Saved-array SO(3) release probes only; no model, training, renderer or defaults."""
from pathlib import Path
import hashlib,json,sys,time,importlib.util
import numpy as np
import psutil
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_boundary_repair_feasibility_20261022'
BASE=ROOT/'logs/c010_reported_motion_localization_20261022'
SEAMS=(30,40,50);LENGTHS=(3,5,7);FPS=15

def bind(p):
    p=Path(p);p=p if p.is_absolute() else ROOT/p;raw=p.read_bytes()
    return dict(path=p.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def check(b):assert bind(b['path'])==b,b['path']
def save(name,data):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
def matrices(aa):return Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(*aa.shape[:-1],3,3)
def vectors(r):return Rotation.from_matrix(r.reshape(-1,3,3)).as_rotvec().reshape(*r.shape[:-2],3)
def exp(v):return Rotation.from_rotvec(v.reshape(-1,3)).as_matrix().reshape(*v.shape[:-1],3,3)
def rms(x):return float(np.sqrt(np.mean(np.asarray(x,dtype=float)**2)))
def angle(a,b):return np.rad2deg(np.linalg.norm(vectors(np.swapaxes(a,-1,-2)@b),axis=-1))

def release(aa,b,length):
    """NumPy physical-rotation counterpart of existing monotone release formula.

    Preserves the published prefix and the target frame/tail exactly as arrays.
    Only first length-1 free poses are changed; no GT enters construction.
    """
    assert length in LENGTHS and b>=2 and b+length< len(aa)
    out=aa.copy();r=matrices(aa);previous,last=r[b-2],r[b-1]
    entry_delta=np.swapaxes(previous,-1,-2)@last;first=last@entry_delta
    target_index=b+length-1;target=r[target_index];target_delta=vectors(np.swapaxes(first,-1,-2)@target)
    entry=vectors(entry_delta);exit_=vectors(np.swapaxes(target,-1,-2)@r[target_index+1])
    distance2=np.maximum(np.sum(target_delta**2,axis=-1,keepdims=True),1e-8)
    entry_slope=np.clip((length-1)*np.sum(entry*target_delta,axis=-1,keepdims=True)/distance2,0,3)
    exit_slope=np.clip((length-1)*np.sum(exit_*target_delta,axis=-1,keepdims=True)/distance2,0,3)
    u=np.linspace(0,1,length)[:,None,None];u2=u*u;u3=u2*u
    phase=np.clip((u3-2*u2+u)*entry_slope+(-2*u3+3*u2)+(u3-u2)*exit_slope,0,1)
    phase=np.maximum.accumulate(phase,axis=0)
    repaired=first[None]@exp(phase*target_delta[None])
    out[b:b+length-1]=vectors(repaired[:-1])
    assert np.array_equal(out[:b],aa[:b]) and np.array_equal(out[b+length-1:],aa[b+length-1:])
    assert np.max(angle(matrices(out[b:b+1])[0],first))<1e-10
    return out

def masks(order,changed,length=None,seams=SEAMS):
    crossing=np.array([any(i<b<=i+order for b in seams) for i in range(60-order)])
    touched=np.array([changed[i:i+order+1].any() for i in range(60-order)])
    late=np.zeros(60-order,dtype=bool)
    if length:
        late_frames={k for b in seams for k in [b+length-2,b+length-1,b+length]}
        late=np.array([any(k in late_frames for k in range(i,i+order+1)) for i in range(60-order)])&~crossing
    return crossing,touched,late

def measure(aa,raw,gt,source,fk,groups,changed,length=None,seams=SEAMS):
    r=matrices(aa);base_r=matrices(raw);gt_r=matrices(gt)
    _,_,positions=fk(aa,source);_,_,base_positions=fk(raw,source)
    assert np.array_equal(positions[~changed],base_positions[~changed])
    idx={n['name']:i for i,n in enumerate(source['nodes'])};joints=['Head','LeftHand','RightHand'];pos=positions[:,[idx[j] for j in joints]]
    pose=angle(gt_r,r);correction=angle(base_r,r);amp=angle(np.broadcast_to(r[:1],r.shape),r)
    v=np.rad2deg(vectors(np.swapaxes(r[:-1],-1,-2)@r[1:]))*FPS
    out=dict(pose_vs_GT={},correction_vs_raw={},amplitude_from_first_frame={},block_pairwise_amplitude={},position={},entry_local_velocity_change_RMS_deg_s={})
    for name,ids in groups.items():
        p=pose[:,ids];c=correction[:,ids]
        out['pose_vs_GT'][name]=dict(RMS_degrees=rms(p),p95_degrees=float(np.percentile(p,95)),max_degrees=float(p.max()),changed_frames_RMS_degrees=rms(p[changed]) if changed.any() else None)
        out['correction_vs_raw'][name]=dict(RMS_degrees=rms(c),p95_degrees=float(np.percentile(c,95)),max_degrees=float(c.max()))
        out['amplitude_from_first_frame'][name]=rms(amp[:,ids])
        out['block_pairwise_amplitude'][name]=[]
        for start,end in [(0,30),(30,40),(40,50),(50,60)]:
            i,j=np.triu_indices(end-start,1);degrees=angle(r[start+i][:,ids],r[start+j][:,ids])
            out['block_pairwise_amplitude'][name].append(dict(start_frame0=start,end_frame0_exclusive=end,RMS_degrees=rms(degrees)))
        out['entry_local_velocity_change_RMS_deg_s'][name]=[rms(v[b-1,ids]-v[b-2,ids]) for b in seams]
    for ji,j in enumerate(joints):
        p=pos[:,ji];d=np.diff(p,axis=0)*FPS;a=np.diff(p,n=2,axis=0)*FPS**2;jr=np.diff(p,n=3,axis=0)*FPS**3
        row={}
        for order,derivative,name in [(1,d,'speed_m_s'),(2,a,'acceleration_m_s2'),(3,jr,'jerk_m_s3')]:
            norm=np.linalg.norm(derivative,axis=-1);cross,touched,late=masks(order,changed,length,seams)
            def stat(mask):return dict(count=int(mask.sum()),RMS=rms(norm[mask]) if mask.any() else None,max=float(norm[mask].max()) if mask.any() else None)
            row[name]=dict(all=stat(np.ones(len(norm),dtype=bool)),seam=stat(cross),interior_all=stat(~cross),interior_modified_support=stat(~cross&touched),interior_untouched_support=stat(~cross&~touched),late_return=stat(late))
        row['seam_step_cm']=(np.linalg.norm(np.diff(p,axis=0),axis=-1)[np.asarray(seams)-1]*100).tolist()
        row['max_step_cm']=float(np.linalg.norm(np.diff(p,axis=0),axis=-1).max()*100)
        row['max_step_destination_frame1']=int(np.linalg.norm(np.diff(p,axis=0),axis=-1).argmax()+2)
        out['position'][j]=row
    out['changed_frame_count']=int(changed.sum());out['unchanged_positions_bitwise_equal']=True
    return out,pos

def comparisons(c,base,groups):
    result={}
    for name in groups:
        pose_delta=c['pose_vs_GT'][name]['RMS_degrees']-base['pose_vs_GT'][name]['RMS_degrees']
        amplitude_ratio=c['amplitude_from_first_frame'][name]/base['amplitude_from_first_frame'][name]
        blockratios=[a['RMS_degrees']/b['RMS_degrees'] for a,b in zip(c['block_pairwise_amplitude'][name],base['block_pairwise_amplitude'][name])]
        result[name]=dict(pose_RMS_delta_degrees=pose_delta,amplitude_from_first_ratio=amplitude_ratio,committed_block_pairwise_amplitude_ratios=blockratios)
    return result

def main():
    began=time.monotonic();assert not OUT.exists();assert psutil.virtual_memory().available>1<<30
    prior=json.loads((BASE/'current_handoff_and_result_v1.json').read_text('utf8'))
    for b in prior['bindings']:check(b)
    inputs=prior['bindings']+[bind(Path(__file__)),bind(ROOT/'assets/localize_c010_reported_motion_v1.py'),bind(ROOT/'models/flow_matching.py'),bind(ROOT/'paper-workbench/records/2026-09-25-v5-gradual-target-return-audit.md')]
    spec=importlib.util.spec_from_file_location('saved_motion_helper',ROOT/'assets/localize_c010_reported_motion_v1.py');helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    sources={};groups_by_source={}
    for si,name in [(3,'Lawrence6'),(5,'Lawrence108')]:
        rp=ROOT/f'logs/c010_E9_{name}_two_anchor_20261021/anchor_E1/render_plan_v1.json';inputs.append(bind(rp));source=json.loads(rp.read_text('utf8'))['source'];sources[si]=source
        names=[source['nodes'][i]['name'] for i in source['joint_nodes']]
        arms=[names.index(j) for j in ['LeftShoulder','LeftArm','LeftForeArm','LeftHand','RightShoulder','RightArm','RightForeArm','RightHand']]
        torso=[names.index(j) for j in ['Spine','Neck','Neck1']]
        groups_by_source[si]={'all47':list(range(47)),'arms8':arms,'torso3':torso,'fingers36':[i for i in range(47) if i not in arms+torso]}
    assert groups_by_source[3]==groups_by_source[5]
    inputs=list({b['path']:b for b in inputs}.values())
    for b in inputs:check(b)
    OUT.mkdir();save('execution_plan_v1.json',dict(status='FROZEN_BEFORE_CANDIDATE_ARRAYS',input_bindings=inputs,source_indices=[3,5],source_clips=2,speakers=1,seeds=[144123,244123],frames=60,fps=15,seam_destination_indices0=list(SEAMS),candidate_lengths_frames=list(LENGTHS),
        construction='Existing monotone shortest-path SO3 release formula mirrored in NumPy: first free pose continues last local angular increment; monotone cubic scalar phase connects to unchanged raw pose at b+L-1, using original exit increment. All47 joints, no GT, no face edits. First L-1 poses change; target/tail exact.',
        study_design='Three lengths frozen before candidate metrics, no tuning or best-seed selection.36 single-boundary probes plus12 combined postprocessing tracks; all outcomes retained.',
        history='At each operation, all already committed frames/prefix remain bitwise unchanged. In combined tracks earlier corrections make later historical context differ from archived model input; never claim new model closed-loop consistency.',
        evaluation='GT is offline evaluator only. Report SO3 pose/correction all47/arms/torso/fingers; first-frame activity and per-commit-block pairwise amplitude; seam versus all interior, touched interior, untouched interior and late return. A jump moved to transition end is not success.',
        decision='No naturalness threshold, efficacy pass or default promotion. Report per-track strict dominance: seam hand acceleration/jerk lower, GT all47+arms pose RMS non-worse, all47+arms first-frame and every later-block amplitude not reduced; no tolerance invented after results. Also display continuous tradeoffs instead of treating this stringent diagnostic as a validated quality standard.',
        exclusions='No loading weights, model execution, training, GT-based target fitting, face changes, Blender, new videos, source material replacement, default edits or holdout.',
        CPU_seconds=180,RSS_limit_bytes=1073741824,STOP_file='STOP.json',new_updates=0,new_model_calls=0,new_render_calls=0,GPU_calls=0))
    peak=0
    def budget():
        nonlocal peak
        peak=max(peak,psutil.Process().memory_info().rss)
        assert time.monotonic()-began<180 and peak<1073741824 and not (OUT/'STOP.json').exists()
    with np.load(BASE/'localized_arrays_v1.npz',allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    results=[];probe_rows=[];output={};controls=[]
    for si in [3,5]:
        gt=arrays[f's{si}_GT_None_axis_angle'];groups=groups_by_source[si];source=sources[si]
        gm,gpos=measure(gt,gt,gt,source,helper.fk,groups,np.zeros(60,dtype=bool));controls.append(dict(source_index=si,kind='GT',metrics=gm))
        for seed in [144123,244123]:
            raw=arrays[f's{si}_E9_{seed}_axis_angle'];baseline,rawpos=measure(raw,raw,gt,source,helper.fk,groups,np.zeros(60,dtype=bool));controls.append(dict(source_index=si,kind='raw',seed=seed,metrics=baseline))
            output[f's{si}_{seed}_raw']=raw
            for length in LENGTHS:
                budget()
                for b in SEAMS:
                    one=release(raw,b,length);changed=np.zeros(60,dtype=bool);changed[b:b+length-1]=True
                    m,_=measure(one,raw,gt,source,helper.fk,groups,changed,length,seams=(b,))
                    probe_rows.append(dict(source_index=si,seed=seed,length=length,seam_destination_frame0=b,metrics=m))
                candidate=raw.copy();committed_prefix_checks=[]
                for b in SEAMS:
                    before=candidate.copy();candidate=release(candidate,b,length)
                    assert np.array_equal(candidate[:b],before[:b])
                    historical_difference=np.max(np.linalg.norm(candidate[max(0,b-20):b]-raw[max(0,b-20):b],axis=-1),axis=-1)>0
                    committed_prefix_checks.append(dict(boundary=b,already_published_prefix_exact=True,previous20_frames_differing_from_archived_model_context=int(historical_difference.sum())))
                changed=np.zeros(60,dtype=bool)
                for b in SEAMS:changed[b:b+length-1]=True
                assert np.array_equal(candidate[~changed],raw[~changed]);metrics,pos=measure(candidate,raw,gt,source,helper.fk,groups,changed,length)
                compare=comparisons(metrics,baseline,groups)
                def hand_metric(m,field):return float(np.sqrt(np.mean([m['position'][j][field]['seam']['RMS']**2 for j in ['LeftHand','RightHand']])))
                ratios={f:hand_metric(metrics,f)/hand_metric(baseline,f) for f in ['acceleration_m_s2','jerk_m_s3']}
                # Fixed comparative checks, not naturalness thresholds.
                nonworse_pose=all(compare[g]['pose_RMS_delta_degrees']<=1e-10 for g in ['all47','arms8'])
                no_amp_loss=all(compare[g]['amplitude_from_first_ratio']>=1-1e-10 and min(compare[g]['committed_block_pairwise_amplitude_ratios'][1:])>=1-1e-10 for g in ['all47','arms8'])
                row=dict(source_index=si,seed=seed,length=length,metrics=metrics,vs_raw=compare,seam_hand_RMS_ratios=ratios,prefix_checks=committed_prefix_checks,strict_comparative_flags=dict(seam_acceleration_and_jerk_both_lower=all(v<1 for v in ratios.values()),GT_pose_all47_arms_nonworse=nonworse_pose,amplitude_all47_arms_no_loss=no_amp_loss,all_three=all(v<1 for v in ratios.values()) and nonworse_pose and no_amp_loss))
                results.append(row);output[f's{si}_{seed}_L{length}_candidate_axis_angle']=candidate;output[f's{si}_{seed}_L{length}_positions']=pos
    for b in inputs:check(b)
    assert not any(k in sys.modules for k in ['torch','bpy','models','trainers'])
    with (OUT/'candidate_arrays_v1.npz').open('xb') as f:np.savez(f,**output)
    save('result_v1.json',dict(status='ARRAY_ONLY_BOUNDARY_RELEASE_FEASIBILITY_COMPLETE',input_bindings=inputs,controls=controls,single_boundary_probes=probe_rows,combined_candidates=results,array_binding=bind(OUT/'candidate_arrays_v1.npz'),elapsed_seconds=time.monotonic()-began,peak_RSS_bytes=peak,candidate_construction_uses_GT=False,known_published_history_immutable=True,new_model_calls=0,new_updates=0,new_render_calls=0,GPU_calls=0,quality_accepted=False,default_changed=False,scope='Four saved motion tracks/two exposed clips/one speaker. Synthetic postprocessed rotations, not regenerated outputs or a closed-loop model trial.36 local probes and12 combined candidates are repeated diagnostics, not independent participants/sources.'))
    print(json.dumps(dict(status='COMPLETE',seconds=time.monotonic()-began,peak_MiB=peak/2**20,candidates=[dict(source_index=x['source_index'],seed=x['seed'],L=x['length'],seam_ratios=x['seam_hand_RMS_ratios'],pose_all47_delta=x['vs_raw']['all47']['pose_RMS_delta_degrees'],pose_arms_delta=x['vs_raw']['arms8']['pose_RMS_delta_degrees'],amp_arms_ratio=x['vs_raw']['arms8']['amplitude_from_first_ratio'],flags=x['strict_comparative_flags']) for x in results]),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
