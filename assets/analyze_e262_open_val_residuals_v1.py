# -*- coding: utf-8 -*-
"""CPU saved-output diagnostics of every open-val clip/seed; no model imports."""
from pathlib import Path
import ast,hashlib,importlib.util,json,math,os,shutil,sys,time
ROOT=Path(__file__).absolute().parents[1];NS='logs/e262_open_val_residuals_20261013';OUT=ROOT/NS
SOURCE='assets/analyze_e262_open_val_residuals_v1.py'
PREVIOUS='logs/e261_open_val_second_seed_20261013/final_receipt_v1.json';SHA='913730b6a91fc41244df2c59d0b1e55efad3470d84b9045358d93ec9bf7174e5'
s=importlib.util.spec_from_file_location('e261_bound_reader',ROOT/'assets/probe_e261_open_val_second_seed_v1.py');r=importlib.util.module_from_spec(s);s.loader.exec_module(r)
def load(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    assert len(raw)<=2<<20 and export_bytes()+len(raw)+(1<<20)<=32<<20
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return r.snapshot(NS+'/'+name)['binding']
def export_bytes():return sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())
def literals(path,name):
    tree=ast.parse((ROOT/path).read_bytes());return list(ast.literal_eval(next(x.value for x in tree.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in x.targets))))
def rss():
    # Frozen Windows observed peak-memory reader, no model dependency.
    spec=importlib.util.spec_from_file_location('e252_memory_observer',ROOT/'assets/analyze_e252_solomon_drift_v1.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m.rss()
def prepare():
    r.framework_free();assert not OUT.exists();prev=r.snapshot(PREVIOUS);assert prev['binding']['sha256']==SHA;final=load(PREVIOUS)
    assert final['complete_own_history_expression_bitwise_preserved_both_seeds']
    protected={x['binding']['path']:x for x in load('logs/e261_open_val_second_seed_20261013/preservation_v1.json')['protected']+final['source_snapshots']}
    record=next(x for x in final['documentation_bindings'] if x['path'].endswith('/2026-10-13-open-validation-two-seed-replication.md'))
    for b in final['artifact_bindings']+[prev['binding'],record,final['formal_thesis_body']]:
        x=r.snapshot(b['path']);assert x['binding']==b;protected[b['path']]=x
    for x in protected.values():r.verify(x)
    plan=load('logs/e261_open_val_second_seed_20261013/next_cpu_quality_preview_design_v1.json');assert plan['all_samples_required'] and plan['seeds']==[144123,244123]
    prior=load('logs/e261_open_val_second_seed_20261013/protocol_v1.json');bank=next(x for x in prior['materials'] if x['role']=='bank');cardrow=next(x for x in prior['materials'] if x['role']=='card');card=load(cardrow['binding']['path'])
    inputs={x['binding']['path']:x for x in [dict(binding=bank['binding'],identity=bank['identity']),dict(binding=cardrow['binding'],identity=cardrow['identity'])]}
    for pair in plan['pairs']:
        for name in ('actual_outcome_v1.json','quality_metrics_v1.json','generated_reference.npy','generated_candidate.npy','committed_reference.npy','committed_candidate.npy'):path=pair['namespace']+'/'+name;inputs[path]=r.snapshot(path)
    raw=[]
    bound={x['binding']['path']:x for x in card['input_snapshots']}
    for clip in prior['clip_metadata']:
        paths={key:clip['raw_sources'][key] for key in ('bvh','wave')}
        for path in paths.values():r.verify(bound[path]);inputs[path]=bound[path]
        raw.append(dict(clip=clip['clip'],paths=paths))
    tools={}
    for name in ('ffmpeg','ffprobe'):
        path=shutil.which(name);assert path;tools[name]=r.snapshot(path)
    sources=[r.snapshot(path) for path in (SOURCE,'assets/render_e262_open_val_previews_v1.py','assets/render_v5_memorization_review.py','assets/render_e252_solomon_preview_v1.py','assets/analyze_e252_solomon_drift_v1.py','assets/analyze_official_pair_quality_regions.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py')]
    for x in sources:compile((ROOT/x['binding']['path']).read_bytes(),x['binding']['path'],'exec',dont_inherit=True)
    OUT.mkdir();save('preservation_v1.json',dict(protected=[protected[k] for k in sorted(protected)],previous=prev['binding']))
    p=dict(schema='E262_ALL_OPEN_VAL_SAVED_OUTPUT_CPU_DIAGNOSIS',previous=prev['binding'],inputs=list(inputs.values()),sources=sources,tools=tools,bank_binding=bank['binding'],card_binding=cardrow['binding'],clips=plan['clips'],pairs=plan['pairs'],raw_sources=raw,frames=180,fps=15,source_start_frame15=100,commit_blocks=[[0,30]]+[[30+10*i,40+10*i] for i in range(15)],seam_edges=list(range(29,170,10)),analysis_seconds=30,render_seconds=180,rss_bytes=2<<30,export_bytes=32<<20,reserve_bytes=1<<20,preview_frames=[0,90,179],fixed_facial_channels=['jawOpen','mouthSmileLeft','mouthLowerDownLeft','browInnerUp'],posthoc_analysis=True,all8_pairs_required=True,root_unmodeled_joints='same original first aligned BVH frame for all methods; not full-body locomotion prediction',no_parameter_or_threshold_selection=True,OS_hard_limit_claim=False,model_calls=0,cuda_calls=0,optimizer_updates=0,training_admission='NO_GO',independent_review=False)
    print(json.dumps(dict(status='PREPARED_ALL8_CPU_DIAGNOSTICS_AND_PREVIEWS',binding=save('protocol_v1.json',p),protected_files=len(protected))))
def read_data(p):
    import numpy as np
    with np.load(ROOT/p['bank_binding']['path'],allow_pickle=False) as z:bank={k:z[k].astype(np.float64) for k in ('aa_mean','aa_std','face_mean','face_std','raw_gt_axis_angle','raw_gt_face')}
    data={}
    for pair in p['pairs']:
        for variant in ('reference','candidate'):
            x=np.load(ROOT/pair['namespace']/('committed_'+variant+'.npy'),allow_pickle=False);assert x.shape==(4,180,192) and x.dtype==np.float32 and np.isfinite(x).all()
            data[variant,pair['seed']]=dict(aa=(x[...,:141].astype(np.float64)*bank['aa_std']+bank['aa_mean']).reshape(4,180,47,3),face=x[...,141:].astype(np.float64)*bank['face_std']+bank['face_mean'])
        assert np.array_equal(data['reference',pair['seed']]['face'],data['candidate',pair['seed']]['face'])
    return bank,data
def analyze():
    start=time.monotonic();p=load(NS+'/protocol_v1.json')
    import numpy as np
    from scipy.spatial.transform import Rotation
    for x in p['inputs']+p['sources']:r.verify(x)
    def budget():assert time.monotonic()-start<30 and rss()<2<<30
    bank,data=read_data(p);names=literals('datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_JOINTS')
    arm=[i for i,n in enumerate(names) if n in {side+part for side in ('R','L') for part in ('Shoulder','Arm','Arm1','Hand')}];finger=[i for i,n in enumerate(names) if n.startswith(('RHand','LHand')) and n not in ('RHand','LHand')];assert len(arm)==8 and len(finger)==36
    groups=dict(arm=arm,finger=finger);cases=[];blocks=[];joints=[];frames=[];histories=[];audit_rows=[]
    def movement(aa):
        rot=Rotation.from_rotvec(aa.reshape(-1,3));quat=rot.as_quat().reshape(180,47,4);base=Rotation.from_quat(np.broadcast_to(quat[:1],quat.shape).reshape(-1,4));relative=base.inv()*rot
        inc=(Rotation.from_quat(quat[:-1].reshape(-1,4)).inv()*Rotation.from_quat(quat[1:].reshape(-1,4))).as_rotvec().reshape(179,47,3);jerk=np.diff(inc*15,n=2,axis=0)*15**2
        seam=np.asarray([any(i<=edge<i+3 for edge in p['seam_edges']) for i in range(177)])
        return dict(rot=rot,relative=relative,amplitude=relative.magnitude().reshape(180,47),step=np.linalg.norm(inc,axis=-1),jerk_sq=np.sum(jerk**2,axis=-1),seam_stencil=seam)
    for pair in p['pairs']:
        seed=pair['seed'];quality=load(pair['namespace']+'/quality_metrics_v1.json')
        windows={v:np.load(ROOT/pair['namespace']/('generated_'+v+'.npy'),allow_pickle=False) for v in ('reference','candidate')}
        for ci,clip in enumerate(p['clips']):
            budget();values={v:data[v,seed]['aa'][ci] for v in ('reference','candidate')};values['GT']=bank['raw_gt_axis_angle'][ci,:180].reshape(180,47,3);motion={v:movement(x) for v,x in values.items()};errors={v:np.rad2deg((motion['GT']['rot'].inv()*motion[v]['rot']).magnitude()).reshape(180,47) for v in ('reference','candidate')};delta=errors['candidate']**2-errors['reference']**2
            case=dict(clip=clip,seed=seed,groups={})
            for group,idx in groups.items():
                g={}
                for variant in ('GT','reference','candidate'):
                    z=motion[variant];energy=z['jerk_sq'][:,idx];total=float(energy.sum());amp=float(np.sqrt(np.mean(z['amplitude'][:,idx]**2)));jerk=float(np.sqrt(np.mean(energy)))
                    row=dict(amplitude_rms_rad=amp,jerk_proxy_rms=jerk,seam_stencil_count=int(z['seam_stencil'].sum()),all_jerk_stencil_count=177,seam_stencil_jerk_energy_fraction=float(energy[z['seam_stencil']].sum()/total) if total else None,seam_step_max_deg=float(np.rad2deg(z['step'][p['seam_edges']][:,idx].max())))
                    if variant!='GT':
                        relative_error=np.rad2deg((motion['GT']['relative'].inv()*z['relative']).magnitude()).reshape(180,47)
                        row.update(pose_RMS_deg=float(np.sqrt(np.mean(errors[variant][:,idx]**2))),first_frame_pose_RMS_deg=float(np.sqrt(np.mean(errors[variant][0,idx]**2))),relative_to_own_first_frame_motion_RMS_error_deg=float(np.sqrt(np.mean(relative_error[:,idx]**2))))
                        old=next(x['statistics']['pose'][group] for x in quality['case_rows'] if x['variant']==variant and x['clip']==clip and x['scope']=='complete180')
                        assert abs(row['pose_RMS_deg']-old['pose_rms_deg'])<1e-9 and abs(amp-old['amplitude_rms'])<1e-10 and abs(jerk-old['jerk_rms'])<1e-9
                        scalar=math.fsum(float(x*x) for x in errors[variant][:,idx].ravel());assert abs(scalar-float(np.sum(errors[variant][:,idx]**2)))<1e-7
                        audit_rows.append(dict(clip=clip,seed=seed,group=group,variant=variant,pose_SSE_deg2_fsum=scalar,previous_score_matched=True))
                    g[variant]=row
                g['signed_pose_SSE_candidate_minus_reference']=float(delta[:,idx].sum());g['candidate_amplitude_over_GT']=g['candidate']['amplitude_rms_rad']/g['GT']['amplitude_rms_rad'];g['reference_amplitude_over_GT']=g['reference']['amplitude_rms_rad']/g['GT']['amplitude_rms_rad'];case['groups'][group]=g
            cases.append(case)
            for wi,(lo,hi) in enumerate(p['commit_blocks']):
                b=dict(clip=clip,seed=seed,window=wi,frames=[lo,hi],seconds=[lo/15,hi/15])
                for group,idx in groups.items():
                    b[group+'_signed_pose_SSE_delta']=float(delta[lo:hi,idx].sum())
                    for variant in ('reference','candidate'):b[group+'_'+variant+'_RMS_deg']=float(np.sqrt(np.mean(errors[variant][lo:hi,idx]**2)))
                blocks.append(b)
                prefix={v:windows[v][ci,wi,:20,:141].astype(np.float64)*bank['aa_std']+bank['aa_mean'] for v in ('reference','candidate')}
                gap=np.rad2deg((Rotation.from_rotvec(prefix['reference'].reshape(-1,3)).inv()*Rotation.from_rotvec(prefix['candidate'].reshape(-1,3))).magnitude()).reshape(20,47)
                histories.append(dict(clip=clip,seed=seed,window=wi,prefix_frames=20 if wi else 0,arm_prefix_gap_RMS_deg=float(np.sqrt(np.mean(gap[:,arm]**2))) if wi else None,finger_prefix_gap_RMS_deg=float(np.sqrt(np.mean(gap[:,finger]**2))) if wi else None,face_prefix_bitwise_equal=bool(np.array_equal(windows['reference'][ci,wi,:20,141:],windows['candidate'][ci,wi,:20,141:]))))
            for ji,name in enumerate(names):joints.append(dict(clip=clip,seed=seed,joint=name,is_arm=ji in arm,is_finger=ji in finger,reference_pose_SSE_deg2=float(np.sum(errors['reference'][:,ji]**2)),candidate_pose_SSE_deg2=float(np.sum(errors['candidate'][:,ji]**2)),signed_pose_SSE_delta=float(np.sum(delta[:,ji]))))
            for t in range(180):
                row=dict(clip=clip,seed=seed,frame=t,clip_seconds=t/15,source_seconds=(100+t)/15)
                for group,idx in groups.items():
                    row[group+'_signed_pose_SSE_delta']=float(delta[t,idx].sum())
                    for variant in ('reference','candidate'):row[group+'_'+variant+'_RMS_deg']=float(np.sqrt(np.mean(errors[variant][t,idx]**2)))
                frames.append(row)
            for group,idx in groups.items():
                total=case['groups'][group]['signed_pose_SSE_candidate_minus_reference'];allrows=lambda rows:[x for x in rows if x['clip']==clip and x['seed']==seed]
                assert abs(math.fsum(x[group+'_signed_pose_SSE_delta'] for x in allrows(blocks))-total)<1e-7 and abs(math.fsum(x[group+'_signed_pose_SSE_delta'] for x in allrows(frames))-total)<1e-7
                assert abs(math.fsum(x['signed_pose_SSE_delta'] for x in allrows(joints) if x['joint'] in [names[i] for i in idx])-total)<1e-7
    assert all(x['face_prefix_bitwise_equal'] for x in histories)
    budget()
    for x in p['inputs']+p['sources']:r.verify(x)
    report=dict(status='COMPLETE_ALL8_OPEN_VAL_RESIDUAL_DIAGNOSIS',source_snapshot=r.snapshot(SOURCE),protocol_binding=r.snapshot(NS+'/protocol_v1.json')['binding'],case_rows=cases,commit_block_rows=blocks,joint_rows=joints,per_frame_rows=frames,prefix_gap_rows=histories,math_fsum_and_previous_score_checks=audit_rows,all_positive_and_negative_SSE_retained=True,all8_pairs_retained=True,all_face_prefixes_bitwise_equal=True,amplitude_definition='RMS principal geodesic displacement relative to each trajectory first frame',motion_shape_definition='SO3 error of GT and prediction each relative to own first frame; not an additive bias/error decomposition',jerk_definition='local relative rotation increments finite differences; each stencil supports framesi..i+3; seam stencil includes any commit-crossing edge, not causal attribution',posthoc_analysis=True,no_independent_sample_or_causal_claim=True,no_new_parameter_or_threshold_selection=True,model_calls=0,cuda_calls=0,optimizer_updates=0,independent_review=False,elapsed_seconds=time.monotonic()-start,peak_rss_bytes=rss(),OS_hard_limit_claim=False,training_admission='NO_GO')
    print(json.dumps(dict(status=report['status'],binding=save('residual_metrics_v1.json',report),cases=len(cases),blocks=len(blocks),joints=len(joints),frames=len(frames),seconds=report['elapsed_seconds'])))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--analyze']:analyze()
    else:raise ValueError('Explicit prepare or CPU analyze mode required')
