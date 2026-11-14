"""CPU-only exploratory localization from frozen E251 arrays, no model or GPU."""
from pathlib import Path
import ast,hashlib,json,math,os,stat,sys,time
ROOT=Path(__file__).absolute().parents[1];NS='logs/e252_solomon_drift_20261013';OUT=ROOT/NS
OLD='logs/e251_self_history_quality_20261013'
PREVIOUS=OLD+'/final_receipt_v1.json';PREVIOUS_SHA='b065be7444df344df8b293ea3723ace3d0d69af03117215055951e9601fa10b9'
SOURCE='assets/analyze_e252_solomon_drift_v1.py'
SOURCES=(SOURCE,'assets/render_e252_solomon_preview_v1.py','assets/render_v5_memorization_review.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py')
def require(ok,message):
    if not ok:raise ValueError(message)
def identity(s):return dict(device=s.st_dev,inode=s.st_ino,size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)
def snapshot(path):
    p=Path(path);p=p if p.is_absolute() else ROOT/p;s=p.lstat();require(stat.S_ISREG(s.st_mode) and not stat.S_ISLNK(s.st_mode) and not getattr(s,'st_file_attributes',0)&0x400,'Ordinary input')
    h=hashlib.sha256()
    with p.open('rb') as f:
        require(identity(os.fstat(f.fileno()))==identity(s),'Original handle')
        for raw in iter(lambda:f.read(1<<20),b''):h.update(raw)
        require(identity(os.fstat(f.fileno()))==identity(s),'Stable handle')
    require(identity(p.stat())==identity(s),'Stable path')
    label=p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)
    return dict(binding=dict(path=label,bytes=s.st_size,sha256=h.hexdigest()),identity=identity(s))
def verify(row):require(snapshot(row['binding']['path'])==row,'Original raw SHA and id5')
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    require(len(raw)<=2<<20 and sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())+len(raw)+(1<<20)<=32<<20,'Original metadata/export caps')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return snapshot(NS+'/'+name)['binding']
def literals(path,symbol):
    tree=ast.parse((ROOT/path).read_bytes());return list(ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==symbol for t in n.targets))))
def rss():
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ('peak_ws','ws','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile')]
    c=Counters();c.cb=ctypes.sizeof(c)
    k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=wintypes.HANDLE
    f=ctypes.WinDLL('psapi',use_last_error=True).GetProcessMemoryInfo;f.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD];f.restype=wintypes.BOOL
    require(f(k.GetCurrentProcess(),ctypes.byref(c),c.cb),'Observed process memory')
    return int(c.peak_ws)
def prepare():
    require(not OUT.exists(),'Fresh CPU namespace');finalrow=snapshot(PREVIOUS);require(finalrow['binding']['sha256']==PREVIOUS_SHA,'Pinned E251 archive')
    final=json.loads((ROOT/PREVIOUS).read_bytes());require(final['runtime_result']=='PASS_COMPLETE_SELF_HISTORY_GENERATION','Complete real generation')
    baseline=json.loads((ROOT/OLD/'preservation_v1.json').read_bytes());rows={r['binding']['path']:r for r in baseline['protected']+final['source_snapshots']}
    record=next(b for b in final['documentation_bindings'] if b['path'].endswith('/2026-10-13-e9-self-history-quality.md'))
    for b in final['artifact_bindings']+[finalrow['binding'],record,final['formal_thesis_body']]:
        row=snapshot(b['path']);require(row['binding']==b,'Unchanged previous artifact');rows[b['path']]=row
    for row in rows.values():verify(row)
    oldp=json.loads((ROOT/OLD/'protocol_v1.json').read_bytes());material={r['role']:r for r in oldp['materials']}
    card=json.loads((ROOT/material['card']['binding']['path']).read_bytes());source=card['raw_source_alignment'][2]
    raw_inputs=[snapshot(source['paths'][key]) for key in ('bvh','wave')]
    for row in raw_inputs:require(row['binding']==card['input_bindings'][row['binding']['path']],'Original media binding from data card')
    inputs=[snapshot(OLD+'/'+name) for name in ('actual_outcome_v1.json','quality_metrics_v1.json','protocol_v1.json')]
    for steps in (50,25):
        for seed in (144123,244123):
            for kind in ('committed','generated'):inputs.append(snapshot(OLD+'/'+kind+'_'+str(steps)+'_'+str(seed)+'.npy'))
    inputs += [dict(binding=material[key]['binding'],identity=material[key]['identity']) for key in ('bank','card')]+raw_inputs
    sources=[snapshot(path) for path in SOURCES]
    for row in sources:compile((ROOT/row['binding']['path']).read_bytes(),str(ROOT/row['binding']['path']),'exec',dont_inherit=True)
    OUT.mkdir();save('preservation_v1.json',dict(protected=[rows[k] for k in sorted(rows)],previous=finalrow['binding']))
    protocol=dict(schema='E252_SAVED_OUTPUT_EXPLORATORY_DRIFT_V1',inputs=inputs,sources=sources,previous=finalrow['binding'],
        selected_clip='3_solomon_0_81_81',selected_clip_index=2,selected_seed=144123,selection_reason='previous complete-chain E251 descriptive mouth RMSE exception; outcome-informed exploratory localization',
        retained_clips=oldp['clips'],retained_seeds=[144123,244123],steps=[50,25],frames=180,fps=15,
        commit_blocks=[[0,30]]+[[30+10*i,40+10*i] for i in range(15)],all_positive_and_negative_contributions_retained=True,
        ranking='SSE25 minus SSE50 by commit block, channel and joint; top six positive mouth channels for diagnostic preview, no new acceptance threshold',
        next_probe_selection='largest positive mouth SSE excess commit block after cold block in selected saved case',
        analysis_seconds=30,render_seconds=180,host_rss_bytes=2<<30,raw_export_bytes=32<<20,reserve_bytes=1<<20,
        model_calls=0,cuda_calls=0,optimizer_updates=0,training_authorized=False,default_execution_changed=False,sealed_outputs_read=False,
        formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO',independent_review=False,
        preview=dict(frames=180,fps=15,variants=['GT','RK4/50','RK4/25'],root_and_unmodeled_channels='same fixed original first aligned BVH frame',
            expression='unclipped original coefficients, selected channels; no facial mesh',motion='original BVH hierarchy and offsets, actual modeled rotations; projection only',
            audio_start_seconds=100/15,audio_duration_seconds=12,source_alignment=source,OS_hard_timeout=False))
    print(json.dumps(dict(status='PREPARED_CPU_DRIFT_AND_PREVIEW',protocol_binding=save('protocol_v1.json',protocol),protected_files=len(rows))))
def analyze():
    started=time.monotonic()
    import numpy as np
    from scipy.spatial.transform import Rotation
    p=json.loads((OUT/'protocol_v1.json').read_bytes())
    for row in p['inputs']+p['sources']:verify(row)
    def budget():require(time.monotonic()-started<30 and rss()<p['host_rss_bytes'],'Original CPU observed deadline and RSS')
    bankrow=next(r for r in p['inputs'] if r['binding']['path'].endswith('/bank/inputs.npz'))
    with np.load(ROOT/bankrow['binding']['path'],allow_pickle=False) as z:
        bank={k:z[k].astype(np.float64) for k in ('aa_mean','aa_std','face_mean','face_std','raw_gt_axis_angle','raw_gt_face')}
    joints=literals('datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_JOINTS');facial=literals('utils/deployment_contract.py','FACIAL_CHANNELS')
    arm=[i for i,n in enumerate(joints) if n in {s+b for s in ('R','L') for b in ('Shoulder','Arm','Arm1','Hand')}]
    mouth=[i for i,n in enumerate(facial) if n.startswith(('mouth','jaw'))];require(len(arm)==8 and len(mouth)==27,'Canonical region order')
    def angles(a,b):return (Rotation.from_rotvec(a.reshape(-1,3)).inv()*Rotation.from_rotvec(b.reshape(-1,3))).magnitude().reshape(a.shape[:-1])*180/math.pi
    def physical(x):return ((x[...,:141]*bank['aa_std']+bank['aa_mean']).reshape(*x.shape[:-1],47,3),x[...,141:]*bank['face_std']+bank['face_mean'])
    blocks=[];channels=[];joint_rows=[];frames=[];histories=[];cases=[]
    for seed in p['retained_seeds']:
        windows={s:np.load(ROOT/OLD/f'generated_{s}_{seed}.npy',allow_pickle=False).astype(np.float64) for s in (50,25)}
        committed={s:np.load(ROOT/OLD/f'committed_{s}_{seed}.npy',allow_pickle=False).astype(np.float64) for s in (50,25)}
        for ci,clip in enumerate(p['retained_clips']):
            budget();pose={};face={};pe={};fe={}
            for steps in (50,25):
                pose[steps],face[steps]=physical(committed[steps][ci]);pe[steps]=angles(bank['raw_gt_axis_angle'][ci,:180].reshape(180,47,3),pose[steps])**2
                fe[steps]=(face[steps]-bank['raw_gt_face'][ci,:180])**2
            arm_sse={s:pe[s][:,arm].sum(axis=1) for s in (50,25)};mouth_sse={s:fe[s][:,mouth].sum(axis=1) for s in (50,25)}
            pose_gap=angles(pose[50],pose[25]);face_gap=face[25]-face[50]
            case=dict(clip=clip,seed=seed,arm_rmse50=float(np.sqrt(arm_sse[50].sum()/(180*8))),arm_rmse25=float(np.sqrt(arm_sse[25].sum()/(180*8))),mouth_rmse50=float(np.sqrt(mouth_sse[50].sum()/(180*27))),mouth_rmse25=float(np.sqrt(mouth_sse[25].sum()/(180*27))))
            case['mouth_SSE_excess']=float(mouth_sse[25].sum()-mouth_sse[50].sum());cases.append(case)
            for wi,(lo,hi) in enumerate(p['commit_blocks']):
                b=dict(clip=clip,seed=seed,window_index=wi,frame_start=lo,frame_end_exclusive=hi,start_seconds=lo/15,end_seconds=hi/15,arm_slots=(hi-lo)*8,mouth_slots=(hi-lo)*27)
                for name,values,slots in (('arm',arm_sse,b['arm_slots']),('mouth',mouth_sse,b['mouth_slots'])):
                    for s in (50,25):b[name+'_SSE'+str(s)]=float(values[s][lo:hi].sum());b[name+'_RMSE'+str(s)]=float(np.sqrt(values[s][lo:hi].sum()/slots))
                    b[name+'_SSE_excess']=b[name+'_SSE25']-b[name+'_SSE50']
                b['pose_25_50_arm_discrepancy_deg']=float(np.sqrt(np.mean(pose_gap[lo:hi,arm]**2)))
                b['face_25_50_mouth_discrepancy_rmse']=float(np.sqrt(np.mean(face_gap[lo:hi,mouth]**2)));blocks.append(b)
                w50p,w50f=physical(windows[50][ci,wi]);w25p,w25f=physical(windows[25][ci,wi])
                histories.append(dict(clip=clip,seed=seed,window_index=wi,prefix_frames=0 if wi==0 else 20,
                    prefix_arm_discrepancy_deg=None if wi==0 else float(np.sqrt(np.mean(angles(w50p[:20],w25p[:20])[:,arm]**2))),
                    prefix_mouth_discrepancy_rmse=None if wi==0 else float(np.sqrt(np.mean((w25f[:20,mouth]-w50f[:20,mouth])**2)))))
            for ch,name in enumerate(facial):channels.append(dict(clip=clip,seed=seed,channel=name,is_mouth_jaw=ch in mouth,SSE50=float(fe[50][:,ch].sum()),SSE25=float(fe[25][:,ch].sum()),SSE_excess=float(fe[25][:,ch].sum()-fe[50][:,ch].sum())))
            for ji,name in enumerate(joints):joint_rows.append(dict(clip=clip,seed=seed,joint=name,is_arm=ji in arm,SSE50_deg2=float(pe[50][:,ji].sum()),SSE25_deg2=float(pe[25][:,ji].sum()),SSE_excess_deg2=float(pe[25][:,ji].sum()-pe[50][:,ji].sum())))
            for frame in range(180):frames.append(dict(clip=clip,seed=seed,frame=frame,time_seconds=frame/15,arm_SSE_excess=float(arm_sse[25][frame]-arm_sse[50][frame]),mouth_SSE_excess=float(mouth_sse[25][frame]-mouth_sse[50][frame]),mouth_RMSE50=float(np.sqrt(mouth_sse[50][frame]/27)),mouth_RMSE25=float(np.sqrt(mouth_sse[25][frame]/27)),mouth_25_50_discrepancy=float(np.sqrt(np.mean(face_gap[frame,mouth]**2)))))
    selected=lambda rows:[r for r in rows if r['clip']==p['selected_clip'] and r['seed']==p['selected_seed']]
    sb=selected(blocks);sc=selected(channels);sj=selected(joint_rows);sf=selected(frames)
    top_blocks=sorted(sb,key=lambda r:r['mouth_SSE_excess'],reverse=True)
    top_channels=sorted([r for r in sc if r['is_mouth_jaw']],key=lambda r:r['SSE_excess'],reverse=True)
    peak=max((r for r in sb if r['window_index']>0),key=lambda r:r['mouth_SSE_excess'])
    peak_frame=max(sf,key=lambda r:r['mouth_SSE_excess'])['frame']
    # Exact decomposition includes negative blocks/channels and unequal block sizes.
    for case in cases:
        rows=[r for r in blocks if r['clip']==case['clip'] and r['seed']==case['seed']]
        require(abs(sum(r['mouth_SSE_excess'] for r in rows)-case['mouth_SSE_excess'])<1e-10,'Commit-block SSE decomposition')
    budget()
    report=dict(status='COMPLETE_SAVED_OUTPUT_DRIFT_LOCALIZATION',case_rows=cases,commit_block_rows=blocks,channel_rows=channels,joint_rows=joint_rows,per_frame_rows=frames,history_rows=histories,
        selected_case=dict(clip=p['selected_clip'],seed=p['selected_seed'],top_blocks=top_blocks,top_mouth_channels=top_channels,top_arm_joints=sorted([r for r in sj if r['is_arm']],key=lambda r:r['SSE_excess_deg2'],reverse=True),peak_excess_frame=peak_frame),
        exact_SSE_decomposition_verified=True,GT_reused_across_seeds=True,frame_slots_not_independent=True,
        interpretation='saved own-history trajectories differ; observation cannot separate local solver integration error from feedback of divergent generated history',
        elapsed_seconds=time.monotonic()-started,peak_rss_bytes=rss(),OS_hard_timeout=False,model_calls=0,cuda_calls=0,optimizer_updates=0,formal_margin='NOT_SET',independent_review=False,training_admission='NO_GO')
    save('drift_metrics_v1.json',report)
    plan=dict(status='PROPOSED_NOT_EXECUTABLE_CROSS_HISTORY_2X2',selected_from='saved exploratory peak commit block',clip=p['selected_clip'],seed_base=p['selected_seed'],window_index=peak['window_index'],seed=p['selected_seed']+peak['window_index'],
        batch_size=4,shape=[4,34,192],history_sources=['saved RK4/50 window prefix','saved RK4/25 window prefix'],solvers_steps=[50,25],cells=4,expected_field_calls=600,
        history_slice=[0,20],same_open_bank_window=True,same_random_stream=True,GT_prefix=False,optimizer_updates=0,
        diagonal_validation='50/50 and 25/25 must exactly replay the corresponding saved E251 full window before interpreting off-diagonal cells',
        authority_issued=False,execution_ready=False,scientific_acceptance_margin_set=False,training_admission='NO_GO')
    save('next_cross_history_design_v1.json',plan)
    print(json.dumps(dict(status=report['status'],selected_window=peak['window_index'],peak_frame=peak_frame,top_channels=[r['channel'] for r in top_channels[:6]],elapsed_seconds=report['elapsed_seconds'])))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--analyze']:analyze()
    else:print(json.dumps(dict(status='DESCRIBE_ONLY',model_calls=0,cuda_calls=0,training_authorized=False)))
