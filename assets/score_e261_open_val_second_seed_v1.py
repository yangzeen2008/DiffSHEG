"""CPU descriptive scoring of complete generated chains, using frozen region formulas."""
from pathlib import Path
import ast,hashlib,importlib.util,json,math,sys,time
ROOT=Path(__file__).absolute().parents[1];NS='logs/e261_open_val_second_seed_20261013';OUT=ROOT/NS
def require(ok,message):
    if not ok:raise ValueError(message)
def bind(path):
    raw=(ROOT/path).read_bytes();return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def score():
    start=time.monotonic()
    import numpy as np
    from scipy.spatial.transform import Rotation
    p=json.loads((OUT/'protocol_v1.json').read_bytes());actual=json.loads((OUT/'actual_outcome_v1.json').read_bytes())
    require(actual['status']=='PASS_STANDALONE_OWN_HISTORY_BRANCH_PAIR' and actual['actual_counts']==dict(joint=3200,audio=6416,expression=6416,gesture=4800) and actual['errors']==[],'Complete real generated chains and cleanup first')
    expected={row['binding']['path']:row['binding'] for row in p['sources']}
    for path in ('assets/score_e261_open_val_second_seed_v1.py','assets/analyze_official_pair_quality_regions.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py'):
        require(bind(path)==expected[path],'Frozen quality formulas and canonical names')
    path=ROOT/'assets/analyze_official_pair_quality_regions.py';spec=importlib.util.spec_from_file_location('e251_frozen_region_statistics',path)
    regions=importlib.util.module_from_spec(spec);spec.loader.exec_module(regions)
    def budget():
        require(time.monotonic()-start<30 and regions.peak_rss_bytes()<=2<<30,'Original observed CPU score budget')
    class Observe:
        def check(self):budget()
    names=regions.literal_names(ROOT/'datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_JOINTS')
    facial=regions.literal_names(ROOT/'utils/deployment_contract.py','FACIAL_CHANNELS')
    pose,face=regions.groups_from_names(names,facial)
    bank_row=next(row for row in p['materials'] if row['role']=='bank');require(bind(bank_row['binding']['path'])==bank_row['binding'],'Original scoring input bank raw SHA')
    with np.load(ROOT/bank_row['binding']['path'],allow_pickle=False) as z:
        bank={key:z[key].copy() for key in ('aa_mean','aa_std','face_mean','face_std','raw_gt_axis_angle','raw_gt_face')}
    require(bank['raw_gt_axis_angle'].shape==(4,184,141) and bank['raw_gt_face'].shape==(4,184,51),'Exact original physical GT coverage')
    generated={};bindings=[];cases=[];scopes={'complete180':(0,180),'cold30':(0,30),'continuation150':(30,180)}
    for result in actual['results']:
        budget();variant=result['variant'];wb=result['output_binding'];cb=result['committed_binding']
        require(bind(wb['path'])==wb and bind(cb['path'])==cb,'Actual generation raw bindings');bindings.extend((wb,cb))
        windows=np.load(ROOT/wb['path'],allow_pickle=False);committed=np.load(ROOT/cb['path'],allow_pickle=False)
        require(windows.shape==(4,16,34,192) and committed.shape==(4,180,192) and windows.dtype==committed.dtype==np.float32 and np.isfinite(committed).all(),'Original finite shapes')
        require(np.array_equal(np.concatenate([windows[:,0,:30]]+[windows[:,wi,20:30] for wi in range(1,16)],axis=1),committed),'Exact original commit assembly')
        for wi in range(1,16):require(np.array_equal(windows[:,wi,:20],windows[:,wi-1,10:30]),'Exact own variant history')
        generated[(variant,p['seed'])]=committed
        intervals=result['window_intervals'];require(len(intervals)==16,'All intervals')
        for wi,row in enumerate(intervals):
            require(row['window_index']==wi and row['seed']==p['seed']+wi and row['actual_counts']=={k:v//16 for k,v in p['cases'][variant]['expected_counts'].items()},'Original sequence, seed and actual branch counts')
            a,b=row['start_sample'],row['end_sample'];require(a['frequency_hz']==b['frequency_hz'] and b['tick']-a['tick']==row['sampling_ticks'],'Original raw QPC ticks')
        require(result['sampling_seconds']==sum(row['sampling_ticks'] for row in intervals)/intervals[0]['end_sample']['frequency_hz'],'Raw sampling sum')
    require([x['variant'] for x in actual['results']]==p['order'],'Frozen fresh reference-first order');reference=next(x for x in actual['results'] if x['variant']=='reference');candidate=next(x for x in actual['results'] if x['variant']=='candidate')
    require([x['input_rng_sha256'] for x in reference['window_intervals']]==[x['input_rng_sha256'] for x in candidate['window_intervals']],'Matched actual random streams')
    require(np.array_equal(generated[('reference',p['seed'])][...,141:],generated[('candidate',p['seed'])][...,141:]),'Complete own-history expression bitwise identity')
    def samples(variant,seed,clip,scope):
        lo,hi=scopes[scope];value=generated[(variant,seed)][clip].astype(np.float64)
        aa=(value[:,:141]*bank['aa_std'].astype(np.float64)+bank['aa_mean'].astype(np.float64)).reshape(180,47,3)
        coefficients=value[:,141:]*bank['face_std'].astype(np.float64)+bank['face_mean'].astype(np.float64)
        gta=bank['raw_gt_axis_angle'][clip].reshape(184,47,3);gtf=bank['raw_gt_face'][clip]
        pa,ga,pf,gf=aa[lo:hi],gta[lo:hi],coefficients[lo:hi],gtf[lo:hi]
        def motion(value):
            r=Rotation.from_rotvec(value.reshape(-1,3)).as_quat().reshape(len(value),47,4)
            current=Rotation.from_quat(r[:-1].reshape(-1,4));next_=Rotation.from_quat(r[1:].reshape(-1,4))
            increment=(current.inv()*next_).as_rotvec().reshape(len(value)-1,47,3)
            velocity=increment*15.;jerk=np.diff(velocity,n=2,axis=0)*15.**2
            origin=Rotation.from_rotvec(np.broadcast_to(value[0],value.shape).reshape(-1,3))
            amplitude=(origin.inv()*Rotation.from_rotvec(value.reshape(-1,3))).magnitude().reshape(len(value),47)
            return dict(step=np.linalg.norm(increment,axis=-1),speed_sq=np.sum(velocity**2,axis=-1),jerk_sq=np.sum(jerk**2,axis=-1),amplitude_sq=amplitude**2)
        m,gm=motion(pa),motion(ga)
        seam_indices=np.arange(29,170,10)-lo;seam_indices=seam_indices[(seam_indices>=0)&(seam_indices<len(pa)-1)]
        return dict(error=regions.rotation_angles(ga,pa),motion=m,gt_motion=gm,face=pf,gt_face=gf,
            face_amplitude_sq=(pf-np.mean(pf,axis=0))**2,gt_face_amplitude_sq=(gf-np.mean(gf,axis=0))**2,
            seam=m['step'][seam_indices],gt_seam=gm['step'][seam_indices])
    def summarize(seq):
        budget();row=dict(sequence_slots=len(seq),frame_slots=sum(len(s['face']) for s in seq),pose={},face={})
        for group,indices in pose.items():
            angles=np.concatenate([s['error'][:,indices] for s in seq]);r=regions.angular_statistics(angles)
            r['joint_count']=len(indices);r['cross_sequence_derivative_pairs']=0
            for tag,key in (('', 'motion'),('gt_', 'gt_motion')):
                variant=np.concatenate([s[key]['step'][:,indices].reshape(-1) for s in seq])
                r[tag+'step_p95_deg']=float(np.rad2deg(np.percentile(variant,95)));r[tag+'step_max_deg']=float(np.rad2deg(variant.max()))
                for name in ('speed','jerk','amplitude'):
                    values=np.concatenate([s[key][name+'_sq'][:,indices].reshape(-1) for s in seq]);r[tag+name+'_rms']=float(np.sqrt(np.mean(values)))
                seams=np.concatenate([s['seam' if not tag else 'gt_seam'][:,indices].reshape(-1) for s in seq])
                r[tag+'seam_step_max_deg']=None if len(seams)==0 else float(np.rad2deg(seams.max()))
            for name in ('speed','jerk','amplitude'):r[name+'_over_gt']=None if r['gt_'+name+'_rms']==0 else r[name+'_rms']/r['gt_'+name+'_rms']
            row['pose'][group]=r
        for group,indices in face.items():
            pf=np.concatenate([s['face'][:,indices] for s in seq]);gf=np.concatenate([s['gt_face'][:,indices] for s in seq])
            r=regions.coefficient_statistics(pf,gf,[facial[i] for i in indices])
            for tag,key in (('', 'face_amplitude_sq'),('gt_', 'gt_face_amplitude_sq')):
                r[tag+'amplitude_rms']=float(np.sqrt(np.mean(np.concatenate([s[key][:,indices] for s in seq]))))
            r['amplitude_over_gt']=None if r['gt_amplitude_rms']==0 else r['amplitude_rms']/r['gt_amplitude_rms'];row['face'][group]=r
        return row
    for variant in p['order']:
        for seed in [p['seed']]:
            for clip,name in enumerate(p['clips']):
                for scope in scopes:
                    cases.append(dict(variant=variant,seed=seed,clip=name,scope=scope,statistics=summarize([samples(variant,seed,clip,scope)])))
    aggregates=[]
    for variant in p['order']:
        for scope in scopes:
            aggregates.append(dict(variant=variant,scope=scope,statistics=summarize([samples(variant,seed,clip,scope) for seed in [p['seed']] for clip in range(4)])))
    budget();require(bind(bank_row['binding']['path'])==bank_row['binding'],'Scoring bank unchanged')
    result=dict(status='COMPLETE_DEVELOPMENT_DESCRIPTIVE_QUALITY_SCORE',case_rows=cases,aggregate_rows=aggregates,
        input_bindings=bindings,bank_binding=bank_row['binding'],generation_actual_binding=bind(NS+'/actual_outcome_v1.json'),protocol_binding=bind(NS+'/protocol_v1.json'),
        generation_sources_verified=True,commit_assembly_and_history_verified=True,per_window_rng_pairs_verified=True,complete_expression_bitwise_equal=True,
        metric_source_bindings=[expected[path] for path in ('assets/score_e261_open_val_second_seed_v1.py','assets/analyze_official_pair_quality_regions.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py')],
        support=dict(clips=4,seeds=1,sequence_slots_per_variant=4,physical_generated_frames_per_variant=720,unique_GT_frames=720,GT_reused_across_seeds=False,GT_reused_across_variants=True,overlapping_windows_independent=False),
        geometry_note='SO3 principal geodesic pose and step angles; jerk is a descriptive finite-difference proxy of local relative rotation increments, not a covariant derivative',
        units=dict(pose='degrees',raw_face='original coefficients',speed='rad/sec',jerk='rad/sec^3',amplitude='radians'),
        quality='EVALUATED_OPEN_DEVELOPMENT_ONLY',formal_margin='NOT_SET',formal_noninferiority=False,training_admission='NO_GO',full_gradient_scientific_completions='0/2',
        independent_review=False,optimizer_updates=0,model_calls=0,cuda_calls=0,elapsed_seconds=time.monotonic()-start,observed_peak_rss_bytes=regions.peak_rss_bytes(),CPU_limits=dict(wall_seconds=30,host_rss_bytes=2<<30,OS_hard_timeout=False))
    raw=(json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    require(len(raw)<=2<<20 and sum(path.stat().st_size for path in OUT.iterdir() if path.is_file())+len(raw)+(1<<20)<=8<<20,'Original metadata/export caps')
    with (OUT/'quality_metrics_v1.json').open('xb') as f:f.write(raw)
    print(json.dumps(dict(status=result['status'],case_rows=len(cases),aggregate_rows=len(aggregates),quality=result['quality'],elapsed_seconds=result['elapsed_seconds'])))
if __name__=='__main__':
    if sys.argv[1:]==['--score']:score()
    else:print(json.dumps(dict(status='DESCRIBE_ONLY',requires_complete_generation=True,model_calls=0,training_authorized=False)))
