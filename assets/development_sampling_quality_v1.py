"""Pure NumPy E176 descriptive quality and an explicit finite-source screen.

No file reads, model calls, postprocessing, statistical noninferiority or automatic
promotion. Callers must establish runtime and input seals before supplying data.
"""
from __future__ import annotations

import copy
import math
import numpy as np

SCHEMA = 'development_sampling_quality_numpy_v1'
SEEDS = (144123, 244123)
STEPS = (50, 25)
STAGES = {'full': (0, 180), 'first30': (0, 30), 'later150': (30, 180)}
ARRAY_SHAPE = (2, 4, 16, 34, 192)
FIXED_CLIPS = (
    {'clip': '1_wayne_0_114_114', 'speaker': 0, 'start': 1191, 'count': 81},
    {'clip': '2_scott_0_104_104', 'speaker': 1, 'start': 9304, 'count': 87},
    {'clip': '3_solomon_0_81_81', 'speaker': 2, 'start': 27221, 'count': 99},
    {'clip': '4_lawrence_0_87_87', 'speaker': 3, 'start': 38333, 'count': 135},
)
POSE_GROUPS = {'all': list(range(47)), 'arm': [3,4,5,6,25,26,27,28],
               'finger': list(range(7,25))+list(range(29,47)),
               'left_finger': list(range(29,47)), 'right_finger': list(range(7,25))}
FACE_NAMES = ('browDownLeft','browDownRight','browInnerUp','browOuterUpLeft','browOuterUpRight',
 'cheekPuff','cheekSquintLeft','cheekSquintRight','eyeBlinkLeft','eyeBlinkRight','eyeLookDownLeft',
 'eyeLookDownRight','eyeLookInLeft','eyeLookInRight','eyeLookOutLeft','eyeLookOutRight','eyeLookUpLeft',
 'eyeLookUpRight','eyeSquintLeft','eyeSquintRight','eyeWideLeft','eyeWideRight','jawForward','jawLeft',
 'jawOpen','jawRight','mouthClose','mouthDimpleLeft','mouthDimpleRight','mouthFrownLeft','mouthFrownRight',
 'mouthFunnel','mouthLeft','mouthLowerDownLeft','mouthLowerDownRight','mouthPressLeft','mouthPressRight',
 'mouthPucker','mouthRight','mouthRollLower','mouthRollUpper','mouthShrugLower','mouthShrugUpper',
 'mouthSmileLeft','mouthSmileRight','mouthStretchLeft','mouthStretchRight','mouthUpperUpLeft',
 'mouthUpperUpRight','noseSneerLeft','noseSneerRight')
_MOUTH = [i for i,name in enumerate(FACE_NAMES) if name.startswith(('mouth','jaw'))]
FACE_GROUPS = {'all': list(range(51)), 'upper_face': [i for i in range(51) if i not in _MOUTH],
               'mouth_jaw': _MOUTH, 'jawOpen': [24], 'brow': list(range(5))}
DYNAMIC_METRICS = ('speed','jerk','amplitude','seam_jerk','interior_jerk')
STAGE_SUPPORT = {
 'full': {'frames':180,'edges':179,'jerk_stencils':177,'seam_stencils':45,'interior_stencils':132},
 'first30': {'frames':30,'edges':29,'jerk_stencils':27,'seam_stencils':0,'interior_stencils':27},
 'later150': {'frames':150,'edges':149,'jerk_stencils':147,'seam_stencils':42,'interior_stencils':105}}
POLICY = {
 'formal_margin': 'NOT_SET', 'engineering_policy': 'STRICT_ZERO_OBSERVED_COMPONENT_DEGRADATION',
 'baseline_steps': 50, 'candidate_steps': 25, 'numerical_quality_margin': 0.0,
 'engineering_screen_requires_explicit_call': True, 'engineering_pass_automatically_promotes': False,
 'pose_guard_metrics': {'pck_strict':'NONDECREASING','pose_rms_deg':'NONINCREASING',
                       'pose_angle_p95_deg':'NONINCREASING','pose_angle_max_deg':'NONINCREASING'},
 'face_guard_metrics': {'rmse':'NONINCREASING'},
 'dynamic_guard_metrics': {'matched_error_rms':'NONINCREASING','absolute_rms_deviation_from_gt':'NONINCREASING'},
 'dynamic_guard_items': list(DYNAMIC_METRICS), 'raw_jerk_direction': 'NONE',
 'raw_speed_or_amplitude_direction': 'NONE',
 'activity_deviation': 'abs(prediction_rms - gt_rms); both too much and too little activity can worsen',
 'two_seed_guard': 'distance25 >= distance50 for each source/stage/group; descriptive contraction guard, not higher-is-better quality',
 'supported_guard_null': 'ERROR', 'zero_support': 'NOT_APPLICABLE',
 'zero_gt_or_baseline_ratio': 'null if abs(denominator)<=1e-12; absolute values remain scored',
 'ratio_epsilon_is_quality_margin': False, 'pck_threshold_rad': 0.5,
 'pck_threshold_is_noninferiority_margin': False, 'pck_comparison': 'strict_less_than',
 'population_inference': False, 'statistical_noninferiority': False, 'perceptual_tolerance': False,
 'naturalness_claim': False, 'generalization_claim': False, 'formal_main_table_admitted': False,
 'training_authorized': False, 'default_changed': False,
 'interpretation': 'Fixed four training/development sources and two nested seeds; a strict0 pass means only no observed component degradation under this specified screen.'}


class QualityError(ValueError):
    pass


def require(value, message):
    if not value:
        raise QualityError(message)


def finite_array(value, shape, dtype, label):
    require(isinstance(value,np.ndarray) and value.shape==shape and value.dtype==np.dtype(dtype) and
            bool(np.isfinite(value).all()), 'exact finite array '+label)
    return value


def safe_ratio(numerator, denominator):
    if numerator is None or denominator is None or abs(denominator)<=1e-12:
        return None
    result=float(numerator/denominator)
    require(math.isfinite(result),'nonfinite ratio')
    return result


def _rms(value, *, vector=False):
    require(value.size>0 and bool(np.isfinite(value).all()),'nonempty finite RMS values')
    squares=np.square(value)
    result=float(np.sqrt(squares.sum(axis=-1).mean() if vector else squares.mean()))
    require(math.isfinite(result),'nonfinite RMS result')
    return result


def _quaternion(rotvec):
    value=np.asarray(rotvec,dtype=np.float64)
    require(value.shape[-1]==3 and bool(np.isfinite(value).all()),'finite rotvec triples')
    theta=np.linalg.norm(value,axis=-1)
    require(bool(np.isfinite(theta).all()),'finite rotvec magnitude')
    result=np.concatenate((np.cos(theta/2)[...,None],value*(.5*np.sinc(theta/(2*np.pi)))[...,None]),axis=-1)
    return result/np.linalg.norm(result,axis=-1)[...,None]


def local_relative(reference, prediction):
    """Principal log(R_reference^-1 R_prediction), same local convention as E169."""
    a,b=np.broadcast_arrays(np.asarray(reference,dtype=np.float64),np.asarray(prediction,dtype=np.float64))
    qa,qb=_quaternion(a),_quaternion(b)
    scalar=np.sum(qa*qb,axis=-1)
    vector=qa[...,:1]*qb[...,1:]-qb[...,:1]*qa[...,1:]-np.cross(qa[...,1:],qb[...,1:])
    norm=np.sqrt(scalar*scalar+np.square(vector).sum(axis=-1))
    scalar=scalar/norm;vector=vector/norm[...,None]
    flip=scalar<0
    # Exact pi tie follows the canonical quaternion first-nonzero convention.
    tie=scalar==0
    for axis in range(3):
        flip=flip | (tie & (vector[...,axis]<0))
        tie=tie & (vector[...,axis]==0)
    scalar=np.where(flip,-scalar,scalar);vector=np.where(flip[...,None],-vector,vector)
    vn=np.linalg.norm(vector,axis=-1)
    angle=2*np.arctan2(vn,scalar)
    scale=np.divide(angle,vn,out=np.full_like(vn,2.),where=vn>0)
    result=vector*scale[...,None]
    require(bool(np.isfinite(result).all()),'finite principal SO3 result')
    return result


def rotation_angles(reference, prediction):
    return np.linalg.norm(local_relative(reference,prediction),axis=-1)


def validate_inputs(arrays, bank, clips):
    require(isinstance(arrays,dict) and set(arrays)=={'step_50','step_25'},'two complete solver conditions')
    for name,value in arrays.items():
        finite_array(value,ARRAY_SHAPE,'float32',name)
        require(value[:,:,1:,:20].tobytes(order='C')==value[:,:,:-1,10:30].tobytes(order='C'),
                'own immediately previous predicted history, bitwise '+name)
    require(isinstance(bank,dict),'bank dictionary')
    for key,width in (('aa_mean',141),('aa_std',141),('face_mean',51),('face_std',51)):
        finite_array(bank.get(key),(width,),'float32',key)
    finite_array(bank.get('raw_gt_axis_angle'),(4,184,141),'float64','raw_gt_axis_angle')
    finite_array(bank.get('raw_gt_face'),(4,184,51),'float64','raw_gt_face')
    require(bool((bank['aa_std']>=np.float32(.01)).all()) and bool((bank['face_std']>0).all()),'frozen effective decode scales')
    require(isinstance(clips,(list,tuple)) and len(clips)==4,'four fixed clip metadata rows')
    for row,expected in zip(clips,FIXED_CLIPS):
        require(isinstance(row,dict) and all(row.get(k)==v and (type(row[k]) is int if type(v) is int else isinstance(row[k],str))
                                           for k,v in expected.items()),'fixed clip/cache identity')
        require(row.get('window_indices')==list(range(expected['start']+10,expected['start']+26)) and
                all(type(i) is int for i in row['window_indices']) and row.get('source_start_frame15')==100 and
                type(row.get('source_start_frame15')) is int and row.get('common_frames')==180 and
                type(row.get('common_frames')) is int and type(row.get('target_frames')) is int and
                row['target_frames']//15*15>=284,'aligned184/committed180 source support')


def join_windows(value):
    return np.concatenate((value[:,:,0,:30],value[:,:,1:,20:30].reshape(2,4,150,192)),axis=2)


def decode(value, bank):
    joined=join_windows(value).astype(np.float64)
    aa=joined[...,:141]*bank['aa_std'].astype(np.float64)+bank['aa_mean'].astype(np.float64)
    face=joined[...,141:]*bank['face_std'].astype(np.float64)+bank['face_mean'].astype(np.float64)
    require(bool(np.isfinite(aa).all()) and bool(np.isfinite(face).all()),'finite decoded physical outputs')
    return aa.reshape(2,4,180,47,3),face


def sequence_samples(aa, face, gta, gtf, start, end):
    p,g=aa[start:end],gta[start:end];pf,gf=face[start:end],gtf[start:end]
    pv,gv=(np.rad2deg(local_relative(x[:-1],x[1:]))*15 for x in (p,g))
    pj,gj=(np.diff(x,n=2,axis=0)*15**2 for x in (pv,gv))
    starts=np.arange(start,end-3)
    seam=np.zeros(len(starts),dtype=bool)
    for boundary in range(30,180,10):seam |= (starts<boundary)&(boundary<=starts+3)
    anchors=np.arange(end-start)//30*30
    pa,ga=(np.rad2deg(local_relative(x[anchors],x)) for x in (p,g))
    return {'angles':rotation_angles(g,p),'pred_steps':rotation_angles(p[:-1],p[1:]),
            'gt_steps':rotation_angles(g[:-1],g[1:]),'face':pf,'gt_face':gf,
            'p_speed':pv,'g_speed':gv,'p_jerk':pj,'g_jerk':gj,'p_amplitude':pa,'g_amplitude':ga,
            'p_face_speed':np.diff(pf,axis=0)*15,'g_face_speed':np.diff(gf,axis=0)*15,
            'p_face_jerk':np.diff(pf,n=3,axis=0)*15**3,'g_face_jerk':np.diff(gf,n=3,axis=0)*15**3,
            'p_face_amplitude':pf-pf[anchors],'g_face_amplitude':gf-gf[anchors],'seam':seam}


def energy_row(prediction, gt, *, vector=False):
    count=int(np.prod(prediction.shape[:-1]) if vector else prediction.size)
    if count==0:
        return {'sample_count':0,'prediction_rms':None,'gt_rms':None,'matched_error_rms':None,
                'ratio_to_gt':None,'absolute_rms_deviation_from_gt':None,'support_status':'NO_STENCILS'}
    p,g=_rms(prediction,vector=vector),_rms(gt,vector=vector)
    return {'sample_count':count,'prediction_rms':p,'gt_rms':g,
            'matched_error_rms':_rms(prediction-gt,vector=vector),'ratio_to_gt':safe_ratio(p,g),
            'absolute_rms_deviation_from_gt':abs(p-g),'support_status':'SUPPORTED'}


def _coefficient_stats(prediction, gt, names):
    error=prediction-gt
    def bounds(low,high):
        below=int(np.count_nonzero(prediction<low));above=int(np.count_nonzero(prediction>high))
        return {'lower':low,'upper':high,'boundary_included':True,'below_count':below,'above_count':above,
                'outside_count':below+above,'coefficient_count':int(prediction.size),
                'outside_fraction':(below+above)/prediction.size,'is_acceptance_gate':False}
    channels=[]
    for ci,name in enumerate(names):
        e=error[:,ci];raw=prediction[:,ci]
        channels.append({'name':name,'frame_count':len(prediction),'rmse':_rms(e),'mean_bias':float(e.mean()),
                         'raw_min':float(raw.min()),'raw_max':float(raw.max()),
                         'strict_outside_count':int(np.count_nonzero((raw<0)|(raw>1))),
                         'diagnostic_outside_count':int(np.count_nonzero((raw<-.01)|(raw>1.01)))})
    return {'channel_count':prediction.shape[1],'frame_slots':prediction.shape[0],'coefficient_count':int(prediction.size),
            'rmse':_rms(error),'mean_bias':float(error.mean()),'channel_mean_bias_rms':_rms(error.mean(axis=0)),
            'raw_min':float(prediction.min()),'raw_max':float(prediction.max()),'gt_raw_min':float(gt.min()),
            'gt_raw_max':float(gt.max()),'strict_0_1':bounds(0,1),'existing_diagnostic_tolerance':.01,
            'diagnostic_tolerance_range':bounds(-.01,1.01),
            'max_strict_overshoot':float(max(0.,-prediction.min(),prediction.max()-1)), 'per_channel':channels}


def summarize_samples(samples, *, check=lambda:None):
    # Only values differentiated inside a single source/seed/stage are pooled.
    values={key:np.concatenate([row[key] for row in samples],axis=0) for key in samples[0]}
    statistics={'sequence_slots':len(samples),'frame_slots':len(values['angles']),
                'adjacent_frame_pairs':len(values['pred_steps']),'pose':{},'face':{}}
    dynamics={'pose':{},'face':{},'cross_chain_stencils':0}
    for name,ids in POSE_GROUPS.items():
        check();angles=values['angles'][:,ids].reshape(-1);matched=int(np.count_nonzero(angles<.5))
        row={'joint_count':len(ids),'frame_slots':statistics['frame_slots'],'angle_sample_count':int(angles.size),
             'pck_strict':matched/angles.size,'pck_matched_count':matched,'pck_unmatched_count':int(angles.size)-matched,
             'pck_threshold_rad':.5,'pck_comparison':'strict_less_than','pose_rms_deg':float(np.rad2deg(_rms(angles))),
             'pose_angle_p95_deg':float(np.rad2deg(np.percentile(angles,95,method='linear'))),
             'pose_angle_max_deg':float(np.rad2deg(angles.max())),
             'adjacent_frame_pairs':statistics['adjacent_frame_pairs'],
             'step_angle_sample_count':statistics['adjacent_frame_pairs']*len(ids),'cross_sequence_pairs':0,
             'physical_angle_step_unit':'degrees_per_adjacent_frame'}
        for prefix,key in (('','pred_steps'),('gt_','gt_steps')):
            steps=values[key][:,ids].reshape(-1)
            row[prefix+'physical_angle_step_p95_deg']=float(np.rad2deg(np.percentile(steps,95,method='linear')))
            row[prefix+'physical_angle_step_max_deg']=float(np.rad2deg(steps.max()))
        statistics['pose'][name]=row
    for name,ids in FACE_GROUPS.items():
        check();statistics['face'][name]=_coefficient_stats(values['face'][:,ids],values['gt_face'][:,ids],[FACE_NAMES[i] for i in ids])
    for kind,groups,prefix in (('pose',POSE_GROUPS,''),('face',FACE_GROUPS,'face_')):
        for name,ids in groups.items():
            check();row={}
            for metric in ('speed','jerk','amplitude'):
                row[metric]=energy_row(values['p_'+prefix+metric][:,ids],values['g_'+prefix+metric][:,ids],
                                      vector=kind=='pose' and metric=='amplitude')
            for metric,mask in (('seam_jerk',values['seam']),('interior_jerk',~values['seam'])):
                row[metric]=energy_row(values['p_'+prefix+'jerk'][mask][:,ids],values['g_'+prefix+'jerk'][mask][:,ids])
            dynamics[kind][name]=row
    return statistics,dynamics


def _scopes():
    rows=[('clip_seed',[(si,ci)],{'clip':FIXED_CLIPS[ci]['clip'],'speaker':ci,'seed':SEEDS[si]})
          for si in range(2) for ci in range(4)]
    rows += [('clip_pooled_seeds',[(si,ci) for si in range(2)],{'clip':FIXED_CLIPS[ci]['clip'],'speaker':ci}) for ci in range(4)]
    rows += [('seed_pooled_clips',[(si,ci) for ci in range(4)],{'seed':SEEDS[si]}) for si in range(2)]
    rows += [('pooled',[(si,ci) for si in range(2) for ci in range(4)],{})]
    return rows


def _response(aa, face, start, end):
    angles=rotation_angles(aa[0,start:end],aa[1,start:end])
    delta=face[0,start:end]-face[1,start:end]
    return {'pose_distance_rms_deg':{group:float(np.rad2deg(_rms(angles[:,ids]))) for group,ids in POSE_GROUPS.items()},
            'face_distance_rmse':{group:_rms(delta[:,ids]) for group,ids in FACE_GROUPS.items()},
            'pose_sample_counts':{group:(end-start)*len(ids) for group,ids in POSE_GROUPS.items()},
            'face_sample_counts':{group:(end-start)*len(ids) for group,ids in FACE_GROUPS.items()},
            'pair_count':1,'descriptive_only':True,'population_diversity_claim':False}


def _paired(a,b):
    return {'step25':a,'step50':b,'difference':None if a is None or b is None else a-b,
            'ratio_25_over_50':safe_ratio(a,b)}


def _pair_panels(candidate, baseline):
    metrics={}
    for group in POSE_GROUPS:
        for metric in ('pck_strict','pose_rms_deg','pose_angle_p95_deg','pose_angle_max_deg',
                       'physical_angle_step_p95_deg','physical_angle_step_max_deg'):
            metrics['pose/'+group+'/'+metric]=_paired(candidate['statistics']['pose'][group][metric],baseline['statistics']['pose'][group][metric])
    for group in FACE_GROUPS:
        metrics['face/'+group+'/rmse']=_paired(candidate['statistics']['face'][group]['rmse'],baseline['statistics']['face'][group]['rmse'])
    for kind,groups in (('pose',POSE_GROUPS),('face',FACE_GROUPS)):
        for group in groups:
            for metric in DYNAMIC_METRICS:
                for stat in ('prediction_rms','matched_error_rms','ratio_to_gt','absolute_rms_deviation_from_gt'):
                    metrics['dynamics/'+kind+'/'+group+'/'+metric+'/'+stat]=_paired(candidate['dynamics'][kind][group][metric][stat],
                                                                                 baseline['dynamics'][kind][group][metric][stat])
    return {'stage':candidate['stage'],'scope':candidate['scope'],'frame_range':candidate['frame_range'],
            **{k:candidate[k] for k in ('clip','speaker','seed') if k in candidate},'metrics':metrics,
            'noninferiority_or_acceptance_gate':False}


def evaluate_quality(arrays, bank, clips, *, check=lambda:None):
    validate_inputs(arrays,bank,clips);check()
    gta=bank['raw_gt_axis_angle'][:,:180].reshape(4,180,47,3);gtf=bank['raw_gt_face'][:,:180]
    panels=[];responses=[]
    for steps in STEPS:
        aa,face=decode(arrays['step_'+str(steps)],bank)
        for stage,(start,end) in STAGES.items():
            check();cases={(si,ci):sequence_samples(aa[si,ci],face[si,ci],gta[ci],gtf[ci],start,end)
                           for si in range(2) for ci in range(4)}
            for scope,keys,identity in _scopes():
                stats,dynamics=summarize_samples([cases[key] for key in keys],check=check)
                panels.append({'steps':steps,'stage':stage,'frame_range':[start,end],
                               'source_frame15_range':[100+start,100+end],'scope':scope,**identity,
                               'clip_seed_chain_count':len(keys),'unique_gt_frames':len({ci for _,ci in keys})*(end-start),
                               'gt_reuse_per_source_frame':len(keys)//len({ci for _,ci in keys}),
                               'statistics':stats,'dynamics':dynamics})
            for ci,row in enumerate(FIXED_CLIPS):
                responses.append({'steps':steps,'stage':stage,'scope':'clip','clip':row['clip'],'speaker':ci,
                                  'frame_range':[start,end],**_response(aa[:,ci],face[:,ci],start,end)})
    controls=[]
    for stage,(start,end) in STAGES.items():
        for ci,row in enumerate(FIXED_CLIPS):
            stats,dyn=summarize_samples([sequence_samples(gta[ci],gtf[ci],gta[ci],gtf[ci],start,end)],check=check)
            require(all(x['pose_rms_deg']==0 and x['pck_strict']==1 for x in stats['pose'].values()) and
                    all(x['rmse']==0 for x in stats['face'].values()),'GT identity controls')
            controls.append({'stage':stage,'clip':row['clip'],'speaker':ci,'frame_range':[start,end],
                             'identity_control_passed':True,'statistics':stats,'dynamics':dyn})
    indexed={(r['steps'],r['stage'],r['scope'],r.get('clip'),r.get('seed')):r for r in panels}
    pairs=[_pair_panels(row,indexed[(50,row['stage'],row['scope'],row.get('clip'),row.get('seed'))]) for row in panels if row['steps']==25]
    response_index={(r['steps'],r['stage'],r['clip']):r for r in responses}
    response_pairs=[]
    for r in responses:
        if r['steps']!=25:continue
        b=response_index[(50,r['stage'],r['clip'])]
        response_pairs.append({'clip':r['clip'],'speaker':r['speaker'],'stage':r['stage'],'frame_range':r['frame_range'],
            'pose':{g:_paired(r['pose_distance_rms_deg'][g],b['pose_distance_rms_deg'][g]) for g in POSE_GROUPS},
            'face':{g:_paired(r['face_distance_rmse'][g],b['face_distance_rmse'][g]) for g in FACE_GROUPS},
            'population_diversity_claim':False})
    check()
    return {'schema':SCHEMA,'status':'COMPLETE_CPU_DESCRIPTIVE_QUALITY_ONLY','decision_protocol':copy.deepcopy(POLICY),
      'quality':{'condition_panels':panels,'paired_changes':pairs,'gt_identity_controls':controls,
       'two_seed_responses':responses,'paired_two_seed_responses':response_pairs,
       'pose_groups':copy.deepcopy(POSE_GROUPS),'face_groups':copy.deepcopy(FACE_GROUPS),
       'stage_support':copy.deepcopy(STAGE_SUPPORT),'postprocessing':{'release_blend':0,'angular_speed_limit':0,'smoothing':0},
       'stage_boundary_note':'full includes29->30; later150 omits this edge and all stencils reaching previous frames',
       'support':{'source_clips':4,'speakers':4,'seeds_per_source':2,'clip_seed_chains_per_condition':8,
                  'whole_generated_frame_slots_per_condition':1440,'whole_unique_gt_frames':720,
                  'window_count_per_chain':16,'committed_frames_per_chain':180,'gt_visible_frames_per_source':184,
                  'seeds_are_nested_within_source':True,'windows_are_independent_samples':False,
                  'cross_source_or_seed_or_stage_differences':0,'pooled_population_diversity_reported':False}},
      'definitions':{'pose_error':'principal SO3 angle RMS; denominator frames*joints, not 3 components',
       'pose_speed':'principal local rotation increment components*15; component RMS deg/s',
       'pose_jerk':'second difference of local increment velocity*15^2; deg/s^3 component proxy, not covariant jerk',
       'pose_amplitude':'geodesic displacement norm RMS from each fixed30-frame block first frame',
       'face_dynamics':'raw coefficients; first/third temporal difference*15/15^3 and fixed30 block displacement',
       'seams':'t..t+3, t<b<=t+3 for b=30,40,...170, computed within the selected stage',
       'pooling':'raw within-chain samples or squared energies; raw p95 values pooled from actual sample arrays',
       'gt_reuse':'GT matched to each nested seed; unique source frame count reported separately',
       'diversity':'one descriptive two-seed distance per source/stage/condition; no population diversity estimate'},
      'strict0_screen_evaluated':False,'scientific_admission':False,'formal_main_table_admitted':False,
      'training_authorized':False,'default_changed':False,'model_calls':0,'cuda_calls':0,'optimizer_updates':0,
      'file_access':False,'pure_numpy':True}


def _number(value,label):
    require(type(value) in (int,float) and math.isfinite(value) and value>=0, 'supported finite nonnegative scalar '+label)
    return value


def _validate_panel(row):
    stage=row['stage'];frames=STAGE_SUPPORT[stage]['frames'];chains=row['clip_seed_chain_count']
    require(type(row['steps']) is int and row['steps'] in STEPS and
            ('seed' not in row or type(row['seed']) is int and row['seed'] in SEEDS),'exact panel condition/seed identity')
    expected_scope=next((keys,identity) for scope,keys,identity in _scopes() if scope==row['scope'] and
                        identity.get('clip')==row.get('clip') and identity.get('seed')==row.get('seed'))
    keys,identity=expected_scope
    require(chains==len(keys) and all(row.get(k)==v and (type(row[k]) is int if type(v) is int else isinstance(row[k],str))
                                   for k,v in identity.items()) and
            row['unique_gt_frames']==len({ci for _,ci in keys})*frames and
            row['source_frame15_range']==[100+STAGES[stage][0],100+STAGES[stage][1]],'canonical panel/source support')
    require(row['frame_range']==list(STAGES[stage]) and type(chains) is int and chains>0,'panel stage/support')
    require(row['statistics']['sequence_slots']==chains and row['statistics']['frame_slots']==chains*frames and
            row['statistics']['adjacent_frame_pairs']==chains*(frames-1),'panel physical sample support')
    for group,ids in POSE_GROUPS.items():
        item=row['statistics']['pose'][group];n=chains*frames*len(ids)
        require(type(item['angle_sample_count']) is int and item['angle_sample_count']==n and
                type(item['pck_matched_count']) is int and 0<=item['pck_matched_count']<=n and
                item['pck_unmatched_count']==n-item['pck_matched_count'] and
                item['pck_strict']==item['pck_matched_count']/n and item['pck_threshold_rad']==.5 and
                item['pck_comparison']=='strict_less_than','exact angle/PCK denominator')
    for group,ids in FACE_GROUPS.items():
        require(row['statistics']['face'][group]['coefficient_count']==chains*frames*len(ids),'exact facial denominator')
    for kind,groups in (('pose',POSE_GROUPS),('face',FACE_GROUPS)):
        for group,ids in groups.items():
            for metric in DYNAMIC_METRICS:
                item=row['dynamics'][kind][group][metric]
                length=(frames if metric=='amplitude' else frames-1 if metric=='speed' else
                        STAGE_SUPPORT[stage]['seam_stencils'] if metric=='seam_jerk' else
                        STAGE_SUPPORT[stage]['interior_stencils'] if metric=='interior_jerk' else frames-3)
                count=chains*length*len(ids)*(3 if kind=='pose' and metric!='amplitude' else 1)
                require(type(item['sample_count']) is int and item['sample_count']==count,'exact dynamic denominator')
                for field in ('prediction_rms','gt_rms','matched_error_rms','absolute_rms_deviation_from_gt'):
                    if count==0:require(item[field] is None,'unsupported dynamic must be null')
                    else:_number(item[field],kind+'/'+group+'/'+metric+'/'+field)
                if count==0:require(item['ratio_to_gt'] is None,'unsupported ratio must be null')
                else:
                    require(item['absolute_rms_deviation_from_gt']==abs(item['prediction_rms']-item['gt_rms']) and
                            item['ratio_to_gt']==safe_ratio(item['prediction_rms'],item['gt_rms']),
                            'derived activity deviation/ratio consistency')


def strict0_screen(report):
    """Explicit componentwise engineering screen; it never changes report admission."""
    require(isinstance(report,dict) and report.get('schema')==SCHEMA and
            report.get('status')=='COMPLETE_CPU_DESCRIPTIVE_QUALITY_ONLY' and
            report.get('decision_protocol')==POLICY,'frozen descriptive report/policy')
    quality=report['quality']
    require([len(quality[k]) for k in ('condition_panels','paired_changes','gt_identity_controls',
                                     'two_seed_responses','paired_two_seed_responses')]==[90,45,12,24,12],
            'complete descriptive support')
    require(quality['pose_groups']==POSE_GROUPS and quality['face_groups']==FACE_GROUPS and
            quality['stage_support']==STAGE_SUPPORT and
            quality['postprocessing']=={'release_blend':0,'angular_speed_limit':0,'smoothing':0},'canonical groups/stages/no postprocess')
    index={}
    expected={(step,stage,scope,identity.get('clip'),identity.get('seed'))
              for step in STEPS for stage in STAGES for scope,_,identity in _scopes()}
    for row in quality['condition_panels']:
        key=(row['steps'],row['stage'],row['scope'],row.get('clip'),row.get('seed'))
        require(key in expected and key not in index,'missing/duplicate/foreign condition panel')
        _validate_panel(row);index[key]=row
    require(set(index)==expected,'complete panel cross-product')
    response_index={}
    for row in quality['two_seed_responses']:
        key=(row['steps'],row['stage'],row['clip'])
        require(key not in response_index and row['frame_range']==list(STAGES[row['stage']]) and row['pair_count']==1,
                'distinct source-only seed response')
        response_index[key]=row
    require(set(response_index)=={(s,stage,c['clip']) for s in STEPS for stage in STAGES for c in FIXED_CLIPS},
            'complete source-only diversity support')
    failed=[];not_applicable=[];cases=[];diversity=[];supported=0
    def guard(identity,metric,candidate,baseline,direction,sample_count):
        nonlocal supported
        result={**identity,'metric':metric,'step25':candidate,'step50':baseline,'direction':direction,'sample_count':sample_count}
        if sample_count==0:
            require(candidate is None and baseline is None,'null only for truly unsupported guard')
            result['status']='NOT_APPLICABLE_NO_STENCILS';not_applicable.append(result);return result
        _number(candidate,metric);_number(baseline,metric);supported+=1
        passed=candidate<=baseline if direction=='NONINCREASING' else candidate>=baseline
        result.update(status='PASS' if passed else 'FAIL',difference=candidate-baseline,numerical_margin=0.0)
        if not passed:failed.append(result)
        return result
    for stage in STAGES:
        for clip in FIXED_CLIPS:
            for seed in SEEDS:
                identity={'stage':stage,'clip':clip['clip'],'speaker':clip['speaker'],'seed':seed}
                a=index[(25,stage,'clip_seed',clip['clip'],seed)];b=index[(50,stage,'clip_seed',clip['clip'],seed)]
                checks=[]
                for group in POSE_GROUPS:
                    ar,br=a['statistics']['pose'][group],b['statistics']['pose'][group]
                    for metric,direction in POLICY['pose_guard_metrics'].items():
                        checks.append(guard(identity,'pose/'+group+'/'+metric,ar[metric],br[metric],direction,ar['angle_sample_count']))
                for group in FACE_GROUPS:
                    ar,br=a['statistics']['face'][group],b['statistics']['face'][group]
                    checks.append(guard(identity,'face/'+group+'/rmse',ar['rmse'],br['rmse'],'NONINCREASING',ar['coefficient_count']))
                for kind,groups in (('pose',POSE_GROUPS),('face',FACE_GROUPS)):
                    for group in groups:
                        for metric in DYNAMIC_METRICS:
                            ar,br=a['dynamics'][kind][group][metric],b['dynamics'][kind][group][metric]
                            require(ar['gt_rms']==br['gt_rms'],'25/50 GT energy contradiction')
                            for stat in POLICY['dynamic_guard_metrics']:
                                checks.append(guard(identity,'dynamics/'+kind+'/'+group+'/'+metric+'/'+stat,
                                                    ar[stat],br[stat],'NONINCREASING',ar['sample_count']))
                cases.append({**identity,'all_supported_checks_passed':all(r['status']!='FAIL' for r in checks),'checks':checks})
            identity={'stage':stage,'clip':clip['clip'],'speaker':clip['speaker']}
            a=response_index[(25,stage,clip['clip'])];b=response_index[(50,stage,clip['clip'])];checks=[]
            for kind,groups,field,count_key in (('pose',POSE_GROUPS,'pose_distance_rms_deg','pose_sample_counts'),
                                              ('face',FACE_GROUPS,'face_distance_rmse','face_sample_counts')):
                for group,ids in groups.items():
                    count=STAGE_SUPPORT[stage]['frames']*len(ids)
                    require(a[count_key][group]==b[count_key][group]==count,'source seed-distance denominator')
                    checks.append(guard(identity,'two_seed_response/'+kind+'/'+group,a[field][group],b[field][group],'NONDECREASING',count))
            diversity.append({**identity,'all_supported_checks_passed':all(r['status']=='PASS' for r in checks),'checks':checks})
    return {'schema':'development_sampling_strict0_screen_v1','status':'PASS_FINITE_SOURCE_ENGINEERING_SCREEN' if not failed else
            'FAIL_FINITE_SOURCE_ENGINEERING_SCREEN','engineering_only':True,'formal_margin':'NOT_SET',
            'all_supported_checks_passed':not failed,'supported_check_count':supported,'failed_check_count':len(failed),
            'not_applicable_check_count':len(not_applicable),'per_clip_seed_stage':cases,'per_source_diversity':diversity,
            'failed_checks':failed,'not_applicable_checks':not_applicable,'numerical_quality_margin':0.0,
            'raw_jerk_is_quality_direction':False,'statistical_noninferiority':False,'perceptual_tolerance':False,
            'scientific_admission':False,'formal_main_table_admitted':False,'generalization_claim':False,
            'naturalness_claim':False,'default_changed':False,'training_authorized':False,
            'input_report_mutated':False,'interpretation':POLICY['interpretation']}
