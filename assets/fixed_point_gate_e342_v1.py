"""Original native173/42 quality gates plus all1440 physical min floors."""
import math

def evaluate(np,torch,bank,points,reference,requirements,floors,intervals,budget,require):
    from utils.rollout_objectives import compute_rollout_objectives,_groups,CANONICAL_SPINE_NECK_141_JOINTS
    from assets.experimental_rollout_pair_quality_v1 import profile,compare_case
    from assets.face_min_branch_e338_v1 import inspect
    from utils.deployment_contract import FACIAL_CHANNELS
    from scipy.spatial.transform import Rotation
    gt=bank['gt_normalized'][0,:60][None].astype(np.float64);truth=torch.from_numpy(gt);stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std']);metrics={}
    for label,value in points.items():
        budget();require(value.shape==(1,60,192) and value.dtype==np.float64 and np.isfinite(value).all(),'Exact native finite output coordinates')
        with torch.no_grad():metrics[label]=compute_rollout_objectives(torch.from_numpy(value),truth,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats)['metrics']
    require(set(points)=={'anchor_theta1','fixed_candidate','baseline_B1'} and metrics['baseline_B1']==reference['baseline_B1'],'Original reference metrics reproduced exactly with actual evaluator')
    candidate=metrics['fixed_candidate'];profiles={k:profile(v) for k,v in metrics.items()};caps={r['metric']:r for r in requirements['requirements']}
    require(len(caps)==len(profiles['fixed_candidate'])==173 and set(caps)==set(profiles['fixed_candidate']),'All original173 metrics, no selection')
    rows=[]
    for key,row in caps.items():
        require(row['scientific_tolerance']==0 and row['required_maximum']==min(row['original_B1_value'],row['original_CFM_value']),'Exact original dual-reference cap')
        require(profile(reference['baseline_B1'])[key]==row['original_B1_value'] and profile(reference['CFM_proposed_point'])[key]==row['original_CFM_value'],'Original immutable dual references')
        actual=profiles['fixed_candidate'][key];rows.append(dict(metric=key,value=actual,required_maximum=row['required_maximum'],excess=actual-row['required_maximum'],passed=bool(actual<=row['required_maximum'])))
    comparisons={name:compare_case(ref,candidate) for name,ref in [('vs_unmoved_B1',reference['baseline_B1']),('vs_original_CFM',reference['CFM_proposed_point']),('vs_original_joint',reference['joint_proposed_point'])]}
    gestures,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS);gesture_groups={k:v for k,v in gestures.items() if k!='all'};face_groups={k:v for k,v in faces.items() if k!='face'};amplitudes={};checks=[]
    for label,value in dict(anchor_theta1=points['anchor_theta1'],fixed_candidate=points['fixed_candidate'],GT=gt).items():
        budget();rot=Rotation.from_rotvec((value[...,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(-1,3)).as_matrix().reshape(1,60,47,3,3);face=value[...,141:]*bank['face_std']+bank['face_mean'];native=metrics['baseline_B1'] if label=='GT' else metrics[label];side='target' if label=='GT' else 'prediction'
        for start,stop in [(0,60)]+[(s,s+10) for s in range(0,60,10)]:
            rr=rot[:,start:stop];pairs=rr[:,:,None].swapaxes(-1,-2)@rr[:,None,:];w=Rotation.from_matrix(pairs.reshape(-1,3,3)).as_rotvec().reshape(1,stop-start,stop-start,47,3);squared=np.square(w).sum(-1);ff=face[:,start:stop];var=np.square(ff-ff.mean(axis=1,keepdims=True));scope=native['full_unit_amplitude'][side] if (start,stop)==(0,60) else native['amplitude'][side][start//10]
            for group,ids in {**gesture_groups,**face_groups}.items():
                kind='gesture_pairwise_rms_radians' if group in gesture_groups else 'face_temporal_std_coefficients';value=math.sqrt(float((squared if group in gesture_groups else var)[...,ids].mean()));expected=scope[kind][group];require(math.isclose(value,expected,abs_tol=1e-12,rel_tol=1e-9),'Independent actual SciPy/native amplitude calculator parity')
                key=f'{group}/{start}:{stop}';amplitudes.setdefault(label,{})[key]=value;checks.append(dict(point=label,region=key,value=value,native=expected,error=abs(value-expected)))
    region_rows=[]
    for key,value in amplitudes['fixed_candidate'].items():
        original=intervals['intervals'][key];energy=value*value;region_rows.append(dict(region=key,actual_amplitude=value,actual_energy=energy,required_lower_energy=original['lower_energy'],required_upper_energy=original['upper_energy'],passed=bool(original['lower_energy']<=energy<=original['upper_energy'])))
    require(len(region_rows)==42 and len(checks)==126,'All42 original region gates and126 independent calculator checks')
    branch,unused_q,cells=inspect(np,points['fixed_candidate'],bank,faces['other_face'],list(FACIAL_CHANNELS),floors['original_error_cap'])
    require(len(cells)==1440 and branch['required_minimum_lower']==floors['required_raw_floor'] and branch['required_minimum_upper']==floors['required_minimum_upper'],'Every physical cell and original floor/upper bound unchanged')
    require(branch['native_min_error_gate']==(branch['all_cells_meet_lower'] and branch['some_cell_meets_upper']),'Exact full min-error gate equals all1440 floors and existential upper')
    require(branch['absolute_error']==profiles['fixed_candidate']['face_range_absolute_error/other_face/min'],'Independent physical min gate equals original native scalar exactly')
    accepted=all(x['passed'] for x in rows) and all(x['passed'] for x in region_rows) and branch['native_min_error_gate']
    return dict(status='PASS_FIXED_POINT_FULL_NATIVE_CPU_REVIEW',metrics=metrics,profiles=profiles,all173_dual_reference_metric_rows=rows,original173_metrics_evaluated=True,passed_original173_metrics=sum(x['passed'] for x in rows),failed_original_metrics=[x for x in rows if not x['passed']],all42_region_rows=region_rows,passed_original42_regions=sum(x['passed'] for x in region_rows),independent_amplitude_checks=checks,independent_amplitude_check_count=126,independent_amplitude_max_error=max(x['error'] for x in checks),comparisons=comparisons,full1440_floor_records=cells,violating_floor_records=[x for x in cells if x['current_lower_violation']],physical_min_branch=branch,full_floor_count=1440,passed_lower_floors=sum(not x['current_lower_violation'] for x in cells),existential_upper_guard_passed=branch['some_cell_meets_upper'],full_finite_gate_accepted=bool(accepted),scientific_tolerance=0,quality='LOCAL_GATE_PASS_REQUIRES_INDEPENDENT_CONFIRMATION' if accepted else 'LOCAL_REGRESSION_STOP',training_authorized=False)
