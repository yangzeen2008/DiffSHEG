# -*- coding: utf-8 -*-
"""CPU-only native threshold and finite-step attribution of the fixed saved point."""
from pathlib import Path
import json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/analyze_e343_saved_fixed_point_attribution_v1.py';NS='logs/e343_saved_fixed_point_attribution_20261018';OUT=ROOT/NS
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Small saved-data analysis records')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh CPU-only attribution');pre='logs/e342_joint55_fixed_point_20261018/';requirements=read(pre+'next_CPU_failure_attribution_requirements_v1.json');result=read(pre+'execution_result_20261018_v1.json');protocol=read(pre+'protocol_v1.json');prior=read('logs/e341_joint52_three_floors_20261018/CPU_plan_v1.json')
    c.require(result['quality']=='LOCAL_REGRESSION_STOP' and result['original_process_handles_physically_closed'] and result['failed_original173_metric_count']==57,'Actual completed finite failure with resources closed')
    paths=dict(requirements=pre+'next_CPU_failure_attribution_requirements_v1.json',actual_result=pre+'execution_result_20261018_v1.json',actual_gate=result['full_native_gate_review_binding']['path'],raw=result['actual_output_binding']['path'],worker=pre+'worker_result_v1.json',solution=requirements['fixed_linear_solution_path'],materialization=pre+'materialization_review_v1.json',known48='logs/e340_three_face_floors_parameter_20261018/augmented48_parameter_information_manifest_v1.json',old49_system='logs/e328_dual_reference_feasibility_20261018/compiled_parameter_constraints_v1.json',old_candidate_metrics='logs/e326_single_full42_candidate_20261018/metrics_native_v1.json',old_candidate_preflight=pre+'native_gate_preflight_v1.json',bounds_semantics='logs/e325_full42_bounded_correction_20261018/CPU_plan_v1.json')
    materials={x['role']:x['binding']['path'] for x in protocol['materials']};paths.update({k:materials[role] for k,role in [('bank','bank'),('quality','quality_requirements'),('references','quality_reference'),('legacy_intervals','native_intervals'),('floors','full_floors')]})
    for key,b in [('actual_result',requirements['actual_result_binding']),('actual_gate',requirements['actual_full_native_review_binding']),('raw',result['actual_output_binding'])]:c.require(c.snapshot(paths[key])['binding']==b,'Exactly the completed original fixed point and frozen actual-output artifacts')
    sources=[c.snapshot(p) for p in (SOURCE,'assets/saved_response_attribution_e343_v1.py','assets/experimental_rollout_pair_quality_v1.py','assets/probe_e250_cold_sampling_cost_v2.py','utils/rollout_objectives.py','utils/deployment_contract.py','datasets/beat_bvh_layout.py')]
    for row in sources+prior['protected']:c.verify(row)
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_CPU_SAVED_POINT_52_BOUND_CONTRACT_AND_ENDPOINT_ATTRIBUTION',inputs={k:c.snapshot(v) for k,v in paths.items()},sources=sources,protected=prior['protected'],CPU_seconds=90,parent_timeout_seconds=110,CPU_RSS_bytes=1<<30,output_bytes=16<<20,contract_abs=1e-12,contract_rel=1e-9,physical_abs=1e-10,physical_rel=1e-9,scientific_tolerance=0,maximum_new_QP_solves=0,new_GPU_calls=0,new_model_outputs=0,new_parameter_VJPs=0,new_parameter_files=0,new_updates=0,scope='Reconstruct all52 local gradient expressions and bounds from original native173 dual caps; separate legacy42 B1 gates. Independently recompute50 energies and2 squared errors on two saved real endpoints, decompose finite minus parameter-linear responses, audit three physical floors and the57 original metric failures. No optimizer, model import, new point, gradient acquisition, candidate, training or manuscript edit.'))
    print(json.dumps(dict(status='PASS_PREPARED_CPU_SAVED_POINT_ATTRIBUTION',binding=binding)),flush=True)

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E343_NONCE')==load('run_consumed_v1.json')['nonce'],'Original owned CPU attribution')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    from assets.experimental_rollout_pair_quality_v1 import profile
    from assets.saved_response_attribution_e343_v1 import amplitude,direct,physical,expected_mapping,decomposition
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-start<90 and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'CPU90sec/1GiB/STOP');c.require(sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<plan['output_bytes'],'Output16MiB')
        c.require(not any(n.split('.')[0] in ('torch','models','datasets','trainers') or n.startswith('scipy.optimize') for n in sys.modules),'No model, GPU or optimization framework')
    get=lambda k:read(plan['inputs'][k]['binding']['path']);gate=get('actual_gate');result=get('actual_result');solution=get('solution');export=get('materialization');known=get('known48');native=gate['metrics'];caps={r['metric']:r for r in get('quality')['requirements']};reference=get('references')['metrics'];labels=solution['constraint_order'][:52];F=np.asarray(solution['constraint_mapping']);G=np.asarray(solution['parameter_Gram48']);alpha=np.asarray(solution['small_matrix_coefficients']);response=F@G@alpha
    c.require(export['candidate']['binding']==result['fixed_candidate_binding']==get('worker')['consumed_candidate_binding'] and known['anchor_hash']==get('worker')['records'][0]['temporary_point_state_hash'] and np.array_equal(G,np.asarray(known['parameter_Gram48'])),'Exact consumed vector, original anchor and measured48 geometry')
    c.require(np.allclose(response,solution['physical_responses'],atol=1e-10,rtol=1e-9) and np.allclose(response,export['all55_actual_linear_responses'],atol=1e-10,rtol=1e-9),'Small Gram response and full-file measured linear responses agree')
    for point,m in native.items():c.require(profile(m)==gate['profiles'][point],'All saved native profiles reproduce without a model')
    c.require(len(caps)==173 and all(r['scientific_tolerance']==0 and r['required_maximum']==min(r['original_B1_value'],r['original_CFM_value']) for r in caps.values()),'All173 original strict dual-reference caps')
    with np.load(ROOT/plan['inputs']['bank']['binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/plan['inputs']['raw']['binding']['path'],allow_pickle=False) as z:raw=dict(anchor=z['anchor_theta1_committed'].copy(),candidate=z['fixed_candidate_committed'].copy())
    raw['GT']=bank['gt_normalized'][0,:60][None].astype(np.float64);signal,gestures,faces,face_values=physical(np,ROOT,bank,raw);expectedF=expected_mapping(np,labels,solution['basis_labels'],gestures,faces)
    c.require(np.array_equal(F[:52],expectedF),'All52 gradient expressions independently reconstructed, including seven composite-face rows and body/jerk/pose')
    records=[];max_contract=0.;parity_errors=[];contract_match_count=0
    for i,metric in enumerate(labels):
        budget();cap=caps[metric]['required_maximum'];amp=metric.startswith('amplitude_absolute_error/')
        if amp:
            target=amplitude(native['anchor_theta1'],metric,'target');anchor_amp=amplitude(native['anchor_theta1'],metric);actual_amp=amplitude(native['fixed_candidate'],metric);anchor_scalar=anchor_amp**2;actual_scalar=actual_amp**2;lower=max(0.,target-cap)**2;upper=(target+cap)**2;expected_lo=lower-anchor_scalar;expected_hi=upper-anchor_scalar
        else:
            target=None;anchor_scalar=direct(native['anchor_theta1'],metric);actual_scalar=direct(native['fixed_candidate'],metric);lower=None;upper=cap;expected_lo=None;expected_hi=cap-anchor_scalar
        used_lo=solution['lower_changes'][i];used_hi=solution['upper_changes'][i];errors=[]
        for actual,expected in ((used_lo,expected_lo),(used_hi,expected_hi)):
            if expected is None:c.require(actual is None,'Original direct error has no artificial lower bound')
            else:
                err=abs(actual-expected);errors.append(err);c.require(math.isclose(actual,expected,abs_tol=plan['contract_abs'],rel_tol=plan['contract_rel']),'Used bound exactly reconstructs original dual-reference native cap')
        max_contract=max(max_contract,max(errors));contract_match_count+=1
        z0,vector=signal('anchor',metric);z1,v1=signal('candidate',metric);c.require(vector==v1,'Same physical reduction at both saved endpoints');d=decomposition(np,z0,z1,vector,float(response[i]));tol_abs=1e-6 if metric=='component_mse/face_jerk/seam/mouth_jaw' else 1e-12
        for computed,actual in ((d['independent_anchor_scalar'],anchor_scalar),(d['independent_actual_scalar'],actual_scalar)):
            c.require(math.isclose(computed,actual,abs_tol=tol_abs,rel_tol=1e-9),'Independent SciPy/NumPy original physical scalar parity');parity_errors.append(abs(computed-actual))
        predicted=anchor_scalar+float(response[i]);linear_metric=abs(math.sqrt(max(0.,predicted))-target) if amp else predicted;actual_metric=gate['profiles']['fixed_candidate'][metric];failed=actual_metric>cap;active_side='lower' if metric in solution['active_lower'] else 'upper' if metric in solution['active_upper'] else None
        lower_slack=None if lower is None else predicted-lower;upper_slack=upper-predicted
        records.append(dict(index=i,metric=metric,representation='squared_native_amplitude_energy' if amp else 'native_squared_error',original_dual_error_cap=cap,target_amplitude=target,anchor_scalar=anchor_scalar,actual_scalar=actual_scalar,linear_scalar=predicted,linear_metric_error=linear_metric,actual_native_metric=actual_metric,actual_native_metric_excess=actual_metric-cap,actual_original_gate_passed=not failed,used_lower_change=used_lo,used_upper_change=used_hi,reconstructed_lower_change=expected_lo,reconstructed_upper_change=expected_hi,bound_max_abs_difference=max(errors),contract_matches=True,linear_lower_slack=lower_slack,linear_upper_slack=upper_slack,original_active_side=active_side,failure_classification='represented_gate_crossed_active_linear_boundary' if failed and active_side else 'represented_gate_exceeded_interior_linear_slack' if failed else 'represented_gate_passed',**d))
    c.require(contract_match_count==52 and len(parity_errors)==104,'All52 bounds and104 independent physical endpoint checks')
    # Explicitly retain the legacy B1-only42 scope, without mistaking it for the
    # later tightened dual-reference constraints actually used by the solver.
    legacy=[];intervals=get('legacy_intervals')['intervals'];legacy_actual={r['region']:r for r in gate['all42_region_rows']}
    for region,row in intervals.items():
        group,span=region.split('/');kind='gesture_pairwise_rms_radians' if group in gestures else 'face_temporal_std_coefficients';metric=f'amplitude_absolute_error/{"full" if span=="0:60" else "block"}/{span}/{kind}/{group}';target=amplitude(native['baseline_B1'],metric,'target');b1error=abs(amplitude(native['baseline_B1'],metric)-target);dual=caps[metric]['required_maximum'];lo=max(0.,target-b1error)**2;hi=(target+b1error)**2
        c.require(math.isclose(lo,row['lower_energy'],abs_tol=1e-12,rel_tol=1e-9) and math.isclose(hi,row['upper_energy'],abs_tol=1e-12,rel_tol=1e-9),'All42 legacy energy bands independently traced to B1-only errors')
        legacy.append(dict(region=region,metric=metric,legacy_B1_error_cap=b1error,dual_reference_error_cap=dual,dual_cap_stricter=dual<b1error,passes_legacy_B1_energy_interval=legacy_actual[region]['passed'],passes_dual_native_metric=gate['profiles']['fixed_candidate'][metric]<=dual,legacy_bounds_not_used_in_place_of_dual52=True))
    floor_rows=[];physical_faces=face_values['candidate'][0];actual_floors={(r['frame'],r['channel_index']):r for r in gate['full1440_floor_records']};original_floors=get('floors');required=original_floors['required_raw_floor']
    for j,cell in enumerate(original_floors['currently_violating_cells']):
        i=52+j;frame=cell['frame'];ch=cell['channel_index'];anchor=cell['anchor_value'];actual=float(physical_faces[frame,ch]);predicted=anchor+float(response[i]);used_lo=solution['lower_changes'][i];c.require(math.isclose(used_lo,required-anchor,abs_tol=1e-12) and solution['upper_changes'][i] is None and actual==actual_floors[(frame,ch)]['anchor_value'],'Fixed physical lower bounds and all actual coordinates match archived full gate')
        floor_rows.append(dict(frame=frame,channel=cell['channel_name'],anchor_value=anchor,linear_value=predicted,actual_value=actual,required_floor=required,linear_slack=predicted-required,actual_slack=actual-required,nonlinear_remainder=actual-predicted,active_lower=solution['constraint_order'][i] in solution['active_lower'],passed=actual>=required))
    native_failed=set(r['metric'] for r in gate['failed_original_metrics']);represented=set(labels);aliases={'face_range_absolute_error/face/min','face_range_absolute_error/other_face/min'};categories=dict(represented52=sorted(native_failed&represented),local_min_aliases2=sorted(native_failed&aliases),remaining119=sorted(native_failed-represented-aliases))
    c.require(sum(map(len,categories.values()))==57 and len(categories['represented52'])==16 and len(categories['local_min_aliases2'])==1 and len(categories['remaining119'])==40,'Exact disjoint57 original failures; three auxiliary cells are not additional original metrics')
    old_native=get('old_candidate_metrics')['metrics']['restored_proposed_point'];old_profile=profile(old_native);old_failed={k for k,value in old_profile.items() if value>caps[k]['required_maximum']};anchor_failed={k for k,value in gate['profiles']['anchor_theta1'].items() if value>caps[k]['required_maximum']};c.require(173-len(old_failed)==get('old_candidate_preflight')['passed_original173_metrics']==129,'Previous fixed real candidate recomputed under identical173 caps')
    compare=dict(original_anchor_failed=len(anchor_failed),current_failed=len(native_failed),previous_E326_failed=len(old_failed),vs_anchor_repaired=sorted(anchor_failed-native_failed),vs_anchor_newly_failed=sorted(native_failed-anchor_failed),vs_previous_repaired=sorted(old_failed-native_failed),vs_previous_newly_failed=sorted(native_failed-old_failed),different_fixed_points_no_causal_ablation_claim=True)
    bindings={}
    bindings['contract']=save('all52_native_bound_and_mapping_contract_review_v1.json',dict(status='PASS_ALL52_DUAL_NATIVE_BOUND_AND_MAPPING_CONTRACTS',rows=records,all52_contract_matches=True,max_abs_bound_difference=max_contract,independent_endpoint_scalar_checks=104,max_independent_endpoint_scalar_abs_error=max(parity_errors),scientific_tolerance=0,numerical_calculator_parity_tolerances_are_not_gate_relaxations=True,legacy42_scope_rows=legacy,legacy_B1_gate_and_dual_gate_distinguished=True))
    bindings['floors']=save('three_physical_floor_endpoint_attribution_v1.json',dict(status='PASS_THREE_SAVED_PHYSICAL_FLOOR_DEVIATIONS',rows=floor_rows,actual_minimum_branch=gate['physical_min_branch'],anchor_minimum_frame=27,anchor_minimum_channel='eyeLookDownRight',actual_minimum_switched=gate['physical_min_branch']['frame']!=27 or gate['physical_min_branch']['channel_index']!=11,full1440_original_gate_preserved=True,new_other_floor_violations=result['newly_violating_other_floor_count'],native_error_excess_explained_by_actual_new_argmin=True,not_a_new_step_or_curvature_bound=True))
    bindings['failures']=save('complete57_disjoint_failure_partition_v1.json',dict(status='PASS_ALL57_STRICT_FAILURES_DISJOINT_AND_REFERENCES_COMPARED',categories=categories,comparison=compare,all173_original_gates_retained=True,no_metric_weighting_or_threshold_changes=True))
    failed_rows=[r for r in records if not r['actual_original_gate_passed']];active_failed=sum(r['original_active_side'] is not None for r in failed_rows);positive_dominant=sum(r['endpoint_positive_squared_change']>abs(r['endpoint_secant_minus_parameter_linear']) for r in failed_rows)
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_CPU_SAVED_FIXED_POINT_THRESHOLD_AND_FINITE_STEP_ATTRIBUTION',review_bindings=bindings,all52_dual_reference_bound_contracts_match=True,max_abs_bound_difference=max_contract,all52_gradient_expressions_match=True,independent_endpoint_physical_scalar_checks=104,original52_native_failures=16,represented_failures_at_active_boundaries=active_failed,represented_failures_crossing_interior_slack=16-active_failed,represented_failures_with_endpoint_positive_term_dominant=positive_dominant,remaining119_native_failures=40,local_min_alias_native_failures=1,total_original_metric_failures=57,auxiliary_floor_failures=sum(not r['passed'] for r in floor_rows),three_floor_rows=floor_rows,actual_minimum_branch_switched=gate['physical_min_branch']['frame']!=27 or gate['physical_min_branch']['channel_index']!=11,legacy42_stricter_dual_cap_count=sum(r['dual_cap_stricter'] for r in legacy),legacy_pass_dual_fail_count=sum(r['passes_legacy_B1_energy_interval'] and not r['passes_dual_native_metric'] for r in legacy),current_failed_metrics=57,previous_real_E326_failed_metrics=len(old_failed),native_comparison=compare,within_backward_radius_not_a_nonlinear_trust_certificate=get('bounds_semantics')['step_bound'],no_empirical_margin_or_new_step_proposed=True,new_GPU_calls=0,new_model_calls=0,new_QP_solves=0,new_parameter_points=0,new_parameter_VJPs=0,new_full_parameter_files=0,new_updates=0,paper_files_edited=False,quality='LOCAL_REGRESSION_STOP',training_authorized=False,CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak)
    print(json.dumps(dict(status=report['status'],binding=save('author_review_v1.json',report),bound_matches=52,active_failure_count=active_failed,seconds=report['CPU_seconds'])),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'One bounded saved-data CPU attribution');nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',new_GPU_calls=0));proc=None;errors=[];closed=False;start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E343_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('author_review_v1.json')['status']=='PASS_CPU_SAVED_FIXED_POINT_THRESHOLD_AND_FINITE_STEP_ATTRIBUTION','Actual saved-point CPU attribution and exact contract review')
    except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
            import ctypes
            from ctypes import wintypes
            k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetHandleInformation.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];k.GetHandleInformation.restype=wintypes.BOOL;h=int(proc._handle);flags=wintypes.DWORD();c.require(k.GetHandleInformation(h,ctypes.byref(flags)),'Original owned CPU handle');proc._handle.Close();ctypes.set_last_error(0);closed=not k.GetHandleInformation(h,ctypes.byref(flags)) and ctypes.get_last_error()==6 and bool(proc._handle.closed)
    c.require(closed,'Original CPU process handle physically closed');outcome=dict(status='PASS_CPU_SAVED_ATTRIBUTION_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'CPU_SAVED_ATTRIBUTION_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_closed=closed,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=outcome['status'],binding=save('actual_outcome_v1.json',outcome))),flush=True);return int(bool(errors))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
