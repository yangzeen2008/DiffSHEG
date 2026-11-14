"""Bounded saved-output analysis of the remaining26 real quality failures."""
from pathlib import Path
import json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/analyze_e347_remaining_failures_v1.py';HELPER='assets/saved_component_review_e347_v1.py'
NS='logs/e347_remaining26_attribution_20261018';OUT=ROOT/NS
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Small saved-output review records')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh bounded remaining-failure review');pre='logs/e346_joint55_fixed_point_20261018/';result=read(pre+'execution_result_20261018_v1.json');protocol=read(pre+'protocol_v1.json');mats={x['role']:x['binding']['path'] for x in protocol['materials']}
    c.require(result['original_resources_closed'] and result['failed_original173_metric_count']==26 and result['passed_all1440_lower_floors']==1440,'Completed actual point with26 remaining failures and original resources closed')
    paths=dict(requirements=pre+'next_CPU_saved_output_requirements_v1.json',actual_result=pre+'execution_result_20261018_v1.json',gate=result['full_native_gate_review_binding']['path'],raw=result['actual_output_binding']['path'],diagnostic=result['signed_response_review_binding']['path'],export=pre+'materialization_review_v1.json',witness=mats['empirical_witness'],contract=mats['calibration_contract'],bank=mats['bank'],quality=mats['quality_requirements'],floors=mats['full_floors'],previous_gate=mats['previous_gate'],previous_raw='logs/e342_joint55_fixed_point_20261018/finite_point_outputs_v1.npz',older_metrics=mats['older_metrics'],older_raw='logs/e326_single_full42_candidate_20261018/finite_point_outputs_v1.npz',small_system='logs/e341_joint52_three_floors_20261018/joint52_three_floors_minimum_norm_solution_v1.json')
    for key,binding in [('raw',result['actual_output_binding']),('gate',result['full_native_gate_review_binding']),('diagnostic',result['signed_response_review_binding'])]:c.require(c.snapshot(paths[key])['binding']==binding,'Exactly the completed real-point artifacts')
    sources=[SOURCE,HELPER,'assets/saved_response_attribution_e343_v1.py','assets/experimental_rollout_pair_quality_v1.py','assets/probe_e250_cold_sampling_cost_v2.py','utils/rollout_objectives.py','utils/deployment_contract.py','datasets/beat_bvh_layout.py']
    for path in sources:compile((ROOT/path).read_bytes(),path,'exec')
    for row in protocol['protected']:c.verify(row)
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_REMAINING26_SAVED_POINT_PHYSICAL_REVIEW',inputs={k:c.snapshot(v) for k,v in paths.items()},sources=[c.snapshot(v) for v in sources],protected=protocol['protected'],CPU_seconds=90,parent_timeout_seconds=110,CPU_RSS_bytes=1<<30,output_bytes=16<<20,physical_parity_absolute=1e-10,jerk_parity_absolute=1e-6,physical_parity_relative=1e-9,scientific_tolerance=0,
        scope='Independently recompute all96 component-MSE rows on four saved actual points (anchor, E342, E346, E326), review every full/seam/interior mean identity, decompose the25 residual component failures in physical signal space, audit the one right-finger amplitude and all55 fixed innovation bands, compare unchanged173 reference failures and verify all1440 floors/upper. No network, optimizer, new gradients, parameter materialization, model point, training or manuscript edits.',
        planned_independent_component_scalar_checks=384,maximum_new_QP_solves=0,new_GPU_calls=0,new_parameter_VJPs=0,new_parameter_files=0,new_model_outputs=0,new_updates=0,training_authorized=False))
    print(json.dumps(dict(status='PASS_PREPARED_CPU_REMAINING26',binding=binding)),flush=True)

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E347_NONCE')==load('run_consumed_v1.json')['nonce'],'Original owned CPU review')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    from assets.saved_component_review_e347_v1 import signals,scalar,paired_energy
    from assets.saved_response_attribution_e343_v1 import physical,amplitude,reduction
    from assets.experimental_rollout_pair_quality_v1 import profile
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-start<90 and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'CPU90sec/1GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','datasets','trainers') or n.startswith('scipy.optimize') for n in sys.modules),'No model, GPU or optimization import');c.require(sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())<plan['output_bytes'],'Output16MiB cap')
    get=lambda k:read(plan['inputs'][k]['binding']['path']);gate=get('gate');previous=get('previous_gate');older=get('older_metrics')['metrics']['restored_proposed_point'];caps={r['metric']:r for r in get('quality')['requirements']}
    c.require(len(caps)==173 and all(x['scientific_tolerance']==0 and x['required_maximum']==min(x['original_B1_value'],x['original_CFM_value']) for x in caps.values()),'All original strict dual caps')
    native=dict(anchor=gate['metrics']['anchor_theta1'],E346=gate['metrics']['fixed_candidate'],E342=previous['metrics']['fixed_candidate'],E326=older);profiles={k:profile(v) for k,v in native.items()};failed={k:{key for key,value in v.items() if value>caps[key]['required_maximum']} for k,v in profiles.items()}
    c.require(len(failed['E346'])==26 and len(failed['E342'])==57 and len(failed['E326'])==44 and not failed['E346']-failed['E342'],'All current failures are persistent vs E342, no newly failed threshold')
    with np.load(ROOT/plan['inputs']['bank']['binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/plan['inputs']['raw']['binding']['path'],allow_pickle=False) as z:points=dict(anchor=z['anchor_theta1_committed'].copy(),E346=z['fixed_candidate_committed'].copy())
    with np.load(ROOT/plan['inputs']['previous_raw']['binding']['path'],allow_pickle=False) as z:c.require(np.array_equal(z['anchor_theta1_committed'],points['anchor']),'Same original real anchor across runs');points['E342']=z['fixed_candidate_committed'].copy()
    with np.load(ROOT/plan['inputs']['older_raw']['binding']['path'],allow_pickle=False) as z:points['E326']=z['restored_proposed_point'].copy()
    points['GT']=bank['gt_normalized'][0,:60][None].astype(np.float64);signal,support,groups,facegroups,faces=signals(np,ROOT,bank,points);component_keys=sorted(k for k in profiles['E346'] if k.startswith('component_mse/'));c.require(len(component_keys)==96,'All96 original component-MSE rows')
    parity=[];computed={k:{} for k in native};cache={}
    for label in native:
        for key in component_keys:
            budget();value,vector,endpoints=signal(label,key);cache[label,key]=(value,vector,endpoints);actual=scalar(np,value,vector);expected=profiles[label][key];absolute=plan['jerk_parity_absolute'] if '/gesture_jerk/' in key or '/face_jerk/' in key else plan['physical_parity_absolute'];c.require(math.isclose(actual,expected,abs_tol=absolute,rel_tol=plan['physical_parity_relative']),'Independent NumPy/SciPy physical component scalar parity');computed[label][key]=actual;parity.append(dict(point=label,metric=key,computed=actual,native=expected,abs_error=abs(actual-expected),committed_endpoint_count=len(endpoints)))
    support_checks=[]
    families=sorted({(k.split('/')[1],k.split('/')[3]) for k in component_keys})
    for label in native:
        for kind,group in families:
            keys={r:f'component_mse/{kind}/{r}/{group}' for r in ('full','seam','interior')};counts={r:len(cache[label,k][2]) for r,k in keys.items()};weighted=sum(counts[r]*computed[label][keys[r]] for r in ('seam','interior'))/counts['full'];actual=computed[label][keys['full']];c.require(counts['full']==counts['seam']+counts['interior'] and math.isclose(actual,weighted,abs_tol=1e-6 if 'jerk' in kind else 1e-10,rel_tol=1e-9),'Full component mean equals disjoint seam/interior weighted mean');support_checks.append(dict(point=label,kind=kind,group=group,counts=counts,full=actual,weighted=weighted,abs_error=abs(actual-weighted)))
    pb=save('independent384_component_scalars_and128_support_identities_v1.json',dict(status='PASS_ALL96_COMPONENT_ROWS_FOUR_REAL_POINTS',checks=parity,component_scalar_checks=len(parity),support_checks=support_checks,support_identity_checks=len(support_checks),scientific_tolerance=0,parity_tolerances_do_not_relax_quality_caps=True,angular_convention='Body-local principal-log velocity then untransported finite differences, matching the original objective; not covariant acceleration.'))
    residual_keys=sorted(k for k in failed['E346'] if k.startswith('component_mse/'));c.require(len(residual_keys)==25,'Exactly25 component failures');rows=[]
    for key in residual_keys:
        z,vector,endpoints=cache['E346',key];paired={label:paired_energy(np,cache[label,key][0],z,vector) for label in ('anchor','E342','E326')};cap=caps[key]['required_maximum'];rows.append(dict(metric=key,cap=cap,values={label:profiles[label][key] for label in native},current_excess=profiles['E346'][key]-cap,relative_excess_to_cap=None if cap==0 else (profiles['E346'][key]-cap)/cap,vs_anchor_direction='improved' if profiles['E346'][key]<profiles['anchor'][key] else 'worsened' if profiles['E346'][key]>profiles['anchor'][key] else 'unchanged',vs_E342_direction='improved' if profiles['E346'][key]<profiles['E342'][key] else 'worsened' if profiles['E346'][key]>profiles['E342'][key] else 'unchanged',vs_E326_new_failure=key not in failed['E326'],paired_signal_energy=paired,committed_endpoints=endpoints,has_measured_parameter_expression=False))
    family_rows=[]
    for kind,group in sorted({(k.split('/')[1],k.split('/')[3]) for k in residual_keys}):
        allkeys={r:f'component_mse/{kind}/{r}/{group}' for r in ('full','seam','interior')};failed_supports=[r for r,key in allkeys.items() if key in residual_keys];counts={r:len(cache['E346',key][2]) for r,key in allkeys.items()};capmean=sum(counts[r]*caps[allkeys[r]]['required_maximum'] for r in ('seam','interior'))/counts['full'];family_rows.append(dict(kind=kind,group=group,failed_supports=failed_supports,counts=counts,full_cap=caps[allkeys['full']]['required_maximum'],weighted_subregion_caps=capmean,full_cap_implied_if_both_subregion_caps_pass=bool(capmean<=caps[allkeys['full']]['required_maximum']),all_original_support_caps_retained=True,gradient_identity='g_full=(n_seam*g_seam+n_interior*g_interior)/n_full at the same parameter anchor, wherever differentiable. This identity does not supply either unavailable gradient or allow dropping a stricter full cap.'))
    cb=save('remaining25_component_failures_and_support_families_v1.json',dict(status='PASS_ALL25_REMAINING_COMPONENT_FAILURES_ATTRIBUTED',rows=rows,support_families=family_rows,support_family_count=len(family_rows),families_not_independent_statistical_samples=True,full_seam_interior_failures_not_independent_directions=True,all25_improved_vs_E342=all(x['vs_E342_direction']=='improved' for x in rows),improved_vs_E342=sum(x['vs_E342_direction']=='improved' for x in rows),worsened_vs_E342=sum(x['vs_E342_direction']=='worsened' for x in rows),improved_vs_anchor=sum(x['vs_anchor_direction']=='improved' for x in rows),worsened_vs_anchor=sum(x['vs_anchor_direction']=='worsened' for x in rows),new_failures_vs_E326=sum(x['vs_E326_new_failure'] for x in rows),no_new_parameter_covectors_obtained=True))
    # The one represented failure: native band, independent physical energy and
    # calibrated-vs-real residual, all fixed before the E346 real run.
    key=next(k for k in failed['E346'] if k.startswith('amplitude_absolute_error/'));diag=get('diagnostic');row=next(x for x in diag['rows'] if x['label']==key);contract=next(x for x in get('contract')['rows'] if x['metric']==key);witness=next(x for x in get('witness')['rows'] if x['label']==key)
    amp_signal,unused,unused,unused,unused=physical(np,ROOT,bank,points);z0,vector=amp_signal('anchor',key);z,unused=amp_signal('E346',key);energy0=reduction(np,z0*z0,vector);energy=reduction(np,z*z,vector);target=amplitude(native['E346'],key,'target');cap=caps[key]['required_maximum'];lo=max(0.,target-cap)**2;hi=(target+cap)**2;pred=energy0+witness['model_change'];innovation=energy-pred;padding=witness['innovation_padding'];excess=energy-hi
    c.require(math.isclose(energy,amplitude(native['E346'],key)**2,abs_tol=1e-12,rel_tol=1e-9) and math.isclose(energy0,amplitude(native['anchor'],key)**2,abs_tol=1e-12,rel_tol=1e-9),'Independent actual sole failed amplitude energy')
    c.require(excess>0 and innovation>hi-pred and math.isclose(innovation,row['model_innovation'],abs_tol=1e-12,rel_tol=1e-9),'Actual positive innovation crosses the original upper energy band')
    ab=save('right_finger0_10_actual_band_crossing_v1.json',dict(status='PASS_SOLE_REPRESENTED_FAILURE_EXPLAINED',metric=key,target_amplitude=target,original_native_error_cap=cap,actual_amplitude=math.sqrt(energy),actual_native_error=profiles['E346'][key],native_excess=profiles['E346'][key]-cap,original_energy_lower=lo,original_energy_upper=hi,anchor_energy=energy0,predicted_energy=pred,actual_energy=energy,actual_upper_energy_excess=excess,model_upper_slack=hi-pred,predeclared_innovation_padding=padding,actual_positive_innovation=innovation,innovation_to_padding_ratio=innovation/padding,old_signed_residual=witness['signed_calibration_residual'],actual_new_parameter_linear_residual=energy-energy0-witness['linear_change'],exact_signal_endpoint_identity=paired_energy(np,z0,z,vector),new_margin_fitted=False,scope='The measured residual transfer error exceeded the frozen upper slack at this point. This attributes the saved failure; it is not a new margin, future remainder bound, derivative or corrected candidate.'))
    matrix={f'{band}_{gate_}':0 for band in ('inside','outside') for gate_ in ('passed','failed')}
    for x in diag['rows']:matrix[('inside' if x['innovation_inside_fixed_band'] else 'outside')+'_'+('passed' if x['native_metric_or_physical_floor_passed'] else 'failed')]+=1
    floors=get('floors');floorrecords=gate['full1440_floor_records'];currentfaces=faces['E346'][0];floorparity=[]
    for record in floorrecords:
        value=float(currentfaces[record['frame'],record['channel_index']]);c.require(value==record['anchor_value'] and value>=floors['required_raw_floor'],'Every actual saved physical floor independently reconstructed');floorparity.append(value)
    c.require(len(floorparity)==1440 and min(floorparity)<=floors['required_minimum_upper'],'All1440 lower floors and existential upper independently pass')
    model_binding=save('fixed55_innovation_quality_crosscheck_and_floor_review_v1.json',dict(status='PASS_FIXED_MODEL_BANDS_AND_REAL_QUALITY_KEPT_SEPARATE',band_quality_contingency=matrix,model_band_failures=55-diag['innovation_bands_passed'],represented_original_metric_failures=1,model_error_band_failures_are_not_quality_failures=matrix['outside_passed'],independent_physical_floor_checks=1440,all1440_floors_pass=True,existential_upper_pass=True,minimum_actual_floor_value=min(floorparity),all173_caps_unchanged=True,scientific_tolerance=0))
    comparison=dict(anchor_failed=len(failed['anchor']),E342_failed=57,E346_failed=26,E326_failed=44,vs_E342_repaired=sorted(failed['E342']-failed['E346']),vs_E342_newly_failed=sorted(failed['E346']-failed['E342']),vs_E326_repaired=sorted(failed['E326']-failed['E346']),vs_E326_newly_failed=sorted(failed['E346']-failed['E326']),vs_anchor_newly_failed=sorted(failed['E346']-failed['anchor']),failed_partition=dict(represented52=[key],unavailable119=residual_keys,minimum_aliases=[]))
    comparison_binding=save('full173_reference_failures_and_disjoint26_partition_v1.json',comparison)
    for x in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(x,budget)
    budget();report=dict(status='PASS_CPU_REMAINING26_PHYSICAL_AND_MODEL_ATTRIBUTION',review_bindings=dict(components=pb,remaining25=cb,right_finger=ab,model_and_floors=model_binding,comparison=comparison_binding),component_scalar_checks=len(parity),support_identity_checks=len(support_checks),remaining_component_failures=25,component_support_family_count=len(family_rows),remaining_amplitude_failures=1,remaining25_improved_vs_E342=sum(x['vs_E342_direction']=='improved' for x in rows),remaining25_worsened_vs_E342=sum(x['vs_E342_direction']=='worsened' for x in rows),remaining25_improved_vs_anchor=sum(x['vs_anchor_direction']=='improved' for x in rows),newly_failed_vs_E342=0,newly_failed_vs_E326=len(failed['E346']-failed['E326']),right_finger_innovation_to_padding_ratio=innovation/padding,model_band_quality_contingency=matrix,all1440_floors_and_existential_upper_pass=True,independent_physical_floor_checks=1440,full173_gates_retained=True,new_GPU_calls=0,new_model_calls=0,new_QP_solves=0,new_parameter_VJPs=0,new_parameter_files=0,new_parameter_points=0,new_updates=0,paper_files_edited=False,quality='LOCAL_REGRESSION_STOP',training_authorized=False,CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak)
    print(json.dumps(dict(status=report['status'],binding=save('author_review_v1.json',report),seconds=report['CPU_seconds'],improved_remaining25=report['remaining25_improved_vs_E342'])),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'One saved-output CPU review');nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',scope='CPU saved-output remaining26 attribution only'));proc=None;closed=False;errors=[];start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E347_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('author_review_v1.json')['status']=='PASS_CPU_REMAINING26_PHYSICAL_AND_MODEL_ATTRIBUTION','Actual saved-point CPU review')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
            import ctypes
            from ctypes import wintypes
            k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetHandleInformation.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];k.GetHandleInformation.restype=wintypes.BOOL;h=int(proc._handle);flags=wintypes.DWORD();c.require(k.GetHandleInformation(h,ctypes.byref(flags)),'Original CPU handle');proc._handle.Close();ctypes.set_last_error(0);closed=not k.GetHandleInformation(h,ctypes.byref(flags)) and ctypes.get_last_error()==6 and bool(proc._handle.closed)
    c.require(closed,'Original CPU process handle physically closed');o=dict(status='PASS_CPU_REMAINING26_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'CPU_REMAINING26_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_closed=closed,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=o['status'],binding=save('actual_outcome_v1.json',o))),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
