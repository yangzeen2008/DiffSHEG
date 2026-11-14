# -*- coding: utf-8 -*-
"""Consolidate admitted21 columns under original bounds. No solver path."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D,localcontext
import ast,collections,hashlib,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/consolidate_e409_affine21_v1.py'
NS='logs/e409_complete_affine21_20261018';OUT=ROOT/NS
PRE='logs/e408_saved_full_protection_20261018/'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded JSON artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def selectors(report):
    return dict(native={r['metric']:r for r in report['native_rows']},energy=report['amplitude_energy_primitives'],transition={(r['frame_to'],r['joint_index']):r for r in report['peak_transitions']},face={(r['frame'],r['channel_index']):r for r in report['raw_face_coordinates']})

def observed(row,selected):
    family=row['family'];key=row['key'];lineage=row['lineage']
    if family=='MSE':value=selected['native'][key];return value['original_native_value'],value['plus_unit_direction_derivative']
    if family=='amplitude_energy':value=selected['energy'][key];return value['value'],value['slope']
    if family=='transition_energy':value=selected['transition'][(lineage['frame_to'],lineage['joint_index'])];return value['energy'],value['energy_plus_derivative']
    c.require(family=='raw_face','Only original four primitive families');value=selected['face'][(lineage['frame'],lineage['channel_index'])];return value['value'],value['raw_coordinate_plus_derivative']

def prepare():
    c.framework_free();began=time.monotonic();c.require(not OUT.exists(),'Fresh21-column consolidation')
    prior=read(PRE+'execution_summary_20261018_v1.json');binding=prior['next_CPU_scope_binding'];c.require(c.snapshot(binding['path'])['binding']==binding and prior['new_column_admitted'] and prior['native_response_matrix_shape']==[173,21],'Accepted full21 admission and CPU consolidation scope')
    scope=read(binding['path']);oldplan=read('logs/e394_complete_response_audit_20261018/CPU_plan_v1.json');oldreview=read('logs/e394_complete_response_audit_20261018/CPU_review_v1.json');oldsolver=read('logs/e397_relaxed_affine_screen_20261018/CPU_plan_v1.json');admissionplan=read(PRE+'CPU_plan_v1.json')
    c.require(scope['worker_seconds']==90 and scope['new_solves']==0,'Pure90sec consolidation, no solve')
    for key,value in scope.items():
        if key.endswith('_binding') and isinstance(value,dict):c.require(c.snapshot(value['path'])['binding']==value,'Accepted fixed input: '+key)
    c.require(oldreview['model_binding']==scope['original20_primitive_model_binding'],'Old model and old array pairing')
    paths=dict(scope=binding['path'],prior=PRE+'execution_summary_20261018_v1.json',registry=scope['admitted21_registry_binding']['path'],new_report=scope['actual_new_protection_binding']['path'],old_model=scope['original20_primitive_model_binding']['path'],old_arrays=oldreview['arrays_binding']['path'],old_certificate=scope['original_certificate_binding']['path'],new_projection=scope['actual_new_certificate_projection_binding']['path'],admission=scope['independent_column_admission_binding']['path'],old_independent='logs/e394_complete_response_audit_20261018/independent_serialization_review_v1.json',old_registry=oldplan['inputs']['registry']['binding']['path'],contract=oldplan['inputs']['contract']['binding']['path'],numeric=oldplan['inputs']['numeric']['binding']['path'],packet=admissionplan['inputs']['certificate_packet']['binding']['path'],old_subset=oldsolver['inputs']['subset']['binding']['path'],old_solver_plan='logs/e397_relaxed_affine_screen_20261018/CPU_plan_v1.json')
    c.require(c.snapshot(paths['old_arrays'])['binding']==oldreview['arrays_binding'],'Original complete arrays full SHA')
    for key in ('registry','contract','numeric'):c.verify(oldplan['inputs'][key])
    c.verify(oldsolver['inputs']['subset']);c.verify(admissionplan['inputs']['certificate_packet'])
    reg=read(paths['registry']);oldreg=read(paths['old_registry']);model=read(paths['old_model']);report=read(paths['new_report']);selected=selectors(report)
    c.require(reg['direction_indices']==list(range(21)) and len(reg['original_column_reports'])==21 and reg['original_column_reports'][:20]==oldreg['original_column_reports'] and reg['original20_registry_binding']==oldplan['inputs']['registry']['binding'] and reg['original_column_reports'][-1]['binding']==scope['actual_new_protection_binding'],'Exact old20 lineage plus admitted real column20')
    families=collections.Counter()
    for row in model['primitive_rows']:
        base,slope=observed(row,selected);c.require(base==row['base'] and math.isfinite(slope),'Actual input primitive lookup and original base');families[row['family']]+=1
    c.require(dict(families)==dict(MSE=96,amplitude_energy=56,transition_energy=2773,raw_face=3060),'All5985 real primitive lookups preflighted')
    from assets.finalize_e400_composite_output_v1 import arrays
    old=arrays(paths['old_arrays']);c.require(old['primitive_response'][0]==(5985,20) and old['conjunctive_matrix'][0]==(11970,20),'Real original serialized dimensions')
    for row in admissionplan['protected']:c.verify(row)
    OUT.mkdir();preflight=save('real_input_preflight_v1.json',dict(status='PASS_ALL5985_ACTUAL_PRIMITIVE_LOOKUPS_AND_ORIGINAL_ARRAY_LAYOUT',primitive_rows=5985,primitive_family_counts=dict(families),old_array_shapes={k:list(v[0]) for k,v in old.items()},CPU_seconds=time.monotonic()-began,new_solves=0,new_AD_calls=0,new_GPU_calls=0))
    paths['preflight']=preflight['path']
    sources=[c.snapshot(path) for path in dict.fromkeys([SOURCE,'assets/audit_e394_complete_response_v1.py','assets/finalize_e394_complete_response_v1.py','assets/certificate_new_column_e403_v1.py','assets/worker_platform_cache_e390_v1.py']+list(c.HELPERS))]
    plan=save('CPU_plan_v1.json',dict(status='PREPARED_E409_COMPLETE21_AFFINE_CONSOLIDATION_NO_SOLVE',inputs={key:c.snapshot(path) for key,path in paths.items()},sources=sources,protected=admissionplan['protected'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=64<<20,maximum_full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_solves=0,new_parameter_points=0,new_updates=0,automatic_retries=0,training_authorized=False))
    print(json.dumps(dict(status='READY_E409_NO_SOLVER_CPU90',binding=plan,preflight_seconds=time.monotonic()-began)),flush=True)

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E409_NONCE')==token['nonce'],'Owned consolidation CPU worker')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90sec/2GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','trainers','datasets','scipy') for n in sys.modules),'No framework,network,AD or solver import')
        c.require(sum(path.stat().st_size for path in OUT.iterdir() if path.is_file())<64<<20,'Output64MiB')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    get=lambda key:read(plan['inputs'][key]['binding']['path'])
    model=get('old_model');reg=get('registry');oldreg=get('old_registry');report=get('new_report');contract=get('contract');selected=selectors(report)
    with np.load(ROOT/plan['inputs']['old_arrays']['binding']['path'],allow_pickle=False) as z:old={key:z[key].copy() for key in z.files}
    plus=np.asarray(reg['plus_response_rows'],dtype=np.float64);minus=np.asarray(reg['minus_response_rows'],dtype=np.float64)
    c.require(plus.shape==minus.shape==(173,21) and reg['direction_indices']==list(range(21)),'Complete21 direction native matrices')
    for key,new in (('native_plus',plus),('native_minus',minus)):c.require(new[:,:20].tobytes()==old[key].tobytes(),'Original20 native coefficient bits unchanged')
    for row,guard in zip(report['native_rows'],contract['native_guard_rows']):c.require(row['metric']==guard['metric'] and row['original_native_value']==guard['E346_value'] and row['original_native_cap']==guard['original_native_cap'] and row['currently_passed']==guard['currently_passed'],'Same original173 caps,values and gate flags')
    c.require(model['native173_original_direct_guards']==contract['native_guard_rows'] and model['canonical42_original_direct_guards']==contract['canonical42_direct_native_predicates'] and model['retained_two_local_targets']==contract['existing_two_measured_passing_no_worsening_targets_retained'],'All original direct guards and two inherited stronger targets')
    newcol=[];families=collections.Counter();native={row['metric']:row for row in contract['native_guard_rows']};stronger={row['metric']:row['local_prediction_upper'] for row in model['retained_two_local_targets']}
    with localcontext() as ctx:
        ctx.prec=240
        for row in model['primitive_rows']:
            budget();i=row['index'];base,slope=observed(row,selected);family=row['family'];lineage=row['lineage'];families[family]+=1
            c.require(base==row['base']==float(old['primitive_base'][i]) and math.isfinite(slope),'Every original primitive base and actual observed new slope')
            if family=='MSE':guard=native[row['key']];lower=D(0);upper=D.from_float(min(guard['proposal_required_native_upper'],stronger.get(row['key'],math.inf)))
            elif family=='amplitude_energy':guard=native[lineage['native']];lower=max(D(0),D(guard['exact_real_lower_amplitude']))**2;upper=D(guard['exact_real_upper_amplitude'])**2
            elif family=='transition_energy':lower=D(0);upper=D.from_float(lineage['effective_native_angle_cap'])**2
            else:lower=D.from_float(lineage['effective_raw_lower']);upper=D.from_float(lineage['effective_raw_upper'])
            c.require(lower==D(row['lower_exact']) and upper==D(row['upper_exact']) and upper-D.from_float(base)==D(model['conjunctive_rhs_exact'][2*i]) and D.from_float(base)-lower==D(model['conjunctive_rhs_exact'][2*i+1]),'Unchanged original bound construction and240-digit RHS contract')
            newcol.append(slope)
    c.require(len(newcol)==5985 and dict(families)==dict(MSE=96,amplitude_energy=56,transition_energy=2773,raw_face=3060),'All smooth primitive families')
    A=np.empty((5985,21),dtype='<f8');A[:,:20]=old['primitive_response'];A[:,20]=newcol
    C=np.empty((11970,21),dtype='<f8');C[:,:20]=old['conjunctive_matrix'];C[0::2,20]=newcol;C[1::2,20]=-np.asarray(newcol)
    c.require(A[:,:20].tobytes()==old['primitive_response'].tobytes() and C[:,:20].tobytes()==old['conjunctive_matrix'].tobytes() and np.array_equal(C[0::2],A) and np.array_equal(C[1::2],-A),'All old20 primitive/side coefficient bits, upper+ and lower- signs')
    c.require(np.isfinite(A).all() and np.isfinite(C).all(),'Complete finite serialized coefficients')
    expanded=dict(model,status='PREPARED_COMPLETE21_SURROGATE_ONLY_NOT_SOLVED',direction_order=model['direction_order']+['negative_admitted_certificate_composite_parameter_gradient'],original20_model_binding=plan['inputs']['old_model']['binding'],admitted21_registry_binding=plan['inputs']['registry']['binding'],new_direction_metadata=reg['new_direction'],new_direction_protection_binding=plan['inputs']['new_report']['binding'],original20_coefficient_bits_preserved=True,new_solves=0,feasibility_status='NOT_ASSESSED')
    model_binding=save('primitive_affine_contract21_v1.json',expanded)
    with (OUT/'complete_response_arrays21_v1.npz').open('xb') as f:
        np.savez(f,native_plus=plus,native_minus=minus,primitive_base=old['primitive_base'],primitive_response=A,conjunctive_matrix=C,conjunctive_rhs=old['conjunctive_rhs'],original20_unit_parameter_Gram=old['unit_parameter_Gram']);f.flush();os.fsync(f.fileno())
    arrays_binding=c.snapshot(NS+'/complete_response_arrays21_v1.npz')['binding']
    # Re-evaluate the old exact multipliers directly on the assembled matrix.
    cert=get('old_certificate');packet=get('packet');expected=get('new_projection');exact=[F(0) for _ in range(21)];machine=[F(0) for _ in range(21)];rhs=F(0)
    unpack=lambda value:F(int(value['numerator']),int(value['denominator']))
    pack=lambda value:dict(numerator=str(value.numerator),denominator=str(value.denominator))
    for term,y_raw,side in zip(packet['primitive_terms'],cert['multipliers'],cert['original_side_indices']):
        budget();y=unpack(y_raw);sign=1 if side%2==0 else -1;i=side//2
        c.require(y>=0 and side==term['original_side_index'] and i==term['primitive_index'] and sign==term['sign'] and expanded['primitive_rows'][i]['key']==term['key'],'Original certificate side identity/sign')
        coefficient=F(term['actual_signed_Float64_scalar_coefficient'])
        for j in range(21):exact[j]+=y*F(float(C[side,j]));machine[j]+=coefficient*F(float(A[i,j]))
        rhs+=y*F(expanded['conjunctive_rhs_exact'][side])
    c.require(all(value==0 for value in exact[:20]) and exact[20]==unpack(expected['exact_certificate_new_entry'])!=0 and machine[20]==unpack(expected['actual_machine_coefficient_new_entry']) and rhs==unpack(cert['weighted_original_RHS_exact'])<0,'Old20 exact cancellation, actual new21 nonzero projection and original negative RHS')
    certificate_binding=save('assembled21_old_certificate_replay_v1.json',dict(status='PASS_EXACT_OLD_CERTIFICATE_REPLAY_ON_SERIALIZED21_MATRIX',old20_exact_annihilation=True,exact_projected_columns=[pack(value) for value in exact],machine_coefficient_projected_columns=[pack(value) for value in machine],weighted_original_RHS=pack(rhs),new_column_projection=float(exact[20]),old_specific_certificate_no_longer_annihilates21_columns=True,expanded_feasibility_unknown=True,no_nonlinear_or_quality_claim=True))
    subset=get('old_subset');intrinsic={2*row['index']+1 for row in expanded['primitive_rows'] if row['family'] in ('MSE','amplitude_energy','transition_energy') and D(row['lower_exact'])==0};kept=sorted(set(range(11970))-intrinsic)
    c.require(len(intrinsic)==2884 and len(kept)==9086 and kept==subset['retained_side_indices'],'Same original uniform screen side classification; no new exclusion')
    for oldkey,subsetkey in [('native173_original_direct_guards','all_original_native173_guards'),('canonical42_original_direct_guards','all_original42_guards'),('original1440_floor_links','original1440_floor_links'),('existential_obligations','original7_existential_obligations'),('retained_two_local_targets','original_two_stronger_local_targets')]:c.require(expanded[oldkey]==subset[subsetkey],'All unchanged gates,floors,ORs and targets')
    c.require(len(expanded['original1440_floor_links'])==1440 and len(expanded['existential_obligations'])==7 and sum(len(row['candidate_primitive_indices']) for row in expanded['existential_obligations'])==13680,'All original floor links and every OR alternative')
    expanded_subset=dict(subset,status='PREPARED_SAME_UNIFORM9086_SCREEN_IN21_DIRECTIONS_NOT_SOLVED',original_model_binding=model_binding,original_arrays_binding=arrays_binding,original_subset_binding=plan['inputs']['old_subset']['binding'],coefficient_count=21,no_new_side_exclusion=True)
    subset_binding=save('prospective_retained9086_inputs21_v1.json',expanded_subset)
    solver=get('old_solver_plan')
    future=save('next_CPU_retained9086_feasibility21_scope_v1.json',dict(status='PREPARED_FUTURE_CPU_SCREEN21_ONLY_NO_SOLVER_RUN',model_binding=model_binding,arrays_binding=arrays_binding,subset_binding=subset_binding,original_solver_plan_binding=plan['inputs']['old_solver_plan']['binding'],coefficient_count=21,retained_sides=9086,full_original_sides_retained_in_model=11970,worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,maximum_LP_calls=2,per_LP_seconds=25,solver_method=solver['solver_method'],solver_options=solver['solver_options'],scientific_tolerance=0,automatic_retries=0,
        scope='Assess only the same prior uniform9086-side retained screen, now in21 actual directions. Zero objective/free coefficients, same original bounds, positive power-of-two row scaling only. Preserve all11970 sides in the complete model and all original native/floor/upper/OR obligations. At returned coefficients, independently check exact retained residuals and all7 OR groups/13680 alternatives; count negative energy predictions as diagnostics, not restored physical values. Retained feasibility never establishes full squared/nonlinear feasibility. If solver says infeasible, at most one optional dual LP with one exact rational reconstruction; support at most22 for21 coefficients, no pruning/search/retry or further LP. Floating infeasibility alone remains uncertified. No parameter point/direction, GPU/network/AD, radius/margin/witness search, update or training.',
        dimension_review_required='The old E397 exact screen review hardcodes20 and the old support limit21. The new executor must explicitly check21 columns and allow at most22 support terms, and must test against real serialized matrix rows before a solve.',solver_executor_ready=False,new_solves_this_turn=0,new_GPU_calls=0,new_AD_calls=0,new_parameter_points=0,new_updates=0,training_authorized=False,no_automatic_followup=True))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();binding=save('CPU_review_v1.json',dict(status='COMPLETE_E409_AFFINE21_CONSOLIDATION_NO_SOLVE',model_binding=model_binding,arrays_binding=arrays_binding,certificate_replay_binding=certificate_binding,subset_binding=subset_binding,next_CPU_scope_binding=future,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,native_shape=[173,21],primitive_shape=[5985,21],conjunctive_shape=[11970,21],original20_coefficient_bits_preserved=True,original_bounds_RHS_and_all_guards_unchanged=True,original_floor_links=1440,OR_groups=7,OR_alternatives=13680,old_specific_certificate_new_entry=float(exact[20]),full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_solves=0,new_parameter_points=0,new_updates=0,training_authorized=False,original_quality='147/173',feasibility_status='NOT_ASSESSED'))
    print(json.dumps(dict(status='COMPLETE_E409_AFFINE21_CONSOLIDATION_NO_SOLVE',binding=binding)),flush=True)

def run():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One accepted consolidation run,no retry');nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,automatic_retries=0))
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[]
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'CPU parent110/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(row['rss_bytes'] for row in members.values())<2<<30,'One CPU process2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E409_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_review_v1.json')['status']=='COMPLETE_E409_AFFINE21_CONSOLIDATION_NO_SOLVE','Complete21 consolidation')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    binding=save('CPU_outcome_v1.json',dict(status='PASS_E409_CONSOLIDATION_AND_RESOURCES_CLOSED' if not errors else 'STOP_E409_CONSOLIDATION_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,new_solves=0,new_GPU_calls=0))
    print(json.dumps(dict(binding=binding,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
