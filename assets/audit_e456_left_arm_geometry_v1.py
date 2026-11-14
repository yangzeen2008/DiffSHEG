# coding: utf-8
"""Read-only residual identity at existing anchor/proxy; no differentiation."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/audit_e456_left_arm_geometry_v1.py'
NS='logs/e456_left_arm_geometry_audit_20261019';OUT=ROOT/NS
PRIOR='logs/e455_existing_physical_proxy_review_20261019'
SCOPE=PRIOR+'/next_CPU_left_arm_geometry_gap_audit_scope_v1.json'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded geometry artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator),float_diagnostic=float(v))

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');scope=read(SCOPE);physical_plan=read(scope['original_physical_plan_binding']['path']);token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E456_NONCE')==token['nonce'],'Original owned read-only geometry worker')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter maps/checkpoints')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(physical_plan['platform_binding']['path'])['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    from scipy.spatial.transform import Rotation
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began<180 and peak<2<<30 and not (OUT/'STOP.json').exists(),'Geometry CPU180sec/2GiB/STOP')
        c.require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'No network/trainer/CUDA')
        c.require(sum(v.stat().st_size for v in OUT.iterdir() if v.is_file())<32<<20,'Output32MiB')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    get=lambda key:read(physical_plan['inputs'][key]['binding']['path'])
    bank=archive(physical_plan['inputs']['bank']['binding']['path']);anchor=archive(physical_plan['inputs']['anchor_raw']['binding']['path'])['fixed_candidate_committed'];saved=archive(scope['saved_proxy_binding']['path']);c.require(list(saved)==['output_proxy_committed'],'One saved output only');proxy=saved['output_proxy_committed']
    c.require(proxy.shape==anchor.shape==(1,60,192) and proxy.dtype==anchor.dtype==np.float64 and np.isfinite(proxy).all(),'Unchanged stored Float64 output and anchor')
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(get('original_protocol'),budget)
    from utils.rollout_objectives import _physical,_rotation_log,_groups,CANONICAL_SPINE_NECK_141_JOINTS
    groups,unused=_groups(CANONICAL_SPINE_NECK_141_JOINTS);ids=groups['left_arm'];model=get('model');row=model['primitive_rows'][44];partial=read(scope['actual83_model_binding']['path']);factor_meta=[r for r in partial['rows'] if r['primitive_index']==44][0]
    c.require(row['key']=='gesture_pairwise_rms_radians/left_arm/50:60' and factor_meta['kind']=='SO3_residual_Gauss_Newton_only' and len(ids)==4 and factor_meta['normalization_denominator']==400 and factor_meta['residual_coordinates']==1200,'Same10x10 ordered frame pairs,4 joints,3 rotation coordinates; N400, not1200')
    factor=archive(scope['existing69_factor_binding']['path']);a=factor['anchor_residual_44'];J=factor['residual_jacobian_44'];coefficients=read(scope['coefficient_binding']['path'])['coefficients'];c.require(a.shape==(1200,) and J.shape==(1200,23),'Original factor layout')
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    residuals={};parity=[];pi_margins={}
    for label,y in [('anchor',anchor),('saved_proxy',proxy)]:
        budget()
        with torch.no_grad():
            R,unused=_physical(torch.from_numpy(y),**stats);rr=R[:,50:60];pairs=_rotation_log(rr[:,:,None].transpose(-1,-2)@rr[:,None,:]).numpy()[0].copy();r=pairs[...,ids,:].reshape(-1).copy()
        aa=(y[...,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(60,47,3)
        independent_R=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(60,47,3,3)[50:60]
        S=np.swapaxes(independent_R[:,None],-1,-2)@independent_R[None,:]
        scipy_pairs=Rotation.from_matrix(S.reshape(-1,3,3)).as_rotvec().reshape(10,10,47,3);independent=scipy_pairs[...,ids,:].reshape(-1).copy()
        delta=np.abs(r-independent);limit=64*np.finfo(np.float64).eps*(1+np.abs(independent));c.require(np.all(delta<=limit),'All1200 Torch/SciPy residual coordinate parity; arithmetic check only')
        c.require(np.array_equal(pairs[np.arange(10),np.arange(10)][:,ids],np.zeros((10,4,3))),'Original ordered pairs include diagonal zero residuals')
        pi_margins[label]=float(np.pi-np.linalg.norm(scipy_pairs[...,ids,:],axis=-1).max());c.require(pi_margins[label]>1e-8,'Both saved endpoints away from principal-log pi cut; no path claim')
        residuals[label]=r;residuals[label+'_scipy']=independent
        parity.append(dict(point=label,coordinates=1200,maximum_abs_coordinate_error=float(delta.max()),maximum_error_over_arithmetic_limit=float((delta/limit).max()),normalization_denominator=400,Torch_energy=math.fsum(float(v)*float(v) for v in r)/400,scipy_energy=math.fsum(float(v)*float(v) for v in independent)/400))
    c.require(residuals['anchor'].tobytes()==a.tobytes(),'All1200 stored anchor residuals bit-identical, same order/sign/layout')
    old=read(scope['physical_details_binding']['path']);physical_value=old['all5985_primitive_comparisons'][44]['physical_output_proxy_value'];old_native=old['original_evaluator_diagnostics'];gap=read(scope['local_vs_physical_gap_binding']['path'])
    c.require(abs(parity[0]['Torch_energy']-row['base'])<=1e-10+1e-9*abs(row['base']) and abs(parity[1]['Torch_energy']-physical_value)<=1e-10+1e-9*abs(physical_value),'Original scalar numerical parity gates, never scientific bound relaxation')
    xf=[F(v) for v in coefficients];cross=square=local=actual_residual=F(0);errors=[];local_float=[]
    for k,(base,observed) in enumerate(zip(a,residuals['saved_proxy'])):
        if k%128==0:budget()
        predicted=F(float(base))+sum((F(float(J[k,j]))*xf[j] for j in range(23)),F(0));actual=F(float(observed));error=actual-predicted
        cross+=2*predicted*error;square+=error*error;local+=predicted*predicted;actual_residual+=actual*actual;errors.append(float(error));local_float.append(float(predicted))
    cross/=400;square/=400;local/=400;actual_residual/=400;reduction=F(physical_value)-actual_residual;observed_gap=F(physical_value)-local;upper=F(D(row['upper_exact']))
    c.require(observed_gap==cross+square+reduction and local<=upper<F(physical_value),'Exact same-point residual-error identity and local-pass/physical-fail decisions')
    c.require(pack(local)==gap['local_energy_exact'] and pack(observed_gap)==gap['physical_minus_local_energy_exact'],'Existing E455 energy-gap fractions independently reproduced')
    guard=next(r for r in model['native173_original_direct_guards'] if r['metric']==row['lineage']['native']);target=guard['target_amplitude'];anchor_amp=math.sqrt(parity[0]['Torch_energy']);proxy_amp=math.sqrt(parity[1]['Torch_energy']);sign=lambda x:int(x>target)-int(x<target)
    from assets.current28_native_gate_e375_v1 import evaluate
    from assets.saved_output_proxy_e433_v1 import primitive_values,review_primitive_values
    baseline=archive(physical_plan['inputs']['raw_B1']['binding']['path'])['ordinary_B1']
    with torch.no_grad():
        current=evaluate(np,torch,bank,dict(anchor_E346=anchor,fixed_candidate=proxy,baseline_B1=baseline),get('quality_reference')['metrics'],get('quality_requirements'),get('full_floors'),get('native_intervals'),get('finite_contract'),get('quality_coverage'),budget,c.require)
        values=primitive_values(np,torch,proxy,bank,model,current['profiles']['fixed_candidate'],budget,c.require)
    physical=review_primitive_values(values,model)
    c.require(current==old_native and physical==old['physical_primitive_diagnostics'] and all(float(v).hex()==float(r['physical_output_proxy_value']).hex() for v,r in zip(values,old['all5985_primitive_comparisons'])),'All saved native173/42/1440/7OR and5985 physical values reproduced exactly')
    with (OUT/'same_point_left_arm_residual_readbacks_v1.npz').open('xb') as f:
        np.savez(f,**residuals,old_local_model_residual=np.asarray(local_float),observed_residual_prediction_error=np.asarray(errors));f.flush();os.fsync(f.fileno())
    raw_binding=c.snapshot(NS+'/same_point_left_arm_residual_readbacks_v1.npz',budget)['binding']
    identity=save('exact_residual_error_identity_and_layout_v1.json',dict(status='PASS_SAME_POINT_GEOMETRIC_RESIDUAL_ERROR_IDENTITY',primitive_index=44,key=row['key'],original_side_index=88,original_left_arm_joint_indices=[int(i) for i in ids],pair_layout=[10,10,4,3],normalization_denominator=400,residual_coordinates=1200,anchor_factor_all1200_bytes_equal=True,Torch_SciPy_endpoint_parity=parity,principal_log_pi_endpoint_margins=pi_margins,no_continuous_path_branch_claim=True,anchor_amplitude=anchor_amp,saved_proxy_amplitude=proxy_amp,target_amplitude=target,anchor_absolute_error_sign=sign(anchor_amp),proxy_absolute_error_sign=sign(proxy_amp),absolute_error_endpoint_branch_changed=sign(anchor_amp)!=sign(proxy_amp),local_energy_exact=pack(local),actual_residual_energy_exact=pack(actual_residual),native_physical_energy_exact_binary=pack(F(physical_value)),local_upper_slack_exact=pack(upper-local),physical_upper_excess_exact=pack(F(physical_value)-upper),physical_minus_local_energy_exact=pack(observed_gap),twice_model_residual_dot_prediction_error_exact=pack(cross),residual_prediction_error_squared_exact=pack(square),physical_energy_reduction_rounding_shift_exact=pack(reduction),exact_identity='E_physical-E_local = 2<s,e>/400 + <e,e>/400 + reduction_rounding_shift; s=r_anchor+J_anchor*c, e=r_physical-s',residual_prediction_error_Linf=max(abs(v) for v in errors),raw_readbacks_binding=raw_binding,scientific_tolerance=0,not_real_network_or_parameter_nonlinearity_measurement=True,no_unique_global_cause_claim=True))
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E456_READ_ONLY_LEFT_ARM_GEOMETRY_AUDIT',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,identity_binding=identity,raw_residual_binding=raw_binding,all1200_anchor_residuals_bit_equal=True,endpoint_coordinate_parity_checks=2400,full5985_physical_values_bit_equal=True,full173_native_review_exactly_reproduced=True,passed_native173=172,passed_canonical42=41,passed_floor1440=1440,physical_failed_sides=1,OR_groups_passed=7,physical_proxy_accepted=False,parameter_map_open_attempts=attempts,new_coefficients=0,new_directions=0,new_output_proxy_points=0,new_parameter_points=0,new_solver_calls=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,real_quality='147/173_NOT_REEVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh read-only geometry audit');scope=read(SCOPE);prior=read(scope['original_physical_plan_binding']['path'])
    from assets.finalize_e431_screen23_v1 import closed
    result=read(scope['physical_outcome_binding']['path']);c.require(not result['errors'] and closed(result['owned_cleanup']),'Physical review worker/resources closed')
    for key,b in scope.items():
        if key.endswith('_binding'):c.require(c.snapshot(b['path'])['binding']==b,'Frozen same-point geometry scope')
    inputs=[c.snapshot(SCOPE)]+[c.snapshot(b['path']) for key,b in scope.items() if key.endswith('_binding')]+list(prior['inputs'].values())
    for snap in inputs+prior['sources']+prior['protected']:c.verify(snap)
    tree=ast.parse((ROOT/SOURCE).read_bytes());c.require(not any(isinstance(n,ast.Call) and ((isinstance(n.func,ast.Name) and n.func.id in ('fixed_proxy','linprog','minimize','scipy_geometry')) or (isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','make_dual','dual_level','step','linprog','minimize','solve','lstsq'))) for n in ast.walk(tree)),'Value-only audit, no constructor/derivative/solve path')
    compile((ROOT/SOURCE).read_bytes(),SOURCE,'exec')
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_E456_SAME_POINT_VALUE_ONLY_GEOMETRY_AUDIT',inputs=inputs,sources=prior['sources']+[c.snapshot(SOURCE)],protected=prior['protected'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,output_bytes=32<<20,new_coefficients=0,new_proxy_points=0,new_GPU_calls=0,new_AD_calls=0,automatic_retries=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<210 and not (OUT/'STOP.json').exists(),'Geometry parent210sec/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(v['rss_bytes'] for v in members.values())<2<<30,'One geometry CPU2GiB worker')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E456_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Read-only geometry audit completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Geometry native resources closed')
    result=dict(status='PASS_E456_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E456_NO_AUTOMATIC_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began);save('CPU_outcome_v1.json',result);print(json.dumps(dict(status=result['status'],errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
