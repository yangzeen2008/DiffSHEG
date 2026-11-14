# coding: utf-8
"""Prepared in E456 only: one centered physical-output residual Jacobian, no solve."""
from pathlib import Path
from fractions import Fraction as F
import json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/prepare_e457_recenter_left_arm_v1.py'
NS='logs/e457_left_arm_centered_factor_20261019';OUT=ROOT/NS
SCOPE='logs/e456_left_arm_geometry_audit_20261019/next_CPU_one_row_centered_geometry_factor_scope_v1.json'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded centered-factor JSON')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');scope=read(SCOPE);prior=read(scope['original_physical_plan_binding']['path']);token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E457_NONCE')==token['nonce'],'Original owned centered-factor worker')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter-map/checkpoint opens')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(prior['platform_binding']['path'])['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    from scipy.spatial.transform import Rotation
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began<180 and peak<2<<30 and not (OUT/'STOP.json').exists(),'Centered-factor CPU180sec/2GiB/STOP')
        c.require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'No network/trainer/CUDA')
        c.require(sum(v.stat().st_size for v in OUT.iterdir() if v.is_file())<32<<20,'Output32MiB')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    bank=archive(prior['inputs']['bank']['binding']['path']);raw_anchor=archive(prior['inputs']['anchor_raw']['binding']['path']);archived={k[len('fixed_candidate_'):]:v for k,v in raw_anchor.items() if k.startswith('fixed_candidate_')}
    proxy=archive(scope['saved_proxy_binding']['path'])['output_proxy_committed'];truth=bank['gt_normalized'][0,:60][None].astype(np.float64);candidate=read(scope['coefficient_binding']['path']);center=candidate['coefficients'];raw=archive(scope['residual_readbacks_binding']['path']);b=raw['saved_proxy'];c.require(b.shape==(1200,) and proxy.shape==(1,60,192) and len(center)==23,'Existing one saved point and1200 residuals')
    from utils.rollout_objectives import _physical,_rotation_log,_groups,CANONICAL_SPINE_NECK_141_JOINTS
    from assets.saved_output_proxy_e433_v1 import validate_capture
    from assets.saved_direction_protection_e383_v2 import scipy_geometry
    groups,unused=_groups(CANONICAL_SPINE_NECK_141_JOINTS);ids=groups['left_arm'];columns=[];checks=[];minimum_pi=math.inf
    with torch.no_grad():
        R,unused=_physical(torch.from_numpy(proxy),mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std']);rr=R[:,50:60];actual=_rotation_log(rr[:,:,None].transpose(-1,-2)@rr[:,None,:]).numpy()[0][...,ids,:].reshape(-1).copy()
    c.require(actual.tobytes()==b.tobytes(),'Same center residual bits; no intercept refit')
    for j,entry in enumerate(prior['captures']):
        budget();c.require(entry['index']==j,'Original23 capture order')
        for key in ('capture','report','protocol'):c.verify(entry[key],budget)
        tangent=validate_capture(np,archive(entry['capture']['binding']['path']),archived,c.require)
        geometry=scipy_geometry(np,Rotation,proxy,tangent,truth,bank,budget,c.require)
        primal,directional=geometry['pairs']['50:60'];value=primal[...,ids,:].reshape(-1);column=directional[...,ids,:].reshape(-1).copy();limit=64*np.finfo(np.float64).eps*(1+np.abs(value));c.require(np.all(np.abs(value-b)<=limit),'Original current-point SciPy/Torch primal parity, arithmetic only')
        c.require(column.shape==(1200,) and np.isfinite(column).all(),'Complete finite analytic centered residual derivative')
        diagonal=directional[np.arange(10),np.arange(10)][:,ids];c.require(np.max(np.abs(diagonal))<=64*np.finfo(np.float64).eps*(1+float(np.abs(column).max())),'Diagonal pair derivative zeros within arithmetic error')
        minimum_pi=min(minimum_pi,geometry['minimum_log_pi_margin']);columns.append(column);checks.append(dict(direction_index=j,raw_capture_binding=entry['capture']['binding'],center_primal_max_abs_error=float(np.abs(value-b).max()),analytic_energy_slope=2*math.fsum(float(u)*float(v) for u,v in zip(b,column))/400,residual_derivative_Linf=float(np.abs(column).max()),diagonal_derivative_max_abs=float(np.abs(diagonal).max())))
    c.require(len(columns)==23,'One failed-row Jacobian with original23 output directions only');J=np.stack(columns,axis=1)
    current_energy=sum((F(float(v))*F(float(v)) for v in b),F(0))/400
    with (OUT/'one_centered_left_arm_residual_factor_v1.npz').open('xb') as f:np.savez(f,center_coefficients=np.asarray(center),center_residual=b,current_residual_jacobian=J);f.flush();os.fsync(f.fileno())
    binding=c.snapshot(NS+'/one_centered_left_arm_residual_factor_v1.npz',budget)['binding']
    model_binding=save('one_centered_left_arm_model_v1.json',dict(status='LOCAL_CENTERED_PHYSICAL_OUTPUT_RESIDUAL_MODEL_ONLY_NO_NEW_POINT',primitive_index=44,key='gesture_pairwise_rms_radians/left_arm/50:60',original_side_index=88,center_coefficient_binding=scope['coefficient_binding'],center_output_binding=scope['saved_proxy_binding'],factor_binding=binding,normalization_denominator=400,residual_coordinates=1200,coefficient_columns=23,definition='E_centered(c)=sum_k[b_k+sum_j G_kj*(c_j-c_center_j)]^2/400',factor_center='existing E452 coefficient vector and saved E454 physical-output proxy',derivative_kind='analytic physical SO3 Exp/Log composed with unchanged saved23 output-JVP columns; no network differentiation',current_exact_residual_energy=dict(numerator=str(current_energy.numerator),denominator=str(current_energy.denominator),float_diagnostic=float(current_energy)),center_remains_rejected=True,remaining82_local_factors_not_modified=True,original_bounds_not_modified=True,no_global_curvature_or_parameter_Gram_claim=True,no_real_network_or_parameter_admission=True))
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E457_ONE_CENTERED_LEFT_ARM_FACTOR_PREPARATION',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,factor_binding=binding,model_binding=model_binding,center_binding=scope['coefficient_binding'],analytic_direction_checks=checks,minimum_endpoint_principal_log_pi_margin=minimum_pi,original23_columns_reused=True,center_residuals_all1200_bit_equal=True,new_centered_residual_models=1,new_coefficients=0,new_directions=0,new_proxy_points=0,new_parameter_points=0,new_solver_calls=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,parameter_map_open_attempts=attempts,real_quality='147/173_NOT_REEVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'One fresh centered-factor preparation only');scope=read(SCOPE);prior=read(scope['original_physical_plan_binding']['path']);parent_plan=read(scope['geometry_plan_binding']['path'])
    from assets.finalize_e431_screen23_v1 import closed
    result=read(scope['geometry_outcome_binding']['path']);c.require(not result['errors'] and closed(result['owned_cleanup']),'Geometry audit closed')
    for key,b in scope.items():
        if key.endswith('_binding'):c.require(c.snapshot(b['path'])['binding']==b,'Prepared one-row scope bindings')
    for snap in parent_plan['inputs']+parent_plan['sources']+parent_plan['protected']:c.verify(snap)
    paths=[SCOPE]+[b['path'] for key,b in scope.items() if key.endswith('_binding')]
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_E457_SINGLE_CENTERED_RESIDUAL_PREPARATION_NO_SOLVE',inputs=parent_plan['inputs']+[c.snapshot(v) for v in paths],sources=parent_plan['sources']+[c.snapshot(SOURCE),c.snapshot('assets/saved_direction_protection_e383_v2.py')],protected=parent_plan['protected'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,output_bytes=32<<20,new_centered_residual_models=1,new_coefficients=0,new_proxy_points=0,new_solver_calls=0,new_GPU_calls=0,new_AD_calls=0,automatic_retries=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<210 and not (OUT/'STOP.json').exists(),'Centered-factor parent210sec/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(v['rss_bytes'] for v in members.values())<2<<30,'One centered-factor worker2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E457_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'One centered residual factor prepared, no candidate or solve')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Centered-factor native resources closed')
    result=dict(status='PASS_E457_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E457_NO_AUTOMATIC_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began);save('CPU_outcome_v1.json',result);print(json.dumps(dict(status=result['status'],errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
