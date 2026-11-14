# coding: utf-8
"""Prepared after E457 STOP: narrow existing-point analytic geometry, NumPy/SciPy only."""
from pathlib import Path
from fractions import Fraction as F
import json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/prepare_e458_span_left_arm_v1.py'
NS='logs/e458_span_left_arm_factor_20261019';OUT=ROOT/NS
SCOPE='logs/e457_left_arm_centered_factor_20261019/next_CPU_span_only_factor_execution_scope_v1.json'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded span artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def pair_response(np,Rotation,y,v,mean,std):
    """Same right-Jacobian Exp/Log formulas, only10x4 rotations and100x4 pairs."""
    ids=[25,26,27,28];scale=np.maximum(std.astype(np.float64),.01)
    a=(y[...,:141]*scale+mean).reshape(60,47,3)[50:60,ids].copy()
    da=(v[...,:141]*scale).reshape(60,47,3)[50:60,ids].copy()
    R=Rotation.from_rotvec(a.reshape(-1,3)).as_matrix().reshape(10,4,3,3)
    theta=np.linalg.norm(a,axis=-1);t2=theta*theta;small=theta<1e-4;A=np.empty_like(theta);B=np.empty_like(theta)
    A[small]=.5-t2[small]/24+t2[small]**2/720-t2[small]**3/40320
    B[small]=1/6-t2[small]/120+t2[small]**2/5040-t2[small]**3/362880
    A[~small]=(1-np.cos(theta[~small]))/t2[~small]
    B[~small]=(theta[~small]-np.sin(theta[~small]))/theta[~small]**3
    body=da-A[...,None]*np.cross(a,da)+B[...,None]*np.cross(a,np.cross(a,da))
    S=np.swapaxes(R[:,None],-1,-2)@R[None,:]
    w=Rotation.from_matrix(S.reshape(-1,3,3)).as_rotvec().reshape(10,10,4,3)
    angle=np.linalg.norm(w,axis=-1);margin=float((np.pi-angle).min());c.require(margin>1e-8,'Original analytic principal-log domain')
    eta=body[None,:]-(np.swapaxes(S,-1,-2)@body[:,None,...,None])[...,0]
    t2=angle*angle;small=angle<1e-4;C=np.empty_like(angle)
    C[small]=1/12+t2[small]/720+t2[small]**2/30240+t2[small]**3/1209600
    C[~small]=(1-.5*angle[~small]/np.tan(.5*angle[~small]))/t2[~small]
    dw=eta+.5*np.cross(w,eta)+C[...,None]*np.cross(w,np.cross(w,eta))
    return w.reshape(-1).copy(),dw.reshape(-1).copy(),margin

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');scope=read(SCOPE);prior=read(scope['original_physical_plan_binding']['path']);token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E458_NONCE')==token['nonce'],'Owned span-only worker')
    trace=(OUT/'worker_stage_trace_v1.jsonl').open('xb')
    def mark(stage,**details):
        trace.write((json.dumps(dict(stage=stage,seconds=time.monotonic()-began,**details),sort_keys=True)+'\n').encode('utf8'));trace.flush();os.fsync(trace.fileno())
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter-map/checkpoint opens')
        if event=='subprocess.Popen':
            mark('UNEXPECTED_SUBPROCESS_REQUEST_BLOCKED',executable_basename=os.path.basename(os.fsdecode(args[0])));raise RuntimeError('One-worker scope blocks subprocess creation')
    sys.addaudithook(audit);mark('STDLIB_ONLY_STARTED')
    from assets.worker_platform_cache_e390_v1 import install
    install(read(prior['platform_binding']['path'])['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    mark('NUMPY_IMPORTED')
    from scipy.spatial.transform import Rotation
    mark('SCIPY_ROTATION_IMPORTED');process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began<180,'SPAN_WORKER_WALL_TIME_LIMIT')
        c.require(peak<2<<30,'SPAN_WORKER_RSS_LIMIT')
        c.require(not (OUT/'STOP.json').exists(),'SPAN_EXPLICIT_STOP')
        c.require(not any(k.split('.')[0] in ('torch','models','trainers') for k in sys.modules),'No Torch/network/trainer imports')
        c.require(sum(v.stat().st_size for v in OUT.iterdir() if v.is_file())<32<<20,'Span output32MiB')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    with np.load(ROOT/prior['inputs']['bank']['binding']['path'],allow_pickle=False) as bank:mean=bank['aa_mean'].copy();std=bank['aa_std'].copy()
    raw_anchor=archive(prior['inputs']['anchor_raw']['binding']['path']);archived={k[len('fixed_candidate_'):]:v for k,v in raw_anchor.items() if k.startswith('fixed_candidate_')};anchor=archived['committed']
    proxy=archive(scope['saved_proxy_binding']['path'])['output_proxy_committed'];readbacks=archive(scope['residual_readbacks_binding']['path']);b=readbacks['saved_proxy'];center=read(scope['coefficient_binding']['path'])['coefficients']
    with np.load(ROOT/scope['existing69_factor_binding']['path'],allow_pickle=False) as f:old_a=f['anchor_residual_44'].copy();old_J=f['residual_jacobian_44'].copy()
    c.require(old_a.shape==b.shape==(1200,) and old_J.shape==(1200,23) and len(center)==23,'Existing original center/factor layout')
    from assets.saved_output_proxy_e433_v1 import validate_capture
    mark('INPUTS_READY',rss_bytes=process.memory_info().rss);columns=[];checks=[];minimum_pi=math.inf
    for j,entry in enumerate(prior['captures']):
        budget();c.require(entry['index']==j,'Original23 output direction order')
        for key in ('capture','report','protocol'):c.verify(entry[key],budget)
        tangent=validate_capture(np,archive(entry['capture']['binding']['path']),archived,c.require)
        at_anchor,anchor_column,unused=pair_response(np,Rotation,anchor,tangent,mean,std)
        primal,column,margin=pair_response(np,Rotation,proxy,tangent,mean,std)
        primal_limit=64*np.finfo(np.float64).eps*(1+np.abs(primal));anchor_limit=256*np.finfo(np.float64).eps*(1+np.abs(old_J[:,j]))
        c.require(np.all(np.abs(at_anchor-old_a)<=64*np.finfo(np.float64).eps*(1+np.abs(old_a))),'Span-only original anchor residual parity')
        c.require(np.all(np.abs(anchor_column-old_J[:,j])<=anchor_limit),'All original1200x23 archived anchor derivative coordinates independently validate narrowed formula')
        c.require(np.all(np.abs(primal-b)<=primal_limit) and np.isfinite(column).all(),'Stored current physical residual parity and finite derivative')
        columns.append(column);minimum_pi=min(minimum_pi,margin)
        checks.append(dict(direction_index=j,anchor_J_max_abs_error=float(np.abs(anchor_column-old_J[:,j]).max()),anchor_J_max_error_over_arithmetic_limit=float((np.abs(anchor_column-old_J[:,j])/anchor_limit).max()),center_primal_max_abs_error=float(np.abs(primal-b).max()),analytic_energy_slope=2*math.fsum(float(u)*float(v) for u,v in zip(b,column))/400,residual_derivative_Linf=float(np.abs(column).max())))
        mark('DIRECTION_READBACK_COMPLETE',direction_index=j,rss_bytes=process.memory_info().rss)
    c.require(len(columns)==23,'Exactly23 analytic columns at existing center');J=np.stack(columns,axis=1);energy=sum((F(float(v))**2 for v in b),F(0))/400
    with (OUT/'one_centered_left_arm_factor_v1.npz').open('xb') as f:np.savez(f,center_coefficients=np.asarray(center),center_residual=b,current_residual_jacobian=J);f.flush();os.fsync(f.fileno())
    fb=c.snapshot(NS+'/one_centered_left_arm_factor_v1.npz',budget)['binding']
    mb=save('one_centered_left_arm_model_v1.json',dict(status='ONE_CENTERED_PHYSICAL_OUTPUT_FACTOR_ONLY_NO_CORRECTION',primitive_index=44,key='gesture_pairwise_rms_radians/left_arm/50:60',original_side_index=88,factor_binding=fb,center_coefficient_binding=scope['coefficient_binding'],center_output_binding=scope['saved_proxy_binding'],normalization_denominator=400,residual_coordinates=1200,coefficient_columns=23,definition='E(c)=sum_k[b_k+sum_j G_kj*(c_j-c_center_j)]^2/400',current_exact_residual_energy=dict(numerator=str(energy.numerator),denominator=str(energy.denominator),float_diagnostic=float(energy)),center_remains_rejected=True,original_remaining82_factors_and_all_bounds_unchanged=True,no_real_network_parameter_derivative_or_admission=True))
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    budget();mark('FACTOR_PREPARED_NO_NEW_POINT',rss_bytes=process.memory_info().rss);trace.close()
    save('CPU_review_v1.json',dict(status='PASS_E458_SPAN_ONLY_CENTERED_FACTOR',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,factor_binding=fb,model_binding=mb,analytic_direction_checks=checks,minimum_endpoint_pi_margin=minimum_pi,anchor_J_coordinate_checks=27600,new_centered_residual_models=1,new_coefficients=0,new_directions=0,new_proxy_points=0,new_parameter_points=0,new_solver_calls=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,Torch_imported=False,parameter_map_open_attempts=attempts,real_quality='147/173_NOT_REEVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'One fresh span-only future attempt');scope=read(SCOPE);prior=read(scope['original_physical_plan_binding']['path']);old_plan=read(scope['stopped_plan_binding']['path'])
    from assets.finalize_e431_screen23_v1 import closed
    stopped=read(scope['stopped_outcome_binding']['path']);c.require(stopped['status']=='STOP_E457_NO_AUTOMATIC_RETRY' and closed(stopped['owned_cleanup']),'Original E457 stop/resources preserved')
    for key,b in scope.items():
        if key.endswith('_binding'):c.require(c.snapshot(b['path'])['binding']==b,'Frozen span-only scope binding')
    for snap in old_plan['inputs']+old_plan['sources']+old_plan['protected']:c.verify(snap)
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_ONE_SPAN_ONLY_CENTERED_FACTOR_NO_SOLVE',inputs=old_plan['inputs']+[c.snapshot(SCOPE)]+[c.snapshot(b['path']) for key,b in scope.items() if key.endswith('_binding')],sources=old_plan['sources']+[c.snapshot(SOURCE)],protected=old_plan['protected'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,output_bytes=32<<20,automatic_retries=0,new_coefficients=0,new_proxy_points=0,new_GPU_calls=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic();observations=dict(peak_member_count=0,peak_RSS_bytes=0,last_members={},violated_predicate=None)
    def budget():
        c.require(time.monotonic()-began<210,'SPAN_PARENT_WALL_TIME_LIMIT');c.require(not (OUT/'STOP.json').exists(),'SPAN_PARENT_EXPLICIT_STOP')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());observations.update(peak_member_count=max(observations['peak_member_count'],len(members)),peak_RSS_bytes=max(observations['peak_RSS_bytes'],rss),last_members=members)
            if len(members)>1:observations['violated_predicate']='MEMBER_COUNT';raise RuntimeError('SPAN_PARENT_MEMBER_COUNT_LIMIT')
            if rss>=2<<30:observations['violated_predicate']='RSS_BYTES';raise RuntimeError('SPAN_PARENT_RSS_LIMIT')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E458_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'One span-only centered factor completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Span-only native resources closed')
    result=dict(status='PASS_E458_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E458_NO_AUTOMATIC_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,parent_resource_observations=observations);save('CPU_outcome_v1.json',result);print(json.dumps(dict(status=result['status'],errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
