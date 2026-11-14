# coding: utf-8
"""Prepared, NOT run by E451: one directed binary64 floor repair, no optimizer."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e451_exact_boundary_v1 as preparation
from assets.finalize_e400_composite_output_v1 import arrays
from assets.mixed83_replay_e445_v1 import exact83
c=preparation.c;SOURCE='assets/execute_e452_one_coordinate_floor_v1.py'
NS='logs/e452_one_coordinate_floor_20261019';OUT=ROOT/NS
SCOPE=preparation.NS+'/next_one_CPU_boundary_repair_execution_scope_v1.json'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
class Matrix:
    def __init__(self,shape,flat):self.shape=shape;self.flat=flat
    def __getitem__(self,index):return self.flat[index[0]*self.shape[1]+index[1]]

def construct_once(model,A,original,checkpoint,sigma,coordinate):
    """Single exact rational threshold and at most one adjacent-float rounding."""
    i=4313;row=model['primitive_rows'][i];j=coordinate
    c.require(row['key']=='raw_face/27/11' and j==1,'Frozen named affine lower guard/coordinate')
    a=F(float(A[i,j]));s=F(sigma);lower=F(D(row['lower_exact']))
    fixed=F(row['base'])+sum((F(float(A[i,k]))*F(original[k]) for k in range(23) if k!=j),F(0))
    c.require(a!=0 and fixed+a*F(original[j])<lower,'Original nonzero-response floor debt')
    threshold=(lower-fixed)/(a*s);z=float(threshold);rounded_adjacent=False
    if fixed+a*s*F(z)<lower:
        z=math.nextafter(z,math.inf if a>0 else -math.inf);rounded_adjacent=True
    c.require(math.isfinite(z) and fixed+a*s*F(z)>=lower,'Directed binary64 conversion respects unchanged exact lower bound')
    inward=math.nextafter(z,-math.inf if a>0 else math.inf)
    c.require(fixed+a*s*F(inward)<lower,'Adjacent binary64 value toward the original infeasible point still fails')
    zs=list(checkpoint);zs[j]=z;candidate=[float(v)*sigma for v in zs]
    c.require(all(F(v)==F(t)*s for v,t in zip(candidate,zs)),'Exact original binary coefficient units')
    c.require([k for k in range(23) if candidate[k]!=original[k]]==[j],'Exactly one changed coefficient, no correction scan')
    return candidate,dict(coordinate_index=j,original_z=checkpoint[j],new_z=z,threshold_z_exact=preparation.fraction(threshold),adjacent_rounding_used=rounded_adjacent,coefficient_changes=1,exact_remaining_floor_slack=preparation.fraction(fixed+a*F(candidate[j])-lower),margin_added=0,bound_relaxed=False,solver_calls=0)

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json');scope=read(SCOPE)
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E452_NONCE')==token['nonce'],'Original owned repair worker')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter-map/checkpoint opens')
    sys.addaudithook(audit);sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.framework_free();c.require(time.monotonic()-began<180 and peak<2<<30 and not (OUT/'STOP.json').exists(),'Repair CPU180sec/2GiB/STOP')
        c.require(not any(k.split('.')[0] in ('scipy','torch') for k in sys.modules),'No solver/AD imports')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    model=read(scope['original_full_model_binding']['path']);partial=read(scope['actual83_model_binding']['path'])
    flat=arrays(scope['original_full_arrays_binding']['path'])['primitive_response'];A=Matrix(flat[0],flat[1]);factors={}
    for key in ('existing69_factor_binding','new14_factor_binding'):
        bank=arrays(scope[key]['path']);c.require(not set(bank)&set(factors),'Disjoint factor archives')
        for name,(shape,values,dtype) in bank.items():factors[name]=Matrix(shape,values) if len(shape)==2 else values
    old=read(scope['selected_solver_outcome_binding']['path']);cp=read(scope['selected_checkpoint_binding']['path'])['record'];scale=arrays(scope['original_scale_arrays_binding']['path']);sigma=float(scale['single_binary_coefficient_scale'][1][0])
    c.require(old['selected_z']==cp['z'] and old['selected_coefficients']==[v*sigma for v in cp['z']],'Immutable original point')
    save('one_construction_started_v1.json',dict(attempt=1,coordinate_index=scope['coordinate_index'],new_solver_calls=0))
    candidate,construction=construct_once(model,A,old['selected_coefficients'],cp['z'],sigma,scope['coordinate_index'])
    cb=save('one_candidate_coefficients_v1.json',dict(status='UNADMITTED_SINGLE_COORDINATE_CANDIDATE',coefficients=candidate,construction=construction,real_parameter_point=False))
    exact=exact83(model,A,partial['rows'],factors,candidate,budget,c.require);exact['coefficients']=candidate
    eb=save('one_candidate_exact83_review_v1.json',exact)
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E452_ONE_REPAIR_AND_EXACT_REVIEW_COMPLETED',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,candidate_binding=cb,exact_review_binding=eb,exact_mixed_surrogate_passed=exact['exact_mixed_surrogate_passed'],exact_failed_sides=len(exact['violations']),passed_native173=exact['passed_surrogate_native173'],passed_canonical42=exact['passed_surrogate_canonical42'],passed_floor1440=exact['passed_exact_floor1440'],OR_groups_passed=sum(g['passed'] for g in exact['all_OR_groups']),new_coefficients=1,changed_coefficient_count=1,new_solver_calls=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,parameter_map_open_attempts=attempts,automatic_retries=0,real_quality='147/173_NOT_REEVALUATED',real_parameter_admitted=False))

def run():
    c.framework_free();c.require(not OUT.exists(),'Single fresh E452 attempt');scope=read(SCOPE);old=preparation.load('CPU_plan_v1.json')
    from assets.finalize_e431_screen23_v1 import closed
    outcome=preparation.load('CPU_outcome_v1.json');c.require(not outcome['errors'] and closed(outcome['owned_cleanup']),'Original read-only audit closed')
    for snap in old['inputs']+old['sources']+old['protected']:c.verify(snap)
    for key,b in scope.items():
        if key.endswith('_binding'):c.require(c.snapshot(b['path'])['binding']==b,'Prepared immutable repair binding')
    c.require(scope['new_coefficients']==1 and scope['coordinate_index']==1 and scope['new_solver_calls']==0 and scope['automatic_retries']==0,'Exactly one frozen coordinate repair')
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_E452_ONE_DIRECTED_COORDINATE_REPAIR',inputs=old['inputs']+[c.snapshot(SCOPE),c.snapshot(preparation.NS+'/CPU_review_v1.json')],sources=old['sources']+[c.snapshot(SOURCE),c.snapshot('assets/mixed83_replay_e445_v1.py'),c.snapshot('assets/correction_problem_e438_v1.py')],protected=old['protected'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,automatic_retries=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<210 and not (OUT/'STOP.json').exists(),'Repair parent210sec/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(v['rss_bytes'] for v in members.values())<2<<30,'Single repair CPU2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E452_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'One repair and full exact review completed, regardless of candidate passage')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Repair resources closed')
    result=dict(status='PASS_E452_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E452_NO_AUTOMATIC_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began);save('CPU_outcome_v1.json',result)
    print(json.dumps(dict(status=result['status'],errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
