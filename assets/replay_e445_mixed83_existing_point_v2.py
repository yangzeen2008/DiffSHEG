# coding: utf-8
"""One fixed existing vector under83 factors; no solver, new coefficient or output point."""
from pathlib import Path
from decimal import Decimal as D
import ast,collections,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import verify_e444_residual_extension_v1 as prior
c=prior.c;SOURCE='assets/replay_e445_mixed83_existing_point_v2.py';HELPER='assets/mixed83_replay_e445_v1.py'
NS='logs/e445_mixed83_existing_point_replay_v2_20261019';OUT=ROOT/NS
SCOPE=prior.NS+'/next_CPU83_existing_point_replay_scope_v1.json'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded JSON output')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E445_NONCE')==token['nonce'],'Owned read-only endpoint audit')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter or checkpoint opens')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(prior.build.prior.load('platform_metadata_v1.json')['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.require(time.monotonic()-began<180 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU180sec/2GiB/STOP')
        c.require(not any(k.split('.')[0] in ('scipy','torch','models','trainers') for k in sys.modules),'No solver/framework/network imports')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    scope=read(SCOPE);model=read(scope['original_full_model_binding']['path']);partial=read(scope['actual83_model_binding']['path']);point=read(scope['stored_coefficients_binding']['path']);x=point['coefficients'];old_plan=read(scope['original_scale_plan_binding']['path'])
    old_coefficients=read('logs/e431_retained_screen23_20261018/LP_1_result_v1.json')['x']
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    A=archive(scope['original_full_arrays_binding']['path'])['primitive_response'];old_factors=archive(scope['existing69_factor_binding']['path']);new_factors=archive(scope['new14_factor_binding']['path']);c.require(not set(old_factors)&set(new_factors),'Disjoint original69 and new14 factor keys');factors=dict(old_factors,**new_factors)
    from assets.mixed83_replay_e445_v1 import problem83,exact83,accounting
    problem=problem83(np,model,A,partial['rows'],factors,old_coefficients,budget,c.require);scales=archive(scope['original_scale_arrays_binding']['path'])
    c.require(problem.sigma==float(scales['single_binary_coefficient_scale'][0])==point['sigma'] and np.array_equal(problem.scale,scales['primitive_binary_scales']) and np.array_equal(problem.OR_scale,scales['OR_binary_scales']),'All original coefficient/primitive/OR scales bit-for-bit unchanged')
    z=np.asarray(x,dtype=np.float64)/problem.sigma;c.require(z.tolist()==point['z'] and np.array_equal(z*problem.sigma,np.asarray(x)),'Exactly existing accepted iterate352; no new coefficient vector')
    distance,gd,slack,jac,values,grad,OR=problem.evaluate(z);c.require(problem.evaluations==1,'Only one existing coefficient point evaluated')
    modeled=set(problem.rows);affine=[i for i in range(5985) if i not in modeled];c.require(len(affine)==5902 and np.array_equal(grad[affine],A[affine]),'All2842 affine squared and3060 raw-face Jacobian rows unchanged')
    c.require(np.array_equal(jac[:11970:2],-grad*problem.scale[:,None]*problem.sigma) and np.array_equal(jac[1:11970:2],grad*problem.scale[:,None]*problem.sigma),'All11970 side signs and original coefficient-unit chain rule')
    checks=[];energies=[];anchor_checks=[];added={r['primitive_index'] for r in read(scope['actual83_model_binding']['path'])['rows']}-{r['primitive_index'] for r in read(scope['existing69_model_binding']['path'])['rows']}
    for i,row in problem.rows.items():
        budget();a=factors[f'anchor_residual_{i}'];J=factors[f'residual_jacobian_{i}'];n=row['normalization_denominator'];residual=[float(v)+math.fsum(float(J[k,j])*x[j] for j in range(23)) for k,v in enumerate(a)];want_energy=math.fsum(v*v for v in residual)/n;limit=1e-10+1e-9*abs(want_energy)
        c.require(abs(float(values[i])-want_energy)<=limit,'All83 fixed-point factor energy reductions independently checked numerically');energies.append(dict(primitive_index=i,key=row['key'],callback_energy=float(values[i]),independent_factor_energy=want_energy,numeric_limit=limit))
        for j in range(23):
            want=2*math.fsum(float(J[k,j])*v for k,v in enumerate(residual))/n;got=float(grad[i,j]);limit=1e-8+1e-7*abs(want);c.require(abs(got-want)<=limit,'All1909 fixed-point analytic factor derivatives')
            checks.append(dict(primitive_index=i,direction_index=j,callback_gradient=got,independent_gradient=want,numeric_error=abs(got-want),original_numeric_limit=limit))
            if i in added:
                anchor=2*math.fsum(float(u)*float(v) for u,v in zip(a,J[:,j]))/n;archived=float(A[i,j]);gate=1e-8+1e-7*abs(archived);c.require(abs(anchor-archived)<=gate,'All322 added anchor slopes still match original archived columns');anchor_checks.append(dict(primitive_index=i,direction_index=j,derived_anchor_slope=anchor,original_slope=archived,numeric_limit=gate))
    c.require(len(energies)==83 and len(checks)==1909 and len(anchor_checks)==322,'Complete83 factor and14 added anchor-slope coverage')
    exact=exact83(model,A,partial['rows'],factors,x,budget,c.require);b=save('exact83_mixed_surrogate_review_v1.json',dict(coefficients=x,stored_point_binding=scope['stored_coefficients_binding'],new_coefficients=0,**exact))
    negative=np.minimum(slack,0);phi=.5*float(negative@negative);g_phi=negative@jac
    with (OUT/'existing_point83_callbacks_v1.npz').open('xb') as f:np.savez(f,coefficients=np.asarray(x),z=z,primitive_values=values,primitive_gradient=grad,constraint_slacks=slack,constraint_Jacobian=jac,feasibility_gradient=g_phi,primitive_binary_scales=problem.scale,OR_binary_scales=np.asarray(problem.OR_scale));f.flush();os.fsync(f.fileno())
    raw=c.snapshot(NS+'/existing_point83_callbacks_v1.npz',budget)['binding'];factor_review=save('all83_fixed_point_factor_checks_v1.json',dict(energies=energies,gradient_checks=checks,added322_anchor_checks=anchor_checks,new_coefficients=0,new_Gram_constructions=0))
    old=read(scope['old69_exact_review_binding']['path']);old_bad={r['original_side_index']:r for r in old['violations']};new_bad={r['original_side_index']:r for r in exact['violations']}
    c.require(all(old_bad[side]==new_bad[side] for side in set(old_bad)&set(new_bad) if side//2 not in added),'Unchanged factor/affine exact debts identical at same point')
    comparison=save('same_point69_vs83_constraint_comparison_v1.json',dict(old_model_rows=69,new_model_rows=83,same_coefficients=True,changed_model_not_a_new_physical_point=True,old_failed_sides=len(old_bad),new_failed_sides=len(new_bad),resolved_old_sides=sorted(set(old_bad)-set(new_bad)),newly_failed_side_indices=sorted(set(new_bad)-set(old_bad)),persistent_failed_sides=sorted(set(old_bad)&set(new_bad)),old_native173=old['passed_surrogate_native173'],new_native173=exact['passed_surrogate_native173'],old_canonical42=old['passed_surrogate_canonical42'],new_canonical42=exact['passed_surrogate_canonical42'],old_floor1440=old['passed_exact_floor1440'],new_floor1440=exact['passed_exact_floor1440'],old_negative_affine=len(old['negative_unmodeled_affine_energies']),new_negative_affine=len(exact['negative_unmodeled_affine_energies']),old_OR_passed=sum(v['passed'] for v in old['all_OR_groups']),new_OR_passed=sum(v['passed'] for v in exact['all_OR_groups'])))
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E445_ONE_EXISTING_POINT83_REPLAY_AND_EXACT_REVIEW',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,existing_point_evaluations=problem.evaluations,counts=accounting(model,partial['rows'],c.require),all_factor_energy_checks=83,all_factor_gradient_checks=1909,added_anchor_slope_checks=322,all_original_side_Jacobian_components=275310,unchanged_affine_rows=5902,original_scales_identical=True,Phi=phi,scaled_max_violation=float(-negative.min()),feasibility_gradient_norm=float(np.linalg.norm(g_phi)),distance_diagnostic_only=distance,all7_OR_records=OR,exact_review_binding=b,callbacks_binding=raw,factor_checks_binding=factor_review,comparison_binding=comparison,exact_passed=exact['exact_mixed_surrogate_passed'],exact_failed_sides=len(exact['violations']),parameter_map_open_attempts=attempts,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,real_quality='147/173_NOT_REEVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh one-existing-point83 replay');scope=read(SCOPE);old=prior.load('CPU_plan_v1.json');legacy=read(scope['original_scale_plan_binding']['path'])
    stopped='logs/e445_mixed83_existing_point_replay_20261019';failed=read(stopped+'/CPU_outcome_v1.json')
    from assets.finalize_e431_screen23_v1 import closed
    c.require(failed['status']=='STOP_E445_NO_RETRY' and closed(failed['owned_cleanup']) and not (ROOT/stopped/'CPU_review_v1.json').exists(),'Previous initialization stopped before model replay, original resources closed')
    c.require("NameError: name 'proposal' is not defined" in (ROOT/stopped/'CPU_stderr.txt').read_text('utf8'),'Specific initialization reference repaired; failed archive retained')
    for k,b in scope.items():
        if k.endswith('_binding') and isinstance(b,dict):c.require(c.snapshot(b['path'])['binding']==b,'Accepted scope input digest')
    for row in old['inputs']+old['sources']+old['protected']+legacy['sources']:c.verify(row)
    kernel='assets/correction_problem_e438_v1.py';tree=ast.parse((ROOT/kernel).read_bytes());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='exact_review');ret=fn.body[-1]
    c.require(isinstance(ret,ast.Return) and isinstance(ret.value,ast.Call),'Known generic exact kernel structure');legacy_counts={k.arg:k.value for k in ret.value.keywords if k.arg in ('modeled_squared_rows','unknown_squared_curvature_rows')};constants=[n for n in ast.walk(fn) if isinstance(n,ast.Constant) and n.value in (69,2856)]
    c.require(len(constants)==2 and legacy_counts['modeled_squared_rows'].value==69 and legacy_counts['unknown_squared_curvature_rows'].value==2856 and all(n in legacy_counts.values() for n in constants),'Old69/2856 literals are return metadata only, not arithmetic-loop bounds')
    for source in [SOURCE,HELPER]:
        compile((ROOT/source).read_bytes(),source,'exec')
        t=ast.parse((ROOT/source).read_bytes());c.require(not any(isinstance(n,ast.Call) and ((isinstance(n.func,ast.Name) and n.func.id in ('minimize','linprog','fixed_proxy')) or (isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','step','make_dual','dual_level','svd','lstsq'))) for n in ast.walk(t)),'No optimizer/point generation/AD/Gram construction')
    paths=[SCOPE,'logs/e431_retained_screen23_20261018/LP_1_result_v1.json',stopped+'/CPU_plan_v1.json',stopped+'/CPU_outcome_v1.json',stopped+'/CPU_stderr.txt','assets/replay_e445_mixed83_existing_point_v1.py']+[b['path'] for k,b in scope.items() if k.endswith('_binding') and isinstance(b,dict)]
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_E445_ONE_EXISTING_COEFFICIENT_POINT83_REPLAY',inputs=old['inputs']+[c.snapshot(path) for path in dict.fromkeys(paths)],sources=old['sources']+legacy['sources']+[c.snapshot(SOURCE),c.snapshot(HELPER)],protected=old['protected'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,maximum_existing_coefficient_points=1,generic_kernel69_literals_are_metadata_only=True,adapter_corrects_metadata_to83_2842=True,automatic_retries=0,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<210 and not (OUT/'STOP.json').exists(),'Parent210sec/STOP')
        if job is not None:
            m=job.members();c.require(len(m)<=1 and sum(r['rss_bytes'] for r in m.values())<2<<30,'Single CPU2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E445_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'One fixed-point83 CPU replay completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original resources closed')
    save('CPU_outcome_v1.json',dict(status='PASS_E445_REPLAY_AND_RESOURCES_CLOSED' if not errors else 'STOP_E445_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began));print(json.dumps(dict(status='PASS_E445_REPLAY_AND_RESOURCES_CLOSED' if not errors else 'STOP_E445_NO_RETRY',errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
