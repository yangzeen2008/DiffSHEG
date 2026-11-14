"""Future single conditional-reserve proof screen. Import never runs a solver."""
from pathlib import Path
from fractions import Fraction as F
import json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e517_empirical_reserve_protocol_v1 as p
from assets.finalize_e431_screen23_v1 import closed
c=p.c
NS='logs/e518_empirical_reserve_screen_20261020';OUT=ROOT/NS
SOURCE='assets/execute_e518_empirical_reserve_screen_v1.py'
PREP=p.NS


def read(path):return json.loads((ROOT/path).read_bytes())


def save(name,obj):
    raw=(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'Bounded conditional reserve proof artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def worker():
    c.framework_free();began=time.monotonic();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E518_NONCE')==token['nonce']
              and c.snapshot(NS+'/CPU_plan_v1.json')['binding']==token['plan_binding'],'Original conditional reserve proof worker')
    sys.addaudithook(lambda event,args:c.require(event not in ('subprocess.Popen','socket.__new__'),'No proof worker children or network'))
    def budget():
        c.require(time.monotonic()-began<90 and not (OUT/'STOP.json').exists(),'Reserve proof90/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules),'Conditional CPU proof no model or AD')
    for b in plan['input_bindings']:p.verify(b)
    registry=read(plan['current_registry_binding']['path']);sides=read(plan['side_reserve_binding']['path'])['rows']
    ors=read(plan['OR_reserve_binding']['path'])
    c.require(len(sides)==11970 and len(ors['alternatives'])==13680 and len(ors['groups'])==7
              and registry['point']['existing_direction_indices']==[6,21,9,20,1,13,2,10,4,22,0,16,3]
              and not plan['empirical_reserve_is_certified_error_bound'],'Conditional empirical13 model only')
    G=[[(1 if r['original_side_index']%2 else -1)*F(v) for v in registry['primitive_plus_response_rows'][r['primitive_index']]] for r in sides]
    original=[F(r['exact_original_base_slack']) for r in sides]
    reserved=[F(r['exact_reserved_base_slack']) for r in sides]
    scales=[F(r['exact_original_row_scale']) for r in sides]
    c.require(all(r['original_side_index']==i and reserved[i]==original[i]-F(r['exact_empirical_reserve']) for i,r in enumerate(sides)),
              'Every prepared original side and fixed observed reserve retained')
    actual=read(plan['original_execution_plan_binding']['path'])
    from assets.worker_platform_cache_e390_v1 import install
    install(read(actual['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,scipy
    from scipy.optimize import linprog
    protocol=plan['protocol'];c.require(scipy.__version__==protocol['scipy_version'] and protocol['maximum_calls']==1,'Fixed one-call SciPy protocol')
    raw=np.asarray([[float(v) for v in row] for row in G]);scale=np.asarray([float(v) for v in scales])
    scaled=raw/scale[:,None];columns=np.maximum(1e-12,np.max(np.abs(scaled),axis=0))
    equality=np.vstack([(scaled/columns).T,np.ones(len(sides))]);rhs=np.asarray([0.0]*13+[1.0])
    objective=np.asarray([float(v) for v in reserved])/scale
    budget();started=time.monotonic()
    answer=linprog(objective,A_eq=equality,b_eq=rhs,bounds=(0,None),method=protocol['method'],options=protocol['options'])
    budget();support=np.flatnonzero(answer.x>0).tolist() if answer.x is not None else []
    nb=save('one_conditional_reserve_dual_discovery_v1.json',dict(protocol=protocol,solver_success=bool(answer.success),
        solver_status=int(answer.status),solver_message=str(answer.message),iterations=int(answer.nit),
        objective_float=float(answer.fun) if answer.fun is not None else None,support_indices=support,
        support_solver_weights=[float(answer.x[i]) for i in support],solver_seconds=time.monotonic()-started,
        new_solver_calls=1,parameter_coordinate_variables=0,scientific_acceptance=False))
    certificate=None;failure=None
    if answer.success and answer.fun is not None and answer.fun<0 and 0<len(support)<=14:
        try:
            from assets.analyze_e510_thirteen_current_column_feasibility_v1 import exact_weights
            weights=exact_weights([G[i] for i in support])
            wb=sum(w*reserved[i] for w,i in zip(weights,support));wo=sum(w*original[i] for w,i in zip(weights,support))
            c.require(wb<0 and wo>0,'Negative proof applies only after empirical reserves; original model remains consistent with known strict witness')
            certificate=save('exact_conditional_empirical_reserve_obstruction_v1.json',dict(
                status='EXACT_INFEASIBILITY_ONLY_OF_CONDITIONAL_EMPIRICAL_RESERVE13_MODEL',
                selected_original_side_indices=support,exact_nonnegative_weights=[str(x) for x in weights],
                exact_column_residuals=['0']*13,exact_reserved_weighted_base_slack=str(wb),
                exact_original_weighted_base_slack=str(wo),
                rows=[dict(sides[i],exact_slack_derivatives=[str(v) for v in G[i]]) for i in support],
                no_OR_witness_needed_for_necessary_conjunction_exclusion=True,
                original_model_infeasibility_claim=False,actual_network_infeasibility_claim=False,
                empirical_reserve_error_bound_certified=False,parameter_coordinates_computed=False))
        except Exception as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    else:failure=dict(message='No strictly negative exact conditional proof admitted; feasibility remains undecided')
    for b in plan['input_bindings']:p.verify(b)
    budget();save('CPU_result_v1.json',dict(
        status='COMPLETE_EXACT_CONDITIONAL_EMPIRICAL_RESERVE_OBSTRUCTION' if certificate else 'UNDECIDED_NO_EXACT_CONDITIONAL_PROOF',
        discovery_binding=nb,certificate_binding=certificate,exact_refinement_failure=failure,
        empirical_reserve_is_certified_error_bound=False,original_model_infeasibility_claim=False,
        actual_network_infeasibility_claim=False,feasible_parameter_point_claim=False,
        CPU_seconds=time.monotonic()-began,new_solver_calls=1,new_GPU_calls=0,new_model_calls=0,
        new_parameter_points=0,new_output_points=0,new_coefficients=0,optimizer_updates=0))


def main():
    c.framework_free();c.require(not OUT.exists(),'One fresh conditional CPU screen, no retry')
    scope=read(PREP+'/next_one_CPU_empirical_reserve_screen_scope_v1.json')
    for b in scope['input_bindings']:p.verify(b)
    independent=read(scope['independent_preflight_binding']['path'])
    c.require(independent['ready_for_one_CPU_screen'],'Independent reserve protocol acceptance')
    plan=read(scope['prepared_plan_binding']['path'])
    for b in plan['input_bindings']:p.verify(b)
    prior=read(plan['CPU_readiness_outcome_binding']['path']);c.require(not prior['errors'] and closed(prior['owned_cleanup']),'Reserve preparation resources closed')
    OUT.mkdir();pb=save('CPU_plan_v1.json',plan)
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];peak=0;began=time.monotonic();nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=pb))
    def budget():
        nonlocal peak
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'Reserve proof parent110/STOP')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());peak=max(peak,rss)
            c.require(len(members)<=1 and rss<1<<30,'One conditional CPU worker/1GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,
                env=dict(os.environ,E518_NONCE=nonce,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1'),stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Conditional proof search completed without point construction')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,
            lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    if not resources:errors.append(dict(message='Conditional proof native cleanup incomplete'))
    save('CPU_owned_outcome_v1.json',dict(status='COMPLETE_CONDITIONAL_CPU_SCREEN' if not errors else 'STOP_CONDITIONAL_SCREEN_NO_RETRY',
        errors=errors,owned_cleanup=cleanup,resources_closed=resources,peak_RSS_bytes=peak,owner_seconds=time.monotonic()-began))
    c.require(not errors,'Conditional screen and native cleanup completed')
    print(json.dumps(read(NS+'/CPU_result_v1.json')))


if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:main()
    else:raise SystemExit('Explicit prepared --run only; import does not execute a screen')
