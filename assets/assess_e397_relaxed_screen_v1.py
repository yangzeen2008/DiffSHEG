# -*- coding: utf-8 -*-
"""One bounded CPU assessment of the uniformly relaxed affine screen."""
from pathlib import Path
from decimal import Decimal
import ast,json,os,subprocess,sys,time,uuid,warnings
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/assess_e397_relaxed_screen_v1.py';EXACT='assets/relaxed_screen_exact_e397_v1.py'
NS='logs/e397_relaxed_affine_screen_20261018';OUT=ROOT/NS
PRE='logs/e396_nonnegative_energy_structure_20261018/'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'Bounded JSON output')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh one-shot relaxed CPU screen')
    prior=read(PRE+'execution_summary_20261018_v1.json');binding=prior['next_CPU_execution_requirements_binding']
    c.require(c.snapshot(binding['path'])['binding']==binding,'Human-accepted prospective requirements')
    req=read(binding['path']);old=read(PRE+'CPU_plan_v1.json');old_solver=read('logs/e395_complete_affine_feasibility_20261018/CPU_plan_v1.json')
    c.require(req['screen_side_count']==9086 and req['maximum_LP_calls']==2 and req['per_LP_seconds']==25 and req['zero_objective'],'Exact accepted scope')
    paths=dict(prior=PRE+'execution_summary_20261018_v1.json',delivery=PRE+'post_delivery_checks_v1.json',requirements=binding['path'])
    for role,key in [('subset','subset_binding'),('arrays','original_arrays_binding'),('model','original_model_binding'),('independent_structure','independent_structural_review_binding')]:
        b=req[key];c.require(c.snapshot(b['path'])['binding']==b,'Exact frozen accepted artifact');paths[role]=b['path']
    for key,row in old_solver['inputs'].items():
        if key.startswith('solver_'):c.verify(row);paths[key]=row['binding']['path']
    sources=[c.snapshot(x) for x in dict.fromkeys([SOURCE,EXACT,'assets/feasibility_exact_e395_v1.py','assets/worker_platform_cache_e390_v1.py']+list(c.HELPERS))]
    for row in old['sources']+old['protected']:c.verify(row)
    for path in (SOURCE,EXACT):ast.parse((ROOT/path).read_bytes())
    OUT.mkdir();b=save('CPU_plan_v1.json',dict(status='FROZEN_E397_RETAINED9086_CPU_SCREEN_ONLY',inputs={k:c.snapshot(v) for k,v in paths.items()},
        sources=sources,protected=old['protected'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=32<<20,
        maximum_LP_calls=2,automatic_retries=0,direct_human_reply='好按方案进行',solver_method=req['solver_method'],solver_options=req['solver_options'],
        primary='Zero-objective LP in twenty free coefficients, exactly9086 retained original sides. Positive power-of-two row scaling only. No norm objective, bound, coefficient radius, quality margin or altered RHS.',
        exact_review=req['independent_review'],optional_second=req['optional_second'],
        certificate_reconstruction='Only strictly positive returned dual support<=21; one exact rational reconstruction using original retained slopes/RHS, no support pruning/search or further solves.',
        new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_updates=0,training_authorized=False,sealed_holdout_authorized=False,
        scientific_tolerance=0,no_automatic_followup_solve_point_GPU_or_training=True))
    print(json.dumps(dict(status='PASS_E397_SCOPE_SUBSET_AND_SOLVER_FROZEN',binding=b)),flush=True)
def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E397_NONCE')==token['nonce'],'Original owned screen worker')
    from assets.worker_platform_cache_e390_v1 import install
    install(load('platform_metadata_v1.json')['actual_metadata'],c.require)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil,scipy
    from scipy.optimize import linprog
    from assets.feasibility_exact_e395_v1 import reconstruct
    from assets.relaxed_screen_exact_e397_v1 import verify_returned_screen
    proc=psutil.Process();peak=0;calls=[]
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90sec/2GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules),'No framework or model import')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<32<<20,'Output32MiB')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    model=read(plan['inputs']['model']['binding']['path']);subset=read(plan['inputs']['subset']['binding']['path']);kept=subset['retained_side_indices']
    intrinsic={2*r['index']+1 for r in model['primitive_rows'] if r['family'] in ('MSE','amplitude_energy','transition_energy') and Decimal(r['lower_exact'])==0}
    c.require(len(intrinsic)==2884 and kept==sorted(set(range(11970))-intrinsic) and len(kept)==9086,'Uniform original algebraic subset, no result-dependent exclusions')
    c.require(subset['all_original_native173_guards']==model['native173_original_direct_guards'] and subset['all_original42_guards']==model['canonical42_original_direct_guards']
        and subset['original1440_floor_links']==model['original1440_floor_links'] and subset['original7_existential_obligations']==model['existential_obligations']
        and subset['original_two_stronger_local_targets']==model['retained_two_local_targets'],'All original direct gates, floors, ORs and stronger targets retained')
    with np.load(ROOT/plan['inputs']['arrays']['binding']['path'],allow_pickle=False) as z:
        fullC=z['conjunctive_matrix'].copy();fulld=z['conjunctive_rhs'].copy();A=z['primitive_response'].copy();base=z['primitive_base'].copy()
    c.require(fullC.shape==(11970,20) and A.shape==(5985,20),'Full original array dimensions')
    C=fullC[kept];d=fulld[kept];rhs=[model['conjunctive_rhs_exact'][i] for i in kept]
    magnitude=np.maximum(1.,np.maximum(np.max(np.abs(C),axis=1),np.abs(d)));unused,exp=np.frexp(magnitude);scales=np.ldexp(np.ones(len(d)),-exp)
    Cs=C*scales[:,None];ds=d*scales
    c.require(np.isfinite(Cs).all() and np.isfinite(ds).all() and (scales>0).all() and np.array_equal(Cs/scales[:,None],C) and np.array_equal(ds/scales,d),'Exact positive binary row scaling')
    def solve(name,objective,**kwargs):
        budget();c.require(len(calls)<2,'At most two actual LP calls')
        save('LP_%d_started_v1.json'%(len(calls)+1),dict(stage=name,options=plan['solver_options'],worker_elapsed=time.monotonic()-began))
        start=time.monotonic()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');r=linprog(objective,method=plan['solver_method'],options=plan['solver_options'],**kwargs)
        record=dict(stage=name,status=int(r.status),message=r.message,success=bool(r.success),seconds=time.monotonic()-start,iterations=int(r.nit),
            objective=None if r.fun is None else float(r.fun),warnings=[str(w.message) for w in caught])
        if r.x is not None:record['x']=r.x.tolist()
        calls.append(record);save('LP_%d_result_v1.json'%len(calls),record);budget();return r
    primal=solve('retained9086_conjunctive_screen',np.zeros(20),A_ub=Cs,b_ub=ds,bounds=[(None,None)]*20)
    certificate_binding=feasible_binding=None
    if primal.status==0:
        exact=verify_returned_screen(base,A,model,kept,primal.x,budget)
        feasible_binding=save('exact_returned_screen_review_v1.json',dict(coefficients=primal.x.tolist(),**exact));classification=exact['status'];OR_evaluation='ALL7_AND_ALL13680_CHECKED'
    elif primal.status==2:
        dual=solve('optional_retained_screen_Farkas_certificate',ds,A_eq=np.vstack((Cs.T,np.ones((1,len(d))))),b_eq=np.r_[np.zeros(20),1.],bounds=(0,None))
        classification='RETAINED_SCREEN_INFEASIBLE_UNCERTIFIED';OR_evaluation='NO_FEASIBLE_CONJUNCTIVE_SCREEN_POINT_TO_CHECK_OR_GROUPS'
        if dual.status==0 and dual.fun<0:
            support=np.flatnonzero(dual.x>0).tolist();certificate=reconstruct(C,rhs,support,budget)
            certificate['support_index_domain']='Local retained9086 side order; original side indices recorded separately'
            if 'support' in certificate:certificate['original_side_indices']=[kept[i] for i in certificate['support']]
            if certificate['status']=='EXACT_FARKAS_CERTIFICATE_VERIFIED':classification='EXACT_RETAINED_AFFINE_SCREEN_INFEASIBLE'
            certificate_binding=save('exact_retained_screen_Farkas_certificate_v1.json',certificate)
    else:
        classification='INCONCLUSIVE_SCREEN_SOLVER_DID_NOT_DECIDE';OR_evaluation='NO_FEASIBLE_CONJUNCTIVE_SCREEN_POINT_TO_CHECK_OR_GROUPS'
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_E397_BOUNDED_RELAXED_SCREEN_COMPLETED',classification=classification,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,
        scipy_version=scipy.__version__,actual_LP_calls=len(calls),LP_summaries=[{k:v for k,v in r.items() if k!='x'} for r in calls],
        certificate_binding=certificate_binding,returned_screen_review_binding=feasible_binding,OR_evaluation=OR_evaluation,
        retained_original_sides=9086,uniformly_removed_intrinsic_tangent_planes=2884,all7_ORs_and13680_candidates_preserved=True,
        original_native_gates_floors_local_targets_and_scientific_caps_unchanged=True,scientific_tolerance=0,
        no_nonlinear_or_full_squared_model_feasibility_infeasibility_or_quality_claim=True,
        new_GPU_calls=0,new_model_calls=0,new_network_derivatives=0,new_parameter_points=0,new_updates=0,
        original_quality='147/173',training_authorized=False,paper_files_edited=False,no_automatic_retry_or_additional_solve=True)
    print(json.dumps(dict(status=report['status'],classification=classification,binding=save('CPU_review_v1.json',report))),flush=True)
def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One accepted bounded screen, no retry')
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce))
    unused,jobs,closer,support=c.helpers();job=proc=cleanup=construction=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'Original parent110sec/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(r['rss_bytes'] for r in members.values())<2<<30,'Single owned CPU worker/RSS')
    try:
        from assets.worker_platform_cache_e390_v1 import collect
        save('platform_metadata_v1.json',dict(actual_metadata=collect()));budget()
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E397_NONCE=nonce),stdout=out,stderr=err,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_review_v1.json')['status']=='PASS_E397_BOUNDED_RELAXED_SCREEN_COMPLETED','Actual bounded CPU screen complete')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    outcome=dict(status='PASS_E397_CPU_SCREEN_AND_RESOURCES_CLOSED' if not errors else 'E397_CPU_STOP_NO_RETRY',errors=errors,owned_cleanup=cleanup,
        parent_seconds=time.monotonic()-began,new_GPU_calls=0,new_updates=0,automatic_retries=0)
    print(json.dumps(dict(status=outcome['status'],binding=save('CPU_outcome_v1.json',outcome),errors=errors)),flush=True)
    return int(bool(errors))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
    else:raise SystemExit('Use --prepare, --run or --worker')
