# -*- coding: utf-8 -*-
"""One bounded CPU feasibility assessment, at most two LP calls, no real point."""
from pathlib import Path
import ast,json,os,subprocess,sys,time,uuid,warnings
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/assess_e395_complete_feasibility_v1.py';EXACT='assets/feasibility_exact_e395_v1.py'
NS='logs/e395_complete_affine_feasibility_20261018';OUT=ROOT/NS
PRE='logs/e394_complete_response_audit_20261018/'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'Bounded output JSON')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh once-only CPU assessment')
    prior=read(PRE+'execution_summary_20261018_v1.json');scope=read(prior['future_scope_binding']['path']);old=read(PRE+'CPU_plan_v1.json')
    c.require(prior['feasibility_status']=='NOT_ASSESSED' and scope['maximum_LP_calls']==2 and scope['per_LP_seconds']==25,'Accepted bounded CPU-only scope')
    paths=dict(prior=PRE+'execution_summary_20261018_v1.json',delivery=PRE+'post_delivery_checks_v1.json',scope=prior['future_scope_binding']['path'],
        model=scope['model_binding']['path'],arrays=scope['arrays_binding']['path'],independent=PRE+'independent_serialization_review_v1.json')
    for binding in (prior['future_scope_binding'],scope['model_binding'],scope['arrays_binding']):c.require(c.snapshot(binding['path'])['binding']==binding,'Exact accepted input SHA')
    solver_files=['scipy/optimize/_linprog.py','scipy/optimize/_linprog_highs.py','scipy/optimize/_linprog_util.py',
        'scipy/optimize/_highs/_highs_wrapper.cp39-win_amd64.pyd','scipy/optimize/_highs/_highs_constants.cp39-win_amd64.pyd','scipy/version.py']
    paths.update({'solver_'+str(i):'.venv/Lib/site-packages/'+v for i,v in enumerate(solver_files)})
    sources=[c.snapshot(x) for x in dict.fromkeys([SOURCE,EXACT,'assets/worker_platform_cache_e390_v1.py']+list(c.HELPERS))]
    for row in old['sources']+old['protected']:c.verify(row)
    for path in (SOURCE,EXACT):ast.parse((ROOT/path).read_bytes())
    OUT.mkdir();b=save('CPU_plan_v1.json',dict(status='FROZEN_E395_TWO_LP_CPU_FEASIBILITY_ONLY',inputs={k:c.snapshot(v) for k,v in paths.items()},
        sources=sources,protected=old['protected'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=32<<20,
        maximum_LP_calls=2,automatic_retries=0,direct_human_reply='好按方案进行',
        solver_method='highs-ds',solver_options=dict(time_limit=25.,presolve=True,maxiter=100000,primal_feasibility_tolerance=1e-9,
            dual_feasibility_tolerance=1e-9,simplex_dual_edge_weight_strategy='devex',threads=1,parallel=False,disp=False),
        scaling='Each inequality multiplied by a positive binary power so max(1,abs(row),abs(nearest-float RHS)) maps to [0.5,1). Same factor for row and RHS; original coefficients/RHS used for exact review. No optimization weights or scientific margins.',
        primary='Zero objective, all11970 conjunctive sides, twenty free coefficients.',
        optional_second='Only if primary status2: minimize scaled RHS dot y with scaled C.T*y=0, sum(y)=1, y>=0. Only strict positive reported support<=21 attempted once for exact original-row rational reconstruction. No threshold pruning, extra solves or support searches.',
        exact_review='Original binary64 slopes as exact rationals and exact decimal RHS strings. Feasible returned coefficients checked exactly over all11970 sides and all13680 alternatives in seven OR groups. No scientific tolerance. Failed OR or residual => INCONCLUSIVE. Infeasible without exact certificate => INFEASIBLE_UNCERTIFIED.',
        new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_updates=0,training_authorized=False,sealed_holdout_authorized=False,
        no_QP_weight_margin_radius_witness_or_parameter_point_selection=True))
    print(json.dumps(dict(status='PASS_E395_SCOPE_INPUTS_AND_SOLVER_FROZEN',binding=b)),flush=True)
def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E395_NONCE')==token['nonce'],'Original owned CPU assessment worker')
    from assets.worker_platform_cache_e390_v1 import install
    install(load('platform_metadata_v1.json')['actual_metadata'],c.require)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil,scipy
    from scipy.optimize import linprog
    from assets.feasibility_exact_e395_v1 import reconstruct,verify_feasible
    proc=psutil.Process();peak=0;calls=[]
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90sec/2GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules),'No framework/model import')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<32<<20,'Output32MiB')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    model=read(plan['inputs']['model']['binding']['path'])
    with np.load(ROOT/plan['inputs']['arrays']['binding']['path'],allow_pickle=False) as z:
        C=z['conjunctive_matrix'].copy();d=z['conjunctive_rhs'].copy();A=z['primitive_response'].copy();base=z['primitive_base'].copy()
    c.require(C.shape==(11970,20) and A.shape==(5985,20) and d.shape==(11970,) and len(model['existential_obligations'])==7,'Full accepted surrogate')
    magnitude=np.maximum(1.,np.maximum(np.max(np.abs(C),axis=1),np.abs(d)));unused,exp=np.frexp(magnitude);scales=np.ldexp(np.ones(len(d)),-exp)
    Cs=C*scales[:,None];ds=d*scales
    c.require(np.isfinite(Cs).all() and np.isfinite(ds).all() and (scales>0).all() and np.array_equal(Cs/scales[:,None],C),'Exact binary row coefficient scaling')
    def solve(name,objective,**kwargs):
        budget();c.require(len(calls)<2,'At most two actual LP calls')
        save('LP_%d_started_v1.json'%(len(calls)+1),dict(stage=name,options=plan['solver_options'],worker_elapsed=time.monotonic()-began))
        start=time.monotonic()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');r=linprog(objective,method=plan['solver_method'],options=plan['solver_options'],**kwargs)
        record=dict(stage=name,status=int(r.status),message=r.message,success=bool(r.success),seconds=time.monotonic()-start,
            iterations=int(r.nit),objective=None if r.fun is None else float(r.fun),warnings=[str(w.message) for w in caught])
        if r.x is not None:record['x']=r.x.tolist()
        calls.append(record);save('LP_%d_result_v1.json'%len(calls),record);budget();return r
    primal=solve('full_conjunctive_feasibility',np.zeros(20),A_ub=Cs,b_ub=ds,bounds=[(None,None)]*20)
    certificate_binding=None;feasible_binding=None;certificate=None
    if primal.status==0:
        exact=verify_feasible(base,A,model['conjunctive_rhs_exact'],model,primal.x,budget)
        feasible_binding=save('exact_returned_coefficient_review_v1.json',dict(coefficients=primal.x.tolist(),**exact))
        classification=exact['status'];OR_evaluation='ALL7_AND_ALL13680_CHECKED'
    elif primal.status==2:
        eq=np.vstack((Cs.T,np.ones((1,len(d)))));target=np.r_[np.zeros(20),1.]
        dual=solve('optional_Farkas_certificate',ds,A_eq=eq,b_eq=target,bounds=(0,None))
        classification='INFEASIBLE_UNCERTIFIED';OR_evaluation='NO_FEASIBLE_CONJUNCTIVE_POINT_TO_CHECK_EXISTENTIAL_GROUPS'
        if dual.status==0 and dual.fun<0:
            support=np.flatnonzero(dual.x>0).tolist();certificate=reconstruct(C,model['conjunctive_rhs_exact'],support,budget)
            if certificate['status']=='EXACT_FARKAS_CERTIFICATE_VERIFIED':classification='EXACT_CONJUNCTIVE_AFFINE_MODEL_INFEASIBLE'
            certificate_binding=save('exact_Farkas_certificate_v1.json',certificate)
    else:
        classification='INCONCLUSIVE_SOLVER_DID_NOT_DECIDE';OR_evaluation='NO_FEASIBLE_CONJUNCTIVE_POINT_TO_CHECK_EXISTENTIAL_GROUPS'
    budget()
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    report=dict(status='PASS_E395_BOUNDED_CPU_ASSESSMENT_COMPLETED',classification=classification,scipy_version=scipy.__version__,
        CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,actual_LP_calls=len(calls),LP_summaries=[{k:v for k,v in r.items() if k!='x'} for r in calls],
        certificate_binding=certificate_binding,feasible_review_binding=feasible_binding,OR_evaluation=OR_evaluation,
        full11970_conjunctive_sides_used=True,all7_OR_groups_preserved=True,all13680_OR_alternatives_preserved=True,
        scientific_tolerance=0,solver_numeric_tolerance_is_not_scientific_slack=True,all_original_147_native_passes_retained=True,
        original_native_quality='147/173',no_finite_nonlinear_infeasibility_quality_or_safety_claim=True,
        no_automatic_support_search_or_extra_solve=True,new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_updates=0,
        training_authorized=False,paper_files_edited=False)
    print(json.dumps(dict(status=report['status'],classification=classification,binding=save('CPU_review_v1.json',report))),flush=True)
def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One accepted bounded assessment, no retry')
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
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E395_NONCE=nonce),stdout=out,stderr=err,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_review_v1.json')['status']=='PASS_E395_BOUNDED_CPU_ASSESSMENT_COMPLETED','Actual bounded scientific assessment complete')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    outcome=dict(status='PASS_E395_CPU_ASSESSMENT_AND_RESOURCES_CLOSED' if not errors else 'E395_CPU_STOP_NO_RETRY',errors=errors,owned_cleanup=cleanup,
        parent_seconds=time.monotonic()-began,new_GPU_calls=0,new_updates=0,automatic_retries=0)
    print(json.dumps(dict(status=outcome['status'],binding=save('CPU_outcome_v1.json',outcome),errors=errors)),flush=True)
    return int(bool(errors))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
    else:raise SystemExit('Use --prepare, --run or --worker')
