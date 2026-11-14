# coding: utf-8
"""Finish CPU review of the one durable proxy; never call its constructor."""
from pathlib import Path
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e433_saved_output_proxy_v1 as old
c=old.c
SOURCE='assets/review_e434_existing_output_proxy_v1.py'
NS='logs/e434_existing_output_proxy_review_20261019';OUT=ROOT/NS

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded review artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E434_NONCE')==token['nonce'],'Owned CPU review')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No checkpoint or parameter-map opens')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(old.load('platform_metadata_v1.json')['actual_metadata'],c.require)
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90sec/2GiB/STOP')
        c.require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'No model or CUDA')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<32<<20,'Output32MiB')
    prior=old.load('CPU_plan_v1.json')
    for r in plan['sources']+plan['protected']+plan['inputs']+prior['sources']+list(prior['inputs'].values()):c.verify(r,budget)
    get=lambda key:read(prior['inputs'][key]['binding']['path'])
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    proxy=archive(plan['saved_proxy']['binding']['path']);c.require(list(proxy)==['output_proxy_committed'],'Exactly the one durable proxy array')
    y=proxy['output_proxy_committed'];c.require(y.shape==(1,60,192) and y.dtype==np.float64 and np.isfinite(y).all(),'Finite durable saved output')
    bank=archive(prior['inputs']['bank']['binding']['path']);anchor=archive(prior['inputs']['anchor_raw']['binding']['path'])['fixed_candidate_committed'];baseline=archive(prior['inputs']['raw_B1']['binding']['path'])['ordinary_B1']
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(get('original_protocol'),budget)
    from assets.current28_native_gate_e375_v1 import evaluate
    from assets.saved_output_proxy_e433_v1 import primitive_values,review_primitive_values
    result=evaluate(np,torch,bank,dict(anchor_E346=anchor,fixed_candidate=y,baseline_B1=baseline),get('quality_reference')['metrics'],get('quality_requirements'),get('full_floors'),get('native_intervals'),get('finite_contract'),get('quality_coverage'),budget,c.require)
    model=get('model');values=primitive_values(np,torch,y,bank,model,result['profiles']['fixed_candidate'],budget,c.require)
    physical=review_primitive_values(values,model);candidate=get('candidate');exact=get('exact_candidate');data=archive(prior['inputs']['arrays']['binding']['path']);coefficients=candidate['x']
    c.require(coefficients==exact['coefficients'] and len(exact['retained_side_violations'])==9,'Original failed-boundary coefficients unchanged')
    affine=[r['base']+math.fsum(float(data['primitive_response'][i,j])*coefficients[j] for j in range(23)) for i,r in enumerate(model['primitive_rows'])]
    comparisons=[dict(index=i,key=r['key'],family=r['family'],affine_estimate=affine[i],physical_output_proxy_value=values[i],proxy_minus_affine=values[i]-affine[i]) for i,r in enumerate(model['primitive_rows'])]
    detail=save('metric_and_primitive_diagnostics_v1.json',dict(evidence_kind='ONE_PREEXISTING_OUTPUT_PROXY_ONLY_NOT_NETWORK_OR_PARAMETER_POINT',saved_proxy_binding=plan['saved_proxy']['binding'],original_evaluator_diagnostics=result,physical_primitive_diagnostics=physical,all5985_primitive_comparisons=comparisons,exact_affine_boundary_failures=exact['retained_side_violations'],real_parameter_quality='NOT_EVALUATED',full_real_acceptance=False))
    for r in plan['sources']+plan['protected']+plan['inputs']+prior['sources']+list(prior['inputs'].values()):c.verify(r,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E434_EXISTING_PROXY_CPU_REVIEW',details_binding=detail,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,proxy_native173_passed=result['passed_original173_metrics'],proxy_canonical42_passed=result['passed_original42_regions'],proxy_floors1440_passed=result['passed_lower_floors'],proxy_all7_OR_passed=physical['all_OR_passed'],all11970_physical_sides_checked=True,all5985_primitive_comparisons=True,parameter_map_open_attempts=attempts,new_output_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_LP_calls=0,new_updates=0,real_quality_reevaluated=False))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh offline-review namespace')
    prior=old.load('CPU_plan_v1.json');stopped=old.load('actual_CPU_outcome_v1.json')
    c.require(stopped['status']=='STOP_E433_NO_RETRY' and len(stopped['errors'])==1,'Original stop preserved, no rerun')
    from assets.finalize_e431_screen23_v1 import closed
    c.require(closed(stopped['owned_cleanup']),'Original stopped worker gone and resources closed')
    error=(old.OUT/'actual_stderr.txt').read_text('utf8');c.require("NameError: name 'math' is not defined" in error,'Identified postprocessing import failure')
    saved=c.snapshot(old.NS+'/actual_output_proxy_v1.npz')
    tree=ast.parse((ROOT/SOURCE).read_bytes());c.require(not any(isinstance(n,ast.Call) and ((isinstance(n.func,ast.Name) and n.func.id=='fixed_proxy') or (isinstance(n.func,ast.Attribute) and n.func.attr in ('fixed_proxy','make_dual','dual_level','backward','step','linprog'))) for n in ast.walk(tree)),'No proxy construction,AD,solver or update path')
    for r in prior['sources']+prior['protected']+list(prior['inputs'].values()):c.verify(r)
    paths=[old.NS+'/CPU_plan_v1.json',old.NS+'/startup_acceptance_v1.json',old.NS+'/next_CPU_fixed_output_proxy_scope_v1.json',old.NS+'/actual_CPU_outcome_v1.json',old.NS+'/actual_consumed_v1.json',old.NS+'/actual_stderr.txt',saved['binding']['path']]
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_OFFLINE_REVIEW_OF_THE_ONE_DURABLE_PROXY_NO_RETRY',saved_proxy=saved,inputs=[c.snapshot(p) for p in paths],sources=[c.snapshot(SOURCE)]+prior['sources'],protected=prior['protected'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,new_proxy_points=0,new_GPU_calls=0,new_AD_calls=0,new_LP_calls=0,new_parameter_points=0,new_updates=0,automatic_retries=0,original_stop_is_not_overwritten=True))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'Parent110sec/STOP')
        if job is not None:
            m=job.members();c.require(len(m)<=1 and sum(r['rss_bytes'] for r in m.values())<2<<30,'Single CPU2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E434_NONCE=nonce),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Existing-output offline review complete')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original resources closed')
    save('CPU_outcome_v1.json',dict(status='PASS_E434_OFFLINE_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E434_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began))
    print(json.dumps(dict(status='PASS_E434_OFFLINE_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E434_NO_RETRY',errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
