# coding: utf-8
"""Read the one durable E454 output only; never invoke a proxy constructor."""
from pathlib import Path
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e454_saved_physical_proxy_v1 as old
c=old.c;SOURCE='assets/review_e455_existing_physical_proxy_v1.py'
NS='logs/e455_existing_physical_proxy_review_20261019';OUT=ROOT/NS
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded offline JSON')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');prior=old.load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E455_NONCE')==token['nonce'],'Original owned offline reader')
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
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began<180 and peak<2<<30 and not (OUT/'STOP.json').exists(),'Offline CPU180sec/2GiB/STOP')
        # Original independent amplitude parity uses scipy.spatial Rotation.
        # Importing SciPy is not a solver call. Freeze the evaluator and ensure
        # this reader contains no construction, optimization or AD call path.
        c.require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'No network/trainer/CUDA')
        c.require(sum(v.stat().st_size for v in OUT.iterdir() if v.is_file())<32<<20,'Offline output32MiB')
    for snap in plan['inputs']+plan['sources']+plan['protected']+prior['sources']+list(prior['inputs'].values()):c.verify(snap,budget)
    c.verify(plan['saved_proxy'],budget);get=lambda key:read(prior['inputs'][key]['binding']['path'])
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    saved=archive(plan['saved_proxy']['binding']['path']);c.require(list(saved)==['output_proxy_committed'],'One original saved output array')
    y=saved['output_proxy_committed'];c.require(y.shape==(1,60,192) and y.dtype==np.float64 and np.isfinite(y).all(),'Unchanged finite saved Float64 output')
    bank=archive(prior['inputs']['bank']['binding']['path']);anchor=archive(prior['inputs']['anchor_raw']['binding']['path'])['fixed_candidate_committed'];baseline=archive(prior['inputs']['raw_B1']['binding']['path'])['ordinary_B1']
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(get('original_protocol'),budget)
    from assets.current28_native_gate_e375_v1 import evaluate
    from assets.saved_output_proxy_e433_v1 import primitive_values,review_primitive_values
    with torch.no_grad():
        result=evaluate(np,torch,bank,dict(anchor_E346=anchor,fixed_candidate=y,baseline_B1=baseline),get('quality_reference')['metrics'],get('quality_requirements'),get('full_floors'),get('native_intervals'),get('finite_contract'),get('quality_coverage'),budget,c.require)
        model=get('model');values=primitive_values(np,torch,y,bank,model,result['profiles']['fixed_candidate'],budget,c.require)
    physical=review_primitive_values(values,model);candidate=get('candidate');primary=get('exact_candidate');independent=get('independent_exact');coefficients=candidate['coefficients']
    c.require(coefficients==primary['coefficients']==independent['coefficients'] and primary['exact_mixed_surrogate_passed'] and independent['exact_mixed_surrogate_passed'],'Existing E452 coefficients with both exact local reviews')
    data=archive(prior['inputs']['arrays']['binding']['path']);affine=[r['base']+math.fsum(float(data['primitive_response'][i,j])*coefficients[j] for j in range(23)) for i,r in enumerate(model['primitive_rows'])]
    comparisons=[dict(index=i,key=r['key'],family=r['family'],original_affine_estimate=affine[i],physical_output_proxy_value=values[i],physical_minus_original_affine=values[i]-affine[i]) for i,r in enumerate(model['primitive_rows'])]
    passed=bool(result['full_finite_gate_accepted'] and not physical['failed_physical_sides'] and physical['all_OR_passed'])
    detail=save('physical_metrics_and_all5985_primitive_diagnostics_v1.json',dict(evidence_kind='ONE_PREEXISTING_SAVED_OUTPUT_JVP_PROXY_NOT_REAL_NETWORK_OR_PARAMETER_POINT',proxy_binding=plan['saved_proxy']['binding'],coefficient_binding=prior['inputs']['candidate']['binding'],original_evaluator_diagnostics=result,physical_primitive_diagnostics=physical,all5985_primitive_comparisons=comparisons,physical_proxy_all_original_gates_passed=passed,local83_passage_not_used_as_physical_measurement=True,real_parameter_admitted=False,real_quality_reevaluated=False))
    for snap in plan['inputs']+plan['sources']+plan['protected']+prior['sources']+list(prior['inputs'].values()):c.verify(snap,budget)
    c.verify(plan['saved_proxy'],budget);budget()
    save('CPU_review_v1.json',dict(status='PASS_E455_EXISTING_PROXY_NATIVE_REVIEW_COMPLETED',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,details_binding=detail,proxy_binding=plan['saved_proxy']['binding'],physical_proxy_all_original_gates_passed=passed,passed_native173=result['passed_original173_metrics'],passed_canonical42=result['passed_original42_regions'],passed_floor1440=result['passed_lower_floors'],physical_failed_sides=len(physical['failed_physical_sides']),OR_groups_passed=sum(g['passed'] for g in physical['OR_groups']),OR_alternatives_checked=physical['OR_alternatives_checked'],all11970_physical_sides_checked=True,all5985_primitive_comparisons=True,new_output_proxy_points=0,new_coefficients=0,new_solver_calls=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,parameter_map_open_attempts=attempts,original_constructor_not_retried=True,scipy_geometry_allowed=True,real_quality='147/173_NOT_REEVALUATED',training_authorized=False))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh offline readback, not a constructor retry');prior=old.load('CPU_plan_v1.json');stopped=old.load('CPU_outcome_v1.json')
    from assets.finalize_e431_screen23_v1 import closed
    c.require(stopped['status']=='STOP_E454_NO_AUTOMATIC_RETRY' and len(stopped['errors'])==1 and closed(stopped['owned_cleanup']),'Original stop and physical cleanup preserved')
    error=(old.OUT/'CPU_stderr.txt').read_text('utf8');c.require('RuntimeError: No network/trainer/optimizer/CUDA' in error and 'current28_native_gate_e375_v1.py' in error and 'fixed_point_gate_e342_v1.py' in error,'Known overbroad SciPy-import guard in original evaluation')
    source=(ROOT/'assets/fixed_point_gate_e342_v1.py').read_text('utf8');c.require('from scipy.spatial.transform import Rotation' in source,'Frozen native evaluator requires legitimate SciPy geometry')
    tree=ast.parse((ROOT/SOURCE).read_bytes())
    c.require(not any(isinstance(n,ast.Call) and ((isinstance(n.func,ast.Name) and n.func.id in ('fixed_proxy','construct_once','linprog','minimize')) or (isinstance(n.func,ast.Attribute) and n.func.attr in ('fixed_proxy','make_dual','dual_level','backward','step','linprog','minimize'))) for n in ast.walk(tree)),'No output constructor/optimizer/AD/update calls in offline reader')
    compile((ROOT/SOURCE).read_bytes(),SOURCE,'exec')
    for snap in prior['sources']+prior['protected']+list(prior['inputs'].values()):c.verify(snap)
    saved=c.snapshot(old.NS+'/one_output_proxy_v1.npz');paths=[old.NS+'/'+n for n in ['CPU_plan_v1.json','CPU_outcome_v1.json','CPU_consumed_v1.json','CPU_stderr.txt','one_output_proxy_construction_started_v1.json']]
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_READ_ONLY_EXISTING_E454_OUTPUT_NO_RECONSTRUCTION',saved_proxy=saved,inputs=[c.snapshot(v) for v in paths],sources=[c.snapshot(SOURCE)]+prior['sources'],protected=prior['protected'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,output_bytes=32<<20,new_proxy_points=0,new_coefficients=0,new_solver_calls=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,original_stop_not_overwritten=True))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<210 and not (OUT/'STOP.json').exists(),'Offline parent210sec/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(v['rss_bytes'] for v in members.values())<2<<30,'One offline CPU2GiB worker')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E455_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Existing output physical/native review completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Offline original resources closed')
    result=dict(status='PASS_E455_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E455_NO_AUTOMATIC_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began);save('CPU_outcome_v1.json',result);print(json.dumps(dict(status=result['status'],errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
