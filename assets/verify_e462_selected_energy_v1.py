# coding: utf-8
"""Read-only exact/native-binary callback audit at one existing selected point."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/verify_e462_selected_energy_v1.py';HELPER='assets/dyadic_energy_e462_v1.py'
NS='logs/e462_independent_selected_energy_20261019';OUT=ROOT/NS
SCOPE='logs/e461_certified_common_slack_20261019/next_CPU_independent_selected_energy_and_physical_screen_preparation_scope_v1.json'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded arithmetic artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator),float_diagnostic=float(v))


def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');request=read(SCOPE);scope=read(request['original_scope_binding']['path']);token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E462_NONCE')==token['nonce'],'Owned independent energy worker')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter maps/checkpoints')
        if event=='subprocess.Popen':raise RuntimeError('Independent reader forbids child processes')
    sys.addaudithook(audit);physical=read(scope['original_physical_plan_binding']['path'])
    from assets.worker_platform_cache_e390_v1 import install
    install(read(physical['platform_binding']['path'])['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.require(time.monotonic()-began<180,'INDEPENDENT_ENERGY_WORKER_WALL_LIMIT');c.require(peak<2<<30,'INDEPENDENT_ENERGY_WORKER_RSS_LIMIT');c.require(not (OUT/'STOP.json').exists(),'INDEPENDENT_ENERGY_STOP')
        c.require(not any(k.split('.')[0] in ('scipy','torch','models','trainers') for k in sys.modules),'No solver/ML imports')
        c.require(sum(v.stat().st_size for v in OUT.iterdir() if v.is_file())<32<<20,'Independent energy output32MiB')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    model=read(scope['original_full_model_binding']['path']);partial=read(scope['actual83_model_binding']['path']);candidate=read(request['selected_coefficient_binding']['path']);expected=read(request['selected_exact_review_binding']['path'])
    x=candidate['coefficients'];c.require(x==expected['coefficients'] and len(x)==23,'One unchanged selected E461 vector')
    A=archive(scope['original_full_arrays_binding']['path'])['primitive_response'];factors={}
    for key in ('existing69_factor_binding','new14_factor_binding'):
        bank=archive(scope[key]['path']);c.require(not set(bank)&set(factors),'Disjoint original factor banks');factors.update(bank)
    centered=archive(scope['centered_factor_binding']['path']);c.require(list(centered['center_coefficients'])==read(scope['coefficient_binding']['path'])['coefficients'],'Unchanged E452 expansion center')
    from assets.dyadic_energy_e462_v1 import recompute
    energy_started=time.monotonic();values,coverage=recompute(model,A,partial['rows'],factors,x,centered,budget,c.require);energy_seconds=time.monotonic()-energy_started
    # Only after independent energies exist may the prior certificate be read as
    # an expected result. It is never an input to the energy implementation.
    certificate=read(request['slack_certificate_binding']['path']);scales=archive(scope['original_scale_arrays_binding']['path']);primitive_scales=scales['primitive_binary_scales'];OR_scales=scales['OR_binary_scales'];c.require(float(scales['single_binary_coefficient_scale'][0])==.015625,'Original coefficient units')
    slacks=[]
    for i,row in enumerate(model['primitive_rows']):
        if i%64==0:budget()
        s=F(float(primitive_scales[i]));c.require(s>0,'Original positive binary scale');slacks.extend([(F(D(row['upper_exact']))-values[i])*s,(values[i]-F(D(row['lower_exact'])))*s])
    for k,g in enumerate(model['existential_obligations']):
        budget();ge=g['operator']=='some_cell_ge';extreme=(max if ge else min)(values[i] for i in g['candidate_primitive_indices']);bound=F(D(g['bound_exact']));slacks.append((extreme-bound if ge else bound-extreme)*F(float(OR_scales[k])))
    c.require(len(slacks)==11977==len(certificate['all11977_slacks']),'All original11977 rows')
    for i,(value,row) in enumerate(zip(slacks,certificate['all11977_slacks'])):
        if i%128==0:budget()
        q=row['exact_scaled_slack'];v=row['conservative_float_slack']
        c.require(i==row['original_constraint_index'] and value==F(int(q['numerator']),int(q['denominator'])),'Every independently recomputed exact original slack equals E461')
        c.require(F(v)<=value<F(math.nextafter(v,math.inf)),'Every original conservative readback exact certificate')
    from assets.certified_problem_e461_v1 import review_values
    exact=review_values(model,values,x,budget);c.require(exact==expected,'Full original11970/native173/canonical42/floor1440/OR7 review with independent energies matches E461')
    t=F(candidate['auxiliary_t']);failed=[i for i,s in enumerate(slacks) if s<t];minimum=min(slacks);strict=t>0 and not failed and exact['exact_mixed_surrogate_passed']
    q=certificate['minimum_original_exact_slack'];c.require(minimum==F(int(q['numerator']),int(q['denominator'])) and failed==certificate['failed_epigraph_rows'] and strict==certificate['strict_local_interior'],'Original t and exact failed epigraph rows reproduced without changing t')
    full=save('independently_recomputed_all5985_exact_values_v1.json',dict(status='PASS_INDEPENDENT_INTEGER_ENERGY_RECOMPUTATION',coefficients=x,coverage=coverage,primitive_rows=[dict(primitive_index=i,key=m['key'],exact_value=pack(values[i])) for i,m in enumerate(model['primitive_rows'])],old_energies_or_slacks_used_by_recomputation=False,independent_energy_seconds=energy_seconds))
    exact_binding=save('independent_original_exact83_native_review_v1.json',exact)
    slack_binding=save('independent_all11977_exact_slacks_and_t_review_v1.json',dict(status='PASS_ALL11977_E461_SLACKS_AND_ORIGINAL_T_REPRODUCED',coefficients=x,all_original_slacks=[dict(original_constraint_index=i,exact_scaled_slack=pack(s)) for i,s in enumerate(slacks)],minimum_original_exact_slack=pack(minimum),unchanged_auxiliary_t=pack(t),failed_epigraph_rows=failed,strict_common_slack_certificate=strict,scientific_tolerance=0))
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E462_INDEPENDENT_SELECTED_ENERGIES_AND_ORIGINAL_GATES_REPRODUCED',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,independent_energy_seconds=energy_seconds,coverage=coverage,full_exact_values_binding=full,independent_exact_review_binding=exact_binding,independent_slack_review_binding=slack_binding,exact_original_passed=exact['exact_mixed_surrogate_passed'],exact_failed_sides=len(exact['violations']),passed_native173=exact['passed_surrogate_native173'],passed_canonical42=exact['passed_surrogate_canonical42'],passed_floor1440=exact['passed_exact_floor1440'],OR_groups_passed=sum(g['passed'] for g in exact['all_OR_groups']),OR_alternatives_checked=exact['OR_alternatives_checked'],minimum_original_exact_slack=float(minimum),auxiliary_t=float(t),failed_epigraph_rows=failed,strict_common_slack_certificate=strict,parameter_map_open_attempts=attempts,new_coefficients=0,new_solver_calls=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,real_quality='147/173_NOT_REEVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh read-only arithmetic audit');scope=read(SCOPE);old=read(scope['CPU_plan_binding']['path'])
    from assets.finalize_e431_screen23_v1 import closed
    outcome=read(scope['CPU_outcome_binding']['path']);c.require(not outcome['errors'] and closed(outcome['owned_cleanup']),'Original SLSQP worker/resources closed')
    for key,b in scope.items():
        if key.endswith('_binding'):c.require(c.snapshot(b['path'])['binding']==b,'Original arithmetic-audit scope')
    for snap in old['inputs']+old['sources']+old['protected']:c.verify(snap)
    for source in [SOURCE,HELPER]:compile((ROOT/source).read_bytes(),source,'exec')
    tree=ast.parse((ROOT/SOURCE).read_bytes());c.require(not any(isinstance(n,ast.Call) and ((isinstance(n.func,ast.Name) and n.func.id in ('minimize','fixed_proxy','linprog')) or (isinstance(n.func,ast.Attribute) and n.func.attr in ('step','backward','make_dual','dual_level','solve','lstsq'))) for n in ast.walk(tree)),'No solver, point constructor or AD path')
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_INDEPENDENT_INTEGER_ENERGY_RECOMPUTATION_AT_ONE_SELECTED_E461_VECTOR',inputs=old['inputs']+[c.snapshot(SCOPE)]+[c.snapshot(b['path']) for key,b in scope.items() if key.endswith('_binding')],sources=old['sources']+[c.snapshot(SOURCE),c.snapshot(HELPER)],protected=old['protected'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,output_bytes=32<<20,automatic_retries=0,new_coefficients=0,new_solver_calls=0,new_GPU_calls=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic();observations=dict(peak_member_count=0,peak_RSS_bytes=0,last_members={},violated_predicate=None)
    def budget():
        c.require(time.monotonic()-began<210 and not (OUT/'STOP.json').exists(),'Arithmetic parent210sec/STOP')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());observations.update(peak_member_count=max(observations['peak_member_count'],len(members)),peak_RSS_bytes=max(observations['peak_RSS_bytes'],rss),last_members=members)
            if len(members)>1:observations['violated_predicate']='MEMBER_COUNT';raise RuntimeError('ARITHMETIC_PARENT_MEMBER_COUNT_LIMIT')
            if rss>=2<<30:observations['violated_predicate']='RSS_BYTES';raise RuntimeError('ARITHMETIC_PARENT_RSS_LIMIT')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E462_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Read-only boundary arithmetic audit completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Arithmetic native resources closed')
    result=dict(status='PASS_E462_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E462_NO_AUTOMATIC_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,parent_resource_observations=observations);save('CPU_outcome_v1.json',result);print(json.dumps(dict(status=result['status'],errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
