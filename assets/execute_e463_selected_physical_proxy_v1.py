# coding: utf-8
"""Prepared only in E462: one fixed saved-JVP physical output proxy, CPU only."""
from pathlib import Path
import json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/execute_e463_selected_physical_proxy_v1.py'
NS='logs/e463_selected_physical_proxy_20261019';OUT=ROOT/NS
PREP='logs/e462_independent_selected_energy_20261019'
SCOPE=PREP+'/next_one_CPU_physical_proxy_execution_scope_v1.json'
STAGED_PLAN=PREP+'/prepared_physical_proxy_CPU_plan_v1.json'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded proxy JSON')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E463_NONCE')==token['nonce'],'One owned proxy worker')
    attempts=[]
    def audit(event,args):
        if event=='subprocess.Popen':raise RuntimeError('One CPU physical worker forbids child processes')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter maps or network checkpoints')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began<300,'PHYSICAL_WORKER_WALL_LIMIT');c.require(peak<2<<30,'PHYSICAL_WORKER_RSS_LIMIT');c.require(not (OUT/'STOP.json').exists(),'PHYSICAL_WORKER_STOP')
        c.require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'No network/trainer/CUDA; SciPy geometry allowed')
        c.require(sum(v.stat().st_size for v in OUT.iterdir() if v.is_file())<32<<20,'Output32MiB')
    for snap in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(snap,budget)
    c.require(c.snapshot(plan['platform_binding']['path'],budget)['binding']==plan['platform_binding'],'Frozen original platform metadata')
    get=lambda key:read(plan['inputs'][key]['binding']['path'])
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(get('original_protocol'),budget)
    from assets.saved_output_proxy_e433_v1 import validate_capture,fixed_proxy,primitive_values,review_primitive_values
    from assets.consolidate_e409_affine21_v1 import selectors,observed
    model=get('model');registry=get('registry');data=archive(plan['inputs']['arrays']['binding']['path']);bank=archive(plan['inputs']['bank']['binding']['path']);raw_anchor=archive(plan['inputs']['anchor_raw']['binding']['path'])
    archived={k[len('fixed_candidate_'):]:v for k,v in raw_anchor.items() if k.startswith('fixed_candidate_')};anchor=archived['committed'];tangents=[];checks=0
    c.require(len(model['direction_order'])==len(registry['original_column_reports'])==len(plan['captures'])==23,'Exactly the original admitted23 columns')
    original=get('original_protocol');aliases={21:'negative_admitted22_term_composite_gradient',22:'negative_admitted23_term_composite_gradient'}
    for entry in plan['captures']:
        budget();j=entry['index']
        for key in ('capture','report','protocol'):c.verify(entry[key],budget)
        c.require(registry['original_column_reports'][j]['binding']==entry['report']['binding'],'Original admitted column/report order')
        report=read(entry['report']['binding']['path']);proto=read(entry['protocol']['binding']['path'])
        c.require(report.get('original_raw_capture_binding',report.get('original_capture_binding'))==entry['capture']['binding'],'Genuine output capture bound to original report')
        c.require(proto['direction_index']==j and proto['direction_metric']==aliases.get(j,model['direction_order'][j]),'Original direction index/label')
        for key in ('temporary_anchor_hash','B1_hash','derived_encoder_hash'):c.require(proto[key]==original[key],'Common original anchor/B1/encoder')
        tangents.append(validate_capture(np,archive(entry['capture']['binding']['path']),archived,c.require));selected=selectors(report)
        for i,row in enumerate(model['primitive_rows']):
            base,slope=observed(row,selected);c.require(float(base).hex()==row['base'].hex() and float(slope).hex()==float(data['primitive_response'][i,j]).hex(),'All original5985 row bases/column bits');checks+=1
    candidate=get('candidate');exact=get('exact_candidate');independent=get('independent_exact');coefficients=candidate['coefficients']
    c.require(checks==137655 and len(coefficients)==23 and coefficients==exact['coefficients']==independent['coefficients'] and exact['exact_mixed_surrogate_passed'] and independent['exact_mixed_surrogate_passed'],'Only the independently reviewed E461 vector; no coefficient repair')
    save('one_output_proxy_construction_started_v1.json',dict(attempt=1,coefficient_binding=plan['inputs']['candidate']['binding'],output_proxy_points=1,new_solver_calls=0))
    y=fixed_proxy(np,anchor,tangents,coefficients,budget,c.require)
    with (OUT/'one_output_proxy_v1.npz').open('xb') as f:np.savez(f,output_proxy_committed=y);f.flush();os.fsync(f.fileno())
    proxy_binding=c.snapshot(NS+'/one_output_proxy_v1.npz',budget)['binding']
    from assets.current28_native_gate_e375_v1 import evaluate
    baseline=archive(plan['inputs']['raw_B1']['binding']['path'])['ordinary_B1']
    with torch.no_grad():
        result=evaluate(np,torch,bank,dict(anchor_E346=anchor,fixed_candidate=y,baseline_B1=baseline),get('quality_reference')['metrics'],get('quality_requirements'),get('full_floors'),get('native_intervals'),get('finite_contract'),get('quality_coverage'),budget,c.require)
        values=primitive_values(np,torch,y,bank,model,result['profiles']['fixed_candidate'],budget,c.require)
    physical=review_primitive_values(values,model)
    affine=[r['base']+math.fsum(float(data['primitive_response'][i,j])*coefficients[j] for j in range(23)) for i,r in enumerate(model['primitive_rows'])]
    comparisons=[dict(index=i,key=r['key'],family=r['family'],original_affine_estimate=affine[i],physical_output_proxy_value=values[i],physical_minus_original_affine=values[i]-affine[i]) for i,r in enumerate(model['primitive_rows'])]
    passed=bool(result['full_finite_gate_accepted'] and not physical['failed_physical_sides'] and physical['all_OR_passed'])
    detail=save('physical_metrics_and_all5985_primitive_diagnostics_v1.json',dict(evidence_kind='ONE_SAVED_OUTPUT_JVP_PROXY_NOT_REAL_NETWORK_OR_PARAMETER_POINT',proxy_binding=proxy_binding,coefficient_binding=plan['inputs']['candidate']['binding'],original_evaluator_diagnostics=result,physical_primitive_diagnostics=physical,all5985_primitive_comparisons=comparisons,physical_proxy_all_original_gates_passed=passed,local83_passage_not_used_as_physical_measurement=True,real_parameter_admitted=False,real_quality_reevaluated=False))
    for snap in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(snap,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E463_ONE_PHYSICAL_PROXY_AND_NATIVE_REVIEW_COMPLETED',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,proxy_binding=proxy_binding,details_binding=detail,physical_proxy_all_original_gates_passed=passed,passed_native173=result['passed_original173_metrics'],passed_canonical42=result['passed_original42_regions'],passed_floor1440=result['passed_lower_floors'],physical_failed_sides=len(physical['failed_physical_sides']),OR_groups_passed=sum(g['passed'] for g in physical['OR_groups']),OR_alternatives_checked=physical['OR_alternatives_checked'],actual_capture_count=23,original_report_pairs=checks,output_proxy_points=1,new_coefficients=0,new_solver_calls=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,parameter_map_open_attempts=attempts,real_quality='147/173_NOT_REEVALUATED',training_authorized=False))

def run():
    c.framework_free();c.require(not OUT.exists(),'One fresh E463 proxy only');scope=read(SCOPE);plan=read(STAGED_PLAN)
    from assets.finalize_e431_screen23_v1 import closed
    previous=read(scope['independent_CPU_outcome_binding']['path']);c.require(not previous['errors'] and closed(previous['owned_cleanup']),'Independent review closed')
    for key,b in scope.items():
        if key.endswith('_binding'):c.require(c.snapshot(b['path'])['binding']==b,'Frozen physical execution scope')
    for snap in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(snap)
    c.require(scope['output_proxy_points']==1 and scope['automatic_retries']==0 and scope['new_GPU_calls']==0 and plan['worker_seconds']==300 and plan['parent_seconds']==330,'Exactly one CPU output proxy;300/330sec; no retry')
    OUT.mkdir();save('CPU_plan_v1.json',plan)
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic();observations=dict(peak_member_count=0,peak_RSS_bytes=0,last_members={},violated_predicate=None)
    def budget():
        c.require(time.monotonic()-began<330,'PHYSICAL_PARENT_WALL_LIMIT');c.require(not (OUT/'STOP.json').exists(),'PHYSICAL_PARENT_STOP')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());observations.update(peak_member_count=max(observations['peak_member_count'],len(members)),peak_RSS_bytes=max(observations['peak_RSS_bytes'],rss),last_members=members)
            if len(members)>1:observations['violated_predicate']='MEMBER_COUNT';raise RuntimeError('PHYSICAL_PARENT_MEMBER_COUNT_LIMIT')
            if rss>=2<<30:observations['violated_predicate']='RSS_BYTES';raise RuntimeError('PHYSICAL_PARENT_RSS_LIMIT')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E463_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'One proxy/native review completed; scientific failure does not retry')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Physical worker original resources closed')
    result=dict(status='PASS_E463_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E463_NO_AUTOMATIC_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,parent_resource_observations=observations);save('CPU_outcome_v1.json',result);print(json.dumps(dict(status=result['status'],errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
