# coding: utf-8
"""Prepare one CPU proxy executor; preflight uses only the existing real anchor."""
from pathlib import Path
import ast,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
NS='logs/e433_saved_output_proxy_preparation_20261019';OUT=ROOT/NS
SOURCE='assets/prepare_e433_saved_output_proxy_v1.py';HELPER='assets/saved_output_proxy_e433_v1.py'
SCOPE='logs/e432_candidate_geometry_audit_20261018/next_CPU_saved_output_proxy_preparation_scope_v1.json'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded JSON')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh preparation namespace');scope=read(SCOPE)
    for k,b in scope.items():
        if k.endswith('_binding') and isinstance(b,dict):c.require(c.snapshot(b['path'])['binding']==b,'Accepted scope SHA')
    old=read('logs/e431_retained_screen23_20261018/CPU_plan_v1.json');original=read('logs/e376_saved_anchor_fixed_point_20261018/protocol_v1.json')
    mats={r['role']:r for r in original['materials']};model=read(scope['model_binding']['path']);registry=read(model['admitted23_registry_binding']['path'])
    c.require(len(registry['original_column_reports'])==len(scope['existing_actual23_output_captures'])==len(model['direction_order'])==23,'Admitted23 ordering')
    paths=dict(scope=SCOPE,model=scope['model_binding']['path'],arrays=old['inputs']['arrays']['binding']['path'],registry=model['admitted23_registry_binding']['path'],candidate=scope['candidate_binding']['path'],exact_candidate='logs/e431_retained_screen23_20261018/exact_returned_screen_review_v1.json',original_protocol='logs/e376_saved_anchor_fixed_point_20261018/protocol_v1.json',anchor_native='logs/e376_saved_anchor_fixed_point_20261018/native_metrics_and_full_gate_review_v1.json')
    for role in ['bank','raw_B1','anchor_raw','full_floors','quality_requirements','native_intervals','quality_reference','finite_contract','quality_coverage']:
        paths[role]=mats[role]['binding']['path'];c.require(c.snapshot(paths[role])['binding']==mats[role]['binding'],'Original finite-gate material SHA')
    captures=[]
    aliases={21:'negative_admitted22_term_composite_gradient',22:'negative_admitted23_term_composite_gradient'}
    for j,(capture,report) in enumerate(zip(scope['existing_actual23_output_captures'],registry['original_column_reports'])):
        b=capture['binding'];c.require(capture['index']==report['index']==j and c.snapshot(b['path'])['binding']==b and c.snapshot(report['binding']['path'])['binding']==report['binding'],'Accepted genuine capture and report')
        r=read(report['binding']['path']);c.require(r.get('original_raw_capture_binding',r.get('original_capture_binding'))==b,'Actual report binds this exact capture')
        proto_path=(Path(b['path']).parent/'protocol_v1.json').as_posix();proto=read(proto_path)
        c.require(proto['direction_index']==j and proto['direction_metric']==aliases.get(j,model['direction_order'][j]),'Actual index and original direction label')
        for key in ('temporary_anchor_hash','B1_hash','derived_encoder_hash'):c.require(proto[key]==original[key],'Common parameter/B1/encoder identity')
        captures.append(dict(index=j,capture=c.snapshot(b['path']),report=c.snapshot(report['binding']['path']),protocol=c.snapshot(proto_path)))
    source_paths=[SOURCE,HELPER,'assets/audit_e376_saved_anchor_fixed_point_v1.py','assets/current28_native_gate_e375_v1.py','assets/fixed_point_gate_e342_v1.py','assets/face_min_branch_e338_v1.py','assets/experimental_rollout_pair_quality_v1.py','assets/consolidate_e409_affine21_v1.py','assets/worker_platform_cache_e390_v1.py']+list(c.HELPERS)
    source_paths += ['utils/rollout_objectives.py','utils/deployment_contract.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py']
    for r in original['sources']:
        if r['binding']['path'] in source_paths:c.verify(r)
    for r in old['protected']:c.verify(r)
    for path in (SOURCE,HELPER):
        tree=ast.parse((ROOT/path).read_bytes())
        c.require(not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','make_dual','dual_level','step','linprog','Adam','SGD') for n in ast.walk(tree)),'No derivative,optimizer or solver path')
    OUT.mkdir()
    from assets.worker_platform_cache_e390_v1 import collect
    platform=save('platform_metadata_v1.json',dict(actual_metadata=collect()))
    save('CPU_plan_v1.json',dict(status='FROZEN_E433_PREPARATION_ONLY_NO_PROXY_POINT',inputs={k:c.snapshot(v) for k,v in paths.items()},sources=[c.snapshot(p) for p in dict.fromkeys(source_paths)],protected=old['protected'],captures=captures,platform_binding=platform,worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=32<<20,preflight_output_proxy_points=0,future_fixed_output_proxy_points=1,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_LP_calls=0,new_updates=0,automatic_retries=0,training_authorized=False,physical_leaf_protocol_binding=c.snapshot(paths['original_protocol'])['binding']))
    return launch(False)

def worker(actual=False):
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');prefix='actual_' if actual else 'preflight_';token=load(prefix+'consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E433_NONCE')==token['nonce'],'Original owned CPU worker')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No checkpoint/parameter-map opens')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(load('platform_metadata_v1.json')['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90sec/2GiB/STOP')
        c.require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers','scipy.optimize') for k in sys.modules),'No network/trainer/CUDA')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<32<<20,'Output32MiB')
    for r in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(r,budget)
    c.require(c.snapshot(plan['platform_binding']['path'])['binding']==plan['platform_binding'],'Frozen platform cache')
    get=lambda key:read(plan['inputs'][key]['binding']['path'])
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(get('original_protocol'),budget)
    from assets.saved_output_proxy_e433_v1 import validate_capture,primitive_values,review_primitive_values,fixed_proxy
    from assets.consolidate_e409_affine21_v1 import selectors,observed
    model=get('model');data=archive(plan['inputs']['arrays']['binding']['path']);bank=archive(plan['inputs']['bank']['binding']['path'])
    anchor_raw=archive(plan['inputs']['anchor_raw']['binding']['path']);archived={k[len('fixed_candidate_'):]:v for k,v in anchor_raw.items() if k.startswith('fixed_candidate_')}
    anchor=archived['committed'];tangents=[];report_checks=0
    for entry in plan['captures']:
        budget()
        for key in ('capture','report','protocol'):c.verify(entry[key],budget)
        raw=archive(entry['capture']['binding']['path']);tangents.append(validate_capture(np,raw,archived,c.require))
        selected=selectors(read(entry['report']['binding']['path']));j=entry['index']
        for i,row in enumerate(model['primitive_rows']):
            base,slope=observed(row,selected)
            c.require(float(base).hex()==row['base'].hex() and float(slope).hex()==float(data['primitive_response'][i,j]).hex(),'All5985 report bases and actual matrix column bits')
            report_checks+=1
    c.require(report_checks==137655,'All23 genuine physical columns')
    candidate=get('candidate');exact=get('exact_candidate')
    c.require(candidate['x']==exact['coefficients'] and len(candidate['x'])==23 and len(exact['retained_side_violations'])==9 and exact['scientific_tolerance']==0,'Exactly original failed-boundary coefficient vector; no repair')
    y=fixed_proxy(np,anchor,tangents,candidate['x'],budget,c.require) if actual else anchor
    from assets.current28_native_gate_e375_v1 import evaluate
    baseline=archive(plan['inputs']['raw_B1']['binding']['path'])['ordinary_B1']
    result=evaluate(np,torch,bank,dict(anchor_E346=anchor,fixed_candidate=y,baseline_B1=baseline),get('quality_reference')['metrics'],get('quality_requirements'),get('full_floors'),get('native_intervals'),get('finite_contract'),get('quality_coverage'),budget,c.require)
    values=primitive_values(np,torch,y,bank,model,result['profiles']['fixed_candidate'],budget,c.require)
    physical=review_primitive_values(values,model)
    if not actual:
        c.require(result['profiles']['fixed_candidate']==get('anchor_native')['profiles']['anchor_E346'] and result['passed_original173_metrics']==147 and result['passed_original42_regions']==41 and result['passed_lower_floors']==1440 and result['existential_upper_guard_passed'] and not result['full_finite_gate_accepted'],'Original saved-anchor full native replay')
        c.require(all(float(v).hex()==float(r['base']).hex() for v,r in zip(values,model['primitive_rows'])),'All5985 primitive anchor bases bit exact')
    else:
        with (OUT/'actual_output_proxy_v1.npz').open('xb') as f:np.savez(f,output_proxy_committed=y);f.flush();os.fsync(f.fileno())
        # Affine diagnostic arithmetic only; original exact9-side failure stays.
        coefficients=candidate['x'];affine=[r['base']+math.fsum(float(data['primitive_response'][i,j])*coefficients[j] for j in range(23)) for i,r in enumerate(model['primitive_rows'])]
        comparisons=[dict(index=i,key=r['key'],family=r['family'],affine_estimate=affine[i],physical_output_proxy_value=values[i],proxy_minus_affine=values[i]-affine[i]) for i,r in enumerate(model['primitive_rows'])]
        save('actual_metric_and_primitive_diagnostics_v1.json',dict(evidence_kind='FIXED_OUTPUT_PROXY_ONLY_NOT_NETWORK_OR_PARAMETER_POINT',original_evaluator_diagnostics=result,physical_primitive_diagnostics=physical,all5985_primitive_comparisons=comparisons,exact_affine_boundary_failures=exact['retained_side_violations'],real_parameter_quality='NOT_EVALUATED',full_real_acceptance=False))
    for r in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(r,budget)
    budget();save(prefix+'CPU_review_v1.json',dict(status='PASS_E433_SINGLE_OUTPUT_PROXY_CPU_DIAGNOSTIC' if actual else 'PASS_E433_REAL_ARCHIVE_AND_ANCHOR_PREFLIGHT',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,actual_capture_count=23,all13_primal_comparisons=299,all3_generated_history_recurrences=69,unique_commit_stitchings=46,all_original_primitive_report_pairs=report_checks,all5985_anchor_bases_bit_exact=not actual,native173_count=173,canonical42_count=42,primitive5985_count=len(values),physical11970_sides_checked=physical['original_physical_sides_checked'],OR_alternatives_checked=physical['OR_alternatives_checked'],passed_native_metrics_of_reviewed_output=result['passed_original173_metrics'],passed_canonical_regions_of_reviewed_output=result['passed_original42_regions'],passed_floors_of_reviewed_output=result['passed_lower_floors'],exact9_boundary_failures_preserved=True,output_proxy_points=int(actual),real_network_or_parameter_quality='NOT_EVALUATED',real_parameter_acceptance=False,parameter_map_open_attempts=attempts,new_GPU_calls=0,new_AD_calls=0,new_LP_calls=0,new_parameter_points=0,new_updates=0,training_authorized=False))

def launch(actual=False):
    c.framework_free();plan=load('CPU_plan_v1.json');prefix='actual_' if actual else 'preflight_'
    if actual:
        ready=load('startup_acceptance_v1.json');c.require(ready['status']=='PASS_E433_EXECUTOR_READY_FOR_ONE_FIXED_OUTPUT_PROXY' and c.snapshot(NS+'/CPU_plan_v1.json')['binding']==ready['plan_binding'],'Prepared executor before actual proxy')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    c.require(not (OUT/(prefix+'consumed_v1.json')).exists(),'One run only; no automatic retry')
    nonce=uuid.uuid4().hex;save(prefix+'consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce))
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'CPU parent110/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(r['rss_bytes'] for r in members.values())<2<<30,'Single CPU worker2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/(prefix+'stdout.txt')).open('xb') as out,(OUT/(prefix+'stderr.txt')).open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--actual-worker' if actual else '--preflight-worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E433_NONCE=nonce),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Original CPU worker completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original resources closed')
    save(prefix+'CPU_outcome_v1.json',dict(status='PASS_E433_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E433_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began))
    print(json.dumps(dict(status='STOP_E433_NO_RETRY' if errors else 'PASS_E433_CPU_AND_RESOURCES_CLOSED',actual_output_proxy=actual,errors=errors)),flush=True)
    return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:sys.exit(prepare())
    elif sys.argv[1:]==['--run']:sys.exit(launch(True))
    elif sys.argv[1:]==['--preflight-worker']:worker(False)
    elif sys.argv[1:]==['--actual-worker']:worker(True)
    else:raise SystemExit('Use --prepare or --run')
