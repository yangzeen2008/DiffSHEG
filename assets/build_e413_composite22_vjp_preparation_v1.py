"""CPU-only E413 build and real-input prefix preflight, never launch a model."""
from pathlib import Path
from fractions import Fraction as F
import ast,hashlib,json,math,os,re,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/build_e413_composite22_vjp_preparation_v1.py'
NS='logs/e413_composite22_vjp_preparation_20261018';OUT=ROOT/NS
PRIOR='logs/e412_certificate22_output_cotangent_20261018/'
OLD='logs/e401_composite_vjp_preparation_20261018/'
PROBE='assets/probe_e413_composite22_vjp_v1.py';REVIEW='assets/audit_e413_composite22_vjp_v1.py'
COORD='logs/run_e413_composite22_vjp_pipeline_20261018_v1.py';START='assets/start_e413_composite22_vjp_v1.py'
STREAM='assets/composite22_parameter_review_e413_v1.py';KERNEL='assets/stable_parameter_dot_e406_r2_v1.py'
FILE_BYTES=1248337792;SCOPE='ONE_E346_COMPOSITE22_OUTPUT_PARAMETER_VJPS_AND_CPU_TOTAL_2100_SECONDS'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'CPU preparation metadata bounded')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def once(text,old,new):c.require(text.count(old)==1,'Unique adaptation: '+old[:90]);return text.replace(old,new)
def rename(text):
    text=text.replace('e401_composite_vjp','e413_composite22_vjp').replace('E401','E413').replace('composite_output','composite22_output').replace('COMPOSITE_OUTPUT','COMPOSITE22_OUTPUT').replace('E400','E412')
    budgets={'900':'2100','910':'2110','660':'720','680':'740','860':'2040','180':'1300'}
    return re.sub(r'(?<!\d)(900|910|660|680|860|180)(?!\d)',lambda m:budgets[m[0]],text)

def build():
    c.framework_free();began=time.monotonic();c.require(not OUT.exists(),'Fresh E413 preparation namespace')
    def budget():c.require(time.monotonic()-began<90,'CPU preparation90 seconds')
    accepted=read(PRIOR+'execution_summary_20261018_v1.json');sb=accepted['next_CPU_scope_binding'];c.require(c.snapshot(sb['path'],budget)['binding']==sb,'Accepted CPU preparation scope')
    scope=read(sb['path']);old=read(OLD+'protocol_v1.json');oldplan=read(OLD+'CPU_review_plan_v1.json');history=read(OLD+'actual_execution_summary_20261018_v1.json')
    c.require(scope['GPU_budget_not_authorized'] and scope['new_network_VJPs']==scope['full_parameter_map_reads']==0,'This is preparation only')
    for k in ('output_cotangent_binding','independent_output_review_binding','composite_math_packet_binding','original_reference_protocol_binding','admitted21_registry_binding'):
        b=scope[k];c.require(c.snapshot(b['path'],budget)['binding']==b,'Admitted small input SHA: '+k)
    for row in old['sources']+old['protected']:c.verify(row,budget)
    from assets.finalize_e400_composite_output_v1 import arrays
    seed=arrays(scope['output_cotangent_binding']['path']);q=seed['cotangent'][1];anchor=seed['original_anchor_committed'][1]
    seed_review=read(scope['independent_output_review_binding']['path']);targets=scope['actual_primary_adjoint_targets']
    c.require(seed_review['status']=='PASS_E412_OUTPUT22_SEED_AND21_REAL_PAIRINGS_INDEPENDENTLY_ADMITTED' and len(q)==11520 and any(q) and len(targets)==21,'Admitted actual new seed and21 primary pairings')
    c.require(hashlib.sha256(anchor.tobytes()).hexdigest()==old['fixed_output_sha256'],'Same actual E346 committed output anchor')
    stable_plan=read('logs/e407_stable_native_reference_20261018_r2/CPU_plan_v1.json');stable_review=read('logs/e407_stable_native_reference_20261018_r2/CPU_review_v1.json')
    info=read(oldplan['current20_manifest_binding']['path']);signed_path='logs/e404_certificate_direction_preparation_20261018/signed_direction_materialization_v1.json';signed=read(signed_path)
    existing=list(oldplan['existing20_files']);g=dict(stable_plan['parameter_maps'][0],named_digest=signed['source_gradient_full_SHA_and_named_digest']['named_digest']);existing.append(g)
    rules=[];captures=[];historical_workers=[]
    for j,(row,cap,target,actual) in enumerate(zip(existing,scope['all21_capture_bindings'],targets,seed_review['all21_real_JVP_pairs'])):
        budget();c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'] and row['binding']['bytes']==FILE_BYTES,'Saved complete old parameter map identity, not full read')
        path=(Path(cap['path']).parent/'protocol_v1.json').as_posix();dp=read(path);direction=next(r for r in dp['materials'] if r['role']=='direction')
        c.require(direction['binding']==row['binding'] and direction['identity']==row['identity'] and dp['direction_index']==j,'Original ordered direction execution provenance')
        norm=dp['direction_raw_norm'];sign=1 if j<20 else -1
        c.require(norm>0 and (norm==math.sqrt(info['current20_Gram'][j][j]) if j<20 else norm==signed['positive_raw_normalizer'] and dp['direction_sign']==-1),'Exact original positive normalizer and sign')
        c.require(c.snapshot(cap['path'],budget)['binding']==cap and actual['direction_index']==target['direction_index']==j and actual['actual_admitted_q_dot_saved_JVP']==target['actual_admitted_q_dot_saved_JVP'],'All21 original actual pairing targets retained, not filled with zero')
        request_path=(Path(cap['path']).parent/'request_v1.json').as_posix();request=read(request_path);wp=Path(request['command'][-2]).relative_to(ROOT).as_posix()
        original_source=next(r for r in dp['sources'] if r['binding']['path']==wp);c.verify(original_source,budget);historical_workers.append(wp)
        tree=ast.parse((ROOT/wp).read_bytes())
        if j<20:
            materializer=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='direction_tensor');expr=next(n for n in ast.walk(materializer) if isinstance(n,ast.BinOp) and isinstance(n.op,ast.Div))
            c.require(ast.unparse(expr)=="value / protocol['direction_raw_norm']",'Historical actual per-coordinate positive direction division')
        else:
            signed_tree=ast.parse((ROOT/'assets/signed_direction_e404_v1.py').read_bytes());consume=next(n for n in ast.walk(signed_tree) if isinstance(n,ast.FunctionDef) and n.name=='consume');expr=next(n.value for n in ast.walk(consume) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='actual' for t in n.targets))
            c.require(ast.unparse(expr)=="-value / self.protocol['direction_raw_norm']",'Historical signed materializer order, unary negation before division')
            c.require('signed.consume' in (ROOT/wp).read_text('utf8'),'Real21st worker actually invokes signed materializer')
        rules.append(dict(direction_index=j,direction_sign=sign,positive_raw_normalizer=norm,rounding_rule='value / positive_norm' if j<20 else '-value / positive_norm',original_protocol_binding=c.snapshot(path,budget)['binding'],original_request_binding=c.snapshot(request_path,budget)['binding'],actual_worker_source_binding=original_source['binding'],raw_map_binding=row['binding']))
        captures.append(c.snapshot(cap['path'],budget))
    c.require(g['binding']==signed['source_gradient_binding']==history['new_parameter_map_binding'],'21st acquired map and signed materialization receipt')
    # Freeze original graph, export, restoration and ownership paths. No model
    # execution or fake-model callback is used in this CPU build.
    baseline=(ROOT/'assets/probe_e401_composite_vjp_v1.py').read_text('utf8');worker=rename(baseline)
    worker=worker.replace('all-body jerk','fixed22-term output-seed').replace('shared15min','shared35min').replace('total15min','total35min')
    worker=once(worker,'    resource_preflight()','    save(\'runtime_resource_inventory_v1.json\',resource_preflight())')
    # Persist inventory before applying the unchanged resource thresholds.
    oldrp=worker[worker.index('def resource_preflight():'):worker.index('\n\ndef read(path):')]
    rp=oldrp.replace("    require(inventory.returncode==0 and gpu[:2]==[UUID,GPU_NAME] and int(gpu[2])>=10240,'Fresh bound GPU10GiB')", "    save('runtime_GPU_inventory_before_guard_v1.json',dict(returncode=inventory.returncode,stdout=inventory.stdout.decode(),stderr=inventory.stderr.decode()))\n    require(inventory.returncode==0 and gpu[:2]==[UUID,GPU_NAME] and int(gpu[2])>=10240,'Fresh bound GPU10GiB')")
    worker=worker.replace(oldrp,rp)
    coordinator=rename((ROOT/'logs/run_e401_composite_vjp_pipeline_20261018_v1.py').read_text('utf8'))
    coordinator=once(coordinator,'PASS_ONE_COMPOSITE_PARAMETER_MAP_AND20_ADJOINTS_CPU_REVIEW','PASS_ONE_COMPOSITE22_PARAMETER_MAP_AND21_ADJOINTS_CPU_REVIEW')
    coordinator=once(coordinator,"review['all21_full_input_SHAs_verified']","review['all22_full_input_SHAs_verified']")
    coordinator=coordinator.replace('full21-stream','full22-stable-stream')
    # Enforce CPU2GiB and a single CPU worker at the independent parent too.
    coordinator=once(coordinator,"members=job.members();p.require(len(members)<=3 and sum(x['rss_bytes'] for x in members.values())<=protocol['host_rss_bytes'],'Whole owned tree count/RSS')", "members=job.members();limit_rss=(2<<30) if cpu_rc is None and gpu_rc==0 else protocol['host_rss_bytes'];limit_count=1 if gpu_rc==0 else 3;p.require(len(members)<=limit_count and sum(x['rss_bytes'] for x in members.values())<=limit_rss,'Whole phase-specific owned tree count/RSS')")
    starter=rename((ROOT/'assets/start_e401_composite_vjp_v1.py').read_text('utf8'))
    first=starter.index('def ready():');last=starter.index('\n\ndef run_authorized():',first)
    ready='''def ready():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol)
    review=p.load('prepared_review_v1.json');native=p.load('native_smoke_result_v1.json');plan=p.load('CPU_review_plan_v1.json');pre=p.load('CPU_preflight_v1.json')
    p.require(review['status']=='PASS_E413_FIXED22_SEED_AND21_DIRECTION_CPU_PREPARATION' and pre['status']=='PASS_E413_REAL_PREFIX_STABLE22_PRODUCT_PATH' and pre['all_exact_samples'] and review['new_model_calls']==0,'Frozen actual seed and real-data arithmetic dependencies, no model substitute')
    clean=native['owned_cleanup'];p.require(native['status']=='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP' and not native['errors'] and clean['job_empty'] and clean['job_close']['closed'] and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'],'Actual nested native stop and original handle closure')
    p.require(plan['expected_full_files']==22 and plan['expected_full_stream_bytes']==27463431424 and plan['CPU_seconds']==1300 and protocol['watchdog_seconds']+plan['CPU_seconds']+protocol['cleanup_reserve_seconds']==2100,'35min includes stable full22-file CPU review and cleanup')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(dict(binding=row['binding'],identity=row['identity']))
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Large model input identity, full SHA deferred to authorized runtime')
    for row in plan['existing21_files']:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'All21 original map identities before future run')
    p.require(not any((p.OUT/x).exists() for x in ('pipeline_deadline_v1.json','run_consumed_v1.json','user_authorization_v1.json','worker_result_v1.json','root_attempt_v1.json')),'No GPU authorization or attempt from CPU preparation')
    b=p.save('startup_acceptance_v1.json',dict(status='PASS_ONE_COMPOSITE22_OUTPUT_STARTUP_CHECKS_GPU_NOT_STARTED',protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],native_smoke_binding=p.snapshot(p.NS+'/native_smoke_result_v1.json')['binding'],prepared_review_binding=p.snapshot(p.NS+'/prepared_review_v1.json')['binding'],preflight_binding=p.snapshot(p.NS+'/CPU_preflight_v1.json')['binding'],GPU_started=False,parameter_graph_and_GPU_resource_preflight_pending=True,shared_seconds=2100,maximum_parameter_VJPs=1,new_parameter_points=0,correction_solves=0,training_authorized=False))
    print(json.dumps(dict(status='PASS_E413_STARTUP_READY_NO_GPU',binding=b)),flush=True)
'''
    starter=starter[:first]+ready+starter[last:]
    texts={PROBE:worker,COORD:coordinator,START:starter}
    for path,text in texts.items():
        ast.parse(text);c.require(not (ROOT/path).exists() or (ROOT/path).read_text('utf8')==text,'Fresh source or exact source from stopped pre-build, never overwrite')
    for path,text in texts.items():
        if not (ROOT/path).exists():
            with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    # Prove the actual reference computation and restoration are identical AST;
    # only the case label, paths, budgets and inventory observation changed.
    oldtree=ast.parse(baseline);newtree=ast.parse(worker)
    ofn=next(n for n in ast.walk(oldtree) if isinstance(n,ast.FunctionDef) and n.name=='run_phase')
    nfn=next(n for n in ast.walk(newtree) if isinstance(n,ast.FunctionDef) and n.name=='run_phase')
    c.require(ast.dump(ast.parse(rename(ast.unparse(ofn))).body[0],include_attributes=False)==ast.dump(nfn,include_attributes=False),'Same true reference forwards and parameter VJP, only fixed seed input/case label changes')
    OUT.mkdir();save('accepted_scope_v1.json',dict(binding=sb,scope=scope))
    mats=[]
    replacements={'output_seed':scope['output_cotangent_binding']['path'],'seed_review':scope['independent_output_review_binding']['path'],'composite_packet':scope['composite_math_packet_binding']['path'],'accepted_CPU_scope':sb['path']}
    for row in old['materials']:
        r=dict(row) if row['role'] not in replacements else dict(role=row['role'],**c.snapshot(replacements[row['role']],budget));mats.append(r)
        if r['binding']['bytes']<4<<20:c.verify(dict(binding=r['binding'],identity=r['identity']),budget)
        else:c.require(c.identity(c.plain(ROOT/r['binding']['path']))==r['identity'],'Original large material identity, no full read')
    for role,path in [('signed_direction',signed_path),('registry21',scope['admitted21_registry_binding']['path'])]:mats.append(dict(role=role,**c.snapshot(path,budget)))
    paths=list(dict.fromkeys([r['binding']['path'] for r in old['sources']]+list(texts)+historical_workers+[SOURCE,REVIEW,STREAM,KERNEL,'assets/signed_direction_e404_v1.py','assets/probe_e380_one_direction_v3.py','assets/finalize_e413_composite22_preparation_v1.py']))
    sources=[c.snapshot(path,budget) for path in paths]
    cost=save('measured_history_and_fixed_budget_v1.json',dict(status='FIXED35MIN_TOTAL_BASED_ON_ACTUAL_GPU_AND_STABLE_CPU_HISTORY_NOT_A_GUARANTEE',E402_binding=c.snapshot(OLD+'actual_execution_summary_20261018_v1.json',budget)['binding'],E407_binding=c.snapshot('logs/e407_stable_native_reference_20261018_r2/CPU_review_v1.json',budget)['binding'],historical_GPU_parent_seconds=history['GPU_parent_seconds'],historical_fast_CPU_seconds_not_used_for_stable_budget=history['CPU_review_seconds'],historical_stable20_product_CPU_seconds=stable_review['CPU_seconds'],arithmetic21_product_seconds=stable_review['CPU_seconds']*21/20,
        proposed_shared_seconds=2100,GPU_supervisor_seconds=720,independent_GPU_stop_seconds=740,CPU_seconds=1300,CPU_latest_owner_second=2040,cleanup_reserve_seconds=60,root_guard_seconds=2110,root_guard_not_case_extension=True,CPU_full_files=22,CPU_full_input_bytes=22*FILE_BYTES,new_full_parameter_maps=1,new_map_bytes=FILE_BYTES,no_new_completion_or_speedup_guarantee=True,authorization_issued=False))
    spec=dict(label='composite22_output',metric='frozen_E412_output_seed_dot_committed',representation='fixed_detached_output_seed_linear_objective_not_nonlinear22_scalar',normal_sha256=hashlib.sha256(q.tobytes()).hexdigest(),scalar_value=math.fsum(x*y for x,y in zip(q,anchor)))
    protocol=dict(old,status='PREPARED_ONE_E346_COMPOSITE22_OUTPUT_VJP_CPU_ONLY',sources=sources,materials=mats,metric_specs=[spec],metric_order=['composite22_output'],VJP_order=['composite22_output'],VJP_retain_graph=[False],measured_cost_budget_binding=cost,seed_binding=scope['output_cotangent_binding'],seed_review_binding=scope['independent_output_review_binding'],actual_output_seed_adjoint_targets=targets,
        owner_seconds=2100,whole_case_seconds=2100,worker_seconds=720,watchdog_seconds=740,CPU_seconds=1300,cleanup_reserve_seconds=60,selection_rule='Only fixed admitted E412 q through actual complete E346 reference; no weight/threshold selection.',prospective_scope='Separately authorized one35min full-network VJP,stable actual21-direction CPU review and closure; no solve,direction,point,update,training,retry or follow-on.',physical_preflight='E412_OUTPUT_SEED_ADMITTED_NEW_PARAMETER_GRAPH_AND_GPU_COST_UNMEASURED',current_direction_columns=21,full_CPU_files=22,stable_actual_direction_products_required=True,automatic_retries=0)
    pb=save('protocol_v1.json',protocol)
    cp=save('CPU_review_plan_v1.json',dict(status='FROZEN_NEW_MAP_PLUS21_STABLE_ACTUAL_DIRECTION_REVIEW',source_binding=c.snapshot(REVIEW,budget)['binding'],protocol_binding=pb,existing21_files=existing,direction_rules=rules,current20_manifest_binding=oldplan['current20_manifest_binding'],seed_binding=scope['output_cotangent_binding'],seed_review_binding=scope['independent_output_review_binding'],secondary_original_machine_expectations=scope['secondary_original_machine_expectations'],CPU_seconds=1300,CPU_latest_owner_second=2040,CPU_RSS_bytes=2<<30,BLAS_threads=1,chunk_coordinates=262144,expected_parameter_coordinates=156042224,expected_full_files=22,expected_full_stream_bytes=22*FILE_BYTES,adjoint_abs_tolerance=1e-10,adjoint_rel_tolerance=1e-7,scientific_tolerance=0,no_Gram_solve=True,no_new_parameter_direction_or_point=True))
    from assets.worker_platform_cache_e390_v1 import collect
    save('platform_metadata_v1.json',dict(actual_metadata=collect(),not_a_mock=True))
    save('preflight_inputs_v1.json',dict(existing21_files=existing,direction_rules=rules,named_layout=info['named_layout'],all21_capture_rows=captures,seed_binding=scope['output_cotangent_binding'],primary_targets=targets,sources=sources,protected=old['protected'],maximum_seconds=90,maximum_RSS_bytes=2<<30))
    b=save('prepared_review_v1.json',dict(status='PASS_E413_FIXED22_SEED_AND21_DIRECTION_CPU_PREPARATION',protocol_binding=pb,CPU_plan_binding=cp,accepted_scope_binding=sb,real_admitted_output_seed_checked=True,all21_original_direction_rules_and_identities=True,large_map_full_SHAs_deferred_not_claimed=True,original_reference_graph_AST_unchanged=True,actual_reverse_primitive_and_export_restoration_unchanged=True,source_AST_compiled=True,no_model_or_mock_network_test=True,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_updates=0,CPU_preparation_seconds=time.monotonic()-began))
    budget();c.framework_free();print(json.dumps(dict(status='PASS_E413_BUILT_NO_GPU',binding=b)),flush=True)

def preflight():
    c.framework_free();began=time.monotonic();plan=load('preflight_inputs_v1.json')
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    from assets.composite22_parameter_review_e413_v1 import stream22,check_dependencies
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-began<90 and peak<2<<30,'Real CPU prefix90sec/2GiB')
        c.require(not any(n.split('.')[0] in ('torch','models','datasets','trainers','scipy') for n in sys.modules),'No model/AD/solver imports')
    for row in plan['sources']+plan['protected']:c.verify(row,budget)
    missing=check_dependencies(c.require);np.seterr(over='raise',invalid='raise',divide='raise',under='ignore')
    # Actual old acquired g is the real-data arithmetic probe, not a fabricated
    # new gradient and not evidence of the new seed's parameter response.
    rows=[plan['existing21_files'][-1]]+plan['existing21_files']
    measured=stream22(np,rows,plan['named_layout'],plan['direction_rules'],262144,budget,c.require,c.identity,c.plain,prefix_only=True)
    checks=measured.pop('exact_coordinate_checks');unpack=lambda x:F(int(x['numerator']),int(x['denominator']))
    c.require(len(checks)==22*256 and all(unpack(s['exact_product'])==unpack(s['expanded_product']) and unpack(s['difference'])==0 for s in checks),'All5632 exact real coordinate products')
    from assets.finalize_e400_composite_output_v1 import arrays
    q=arrays(plan['seed_binding']['path'])['cotangent'][1];pairs=[]
    for j,(row,target) in enumerate(zip(plan['all21_capture_rows'],plan['primary_targets'])):
        c.verify(row,budget);v=arrays(row['binding']['path'])['tangent_committed'][1];got=math.fsum(x*y for x,y in zip(q,v));c.require(got==target['actual_admitted_q_dot_saved_JVP'] and target['direction_index']==j,'All21 genuine primary adjoints replay, not zeros');pairs.append(dict(direction_index=j,value=got))
    b=save('CPU_preflight_v1.json',dict(status='PASS_E413_REAL_PREFIX_STABLE22_PRODUCT_PATH',unresolved_dependencies=missing,all_exact_samples=True,exact_real_sample_count=len(checks),exact_sample_checks=checks,stable_prefix_result=measured,actual21_primary_targets=pairs,unique_old_parameter_files_read=21,prefix_coordinates_per_stream=262144,actual_stream_bytes=measured['bytes_read'],full_parameter_map_reads=0,full_parameter_SHAs_not_checked=True,no_new_gradient_simulated=True,no_model_calls=True,new_GPU_calls=0,new_AD_calls=0,new_parameter_VJPs=0,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak))
    budget();print(json.dumps(dict(status='PASS_E413_REAL_INPUT_PREFLIGHT',binding=b)),flush=True)

def run_preflight():
    c.framework_free();began=time.monotonic();c.require(not (OUT/'CPU_preflight_attempt_v1.json').exists(),'One real prefix preflight attempt')
    save('CPU_preflight_attempt_v1.json',dict(parent_pid=os.getpid(),CPU_seconds=90,parent_seconds=110,new_GPU_calls=0))
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[]
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'CPU parent110/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(x['rss_bytes'] for x in members.values())<2<<30,'One real CPU worker2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_preflight_stdout.txt').open('xb') as out,(OUT/'CPU_preflight_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--preflight-worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_preflight_v1.json')['all_exact_samples'],'Real prefix arithmetic and genuine target replay completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    b=save('CPU_preflight_outcome_v1.json',dict(status='PASS_E413_REAL_PREFIX_PREFLIGHT_RESOURCES_CLOSED' if not errors else 'STOP_E413_PREFLIGHT_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,new_GPU_calls=0))
    print(json.dumps(dict(binding=b,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--build']:build()
    elif sys.argv[1:]==['--preflight-worker']:preflight()
    elif sys.argv[1:]==['--preflight']:sys.exit(run_preflight())
    else:raise SystemExit('CPU preparation modes only')
