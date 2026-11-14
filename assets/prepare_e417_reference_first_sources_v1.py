"""CPU source builder and bounded historical real-data preflight; never run GPU."""
from pathlib import Path
from fractions import Fraction as F
import ast,hashlib,importlib,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/prepare_e417_reference_first_sources_v1.py'
NS='logs/e417_reference_first_direction_preparation_20261018';OUT=ROOT/NS
PROBE='assets/probe_e417_direction_v1.py';ADAPTER='assets/directional_response_forward_ad_e417_v1.py';DATA='assets/one_direction_data_e417_v1.py';PROTECTION='assets/column_protection_e417_v1.py'
COORD='logs/run_e417_direction_pipeline_20261018_v1.py';START='assets/start_e417_direction_v1.py';REVIEW='assets/audit_e417_direction_v1.py';REFERENCE='assets/reference_e417_before_jvp_v1.py';STREAM='assets/reference_first_direction_e417_v1.py'
OLD='logs/e404_certificate_direction_preparation_20261018/';PRIOR='logs/e416_parameter22_information_20261018/'
SCOPE='ONE_E417_REFERENCE_FIRST_DIRECTION_AND_CPU_TOTAL_2100_SECONDS'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Bounded CPU metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def once(text,old,new):c.require(text.count(old)==1,'Exact unique source boundary: '+old[:100]);return text.replace(old,new)
def rename(text):return text.replace('e404','e417').replace('E404','E417')
def publish(path,text):
    ast.parse(text);c.require(not (ROOT/path).exists(),'Fresh new source')
    with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)

def build():
    c.framework_free();began=time.monotonic();c.require(not OUT.exists(),'Fresh CPU preparation namespace')
    prior=read(PRIOR+'execution_summary_20261018_v1.json');sb=prior['next_CPU_scope_binding'];c.require(c.snapshot(sb['path'])['binding']==sb,'Accepted CPU-only executor scope');scope=read(sb['path']);design=read(scope['acquisition_design_binding']['path']);candidate=read(scope['candidate_math_binding']['path']);old=read(OLD+'protocol_v1.json')
    for key in ('acquisition_design_binding','candidate_math_binding','independent_review_binding','certificate_helper_binding'):b=scope[key];c.require(c.snapshot(b['path'])['binding']==b,'Admitted fixed design/helper binding')
    for row in old['sources']+old['protected']:c.verify(row)
    g_review=read('logs/e414_clock35_repair_20261018/author_review_v1.json');g=g_review['gradient_map'];c.require(g['binding']==scope['gradient_binding'] and c.identity(c.plain(ROOT/g['binding']['path']))==scope['gradient_identity'] and design['positive_raw_normalizer']==candidate['positive_raw_normalizer']==math.sqrt(g_review['descriptive_parameter_information']['squared_norm']),'Actual new gradient identity/norm, no full read')
    base=(ROOT/'assets/probe_e404_direction_v1.py').read_text('utf8');worker=rename(base)
    worker=once(worker,"BATCH_NS='logs/e417_certificate_direction_preparation_20261018'","BATCH_NS='"+NS+"'")
    worker=once(worker,'DIRECTION_INDEX=20','DIRECTION_INDEX=21');worker=once(worker,'DIRECTION_INDEX==20','DIRECTION_INDEX==21')
    worker=once(worker,"SCOPE='ONE_E417_NEW_CERTIFICATE_DIRECTION_AND_CPU_TOTAL_600_SECONDS'","SCOPE='"+SCOPE+"'")
    worker=once(worker,'development_sampling_qpc_contract_e305_v1','development_sampling_qpc_contract_e414_v1')
    worker=once(worker,"protocol['owner_seconds']==600","protocol['owner_seconds']==2100");worker=once(worker,"protocol['CPU_seconds']==80","protocol['CPU_seconds']==240")
    worker=once(worker,"    began=time.monotonic();last=qpc.require_domain(d,clock.sample());job=proc=construction=cleanup=None;errors=[];result=None", "    phase=load('GPU_phase_deadline_v1.json');reference=load('stable_parameter_reference_v1.json')\n    require(phase['descriptor']==d and phase['reference_binding']==snapshot(NS+'/stable_parameter_reference_v1.json')['binding'] and reference['status']=='PASS_E417_FULL_PARAMETER_REFERENCE_FROZEN_BEFORE_JVP' and reference['raw_JVP_not_observed'],'Actual frozen parameter references before GPU')\n    gpu_deadline=phase['supervisor_deadline_tick']\n    began=time.monotonic();last=qpc.require_domain(d,clock.sample());job=proc=construction=cleanup=None;errors=[];result=None")
    c.require(worker.count("d['owner_start_tick']+480*d['frequency_hz']")==2,'Two actual GPU deadline uses');worker=worker.replace("d['owner_start_tick']+480*d['frequency_hz']",'gpu_deadline')
    worker=once(worker,'from assets.signed_direction_e417_v1 import Materializer','from assets.reference_first_direction_e417_v1 import Materializer')
    worker=once(worker,'    direction=signed.direction;signed_receipt=signed.receipt()',"    direction=signed.direction;signed_receipt=signed.receipt()\n    reference=load('stable_parameter_reference_v1.json')\n    require(signed_receipt['rounded_direction_named_digest']==reference['rounded_direction_named_digest'],'Actual CPU/GPU same rounded direction names/shapes/bytes')\n    require(abs(signed_receipt['actual_g_dot_constructed_d']-reference['new_composite_adjoint'])<=1e-12+1e-10*abs(reference['new_composite_adjoint']),'Actual self pairing versus frozen stable reference')")
    worker=once(worker,'actual_counts=calls,raw_binding=capture_binding,anchor_input=anchor_input,',"reference_binding=snapshot(NS+'/stable_parameter_reference_v1.json')['binding'],actual_counts=calls,raw_binding=capture_binding,anchor_input=anchor_input,")
    worker=worker.replace('shared600','shared2100').replace('shared480 phase','phase-relative480 within owner1780')
    adapter=(ROOT/'assets/directional_response_forward_ad_e404_v1.py').read_text('utf8')
    protection=rename((ROOT/'assets/column_protection_e404_v1.py').read_text('utf8'))
    # Keep exact13 primal/9 tangent/history checks. Replace unstable recovered
    # BLAS primary values by the already E407-validated Decimal recovery rule.
    data=(ROOT/'assets/one_direction_data_e384_v1.py').read_text('utf8')
    data=once(data,"expected_response=np.array(spec['expected_native_adjoint_response'])[:,direction_index]","expected_response=np.array(spec['actual_stable_expected_native28'])")
    c.require(data.count('ctx.prec=60')==2,'Original two Decimal contexts');data=data.replace('ctx.prec=60','ctx.prec=100')
    data=once(data,"            independent=sum((Decimal.from_float(float(a))*b for a,b in zip(coeff[k],dots)),Decimal(0))", "            independent=Decimal.from_float(float(spec['native_chain_factors'][k]))*sum((Decimal.from_float(float(a))*b for a,b in zip(spec['recovery28_from_current20'][k],dots)),Decimal(0))")
    data=once(data,"        arithmetic_error=abs(value-independent_float)","        diagnostic_BLAS_value=value\n        arithmetic_error=abs(value-independent_float)\n        value=independent_float")
    data=once(data,"rows.append(dict(metric=spec['metric_order'][k],observed_JVP_adjoint=value,", "rows.append(dict(metric=spec['metric_order'][k],observed_JVP_adjoint=value,diagnostic_BLAS_adjoint=diagnostic_BLAS_value,")
    for path,text in ((PROBE,worker),(ADAPTER,adapter),(PROTECTION,protection),(DATA,data)):publish(path,text)
    # Insert the actual2100-descriptor native stop functions before CLI dispatch.
    coord=(ROOT/COORD).read_text('utf8');oldcoord=(ROOT/'logs/run_e414_composite22_vjp_pipeline_20261018_v1.py').read_text('utf8');functions=oldcoord[oldcoord.index('def native_smoke_parent():'):oldcoord.index("if __name__=='__main__':")]
    marker='# Actual2100-descriptor nested native stop/cleanup functions are copied from\n# the independently admitted E414 implementation by the CPU source builder.\n'
    coord=once(coord,marker,functions);ast.parse(coord);(ROOT/COORD).write_text(coord,'utf8')
    # The exact forward AD and capture/restoration path remain the old genuine
    # implementation. The new tangent source/digest and timing are the changes.
    c.require((ROOT/ADAPTER).read_text('utf8')==adapter,'Actual forward AD adapter unchanged')
    for a,z in [('    def source_probe():','    torch.cuda.synchronize();start=clock.sample()'),('    torch.cuda.synchronize();start=clock.sample()',"    receipt=dict(status=")]:
        oldblock=rename(base[base.index(a):base.index(z,base.index(a))]);newblock=worker[worker.index(a):worker.index(z,worker.index(a))];c.require(oldblock==newblock,'Unchanged actual capture, source/RNG/object restore block')
    paths=[SOURCE,STREAM,REFERENCE,REVIEW,COORD,START,PROBE,ADAPTER,PROTECTION,DATA,'assets/stable_parameter_dot_e406_r2_v1.py','assets/certificate_column22_e416_v1.py','assets/certificate_new_column_e403_v1.py','assets/development_sampling_qpc_contract_e414_v1.py','assets/development_sampling_owned_clock_e414_v1.py','assets/finalize_e417_reference_first_preparation_v1.py']
    allpaths=list(dict.fromkeys([r['binding']['path'] for r in old['sources']]+paths));sources=[c.snapshot(path) for path in allpaths]
    packetpath='logs/e411_certificate22_information_20261018/prospective_certificate22_composite_math_packet_v1.json';packet=read(packetpath)
    replace={'direction':scope['gradient_binding']['path'],'normal_spec':'logs/e379_directional_response_feasibility_20261018_v2/archived_normals_and_adjoint_expectations_v1.json','acquisition_design':scope['acquisition_design_binding']['path'],'signed_source_admission':'logs/e414_clock35_repair_20261018/author_review_v1.json','certificate_packet':packetpath,'certificate':packet['original_certificate_binding']['path'],'primitive_model':packet['original_model_binding']['path'],'accepted_CPU_scope':sb['path']}
    mats=[]
    for row in old['materials']:
        if row['role'] in ('signed_prediction','extra_output_seed'):continue
        r=dict(row) if row['role'] not in replace else dict(role=row['role'],**c.snapshot(replace[row['role']]));mats.append(r)
        if r['binding']['bytes']<4<<20:c.verify(dict(binding=r['binding'],identity=r['identity']))
        else:c.require(c.identity(c.plain(ROOT/r['binding']['path']))==r['identity'],'Large original input identity, full SHA deferred')
    for role,path in [('old_output_seed','logs/e400_composite_output_cotangent_20261018/one_composite_output_cotangent_v1.npz'),('new_output_seed','logs/e412_certificate22_output_cotangent_20261018/one_composite_output_cotangent_v1.npz')]:mats.append(dict(role=role,**c.snapshot(path)))
    newrow=dict(role='new_composite22',binding=g['binding'],identity=scope['gradient_identity'],named_digest=g['named_digest']);rows=[newrow]+scope['original21_map_rows']
    for row in rows:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'All22 full parameter identities')
    OUT.mkdir();protocol=dict(old,status='PREPARED_E417_REFERENCE_FIRST_SINGLE_JVP_CPU_ONLY',sources=sources,materials=mats,direction_index=21,direction_sign=-1,direction_metric='negative_admitted22_term_composite_gradient',direction_raw_norm=design['positive_raw_normalizer'],direction_raw_squared_norm=g_review['descriptive_parameter_information']['squared_norm'],direction_named_digest=g['named_digest'],signed_gradient_binding=g['binding'],owner_seconds=2100,whole_case_seconds=2100,worker_seconds=480,watchdog_seconds=500,CPU_seconds=240,reference_CPU_seconds=1300,cleanup_reserve_seconds=60,reference_before_GPU_required=True,reference_CPU_latest_owner_second=1300,GPU_independent_latest_owner_second=1800,CPU_latest_owner_second=2040,clock_schema='development_sampling_owned_qpc_clock_e414_2100_v1',selection_rule='Fixed E416 mathematical negative new-composite direction; actual bytes must match independently frozen reference.',prospective_scope='One separately authorized35min reference-first single JVP,all30 adjoints/full physical protections/exact22 certificate review and cleanup; no parameter point,solve,update,training,retry or follow-on.',physical_preflight='ONLY_HISTORICAL_REAL_PREFIX_AND_CAPTURE_NO_NEW_DIRECTION_AD_OR_GPU')
    pb=save('protocol_v1.json',protocol);manifest=read(next(r['binding']['path'] for r in mats if r['role']=='manifest'))
    rp=save('CPU_reference_plan_v1.json',dict(status='FROZEN_REFERENCE_BEFORE_OUTPUT_FULL22_FILES',protocol_binding=pb,source_binding=c.snapshot(REFERENCE)['binding'],parameter_maps=rows,named_layout=manifest['named_layout'],normal_spec_binding=c.snapshot(replace['normal_spec'])['binding'],CPU_seconds=1300,CPU_latest_owner_second=1300,CPU_RSS_bytes=2<<30,BLAS_threads=1,stable_products=23,full_bytes=27463431424,no_new_JVP_output_before_reference=True,no_normalized_archived_pairing_substitution=True))
    cp=save('CPU_review_plan_v1.json',dict(status='FROZEN_NATIVE28_PLUS_TWO_COMPOSITES_AND_FULL_PROTECTION_REVIEW',protocol_binding=pb,source_binding=c.snapshot(REVIEW)['binding'],CPU_seconds=240,latest_owner_second=2040,CPU_RSS_bytes=2<<30,preflight_full_map_reads=0,preflight_worker_seconds=90,preflight_parent_seconds=110,new_JVPs_currently_unknown=True,training_authorized=False))
    from assets.worker_platform_cache_e390_v1 import collect
    save('CPU_preflight_platform_metadata_v1.json',dict(actual_metadata=collect()))
    save('CPU_preparation_plan_v1.json',dict(status='CPU_ONLY_REAL_HISTORICAL_PREFIX_AND_CAPTURE_PREFLIGHT',protocol_binding=pb,reference_plan_binding=rp,CPU_plan_binding=cp,accepted_scope_binding=sb,old_capture_binding=c.snapshot('logs/e404_certificate_direction_preparation_20261018/direction_primal_and_tangent_v1.npz')['binding'],old_stable28_binding=c.snapshot('logs/e407_stable_native_reference_20261018_r2/uniform_stable_native28_reference_v2.json')['binding'],old_raw_normalizer=read('logs/e404_certificate_direction_preparation_20261018/signed_direction_materialization_v1.json')['positive_raw_normalizer'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,no_new_candidate_coordinates_materialized=True))
    c.require(time.monotonic()-began<90,'CPU source build90sec');c.framework_free();print(json.dumps(dict(status='PASS_E417_SOURCES_BUILT_NO_GPU',protocol=pb)),flush=True)

def preflight_worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_preparation_plan_v1.json');protocol=load('protocol_v1.json');refplan=load('CPU_reference_plan_v1.json');token=load('CPU_preflight_attempt_v1.json');c.require(os.getppid()==token['parent_pid'],'Original CPU preflight owner')
    newpath=str(ROOT/protocol['signed_gradient_binding']['path']).lower()
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):c.require(os.path.abspath(os.fsdecode(args[0])).lower()!=newpath,'Never open/read new candidate gradient during preparation')
    sys.addaudithook(audit)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'Real CPU prefix/capture90sec/2GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','datasets','trainers','scipy') for n in sys.modules),'No framework/model/AD/solver import')
    for row in protocol['sources']+protocol['protected']:c.verify(row,budget)
    for row in refplan['parameter_maps']:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Original map identities, not full reads')
    import builtins,symtable
    missing=[]
    for name,path in [('assets.reference_first_direction_e417_v1',STREAM),('assets.stable_parameter_dot_e406_r2_v1','assets/stable_parameter_dot_e406_r2_v1.py'),('assets.one_direction_data_e417_v1',DATA)]:
        module=importlib.import_module(name)
        def visit(table):
            for s in table.get_symbols():
                if s.is_referenced() and s.is_global() and s.get_name() not in module.__dict__ and not hasattr(builtins,s.get_name()):missing.append(name+':'+s.get_name())
            for child in table.get_children():visit(child)
        visit(symtable.symtable((ROOT/path).read_text('utf8'),path,'exec'))
    c.require(not missing,'Complete real arithmetic helper dependencies: '+str(missing))
    from assets.reference_first_direction_e417_v1 import stream_reference,native_reference
    rows=[refplan['parameter_maps'][-1]]+refplan['parameter_maps'][1:]
    result=stream_reference(np,rows,refplan['named_layout'],plan['old_raw_normalizer'],budget,c.require,c.identity,c.plain,prefix_only=True)
    samples=result.pop('exact_samples');unpack=lambda r:F(int(r['numerator']),int(r['denominator']))
    c.require(len(samples)==5888 and all(unpack(r['exact_product'])==unpack(r['expanded_product']) and unpack(r['difference'])==0 for r in samples),'All5888 historical real-coordinate exact products')
    spec=read(refplan['normal_spec_binding']['path']);partial=native_reference(spec,result['products'][:20],result['arithmetic_allowances'][:20]);c.require(len(partial)==28,'Entire recovery helper path on historical prefix, not new expectations')
    from assets.one_direction_data_e417_v1 import review_capture
    material={r['role']:r for r in protocol['materials']}
    with np.load(ROOT/plan['old_capture_binding']['path'],allow_pickle=False) as z:capture={k:z[k].copy() for k in z.files}
    with np.load(ROOT/material['anchor_raw']['binding']['path'],allow_pickle=False) as z:archive={k:z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
    with np.load(ROOT/material['normals']['binding']['path'],allow_pickle=False) as z:normals=z['normals'].copy()
    oldref=read(plan['old_stable28_binding']['path']);historical_spec=dict(spec,actual_stable_expected_native28=[row['stable_expected_native_adjoint'] for row in oldref['native28']])
    replay=review_capture(np,capture,archive,normals,historical_spec,protocol,budget,c.require,direction_index=20)
    from assets import probe_e417_direction_v1 as p
    qpc,*unused=p.helpers();clock=qpc.clock_module().NativeQPC();s=clock.sample();birth,seconds=c.native_birth();d=qpc.clock_module().make_descriptor(s,owner_nonce=uuid.uuid4().hex,owner_pid=os.getpid(),owner_create_time=seconds,wall_seconds=2100);qpc.validate_descriptor(d)
    coordinator=importlib.import_module('logs.run_e417_direction_pipeline_20261018_v1');c.require(coordinator.make_clock(2100)[-1]['wall_seconds']==2100,'Actual future coordinator constructor, not a shorter substitute')
    budget();b=save('CPU_preflight_v1.json',dict(status='PASS_E417_REAL_HISTORICAL_PREFIX_AND_REFERENCE_REVIEW_PATHS',unresolved_dependencies=missing,historical_prefix_result=result,exact_product_samples=samples,exact_real_sample_count=5888,historical_actual28_capture_replay=replay,actual2100_constructor_checked=True,actual2100_descriptor=d,complete_raw20_native28_recovery_helper_exercised=True,old_parameter_files_partially_read=21,prefix_stream_bytes=result['bytes_read'],full_parameter_map_reads=0,new_candidate_coordinates_materialized=0,new_direction_file_or_tensor=False,new_GPU_calls=0,new_model_calls=0,new_JVPs=0,new_VJPs=0,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak))
    print(json.dumps(dict(status='PASS_E417_CPU_PREFLIGHT',binding=b)),flush=True)

def preflight():
    c.framework_free();began=time.monotonic();c.require(not (OUT/'CPU_preflight_attempt_v1.json').exists(),'One real CPU preflight');save('CPU_preflight_attempt_v1.json',dict(parent_pid=os.getpid(),worker_seconds=90,parent_seconds=110,new_GPU_calls=0))
    unused,jobs,closer,support=c.helpers();proc=job=construction=cleanup=None;errors=[]
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'CPU parent110/STOP')
        if job is not None:
            m=job.members();c.require(len(m)<=1 and sum(r['rss_bytes'] for r in m.values())<2<<30,'One CPU process2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_preflight_stdout.txt').open('xb') as out,(OUT/'CPU_preflight_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--preflight-worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_preflight_v1.json')['status']=='PASS_E417_REAL_HISTORICAL_PREFIX_AND_REFERENCE_REVIEW_PATHS','Actual historical input preflight completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    b=save('CPU_preflight_outcome_v1.json',dict(status='PASS_E417_CPU_PREFLIGHT_RESOURCES_CLOSED' if not errors else 'STOP_E417_CPU_PREFLIGHT_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,new_GPU_calls=0));print(json.dumps(dict(binding=b,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--build']:build()
    elif sys.argv[1:]==['--preflight']:sys.exit(preflight())
    elif sys.argv[1:]==['--preflight-worker']:preflight_worker()
    else:raise SystemExit('CPU-only modes')
