"""CPU-only genuine-input preparation for direction22, without candidate reads."""
from pathlib import Path
from fractions import Fraction as F
import ast,importlib,json,math,os,re,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/prepare_e428_reference_first_sources_v1.py'
NS='logs/e428_reference_first_direction23_preparation_20261018';OUT=ROOT/NS
PROBE='assets/probe_e428_direction_v1.py';ADAPTER='assets/directional_response_forward_ad_e428_v1.py';DATA='assets/one_direction_data_e428_v1.py';PROTECTION='assets/column_protection_e428_v1.py'
COORD='logs/run_e428_direction_pipeline_20261018_v1.py';START='assets/start_e428_direction_v1.py';REVIEW='assets/audit_e428_direction_v1.py';REFERENCE='assets/reference_e428_before_jvp_v1.py';STREAM='assets/reference_first_direction_e428_v1.py';FINAL='assets/finalize_e428_reference_first_preparation_v1.py'
OLD='logs/e417_reference_first_direction_preparation_20261018/';PRIOR='logs/e427_parameter23_information_20261018/'
SCOPE='ONE_E428_REFERENCE_FIRST_DIRECTION_AND_CPU_TOTAL_2100_SECONDS'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Bounded preparation metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def once(text,old,new):c.require(text.count(old)==1,'Unique source adaptation: '+old[:90]);return text.replace(old,new)
def rename(text):return text.replace('e417_reference_first_direction_preparation_20261018','e428_reference_first_direction23_preparation_20261018').replace('e417','e428').replace('E417','E428')
def fn(text,name):return next(n for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)

def build_sources():
    texts={}
    for path in (PROBE,ADAPTER,DATA,PROTECTION,COORD,START,REFERENCE,STREAM):
        old=path.replace('e428','e417');text=rename((ROOT/old).read_text('utf8'))
        if path==PROBE:text=text.replace('DIRECTION_INDEX=21','DIRECTION_INDEX=22').replace('DIRECTION_INDEX==21','DIRECTION_INDEX==22')
        elif path==STREAM:
            class Dimensions(ast.NodeTransformer):
                def visit_FunctionDef(self,node):
                    if node.name=='stream_reference':return self.generic_visit(node)
                    return node
                def visit_Constant(self,node):
                    if type(node.value) is int and node.value in (21,22,23):return ast.copy_location(ast.Constant(value=node.value+1),node)
                    if isinstance(node.value,str):return ast.copy_location(ast.Constant(value=node.value.replace('Twenty-two','Twenty-three').replace('and22 EOFs','and23 EOFs').replace('All22 complete','All23 complete')),node)
                    return node
                def visit_keyword(self,node):
                    node=self.generic_visit(node)
                    if node.arg=='all22_full_SHA_and_named_verified':node.arg='all23_full_SHA_and_named_verified'
                    return node
            text=ast.unparse(ast.fix_missing_locations(Dimensions().visit(ast.parse(text))))+'\n'
        elif path==REFERENCE:
            text=text.replace('coords*22*8','coords*23*8').replace('full22_file_bindings','full23_file_bindings').replace('all22_full_SHA_and_named_verified','all23_full_SHA_and_named_verified')
            text=re.sub(r"result\['products'\]\[(21|22)\]",lambda m:"result['products'][%d]"%(int(m[1])+1),text)
            text=once(text,"old_composite_adjoint=result['products'][20],","old_composite_adjoint=result['products'][20],middle_composite_adjoint=result['products'][21],")
        elif path==COORD:
            text=text.replace('all22_full_SHA_and_named_verified','all23_full_SHA_and_named_verified').replace('27463431424','28711769216').replace('JVP30','JVP31').replace('all30','all31').replace('All30','All31')
        elif path==START:
            text=text.replace('JVP30','JVP31').replace('All22 full map','All23 full map').replace('Separate direct human authorization','Standing human authorization bound to')
            guard='''def prelaunch_resources():
    import ctypes,shutil
    result=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
    values=[v.strip() for v in result.stdout.strip().split(',')]
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    memory=Memory();memory.length=ctypes.sizeof(memory);ok=ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory));disk=shutil.disk_usage(ROOT).free
    passed=result.returncode==0 and len(values)==3 and values[:2]==[p.UUID,p.GPU_NAME] and int(values[2])>=10240 and ok and memory.available>=16<<30 and disk>=16<<30
    return dict(status='PASS_PRELAUNCH_RESOURCES' if passed else 'WAIT_RESOURCES_ATTEMPT_UNCONSUMED',passed=bool(passed),gpu_stdout=result.stdout,gpu_stderr=result.stderr,free_host_bytes=memory.available,free_disk_bytes=disk,GPU_started=False,reference_started=False)


'''
            text=text.replace('def launch():',guard+'def launch():')
            text=once(text,"    p.require(not (p.OUT/'root_attempt_v1.json').exists(),'One case, no automatic retry');", "    inventory=prelaunch_resources()\n    if not inventory['passed']:print(json.dumps(inventory),flush=True);return 2\n    p.save('prelaunch_resource_inventory_v1.json',inventory)\n    p.require(not (p.OUT/'root_attempt_v1.json').exists(),'One case, no automatic retry');")
        texts[path]=text
    text=rename((ROOT/'assets/audit_e417_direction_v1.py').read_text('utf8'))
    text=text.replace('direction_index=21','direction_index=22').replace('actual_direction_index=21','actual_direction_index=22').replace('JVP30','JVP31').replace('all30','all31').replace('composite2_rows','composite3_rows')
    start=text.index('    extras=[]');end=text.index("    from assets.column_protection_e428_v1 import protect",start)
    text=text[:start]+"    extras=review_composites(np,captured,material,ref,protocol,p.require,ROOT)\n    p.save('all3_composite_adjoint_review_v1.json',dict(rows=extras,reference_binding=w['reference_binding']))\n"+text[end:]
    text=text.replace('from assets.certificate_column22_e416_v1 import evaluate','from assets.certificate_column23_e427_v1 import evaluate').replace("certificate['negative_at_inherited_numeric_agreement_limits']","certificate['exact_entry_float']+certificate['inherited_numeric_agreement_envelope']<0")
    text=once(text,"    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live", "    physical=p.read(protection['path']);eye=next(row for row in physical['raw_face_coordinates'] if (row['frame'],row['channel_index'])==(5,9))\n    p.require(eye['raw_coordinate_plus_derivative']==eye['lower_slack_plus_derivative'],'Explicit original raw-eye lower response')\n    p.save('original_eye_lower_response_v1.json',dict(row=eye,certificate_binding=cb,no_finite_step_claim=True))\n    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live")
    helper='''def review_composites(np,captured,material,ref,protocol,require,root):
    rows=[]
    for role,key in [('old_output_seed','old_composite_adjoint'),('middle_output_seed','middle_composite_adjoint'),('new_output_seed','new_composite_adjoint')]:
        with np.load(root/material[role]['binding']['path'],allow_pickle=False) as z:q=z['cotangent'].reshape(-1).copy();anchor=z['original_anchor_committed'].copy()
        require(np.array_equal(anchor,captured['primal_committed']),'Same genuine E346 seed anchor')
        v=captured['tangent_committed'].reshape(-1);observed=math.fsum(float(a)*float(b) for a,b in zip(q,v))
        with localcontext() as ctx:
            ctx.prec=100;independent=sum((Decimal.from_float(float(a))*Decimal.from_float(float(b)) for a,b in zip(q,v)),Decimal(0))
        want=ref[key];limit=protocol['adjoint_abs_tolerance']+protocol['adjoint_rel_tolerance']*abs(want)
        rows.append(dict(composite=key,expected=want,observed=observed,Decimal100_observed=str(independent),numeric_limit=limit,passed=max(abs(observed-want),abs(float(independent)-want))<=limit))
    require(len(rows)==3 and all(row['passed'] for row in rows),'All3 actual composite adjoints at original gates')
    return rows


'''
    pos=text.index('def main():');text=text[:pos]+helper+text[pos:];texts[REVIEW]=text
    for path,text in texts.items():ast.parse(text);c.require(not (ROOT/path).exists(),'Fresh E428 source: '+path)
    # Actual AD, capture and restoration remain the admitted implementation.
    oldworker=(ROOT/'assets/probe_e417_direction_v1.py').read_text('utf8');worker=texts[PROBE]
    for first,last in [('    def source_probe():','    torch.cuda.synchronize();start=clock.sample()'),('    torch.cuda.synchronize();start=clock.sample()',"    receipt=dict(status=")]:
        c.require(rename(oldworker[oldworker.index(first):oldworker.index(last,oldworker.index(first))])==worker[worker.index(first):worker.index(last,worker.index(first))],'Unchanged actual forward AD/capture/restoration block')
    c.require(texts[ADAPTER]==(ROOT/'assets/directional_response_forward_ad_e417_v1.py').read_text('utf8'),'True forward AD adapter byte-identical')
    oldstream=(ROOT/'assets/reference_first_direction_e417_v1.py').read_text('utf8')
    for name in ('rounded_direction','Materializer','native_reference'):
        c.require(ast.dump(fn(oldstream,name),include_attributes=False)==ast.dump(fn(texts[STREAM],name),include_attributes=False),'Same real materialization/native recovery AST: '+name)
    for path,text in texts.items():
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    return list(texts)

def build():
    c.framework_free();began=time.monotonic();c.require(not OUT.exists(),'Fresh E428 namespace')
    prior=read(PRIOR+'execution_summary_20261018_v1.json');sb=prior['next_CPU_scope_binding'];c.require(c.snapshot(sb['path'])['binding']==sb,'Accepted CPU preparation scope');scope=read(sb['path'])
    prohibited=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith('.bin'):
            prohibited.append(os.fsdecode(args[0]));raise RuntimeError('No parameter map opens during source build')
    sys.addaudithook(audit)
    for key in ('acquisition_design_binding','candidate_math_binding','independent_review_binding','certificate_helper_binding'):
        b=scope[key];c.require(c.snapshot(b['path'])['binding']==b,'Bound admitted design/helper')
    design=read(scope['acquisition_design_binding']['path']);old=read(OLD+'protocol_v1.json');gr=read('logs/e425_composite23_vjp_preparation_20261018/author_review_v1.json');g=gr['gradient_map']
    c.require(scope['new_GPU_run_not_part_of_this_CPU_preparation'] and g['binding']==scope['gradient_binding'] and c.identity(c.plain(ROOT/g['binding']['path']))==scope['gradient_identity'] and design['positive_raw_normalizer']==math.sqrt(gr['descriptive_parameter_information']['squared_norm']),'Actual fixed g23 identity/norm only; no map read')
    for row in old['sources']+old['protected']:c.verify(row)
    paths=build_sources();allpaths=list(dict.fromkeys([r['binding']['path'] for r in old['sources']]+paths+[SOURCE,FINAL,'assets/certificate_column23_e427_v1.py']))
    sources=[c.snapshot(path) for path in allpaths];packetpath='logs/e423_certificate23_information_20261018/prospective_certificate23_composite_math_packet_v1.json';packet=read(packetpath)
    replacements={'acquisition_design':scope['acquisition_design_binding']['path'],'signed_source_admission':'logs/e425_composite23_vjp_preparation_20261018/author_review_v1.json','certificate_packet':packetpath,'certificate':packet['original_certificate_binding']['path'],'primitive_model':packet['original_model_binding']['path'],'accepted_CPU_scope':sb['path']}
    mats=[]
    for row in old['materials']:
        if row['role'] in ('old_output_seed','new_output_seed'):continue
        if row['role']=='direction':r=dict(role='direction',binding=g['binding'],identity=scope['gradient_identity'])
        elif row['role'] in replacements:r=dict(role=row['role'],**c.snapshot(replacements[row['role']]))
        else:r=dict(row)
        mats.append(r)
        if r['binding']['bytes']<4<<20:c.verify(dict(binding=r['binding'],identity=r['identity']))
        else:c.require(c.identity(c.plain(ROOT/r['binding']['path']))==r['identity'],'Large input identity only, runtime full hash deferred')
    for role,b in zip(('old_output_seed','middle_output_seed','new_output_seed'),scope['composite_seed_bindings']):
        r=c.snapshot(b['path']);c.require(r['binding']==b,'All3 actual original output seed bindings');mats.append(dict(role=role,**r))
    rows=[dict(role='new_composite23',binding=g['binding'],identity=scope['gradient_identity'],named_digest=g['named_digest'])]+scope['original22_map_rows']
    c.require(len(rows)==23 and len({r['binding']['path'] for r in rows})==23,'Exactly23 future full streams')
    for row in rows:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'All23 original map identities only')
    OUT.mkdir();protocol=dict(old,status='PREPARED_E428_REFERENCE_FIRST_DIRECTION23_CPU_ONLY',sources=sources,materials=mats,direction_index=22,direction_sign=-1,direction_metric='negative_admitted23_term_composite_gradient',direction_raw_norm=design['positive_raw_normalizer'],direction_raw_squared_norm=gr['descriptive_parameter_information']['squared_norm'],direction_named_digest=g['named_digest'],signed_gradient_binding=g['binding'],selection_rule='Fixed E427 mathematical negative-g23; same rounded full named digest in CPU reference and GPU.',prospective_scope='One inclusive2100sec reference-first JVP31/full protection/exact23 certificate review and cleanup; no point,solve,VJP,update,training,retry or follow-on.',expected_adjoint_count=31,repeated_duration_confirmation_required=False)
    pb=save('protocol_v1.json',protocol);manifest=read(next(r['binding']['path'] for r in mats if r['role']=='manifest'))
    rp=save('CPU_reference_plan_v1.json',dict(status='FROZEN_REFERENCE_BEFORE_OUTPUT_FULL23_FILES',protocol_binding=pb,source_binding=c.snapshot(REFERENCE)['binding'],parameter_maps=rows,named_layout=manifest['named_layout'],normal_spec_binding=next(r['binding'] for r in mats if r['role']=='normal_spec'),CPU_seconds=1300,CPU_latest_owner_second=1300,CPU_RSS_bytes=2<<30,BLAS_threads=1,stable_products=24,full_bytes=28711769216,no_new_JVP_output_before_reference=True,no_normalized_archived_pairing_substitution=True))
    cp=save('CPU_review_plan_v1.json',dict(status='FROZEN_NATIVE28_PLUS_THREE_COMPOSITES_AND_FULL_PROTECTION_REVIEW',protocol_binding=pb,source_binding=c.snapshot(REVIEW)['binding'],CPU_seconds=240,latest_owner_second=2040,CPU_RSS_bytes=2<<30,expected_adjoints=31,preflight_full_map_reads=0,new_JVP_currently_unknown=True,training_authorized=False))
    from assets.worker_platform_cache_e390_v1 import collect
    save('CPU_preflight_platform_metadata_v1.json',dict(actual_metadata=collect()))
    historical='logs/e419_frozen_reference_resume_20261018/';oldref='logs/e417_reference_first_direction_preparation_20261018/stable_parameter_reference_v1.json';oldproto=read(historical+'protocol_v1.json')
    save('CPU_preparation_plan_v1.json',dict(status='CPU_ONLY_HISTORICAL_REAL_PREFIX_AND31_CAPTURE_PATHS',protocol_binding=pb,reference_plan_binding=rp,CPU_plan_binding=cp,accepted_scope_binding=sb,old_capture_binding=c.snapshot(historical+'direction_primal_and_tangent_v1.npz')['binding'],old_reference_binding=c.snapshot(oldref)['binding'],old_physical_report_binding=c.snapshot(historical+'complete173_and_atomic_protection_v1.json')['binding'],old_raw_normalizer=oldproto['direction_raw_norm'],old_new23_pair_review_binding=c.snapshot('logs/e424_certificate23_output_cotangent_20261018/independent_serialized_output23_and22_pairings_v1.json')['binding'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,no_new_candidate_coordinates_materialized=True,prohibited_build_parameter_opens=prohibited))
    c.require(not prohibited and time.monotonic()-began<90,'CPU build90sec and no parameter opens');c.framework_free();print(json.dumps(dict(status='PASS_E428_BUILT_NO_GPU',protocol_binding=pb)),flush=True)

def preflight_worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_preparation_plan_v1.json');protocol=load('protocol_v1.json');refplan=load('CPU_reference_plan_v1.json');token=load('CPU_preflight_attempt_v1.json');c.require(os.getppid()==token['parent_pid'],'Owned CPU preflight identity')
    target=os.path.normcase(os.path.abspath(ROOT/protocol['signed_gradient_binding']['path']));forbidden=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.path.normcase(os.path.abspath(os.fsdecode(args[0])))==target:
            forbidden.append(target);raise RuntimeError('New candidate gradient must never be opened in CPU preparation')
    sys.addaudithook(audit)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'Real CPU90/2GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','datasets','trainers','scipy') for n in sys.modules),'No model/AD/solver imports')
    for row in protocol['sources']+protocol['protected']:c.verify(row,budget)
    for row in refplan['parameter_maps']:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'All23 original identities only')
    import builtins,symtable
    missing=[]
    for name,path in [('assets.reference_first_direction_e428_v1',STREAM),('assets.stable_parameter_dot_e406_r2_v1','assets/stable_parameter_dot_e406_r2_v1.py'),('assets.one_direction_data_e428_v1',DATA),('assets.audit_e428_direction_v1',REVIEW)]:
        module=importlib.import_module(name)
        def visit(table):
            for symbol in table.get_symbols():
                if symbol.is_referenced() and symbol.is_global() and symbol.get_name() not in module.__dict__ and not hasattr(builtins,symbol.get_name()):missing.append(name+':'+symbol.get_name())
            for child in table.get_children():visit(child)
        visit(symtable.symtable((ROOT/path).read_text('utf8'),path,'exec'))
    c.require(not missing,'All actual reference and review dependencies resolved: '+str(missing))
    from assets.reference_first_direction_e428_v1 import stream_reference,native_reference
    # Explicit old-g22 arithmetic probe, never open new g23 or fabricate a result.
    rows=[refplan['parameter_maps'][-1]]+refplan['parameter_maps'][1:]
    result=stream_reference(np,rows,refplan['named_layout'],plan['old_raw_normalizer'],budget,c.require,c.identity,c.plain,prefix_only=True)
    samples=result.pop('exact_samples');unpack=lambda r:F(int(r['numerator']),int(r['denominator']))
    c.require(len(samples)==6144 and all(unpack(r['exact_product'])==unpack(r['expanded_product']) and unpack(r['difference'])==0 for r in samples),'All6144 genuine historical coordinate products exact')
    spec=read(refplan['normal_spec_binding']['path']);partial=native_reference(spec,result['products'][:20],result['arithmetic_allowances'][:20]);c.require(len(partial)==28,'Genuine prefix exercises full native recovery, no new expectation')
    for key in ('old_capture_binding','old_reference_binding','old_new23_pair_review_binding','old_physical_report_binding'):
        c.require(c.snapshot(plan[key]['path'],budget)['binding']==plan[key],'Bound genuine historical capture/reference')
    material={r['role']:r for r in protocol['materials']}
    with np.load(ROOT/plan['old_capture_binding']['path'],allow_pickle=False) as z:captured={k:z[k].copy() for k in z.files}
    with np.load(ROOT/material['anchor_raw']['binding']['path'],allow_pickle=False) as z:archive={k:z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
    with np.load(ROOT/material['normals']['binding']['path'],allow_pickle=False) as z:normals=z['normals'].copy()
    oldref=read(plan['old_reference_binding']['path']);historical_spec=dict(spec,actual_stable_expected_native28=[r['stable_expected_native_adjoint'] for r in oldref['native28']])
    from assets.one_direction_data_e428_v1 import review_capture
    historical=review_capture(np,captured,archive,normals,historical_spec,protocol,budget,c.require,direction_index=21)
    from assets.audit_e428_direction_v1 import review_composites
    saved_pairs=read(plan['old_new23_pair_review_binding']['path'])['all22_real_JVP_pairs'];c.require(len(saved_pairs)==22 and saved_pairs[21]['direction_index']==21,'Existing real direction21/new23 output pairing')
    historical_ref=dict(old_composite_adjoint=oldref['old_composite_adjoint'],middle_composite_adjoint=oldref['new_composite_adjoint'],new_composite_adjoint=saved_pairs[21]['actual_admitted_q_dot_saved_JVP'])
    extra=review_composites(np,captured,material,historical_ref,protocol,c.require,ROOT)
    from assets.certificate_column23_e427_v1 import evaluate
    get=lambda role:read(material[role]['binding']['path'])
    certificate=evaluate(read(plan['old_physical_report_binding']['path']),get('certificate_packet'),get('certificate'),get('primitive_model'),get('protection_numeric_plan'),c.require)
    c.require(unpack(certificate['exact_certificate_new_entry'])==0 and certificate['actual_machine_coefficient_new_entry']==get('certificate_packet')['actual_rounded_coefficient_projected_expectation_exact'][21],'Real historical23-term certificate/eye helper replay; not new direction data')
    from assets import probe_e428_direction_v1 as p
    qpc,*unused=p.helpers();clock=qpc.clock_module().NativeQPC();s=clock.sample();birth,seconds=c.native_birth();d=qpc.clock_module().make_descriptor(s,owner_nonce=uuid.uuid4().hex,owner_pid=os.getpid(),owner_create_time=seconds,wall_seconds=2100);qpc.validate_descriptor(d)
    coord=importlib.import_module('logs.run_e428_direction_pipeline_20261018_v1');c.require(coord.make_clock(2100)[-1]['wall_seconds']==2100,'Actual future2100 coordinator clock constructor')
    budget();c.require(not forbidden,'New candidate gradient never opened')
    b=save('CPU_preflight_v1.json',dict(status='PASS_E428_REAL_HISTORICAL_PREFIX_AND_REFERENCE_REVIEW_PATHS',unresolved_dependencies=missing,historical_prefix_result=result,exact_product_samples=samples,exact_real_sample_count=6144,historical_actual28_capture_replay=historical,historical_actual3_composite_replay=extra,historical31_adjoints_passed=True,historical23_certificate_and_raw_eye_review=certificate,actual2100_constructor_checked=True,actual2100_descriptor=d,complete_raw20_native28_recovery_helper_exercised=True,old_parameter_files_partially_read=22,prefix_stream_bytes=result['bytes_read'],full_parameter_map_reads=0,new_candidate_coordinates_materialized=0,prohibited_new_candidate_opens=forbidden,new_direction_file_or_tensor=False,new_GPU_calls=0,new_model_calls=0,new_JVPs=0,new_VJPs=0,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak))
    print(json.dumps(dict(status='PASS_E428_CPU_PREFLIGHT',binding=b)),flush=True)

def preflight():
    c.framework_free();began=time.monotonic();c.require(not (OUT/'CPU_preflight_attempt_v1.json').exists(),'One actual CPU preflight');save('CPU_preflight_attempt_v1.json',dict(parent_pid=os.getpid(),worker_seconds=90,parent_seconds=110,new_GPU_calls=0))
    unused,jobs,closer,support=c.helpers();job=process=construction=cleanup=None;errors=[]
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'CPU parent110/STOP')
        if job is not None:
            rows=job.members();c.require(len(rows)<=1 and sum(r['rss_bytes'] for r in rows.values())<2<<30,'One actual CPU worker2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_preflight_stdout.txt').open('xb') as out,(OUT/'CPU_preflight_stderr.txt').open('xb') as err:
            process=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--preflight-worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(process)
            while process.poll() is None:budget();time.sleep(.1)
        c.require(process.returncode==0 and load('CPU_preflight_v1.json')['historical31_adjoints_passed'],'Genuine historical prefix and31 adjoint paths passed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(process,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    b=save('CPU_preflight_outcome_v1.json',dict(status='PASS_E428_CPU_PREFLIGHT_RESOURCES_CLOSED' if not errors else 'STOP_E428_CPU_PREFLIGHT_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,new_GPU_calls=0));print(json.dumps(dict(binding=b,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--build']:build()
    elif sys.argv[1:]==['--preflight']:sys.exit(preflight())
    elif sys.argv[1:]==['--preflight-worker']:preflight_worker()
    else:raise SystemExit('CPU-only preparation modes')
