"""Prepare one real fixed23-output parameter VJP; CPU-only real-input preflight."""
from pathlib import Path
from fractions import Fraction as F
import ast,hashlib,json,math,os,re,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/build_e425_composite23_vjp_preparation_v1.py'
NS='logs/e425_composite23_vjp_preparation_20261018';OUT=ROOT/NS
PRIOR='logs/e424_certificate23_output_cotangent_20261018/'
OLD='logs/e414_clock35_repair_20261018/'
PROBE='assets/probe_e425_composite23_vjp_v1.py';REVIEW='assets/audit_e425_composite23_vjp_v1.py'
COORD='logs/run_e425_composite23_vjp_pipeline_20261018_v1.py';START='assets/start_e425_composite23_vjp_v1.py'
STREAM='assets/composite23_parameter_review_e425_v1.py';FINAL='assets/finalize_e425_composite23_preparation_v1.py'
KERNEL='assets/stable_parameter_dot_e406_r2_v1.py';FILE_BYTES=1248337792
SCOPE='ONE_E346_COMPOSITE23_OUTPUT_PARAMETER_VJPS_AND_CPU_TOTAL_2100_SECONDS'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Bounded CPU metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def rename(text):
    # Simultaneous replacements: new dimensions must not be incremented twice.
    changes={'e414_composite22_vjp':'e425_composite23_vjp','logs/e414_clock35_repair_20261018':NS,
        'E414':'E425','E412':'E424','composite22':'composite23','COMPOSITE22':'COMPOSITE23',
        'fixed22':'fixed23','FIXED22':'FIXED23','all22_full_input':'all23_full_input',
        'existing21':'existing22','actual21':'actual22','all21':'all22','AND21':'AND22',
        'full22':'full23','STABLE22':'STABLE23','STABLE21':'STABLE22','AND21_DIRECTION':'AND22_DIRECTION'}
    pattern='|'.join(re.escape(k) for k in sorted(changes,key=len,reverse=True))
    return re.sub(pattern,lambda m:changes[m[0]],text)

def function(text,name):return next(n for n in ast.walk(ast.parse(text)) if isinstance(n,ast.FunctionDef) and n.name==name)

def runtime_sources():
    texts={PROBE:rename((ROOT/'assets/probe_e414_composite22_vjp_v1.py').read_text('utf8')),
        COORD:rename((ROOT/'logs/run_e414_composite22_vjp_pipeline_20261018_v1.py').read_text('utf8')),
        START:rename((ROOT/'assets/start_e414_composite22_vjp_v1.py').read_text('utf8'))}
    review=rename((ROOT/'assets/audit_e414_composite22_vjp_v1.py').read_text('utf8'))
    review=review.replace('assets.composite23_parameter_review_e413_v1','assets.composite23_parameter_review_e425_v1').replace('stream22','stream23')
    review=review.replace("len(plan['existing22_files'])==21","len(plan['existing22_files'])==22").replace('products[:21]','products[:22]').replace('outside_existing22_norm_not_computed','outside_existing22_norm_not_computed').replace('outside_existing21_norm_not_computed','outside_existing22_norm_not_computed')
    review=review.replace('plus21','plus22').replace('All22 full files','All23 full files').replace('All21 actual','All22 actual')
    texts[REVIEW]=review
    starter=texts[START].replace("plan['expected_full_files']==22","plan['expected_full_files']==23").replace('27463431424','28711769216').replace('All21 original','All22 original')
    # Duration has already been authorized by the human. A later launcher binds
    # that standing instruction to the frozen concrete case, without asking again.
    starter=starter.replace('Separate current human acceptance','Standing human acceptance and concrete case binding')
    texts[START]=starter
    stream=(ROOT/'assets/composite22_parameter_review_e413_v1.py').read_text('utf8')
    stream=stream.replace('composite22_parameter_review_e413','composite23_parameter_review_e425').replace('stream22','stream23')
    class Dimensions(ast.NodeTransformer):
        def visit_Constant(self,node):
            if type(node.value) is int and node.value in (21,22):return ast.copy_location(ast.Constant(value=node.value+1),node)
            if isinstance(node.value,str):
                return ast.copy_location(ast.Constant(value=node.value.replace('exactly21','exactly22').replace('run22 distinct','run23 distinct').replace('and22 exact','and23 exact')),node)
            return node
    stream=ast.unparse(ast.fix_missing_locations(Dimensions().visit(ast.parse(stream))))+'\n'
    texts[STREAM]=stream
    for path,text in texts.items():
        ast.parse(text);c.require(not (ROOT/path).exists(),'Fresh E425 source: '+path)
    for path,text in texts.items():
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    for name in ('run_phase','export_gradient'):
        old=(ROOT/'assets/probe_e414_composite22_vjp_v1.py').read_text('utf8')
        c.require(ast.dump(ast.parse(rename(ast.unparse(function(old,name)))),include_attributes=False)==ast.dump(ast.parse(ast.unparse(function(texts[PROBE],name))),include_attributes=False),'Original actual reference/VJP/export/restoration AST: '+name)
    return texts

def build():
    c.framework_free();began=time.monotonic();c.require(not OUT.exists(),'Fresh E425 namespace')
    def budget():c.require(time.monotonic()-began<90,'CPU preparation90sec')
    sb=c.snapshot(PRIOR+'next_CPU_network_VJP23_executor_scope_v1.json',budget)['binding'];scope=read(sb['path'])
    c.require(scope['new_GPU_run_not_part_of_this_CPU_preparation'] and scope['new_GPU_calls']==scope['new_network_VJPs']==scope['full_parameter_map_reads']==0,'CPU preparation only')
    old=read(OLD+'protocol_v1.json');oldplan=read(OLD+'CPU_review_plan_v1.json')
    keys=('output_cotangent_binding','independent_output_review_binding','composite_math_packet_binding','eye_witness_binding','count_metadata_addendum_binding','original_reference_protocol_binding','admitted22_registry_binding')
    for k in keys:
        b=scope[k];c.require(c.snapshot(b['path'],budget)['binding']==b,'Admitted small input SHA: '+k)
    for row in old['sources']+old['protected']:c.verify(row,budget)
    from assets.finalize_e400_composite_output_v1 import arrays
    seed=arrays(scope['output_cotangent_binding']['path']);q=seed['cotangent'][1];anchor=seed['original_anchor_committed'][1]
    sr=read(scope['independent_output_review_binding']['path']);targets=scope['actual_primary_adjoint_targets']
    c.require(sr['status']=='PASS_E424_OUTPUT23_SEED_AND22_REAL_PAIRS_INDEPENDENTLY_ADMITTED' and len(q)==11520 and any(q) and len(targets)==22 and len(sr['all506_primitive_pairs'])==506 and len(sr['all23_values'])==23,'Actual23 scalar/506 primitive/22 primary records, not archived462 literal')
    c.require(hashlib.sha256(anchor.tobytes()).hexdigest()==old['fixed_output_sha256'] and q[1110]==sr['actual_eye_derivative'],'Same E346 anchor and actual new eye coordinate')
    rp='logs/e417_reference_first_direction_preparation_20261018/CPU_reference_plan_v1.json';reference=read(rp)
    maps=reference['parameter_maps'];c.require(len(maps)==22,'All22 existing full parameter maps')
    existing=maps[1:21]+[maps[21],maps[0]];info=read(oldplan['current20_manifest_binding']['path'])
    signed_paths=['logs/e404_certificate_direction_preparation_20261018/signed_direction_materialization_v1.json','logs/e419_frozen_reference_resume_20261018/signed_direction_materialization_v1.json']
    # Both composite maps are bound through each actual direction protocol.
    rules=[];captures=[];historical=[]
    for j,(row,cap,target,pair) in enumerate(zip(existing,scope['all22_capture_bindings'],targets,sr['all22_real_JVP_pairs'])):
        budget();c.require(row['binding']['bytes']==FILE_BYTES and c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Original map identity only; no full read')
        pp=(Path(cap['path']).parent/'protocol_v1.json').as_posix();dp=read(pp);dr=next(r for r in dp['materials'] if r['role']=='direction')
        c.require(dr['binding']==row['binding'] and dr['identity']==row['identity'] and dp['direction_index']==j,'Actual ordered map and direction provenance')
        norm=dp['direction_raw_norm'];sign=1 if j<20 else -1
        c.require(norm>0 and (norm==math.sqrt(info['current20_Gram'][j][j]) if j<20 else dp['direction_sign']==-1),'Original normalizer and actual sign')
        c.require(c.snapshot(cap['path'],budget)['binding']==cap and pair['direction_index']==target['direction_index']==j and pair['actual_admitted_q_dot_saved_JVP']==target['actual_admitted_q_dot_saved_JVP'],'Original tiny nonzero q dot actual JVP retained')
        req=(Path(cap['path']).parent/'request_v1.json').as_posix();request=read(req);wp=Path(request['command'][-2]).relative_to(ROOT).as_posix()
        wr=next(r for r in dp['sources'] if r['binding']['path']==wp);c.verify(wr,budget);historical.append(wp);text=(ROOT/wp).read_text('utf8')
        if j<20:
            fn=function(text,'direction_tensor');expr=next(n for n in ast.walk(fn) if isinstance(n,ast.BinOp) and isinstance(n.op,ast.Div))
            c.require(ast.unparse(expr)=="value / protocol['direction_raw_norm']",'Historical raw/norm coordinate order')
        elif j==20:
            fn=function((ROOT/'assets/signed_direction_e404_v1.py').read_text('utf8'),'consume')
            expr=next(n.value for n in ast.walk(fn) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='actual' for t in n.targets))
            c.require(ast.unparse(expr)=="-value / self.protocol['direction_raw_norm']" and 'signed.consume' in text,'Actual21st negative-before-division materializer')
            c.verify(next(r for r in dp['sources'] if r['binding']['path']=='assets/signed_direction_e404_v1.py'),budget)
        else:
            mp='assets/reference_first_direction_e417_v1.py';c.verify(next(r for r in dp['sources'] if r['binding']['path']==mp),budget)
            fn=function((ROOT/mp).read_text('utf8'),'rounded_direction')
            c.require(ast.unparse(fn.body[0].value)=='-value / normalizer' and 'from assets.reference_first_direction_e417_v1 import Materializer' in text and 'signed.consume' in text,'Actual22nd negative-before-division materializer')
        rules.append(dict(direction_index=j,direction_sign=sign,positive_raw_normalizer=norm,rounding_rule='value / positive_norm' if j<20 else '-value / positive_norm',original_protocol_binding=c.snapshot(pp,budget)['binding'],original_request_binding=c.snapshot(req,budget)['binding'],actual_worker_source_binding=wr['binding'],raw_map_binding=row['binding']))
        captures.append(c.snapshot(cap['path'],budget))
    c.require(len(rules)==22 and len({r['binding']['path'] for r in existing})==22,'All22 actual map rules, no zip truncation')
    texts=runtime_sources();OUT.mkdir();save('accepted_scope_v1.json',dict(binding=sb,scope=scope))
    replacements={'output_seed':scope['output_cotangent_binding']['path'],'seed_review':scope['independent_output_review_binding']['path'],'composite_packet':scope['composite_math_packet_binding']['path'],'accepted_CPU_scope':sb['path']}
    mats=[]
    for row in old['materials']:
        r=dict(row) if row['role'] not in replacements else dict(role=row['role'],**c.snapshot(replacements[row['role']],budget));mats.append(r)
        if r['binding']['bytes']<4<<20:c.verify(dict(binding=r['binding'],identity=r['identity']),budget)
        else:c.require(c.identity(c.plain(ROOT/r['binding']['path']))==r['identity'],'Large model input identity, no full read')
    for role,key in [('registry22','admitted22_registry_binding'),('eye_witness','eye_witness_binding'),('actual_pair_count','count_metadata_addendum_binding')]:mats.append(dict(role=role,**c.snapshot(scope[key]['path'],budget)))
    for i,path in enumerate(signed_paths):mats.append(dict(role='signed_direction'+str(i+20),**c.snapshot(path,budget)))
    paths=list(dict.fromkeys([r['binding']['path'] for r in old['sources']]+list(texts)+historical+[SOURCE,FINAL,KERNEL,'assets/reference_first_direction_e417_v1.py','assets/signed_direction_e404_v1.py']))
    sources=[c.snapshot(path,budget) for path in paths]
    history=read(OLD+'actual_execution_summary_20261018_v1.json')
    cost=save('measured_history_and_fixed_budget_v1.json',dict(status='OPERATOR_FIXED_INCLUSIVE2100_SECONDS_BASED_ON_REAL_COSTS_NOT_A_COMPLETION_GUARANTEE',E415_binding=c.snapshot(OLD+'actual_execution_summary_20261018_v1.json',budget)['binding'],E417_reference_binding=c.snapshot('logs/e417_reference_first_direction_preparation_20261018/stable_parameter_reference_v1.json',budget)['binding'],historical_GPU_parent_seconds=history['GPU_parent_seconds'],historical_stable22_file_CPU_seconds=history['CPU_review_seconds'],historical_later_reference_CPU_seconds=575.203,proposed_shared_seconds=2100,GPU_supervisor_seconds=720,independent_GPU_stop_seconds=740,CPU_seconds=1300,CPU_latest_owner_second=2040,cleanup_reserve_seconds=60,root_guard_seconds=2110,root_guard_not_case_extension=True,CPU_full_files=23,CPU_full_input_bytes=23*FILE_BYTES,new_full_parameter_maps=1,new_map_bytes=FILE_BYTES,repeated_duration_confirmation_required=False,authorization_issued=False))
    spec=dict(label='composite23_output',metric='frozen_E424_output_seed_dot_committed',representation='fixed_detached_output_seed_linear_objective_equals_nonlinear23_differential_only_at_anchor',normal_sha256=hashlib.sha256(q.tobytes()).hexdigest(),scalar_value=math.fsum(x*y for x,y in zip(q,anchor)))
    protocol=dict(old,status='PREPARED_ONE_E346_COMPOSITE23_OUTPUT_VJP_CPU_ONLY',sources=sources,materials=mats,metric_specs=[spec],metric_order=['composite23_output'],VJP_order=['composite23_output'],VJP_retain_graph=[False],measured_cost_budget_binding=cost,seed_binding=scope['output_cotangent_binding'],seed_review_binding=scope['independent_output_review_binding'],actual_output_seed_adjoint_targets=targets,selection_rule='Only admitted E424 q through unchanged actual complete E346 reference.',prospective_scope='One later2100sec inclusive VJP with22 stable adjoints and cleanup. No point,solve,update,training,retry or follow-on.',physical_preflight='E424_OUTPUT23_SEED_ADMITTED_NEW_PARAMETER_GRAPH_PENDING',current_direction_columns=22,full_CPU_files=23,repeated_duration_confirmation_required=False,automatic_retries=0)
    pb=save('protocol_v1.json',protocol)
    cp=save('CPU_review_plan_v1.json',dict(status='FROZEN_NEW_MAP_PLUS22_STABLE_ACTUAL_DIRECTION_REVIEW',source_binding=c.snapshot(REVIEW,budget)['binding'],protocol_binding=pb,existing22_files=existing,direction_rules=rules,current20_manifest_binding=oldplan['current20_manifest_binding'],seed_binding=scope['output_cotangent_binding'],seed_review_binding=scope['independent_output_review_binding'],secondary_original_machine_expectations=scope['secondary_original_machine_expectations'],CPU_seconds=1300,CPU_latest_owner_second=2040,CPU_RSS_bytes=2<<30,BLAS_threads=1,chunk_coordinates=262144,expected_parameter_coordinates=156042224,expected_full_files=23,expected_full_stream_bytes=23*FILE_BYTES,adjoint_abs_tolerance=1e-10,adjoint_rel_tolerance=1e-7,scientific_tolerance=0,no_Gram_solve=True,no_new_parameter_direction_or_point=True))
    from assets.worker_platform_cache_e390_v1 import collect
    save('platform_metadata_v1.json',dict(actual_metadata=collect(),not_a_mock=True))
    save('preflight_inputs_v1.json',dict(existing22_files=existing,direction_rules=rules,named_layout=info['named_layout'],all22_capture_rows=captures,seed_binding=scope['output_cotangent_binding'],primary_targets=targets,sources=sources,protected=old['protected'],maximum_seconds=90,maximum_RSS_bytes=2<<30))
    b=save('prepared_review_v1.json',dict(status='PASS_E425_FIXED23_SEED_AND22_DIRECTION_CPU_PREPARATION',protocol_binding=pb,CPU_plan_binding=cp,accepted_scope_binding=sb,real_admitted_output_seed_checked=True,actual_primitive_pair_count=506,all22_original_direction_rules_and_identities=True,large_map_full_SHAs_deferred_not_claimed=True,original_reference_graph_AST_unchanged=True,actual_reverse_primitive_and_export_restoration_unchanged=True,source_AST_compiled=True,no_model_or_mock_network_test=True,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_updates=0,CPU_preparation_seconds=time.monotonic()-began))
    budget();c.framework_free();print(json.dumps(dict(status='PASS_E425_BUILT_NO_GPU',binding=b)),flush=True)

def preflight():
    c.framework_free();began=time.monotonic();plan=load('preflight_inputs_v1.json')
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    from assets.composite23_parameter_review_e425_v1 import stream23,check_dependencies
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-began<90 and peak<2<<30,'Real CPU prefix90sec/2GiB')
        c.require(not any(n.split('.')[0] in ('torch','models','datasets','trainers','scipy') for n in sys.modules),'No model/AD/solver imports')
    for row in plan['sources']+plan['protected']:c.verify(row,budget)
    missing=check_dependencies(c.require);np.seterr(over='raise',invalid='raise',divide='raise',under='ignore')
    # Use the actual last historical map as an explicit prefix arithmetic probe.
    # It is not a simulated new gradient or an actual new parameter result.
    rows=[plan['existing22_files'][-1]]+plan['existing22_files']
    measured=stream23(np,rows,plan['named_layout'],plan['direction_rules'],262144,budget,c.require,c.identity,c.plain,prefix_only=True)
    checks=measured.pop('exact_coordinate_checks');unpack=lambda x:F(int(x['numerator']),int(x['denominator']))
    c.require(len(checks)==23*256 and all(unpack(s['exact_product'])==unpack(s['expanded_product']) and unpack(s['difference'])==0 for s in checks),'All5888 exact real coordinate products')
    from assets.finalize_e400_composite_output_v1 import arrays
    q=arrays(plan['seed_binding']['path'])['cotangent'][1];pairs=[]
    for j,(row,target) in enumerate(zip(plan['all22_capture_rows'],plan['primary_targets'])):
        c.verify(row,budget);v=arrays(row['binding']['path'])['tangent_committed'][1];got=math.fsum(x*y for x,y in zip(q,v));c.require(got==target['actual_admitted_q_dot_saved_JVP'] and target['direction_index']==j,'All22 genuine primary adjoints replay, not zero substitution');pairs.append(dict(direction_index=j,value=got))
    b=save('CPU_preflight_v1.json',dict(status='PASS_E425_REAL_PREFIX_STABLE23_PRODUCT_PATH',unresolved_dependencies=missing,all_exact_samples=True,exact_real_sample_count=len(checks),exact_sample_checks=checks,stable_prefix_result=measured,actual22_primary_targets=pairs,unique_old_parameter_files_read=22,prefix_coordinates_per_stream=262144,actual_stream_bytes=measured['bytes_read'],full_parameter_map_reads=0,full_parameter_SHAs_not_checked=True,no_new_gradient_simulated=True,no_model_calls=True,new_GPU_calls=0,new_AD_calls=0,new_parameter_VJPs=0,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak))
    budget();print(json.dumps(dict(status='PASS_E425_REAL_INPUT_PREFLIGHT',binding=b)),flush=True)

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
    b=save('CPU_preflight_outcome_v1.json',dict(status='PASS_E425_REAL_PREFIX_PREFLIGHT_RESOURCES_CLOSED' if not errors else 'STOP_E425_PREFLIGHT_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,new_GPU_calls=0))
    print(json.dumps(dict(binding=b,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--build']:build()
    elif sys.argv[1:]==['--preflight-worker']:preflight()
    elif sys.argv[1:]==['--preflight']:sys.exit(run_preflight())
    else:raise SystemExit('CPU preparation modes only')
