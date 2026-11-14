"""E226 bounded current fifty controls and twelve producer IO controls."""
from pathlib import Path
import ast
import copy
import hashlib
import io
import json
import os
import sys
import time
import unittest

ROOT=Path(__file__).absolute().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
OUT=ROOT/'logs/e226_native_protocol_producer_cpu_20261012'
NATIVE_CANDIDATE=ROOT/'logs/e226_native_protocol_candidate_20261012'
PRIOR=ROOT/'logs/e225_native_reader_adapters_cpu_r2_20261012'
FAILED_READER=ROOT/'logs/e225_native_reader_adapters_cpu_20261012'
RECORD='paper-workbench/records/2026-10-12-native-protocol-producer.md'
OLD_RECORD='paper-workbench/records/2026-10-12-native-reader-adapters.md'
CANONICAL={
 'bootstrap':'assets/development_sampling_native_model_init_bootstrap_v15.py',
 'parent':'assets/development_sampling_native_model_init_parent_v15.py',
 'worker':'assets/development_sampling_native_model_init_worker_v15.py',
 'admission':'assets/development_sampling_model_init_admission_v15.py',
 'monitor':'assets/development_sampling_actual_model_monitor_v15.py',
 'target':'assets/development_sampling_native_gpu_target_v15.py',
 'backend':'assets/development_sampling_source_bound_model_init_backend_v15.py',
 'driver':'assets/probe_development_sampling_native_model_init_v15.py',
 'loader':'assets/development_sampling_inference_source_loader_v16.py'}
NEW=list(CANONICAL.values())+[
 'assets/development_sampling_current_native_protocol_v5.py',
 'assets/development_sampling_native_reader_adapter_v3.py',
 'tests/regression/development_sampling_native_protocol_producer_v1_checks.py',
 'assets/probe_development_sampling_native_protocol_producer_v1.py']
PRODUCER_SOURCE='assets/development_sampling_native_protocol_producer_v1.py'
IO_SOURCE='tests/regression/development_sampling_native_protocol_producer_io_v1_checks.py'
IO_MODULE=IO_SOURCE[:-3].replace('/','.')
FIXTURE_SOURCES=['assets/development_sampling_full_guard_protocol_v1.py']
NEW.extend([PRODUCER_SOURCE,IO_SOURCE])
TEST_MODULE='tests.regression.development_sampling_native_protocol_producer_v1_checks'
TEST_CLASS='CurrentNativeProtocolChecks'
ARTIFACT_NAMES=('source_peer_review_v1.json','control_receipt_v1.json','controls_consumed_v1.json',
 'controls_stderr_v1.txt','controls_stdout_v1.txt','actual_outcome_v1.json','reconcile_consumed_v1.json',
 'actual_independent_review_v1.json','outcome_documentation_review_v1.json',
 'preservation_baseline_v1.json','protocol_v1.json','integration_plan_v1.json',
 'root_reconcile_workbench_v1.py','saved_native_protocol_producer_summary_v1.json',
 'workbench_check_v1.json','workbench_reconcile_consumed_v1.json','workbench_status_v1.json',
 'workbench_strict_v1.json','workbench_update_v1.json','final_receipt_v1.json',
 'prelaunch_inputs_v1.json','material_declaration_v1.json','producer_io_consumed_v1.json',
 'producer_io_stderr_v1.txt','producer_io_stdout_v1.txt','producer_io_receipt_v1.json',
 'stage_protocol_consumed_v1.json','staged_native_protocol_v1.json','prelaunch_failure_v1.json')


def require(ok,message):
    if not ok:raise ValueError(message)


def previous():
    from assets import probe_development_sampling_native_reader_adapter_v2 as old
    return old


def basis():return previous().basis()
def snapshot(path):return previous().snapshot(path)
def binding(path):return snapshot(path)['binding']
def resolve(path):return previous().resolve(path)
def reader():return previous().reader()
def load(name):return reader().read_json(OUT/name,max_bytes=4<<20)


def path_absent(path):
    try:Path(path).lstat()
    except FileNotFoundError:return True
    return False


def policy():
    return dict(actual_authority=False,can_launch=False,native_activation_enabled=False,
        native_execution_authorized=False,native_protocol_producer_ready=True,
        current_adapter_controls_cover_complete_native_50=False,
        real_native_completion_verified=False,actor_loader_compatible=False,
        native_jobs_created=0,native_process_launches=0,native_worker_launches=0,
        gpu_queries=0,model_calls=0,optimizer_updates=0,issued_live_capabilities=0,torch_imported=False,
        arrays_decoded=False,checkpoint_read=False,sealed_outputs_read=False,
        physical_inputs_observed=False,native_configuration_fresh_verified=False,
        physical_resource_release_certified=False,default_execution_changed=False,
        scientific_completion=False,full_gradient_scientific_completions='0/2',
        quality='NOT_EVALUATED',formal_margin='NOT_SET',training_admission='NO_GO',
        automatic_retries=0,budget_extension=False,pool_instances_created=0,new_threads_created=0,
        old_fifty_controls_counted_as_current=False,
        execution_scope='FIFTY_NATIVE_AND_TWELVE_PRODUCER_CPU_CONTROLS_ONLY')


def publish(name,value):
    from assets import development_sampling_export_size_v2 as export
    require(name in ARTIFACT_NAMES,'Closed E226 artifact name')
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    require(len(raw)<=4<<20 and export.export_bytes(OUT)+len(raw)+(1<<20)<=32<<20,
        'Original bounded export plus final reserve')
    with (OUT/name).open('xb') as stream:
        require(stream.write(raw)==len(raw),'Complete exclusive artifact')
        stream.flush();os.fsync(stream.fileno())
    return binding(OUT/name)


def assert_pure():
    require(not any(name=='torch' or name.startswith('torch.') or name=='numpy'
        or name.startswith('numpy.') or name=='psutil' or name.startswith('psutil.')
        or name.startswith('assets.development_sampling_identity_threaded_')
        for name in sys.modules),'No framework/process/threaded identity import')


def check_history():
    p=load('protocol_v1.json')
    require(binding(OUT/'preservation_baseline_v1.json')==p['preservation_baseline_binding'],'Bound preservation baseline')
    b=load('preservation_baseline_v1.json');basis().recheck_snapshots(b['protected_snapshots'])
    require(binding(ROOT/'article/thesis_draft.md')==b['formal_thesis_body'],'Formal manuscript unchanged')
    return dict(files=len(b['protected_snapshots']),bytes=sum(r['binding']['bytes'] for r in b['protected_snapshots']),
        raw_sha256_unchanged=True,identity_five_fields_unchanged=True)


def source_payloads(protocol):
    value={}
    for row in protocol['frozen_probe_sources']:
        b=row['binding'];raw=(ROOT/b['path']).read_bytes()
        require(len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256'],'Explicit current source raw')
        value[b['path']]=raw
    return value


def source_names():
    # Current native import roots only. Administrative ancestor imports are historical custody.
    from assets import development_sampling_current_native_protocol_v5 as compiler
    boot=ast.parse((ROOT/CANONICAL['bootstrap']).read_bytes())
    outer=ast.parse((ROOT/CANONICAL['driver']).read_bytes())
    env={name:compiler._constant(boot,name) for name in ('SOURCE','PARENT','WORKER')}
    names=set(CANONICAL.values())|set(compiler._constant(boot,'MINIMUM_SOURCES',env))|set(compiler._constant(outer,'NEW'))
    pending=sorted(names)
    while pending:
        path=pending.pop();raw=(ROOT/path).read_bytes()
        require(len(raw)<=1<<20,'Original per-source raw cap')
        for node in ast.walk(ast.parse(raw,filename=path)):
            dependencies=[]
            if isinstance(node,ast.ImportFrom) and not node.level:
                if node.module=='assets':dependencies=['assets/'+a.name+'.py' for a in node.names if a.name!='*']
                elif (node.module or '').startswith(('assets.','utils.','models.','datasets.')):
                    dependencies=[node.module.replace('.','/')+'.py']
            elif isinstance(node,ast.Import):
                dependencies=[a.name.replace('.','/')+'.py' for a in node.names
                    if a.name.startswith(('assets.','utils.','models.','datasets.'))]
            for dependency in dependencies:
                if (ROOT/dependency).is_file() and dependency not in names:
                    names.add(dependency);pending.append(dependency)
    names.update(NEW);names.update(FIXTURE_SOURCES)
    require(len(names)<=128,'Current selected source cap; historical sources are separately preserved')
    return sorted(names)


def fresh_cases():
    tree=ast.parse((ROOT/'tests/regression/development_sampling_native_protocol_producer_v1_checks.py').read_bytes())
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and any(
        isinstance(b,ast.Attribute) and isinstance(b.value,ast.Name) and b.value.id=='unittest'
        and b.attr=='TestCase' for b in n.bases)]
    require(len(classes)==1 and classes[0].name==TEST_CLASS,'One current adapter CPU class')
    methods=sorted(n.name for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_'))
    require(len(methods)==len(set(methods))==50,'Exactly thirty-two distinct current adapter cases')
    return [name+' ('+TEST_MODULE+'.'+TEST_CLASS+')' for name in methods]


def producer_cases():
    tree=ast.parse((ROOT/IO_SOURCE).read_bytes());classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='NativeProtocolProducerIOChecks']
    require(len(classes)==1,'One producer IO test class')
    names=sorted(n.name for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_'))
    require(len(names)==len(set(names))==12,'Twelve distinct producer IO cases')
    return [name+' ('+IO_MODULE+'.NativeProtocolProducerIOChecks)' for name in names]



def integration_plan(p):
    from assets import development_sampling_current_native_protocol_v5 as compiler
    from assets import development_sampling_native_reader_adapter_v3 as adapter
    raw=source_payloads(p);bindings={r['binding']['path']:r['binding'] for r in p['frozen_probe_sources']}
    blueprint=dict(schema=compiler.BLUEPRINT_SCHEMA,frozen_probe_sources=p['frozen_probe_sources'],runtime_snapshot=p['runtime_snapshot'],
        control_source_binding=bindings['tests/regression/development_sampling_native_protocol_producer_v1_checks.py'],control_class=TEST_CLASS,
        historical_bindings=dict(e224_r2_final=p['prior_e224_final_binding'],e224_v1_failed_control=p['prior_failed_control_binding'],
            e221_v1_failed_actual=p['original_v1_failed_actual_binding'],e225_v1_failed_control=p['prior_failed_reader_control_binding'],
            e225_r2_final=p['prior_final_binding']),artifact_namespace=OUT.relative_to(ROOT).as_posix(),reserved_native_namespace=NATIVE_CANDIDATE.relative_to(ROOT).as_posix())
    contract=compiler.compile_protocol(blueprint,payloads=raw,bindings=bindings);validation=compiler.validate_protocol(contract,payloads=raw,bindings=bindings)
    require(validation['current_contract_valid'] is True and validation['reader_source_wiring_checked'] is True
        and validation['native_protocol_producer_ready'] is True and validation['can_launch'] is False,'Prepared producer source without live scope')
    require(contract['control_contract']['cases']==p['control_cases'],'Current source fifty catalogue')
    return dict(schema='e226_native_protocol_producer_plan_v1',current_native_contract=contract,
        current_contract_sha256=compiler.canonical_contract_sha256(contract),contract_validation=validation,
        operational_envelope=adapter.operational_envelope(contract),fresh_control_tests=50,retained_control_tests=0,
        producer_IO_tests=12,current_reader_source_wiring_checked=True,native_protocol_producer_ready=True,can_launch=False)



def prepare():
    from assets import development_sampling_native_protocol_producer_v1 as producer
    from assets import development_sampling_full_guard_protocol_v1 as fixtures
    old=previous();require(path_absent(OUT) and path_absent(NATIVE_CANDIDATE),'Fresh CPU namespace without native namespace')
    op=old.check_sources();old.check_history();f=old.load('final_receipt_v1.json');final=binding(PRIOR/'final_receipt_v1.json')
    require(final['sha256']=='a8df6aa6ec52abaa092f218f35187c5e705abe5387970a0a2c0aeabceb2dc10a'
        and f['status']=='COMPLETE_NATIVE_READER_ADAPTER_CPU_ARCHIVE' and f['archive_complete'] is True,'Exact previous E225 R2 archive')
    artifacts=f['artifact_bindings']+[final]
    require(len(artifacts)==20 and {x.name for x in PRIOR.iterdir()}=={Path(r['path']).name for r in artifacts},'Prior closed twenty originals')
    for row in artifacts+f['documentation_bindings']:require(binding(resolve(row['path']))==row,'Prior artifacts and docs raw')
    protected={r['binding']['path']:r for r in old.load('preservation_baseline_v1.json')['protected_snapshots']}
    for row in op['frozen_probe_sources']+op['stdlib_reference_snapshots']:protected[row['binding']['path']]=row
    for row in artifacts+[binding(ROOT/OLD_RECORD)]:protected[row['path']]=snapshot(resolve(row['path']))
    require(len(protected)==827,'Historical union count without increasing current source cap')
    selected=[snapshot(ROOT/name) for name in source_names()];require(sum(r['binding']['bytes'] for r in selected)<=16<<20,'Original selected raw input cap')
    historical_fixtures=[protected[name] for name in fixtures.source_names()]
    template_raw=(ROOT/producer.TEMPLATE_PATH).read_bytes();expected=producer.expected_configuration(template_raw,producer.TEMPLATE_BINDING)
    require(expected['runtime_snapshot']==op['runtime_snapshot'],'Original runtime metadata joins reader archive')
    p=dict(schema='e226_native_protocol_producer_cpu_v1',frozen_probe_sources=selected,
        historical_project_source_snapshots=op['historical_project_source_snapshots'],prior_reader_source_snapshots=op['frozen_probe_sources'],
        historical_cpu_fixture_source_snapshots=historical_fixtures,previous_artifact_bindings=artifacts,prior_final_binding=final,
        prior_e224_final_binding=op['prior_final_binding'],prior_failed_control_binding=op['prior_failed_control_binding'],
        prior_failed_reader_control_binding=op['prior_failed_reader_control_binding'],
        original_v1_failed_actual_binding=op['original_v1_failed_actual_binding'],runtime_snapshot=op['runtime_snapshot'],
        stdlib_reference_snapshots=op['stdlib_reference_snapshots'],measurement_source_rows=op['measurement_source_rows'],
        immutable_export_bindings=op['immutable_export_bindings'],control_interpreter=op['control_interpreter'],
        control_cases=fresh_cases(),producer_IO_cases=producer_cases(),preflight_configuration=expected,
        original_template_binding=producer.TEMPLATE_BINDING,fresh_control_tests=50,retained_control_tests=0,
        control_attempts_allowed=1,reconcile_attempts_allowed=1,producer_IO_attempts_allowed=1,
        source_count_cap=128,source_input_byte_cap=16<<20,native_attempts_allowed=0,model_attempts_allowed=0,**policy())
    assert_pure();plan=integration_plan(p);OUT.mkdir()
    p['preservation_baseline_binding']=publish('preservation_baseline_v1.json',dict(protected_snapshots=[protected[k] for k in sorted(protected)],
        protected_files=[protected[k]['binding'] for k in sorted(protected)],mutable_workbench_before=f['documentation_bindings'],formal_thesis_body=f['formal_thesis_body']))
    start=time.perf_counter()
    def check():require(time.perf_counter()-start<180,'Bounded CPU-only prerequisite capture')
    try:preflight=producer.capture_prelaunch_inputs(expected,check=check,environment=dict(os.environ))
    except BaseException as error:
        message='UNKNOWN_ERROR_TEXT';partial=None;secondary=[]
        try:message=str(error)[:1024]
        except BaseException as failure:secondary.append(dict(stage='error_text',type=type(failure).__name__))
        try:partial=getattr(error,'prelaunch_partial',None)
        except BaseException as failure:secondary.append(dict(stage='partial_attribute',type=type(failure).__name__))
        try:publish('prelaunch_failure_v1.json',dict(status='FAIL_CPU_PREREQUISITE_CAPTURE',error_type=type(error).__name__,
            message=message,returned_partial=partial,recording_secondary_failures=secondary,**policy()))
        except BaseException:pass
        raise
    p['prelaunch_inputs_binding']=publish('prelaunch_inputs_v1.json',preflight)
    p['material_declaration_binding']=publish('material_declaration_v1.json',dict(schema='e226_material_profile_declaration_v1',
        profile=expected['material_profile'],stat_declarations=preflight['material_stat_declarations'],declaration_only=True,raw_payload_read=False))
    p['integration_plan_binding']=publish('integration_plan_v1.json',plan);publish('protocol_v1.json',p)
    return dict(status='FROZEN_NATIVE_PROTOCOL_PRODUCER_CPU',sources=len(selected),protected_files=len(protected),controls=50,producer_IO_tests=12,
        runtime8_raw_captured=True,NVML_file_raw_only=True,gpu_queries=0,checkpoint_payload_read=False,arrays_decoded=False)



def check_sources():
    p=load('protocol_v1.json');op=previous().check_sources()
    basis().recheck_snapshots(p['frozen_probe_sources']);basis().recheck_snapshots(p['stdlib_reference_snapshots'])
    require(p['prior_reader_source_snapshots']==op['frozen_probe_sources'] and p['historical_project_source_snapshots']==op['historical_project_source_snapshots'],'Historical/current source separation')
    require([r['binding']['path'] for r in p['frozen_probe_sources']]==source_names(),'Derived current selected input set')
    for row in p['previous_artifact_bindings']:require(binding(resolve(row['path']))==row,'Original reader archive raw')
    require({x.name for x in PRIOR.iterdir()}=={Path(r['path']).name for r in p['previous_artifact_bindings']},'Original reader twenty files')
    require(binding(PRIOR/'final_receipt_v1.json')==p['prior_final_binding'],'Exact prior final')
    require(binding(ROOT/'.venv/Scripts/python.exe')==p['control_interpreter'],'Bound CPU interpreter')
    for key,name in (('prelaunch_inputs_binding','prelaunch_inputs_v1.json'),('material_declaration_binding','material_declaration_v1.json'),('integration_plan_binding','integration_plan_v1.json')):
        require(p[key]==binding(OUT/name),'Frozen current metadata '+key)
    require(load('integration_plan_v1.json')==integration_plan(p),'Current source-derived plan')
    require(path_absent(NATIVE_CANDIDATE),'No native namespace');assert_pure();return p



def reviewed():
    p=check_sources();r=load('source_peer_review_v1.json')
    from assets import development_sampling_native_admission_plan_v1 as typed
    require(r['status']=='PASS' and type(r['blocking_findings']) is list and r['blocking_findings']==[],'Source review completed')
    typed._same(r['protocol_binding'],binding(OUT/'protocol_v1.json'),'Source review protocol')
    typed._same(r['frozen_probe_sources'],p['frozen_probe_sources'],'Source review current selected sources')
    return p


def consume(name):return publish(name,dict(attempt=1,automatic_retries=0,protocol_binding=binding(OUT/'protocol_v1.json')))


def controls():
    p=reviewed();before=check_history();marker=consume('controls_consumed_v1.json');log=io.StringIO();start=time.perf_counter_ns()
    result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(TEST_MODULE))
    for name,raw in (('controls_stderr_v1.txt',log.getvalue().encode('utf8')),):
        with (OUT/name).open('xb') as stream:
            require(stream.write(raw)==len(raw),'Complete current raw log');stream.flush();os.fsync(stream.fileno())
    headers=[line.rsplit(' ... ',1) for line in log.getvalue().splitlines() if line.startswith('test_') and ' ... ' in line]
    exact=len(headers)==50 and {r[0] for r in headers}==set(p['control_cases']) and all(r[1]=='ok' for r in headers)
    facts=getattr(sys.modules.get(TEST_MODULE),'CASE_FACTS',{})
    require(type(facts) is dict,'Saved current case facts')
    match=set(facts)=={name.split(' ',1)[0] for name in p['control_cases']}
    status='PASS' if result.wasSuccessful() and not result.skipped and result.testsRun==50 and exact and match else 'FAIL'
    stdout=dict(status=status,tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        native_jobs=0,model_calls=0,optimizer_updates=0,arrays_decoded=False,control_attempts=1)
    raw=(json.dumps(stdout,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    with (OUT/'controls_stdout_v1.txt').open('xb') as stream:
        require(stream.write(raw)==len(raw),'Complete raw summary');stream.flush();os.fsync(stream.fileno())
    value=dict(status=status,tests=result.testsRun,fresh_tests=result.testsRun,retained_tests=0,
        failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        control_attempts=1,current_contract_sha256=load('integration_plan_v1.json')['current_contract_sha256'],
        sources=load('integration_plan_v1.json')['current_native_contract']['sources'],
        protocol_binding=binding(OUT/'protocol_v1.json'),raw_log_binding=binding(OUT/'controls_stderr_v1.txt'),
        raw_stdout_binding=binding(OUT/'controls_stdout_v1.txt'),control_marker_binding=marker,
        source_review_binding=binding(OUT/'source_peer_review_v1.json'),exact_named_headers=exact,
        case_facts=facts,case_facts_match_named_methods=match,elapsed_ns=time.perf_counter_ns()-start,
        history_before=before,history_after=check_history(),**policy())
    check_sources();publish('control_receipt_v1.json',value)
    io_status=producer_controls(p)
    return dict(status='PASS' if status==io_status=='PASS' else 'FAIL',native_CPU_tests=50,producer_IO_tests=12,tests_rerun=0)


def producer_controls(p):
    io_marker=consume('producer_io_consumed_v1.json');io_log=io.StringIO();io_start=time.perf_counter_ns()
    io_result=unittest.TextTestRunner(stream=io_log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(IO_MODULE))
    raw=io_log.getvalue().encode('utf8')
    with (OUT/'producer_io_stderr_v1.txt').open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
    io_headers=[line.rsplit(' ... ',1) for line in io_log.getvalue().splitlines() if line.startswith('test_') and ' ... ' in line]
    io_facts=getattr(sys.modules[IO_MODULE],'PRODUCER_CASE_FACTS',{})
    io_exact=len(io_headers)==12 and {r[0] for r in io_headers}==set(p['producer_IO_cases']) and all(r[1]=='ok' for r in io_headers)
    io_match=set(io_facts)=={n.split(' ',1)[0] for n in p['producer_IO_cases']}
    io_status='PASS' if io_result.wasSuccessful() and not io_result.skipped and io_result.testsRun==12 and io_exact and io_match else 'FAIL'
    io_stdout=dict(status=io_status,tests=io_result.testsRun,failures=len(io_result.failures),errors=len(io_result.errors),skipped=len(io_result.skipped),control_attempts=1)
    with (OUT/'producer_io_stdout_v1.txt').open('xb') as stream:stream.write((json.dumps(io_stdout,sort_keys=True,separators=(',',':'))+'\n').encode());stream.flush();os.fsync(stream.fileno())
    publish('producer_io_receipt_v1.json',dict(**io_stdout,protocol_binding=binding(OUT/'protocol_v1.json'),control_marker_binding=io_marker,
        raw_log_binding=binding(OUT/'producer_io_stderr_v1.txt'),raw_stdout_binding=binding(OUT/'producer_io_stdout_v1.txt'),
        source_review_binding=binding(OUT/'source_peer_review_v1.json'),case_facts=io_facts,exact_named_headers=io_exact,
        case_facts_match_named_methods=io_match,elapsed_ns=time.perf_counter_ns()-io_start,**policy()))
    check_sources();check_history()
    return io_status




def reconcile():
    from assets import development_sampling_native_protocol_producer_v1 as producer
    p=reviewed();before=check_history();c=load('control_receipt_v1.json');io=load('producer_io_receipt_v1.json')
    require(c['status']=='PASS' and io['status']=='PASS' and io['tests']==12 and io['failures']==io['errors']==io['skipped']==0,'Saved current50 plus producer12')
    require(io['exact_named_headers'] is True and io['case_facts_match_named_methods'] is True and len(io['case_facts'])==12,'Complete saved twelve IO cases')
    require(all(type(io[k]) is int and io[k]==v for k,v in
        (('tests',12),('failures',0),('errors',0),('skipped',0),('control_attempts',1))),
        'Typed current producer IO counts')
    require(set(io['case_facts'])=={n.split(' ',1)[0] for n in p['producer_IO_cases']},'Source-derived twelve saved facts')
    require(io['protocol_binding']==binding(OUT/'protocol_v1.json'),'Current producer IO protocol')
    for key in ('control_marker_binding','raw_log_binding','raw_stdout_binding','source_review_binding'):
        require(io[key]==binding(resolve(io[key]['path'])),'Saved producer IO raw proof pointer')
    from assets import development_sampling_native_admission_plan_v1 as typed
    typed._same(load('producer_io_consumed_v1.json'),dict(attempt=1,automatic_retries=0,protocol_binding=binding(OUT/'protocol_v1.json')),'One typed saved producer IO attempt')
    io_headers=[line.rsplit(' ... ',1) for line in (OUT/'producer_io_stderr_v1.txt').read_text(encoding='utf8').splitlines()
        if line.startswith('test_') and ' ... ' in line]
    require(len(io_headers)==12 and {x[0] for x in io_headers}==set(p['producer_IO_cases']) and all(x[1]=='ok' for x in io_headers),
        'Every current producer IO raw header')
    io_stdout=load('producer_io_stdout_v1.txt')
    from assets import development_sampling_native_admission_plan_v1 as typed
    typed._same(io_stdout,{key:io[key] for key in ('status','tests','failures','errors','skipped','control_attempts')},
        'Closed original producer IO stdout counts')
    io_lines=(OUT/'producer_io_stderr_v1.txt').read_text(encoding='utf8').splitlines()
    import re
    summaries=[line for line in io_lines if line.startswith('Ran ')];terminal=[line for line in io_lines if line.strip()]
    require(len(summaries)==1 and re.fullmatch(r'Ran 12 tests in [0-9]+(?:\.[0-9]+)?s',summaries[0]) is not None
        and sum(line.strip()=='OK' for line in io_lines)==1 and terminal[-1]=='OK'
        and not any('FAIL' in line or 'ERROR' in line for line in io_lines),'Complete original twelve IO terminal')
    for value in (c,io):
        for key,expected in policy().items():require(type(value[key]) is type(expected) and value[key]==expected,'Original saved CPU scope '+key)
    consume('reconcile_consumed_v1.json');stage=producer.stage_protocol()
    require(stage['status']=='PREPARED_CURRENT_NATIVE_PROTOCOL_STAGED' and stage['can_launch'] is False,'Actual complete staged protocol produced')
    plan=load('integration_plan_v1.json');outputs=stage['reader_results']
    require(set(outputs)=={'bootstrap_load','worker_registration','outer_sources','outer_run'},'All four current actual readers')
    value=dict(status='PASS_CURRENT_NATIVE_PROTOCOL_PRODUCER_CPU_ONLY',protocol_binding=binding(OUT/'protocol_v1.json'),
        control_receipt_binding=binding(OUT/'control_receipt_v1.json'),control_log_binding=c['raw_log_binding'],control_stdout_binding=c['raw_stdout_binding'],
        producer_IO_receipt_binding=binding(OUT/'producer_io_receipt_v1.json'),producer_IO_cases=io['case_facts'],producer_IO_tests=12,
        staged_native_protocol_binding=stage['protocol_binding'],stage_consumed_binding=binding(OUT/'stage_protocol_consumed_v1.json'),
        tests=50,fresh_tests=50,retained_tests=0,total_fresh_CPU_cases=62,case_facts=c['case_facts'],case_facts_are_saved_CPU_test_facts=True,
        current_native_protocol_plan=plan,current_reader_results=outputs,current_reader_source_wiring_checked=True,
        prelaunch_inputs_binding=p['prelaunch_inputs_binding'],material_declaration_binding=p['material_declaration_binding'],
        native_reserved_namespace_absent=path_absent(NATIVE_CANDIDATE),history_before=before,history_after=check_history(),**policy())
    check_sources();publish('actual_outcome_v1.json',value)
    return dict(status=value['status'],native_CPU_tests=50,producer_IO_tests=12,total_fresh_CPU_cases=62,native_calls=0,can_launch=False)



def archive():
    p=check_sources();h=check_history();a=load('actual_outcome_v1.json');r=load('actual_independent_review_v1.json')
    w=load('workbench_check_v1.json');dr=load('outcome_documentation_review_v1.json')
    proto=binding(OUT/'protocol_v1.json');actual=binding(OUT/'actual_outcome_v1.json')
    require(a['status']=='PASS_CURRENT_NATIVE_PROTOCOL_PRODUCER_CPU_ONLY'
        and set(a['current_reader_results'])=={'bootstrap_load','worker_registration','outer_sources','outer_run'}
        and all(x['status']=='CURRENT_READER_METADATA_VALID_STAGED' and x['current_controls_verified'] is True
        and x['can_launch'] is False and x['resource_ready'] is False for x in a['current_reader_results'].values()),
        'Archive positive current CPU facts only')
    require(r['status']=='PASS' and r['blocking_findings']==[] and r['protocol_binding']==proto
        and r['actual_outcome_binding']==actual,'Saved actual review')
    require(dr['status']=='PASS' and dr['blocking_findings']==[] and dr['protocol_binding']==proto
        and dr['actual_outcome_binding']==actual and dr['workbench_check_binding']==binding(OUT/'workbench_check_v1.json')
        and dr['driver_binding']==binding(ROOT/'assets/probe_development_sampling_native_protocol_producer_v1.py'),'Documentation review')
    require(len(w['documentation_bindings'])==8 and sorted(x['path'] for x in w['documentation_bindings'])==sorted(basis().DOCS+[RECORD]),'Eight documents')
    for row in w['documentation_bindings']:require(binding(resolve(row['path']))==row,'Current documentation raw')
    require(all(x.is_file() for x in OUT.iterdir()) and {x.name for x in OUT.iterdir()}==set(ARTIFACT_NAMES)-{'final_receipt_v1.json','prelaunch_failure_v1.json'},
        'Closed twenty-seven artifacts before exclusive final')
    return publish('final_receipt_v1.json',dict(status='COMPLETE_NATIVE_PROTOCOL_PRODUCER_CPU_ARCHIVE',archive_complete=True,
        actual_status=a['status'],actual_outcome_binding=actual,protocol_binding=proto,
        source_snapshot=p['frozen_probe_sources'],historical_project_sources=p['historical_project_source_snapshots'],
        artifact_bindings=[binding(x) for x in sorted(OUT.iterdir())],documentation_bindings=w['documentation_bindings'],
        protected_history_after=h,formal_thesis_body=load('preservation_baseline_v1.json')['formal_thesis_body'],**policy()))


def main():
    args=sys.argv[1:]
    if args in ([],['--describe']):print(json.dumps(dict(status='DESCRIBE_ONLY_NO_IO_NO_NATIVE',**policy())));return 0
    actions={'--prepare':prepare,'--controls':controls,'--reconcile':reconcile,'--archive':archive}
    if len(args)!=1 or args[0] not in actions:return 2
    result=actions[args[0]]();print(json.dumps(result,sort_keys=True));return 1 if result.get('status','').startswith('FAIL') else 0


if __name__=='__main__':raise SystemExit(main())
