"""Bounded E225 R2 current native-reader wiring CPU run; default describes only."""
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
OUT=ROOT/'logs/e225_native_reader_adapters_cpu_r2_20261012'
NATIVE_CANDIDATE=ROOT/'logs/e225_native_reader_adapters_candidate_r2_20261012'
PRIOR=ROOT/'logs/e224_native_admission_contract_cpu_r2_20261012'
FAILED_READER=ROOT/'logs/e225_native_reader_adapters_cpu_20261012'
RECORD='paper-workbench/records/2026-10-12-native-reader-adapters.md'
OLD_RECORD='paper-workbench/records/2026-10-12-current-native-protocol.md'
CANONICAL={
 'bootstrap':'assets/development_sampling_native_model_init_bootstrap_v14.py',
 'parent':'assets/development_sampling_native_model_init_parent_v14.py',
 'worker':'assets/development_sampling_native_model_init_worker_v14.py',
 'admission':'assets/development_sampling_model_init_admission_v14.py',
 'monitor':'assets/development_sampling_actual_model_monitor_v14.py',
 'target':'assets/development_sampling_native_gpu_target_v14.py',
 'backend':'assets/development_sampling_source_bound_model_init_backend_v14.py',
 'driver':'assets/probe_development_sampling_native_model_init_v14.py',
 'loader':'assets/development_sampling_inference_source_loader_v15.py'}
NEW=list(CANONICAL.values())+[
 'assets/development_sampling_current_native_protocol_v4.py',
 'assets/development_sampling_native_reader_adapter_v2.py',
 'tests/regression/development_sampling_native_reader_adapter_v2_checks.py',
 'assets/probe_development_sampling_native_reader_adapter_v2.py']
TEST_MODULE='tests.regression.development_sampling_native_reader_adapter_v2_checks'
TEST_CLASS='NativeReaderAdapterChecks'
ARTIFACT_NAMES=('source_peer_review_v1.json','control_receipt_v1.json','controls_consumed_v1.json',
 'controls_stderr_v1.txt','controls_stdout_v1.txt','actual_outcome_v1.json','reconcile_consumed_v1.json',
 'actual_independent_review_v1.json','outcome_documentation_review_v1.json',
 'preservation_baseline_v1.json','protocol_v1.json','integration_plan_v1.json',
 'root_reconcile_workbench_v1.py','saved_native_reader_adapter_summary_v1.json',
 'workbench_check_v1.json','workbench_reconcile_consumed_v1.json','workbench_status_v1.json',
 'workbench_strict_v1.json','workbench_update_v1.json','final_receipt_v1.json')


def require(ok,message):
    if not ok:raise ValueError(message)


def previous():
    from assets import probe_development_sampling_current_native_protocol_v2 as old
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
        native_execution_authorized=False,native_protocol_producer_ready=False,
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
        execution_scope='THIRTY_TWO_CURRENT_NATIVE_READER_ADAPTER_CPU_CONTROLS_ONLY')


def publish(name,value):
    from assets import development_sampling_export_size_v2 as export
    require(name in ARTIFACT_NAMES,'Closed E225 artifact name')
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
    from assets import development_sampling_current_native_protocol_v4 as compiler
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
    names.update(NEW)
    require(len(names)<=128,'Current selected source cap; historical sources are separately preserved')
    return sorted(names)


def fresh_cases():
    tree=ast.parse((ROOT/NEW[-2]).read_bytes())
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and any(
        isinstance(b,ast.Attribute) and isinstance(b.value,ast.Name) and b.value.id=='unittest'
        and b.attr=='TestCase' for b in n.bases)]
    require(len(classes)==1 and classes[0].name==TEST_CLASS,'One current adapter CPU class')
    methods=sorted(n.name for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_'))
    require(len(methods)==len(set(methods))==32,'Exactly thirty-two distinct current adapter cases')
    return [name+' ('+TEST_MODULE+'.'+TEST_CLASS+')' for name in methods]


def failed_reader_inputs():
    """Read the closed failed V1; never execute its source or tests."""
    names={'preservation_baseline_v1.json','integration_plan_v1.json','protocol_v1.json',
        'source_peer_review_v1.json','controls_consumed_v1.json','controls_stderr_v1.txt',
        'controls_stdout_v1.txt','control_receipt_v1.json'}
    require(all(x.is_file() for x in FAILED_READER.iterdir())
        and {x.name for x in FAILED_READER.iterdir()}==names,'Closed failed E225 V1 eight originals')
    p=reader().read_json(FAILED_READER/'protocol_v1.json',max_bytes=4<<20)
    c=reader().read_json(FAILED_READER/'control_receipt_v1.json',max_bytes=4<<20)
    control=binding(FAILED_READER/'control_receipt_v1.json')
    require(control['sha256']=='9b57478c4d4b1ca3c355802a24855b23ae853c8d29728c3241b80dfb02c66ff2'
        and control['bytes']==71452,'Exact failed reader control')
    require(c['status']=='FAIL' and all(type(c[k]) is int and c[k]==n for k,n in
        (('tests',32),('fresh_tests',32),('retained_tests',0),('control_attempts',1),
         ('failures',0),('errors',3),('skipped',0))) and type(c['case_facts']) is dict
        and len(c['case_facts'])==29 and c['case_facts_match_named_methods'] is False,
        'V1 retains 29 saved facts and three error tails unknown')
    for key in ('raw_log_binding','raw_stdout_binding','control_marker_binding','source_review_binding'):
        require(c[key]==binding(resolve(c[key]['path'])),'Failed V1 original evidence join')
    require(c['protocol_binding']==binding(FAILED_READER/'protocol_v1.json'),'Failed V1 original protocol')
    require(p['integration_plan_binding']==binding(FAILED_READER/'integration_plan_v1.json')
        and p['preservation_baseline_binding']==binding(FAILED_READER/'preservation_baseline_v1.json'),
        'Failed V1 original frozen plan and baseline')
    require(binding(FAILED_READER/'controls_stderr_v1.txt')['sha256']==
        '401af9d427a933046d94ed2fd338afc6b11d4462b87a90a9bbb0d0528d0dea0c','Exact three NameError raw log')
    basis().recheck_snapshots(p['frozen_probe_sources'])
    require(len(p['frozen_probe_sources'])==70,'Original failed V1 selected sources')
    return p,[binding(FAILED_READER/name) for name in sorted(names)],control


def integration_plan(p):
    from assets import development_sampling_current_native_protocol_v4 as compiler
    from assets import development_sampling_native_reader_adapter_v2 as adapter
    raw=source_payloads(p);bindings={r['binding']['path']:r['binding'] for r in p['frozen_probe_sources']}
    blueprint=dict(schema=compiler.BLUEPRINT_SCHEMA,frozen_probe_sources=p['frozen_probe_sources'],
        runtime_snapshot=p['runtime_snapshot'],control_source_binding=bindings[NEW[-2]],control_class=TEST_CLASS,
        historical_bindings=dict(e224_r2_final=p['prior_final_binding'],
            e224_v1_failed_control=p['prior_failed_control_binding'],e221_v1_failed_actual=p['original_v1_failed_actual_binding'],
            e225_v1_failed_control=p['prior_failed_reader_control_binding']),
        artifact_namespace=OUT.relative_to(ROOT).as_posix(),reserved_native_namespace=NATIVE_CANDIDATE.relative_to(ROOT).as_posix())
    contract=compiler.compile_protocol(blueprint,payloads=raw,bindings=bindings)
    validation=compiler.validate_protocol(contract,payloads=raw,bindings=bindings)
    require(validation.get('status')=='VALID_PREPARED_CURRENT_SOURCE_CONTRACT'
        and all(validation.get(key) is True for key in ('prepared','current_contract_valid','metadata_only','reader_source_wiring_checked'))
        and all(validation.get(key) is False for key in ('can_launch','actor_loader_compatible','current_native_activation','native_authority_issued','capability_issued','native_protocol_producer_ready')),
        'Positive staged current contract without native authority')
    require(contract['control_contract']['cases']==p['control_cases'],'Current AST catalog join')
    require(contract['integration_delta']['source_wiring_checked'] is True,'Three reader source seams and registration recheck wired')
    return dict(schema='e225_native_reader_adapter_plan_v2',current_native_contract=contract,
        current_contract_sha256=compiler.canonical_contract_sha256(contract),contract_validation=validation,
        operational_envelope=adapter.operational_envelope(contract),fresh_control_tests=32,retained_control_tests=0,
        current_reader_source_wiring_checked=True,native_protocol_producer_ready=False,
        real_native_completion_verified=False,can_launch=False)


def prepare():
    old=previous();require(path_absent(OUT) and path_absent(NATIVE_CANDIDATE),'Fresh CPU namespace; no native namespace')
    op=old.check_sources();h=old.check_history();f=old.load('final_receipt_v1.json');final=binding(PRIOR/'final_receipt_v1.json')
    require(final['sha256']=='3cec98b163938d8deb97bc2f9969b9d7dccb7d232b4a8d542333d4a84ffc0822'
        and f['status']=='COMPLETE_CURRENT_NATIVE_PROTOCOL_CPU_ARCHIVE'
        and f['archive_complete'] is True and f['actual_status']=='PASS_CURRENT_NATIVE_PROTOCOL_CPU_ONLY',
        'Exact E224 R2 archive')
    artifacts=f['artifact_bindings']+[final]
    require(len(artifacts)==20 and {x.relative_to(ROOT).as_posix() for x in PRIOR.iterdir()}=={r['path'] for r in artifacts}
        and all(x.is_file() for x in PRIOR.iterdir()),'Original closed twenty-file archive')
    require(f['source_snapshot']==op['frozen_probe_sources'] and f['protected_history_after']==h,'Previous sources/history join')
    for row in artifacts+f['documentation_bindings']:require(binding(resolve(row['path']))==row,'Original archive/docs raw')
    require(sorted(r['path'] for r in f['documentation_bindings'])==sorted(basis().DOCS+[OLD_RECORD]),'Original seven indices and R067')
    protected={r['binding']['path']:r for r in old.load('preservation_baseline_v1.json')['protected_snapshots']}
    for row in op['frozen_probe_sources']+op['stdlib_reference_snapshots']:protected[row['binding']['path']]=row
    for row in artifacts+[binding(ROOT/OLD_RECORD)]:protected[row['path']]=snapshot(resolve(row['path']))
    failed_protocol,failed_artifacts,failed_control=failed_reader_inputs()
    for row in failed_protocol['frozen_probe_sources']:protected[row['binding']['path']]=row
    for row in failed_artifacts:protected[row['path']]=snapshot(resolve(row['path']))
    selected=[snapshot(ROOT/name) for name in source_names()]
    require(sum(r['binding']['bytes'] for r in selected)<=16<<20,'Original current source input cap')
    p=dict(schema='e225_native_reader_adapter_cpu_protocol_v2',frozen_probe_sources=selected,
        prior_failed_reader_source_snapshots=failed_protocol['frozen_probe_sources'],
        prior_failed_reader_artifact_bindings=failed_artifacts,prior_failed_reader_control_binding=failed_control,
        historical_project_source_snapshots=op['frozen_probe_sources'],
        prior_final_binding=final,previous_artifact_bindings=artifacts,
        prior_failed_control_binding=op['prior_failed_control_binding'],
        original_v1_failed_actual_binding=op['original_v1_failed_actual_binding'],
        runtime_snapshot=op['runtime_snapshot'],stdlib_reference_snapshots=op['stdlib_reference_snapshots'],
        measurement_source_rows=op['measurement_source_rows'],immutable_export_bindings=op['immutable_export_bindings'],
        control_interpreter=op['control_interpreter'],control_cases=fresh_cases(),
        fresh_control_tests=32,retained_control_tests=0,control_attempts_allowed=1,reconcile_attempts_allowed=1,
        source_count_cap=128,source_input_byte_cap=16<<20,native_attempts_allowed=0,model_attempts_allowed=0,**policy())
    assert_pure();plan=integration_plan(p);OUT.mkdir()
    p['preservation_baseline_binding']=publish('preservation_baseline_v1.json',dict(
        protected_snapshots=[protected[k] for k in sorted(protected)],protected_files=[protected[k]['binding'] for k in sorted(protected)],
        mutable_workbench_before=f['documentation_bindings'],formal_thesis_body=f['formal_thesis_body']))
    p['integration_plan_binding']=publish('integration_plan_v1.json',plan);publish('protocol_v1.json',p)
    return dict(status='FROZEN_CURRENT_NATIVE_READER_ADAPTER_CPU_R2',sources=len(selected),protected_files=len(protected),controls=32)


def check_sources():
    p=load('protocol_v1.json');old=previous();op=old.check_sources()
    basis().recheck_snapshots(p['frozen_probe_sources']);basis().recheck_snapshots(p['stdlib_reference_snapshots'])
    require(p['historical_project_source_snapshots']==op['frozen_probe_sources'],'All old project sources remain historical custody')
    failed_protocol,failed_artifacts,failed_control=failed_reader_inputs()
    require(p['prior_failed_reader_source_snapshots']==failed_protocol['frozen_probe_sources']
        and p['prior_failed_reader_artifact_bindings']==failed_artifacts
        and p['prior_failed_reader_control_binding']==failed_control,'Exact failed reader generation retained')
    require([r['binding']['path'] for r in p['frozen_probe_sources']]==source_names(),'Current selected native roots and controls')
    require(binding(PRIOR/'final_receipt_v1.json')==p['prior_final_binding'],'Original completed archive')
    require(all(x.is_file() for x in PRIOR.iterdir()) and
        {x.relative_to(ROOT).as_posix() for x in PRIOR.iterdir()}=={r['path'] for r in p['previous_artifact_bindings']},
        'Exact old twenty artifacts')
    for row in p['previous_artifact_bindings']:require(binding(resolve(row['path']))==row,'Original archive raw')
    require(p['runtime_snapshot']==op['runtime_snapshot'] and p['measurement_source_rows']==op['measurement_source_rows']
        and p['immutable_export_bindings']==op['immutable_export_bindings'],'Original runtime/measurement/export custody')
    require(binding(ROOT/'.venv/Scripts/python.exe')==p['control_interpreter'],'Same bound CPU interpreter')
    require(binding(OUT/'integration_plan_v1.json')==p['integration_plan_binding']
        and load('integration_plan_v1.json')==integration_plan(p),'Current frozen source plan')
    require(path_absent(NATIVE_CANDIDATE),'No native candidate namespace')
    assert_pure();return p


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
    exact=len(headers)==32 and {r[0] for r in headers}==set(p['control_cases']) and all(r[1]=='ok' for r in headers)
    facts=getattr(sys.modules.get(TEST_MODULE),'CASE_FACTS',{})
    require(type(facts) is dict,'Saved current case facts')
    match=set(facts)=={name.split(' ',1)[0] for name in p['control_cases']}
    status='PASS' if result.wasSuccessful() and not result.skipped and result.testsRun==32 and exact and match else 'FAIL'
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
    return {k:value[k] for k in ('status','tests','failures','errors','skipped')}


def reconcile():
    from assets import development_sampling_current_native_protocol_v4 as compiler
    from assets import development_sampling_native_reader_adapter_v2 as adapter
    p=reviewed();c=load('control_receipt_v1.json');before=check_history()
    require(c['status']=='PASS' and c['tests']==32 and c['fresh_tests']==32 and c['retained_tests']==0
        and c['failures']==c['errors']==c['skipped']==0 and c['exact_named_headers'] is True
        and c['case_facts_match_named_methods'] is True,'Complete saved current controls')
    require(all(type(c[k]) is int for k in ('tests','fresh_tests','retained_tests','failures','errors','skipped')),'Typed current counts')
    proto=binding(OUT/'protocol_v1.json');require(c['protocol_binding']==proto,'Current protocol')
    for name in ('raw_log_binding','raw_stdout_binding','control_marker_binding','source_review_binding'):
        require(c[name]==binding(resolve(c[name]['path'])),'Current raw proof join')
    plan=load('integration_plan_v1.json');contract=plan['current_native_contract']
    require(type(c.get('control_attempts')) is int and c['control_attempts']==1,
        'Actual control attempt is preserved')
    compiler.metadata._same(c.get('current_contract_sha256'),plan['current_contract_sha256'],'Actual current contract hash')
    compiler.metadata._same(c.get('sources'),contract['sources'],'Actual current control source bindings')
    for key,expected in policy().items():
        compiler.metadata._same(c.get(key),expected,'Actual saved CPU control scope '+key)
    require(type(c.get('case_facts')) is dict
        and set(c['case_facts'])=={name.split(' ',1)[0] for name in p['control_cases']},
        'Actual complete current case facts')
    consume('reconcile_consumed_v1.json')
    raw=source_payloads(p);bindings={r['binding']['path']:r['binding'] for r in p['frozen_probe_sources']}
    observations=dict(actual_native_jobs=c['native_jobs_created'],actual_native_processes=c['native_process_launches'],
        actual_gpu_queries=c['gpu_queries'],model_calls=c['model_calls'],optimizer_updates=c['optimizer_updates'],
        issued_live_capabilities=c['issued_live_capabilities'],arrays_decoded=c['arrays_decoded'],
        torch_imported=c['torch_imported'],checkpoint_payload_read=c['checkpoint_read'],
        sealed_outputs_read=c['sealed_outputs_read'],native_authority=c['actual_authority'],can_launch=c['can_launch'])
    receipt=dict(schema=compiler.RECEIPT_SCHEMA,status=c['status'],tests=c['tests'],fresh_tests=c['fresh_tests'],retained_tests=c['retained_tests'],
        failures=c['failures'],errors=c['errors'],skipped=c['skipped'],control_attempts=c['control_attempts'],protocol_binding=proto,
        contract_sha256=c['current_contract_sha256'],sources=c['sources'],
        log_binding=c['raw_log_binding'],stdout_binding=c['raw_stdout_binding'],
        marker_binding=c['control_marker_binding'],source_review_binding=c['source_review_binding'],observations=observations)
    bundle=dict(current_contract=contract,control_receipt=receipt,marker_raw=(OUT/'controls_consumed_v1.json').read_bytes(),
        stderr_raw=(OUT/'controls_stderr_v1.txt').read_bytes(),stdout_raw=(OUT/'controls_stdout_v1.txt').read_bytes(),
        protocol_binding=proto,stderr_binding=c['raw_log_binding'],stdout_binding=c['raw_stdout_binding'],
        marker_binding=c['control_marker_binding'],source_review_raw=(OUT/'source_peer_review_v1.json').read_bytes(),
        source_review_binding=c['source_review_binding'],operational_envelope=plan['operational_envelope'],reader_source_binding=None)
    outputs={}
    for role,canonical in adapter.READER_ROLES.items():
        current=copy.deepcopy(bundle);current['reader_source_binding']=contract['current_canonical_bindings'][canonical]
        outputs[role]=adapter.validate_reader_metadata(current,reader_role=role,payloads=raw,bindings=bindings)
    require(set(outputs)==set(adapter.READER_ROLES)
        and all(r.get('status')=='CURRENT_READER_METADATA_VALID_STAGED' and r.get('reader_role')==role
        and all(r.get(key) is True for key in ('current_reader_proof_valid','source_catalog_verified','current_controls_verified','metadata_only'))
        and all(r.get(key) is False for key in ('can_launch','native_authority_issued','capability_issued','current_native_activation','resource_ready','physical_inputs_observed','native_configuration_fresh_verified','native_protocol_producer_ready','current_adapter_controls_cover_complete_native_50','actor_loader_compatible'))
        and type(r.get('current_fresh_cases')) is int and r['current_fresh_cases']==32
        and type(r.get('retained_cases_counted')) is int and r['retained_cases_counted']==0
        for role,r in outputs.items()),'Positive saved CPU proof at all four roles')
    value=dict(status='PASS_CURRENT_NATIVE_READER_ADAPTER_CPU_ONLY',protocol_binding=proto,
        control_receipt_binding=binding(OUT/'control_receipt_v1.json'),control_log_binding=c['raw_log_binding'],
        control_stdout_binding=c['raw_stdout_binding'],tests=32,fresh_tests=32,retained_tests=0,
        case_facts=c['case_facts'],case_facts_are_saved_CPU_test_facts=True,
        current_native_protocol_plan=plan,current_reader_results=outputs,
        current_reader_source_wiring_checked=True,native_reserved_namespace_absent=path_absent(NATIVE_CANDIDATE),
        history_before=before,history_after=check_history(),**policy())
    check_sources();publish('actual_outcome_v1.json',value)
    return dict(status=value['status'],tests=32,fresh_tests=32,retained_tests=0,can_launch=False)


def archive():
    p=check_sources();h=check_history();a=load('actual_outcome_v1.json');r=load('actual_independent_review_v1.json')
    w=load('workbench_check_v1.json');dr=load('outcome_documentation_review_v1.json')
    proto=binding(OUT/'protocol_v1.json');actual=binding(OUT/'actual_outcome_v1.json')
    require(a['status']=='PASS_CURRENT_NATIVE_READER_ADAPTER_CPU_ONLY'
        and set(a['current_reader_results'])=={'bootstrap_load','worker_registration','outer_sources','outer_run'}
        and all(x['status']=='CURRENT_READER_METADATA_VALID_STAGED' and x['current_controls_verified'] is True
        and x['can_launch'] is False and x['resource_ready'] is False for x in a['current_reader_results'].values()),
        'Archive positive current CPU facts only')
    require(r['status']=='PASS' and r['blocking_findings']==[] and r['protocol_binding']==proto
        and r['actual_outcome_binding']==actual,'Saved actual review')
    require(dr['status']=='PASS' and dr['blocking_findings']==[] and dr['protocol_binding']==proto
        and dr['actual_outcome_binding']==actual and dr['workbench_check_binding']==binding(OUT/'workbench_check_v1.json')
        and dr['driver_binding']==binding(ROOT/NEW[-1]),'Documentation review')
    require(len(w['documentation_bindings'])==8 and sorted(x['path'] for x in w['documentation_bindings'])==sorted(basis().DOCS+[RECORD]),'Eight documents')
    for row in w['documentation_bindings']:require(binding(resolve(row['path']))==row,'Current documentation raw')
    require(all(x.is_file() for x in OUT.iterdir()) and {x.name for x in OUT.iterdir()}==set(ARTIFACT_NAMES)-{'final_receipt_v1.json'},
        'Closed nineteen artifacts before exclusive final')
    return publish('final_receipt_v1.json',dict(status='COMPLETE_NATIVE_READER_ADAPTER_CPU_ARCHIVE',archive_complete=True,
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
