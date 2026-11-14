"""Pure source-bound admission preparation; no native execution authority.

Inputs are explicit metadata and bytes. No filesystem, clock, process, model,
framework or actor module is imported or invoked. A valid fifty-case CPU receipt
always remains activation-blocked and cannot issue a native capability.
"""
import ast
import hashlib
import json
import re
from pathlib import PurePosixPath, PureWindowsPath

SCHEMA = 'e222_native_admission_preparation_plan_v1'
RECEIPT_SCHEMA = 'e222_prelaunch_cpu_control_receipt_v1'
CAPS = {'wall_seconds':900,'field_calls':10000,'cuda_allocated_bytes':2147483648,
    'host_rss_bytes':8589934592,'raw_export_bytes':33554432}
DIAGNOSTIC_CAPS = {'wall_seconds':240,'host_rss_bytes':4294967296,'field_calls':0}
OUTER_WATCHDOG = {'wall_seconds':270,'host_rss_bytes':4294967296,'poll_seconds':0.01,'cleanup_seconds':2}
MODEL_INIT = {'stage_initial':'TARGET_QUERY_ONLY','stage_model':'MODEL_INIT_ONLY','field_calls':0,
    'expires_from_original_owner_start_seconds':240,'full_job_authority':False,
    'reference_authority':False,'scientific_journal_authority':False}
CANONICAL_PATHS = {
    'bootstrap':'assets/development_sampling_native_model_init_bootstrap_v11.py',
    'parent':'assets/development_sampling_native_model_init_parent_v11.py',
    'worker':'assets/development_sampling_native_model_init_worker_v11.py',
    'admission':'assets/development_sampling_model_init_admission_v11.py',
    'monitor':'assets/development_sampling_actual_model_monitor_v11.py',
    'target':'assets/development_sampling_native_gpu_target_v11.py',
    'backend':'assets/development_sampling_source_bound_model_init_backend_v11.py',
    'driver':'assets/probe_development_sampling_native_model_init_v11.py',
    'loader':'assets/development_sampling_inference_source_loader_v12.py'}
GUARD_TIMING_PATH = 'assets/development_sampling_guard_timing_v1.py'
STAGE_IDS = ('worker_check_total','worker_qpc_before','worker_identity','owner_process_observer',
    'worker_process_observer','in_job','singleton_total','singleton_budget','singleton_member_query',
    'singleton_wait','query_flags','worker_RSS','worker_export','worker_qpc_after','worker_STOP',
    'parent_check_total','outer_watchdog_check_total','parent_cleanup_total','outer_cleanup_total')
PREPARATION_POLICY = {'native_authority':False,'native_activation_enabled':False,
    'native_protocol_issued':False,'source_prepared':True,'default_execution_changed':False,
    'quality':'NOT_EVALUATED','full_gradient_scientific_completions':'0/2','training_admission':'NO_GO',
    'scientific_completion':False,'checkpoint_payload_read':False,'sealed_outputs_read':False,
    'optimizer_updates':0,'model_calls':0,'gpu_calls':0,'arrays_decoded':False,'torch_imported':False}
OBSERVATIONS = {'actual_native_jobs':0,'actual_native_processes':0,'actual_gpu_queries':0,
    'model_calls':0,'optimizer_updates':0,'issued_live_capabilities':0,'arrays_decoded':False,
    'torch_imported':False,'checkpoint_payload_read':False,'sealed_outputs_read':False,
    'native_authority':False,'can_launch':False}
PLAN_KEYS = {'schema','frozen_probe_sources','runtime_snapshot','canonical_bindings','guard_timing_binding',
    'stage_ids','caps','diagnostic_caps','outer_watchdog','model_init','control_source_binding',
    'control_class','control_cases','fresh_control_tests','retained_control_tests','policy'}
RECEIPT_KEYS = {'schema','status','tests','fresh_tests','retained_tests','failures','errors','skipped',
    'control_attempts','protocol_binding','sources','log_binding','stdout_binding','marker_binding',
    'source_review_binding','observations'}
STDOUT_KEYS = {'status','tests','failures','errors','skipped','native_jobs','model_calls',
    'optimizer_updates','arrays_decoded','control_attempts'}
PROFILE_KEYS = {'schema','fixture_only','execution_ready','base_executable','base_version','launch_flags',
    'worker_creation_flags','child_creation_flags','venv_config_binding','psutil_bindings','image_bindings'}
MAX_SOURCES = 128
MAX_SOURCE_BYTES = 16 << 20
MAX_FILE_BYTES = 1 << 20
MAX_RAW_CONTROL_BYTES = 128 << 10


class NativeAdmissionPlanError(ValueError):
    pass


def _need(value, message):
    if not value:
        raise NativeAdmissionPlanError(message)


def _closed(value, keys, label):
    _need(type(value) is dict and set(value) == set(keys), 'Closed '+label)


def _same(value, expected, label):
    if type(expected) is dict:
        _closed(value, expected, label)
        for key in expected: _same(value[key], expected[key], label+'.'+key)
    elif type(expected) in (list, tuple):
        _need(type(value) is type(expected) and len(value) == len(expected), 'Exact '+label)
        for current, fixed in zip(value, expected): _same(current, fixed, label)
    else:
        _need(type(value) is type(expected) and value == expected, 'Exact '+label)


def _binding(value, *, source=False):
    _closed(value, ('path','bytes','sha256'), 'binding')
    name = value['path']
    _need(type(name) is str and 0 < len(name) <= 1024 and '\x00' not in name
        and '\n' not in name and '\r' not in name, 'Typed bounded binding path')
    _need(type(value['bytes']) is int and 0 <= value['bytes'] <= 16 << 20,
        'Typed bounded binding length')
    _need(type(value['sha256']) is str and re.fullmatch('[0-9a-f]{64}',value['sha256']) is not None,
        'Typed lowercase binding SHA256')
    if source:
        p = PurePosixPath(name)
        _need(name.endswith('.py') and '\\' not in name and not p.is_absolute()
            and ':' not in name and not PureWindowsPath(name).is_absolute()
            and '..' not in p.parts and p.as_posix() == name, 'Relative canonical source path')
        _need(value['bytes'] <= MAX_FILE_BYTES and (value['bytes'] > 0 or name == 'utils/__init__.py'),
            'Bounded source file bytes')
    return value


def _source_rows(rows):
    _need(type(rows) is list and 0 < len(rows) <= MAX_SOURCES, 'Bounded current source rows')
    names = []
    for row in rows:
        _closed(row, ('binding','identity'), 'source snapshot')
        b = _binding(row['binding'], source=True)
        _closed(row['identity'], ('device','inode','size','mtime_ns','ctime_ns'), 'source identity')
        for key,value in row['identity'].items():
            _need(type(value) is int and (value >= 0 if key == 'size' else value > 0), 'Typed source identity')
        _need(row['identity']['size'] == b['bytes'], 'Source identity length joins binding')
        names.append(b['path'])
    _need(names == sorted(set(names)) and sum(row['binding']['bytes'] for row in rows) <= MAX_SOURCE_BYTES,
        'Sorted unique bounded source closure')
    return {row['binding']['path']:row['binding'] for row in rows}


def _runtime(snapshot):
    _closed(snapshot, ('schema','profile','files'), 'runtime snapshot')
    _same(snapshot['schema'], 'development_sampling_cpu_runtime_snapshot_v1', 'runtime schema')
    p = snapshot['profile']; _closed(p, PROFILE_KEYS, 'runtime profile')
    for key,value in {'schema':'development_sampling_cpu_runtime_v1','fixture_only':True,'execution_ready':False,
            'base_version':[3,9,13],'launch_flags':['-I','-S','-B'],
            'worker_creation_flags':12,'child_creation_flags':8}.items(): _same(p[key], value, key)
    base = p['base_executable']; _need(type(base) is str and 0 < len(base) <= 1024
        and '\x00' not in base and '\n' not in base and '\r' not in base, 'Typed runtime image')
    image = PureWindowsPath(base)
    _need(image.is_absolute() and image.name == 'python.exe' and '..' not in image.parts,
        'Absolute original Windows base image')
    _need(_binding(p['venv_config_binding'])['path'] == '.venv/pyvenv.cfg', 'Original venv configuration path')
    _need(0 < p['venv_config_binding']['bytes'] <= MAX_FILE_BYTES, 'Bounded original venv configuration')
    psutil = sorted('.venv/Lib/site-packages/psutil/'+name for name in
        ('__init__.py','_common.py','_ntuples.py','_psutil_windows.pyd','_pswindows.py'))
    _need(type(p['psutil_bindings']) is list and len(p['psutil_bindings']) == 5
        and [_binding(b)['path'] for b in p['psutil_bindings']] == psutil, 'Five declared psutil files')
    _need(all(0 < b['bytes'] <= MAX_FILE_BYTES for b in p['psutil_bindings']), 'Bounded original psutil file sizes')
    _need(type(p['image_bindings']) is list and len(p['image_bindings']) == 2,
        'Two original runtime image bindings')
    image_paths = [_binding(b)['path'] for b in p['image_bindings']]
    _need(image_paths == sorted(image_paths) and all(PureWindowsPath(path).is_absolute()
        and '..' not in PureWindowsPath(path).parts for path in image_paths)
        and {PureWindowsPath(path) for path in image_paths} == {image,image.parent/'python39.dll'},
        'Original base Python and adjacent DLL; historical path spelling preserved')
    bindings = sorted([p['venv_config_binding'],*p['psutil_bindings'],*p['image_bindings']],key=lambda b:b['path'])
    _need(type(snapshot['files']) is list and len(snapshot['files']) == 8, 'Exactly eight runtime snapshots')
    for row,b in zip(snapshot['files'], bindings):
        _closed(row, ('binding','path','device','inode','size','mtime_ns'), 'runtime file row')
        _same(row['binding'],b,'ordered same runtime file binding')
        _same(row['path'],b['path'],'ordered original runtime path')
        _need(b['bytes'] > 0, 'Nonempty original runtime file binding')
        _need(all(type(row[k]) is int and row[k] > 0 for k in ('device','inode','size','mtime_ns'))
            and row['size'] == b['bytes'], 'Original runtime four identity fields')


def validate_preparation_plan(plan):
    _closed(plan, PLAN_KEYS, 'preparation plan')
    _same(plan['schema'], SCHEMA, 'plan schema')
    sources = _source_rows(plan['frozen_probe_sources']); _runtime(plan['runtime_snapshot'])
    _closed(plan['canonical_bindings'], CANONICAL_PATHS, 'nine canonical roles')
    for role,name in CANONICAL_PATHS.items():
        current = _binding(plan['canonical_bindings'][role], source=True)
        _need(current['path'] == name and sources.get(name) == current, 'Current canonical role source join')
    _need(_binding(plan['guard_timing_binding'],source=True) == sources.get(GUARD_TIMING_PATH)
        and plan['guard_timing_binding']['path'] == GUARD_TIMING_PATH, 'Current guard timing source join')
    for key,value in (('stage_ids',list(STAGE_IDS)),('caps',CAPS),('diagnostic_caps',DIAGNOSTIC_CAPS),
            ('outer_watchdog',OUTER_WATCHDOG),('model_init',MODEL_INIT),('policy',PREPARATION_POLICY)):
        _same(plan[key], value, key)
    _same(plan['fresh_control_tests'],50,'current fresh test count')
    _same(plan['retained_control_tests'],0,'historical cases cannot count as current tests')
    test = _binding(plan['control_source_binding'],source=True)
    _need(test['path'].startswith('tests/regression/') and sources.get(test['path']) == test, 'Current test source join')
    cls = plan['control_class']
    _need(type(cls) is str and re.fullmatch('[A-Za-z_][A-Za-z_0-9]{0,127}',cls) is not None, 'Closed current test class')
    cases = plan['control_cases']; module = test['path'][:-3].replace('/','.')
    _need(type(cases) is list and len(cases) == 50 and all(type(case) is str for case in cases),
        'Exactly fifty declared current cases')
    _need(cases == sorted(set(cases)), 'Sorted fifty unique current case names')
    pattern = r'test_[A-Za-z_0-9]+ \('+re.escape(module+'.'+cls)+r'\)'
    _need(all(len(case) <= 512 and re.fullmatch(pattern,case) is not None for case in cases),
        'Exact current test module/class identity')
    return dict(status='PREPARATION_PLAN_VALID_NATIVE_ACTIVATION_BLOCKED',metadata_only=True,can_launch=False,
        native_authority=False,source_count=len(sources),current_case_count=50,retained_case_count=0,
        declarative_case_names_not_independent_execution_proof=True)


def _json(raw):
    _need(type(raw) is bytes and 0 < len(raw) <= MAX_RAW_CONTROL_BYTES, 'Bounded explicit raw JSON bytes')
    def pairs(items):
        value = {}
        for key,item in items:
            _need(key not in value, 'Duplicate JSON key denied'); value[key] = item
        return value
    def constant(value): raise NativeAdmissionPlanError('Nonfinite JSON token denied')
    try: return json.loads(raw.decode('utf8'),object_pairs_hook=pairs,parse_constant=constant)
    except (UnicodeError,json.JSONDecodeError) as error:
        raise NativeAdmissionPlanError('Strict raw JSON decoding') from error


def _raw(raw, binding):
    _binding(binding)
    _need(type(raw) is bytes and 0 < len(raw) <= MAX_RAW_CONTROL_BYTES and len(raw) == binding['bytes']
        and hashlib.sha256(raw).hexdigest() == binding['sha256'], 'Exact current raw bytes/SHA join')


def verify_prelaunch_controls(plan, receipt, marker, raw_log, *, raw_stdout, protocol_binding,
        log_binding, stdout_binding, marker_binding, source_review, source_review_binding):
    validate_preparation_plan(plan)
    _binding(protocol_binding)
    parent = PurePosixPath(protocol_binding['path']).parent
    _need(PurePosixPath(protocol_binding['path']).name == 'protocol_v1.json', 'Exact protocol filename')
    for value,name in ((log_binding,'controls_stderr_v1.txt'),(stdout_binding,'controls_stdout_v1.txt'),
            (marker_binding,'controls_consumed_v1.json'),(source_review_binding,'source_peer_review_v1.json')):
        _binding(value); _need(value['path'] == (parent/name).as_posix(), 'Same current artifact namespace')
    for raw,value in ((raw_log,log_binding),(raw_stdout,stdout_binding),(marker,marker_binding),(source_review,source_review_binding)):
        _raw(raw,value)
    mark = _json(marker); _same(mark,dict(attempt=1,automatic_retries=0,protocol_binding=protocol_binding),'one controls marker')
    peer = _json(source_review)
    _need(type(peer) is dict and peer.get('status') == 'PASS' and peer.get('blocking_findings') == []
        and type(peer.get('blocking_findings')) is list and 'protocol_binding' in peer
        and 'frozen_probe_sources' in peer, 'Completed current bound source review')
    _same(peer['protocol_binding'],protocol_binding,'current source review protocol join')
    _same(peer['frozen_probe_sources'],plan['frozen_probe_sources'],'current source review frozen source join')
    for flag in ('native_authority','can_launch','capability_issued','native_activation_enabled'):
        if flag in peer: _same(peer[flag],False,'source review grants no authority')
    _closed(receipt, RECEIPT_KEYS, 'current CPU control receipt')
    for key,value in (('schema',RECEIPT_SCHEMA),('status','PASS'),('tests',50),('fresh_tests',50),
            ('retained_tests',0),('failures',0),('errors',0),('skipped',0),('control_attempts',1),
            ('protocol_binding',protocol_binding),('sources',plan['frozen_probe_sources']),
            ('log_binding',log_binding),('stdout_binding',stdout_binding),('marker_binding',marker_binding),
            ('source_review_binding',source_review_binding),('observations',OBSERVATIONS)):
        _same(receipt[key],value,key)
    stdout = _json(raw_stdout); _closed(stdout,STDOUT_KEYS,'current control stdout')
    _same(stdout,dict(status='PASS',tests=50,failures=0,errors=0,skipped=0,native_jobs=0,
        model_calls=0,optimizer_updates=0,arrays_decoded=False,control_attempts=1),'current raw stdout')
    try: text = raw_log.decode('utf8')
    except UnicodeError as error: raise NativeAdmissionPlanError('Strict stderr decoding') from error
    _need('FAIL' not in text and 'ERROR' not in text, 'No failed or errored raw case')
    lines = text.splitlines(); headers = [line.rsplit(' ... ',1) for line in lines if line.lstrip().startswith('test_')]
    _need(len(headers) == 50 and all(len(row) == 2 and row[1] == 'ok' for row in headers)
        and len({row[0] for row in headers}) == 50 and {row[0] for row in headers} == set(plan['control_cases']),
        'Fifty distinct current case headers; summary alone is insufficient')
    summaries = [line for line in lines if line.lstrip().startswith('Ran ')]
    _need(len(summaries) == 1 and re.fullmatch(r'Ran 50 tests in [0-9]+(?:\.[0-9]+)?s',summaries[0]) is not None
        and sum(line.strip() == 'OK' for line in lines) == 1
        and [line for line in lines if line.strip()][-1] == 'OK', 'One complete fifty-case unittest terminal')
    return dict(status='CPU_METADATA_VALID_NATIVE_ACTIVATION_BLOCKED',metadata_only=True,can_launch=False,
        native_authority=False,metadata_control_complete=True,current_fresh_cases=50,retained_cases_counted=0,
        protocol_binding=dict(protocol_binding),source_review_binding=dict(source_review_binding),
        no_native_capability_issued=True,full_live_call_closure_complete=False,scientific_completion=False,
        declarative_case_names_not_independent_execution_proof=True)


def _assignment(tree, name, env=None):
    env = {} if env is None else env
    node = next((n.value for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id == name for t in n.targets)),None)
    _need(node is not None,'Source-bound assignment '+name)
    def literal(value):
        if isinstance(value,ast.Name): _need(value.id in env,'Closed source constant'); return env[value.id]
        if isinstance(value,(ast.List,ast.Tuple,ast.Set)):
            items = [literal(v) for v in value.elts]
            return set(items) if isinstance(value,ast.Set) else tuple(items) if isinstance(value,ast.Tuple) else items
        return ast.literal_eval(value)
    return literal(node)


def audit_staged_executor(payloads, bindings):
    _need(type(payloads) is dict and type(bindings) is dict and set(payloads) == set(bindings)
        and 0 < len(payloads) <= MAX_SOURCES, 'Closed explicit AST source bundle')
    trees = {}
    for name,raw in payloads.items():
        b = _binding(bindings[name],source=True)
        _need(b['path'] == name and type(raw) is bytes and len(raw) == b['bytes']
            and hashlib.sha256(raw).hexdigest() == b['sha256'], 'Source-bound AST bytes')
        try: trees[name] = ast.parse(raw,filename=name)
        except SyntaxError as error: raise NativeAdmissionPlanError('Bounded source AST syntax') from error
        _need(sum(1 for node in ast.walk(trees[name])) <= 100000, 'Bounded per-source AST nodes')
    _need(sum(len(raw) for raw in payloads.values()) <= MAX_SOURCE_BYTES
        and all(name in trees for name in CANONICAL_PATHS.values()), 'Bounded current canonical AST closure')
    boot = trees[CANONICAL_PATHS['bootstrap']]; outer = trees[CANONICAL_PATHS['driver']]
    env = {k:_assignment(boot,k) for k in ('SOURCE','PARENT','WORKER')}
    names = set(_assignment(outer,'NEW')) | _assignment(boot,'MINIMUM_SOURCES',env)
    _need(names <= set(trees),'Every declared current seed has explicit bytes')
    pending = list(names); unresolved = []; dynamic = []
    while pending:
        name = pending.pop()
        for node in ast.walk(trees[name]):
            dependencies = []
            if isinstance(node,ast.ImportFrom):
                if node.level or any(a.name == '*' for a in node.names):
                    unresolved.append(dict(path=name,line=node.lineno,kind='RELATIVE_OR_WILDCARD_IMPORT'))
                elif node.module == 'assets': dependencies = ['assets/'+a.name+'.py' for a in node.names]
                elif (node.module or '').startswith(('assets.','utils.','models.','datasets.')):
                    dependencies = [node.module.replace('.','/')+'.py']
            elif isinstance(node,ast.Import):
                dependencies = [a.name.replace('.','/')+'.py' for a in node.names
                    if a.name.startswith(('assets.','utils.','models.','datasets.'))]
            elif isinstance(node,ast.Call) and (isinstance(node.func,ast.Name) and node.func.id == '__import__'
                    or isinstance(node.func,ast.Attribute) and node.func.attr in ('import_module','spec_from_file_location')):
                dynamic.append(dict(path=name,line=node.lineno,kind='DYNAMIC_IMPORT_OR_SOURCE_LOADER'))
            for dependency in dependencies:
                if dependency not in trees:
                    unresolved.append(dict(path=name,line=node.lineno,dependency=dependency,kind='UNDECLARED_IMPORT_SOURCE'))
                elif dependency not in names: names.add(dependency); pending.append(dependency)
    _need(len(names) <= MAX_SOURCES,'Bounded static import inventory')
    site_key = lambda row:(row['path'],row['line'],row['kind'],row.get('dependency',''))
    unresolved.sort(key=site_key); dynamic.sort(key=site_key)
    blockers = []
    def blocked(code,role,lines,message):
        blockers.append(dict(code=code,path=CANONICAL_PATHS[role],source_lines=sorted(set(lines)),message=message))
    def lines(tree, value):
        return [n.lineno for n in ast.walk(tree) if isinstance(n,ast.Constant) and n.value == value]
    def calls(tree, attr):
        return [n.lineno for n in ast.walk(tree) if isinstance(n,ast.Call)
            and (isinstance(n.func,ast.Attribute) and n.func.attr == attr
                or isinstance(n.func,ast.Name) and n.func.id == attr)]
    anchors = {role:{n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        for role,tree in ((role,trees[name]) for role,name in CANONICAL_PATHS.items())}
    for role in ('bootstrap','parent','worker','driver'):
        _need(_assignment(trees[CANONICAL_PATHS[role]],'NATIVE_ACTIVATION_ENABLED') is False,
            'Current staged activation remains disabled')
    blocked('NATIVE_ACTIVATION_DISABLED','bootstrap',[anchors['bootstrap']['load'].lineno],
        'Frozen actors refuse activation; metadata cannot change their constants.')
    catalog = _assignment(outer,'TEST_MODULES')
    blocked('CURRENT_CONTROL_CATALOG_STILL_E215','driver',lines(outer,catalog[0]),
        'Historical observed_init_v1 controls bind v10/loader11, not fifty fresh candidate cases.')
    blocked('RETAINED_42_ARE_HISTORICAL_ONLY','bootstrap',lines(anchors['bootstrap']['load'],'retained_control_tests'),
        'Eight plus forty-two aggregate contract is not fifty fresh current-candidate cases.')
    blocked('DECLARED_63_DIFFERS_STATIC_CLOSURE','driver',lines(anchors['driver']['check_sources'],'source_count'),
        'Legacy source count is 63; explicit current recursive import inventory has '+str(len(names))+' files.')
    run = anchors['driver']['run']; verifier_lines = calls(run,'verify_prelaunch_controls')
    resource_lines = calls(run,'NativeQPC')+calls(run,'create_native_job')+calls(run,'Popen')
    blocked('PRELAUNCH_VERIFIER_NOT_WIRED','driver',[run.lineno],
        'Shared verifier has not been wired before first NativeQPC/Job/Popen in frozen actors.')
    worker_run = anchors['worker']['run']
    remember = next(n for n in worker_run.body if isinstance(n,ast.FunctionDef) and n.name == 'remember')
    worker_risk_lines = [remember.lineno]+calls(remember,'failure')+calls(worker_run,'current_worker_receipt')
    blocked('WORKER_LEDGER_CAN_ABORT_CLEANUP','worker',worker_risk_lines,
        'Unshielded remember/support.failure or condition receipt can interrupt retirement/query cleanup.')
    completion = anchors['parent']['_validate_worker_model_init_completion']
    completion_timing_validated = bool(lines(completion,'guard_timing'))
    blocked('PARENT_COMPLETION_TIMING_NOT_VALIDATED','parent',[completion.lineno],
        'Worker completion predicate does not validate diagnostic guard timing health.')
    resource_try = next(n for n in run.body if isinstance(n,ast.Try))
    blocked('OUTER_QPC_BEFORE_RESOURCE_TRY','driver',calls(run,'NativeQPC')+[resource_try.lineno],
        'First NativeQPC/sample precedes resource try; early failure receipt/cleanup custody is unproved.')
    declared = _assignment(trees[CANONICAL_PATHS['loader']],'MODEL_SOURCE_NAMES')
    _need(len(declared) == 9 and all(n in trees for n in declared),'Nine separately declared inference sources')
    initializers = [n for n in declared if n.endswith('/__init__.py')]
    return dict(status='STAGED_EXECUTOR_NOT_NATIVE_READY',metadata_only=True,can_launch=False,native_authority=False,
        blocking_conditions=blockers,static_call_closure=dict(kind='STATIC_IMPORT_SOURCE_INVENTORY_NOT_COMPLETE_CALL_GRAPH',source_count=len(names),sorted_paths=sorted(names),
            source_bindings=[bindings[n] for n in sorted(names)],filesystem_probed=False,actors_imported=False),
        unresolved_imports=unresolved,dynamic_import_sites=dynamic,
        stage_audit=dict(parent_completion_checks_guard_timing=completion_timing_validated,
            prelaunch_verifier_call_lines=verifier_lines,resource_call_lines=sorted(resource_lines),
            dynamic_live_wrapper_health=None,complete_native_gate_observation=None),
        declared_inference_sources=list(declared),executable_inference_leaves=[n for n in declared if n not in initializers],
        nonexecuted_package_initializers=initializers,framework_stdlib_DLL_ABI_closure_complete=False,
        full_live_call_closure_complete=False,metadata_control_complete=False,
        current_fresh_control_execution_observed=False,native_API_timings=None,scientific_completion=False)


def describe():
    return dict(schema=SCHEMA,status='DESCRIBE_ONLY_NO_IO',metadata_only=True,can_launch=False,native_authority=False,
        current_fresh_controls_required=50,historical_controls_counted=0,actors_imported=False,
        native_clock_constructed=False,native_jobs_created=0,process_launches=0,model_calls=0,
        checkpoint_payload_read=False,sealed_outputs_read=False,scientific_completion=False,
        full_gradient_scientific_completions='0/2',training_admission='NO_GO')
