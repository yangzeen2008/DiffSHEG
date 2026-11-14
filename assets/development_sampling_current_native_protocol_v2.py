"""Source-bound current-generation native admission definition, without authority.

Only explicit bytes/metadata are parsed. A prepared definition and its fifty
current CPU cases can become ready for actor adapter review. They never create
a live capability or make the frozen staged actor loader compatible.
"""
import ast
import copy
import hashlib
import json
import re
from assets import development_sampling_native_admission_plan_v1 as metadata

SCHEMA = 'e224r2_current_native_protocol_v2'
BLUEPRINT_SCHEMA = 'e224r2_current_native_blueprint_v2'
RECEIPT_SCHEMA = 'e224r2_current_native_control_receipt_v2'
ARTIFACT_NAMESPACE = 'logs/e224_native_admission_contract_cpu_r2_20261012'
RESERVED_NATIVE_NAMESPACE = 'logs/e224_native_admission_contract_candidate_r2_20261012'
CONTROL_SOURCE = 'tests/regression/development_sampling_current_native_protocol_v2_checks.py'
CONTROL_CLASS = 'CurrentNativeProtocolChecks'
CANONICAL_PATHS = {
    'bootstrap':'assets/development_sampling_native_model_init_bootstrap_v12.py',
    'parent':'assets/development_sampling_native_model_init_parent_v12.py',
    'worker':'assets/development_sampling_native_model_init_worker_v12.py',
    'admission':'assets/development_sampling_model_init_admission_v12.py',
    'monitor':'assets/development_sampling_actual_model_monitor_v12.py',
    'target':'assets/development_sampling_native_gpu_target_v12.py',
    'backend':'assets/development_sampling_source_bound_model_init_backend_v12.py',
    'driver':'assets/probe_development_sampling_native_model_init_v12.py',
    'loader':'assets/development_sampling_inference_source_loader_v13.py'}
BLUEPRINT_KEYS = {'schema','frozen_probe_sources','runtime_snapshot','control_source_binding',
    'control_class','historical_bindings','artifact_namespace','reserved_native_namespace'}
PROTOCOL_KEYS = {'schema','generation','blueprint','current_canonical_bindings','sources','source_count',
    'source_count_cap','source_input_byte_cap','static_import_inventory','runtime_profile','runtime_snapshot',
    'caps','diagnostic_caps','outer_watchdog','model_init','debug_launch_policy','export_observation_policy',
    'phase_contract','stage_ids','context_schemas','control_contract','integration_delta','admission_state',
    'historical_evidence_is_current_controls'}
RECEIPT_KEYS = {'schema','status','tests','fresh_tests','retained_tests','failures','errors','skipped',
    'control_attempts','protocol_binding','contract_sha256','sources','log_binding','stdout_binding',
    'marker_binding','source_review_binding','observations'}
OBSERVATIONS = {'actual_native_jobs':0,'actual_native_processes':0,'actual_gpu_queries':0,
    'model_calls':0,'optimizer_updates':0,'issued_live_capabilities':0,'arrays_decoded':False,
    'torch_imported':False,'checkpoint_payload_read':False,'sealed_outputs_read':False,
    'native_authority':False,'can_launch':False}
HISTORY_PATHS = {
    'e222_final':'logs/e222_native_admission_plan_20261012/final_receipt_v1.json',
    'e223_final':'logs/e223_native_recovery_cpu_20261012/final_receipt_v1.json',
    'e224_v1_failed_control':'logs/e224_native_admission_contract_cpu_20261012/control_receipt_v1.json',
    'e221_v1_failed_actual':'logs/e221_full_guard_wiring_20261012/actual_outcome_v1.json'}
MAX_RAW_BYTES = 128 << 10
MAX_REVIEW_BYTES = 512 << 10


class CurrentNativeProtocolError(ValueError):
    pass


def _require(value,message):
    if not value:raise CurrentNativeProtocolError(message)


def _constant(tree,name,environment=None):
    env={} if environment is None else environment
    nodes=[n.value for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id==name for t in n.targets)]
    _require(len(nodes)==1,'One bound source constant: '+name)
    return _literal(nodes[0],env)


def _literal(node,env):
    if isinstance(node,ast.Constant):return node.value
    if isinstance(node,ast.Name):
        _require(node.id in env,'Closed source constant name');return env[node.id]
    if isinstance(node,ast.Dict):
        _require(all(k is not None for k in node.keys),'No expanded source dictionary')
        keys=[_literal(k,env) for k in node.keys]
        _require(len(set(keys))==len(keys),'Unique source dictionary keys')
        return {k:_literal(v,env) for k,v in zip(keys,node.values)}
    if isinstance(node,(ast.List,ast.Tuple,ast.Set)):
        values=[_literal(v,env) for v in node.elts]
        return tuple(values) if isinstance(node,ast.Tuple) else set(values) if isinstance(node,ast.Set) else values
    if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.LShift,ast.Mult)):
        left,right=_literal(node.left,env),_literal(node.right,env)
        _require(type(left) is type(right) is int and 0<=left<=1<<40 and 0<=right<=1<<40,
            'Bounded integer source expression')
        if isinstance(node.op,ast.LShift):_require(right<=40,'Bounded source shift');return left << right
        return left*right
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
        name=node.func.id
        if name=='dict':
            _require(not node.args and all(k.arg is not None for k in node.keywords),'Closed source dict keywords')
            keys=[k.arg for k in node.keywords];_require(len(keys)==len(set(keys)),'Unique source dict keywords')
            return {k.arg:_literal(k.value,env) for k in node.keywords}
        _require(name in ('frozenset','len','sorted','list') and len(node.args)==1 and not node.keywords,
            'Closed source collection expression')
        value=_literal(node.args[0],env)
        _require(type(value) in (list,tuple,set,frozenset),'Closed source collection value')
        return frozenset(value) if name=='frozenset' else len(value) if name=='len' else sorted(value) if name=='sorted' else list(value)
    raise CurrentNativeProtocolError('Unsupported source constant expression')


def _source_bundle(blueprint,payloads,bindings):
    rows=metadata._source_rows(blueprint['frozen_probe_sources'])
    _require(type(payloads) is dict and type(bindings) is dict and set(payloads)==set(bindings)==set(rows),
        'Explicit complete frozen source bundle')
    metadata._same(bindings,rows,'typed source binding map')
    trees={}
    for name,raw in payloads.items():
        _require(type(raw) is bytes and len(raw)==rows[name]['bytes']
            and hashlib.sha256(raw).hexdigest()==rows[name]['sha256'],'Exact explicit source bytes')
        try:tree=ast.parse(raw,filename=name)
        except SyntaxError as error:raise CurrentNativeProtocolError('Bounded source AST syntax') from error
        _require(sum(1 for _ in ast.walk(tree))<=100000,'Bounded source AST nodes')
        trees[name]=tree
    _require(all(name in trees for name in CANONICAL_PATHS.values()),'Current nine canonical sources')
    return rows,trees


def _catalog(tree,binding):
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and any(
        isinstance(b,ast.Attribute) and isinstance(b.value,ast.Name) and b.value.id=='unittest'
        and b.attr=='TestCase' for b in n.bases)]
    _require(len(classes)==1 and classes[0].name==CONTROL_CLASS,'One current declared CPU control class')
    methods=[n.name for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_')]
    _require(len(methods)==len(set(methods))==50 and all(re.fullmatch(r'test_[A-Za-z_0-9]+',n) for n in methods),
        'Exactly fifty source-declared unique current methods')
    module=binding['path'][:-3].replace('/','.')
    return dict(source_binding=copy.deepcopy(binding),module=module,class_name=CONTROL_CLASS,
        cases=sorted(n+' ('+module+'.'+CONTROL_CLASS+')' for n in methods),
        tests=50,fresh_tests=50,retained_tests=0,control_attempts_allowed=1,
        method_names_are_execution_proof=False)


def _inventory(trees,boot,outer):
    env={k:_constant(boot,k) for k in ('SOURCE','PARENT','WORKER')}
    names=set(CANONICAL_PATHS.values())|set(_constant(boot,'MINIMUM_SOURCES',env))|set(_constant(outer,'NEW'))
    _require(names<=set(trees),'Every current inventory seed supplied')
    pending=sorted(names);dynamic=[];unresolved=[]
    while pending:
        path=pending.pop()
        for node in ast.walk(trees[path]):
            dependencies=[]
            if isinstance(node,ast.ImportFrom):
                if node.level or any(a.name=='*' for a in node.names):
                    unresolved.append(dict(path=path,line=node.lineno,kind='RELATIVE_OR_WILDCARD_IMPORT'))
                elif node.module=='assets':dependencies=['assets/'+a.name+'.py' for a in node.names]
                elif (node.module or '').startswith(('assets.','utils.','models.','datasets.')):
                    dependencies=[node.module.replace('.','/')+'.py']
            elif isinstance(node,ast.Import):
                dependencies=[a.name.replace('.','/')+'.py' for a in node.names
                    if a.name.startswith(('assets.','utils.','models.','datasets.'))]
            elif isinstance(node,ast.Call) and (isinstance(node.func,ast.Name) and node.func.id=='__import__'
                    or isinstance(node.func,ast.Attribute) and node.func.attr in ('import_module','spec_from_file_location')):
                dynamic.append(dict(path=path,line=node.lineno,kind='DYNAMIC_IMPORT_OR_SOURCE_LOADER'))
            for dependency in dependencies:
                if dependency not in trees:unresolved.append(dict(path=path,line=node.lineno,
                    kind='UNDECLARED_PROJECT_SOURCE',dependency=dependency))
                elif dependency not in names:names.add(dependency);pending.append(dependency)
    key=lambda row:(row['path'],row['line'],row['kind'],row.get('dependency',''))
    return sorted(names),sorted(dynamic,key=key),sorted(unresolved,key=key)


def _integration_delta(trees,rows,old_schema):
    sites=[]
    for role,function in (('bootstrap','load'),('driver','check_sources'),('driver','run')):
        path=CANONICAL_PATHS[role]
        node=next(n for n in trees[path].body if isinstance(n,ast.FunctionDef) and n.name==function)
        calls=[dict(line=n.lineno,name=n.func.id if isinstance(n.func,ast.Name) else n.func.attr)
            for n in ast.walk(node) if isinstance(n,ast.Call) and isinstance(n.func,(ast.Name,ast.Attribute))]
        evidence=[dict(line=n.lineno,value=n.value) for n in ast.walk(node) if isinstance(n,ast.Constant)
            and (type(n.value) is int and n.value in (8,42,63)
                or type(n.value) is str and n.value in ('retained_control_evidence','fresh_stdout_binding',
                    'fresh_stderr_binding','prior_e212_final_binding'))]
        sites.append(dict(path=path,function=function,line=node.lineno,end_line=node.end_lineno,
            source_binding=copy.deepcopy(rows[path]),calls=sorted(calls,key=lambda r:(r['line'],r['name'])),
            legacy_evidence=sorted(evidence,key=lambda r:(r['line'],str(r['value']))),adapter_installed=False))
    fresh_gates=[]
    gate_specs=((CANONICAL_PATHS['bootstrap'],'load','CLOSED_SHELL_ENVIRONMENT'),
        (CANONICAL_PATHS['driver'],'check_sources','ORIGINAL_STDLIB_SHELL_RAW_BINDING'),
        (CANONICAL_PATHS['parent'],'run','FRESH_RUNTIME_AND_DEBUG_CONFIGURATION'),
        (CANONICAL_PATHS['target'],'_verify_dll','FRESH_NVML_DLL_RAW_IDENTITY_AND_SHA'),
        (CANONICAL_PATHS['target'],'select_device','ACTUAL_NVML_DEVICE_QUERY_AND_SHUTDOWN'),
        (CANONICAL_PATHS['admission'],'open_model_init_entry','EXTERNAL_MATERIAL_CONTEXT_AND_RAW_CAPTURE'),
        (CANONICAL_PATHS['admission'],'recheck_model_material','FRESH_ORIGINAL_MATERIAL_RAW_RECHECK'),
        ('assets/development_sampling_model_init_debug_pump_v2.py','BorrowedModelInitDebugPump.__init__',
            'WIN_DLL_KERNEL32_NTDLL_PSAPI_RUNTIME_ABI'))
    for path,function,kind in gate_specs:
        node=trees[path]
        for part in function.split('.'):
            node=next(n for n in node.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==part)
        fresh_gates.append(dict(path=path,function=function,kind=kind,line=node.lineno,end_line=node.end_lineno,
            source_binding=copy.deepcopy(rows[path]),fresh_native_observation_performed=False))
    return dict(integration_sites=sites,current_actor_schema=old_schema,new_schema_differs=True,
        legacy_counts_are_incompatible=True,legacy_source_count_is_not_new_contract_count=True,
        old_prelaunch_witness_is_preparation_only=True,registration_recheck_must_be_preserved=True,
        all_shared_admission_must_precede_any_NativeQPC_Job_Popen=True,
        actor_adapter_installation_required=True,registry_rebinding_permitted=False,
        complete_live_native_chain_verified=False,framework_stdlib_DLL_ABI_verified=False,
        original_shell_DLL_runtime_material_gates_must_remain=True,
        new_CPU_protocol_does_not_replace_original_native_raw_gates=True,
        unrepresented_native_protocol_fields_require_fresh_binding=['closed_shell_environment',
            'debug_system_directory','stdlib_shell_source_snapshot','gpu_target_snapshot','target_gpu'],
        external_material_context_and_raw_custody_require_fresh_capture=True,
        preserved_fresh_gate_source_anchors=fresh_gates)


def compile_protocol(blueprint,*,payloads,bindings):
    metadata._closed(blueprint,BLUEPRINT_KEYS,'current native blueprint')
    metadata._same(blueprint['schema'],BLUEPRINT_SCHEMA,'blueprint schema')
    metadata._same(blueprint['artifact_namespace'],ARTIFACT_NAMESPACE,'current CPU artifact namespace')
    metadata._same(blueprint['reserved_native_namespace'],RESERVED_NATIVE_NAMESPACE,'reserved native namespace')
    metadata._same(blueprint['control_class'],CONTROL_CLASS,'current control class')
    metadata._closed(blueprint['historical_bindings'],HISTORY_PATHS,'historical-only bindings')
    for key,path in HISTORY_PATHS.items():
        value=metadata._binding(blueprint['historical_bindings'][key]);metadata._same(value['path'],path,'historical path')
    metadata._runtime(blueprint['runtime_snapshot'])
    rows,trees=_source_bundle(blueprint,payloads,bindings)
    control=metadata._binding(blueprint['control_source_binding'],source=True)
    metadata._same(control['path'],CONTROL_SOURCE,'current test source path')
    _require(CONTROL_SOURCE in rows,'Current control source frozen')
    metadata._same(control,rows[CONTROL_SOURCE],'current test source raw join')
    catalog=_catalog(trees[CONTROL_SOURCE],control)
    boot=trees[CANONICAL_PATHS['bootstrap']];outer=trees[CANONICAL_PATHS['driver']]
    for role in ('bootstrap','parent','worker','driver'):
        metadata._same(_constant(trees[CANONICAL_PATHS[role]],'NATIVE_ACTIVATION_ENABLED'),False,'staged actor activation')
    env={};derived={}
    for key in ('SCHEMA','NAMESPACE','CAPS','DIAGNOSTIC_CAPS','OUTER_WATCHDOG','MODEL_INIT',
            'DEBUG_LAUNCH_POLICY','EXPORT_OBSERVATION_POLICY','PHASE_NAMES','PHASE_STAGES',
            'PHASE_EVENT_CAP','PHASE_LINE_CAP_BYTES','CONTEXT_SCHEMA','READY_SCHEMA','STOP_SCHEMA'):
        env[key]=_constant(boot,key,env);derived[key]=env[key]
    for key,expected in (('CAPS',metadata.CAPS),('DIAGNOSTIC_CAPS',metadata.DIAGNOSTIC_CAPS),
            ('OUTER_WATCHDOG',metadata.OUTER_WATCHDOG),('MODEL_INIT',metadata.MODEL_INIT)):
        metadata._same(derived[key],expected,'original source-derived '+key)
    _require(len(derived['PHASE_NAMES'])==22 and derived['PHASE_EVENT_CAP']==44
        and derived['PHASE_LINE_CAP_BYTES']==2048,'Original source-derived phase limits')
    phase_node=next(n for n in boot.body if isinstance(n,ast.FunctionDef) and n.name=='phase_contract')
    _require(len(phase_node.body)==1 and isinstance(phase_node.body[0],ast.Return),'Pure source-bound phase definition')
    phase=_literal(phase_node.body[0].value,env)
    metadata._same(phase['names'],sorted(derived['PHASE_NAMES']),'phase name join')
    metadata._same(phase['stages'],list(derived['PHASE_STAGES']),'phase stage join')
    phase_plan=trees['assets/development_sampling_model_init_phase_plan_v1.py']
    metadata._same(sorted(_constant(phase_plan,'PHASE_NAMES')),phase['names'],'phase-plan current names')
    stage_tree=trees['assets/development_sampling_guard_timing_v1.py']
    stages=_constant(stage_tree,'STAGE_IDS')
    _require(type(stages) is tuple and len(stages)==len(set(stages))==19,'Nineteen source-derived stage IDs')
    names,dynamic,unresolved=_inventory(trees,boot,outer)
    source_map={r['binding']['path']:r for r in blueprint['frozen_probe_sources']}
    return dict(schema=SCHEMA,generation='CURRENT_SOURCE_NATIVE_ADMISSION_DEFINITION',
        blueprint=copy.deepcopy(blueprint),current_canonical_bindings={r:copy.deepcopy(rows[p]) for r,p in CANONICAL_PATHS.items()},
        sources=[copy.deepcopy(source_map[p]) for p in names],source_count=len(names),source_count_cap=128,
        source_input_byte_cap=16<<20,static_import_inventory=dict(kind='STATIC_IMPORT_INVENTORY_NOT_COMPLETE_LIVE_CALL_GRAPH',
            sorted_paths=names,source_count=len(names),dynamic_import_sites=dynamic,unresolved_imports=unresolved,
            complete_live_call_graph=False,filesystem_probed=False,actors_imported=False),
        runtime_profile=copy.deepcopy(blueprint['runtime_snapshot']['profile']),runtime_snapshot=copy.deepcopy(blueprint['runtime_snapshot']),
        caps=derived['CAPS'],diagnostic_caps=derived['DIAGNOSTIC_CAPS'],outer_watchdog=derived['OUTER_WATCHDOG'],
        model_init=derived['MODEL_INIT'],debug_launch_policy=derived['DEBUG_LAUNCH_POLICY'],
        export_observation_policy=derived['EXPORT_OBSERVATION_POLICY'],phase_contract=phase,stage_ids=list(stages),
        context_schemas={k:derived[v] for k,v in (('context','CONTEXT_SCHEMA'),('ready','READY_SCHEMA'),('stop','STOP_SCHEMA'))},
        control_contract=catalog,integration_delta=_integration_delta(trees,rows,derived['SCHEMA']),
        admission_state=dict(prepared=True,current_contract_valid=True,metadata_only=True,
            current_fifty_controls_verified=False,actor_integration_ready=True,actor_loader_compatible=False,
            current_native_activation=False,native_execution_authorized=False,native_protocol_issued=False,
            native_authority_issued=False,capability_issued=False,can_launch=False,
            execution_scope='MODEL_INIT_ZERO_FORWARD',real_native_completion_verified=False,
            framework_DLL_ABI_verified=False,default_execution_changed=False,scientific_completion=False,
            quality='NOT_EVALUATED',full_gradient_scientific_completions='0/2',training_admission='NO_GO'),
        historical_evidence_is_current_controls=False)


def canonical_contract_sha256(protocol):
    raw=json.dumps(protocol,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')
    return hashlib.sha256(raw).hexdigest()


def validate_protocol(protocol,*,payloads,bindings):
    metadata._closed(protocol,PROTOCOL_KEYS,'current native contract')
    expected=compile_protocol(protocol['blueprint'],payloads=payloads,bindings=bindings)
    metadata._same(protocol,expected,'source-derived current contract')
    return dict(status='VALID_PREPARED_CURRENT_SOURCE_CONTRACT',prepared=True,current_contract_valid=True,
        metadata_only=True,actor_integration_ready=True,
        actor_loader_compatible=False,current_native_activation=False,can_launch=False,native_authority_issued=False,
        capability_issued=False,source_count=protocol['source_count'],current_fresh_cases=50,retained_cases_counted=0,
        real_native_completion_verified=False)


def _raw(raw,binding,limit):
    metadata._binding(binding)
    _require(type(raw) is bytes and 0<len(raw)<=limit and len(raw)==binding['bytes']
        and hashlib.sha256(raw).hexdigest()==binding['sha256'],'Bounded exact current raw bytes/SHA')



def _json_review(raw):
    def pairs(items):
        value={}
        for key,item in items:
            _require(key not in value,'Unique source review JSON keys');value[key]=item
        return value
    def constant(value):raise CurrentNativeProtocolError('Nonfinite source review JSON')
    try:return json.loads(raw.decode('utf8'),object_pairs_hook=pairs,parse_constant=constant)
    except (UnicodeError,json.JSONDecodeError) as error:
        raise CurrentNativeProtocolError('Strict source review UTF8 JSON') from error


def verify_saved_controls(protocol,receipt,marker,rawstderr,*,raw_stdout,protocol_binding,
        log_binding,stdout_binding,marker_binding,source_review,source_review_binding,payloads,bindings):
    validate_protocol(protocol,payloads=payloads,bindings=bindings)
    metadata._binding(protocol_binding)
    metadata._same(protocol_binding['path'],ARTIFACT_NAMESPACE+'/protocol_v1.json','current proof protocol namespace')
    for binding,name in ((log_binding,'controls_stderr_v1.txt'),(stdout_binding,'controls_stdout_v1.txt'),
            (marker_binding,'controls_consumed_v1.json'),(source_review_binding,'source_peer_review_v1.json')):
        metadata._binding(binding);metadata._same(binding['path'],ARTIFACT_NAMESPACE+'/'+name,'current raw namespace')
    for raw,binding in ((marker,marker_binding),(rawstderr,log_binding),(raw_stdout,stdout_binding)):
        _raw(raw,binding,MAX_RAW_BYTES)
    _raw(source_review,source_review_binding,MAX_REVIEW_BYTES)
    mark=metadata._json(marker)
    metadata._same(mark,dict(attempt=1,automatic_retries=0,protocol_binding=protocol_binding),'one typed control attempt')
    peer=_json_review(source_review)
    _require(type(peer) is dict and peer.get('status')=='PASS' and type(peer.get('blocking_findings')) is list
        and peer['blocking_findings']==[] and 'protocol_binding' in peer and 'frozen_probe_sources' in peer,
        'Completed source review')
    metadata._same(peer['protocol_binding'],protocol_binding,'current source review protocol')
    metadata._same(peer['frozen_probe_sources'],protocol['blueprint']['frozen_probe_sources'],'current source review raw snapshots')
    for flag in ('native_authority','can_launch','capability_issued','native_activation_enabled'):
        if flag in peer:metadata._same(peer[flag],False,'source review cannot issue native authority')
    metadata._closed(receipt,RECEIPT_KEYS,'current fifty-case receipt')
    values=dict(schema=RECEIPT_SCHEMA,status='PASS',tests=50,fresh_tests=50,retained_tests=0,
        failures=0,errors=0,skipped=0,control_attempts=1,protocol_binding=protocol_binding,
        contract_sha256=canonical_contract_sha256(protocol),sources=protocol['sources'],
        log_binding=log_binding,stdout_binding=stdout_binding,marker_binding=marker_binding,
        source_review_binding=source_review_binding,observations=OBSERVATIONS)
    metadata._same(receipt,values,'current complete control receipt')
    stdout=metadata._json(raw_stdout)
    metadata._same(stdout,dict(status='PASS',tests=50,failures=0,errors=0,skipped=0,native_jobs=0,
        model_calls=0,optimizer_updates=0,arrays_decoded=False,control_attempts=1),'closed typed raw stdout')
    try:lines=rawstderr.decode('utf8').splitlines()
    except UnicodeError as error:raise CurrentNativeProtocolError('Strict current stderr UTF8') from error
    _require(not any('FAIL' in line or 'ERROR' in line for line in lines),'No failed or errored raw case')
    headers=[line.rsplit(' ... ',1) for line in lines if line.lstrip().startswith('test_')]
    cases=protocol['control_contract']['cases']
    _require(len(headers)==50 and all(len(row)==2 and row[1]=='ok' for row in headers)
        and len({row[0] for row in headers})==50 and {row[0] for row in headers}==set(cases),
        'Every current source-declared case has one raw ok header')
    summaries=[line for line in lines if line.lstrip().startswith('Ran ')]
    terminal=[line for line in lines if line.strip()]
    _require(len(summaries)==1 and re.fullmatch(r'Ran 50 tests in [0-9]+(?:\.[0-9]+)?s',summaries[0]) is not None
        and sum(line.strip()=='OK' for line in lines)==1 and terminal and terminal[-1]=='OK',
        'Exactly one current fifty-case unittest terminal')
    return dict(status='CURRENT_PROTOCOL_AND_FRESH50_CPU_PROOF_VALID',prepared=True,
        current_contract_valid=True,current_fifty_controls_verified=True,metadata_only=True,
        actor_integration_ready=True,ready_for_targeted_actor_adapter_review=True,
        actor_loader_compatible=False,current_native_activation=False,can_launch=False,
        native_authority_issued=False,capability_issued=False,current_fresh_cases=50,retained_cases_counted=0,
        current_contract_sha256=canonical_contract_sha256(protocol),protocol_binding=copy.deepcopy(protocol_binding),
        source_review_binding=copy.deepcopy(source_review_binding),old_controls_counted_as_current=False,
        real_native_completion_verified=False,complete_live_call_graph_verified=False,
        framework_stdlib_DLL_ABI_verified=False,scientific_completion=False,training_admission='NO_GO')


def describe():
    return dict(schema=SCHEMA,status='DESCRIBE_ONLY_NO_IO',prepared_definition_supported=True,
        native_authority_issued=False,capability_issued=False,can_launch=False,actor_loader_compatible=False,
        actors_imported=False,native_clock_constructed=False,native_jobs_created=0,process_launches=0,
        model_calls=0,gpu_queries=0,checkpoint_payload_read=False,sealed_outputs_read=False,
        scientific_completion=False,full_gradient_scientific_completions='0/2',training_admission='NO_GO')
