"""Source-bound current-generation native admission definition, without authority.

Only explicit bytes/metadata are parsed. Fifty-four current-source CPU controls
certify saved CPU admission facts. Source-bound producer implementation and
reader wiring remain separate from live physical inputs; no capability is created.
"""
import ast
import copy
import hashlib
import json
import re
from assets import development_sampling_native_admission_plan_v1 as metadata

SCHEMA = 'e237_current_native_protocol_v9'
BLUEPRINT_SCHEMA = 'e237_current_native_blueprint_v9'
RECEIPT_SCHEMA = 'e237_current_native_control_receipt_v9'
ARTIFACT_NAMESPACE = 'logs/e237_native_entry_wiring_cpu_r2_20261012'
RESERVED_NATIVE_NAMESPACE = 'logs/e237_native_entry_candidate_20261012'
CONTROL_SOURCE = 'tests/regression/development_sampling_native_executor_integration_v4_checks.py'
CONTROL_CLASS = 'CurrentNativeProtocolChecks'
EXPECTED_CURRENT_TESTS = 54
PRODUCER_SOURCE = 'assets/development_sampling_native_protocol_producer_v5.py'
GATE_SOURCE = 'assets/development_sampling_native_activation_gate_v2.py'
GUARD_SOURCES = ('assets/development_sampling_preconstruction_forward_guard_v1.py',
    'assets/development_sampling_platform_shell_probe_guard_v1.py')
EXECUTOR_COMPONENT_PATHS = {
    'baseline':'assets/development_sampling_native_execution_bridge_v1.py',
    'owned_job':'assets/development_sampling_owned_job_construction_v1.py',
    'custody':'assets/development_sampling_native_custody_v4.py',
    'STOP':'assets/development_sampling_owned_stop_v5.py',
    'debug_pump':'assets/development_sampling_model_init_debug_pump_v3.py',
    'process_observer':'assets/development_sampling_process_observer_v2.py'}
FROZEN_COMPONENT_BINDINGS = {
    'baseline':dict(path=EXECUTOR_COMPONENT_PATHS['baseline'],bytes=12810,
        sha256='d1c7e79a12875678e3118b0edcfdcf990c6976a8cf3d7564af3327d45dfd01e0'),
    'owned_job':dict(path=EXECUTOR_COMPONENT_PATHS['owned_job'],bytes=9042,
        sha256='63a687098da06a60b6bef1c88ffb21daf8df8bf021a647d2f4f44f00ea673810')}
CANONICAL_PATHS = {
    'bootstrap':'assets/development_sampling_native_model_init_bootstrap_v19.py',
    'parent':'assets/development_sampling_native_model_init_parent_v19.py',
    'worker':'assets/development_sampling_native_model_init_worker_v19.py',
    'admission':'assets/development_sampling_model_init_admission_v19.py',
    'monitor':'assets/development_sampling_actual_model_monitor_v19.py',
    'target':'assets/development_sampling_native_gpu_target_v19.py',
    'backend':'assets/development_sampling_source_bound_model_init_backend_v20.py',
    'driver':'assets/probe_development_sampling_native_model_init_v19.py',
    'loader':'assets/development_sampling_inference_source_loader_v21.py'}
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
    'e224_r2_final':'logs/e224_native_admission_contract_cpu_r2_20261012/final_receipt_v1.json',
    'e224_v1_failed_control':'logs/e224_native_admission_contract_cpu_20261012/control_receipt_v1.json',
    'e221_v1_failed_actual':'logs/e221_full_guard_wiring_20261012/actual_outcome_v1.json',
    'e225_v1_failed_control':'logs/e225_native_reader_adapters_cpu_20261012/control_receipt_v1.json',
    'e225_r2_final':'logs/e225_native_reader_adapters_cpu_r2_20261012/final_receipt_v1.json'
    ,'e226_final':'logs/e226_native_protocol_producer_cpu_20261012/final_receipt_v1.json'
    ,'e227_final':'logs/e227_native_execution_bridge_cpu_20261012/final_receipt_v1.json'
    ,'e228_failed_final':'logs/e228_native_executor_integration_cpu_20261012/final_receipt_v1.json'
    ,'e228_repair_final':'logs/e228_native_executor_fixture_repair_cpu_20261012/final_receipt_v1.json'
}
FROZEN_RECENT_HISTORY_BINDINGS = {
    'e228_failed_final':dict(path=HISTORY_PATHS['e228_failed_final'],bytes=31708,
        sha256='bc8d142de3ca772ce3736ede9b0cac9f87203a5d0a9b04ad80f08b3b18099130'),
    'e228_repair_final':dict(path=HISTORY_PATHS['e228_repair_final'],bytes=26670,
        sha256='0de9398095a08e1adfa41731c36138e611e2bcbfc4f84c554f663a0419b7ba0a')}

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
        try:
            tree=ast.parse(raw,filename=name)
            compile(tree,name,'exec',dont_inherit=True)
        except SyntaxError as error:raise CurrentNativeProtocolError('Bounded source AST syntax') from error
        _require(sum(1 for _ in ast.walk(tree))<=100000,'Bounded source AST nodes')
        trees[name]=tree
    _require(all(name in trees for name in CANONICAL_PATHS.values()),'Current nine canonical sources')
    _require(all(name in trees for name in EXECUTOR_COMPONENT_PATHS.values()),
        'Current bound executor component sources')
    for role,bound in FROZEN_COMPONENT_BINDINGS.items():
        metadata._same(rows[EXECUTOR_COMPONENT_PATHS[role]],bound,'Frozen executor component '+role)
    return rows,trees


def _catalog(tree,binding):
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and any(
        isinstance(b,ast.Attribute) and isinstance(b.value,ast.Name) and b.value.id=='unittest'
        and b.attr=='TestCase' for b in n.bases)]
    _require(len(classes)==1 and classes[0].name==CONTROL_CLASS,'One current declared CPU control class')
    methods=[n.name for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_')]
    _require(len(methods)==len(set(methods))==EXPECTED_CURRENT_TESTS and all(re.fullmatch(r'test_[A-Za-z_0-9]+',n) for n in methods),
        'Exactly source-declared unique current adapter methods')
    module=binding['path'][:-3].replace('/','.')
    return dict(source_binding=copy.deepcopy(binding),module=module,class_name=CONTROL_CLASS,
        cases=sorted(n+' ('+module+'.'+CONTROL_CLASS+')' for n in methods),
        tests=EXPECTED_CURRENT_TESTS,fresh_tests=EXPECTED_CURRENT_TESTS,retained_tests=0,control_attempts_allowed=1,
        method_names_are_execution_proof=False)


def _inventory(trees,boot,outer):
    env={k:_constant(boot,k) for k in ('SOURCE','PARENT','WORKER','GATE_SOURCE')}
    names=set(CANONICAL_PATHS.values())|set(_constant(boot,'MINIMUM_SOURCES',env))|set(_constant(outer,'NEW',{k:_constant(outer,k) for k in ('SOURCE','GATE_SOURCE')}))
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


def _activation_token_wiring(trees,rows):
    """Current raw-bound entry calls, without issuing a runtime token."""
    _require(GATE_SOURCE in trees and GATE_SOURCE in rows,'Current activation gate source is held')
    metadata._same(_constant(trees[GATE_SOURCE],'SOURCE'),GATE_SOURCE,'Canonical held gate source')
    entries=[]
    specs=(('bootstrap',('load','register_current_worker')),('parent',('bootstrap','run')),
        ('worker',('bootstrap','run')),('driver',('run','archive')))
    for role,names in specs:
        path=CANONICAL_PATHS[role];tree=trees[path]
        helpers=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_require_candidate_activation']
        _require(len(helpers)==1,'One actual bound-token entry helper');helper=helpers[0]
        delegated=[n for n in ast.walk(helper) if isinstance(n,ast.Call)
            and isinstance(n.func,ast.Attribute) and n.func.attr=='require_entry']
        _require(len(delegated)==1,'One exact private-registry gate delegation');call=delegated[0]
        _require(len(call.args)==1 and isinstance(call.args[0],ast.Name)
            and call.args[0].id=='activation_token','Same entry token forwarded to gate')
        keywords={n.arg:n.value for n in call.keywords}
        _require(set(keywords)=={'role','operation','actor_source','consume','root'},'Closed actual entry gate forwarding')
        for key,name in (('operation','operation'),('actor_source','SOURCE'),('consume','consume'),('root','ROOT')):
            _require(isinstance(keywords[key],ast.Name) and keywords[key].id==name,'Unchanged gate input '+key)
        declared=keywords['role'];expected='outer' if role=='driver' else role
        if role=='bootstrap':
            _require(isinstance(declared,ast.Name),'Bootstrap forwards the exact registered parent or worker role')
            _require(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                and n.func.attr=='role_of' for n in ast.walk(helper)),'Bootstrap role is obtained from private gate registry')
        else:_require(isinstance(declared,ast.Constant) and declared.value==expected,'Exact literal runtime actor role')
        _require(any(isinstance(n,ast.Constant) and n.value==GATE_SOURCE[:-3].replace('/','.')
            for n in ast.walk(tree)),'Canonical gate module name remains bound')
        metadata._same(_constant(tree,'SOURCE'),path,'Actual actor SOURCE joins canonical role')
        _require(not any(isinstance(n,ast.Name) and n.id=='NATIVE_ACTIVATION_ENABLED'
            for n in ast.walk(helper)),'Legacy boolean cannot authorize the actual entry helper')
        for name in names:
            functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name]
            _require(len(functions)==1,'One actual token-guarded actor entry');fn=functions[0]
            body=[n for n in fn.body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant)
                and isinstance(n.value.value,str))]
            _require(body and isinstance(body[0],(ast.Expr,ast.Assign)),'Token gate is first actual actor entry operation')
            selected=body[0].value
            _require(isinstance(selected,ast.Call) and isinstance(selected.func,ast.Name)
                and selected.func.id==helper.name and len(selected.args)==1 and isinstance(selected.args[0],ast.Name)
                and selected.args[0].id=='activation_token','Actual entry forwards same activation token before IO/native operations')
            forwarded={n.arg:n.value for n in selected.keywords};operation='register' if name=='register_current_worker' else name
            _require(set(forwarded)=={'operation','consume'},'Closed first entry token forwarding')
            for key,value in (('operation',operation),('consume',name=='run')):
                _require(isinstance(forwarded[key],ast.Constant) and type(forwarded[key].value) is type(value)
                    and forwarded[key].value==value,'Exact first entry operation and once-consumption policy')
            entries.append(dict(path=path,function=name,line=selected.lineno,helper=helper.name,
                gate_call_line=call.lineno,role=expected if role!='bootstrap' else 'REGISTERED_PARENT_OR_WORKER',
                operation=operation,consume_at_entry=name=='run',source_binding=copy.deepcopy(rows[path]),
                gate_source_binding=copy.deepcopy(rows[GATE_SOURCE]),legacy_bool_is_authority=False,
                default_entry_rejects_before_IO=True,actual_runtime_issuance_observed=False))
    return entries


def _guarded_core_wiring(trees,rows):
    """Bind imported classes to this current graph and both retained guards."""
    _require(all(path in trees and path in rows for path in GUARD_SOURCES),'Both current guard sources held')
    extra=(GATE_SOURCE,PRODUCER_SOURCE,'assets/development_sampling_current_native_protocol_v9.py',
        'assets/development_sampling_native_reader_adapter_v7.py',*GUARD_SOURCES)
    families={re.sub(r'_v[0-9]+$','',path[7:-3]):path for path in (*CANONICAL_PATHS.values(),*extra)}
    imports={};edges=[]
    for role,path in CANONICAL_PATHS.items():
        selected=set()
        for node in ast.walk(trees[path]):
            if isinstance(node,ast.ImportFrom) and node.level==0 and node.module=='assets':
                for alias in node.names:
                    family=re.sub(r'_v[0-9]+$','',alias.name)
                    if family in families:
                        expected=families[family];actual='assets/'+alias.name+'.py'
                        _require(actual==expected,'No mixed generation class or guard imports at '+path)
                        selected.add(actual)
                        edges.append(dict(caller=path,line=node.lineno,imported=actual,
                            caller_source_binding=copy.deepcopy(rows[path]),imported_source_binding=copy.deepcopy(rows[actual])))
        imports[role]=selected
    requirements={'worker':('parent','admission','monitor','backend'),'admission':('bootstrap','target'),
        'monitor':('admission',),'target':('admission','monitor'),'backend':('admission','monitor','target','loader'),
        'loader':('admission',)}
    for role,targets in requirements.items():
        _require({CANONICAL_PATHS[target] for target in targets}<=imports[role],
            'Every current type-registry graph import remains present at '+role)
    _require(set(GUARD_SOURCES)<=imports['backend'] and GUARD_SOURCES[0] in imports['loader'],
        'Backend and loader call retained canonical guards')
    names={n.name for n in trees[CANONICAL_PATHS['backend']].body if isinstance(n,ast.FunctionDef)}
    _require({'_require_forward_guard','_guarded_action','_finish_forward_guard',
        '_import_torch_with_platform_guard','build_model_init_backend'}<=names,
        'Guarded construction and finally-cleanup algorithms are current source')
    return dict(canonical_import_edges_checked=True,import_edges=edges,
        guard_source_bindings=[copy.deepcopy(rows[path]) for path in GUARD_SOURCES],
        actual_project_model_or_Torch_executed=False,live_registry_issuance_observed=False,complete_live_call_graph_verified=False)


def _executor_component_wiring(trees,rows):
    """Bound lexical calls only; no live owner, registry or issuance is inferred."""
    def function(path,name):
        found=[n for n in trees[path].body if isinstance(n,ast.FunctionDef) and n.name==name]
        _require(len(found)==1,'One executor wiring function '+name)
        return found[0]
    def edge(caller,name,component,callee,*,budget=False,recovery=False):
        path=CANONICAL_PATHS.get(caller,EXECUTOR_COMPONENT_PATHS.get(caller))
        target=EXECUTOR_COMPONENT_PATHS[component]
        tree=trees[path];fn=function(path,name)
        aliases={a.asname or a.name for node in ast.walk(tree)
            if isinstance(node,ast.ImportFrom) and node.level==0 and node.module=='assets'
            for a in node.names if a.name==target[7:-3]}
        calls=[node for node in ast.walk(fn) if isinstance(node,ast.Call)
            and isinstance(node.func,ast.Attribute) and node.func.attr==callee
            and isinstance(node.func.value,ast.Name) and node.func.value.id in aliases]
        _require(len(calls)==1,'One bound executor component call '+caller+'.'+name+' -> '+callee)
        call=calls[0];forward=None
        if budget:
            checks=[k.value for k in call.keywords if k.arg=='check']
            _require(len(checks)==1 and isinstance(checks[0],ast.Name),
                'Explicit original named budget guard to '+callee)
            forward=checks[0].id
            if caller=='custody':_require(forward=='check','Same original custody caller budget guard')
        if recovery:
            _require(len(call.args)==1 and (isinstance(call.args[0],ast.Name)
                or isinstance(call.args[0],ast.Subscript) and isinstance(call.args[0].value,ast.Name)
                and call.args[0].value.id=='state' and isinstance(call.args[0].slice,ast.Constant)
                and call.args[0].slice.value=='first_error'),
                'Original exception object variable forwarded to cleanup-only recovery')
            forward=ast.unparse(call.args[0])
        return dict(caller_path=path,caller_function=name,call_line=call.lineno,
            caller_source_binding=copy.deepcopy(rows[path]),component_path=target,callee=callee,
            component_source_binding=copy.deepcopy(rows[target]),forwarded_budget_or_error_variable=forward,
            lexical_wiring_checked=True,native_operation_observed=False,live_authority_issued=False)
    edges=[edge('driver','check_history','baseline','capture_cpu_baseline',budget=True),
        edge('custody','create_native_job','owned_job','create_owned_job',budget=True),
        edge('custody','recover_failed_native_job','owned_job','recover_failed_job',recovery=True),
        edge('parent','run','custody','create_native_job',budget=True),
        edge('parent','run','custody','recover_failed_native_job',recovery=True),
        edge('driver','run','owned_job','create_owned_job',budget=True),
        edge('driver','run','owned_job','recover_failed_job',recovery=True),
        edge('parent','run','STOP','issue_if_requested'),
        edge('driver','_poll_outer_owned_stop','STOP','write_owner_stop_intent',budget=True),
        edge('driver','_poll_outer_owned_stop','STOP','consume_stop_file')]
    outer_path=CANONICAL_PATHS['driver'];history=function(outer_path,'check_history')
    rechecks=[n for n in ast.walk(history) if isinstance(n,ast.Call)
        and isinstance(n.func,ast.Name) and n.func.id=='recheck_snapshots']
    _require(len(rechecks)==1 and len(rechecks[0].args)==1
        and isinstance(rechecks[0].args[0],ast.Name),'One original current-scope physical raw recheck')
    loops=[n for n in ast.walk(history) if isinstance(n,ast.For)
        and isinstance(n.target,ast.Name) and isinstance(n.iter,ast.Subscript)
        and isinstance(n.iter.slice,ast.Constant) and n.iter.slice.value=='protected_snapshots'
        and isinstance(n.iter.value,ast.Subscript) and isinstance(n.iter.value.slice,ast.Constant)
        and n.iter.value.slice.value=='baseline' and isinstance(n.iter.value.value,ast.Name)
        and n.iter.value.value.id=='original']
    _require(len(loops)==1,'Every original baseline row is contained in current scope')
    contained=[n for n in ast.walk(loops[0]) if isinstance(n,ast.Call)
        and isinstance(n.func,ast.Attribute) and n.func.attr=='same'
        and len(n.args)>=2 and isinstance(n.args[1],ast.Name)
        and n.args[1].id==loops[0].target.id]
    _require(len(contained)==1,'Typed original-row containment, before a single encompassing raw recheck')
    _require(loops[0].lineno<rechecks[0].lineno,'Original row containment precedes current raw recheck')
    outer_run=function(outer_path,'run')
    polls=[n for n in ast.walk(outer_run) if isinstance(n,ast.Call)
        and isinstance(n.func,ast.Name) and n.func.id=='_poll_outer_owned_stop']
    _require(len(polls)==1,'Actual outer runtime guard calls its owner STOP poll helper')
    history_evidence=dict(path=outer_path,function='check_history',
        source_binding=copy.deepcopy(rows[outer_path]),old_row_loop_line=loops[0].lineno,
        typed_containment_call_line=contained[0].lineno,current_raw_recheck_line=rechecks[0].lineno,
        current_raw_recheck_argument=rechecks[0].args[0].id,
        original_827_rows_contained_in_current_scope=True,current_scope_hashed_once=True,
        native_execution_observed=False)
    poll_evidence=dict(path=outer_path,function='run',source_binding=copy.deepcopy(rows[outer_path]),
        poll_helper='_poll_outer_owned_stop',call_line=polls[0].lineno,
        helper_consumption_is_metadata_only=True,STOP_wait_budget_added=False,native_operation_observed=False)
    guarded=_activation_token_wiring(trees,rows)
    return dict(component_edges=edges,guarded_actor_entries=guarded,
        current_baseline_scope_source_evidence=history_evidence,outer_STOP_poll_source_evidence=poll_evidence,
        binding_kind='ACTUAL_SOURCE_LEXICAL_WIRING_NOT_NATIVE_COMPLETION',
        original_baseline_generation='E226_CPU_ORIGINAL_827',
        current_baseline_generation='E237_ARCHIVE_DERIVED_PROTECTED_BASELINE',
        separate_current_baseline_raw_CPU_join_required=True,
        cleanup_only_recovery_is_not_a_NativeJob_token=True,
        default_entry_rejects_before_IO=True,components_source_wired=True,
        live_registry_verified=False,native_execution_authorized=False,
        actual_JOB_created=False,actual_STOP_issued=False,physical_resource_release_certified=False)


def _integration_delta(trees,rows,actor_schema):
    # Only lexical source wiring is certified here. No actor is imported or run.
    role_specs=(('bootstrap','load','bootstrap_load'),('driver','check_sources','outer_sources'),
        ('driver','run','outer_run'),('bootstrap','register_current_worker','worker_registration'))
    def function(tree,name):
        found=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name]
        _require(len(found)==1,'One actual reader function '+name)
        return found[0]
    def keyword(call,key):
        found=[n.value for n in call.keywords if n.arg==key]
        _require(len(found)==1,'Explicit reader forwarding '+key)
        return found[0]
    def named_calls(node,name):
        return [n for n in ast.walk(node) if isinstance(n,ast.Call)
            and isinstance(n.func,ast.Name) and n.func.id==name]
    wrappers=[]
    for role,allowed in (('bootstrap',{'bootstrap_load','worker_registration'}),
            ('driver',{'outer_sources','outer_run'})):
        path=CANONICAL_PATHS[role];tree=trees[path]
        pure=function(tree,'_verify_current_reader_metadata');reader=function(tree,'_read_current_reader_metadata')
        expected={'reader_role','payloads','bindings'}
        _require({n.arg for n in pure.args.kwonlyargs}==expected,'Exact pure reader seam keyword inputs')
        _require('reader_role' in {n.arg for n in reader.args.kwonlyargs},'Reader role is explicit')
        aliases={a.asname or a.name for n in ast.walk(pure) if isinstance(n,ast.ImportFrom)
            and n.level==0 and n.module=='assets' for a in n.names
            if a.name=='development_sampling_native_reader_adapter_v7'}
        delegated=[n for n in ast.walk(pure) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
            and isinstance(n.func.value,ast.Name) and n.func.value.id in aliases
            and n.func.attr=='validate_reader_metadata']
        _require(len(delegated)==1,'One actual shared adapter delegation')
        for key in expected:
            value=keyword(delegated[0],key)
            _require(isinstance(value,ast.Name) and value.id==key,'Unchanged explicit adapter forwarding')
        forwarded=named_calls(reader,'_verify_current_reader_metadata')
        _require(len(forwarded)==1,'One physical reader to pure verifier delegation')
        for key in expected:
            value=keyword(forwarded[0],key)
            _require(isinstance(value,ast.Name) and value.id==key,'Physical capture forwards same closed inputs')
        whitelists=[]
        for node in ast.walk(pure):
            if (isinstance(node,ast.Compare) and isinstance(node.left,ast.Name)
                    and node.left.id=='reader_role' and len(node.ops)==len(node.comparators)==1
                    and isinstance(node.ops[0],(ast.In,ast.NotIn))
                    and isinstance(node.comparators[0],(ast.Tuple,ast.List,ast.Set))):
                try:value=_literal(node.comparators[0],{})
                except CurrentNativeProtocolError:continue
                if set(value)==allowed:whitelists.append(node.lineno)
        _require(whitelists,'Exact actor-specific reader role whitelist')
        wrappers.append(dict(path=path,pure_function=pure.name,physical_function=reader.name,
            pure_line=pure.lineno,physical_line=reader.lineno,shared_call_line=delegated[0].lineno,
            forwarding_line=forwarded[0].lineno,allowed_reader_roles=sorted(allowed),
            source_binding=copy.deepcopy(rows[path]),same_input_forwarding_source_checked=True))
    sites=[]
    for role,name,expected_role in role_specs:
        path=CANONICAL_PATHS[role];node=function(trees[path],name)
        calls=named_calls(node,'_read_current_reader_metadata')
        _require(len(calls)==1,'One original reader admission call at '+name)
        selected=keyword(calls[0],'reader_role')
        _require(isinstance(selected,ast.Constant) and type(selected.value) is str
            and selected.value==expected_role,'Exact source literal reader role')
        resources=[n.lineno for n in ast.walk(node) if isinstance(n,ast.Call)
            and ((isinstance(n.func,ast.Name) and n.func.id in ('NativeQPC','NativeJob','Popen','_outer_resource_scope',
                    'create_owned_job','create_native_job','issue_owned_stop'))
                or isinstance(n.func,ast.Attribute) and n.func.attr in
                    ('NativeQPC','NativeJob','Popen','create_owned_job','create_native_job','issue_owned_stop'))]
        _require(not resources or calls[0].lineno<min(resources),'Shared metadata precedes lexical native resource calls')
        if expected_role=='bootstrap_load':
            installs=named_calls(node,'install_sources')
            _require(len(installs)==1 and installs[0].lineno<calls[0].lineno,
                'Raw project finder installed before shared adapter import')
        sites.append(dict(path=path,function=name,reader_role=expected_role,line=node.lineno,
            end_line=node.end_lineno,admission_call_line=calls[0].lineno,
            first_lexical_resource_call_line=min(resources) if resources else None,
            source_binding=copy.deepcopy(rows[path]),reader_source_wiring_checked=True,
            actual_native_execution_observed=False))
    fresh_gates=[]
    specs=((CANONICAL_PATHS['bootstrap'],'load','CLOSED_SHELL_ENVIRONMENT'),
        (CANONICAL_PATHS['driver'],'check_sources','ORIGINAL_STDLIB_SHELL_RAW_BINDING'),
        (CANONICAL_PATHS['parent'],'run','FRESH_RUNTIME_AND_DEBUG_CONFIGURATION'),
        (CANONICAL_PATHS['target'],'_verify_dll','FRESH_NVML_DLL_RAW_IDENTITY_AND_SHA'),
        (CANONICAL_PATHS['target'],'select_device','ACTUAL_NVML_DEVICE_QUERY_AND_SHUTDOWN'),
        (CANONICAL_PATHS['admission'],'open_model_init_entry','EXTERNAL_MATERIAL_CONTEXT_AND_RAW_CAPTURE'),
        (CANONICAL_PATHS['admission'],'recheck_model_material','FRESH_ORIGINAL_MATERIAL_RAW_RECHECK'),
        ('assets/development_sampling_model_init_debug_pump_v3.py','BorrowedModelInitDebugPump.__init__',
            'WIN_DLL_KERNEL32_NTDLL_PSAPI_RUNTIME_ABI'))
    for path,name,kind in specs:
        node=trees[path]
        for part in name.split('.'):
            node=next(n for n in node.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==part)
        fresh_gates.append(dict(path=path,function=name,kind=kind,line=node.lineno,end_line=node.end_lineno,
            source_binding=copy.deepcopy(rows[path]),fresh_native_observation_performed=False))
    # The declaration is accepted only with the bound source implementation.
    outer=trees[CANONICAL_PATHS['driver']]
    metadata._same(_constant(outer,'NATIVE_PROTOCOL_PRODUCER_READY'),True,
        'Current outer declares the implemented CPU producer')
    _require(PRODUCER_SOURCE in trees and PRODUCER_SOURCE in rows,'Bound current native producer source')
    producer_function=function(trees[PRODUCER_SOURCE],'stage_protocol')
    prepare=function(outer,'prepare')
    body=[n for n in prepare.body if not (isinstance(n,ast.Expr)
        and isinstance(n.value,ast.Constant) and type(n.value.value) is str)]
    _require(len(body)==2 and isinstance(body[0],ast.ImportFrom) and body[0].level==0
        and body[0].module=='assets' and len(body[0].names)==1
        and body[0].names[0].name==PRODUCER_SOURCE[7:-3],
        'Outer prepare imports only the bound CPU producer')
    alias=body[0].names[0].asname or body[0].names[0].name
    _require(isinstance(body[1],ast.Return) and isinstance(body[1].value,ast.Call)
        and isinstance(body[1].value.func,ast.Attribute)
        and isinstance(body[1].value.func.value,ast.Name)
        and body[1].value.func.value.id==alias and body[1].value.func.attr=='stage_protocol'
        and not body[1].value.args and not body[1].value.keywords,
        'Outer prepare returns exactly one original producer stage call')
    producer_evidence=dict(path=PRODUCER_SOURCE,function='stage_protocol',
        line=producer_function.lineno,end_line=producer_function.end_lineno,
        source_binding=copy.deepcopy(rows[PRODUCER_SOURCE]),
        caller_path=CANONICAL_PATHS['driver'],caller_function='prepare',
        caller_source_binding=copy.deepcopy(rows[CANONICAL_PATHS['driver']]),
        invocation_line=body[1].value.lineno,source_delegation_checked=True,
        producer_stage_executed=False,native_authority_issued=False)
    return dict(integration_sites=sites[:3],registration_recheck=sites[3],reader_wrapper_source_evidence=wrappers,
        executor_component_source_wiring=_executor_component_wiring(trees,rows),
        guarded_model_core_source_wiring=_guarded_core_wiring(trees,rows),
        native_protocol_producer_source_evidence=producer_evidence,
        current_actor_schema=actor_schema,source_wiring_checked=True,ordering_evidence='LEXICAL_AST_NOT_LIVE_EXECUTION',
        legacy_controls_are_historical_only=True,legacy_counts_are_not_current_reader_proof=True,
        registration_recheck_must_be_preserved=True,registration_recheck_source_wiring_checked=True,
        all_shared_admission_must_precede_any_NativeQPC_Job_Popen=True,
        actor_adapter_installation_required=False,registry_rebinding_permitted=False,
        native_protocol_producer_ready=True,live_native_loader_compatibility_verified=False,
        current_adapter_control_tests=EXPECTED_CURRENT_TESTS,required_native_acceptance_control_tests=50,
        current_adapter_controls_cover_complete_native_50=False,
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
        if key in FROZEN_RECENT_HISTORY_BINDINGS:
            metadata._same(value,FROZEN_RECENT_HISTORY_BINDINGS[key],'Exact saved E228 failure/repair final original')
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
    delta=_integration_delta(trees,rows,derived['SCHEMA'])
    return dict(schema=SCHEMA,generation='CURRENT_SOURCE_NATIVE_PRODUCER_DEFINITION',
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
        control_contract=catalog,integration_delta=delta,
        admission_state=dict(prepared=True,current_contract_valid=True,metadata_only=True,
            current_controls_verified=False,current_complete_CPU_controls_verified=False,actor_integration_ready=True,actor_loader_compatible=False,
            current_native_activation=False,native_execution_authorized=False,native_protocol_issued=False,
            native_authority_issued=False,capability_issued=False,can_launch=False,
            execution_scope='MODEL_INIT_ZERO_FORWARD',real_native_completion_verified=False,
            framework_DLL_ABI_verified=False,default_execution_changed=False,scientific_completion=False,
            quality='NOT_EVALUATED',full_gradient_scientific_completions='0/2',training_admission='NO_GO',
            reader_source_wiring_checked=delta['source_wiring_checked'],
            native_protocol_producer_ready=True,current_adapter_controls_cover_complete_native_50=False),
        historical_evidence_is_current_controls=False)


def canonical_contract_sha256(protocol):
    raw=json.dumps(protocol,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')
    return hashlib.sha256(raw).hexdigest()


def validate_protocol(protocol,*,payloads,bindings):
    metadata._closed(protocol,PROTOCOL_KEYS,'current reader contract')
    expected=compile_protocol(protocol['blueprint'],payloads=payloads,bindings=bindings)
    metadata._same(protocol,expected,'source-derived current contract')
    return dict(status='VALID_PREPARED_CURRENT_SOURCE_CONTRACT',prepared=True,current_contract_valid=True,
        metadata_only=True,actor_integration_ready=True,current_complete_CPU_controls_verified=False,
        actor_loader_compatible=False,current_native_activation=False,can_launch=False,native_authority_issued=False,
        capability_issued=False,source_count=protocol['source_count'],current_fresh_cases=EXPECTED_CURRENT_TESTS,retained_cases_counted=0,
        real_native_completion_verified=False,reader_source_wiring_checked=protocol['integration_delta']['source_wiring_checked'],
        native_protocol_producer_ready=True,current_adapter_controls_cover_complete_native_50=False)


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
    metadata._closed(receipt,RECEIPT_KEYS,'current adapter control receipt')
    values=dict(schema=RECEIPT_SCHEMA,status='PASS',tests=EXPECTED_CURRENT_TESTS,fresh_tests=EXPECTED_CURRENT_TESTS,retained_tests=0,
        failures=0,errors=0,skipped=0,control_attempts=1,protocol_binding=protocol_binding,
        contract_sha256=canonical_contract_sha256(protocol),sources=protocol['sources'],
        log_binding=log_binding,stdout_binding=stdout_binding,marker_binding=marker_binding,
        source_review_binding=source_review_binding,observations=OBSERVATIONS)
    metadata._same(receipt,values,'current complete control receipt')
    stdout=metadata._json(raw_stdout)
    metadata._same(stdout,dict(status='PASS',tests=EXPECTED_CURRENT_TESTS,failures=0,errors=0,skipped=0,native_jobs=0,
        model_calls=0,optimizer_updates=0,arrays_decoded=False,control_attempts=1),'closed typed raw stdout')
    try:lines=rawstderr.decode('utf8').splitlines()
    except UnicodeError as error:raise CurrentNativeProtocolError('Strict current stderr UTF8') from error
    _require(not any('FAIL' in line or 'ERROR' in line for line in lines),'No failed or errored raw case')
    headers=[line.rsplit(' ... ',1) for line in lines if line.lstrip().startswith('test_')]
    cases=protocol['control_contract']['cases']
    _require(len(headers)==EXPECTED_CURRENT_TESTS and all(len(row)==2 and row[1]=='ok' for row in headers)
        and len({row[0] for row in headers})==EXPECTED_CURRENT_TESTS and {row[0] for row in headers}==set(cases),
        'Every current source-declared case has one raw ok header')
    summaries=[line for line in lines if line.lstrip().startswith('Ran ')]
    terminal=[line for line in lines if line.strip()]
    _require(len(summaries)==1 and re.fullmatch(rf'Ran {EXPECTED_CURRENT_TESTS} tests in [0-9]+(?:\.[0-9]+)?s',summaries[0]) is not None
        and sum(line.strip()=='OK' for line in lines)==1 and terminal and terminal[-1]=='OK',
        'Exactly one current adapter unittest terminal')
    return dict(status='CURRENT_PROTOCOL_AND_FRESH_CPU_PROOF_VALID',prepared=True,
        current_contract_valid=True,current_controls_verified=True,current_complete_CPU_controls_verified=True,metadata_only=True,
        actor_integration_ready=True,ready_for_targeted_actor_adapter_review=True,
        actor_loader_compatible=False,current_native_activation=False,can_launch=False,
        native_authority_issued=False,capability_issued=False,current_fresh_cases=EXPECTED_CURRENT_TESTS,retained_cases_counted=0,
        current_contract_sha256=canonical_contract_sha256(protocol),protocol_binding=copy.deepcopy(protocol_binding),
        source_review_binding=copy.deepcopy(source_review_binding),old_controls_counted_as_current=False,
        real_native_completion_verified=False,complete_live_call_graph_verified=False,
        framework_stdlib_DLL_ABI_verified=False,scientific_completion=False,training_admission='NO_GO',
        reader_source_wiring_checked=protocol['integration_delta']['source_wiring_checked'],
        native_protocol_producer_ready=True,current_adapter_controls_cover_complete_native_50=False)


def describe():
    return dict(schema=SCHEMA,status='DESCRIBE_ONLY_NO_IO',prepared_definition_supported=True,
        current_complete_CPU_controls_verified=False,
        native_authority_issued=False,capability_issued=False,can_launch=False,actor_loader_compatible=False,
        actors_imported=False,native_clock_constructed=False,native_jobs_created=0,process_launches=0,
        model_calls=0,gpu_queries=0,checkpoint_payload_read=False,sealed_outputs_read=False,
        scientific_completion=False,full_gradient_scientific_completions='0/2',training_admission='NO_GO',
        expected_current_adapter_controls=EXPECTED_CURRENT_TESTS,native_protocol_producer_ready=True,
        current_adapter_controls_cover_complete_native_50=False)
