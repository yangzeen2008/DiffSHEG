"""One source-bound current native-entry CPU archive, with no native activation.

Default describe is pure. Preparation captures current raw files and stat-only
material declarations. A reviewed run executes fresh 54 + 12 CPU controls once,
then stages metadata only. No runtime token or GPU/model authority is issued.
The 180-second CPU bound is observed at synchronous boundaries, not OS-hard.
Preparation observes input capture through material receipt publication; pure
source admission before namespace creation and final protocol publication are
outside that preflight window. Run observes controls through final rechecks.
"""
from pathlib import Path
import ast
import copy
import hashlib
import importlib
import importlib.abc
import importlib.util
import io
import json
import os
import re
import stat
import sys
import time
import types
import unittest

ROOT = Path(__file__).absolute().parents[1]
SOURCE = 'assets/probe_development_sampling_native_entry_wiring_v7.py'
NAMESPACE = 'logs/e247_parent_receipt_cpu_20261013'
OUT = ROOT / NAMESPACE
NATIVE_NAMESPACE = 'logs/e247_native_entry_candidate_20261013'
LEGACY_NATIVE_NAMESPACE = 'logs/e229_native_executor_candidate_20261012'
SCHEMA = 'e247_native_entry_wiring_cpu_v2'
PREVIOUS = 'logs/e244_bounded_hash_cpu_20261013'
PREVIOUS_FINAL = dict(path=PREVIOUS+'/final_receipt_v1.json',bytes=31448,sha256='9a5b8c52ad0aa3a99fee193636c9252881f29398f449fb8e1e5fcf803d000fb7')
OLD_CPU = PREVIOUS
RECORD = 'paper-workbench/records/2026-10-13-parent-receipt-codec.md'
OLD_RECORD = 'paper-workbench/records/2026-10-13-bounded-hash-budget-r2.md'
SCOPE_SOURCE = 'assets/development_sampling_preservation_scope_v1.py'
GATE_SOURCE = 'assets/development_sampling_native_activation_gate_v7.py'
COMPILER_SOURCE = 'assets/development_sampling_current_native_protocol_v14.py'
PRODUCER_SOURCE = 'assets/development_sampling_native_protocol_producer_v10.py'
CONTROL_SOURCE = 'tests/regression/development_sampling_native_executor_integration_v9_checks.py'
IO_SOURCE = 'tests/regression/development_sampling_native_protocol_producer_io_v10_checks.py'
TEST_MODULE = CONTROL_SOURCE[:-3].replace('/','.')
IO_MODULE = IO_SOURCE[:-3].replace('/','.')
TEST_CLASS = 'CurrentNativeProtocolChecks'
IO_CLASS = 'NativeProtocolProducerIOChecks'
CANONICAL = {
    'bootstrap':'assets/development_sampling_native_model_init_bootstrap_v24.py',
    'parent':'assets/development_sampling_native_model_init_parent_v24.py',
    'worker':'assets/development_sampling_native_model_init_worker_v24.py',
    'admission':'assets/development_sampling_model_init_admission_v24.py',
    'monitor':'assets/development_sampling_actual_model_monitor_v24.py',
    'target':'assets/development_sampling_native_gpu_target_v24.py',
    'backend':'assets/development_sampling_source_bound_model_init_backend_v25.py',
    'driver':'assets/probe_development_sampling_native_model_init_v24.py',
    'loader':'assets/development_sampling_inference_source_loader_v26.py'}
NEW = tuple(CANONICAL.values()) + (GATE_SOURCE,COMPILER_SOURCE,
    'assets/development_sampling_native_reader_adapter_v12.py',PRODUCER_SOURCE,
    CONTROL_SOURCE,IO_SOURCE,'assets/development_sampling_owned_stop_v10.py',SOURCE,SCOPE_SOURCE,'assets/development_sampling_code_identity_v1.py','assets/probe_development_sampling_real_loader_smoke_v5.py')
GUARDS = ('assets/development_sampling_preconstruction_forward_guard_v1.py',
    'assets/development_sampling_platform_shell_probe_guard_v1.py')
ORIGINAL_LIMITS = dict(owner_seconds=900,diagnostic_seconds=240,outer_seconds=270,
    cleanup_seconds=2,source_count=128,source_file_bytes=1<<20,source_total_bytes=16<<20,
    raw_export_bytes=32<<20,export_reserve_bytes=1<<20)
CPU_LIMITS = dict(wall_seconds=180,automatic_retries=0,
    synchronous_boundary_observation=True,OS_hard_timeout=False)
DOCUMENT_PATHS = (RECORD,'paper-workbench/tasks.md','paper-workbench/experiments.md',
    'paper-workbench/decisions.md','paper-workbench/records/README.md',
    'paper-workbench/DASHBOARD.md','PROGRESS.md','PAPER_WORKBENCH.md')
ARTIFACT_NAMES = frozenset({
    'preservation_baseline_v1.json','prelaunch_inputs_v1.json','material_declaration_v1.json',
    'integration_plan_v1.json','protocol_v1.json','source_peer_review_v1.json',
    'run_consumed_v1.json','controls_consumed_v1.json','controls_stderr_v1.txt',
    'controls_stdout_v1.txt','control_receipt_v1.json','producer_io_consumed_v1.json',
    'producer_io_stderr_v1.txt','producer_io_stdout_v1.txt','producer_io_receipt_v1.json',
    'stage_protocol_consumed_v1.json','staged_native_protocol_v1.json','stage_summary_v1.json',
    'actual_outcome_v1.json','actual_independent_review_v1.json','workbench_check_v1.json',
    'outcome_documentation_review_v1.json','final_receipt_v1.json','prelaunch_failure_v1.json','real_loader_receipt_v1.json'})


def require(value,message):
    if not value:raise ValueError(message)


def encoded(value):
    return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')


def strict_json(raw):
    def pairs(items):
        result={}
        for key,value in items:
            require(key not in result,'Duplicate metadata key');result[key]=value
        return result
    return json.loads(raw.decode('utf8'),object_pairs_hook=pairs,
        parse_constant=lambda value:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def identity(info):
    return dict(device=info.st_dev,inode=info.st_ino,size=info.st_size,
        mtime_ns=info.st_mtime_ns,ctime_ns=info.st_ctime_ns)


def raw_snapshot(path,maximum=16<<20):
    absolute=Path(path)
    if not absolute.is_absolute():absolute=ROOT/absolute
    for member in (absolute,*absolute.parents):
        info=member.lstat()
        require(not stat.S_ISLNK(info.st_mode) and not getattr(info,'st_file_attributes',0)&0x400,
            'Plain original input ancestry')
    info=absolute.lstat();before=identity(info)
    require(stat.S_ISREG(info.st_mode) and 0<=info.st_size<=maximum,'Bounded original regular file')
    with absolute.open('rb') as stream:
        require(identity(os.fstat(stream.fileno()))==before,'Original opened input identity')
        raw=stream.read(info.st_size+1)
        require(identity(os.fstat(stream.fileno()))==before,'Original held input identity after read')
    require(identity(absolute.lstat())==before and len(raw)==info.st_size,'Original stable input path/raw')
    try:label=absolute.relative_to(ROOT).as_posix()
    except ValueError:label=str(absolute)
    return raw,dict(binding=dict(path=label,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),identity=before)


def read_bound(bound,expected_identity=None):
    raw,row=raw_snapshot(bound['path'])
    require(row['binding']==bound,'Bound original raw bytes/SHA')
    if expected_identity is not None:require(row['identity']==expected_identity,'Original five-field custody identity')
    return raw


def load(name):
    require(name in ARTIFACT_NAMES,'Closed current artifact name')
    raw,row=raw_snapshot(NAMESPACE+'/'+name,4<<20)
    return strict_json(raw),row['binding']


def native_absent():
    for name in (NATIVE_NAMESPACE,LEGACY_NATIVE_NAMESPACE,'logs/e236_native_entry_candidate_20261012'):
        try:(ROOT/name).lstat()
        except FileNotFoundError:continue
        raise ValueError('No native namespace may be created by CPU staging')
    return True


def export_bytes():
    total=0
    for path in OUT.iterdir():
        require(path.name in ARTIFACT_NAMES,'Closed CPU output membership')
        info=path.lstat()
        require(stat.S_ISREG(info.st_mode) and not stat.S_ISLNK(info.st_mode)
            and not getattr(info,'st_file_attributes',0)&0x400,'Plain CPU output')
        total+=info.st_size
    return total


def publish_raw(name,raw):
    require(name in ARTIFACT_NAMES and type(raw) is bytes and len(raw)<=4<<20,'Bounded closed output')
    require(export_bytes()+len(raw)+ORIGINAL_LIMITS['export_reserve_bytes']<=ORIGINAL_LIMITS['raw_export_bytes'],
        'Original export cap and final reserve')
    with (OUT/name).open('xb') as stream:
        require(stream.write(raw)==len(raw),'Complete exclusive output');stream.flush();os.fsync(stream.fileno())
    actual,row=raw_snapshot(NAMESPACE+'/'+name,4<<20)
    require(actual==raw,'Read back original published raw')
    return row['binding']


def publish(name,value):return publish_raw(name,encoded(value))


def recheck(rows):
    for row in rows:read_bound(row['binding'],row['identity'])
    return dict(files=len(rows),bytes=sum(row['binding']['bytes'] for row in rows),
        raw_sha256_unchanged=True,identity_five_fields_unchanged=True)


def previous_baseline():
    final=strict_json(read_bound(PREVIOUS_FINAL))
    require(final['status']=='COMPLETE_CURRENT_NATIVE_ENTRY_WIRING_CPU_ARCHIVE'
        and final['runtime_result']=='PASS_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY'
        and final['archive_complete'] is True,'Exact completed E237 positive CPU archive stays CPU-only')
    bindings=final['artifact_bindings']
    require(len({row['path'] for row in bindings})==len(bindings)
        and all(row['path'].rsplit('/',1)[0]==PREVIOUS for row in bindings)
        and {Path(row['path']).name for row in bindings}|{'final_receipt_v1.json'}
        =={path.name for path in (ROOT/PREVIOUS).iterdir()},'Exact closed prior archive membership')
    baseline=strict_json(read_bound(next(row for row in bindings if row['path'].endswith('/preservation_baseline_v1.json'))))
    require(final['protected_history_after']['files']==len(baseline['protected_snapshots'])
        and final['protected_history_after']['bytes']==sum(row['binding']['bytes'] for row in baseline['protected_snapshots'])
        and final['protected_history_after']['raw_sha256_unchanged'] is True
        and final['protected_history_after']['identity_five_fields_unchanged'] is True,
        'Inherited protected scope joins the original completed archive')
    by_path={}
    for row in baseline['protected_snapshots']+final['source_snapshots']:
        key=row['binding']['path']
        if key in by_path:require(by_path[key]==row,'Identical overlapping history custody')
        else:read_bound(row['binding'],row['identity']);by_path[key]=row
    for bound in [*bindings,PREVIOUS_FINAL,baseline['formal_thesis_body']]:
        raw,row=raw_snapshot(bound['path']);require(row['binding']==bound,'Prior original artifact raw')
        key=bound['path']
        require(key not in by_path or by_path[key]==row,'Identical prior artifact overlap custody')
        by_path[key]=row
    record=next(bound for bound in final['documentation_bindings'] if bound['path']==OLD_RECORD)
    raw,row=raw_snapshot(OLD_RECORD);require(row['binding']==record,'Immutable R079 original')
    by_path[OLD_RECORD]=row
    native_absent()
    return [by_path[key] for key in sorted(by_path)],baseline,final


def _source_names(old_protocol):
    replacements={'assets/development_sampling_actual_model_monitor_v23.py': 'assets/development_sampling_actual_model_monitor_v24.py', 'assets/development_sampling_current_native_protocol_v13.py': 'assets/development_sampling_current_native_protocol_v14.py', 'assets/development_sampling_inference_source_loader_v25.py': 'assets/development_sampling_inference_source_loader_v26.py', 'assets/development_sampling_model_init_admission_v23.py': 'assets/development_sampling_model_init_admission_v24.py', 'assets/development_sampling_native_activation_gate_v6.py': 'assets/development_sampling_native_activation_gate_v7.py', 'assets/development_sampling_native_gpu_target_v23.py': 'assets/development_sampling_native_gpu_target_v24.py', 'assets/development_sampling_native_model_init_bootstrap_v23.py': 'assets/development_sampling_native_model_init_bootstrap_v24.py', 'assets/development_sampling_native_model_init_parent_v23.py': 'assets/development_sampling_native_model_init_parent_v24.py', 'assets/development_sampling_native_model_init_worker_v23.py': 'assets/development_sampling_native_model_init_worker_v24.py', 'assets/development_sampling_native_protocol_producer_v9.py': 'assets/development_sampling_native_protocol_producer_v10.py', 'assets/development_sampling_native_reader_adapter_v11.py': 'assets/development_sampling_native_reader_adapter_v12.py', 'assets/development_sampling_native_reference_support_v4.py': 'assets/development_sampling_native_reference_support_v5.py', 'assets/development_sampling_owned_stop_v9.py': 'assets/development_sampling_owned_stop_v10.py', 'assets/development_sampling_source_bound_model_init_backend_v24.py': 'assets/development_sampling_source_bound_model_init_backend_v25.py', 'assets/probe_development_sampling_native_entry_wiring_v6.py': 'assets/probe_development_sampling_native_entry_wiring_v7.py', 'assets/probe_development_sampling_native_model_init_v23.py': 'assets/probe_development_sampling_native_model_init_v24.py', 'assets/probe_development_sampling_real_loader_smoke_v4.py': 'assets/probe_development_sampling_real_loader_smoke_v5.py', 'tests/regression/development_sampling_native_executor_integration_v8_checks.py': 'tests/regression/development_sampling_native_executor_integration_v9_checks.py', 'tests/regression/development_sampling_native_protocol_producer_io_v9_checks.py': 'tests/regression/development_sampling_native_protocol_producer_io_v10_checks.py'}
    ignored=set()
    names={replacements.get(row['binding']['path'],row['binding']['path'])
        for row in old_protocol['frozen_probe_sources'] if row['binding']['path'] not in ignored}|set(NEW)|set(GUARDS)
    pending=list(sorted(names));payloads={};rows={}
    while pending:
        path=pending.pop(0)
        if path in payloads:continue
        require(type(path) is str and path.endswith('.py') and '\\' not in path and ':' not in path
            and not Path(path).is_absolute() and '..' not in Path(path).parts and Path(path).as_posix()==path,
            'Canonical confined project source path before capture')
        require(len(names)<=128,'Original source count cap')
        raw,row=raw_snapshot(path,1<<20)
        require(raw or path=='utils/__init__.py','Only canonical empty utils initializer')
        tree=ast.parse(raw,filename=path);compile(tree,path,'exec',dont_inherit=True)
        require(sum(1 for node in ast.walk(tree))<=100000,'Bounded source AST inventory')
        payloads[path]=raw;rows[path]=row
        require(sum(len(value) for value in payloads.values())<=16<<20,'Original source total raw cap')
        dependencies=set()
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom) and not node.level:
                if node.module=='assets':dependencies.update('assets/'+alias.name+'.py' for alias in node.names if alias.name!='*')
                elif (node.module or '').startswith(('assets.','utils.','models.','datasets.')):
                    dependencies.add(node.module.replace('.','/')+'.py')
            elif isinstance(node,ast.Import):
                dependencies.update(alias.name.replace('.','/')+'.py' for alias in node.names
                    if alias.name.startswith(('assets.','utils.','models.','datasets.')))
        if path in (CANONICAL['bootstrap'],CANONICAL['driver']):
            for node in tree.body:
                if isinstance(node,ast.Assign) and any(isinstance(target,ast.Name)
                    and target.id in ('MINIMUM_SOURCES','NEW') for target in node.targets):
                    dependencies.update(value.value for value in ast.walk(node.value)
                        if isinstance(value,ast.Constant) and isinstance(value.value,str) and value.value.endswith('.py'))
        for dependency in sorted(dependencies-names):
            names.add(dependency);pending.append(dependency)
    ordered=[rows[name] for name in sorted(rows)]
    require(len(ordered)<=128 and sum(row['binding']['bytes'] for row in ordered)<=16<<20,'Original source caps')
    return ordered,payloads


class HeldSourceFinder(importlib.abc.MetaPathFinder):
    """One explicit raw-source CPU namespace, never a model/framework finder."""
    def __init__(self,rows,payloads):
        self.rows={row['binding']['path']:row for row in rows};self.payloads=payloads
        self.modules={path[:-3].replace('/','.'):path for path in self.rows
            if path.startswith(('assets/','tests/regression/')) and not path.endswith('/__init__.py')}
        self.loaded=set();self.failure=None
    def install(self):
        require(not any(name=='assets' or name.startswith('assets.') or name=='tests' or name.startswith('tests.')
            for name in sys.modules),'Fresh held CPU project namespace')
        for name in ('assets','tests','tests.regression'):
            module=types.ModuleType(name);module.__path__=[];module.__package__=name
            sys.modules[name]=module
        sys.modules['tests'].regression=sys.modules['tests.regression']
        sys.meta_path.insert(0,self);return self
    def find_spec(self,fullname,path=None,target=None):
        head=fullname.split('.')[0]
        if head in ('torch','numpy','psutil','models','datasets','utils','trainers','requests','paramiko',
                'scipy','sklearn','pynvml','nvidia','cv2','einops'):
            self.failure=dict(type='ImportError',message='CPU control namespace forbids framework/model/network imports')
            raise ImportError(self.failure['message'])
        if head not in ('assets','tests'):return None
        require(self.failure is None and target is None and fullname in self.modules
            and fullname not in self.loaded,'Only bound unused raw CPU source modules')
        source=self.modules[fullname];owner=self
        class Loader(importlib.abc.Loader):
            def create_module(self,spec):return None
            def exec_module(self,module):
                require(owner.failure is None and fullname not in owner.loaded,'No reload or restart after source failure')
                row=owner.rows[source];raw=owner.payloads[source]
                require(read_bound(row['binding'],row['identity'])==raw,'Held source before module execution')
                module.__file__=str(ROOT/source);module.__cached__=None
                try:
                    exec(compile(raw,module.__file__,'exec',dont_inherit=True),module.__dict__)
                    require(read_bound(row['binding'],row['identity'])==raw,'Held source after module execution')
                    require(owner.failure is None,'Caught import denial remains sticky');owner.loaded.add(fullname)
                except BaseException as error:
                    if owner.failure is None:owner.failure=dict(type=type(error).__name__,message=str(error))
                    raise
        return importlib.util.spec_from_file_location(fullname,str(ROOT/source),loader=Loader())


def _held(rows):
    payloads={row['binding']['path']:read_bound(row['binding'],row['identity']) for row in rows}
    HeldSourceFinder(rows,payloads).install()
    return payloads


def _module(source):return importlib.import_module(source[:-3].replace('/','.'))


def _catalog(raw,path,class_name,count):
    tree=ast.parse(raw,filename=path)
    classes=[node for node in tree.body if isinstance(node,ast.ClassDef) and node.name==class_name]
    require(len(classes)==1,'One declared current control class')
    methods=sorted(node.name for node in classes[0].body if isinstance(node,ast.FunctionDef) and node.name.startswith('test_'))
    require(len(methods)==len(set(methods))==count,'Exact fresh current control catalog')
    module=path[:-3].replace('/','.')
    return [name+' ('+module+'.'+class_name+')' for name in methods]


def policy():
    return dict(actual_authority=False,can_launch=False,native_activation_enabled=False,
        native_execution_authorized=False,native_protocol_producer_ready=True,
        current_adapter_controls_cover_complete_native_50=False,real_native_completion_verified=False,
        actor_loader_compatible=False,native_jobs_created=0,native_process_launches=0,native_worker_launches=0,
        gpu_queries=0,model_calls=0,optimizer_updates=0,issued_live_capabilities=0,torch_imported=False,
        arrays_decoded=False,checkpoint_read=False,sealed_outputs_read=False,physical_inputs_observed=False,
        native_configuration_fresh_verified=False,physical_resource_release_certified=False,
        default_execution_changed=False,scientific_completion=False,full_gradient_scientific_completions='0/2',
        quality='NOT_EVALUATED',formal_margin='NOT_SET',training_admission='NO_GO',automatic_retries=0,
        budget_extension=False,pool_instances_created=0,new_threads_created=0,
        old_fifty_controls_counted_as_current=False,old_e235_fourteen_counted_as_current=False,
        old_component_seventeen_counted_as_current=False,execution_scope='CURRENT_NATIVE_ENTRY_CPU_CONTROLS_ONLY')


def _assert_pure():
    require(not any(name.split('.')[0] in ('torch','numpy','psutil','models','datasets','utils','trainers','requests','paramiko')
        for name in sys.modules),'No framework, model, array or network module imported')
    native_absent()


def prepare():
    require(not OUT.exists(),'Fresh single-attempt CPU namespace');native_absent()
    protected,old_baseline,previous=previous_baseline()
    old_protocol=strict_json(read_bound(next(row['binding'] for row in protected
        if row['binding']['path']==OLD_CPU+'/protocol_v1.json')))
    old_plan=strict_json(read_bound(next(row['binding'] for row in protected
        if row['binding']['path']==OLD_CPU+'/integration_plan_v1.json')))
    rows,payloads=_source_names(old_protocol);HeldSourceFinder(rows,payloads).install()
    compiler=_module(COMPILER_SOURCE);producer=_module(PRODUCER_SOURCE)
    adapter=_module('assets/development_sampling_native_reader_adapter_v12.py')
    bindings={row['binding']['path']:row['binding'] for row in rows}
    template_raw=read_bound(producer.TEMPLATE_BINDING)
    expected=producer.expected_configuration(template_raw,producer.TEMPLATE_BINDING)
    require(expected['runtime_snapshot']==old_protocol['runtime_snapshot'],'Original runtime input policy retained')
    blueprint=dict(schema=compiler.BLUEPRINT_SCHEMA,frozen_probe_sources=rows,
        runtime_snapshot=old_protocol['runtime_snapshot'],control_source_binding=bindings[CONTROL_SOURCE],
        control_class=TEST_CLASS,historical_bindings=old_plan['current_native_contract']['blueprint']['historical_bindings'],
        artifact_namespace=NAMESPACE,reserved_native_namespace=NATIVE_NAMESPACE)
    contract=compiler.compile_protocol(blueprint,payloads=payloads,bindings=bindings)
    valid=compiler.validate_protocol(contract,payloads=payloads,bindings=bindings)
    plan=dict(schema='e247_native_entry_wiring_plan_v2',current_native_contract=contract,
        current_contract_sha256=compiler.canonical_contract_sha256(contract),contract_validation=valid,
        operational_envelope=adapter.operational_envelope(contract),fresh_control_tests=54,retained_control_tests=0,
        producer_IO_tests=12,can_launch=False)
    inherited={row['binding']['path']:row for row in protected}
    fixtures=old_protocol['historical_cpu_fixture_source_snapshots']
    require(len(fixtures)==5 and all(inherited[row['binding']['path']]==row for row in fixtures),
        'Five unchanged historical fixture snapshots, without counting old test methods')
    control_cases=_catalog(payloads[CONTROL_SOURCE],CONTROL_SOURCE,TEST_CLASS,54)
    io_cases=_catalog(payloads[IO_SOURCE],IO_SOURCE,IO_CLASS,12)
    require(control_cases==contract['control_contract']['cases'],'Compiler and actual current case catalog join')
    baseline_value=dict(protected_snapshots=protected,
        protected_files=[row['binding'] for row in protected],formal_thesis_body=old_baseline['formal_thesis_body'],
        mutable_workbench_before=previous['documentation_bindings'])
    prior_baseline_binding=next(row for row in previous['artifact_bindings']
        if row['path']==PREVIOUS+'/preservation_baseline_v1.json')
    prior_artifacts=[inherited[value['path']] for value in sorted(
        previous['artifact_bindings']+[PREVIOUS_FINAL],key=lambda value:value['path'])]
    scope=_module(SCOPE_SOURCE).build_scope(baseline_value,prior_final_binding=PREVIOUS_FINAL,
        prior_final_raw=read_bound(PREVIOUS_FINAL),prior_baseline_raw=read_bound(prior_baseline_binding),
        prior_artifact_snapshots=prior_artifacts,prior_record_snapshot=inherited[OLD_RECORD])
    _assert_pure();recheck(protected);recheck(rows)
    # Pure source/metadata admission is complete before the exclusive namespace.
    OUT.mkdir()
    baseline=publish('preservation_baseline_v1.json',baseline_value)
    start=time.perf_counter()
    def check():require(time.perf_counter()-start<180,'Observed CPU prerequisite time cap')
    preflight_error=None
    try:
        preflight=producer.capture_prelaunch_inputs(expected,check=check,environment=dict(os.environ))
        preflight_binding=publish('prelaunch_inputs_v1.json',preflight)
        material=publish('material_declaration_v1.json',dict(schema='e247_material_profile_declaration_v1',
            profile=producer.material.trusted_profile(),stat_declarations=preflight['material_stat_declarations'],
            declaration_only=True,raw_payload_read=False))
        check()
    except BaseException as error:
        preflight_error=dict(type=type(error).__name__,message=str(error),
            partial=getattr(error,'prelaunch_partial',None))
        preflight_binding=publish('prelaunch_failure_v1.json',preflight_error);material=None
    plan_binding=publish('integration_plan_v1.json',plan)
    value=dict(schema=SCHEMA,namespace=NAMESPACE,prior_final_binding=PREVIOUS_FINAL,
        preservation_scope_contract=scope['contract'],preservation_scope_evidence=scope['evidence'],
        frozen_probe_sources=rows,preservation_baseline_binding=baseline,integration_plan_binding=plan_binding,
        prelaunch_inputs_binding=preflight_binding,material_declaration_binding=material,
        preflight_configuration=expected,preparation_ready=preflight_error is None,preparation_failure=preflight_error,
        historical_cpu_fixture_source_snapshots=fixtures,runtime_snapshot=old_protocol['runtime_snapshot'],
        control_interpreter=old_protocol['control_interpreter'],original_template_binding=producer.TEMPLATE_BINDING,
        original_limits=ORIGINAL_LIMITS,cpu_limits=CPU_LIMITS,gate_source_binding=bindings[GATE_SOURCE],
        control_cases=control_cases,producer_IO_cases=io_cases,fresh_control_tests=54,
        retained_control_tests=0,producer_IO_attempts_allowed=1,control_attempts_allowed=1,
        source_count_cap=128,source_input_byte_cap=16<<20,native_attempts_allowed=0,model_attempts_allowed=0,
        **policy())
    binding=publish('protocol_v1.json',value);recheck(protected);recheck(rows);_assert_pure()
    result=dict(status='PREPARED_CURRENT_NATIVE_ENTRY_CPU_SOURCES' if preflight_error is None else 'FAILED_PRELAUNCH_CPU_INPUT_CAPTURE',
        protocol_binding=binding,source_count=len(rows),protected_files=len(protected),native_activation=False)
    if preflight_error is not None:
        publish('actual_outcome_v1.json',dict(schema=SCHEMA,status='FAILED_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY',
            protocol_binding=binding,phase='PREPARE',failure=preflight_error,current54_executed=False,
            producer12_executed=False,native_namespace_absent=True,source_snapshots=rows,**policy()))
    print(json.dumps(result,sort_keys=True));return result


def _reviewed():
    protocol,bound=load('protocol_v1.json');peer,unused=load('source_peer_review_v1.json')
    require(protocol['schema']==SCHEMA and protocol['namespace']==NAMESPACE
        and protocol['original_limits']==ORIGINAL_LIMITS and protocol['cpu_limits']==CPU_LIMITS,
        'Exact current CPU scope and immutable authority limits')
    require(peer['status']=='PASS' and peer['blocking_findings']==[] and peer['author_is_reviewer'] is True
        and peer['native_execution_performed'] is False and peer['protocol_binding']==bound
        and peer['frozen_probe_sources']==protocol['frozen_probe_sources'],'Explicit source self-review; not an independent review')
    require(protocol['preparation_ready'] is True,'Failed preparation cannot execute controls')
    normal=load('real_loader_receipt_v1.json')[0]
    require(normal['status']=='PASS_REAL_NATIVE_LOADER_NORMAL_PATH' and normal['protocol_binding']==bound and normal['model_calls']==normal['gpu_queries']==normal['issued_tokens']==0,'Actual zero-resource normal loaders before the unchanged CPU suites')
    native_absent();return protocol,bound


def _consume(name,protocol_binding):
    return publish(name,dict(attempt=1,automatic_retries=0,protocol_binding=protocol_binding))


def _save_suite(result,log,cases,facts,*,prefix,marker,protocol_binding,plan=None,raw_names=None):
    count=54 if prefix=='controls' else 12
    stdout_name,stderr_name=(prefix+'_stdout_v1.txt',prefix+'_stderr_v1.txt') if raw_names is None else raw_names
    require(stdout_name==prefix+'_stdout_v1.txt' and stderr_name==prefix+'_stderr_v1.txt',
        'Raw suite output names join the declared control prefix')
    log_binding=publish_raw(stderr_name,log.getvalue().encode('utf8'))
    headers=[line.rsplit(' ... ',1) for line in log.getvalue().splitlines() if line.startswith('test_') and ' ... ' in line]
    exact=len(headers)==count and {row[0] for row in headers}==set(cases) and all(row[1]=='ok' for row in headers)
    match=type(facts) is dict and set(facts)=={name.split(' ',1)[0] for name in cases}
    status='PASS' if result.wasSuccessful() and not result.skipped and result.testsRun==count and exact and match else 'FAIL'
    stdout=dict(status=status,tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        skipped=len(result.skipped),control_attempts=1)
    if prefix=='controls':stdout.update(native_jobs=0,model_calls=0,optimizer_updates=0,arrays_decoded=False)
    stdout_binding=publish_raw(stdout_name,encoded(stdout))
    value=dict(stdout)
    value.update(fresh_tests=result.testsRun,retained_tests=0,protocol_binding=protocol_binding,
        raw_log_binding=log_binding,raw_stdout_binding=stdout_binding,control_marker_binding=marker,
        source_review_binding=raw_snapshot(NAMESPACE+'/source_peer_review_v1.json')[1]['binding'],
        exact_named_headers=exact,case_facts_match_named_methods=match,case_facts=copy.deepcopy(facts))
    value.update(policy())
    if plan is not None:value.update(current_contract_sha256=plan['current_contract_sha256'],
        sources=plan['current_native_contract']['sources'])
    receipt_name='control_receipt_v1.json' if prefix=='controls' else 'producer_io_receipt_v1.json'
    receipt=publish(receipt_name,value)
    return value,receipt


def run():
    protocol,pb=_reviewed();baseline=load('preservation_baseline_v1.json')[0]
    before=recheck(baseline['protected_snapshots']);recheck(protocol['frozen_probe_sources'])
    _consume('run_consumed_v1.json',pb)
    started=time.perf_counter();failures=[];control=io_receipt=stage=stage_summary_binding=None
    def check():require(time.perf_counter()-started<180,'Observed synchronous CPU run boundary cap')
    try:
        marker=_consume('controls_consumed_v1.json',pb)
        _held(protocol['frozen_probe_sources']);_assert_pure();check()
        loader=unittest.TestLoader();log=io.StringIO()
        suite=loader.loadTestsFromName(TEST_MODULE+'.CurrentNativeProtocolChecks')
        result=unittest.TextTestRunner(stream=log,verbosity=2,descriptions=False).run(suite)
        plan=load('integration_plan_v1.json')[0]
        control,unused=_save_suite(result,log,protocol['control_cases'],getattr(sys.modules.get(TEST_MODULE),'CASE_FACTS',{}),
            prefix='controls',marker=marker,protocol_binding=pb,plan=plan,
            raw_names=('controls_stdout_v1.txt','controls_stderr_v1.txt'))
        check()
        io_marker=_consume('producer_io_consumed_v1.json',pb);check()
        io_log=io.StringIO();io_suite=loader.loadTestsFromName(IO_MODULE+'.NativeProtocolProducerIOChecks')
        io_result=unittest.TextTestRunner(stream=io_log,verbosity=2,descriptions=False).run(io_suite)
        io_receipt,unused=_save_suite(io_result,io_log,protocol['producer_IO_cases'],
            getattr(sys.modules.get(IO_MODULE),'PRODUCER_CASE_FACTS',{}),prefix='producer_io',marker=io_marker,protocol_binding=pb)
        check()
        _assert_pure();recheck(protocol['frozen_probe_sources']);check()
        require(control['status']==io_receipt['status']=='PASS','Both independent fresh suites must pass before staging')
        producer=_module(PRODUCER_SOURCE);stage=producer.stage_protocol();check()
        require(stage['status']=='PREPARED_CURRENT_NATIVE_PROTOCOL_STAGED'
            and stage['native_execution_authorized'] is False and stage['can_launch'] is False
            and len(stage['reader_results'])==4,'Actual four-reader staged producer without native authorization')
        stage_summary_binding=publish('stage_summary_v1.json',stage);_assert_pure()
    except BaseException as error:
        failures.append(dict(type=type(error).__name__,message=str(error)))
    after=None;sources_after=None
    for label,operation in (('history_after',lambda:recheck(baseline['protected_snapshots'])),
            ('sources_after',lambda:recheck(protocol['frozen_probe_sources'])),('pure_after',_assert_pure)):
        try:
            value=operation()
            if label=='history_after':after=value
            elif label=='sources_after':sources_after=value
        except BaseException as error:failures.append(dict(phase=label,type=type(error).__name__,message=str(error)))
    native_state=True
    try:native_absent()
    except BaseException as error:
        native_state=False;failures.append(dict(phase='native_namespace_after',type=type(error).__name__,message=str(error)))
    try:check()
    except BaseException as error:
        failures.append(dict(phase='observed_cpu_budget',type=type(error).__name__,message=str(error)))
    actual=dict(schema=SCHEMA,status='PASS_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY' if not failures else 'FAILED_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY',
        protocol_binding=pb,current54_executed=control is not None,producer12_executed=io_receipt is not None,
        main_suite_status=None if control is None else control['status'],IO_suite_status=None if io_receipt is None else io_receipt['status'],
        actual_staging_returned=stage is not None,stage_summary_binding=stage_summary_binding,
        staging_returned_without_saved_summary=stage is not None and stage_summary_binding is None,
        elapsed_seconds=time.perf_counter()-started,failures=failures,history_before=before,history_after=after,
        sources_after=sources_after,source_snapshots=protocol['frozen_probe_sources'],native_namespace_absent=native_state,
        original_limits=ORIGINAL_LIMITS,cpu_limits=CPU_LIMITS,**policy())
    saved=publish('actual_outcome_v1.json',actual)
    print(json.dumps(dict(status=actual['status'],actual_binding=saved,failures=failures),sort_keys=True));return actual


def archive():
    protocol,pb=load('protocol_v1.json');actual,ab=load('actual_outcome_v1.json')
    peer,peer_binding=load('actual_independent_review_v1.json')
    status=actual['status']
    require(status in ('PASS_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY','FAILED_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY'),
        'Explicit saved current CPU outcome')
    require(peer['status']==status and peer['author_is_reviewer'] is True and peer['blocking_findings']==[]
        and peer['actual_binding']==ab and peer['protocol_binding']==pb,'Explicit saved-outcome self-review; not independent')
    baseline=load('preservation_baseline_v1.json')[0]
    history=recheck(baseline['protected_snapshots']);recheck(protocol['frozen_probe_sources']);native_absent()
    docs=[raw_snapshot(path,1<<20)[1]['binding'] for path in DOCUMENT_PATHS]
    docpeer,unused=load('outcome_documentation_review_v1.json');wb,wb_binding=load('workbench_check_v1.json')
    require(docpeer['status']=='PASS_DOCUMENTED_NATIVE_ENTRY_CPU_BOUNDARY' and docpeer['author_is_reviewer'] is True
        and docpeer['blocking_findings']==[] and docpeer['actual_binding']==ab
        and docpeer['protocol_binding']==pb and docpeer['documentation_bindings']==docs
        and docpeer['workbench_binding']==wb_binding,'Explicit documentation self-review; not independent')
    require(wb['documentation_bindings']==docs,'Workbench and final documentation raw join')
    names={path.name for path in OUT.iterdir()}
    require(names<=ARTIFACT_NAMES-{'final_receipt_v1.json'},'Closed archive output membership')
    required={'protocol_v1.json','preservation_baseline_v1.json','integration_plan_v1.json','actual_outcome_v1.json',
        'actual_independent_review_v1.json','workbench_check_v1.json','outcome_documentation_review_v1.json'}
    require(required<=names,'Required saved negative-or-positive outcome and reviews')
    if status=='PASS_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY':
        require(names==ARTIFACT_NAMES-{'final_receipt_v1.json','prelaunch_failure_v1.json'},'Complete current CPU success namespace')
        require(actual['current54_executed'] is actual['producer12_executed'] is actual['actual_staging_returned'] is True
            and actual['failures']==[],'Full current source and staged output result')
    bindings=[raw_snapshot(path,4<<20)[1]['binding'] for path in sorted(OUT.iterdir())]
    formal=raw_snapshot('article/thesis_draft.md')[1]['binding']
    require(formal==baseline['formal_thesis_body'],'Original formal thesis raw is unchanged')
    final=dict(schema=SCHEMA,status='COMPLETE_CURRENT_NATIVE_ENTRY_WIRING_CPU_ARCHIVE',runtime_result=status,
        archive_complete=True,protocol_binding=pb,actual_binding=ab,actual_independent_review_binding=peer_binding,
        artifact_bindings=bindings,documentation_bindings=docs,source_snapshots=protocol['frozen_probe_sources'],
        formal_thesis_body=formal,protected_history_after=history,original_limits=ORIGINAL_LIMITS,cpu_limits=CPU_LIMITS,
        native_namespace_absent=True,scientific_boundary=policy())
    saved=publish('final_receipt_v1.json',final)
    require({path.name for path in OUT.iterdir()}==names|{'final_receipt_v1.json'},'Closed final published namespace')
    print(json.dumps(dict(status=final['status'],runtime_result=status,final_binding=saved),sort_keys=True));return final


def describe():
    return dict(schema=SCHEMA,status='DESCRIBE_ONLY_NO_IO',namespace=NAMESPACE,
        source_prepared_only=True,original_limits=ORIGINAL_LIMITS,cpu_limits=CPU_LIMITS,
        fresh_main_tests=54,independent_producer_IO_tests=12,**policy())


def main(argv=None):
    args=sys.argv[1:] if argv is None else argv
    if args in ([],['--describe']):print(json.dumps(describe(),sort_keys=True));return 0
    actions={'--prepare':prepare,'--run':run,'--archive':archive}
    if len(args)!=1 or args[0] not in actions:return 2
    actions[args[0]]();return 0


if __name__=='__main__':raise SystemExit(main())
