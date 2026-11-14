"""Pure current-generation reader metadata adapter; no native authority.

Only explicit source bytes and saved control bytes are consumed. Native input
declarations remain separate from fresh runtime, DLL, device, and material
observations. Every successful result remains staged.
"""
import copy
import hashlib
import re
from assets import development_sampling_current_native_protocol_v12 as compiler
from assets import development_sampling_preservation_scope_v1 as preservation_scope

SCHEMA = 'e243_native_reader_metadata_adapter_v7'
READER_ROLES = {
    'bootstrap_load':'bootstrap', 'worker_registration':'bootstrap',
    'outer_sources':'driver', 'outer_run':'driver'}
BUNDLE_KEYS = {
    'current_contract','control_receipt','marker_raw','stderr_raw','stdout_raw',
    'protocol_binding','stderr_binding','stdout_binding','marker_binding',
    'source_review_raw','source_review_binding','operational_envelope','reader_source_binding',
    'cpu_protocol_raw','current_preservation_baseline_raw'}
NATIVE_INPUT_FIELDS = (
    'closed_shell_environment','debug_system_directory','stdlib_shell_source_snapshot',
    'gpu_target_snapshot','target_gpu','external_material_context')
OPERATIONAL_ENVELOPE_KEYS = {
    'schema','namespace','sources','source_count','source_count_cap','source_input_byte_cap',
    'runtime_profile','runtime_snapshot','caps','diagnostic_caps','outer_watchdog','model_init',
    'debug_launch_policy','export_observation_policy','phase_contract',
    'native_execution_authorized','execution_scope','default_execution_changed',
    'training_admission','full_gradient_scientific_completions','automatic_retries',
    'budget_extension','native_protocol_producer_ready','current_preservation_baseline_binding',
    *NATIVE_INPUT_FIELDS}
PRODUCER_EVIDENCE_KEYS = {
    'protocol_binding','control_receipt_binding','marker_binding','stderr_binding',
    'stdout_binding','source_review_binding'}
EVIDENCE_FILENAMES = {
    'protocol_binding':'protocol_v1.json', 'control_receipt_binding':'control_receipt_v1.json',
    'marker_binding':'controls_consumed_v1.json','stderr_binding':'controls_stderr_v1.txt',
    'stdout_binding':'controls_stdout_v1.txt','source_review_binding':'source_peer_review_v1.json'}


class NativeReaderAdapterError(ValueError):
    pass


def _require(value,message):
    if not value:raise NativeReaderAdapterError(message)


def operational_envelope(contract):
    """Construct declaration metadata, including explicit unknown native inputs."""
    value={name:copy.deepcopy(contract[name]) for name in (
        'sources','source_count','source_count_cap','source_input_byte_cap',
        'runtime_profile','runtime_snapshot','caps','diagnostic_caps','outer_watchdog',
        'model_init','debug_launch_policy','export_observation_policy','phase_contract')}
    value.update(schema=contract['integration_delta']['current_actor_schema'],
        namespace=compiler.RESERVED_NATIVE_NAMESPACE,native_execution_authorized=False,
        execution_scope='MODEL_INIT_ZERO_FORWARD',default_execution_changed=False,
        training_admission='NO_GO',full_gradient_scientific_completions='0/2',
        automatic_retries=0,budget_extension=False,native_protocol_producer_ready=True,
        current_preservation_baseline_binding=None)
    value.update({name:None for name in NATIVE_INPUT_FIELDS})
    return value


def _identity(value,size):
    compiler.metadata._closed(value,('device','inode','size','mtime_ns','ctime_ns'),'native input declared identity')
    _require(type(size) is int and size>0,'Declared native input positive size')
    for name,item in value.items():
        _require(type(item) is int and (item==size if name=='size' else item>0),
            'Typed declared native input identity')


def _declaration(name,value):
    if value is None:return
    if name=='closed_shell_environment':
        compiler.metadata._same(value,{'COMSPEC':r'C:\Windows\System32\cmd.exe'},'declared System32 shell')
    elif name=='debug_system_directory':
        compiler.metadata._same(value,r'C:\Windows\System32','declared System32 debug directory')
    elif name=='stdlib_shell_source_snapshot':
        compiler.metadata._closed(value,('binding','identity'),'declared original stdlib shell source')
        bound=compiler.metadata._binding(value['binding'])
        _require(0<bound['bytes']<=1<<20 and bound['path'].replace('\\','/').endswith('/subprocess.py'),
            'Bounded declared original shell source')
        _identity(value['identity'],bound['bytes'])
    elif name=='gpu_target_snapshot':
        compiler.metadata._closed(value,('path','identity','bytes','sha256'),'declared original NVML DLL')
        compiler.metadata._same(value['path'],'C:/Windows/System32/nvml.dll','declared original NVML path')
        compiler.metadata._binding(dict(path=value['path'],bytes=value['bytes'],sha256=value['sha256']))
        _require(0<value['bytes']<=4<<20,'Bounded declared original NVML DLL')
        _identity(value['identity'],value['bytes'])
    elif name=='target_gpu':
        compiler.metadata._closed(value,('gpu_name','gpu_uuid'),'declared GPU target')
        _require(type(value['gpu_name']) is str and 0<len(value['gpu_name'])<=256
            and all(c not in value['gpu_name'] for c in ('\x00','\r','\n'))
            and type(value['gpu_uuid']) is str
            and re.fullmatch(r'GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}',value['gpu_uuid']) is not None,
            'Typed declaration of GPU name and UUID')
    elif name=='external_material_context':
        compiler.metadata._closed(value,('schema','binding','declaration_only'),'external material context declaration')
        compiler.metadata._same(value['schema'],'e225_external_material_context_declaration_v1','material declaration schema')
        compiler.metadata._same(value['declaration_only'],True,'material context is a declaration only')
        bound=compiler.metadata._binding(value['binding'])
        _require(0<bound['bytes']<=1<<20 and bound['path'].endswith('.json'),
            'Bounded declared external material context')
    else:raise NativeReaderAdapterError('Unknown native input declaration')


def validate_operational_envelope(envelope,contract):
    compiler.metadata._closed(envelope,OPERATIONAL_ENVELOPE_KEYS,'current operational metadata envelope')
    expected=operational_envelope(contract)
    for name in OPERATIONAL_ENVELOPE_KEYS-set(NATIVE_INPUT_FIELDS)-{'current_preservation_baseline_binding'}:
        compiler.metadata._same(envelope[name],expected[name],'source-derived operational field '+name)
    for name in NATIVE_INPUT_FIELDS:_declaration(name,envelope[name])
    current=envelope['current_preservation_baseline_binding']
    if current is not None:
        compiler.metadata._binding(current)
        compiler.metadata._same(current['path'],compiler.ARTIFACT_NAMESPACE+'/preservation_baseline_v1.json',
            'Fixed current CPU preservation scope path')
        _require(0<current['bytes']<=4<<20,'Bounded current preservation scope declaration')
    # Declaration presence cannot be promoted to a live runtime/DLL/NVML/material observation.
    return dict(missing_native_input_fields=[name for name in NATIVE_INPUT_FIELDS if envelope[name] is None],
        present_native_input_declarations=[name for name in NATIVE_INPUT_FIELDS if envelope[name] is not None],
        physical_inputs_observed=False,native_configuration_fresh_verified=False,resource_ready=False)


def _current_baseline_join(bundle):
    """Explicit current CPU raw bytes, distinct from the original E226 baseline."""
    bound=bundle['operational_envelope']['current_preservation_baseline_binding']
    _require(type(bound) is dict,'Current CPU preservation binding must be present')
    compiler._raw(bundle['cpu_protocol_raw'],bundle['protocol_binding'],4<<20)
    cpu=compiler._json_review(bundle['cpu_protocol_raw'])
    _require(type(cpu) is dict and 'preservation_baseline_binding' in cpu,
        'Original current CPU protocol carries its preservation pointer')
    compiler.metadata._same(cpu['preservation_baseline_binding'],bound,
        'Current CPU protocol preservation pointer joins operational envelope')
    compiler._raw(bundle['current_preservation_baseline_raw'],bound,4<<20)
    baseline=compiler._json_review(bundle['current_preservation_baseline_raw'])
    compiler.metadata._closed(baseline,('protected_files','protected_snapshots',
        'mutable_workbench_before','formal_thesis_body'),'current CPU preservation original')
    rows=baseline['protected_snapshots']
    _require(type(rows) is list and rows,'Nonempty current bound historical scope')
    paths=[]
    for row in rows:
        compiler.metadata._closed(row,('binding','identity'),'current preservation snapshot')
        compiler.metadata._binding(row['binding'])
        compiler.metadata._closed(row['identity'],('device','inode','size','mtime_ns','ctime_ns'),
            'current preservation identity')
        _require(all(type(value) is int and value>=0 for value in row['identity'].values())
            and row['identity']['size']==row['binding']['bytes'],'Typed current snapshot size/identity join')
        paths.append(row['binding']['path'])
    _require(paths==sorted(set(paths)),'Sorted unique current historical scope')
    compiler.metadata._same(baseline['protected_files'],[r['binding'] for r in rows],
        'Current raw declarations join current physical metadata snapshots')
    compiler.metadata._same(baseline['formal_thesis_body'],dict(path='article/thesis_draft.md',bytes=88504,
        sha256='35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a'),
        'Preserved original formal thesis body')
    docs=baseline['mutable_workbench_before']
    _require(type(docs) is list and len(docs)==8,'Eight prior mutable documentation bindings only')
    for value in docs:compiler.metadata._binding(value)
    derived=preservation_scope.verify_scope(cpu,baseline)
    _require(type(derived) is dict and derived.get('derived_scope_current_verified') is True
        and type(derived.get('current_preservation_scope_files')) is int
        and derived['current_preservation_scope_files']==len(rows),
        'Current raw-bound scope is derived from its exact previous closed archive')
    return dict(current_preservation_baseline_CPU_raw_join_verified=True,
        current_preservation_baseline_binding=copy.deepcopy(bound),current_preservation_scope_files=len(rows),
        derived_scope_current_verified=True,
        current_preservation_scope_is_CPU_metadata_only=True)


def validate_producer_evidence_descriptor(descriptor):
    compiler.metadata._closed(descriptor,PRODUCER_EVIDENCE_KEYS,'current reader evidence descriptor')
    for name,filename in EVIDENCE_FILENAMES.items():
        bound=compiler.metadata._binding(descriptor[name])
        compiler.metadata._same(bound['path'],compiler.ARTIFACT_NAMESPACE+'/'+filename,'current reader evidence path')
        _require(bound['bytes']>0,'Nonempty current reader evidence')
    return copy.deepcopy(descriptor)


def validate_reader_metadata(bundle,*,reader_role,payloads,bindings):
    compiler.metadata._closed(bundle,BUNDLE_KEYS,'explicit current reader metadata bundle')
    _require(type(reader_role) is str and reader_role in READER_ROLES,'Closed current reader role')
    contract=bundle['current_contract']
    compiler.validate_protocol(contract,payloads=payloads,bindings=bindings)
    expected=contract['current_canonical_bindings'][READER_ROLES[reader_role]]
    compiler.metadata._same(bundle['reader_source_binding'],expected,'current reader source binding')
    path=expected['path']
    _require(path in payloads and path in bindings and type(payloads[path]) is bytes
        and hashlib.sha256(payloads[path]).hexdigest()==expected['sha256']
        and len(payloads[path])==expected['bytes'],'Current reader explicit raw bytes')
    proof=compiler.verify_saved_controls(contract,bundle['control_receipt'],bundle['marker_raw'],bundle['stderr_raw'],
        raw_stdout=bundle['stdout_raw'],protocol_binding=bundle['protocol_binding'],
        log_binding=bundle['stderr_binding'],stdout_binding=bundle['stdout_binding'],
        marker_binding=bundle['marker_binding'],source_review=bundle['source_review_raw'],
        source_review_binding=bundle['source_review_binding'],payloads=payloads,bindings=bindings)
    _require(proof.get('status')=='CURRENT_PROTOCOL_AND_FRESH_CPU_PROOF_VALID'
        and proof.get('current_controls_verified') is True
        and proof.get('current_complete_CPU_controls_verified') is True
        and proof.get('native_protocol_producer_ready') is True
        and type(proof.get('current_fresh_cases')) is int and proof['current_fresh_cases']==compiler.EXPECTED_CURRENT_TESTS
        and type(proof.get('retained_cases_counted')) is int and proof['retained_cases_counted']==0
        and all(proof.get(name) is False for name in ('can_launch','capability_issued','native_authority_issued',
            'current_native_activation','actor_loader_compatible')),'Positive current CPU proof only')
    inputs=validate_operational_envelope(bundle['operational_envelope'],contract)
    current_baseline=_current_baseline_join(bundle)
    delta=contract['integration_delta']
    _require(delta['native_protocol_producer_ready'] is True
        and delta['native_protocol_producer_source_evidence']['source_delegation_checked'] is True,
        'Bound current CPU producer implementation remains present')
    _require(delta['original_shell_DLL_runtime_material_gates_must_remain'] is True
        and delta['new_CPU_protocol_does_not_replace_original_native_raw_gates'] is True,
        'Original native fresh gates remain mandatory')
    return dict(schema=SCHEMA,status='CURRENT_READER_METADATA_VALID_STAGED',reader_role=reader_role,
        reader_source_binding=copy.deepcopy(expected),current_reader_proof_valid=True,source_catalog_verified=True,
        current_controls_verified=True,current_complete_CPU_controls_verified=True,
        current_fresh_cases=compiler.EXPECTED_CURRENT_TESTS,retained_cases_counted=0,
        current_contract_sha256=compiler.canonical_contract_sha256(contract),metadata_only=True,
        remaining_fresh_checks=[row['kind'] for row in delta['preserved_fresh_gate_source_anchors']],
        native_protocol_producer_ready=True,actor_loader_compatible=False,
        native_authority_issued=False,capability_issued=False,can_launch=False,current_native_activation=False,
        physical_resource_release_certified=False,current_adapter_controls_cover_complete_native_50=False,
        complete_live_call_graph_verified=False,framework_stdlib_DLL_ABI_verified=False,
        scientific_completion=False,full_gradient_scientific_completions='0/2',training_admission='NO_GO',
        **current_baseline,**inputs)


def describe():
    return dict(schema=SCHEMA,status='DESCRIBE_ONLY_NO_IO',supported_reader_roles=sorted(READER_ROLES),
        expected_current_CPU_tests=compiler.EXPECTED_CURRENT_TESTS,
        native_protocol_producer_ready=True,current_complete_CPU_controls_verified=False,
        native_authority_issued=False,capability_issued=False,can_launch=False,
        process_launches=0,native_jobs_created=0,model_calls=0,gpu_queries=0,
        source_functions_executed=False,arrays_decoded=False,checkpoint_payload_read=False,
        sealed_outputs_read=False,scientific_completion=False,training_admission='NO_GO')
