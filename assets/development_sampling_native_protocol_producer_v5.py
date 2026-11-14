"""Bounded native protocol production. No process, DLL load, model or array decode.

Prelaunch raw file observations and runtime declarations are distinct from the
owned worker's future NVML, material, debug and ABI checks. Default is no IO.
"""
from pathlib import Path
import copy
import hashlib
import json
import os
import stat
import sys
from assets import development_sampling_current_native_protocol_v9 as compiler
from assets import development_sampling_native_reader_adapter_v7 as adapter
from assets import development_sampling_cpu_runtime_v1 as runtime
from assets import development_sampling_full_material_v2 as material

ROOT=Path(__file__).absolute().parents[1]
CPU_NAMESPACE='logs/e237_native_entry_wiring_cpu_r2_20261012'
NATIVE_NAMESPACE='logs/e237_native_entry_candidate_20261012'
OUT=ROOT/CPU_NAMESPACE
SCHEMA='e237_native_protocol_producer_v5'
PREFLIGHT_SCHEMA='e237_prelaunch_raw_inputs_v5'
TEMPLATE_PATH='logs/e215_observed_model_init_20261012/protocol_v1.json'
TEMPLATE_BINDING=dict(path=TEMPLATE_PATH,bytes=59813,sha256='91007fe6369ea361f9a7e1dc6ff6c4c5dd4ba12b7c5c0a8f225663d153d53411')
SHELL=r'C:\Windows\System32\cmd.exe'
DEBUG_DIRECTORY=r'C:\Windows\System32'
DLL_PATH='C:/Windows/System32/nvml.dll'
EXTERNAL_SCHEMA='e225_external_material_context_declaration_v1'
EXPECTED_KEYS={'runtime_snapshot','stdlib_shell_source_snapshot','gpu_target_snapshot','target_gpu','material_profile'}
ORIGINAL_BASELINE_BINDING=dict(path='logs/e226_native_protocol_producer_cpu_20261012/preservation_baseline_v1.json',
    bytes=390909,sha256='a0d6b088b0654e69bec0e761fd10c1a13e8e2dc802e4a15dc0c09df110875be3')
ORIGINAL_FIELDS=('directory_policy','source_closure_policy','identity_pass_scope','query_access',
    'fresh_process_parent_query','cpu_runtime_profile_retains_fixture_label',
    'framework_and_dll_abi_closure_claimed','stdlib_shell_source_is_framework_abi_closure',
    'target_metadata_is_authority','parent_event_gate_before_continue','worker_helpers_only_wait_never_admit',
    'original_runtime_worker_creation_flags','requested_debug_worker_creation_flags',
    'effective_worker_creation_flags_independently_measured','original_parent_seal_reservation_bytes',
    'tensor_hash_callback_policy','diagnostic_fastpath_connected','export_candidate_v2_adopted',
    'identity_candidate_v2_adopted','independent_old_phase_timings_removed','original_operations_and_hashes_preserved',
    'phase_replacements','phase_plan_binding','source_peer_review_required','old_failures_preserved')
DEFERRED_CHECKS=('original_worker_NVML_query_and_shutdown','original_owner_full_material_raw_capture_and_rechecks',
    'original_process_runtime_and_shell_recheck','native_GetSystemDirectoryW_and_debug_configuration',
    'kernel32_ntdll_psapi_and_framework_ABI')


def require(value,message):
    if not value:raise ValueError(message)


def encoded(value):return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
def binding(path,raw):return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def _plain(path,directory=False):
    path=Path(path).absolute()
    for member in (*reversed(path.parents),path):
        info=member.lstat()
        require(not stat.S_ISLNK(info.st_mode) and not getattr(info,'st_file_attributes',0)&0x400,'Plain producer path ancestry')
    require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode),'Plain expected producer file/directory')
    return dict(device=info.st_dev,inode=info.st_ino,size=info.st_size,mtime_ns=info.st_mtime_ns,ctime_ns=info.st_ctime_ns)


def read_bound(path,maximum):
    before=_plain(path)
    require(type(maximum) is int and 0<before['size']<=maximum,'Explicit bounded raw prerequisite')
    with Path(path).open('rb') as stream:
        require(_identity(os.fstat(stream.fileno()))==before,'Original prerequisite opened identity')
        raw=stream.read(maximum+1)
        require(_identity(os.fstat(stream.fileno()))==before,'Original prerequisite stable handle')
    require(_plain(path)==before and len(raw)==before['size'],'Original prerequisite stable path')
    return raw,before


def _identity(info):return dict(device=info.st_dev,inode=info.st_ino,size=info.st_size,mtime_ns=info.st_mtime_ns,ctime_ns=info.st_ctime_ns)


def _partial_value(value):
    if type(value) is bytes:return dict(bytes=len(value),sha256=hashlib.sha256(value).hexdigest(),raw_bytes_saved=False)
    if type(value) in (tuple,list):return [_partial_value(item) for item in value]
    if type(value) is dict:return {key:_partial_value(item) for key,item in value.items()}
    return copy.deepcopy(value)


def _identity_shape(value,*,directory=False):
    compiler.metadata._closed(value,('device','inode','size','mtime_ns','ctime_ns'),'producer physical identity')
    require(all(type(v) is int and (v>=0 if k=='size' else v>0) for k,v in value.items()),'Typed producer identity')


def template(raw,bound):
    compiler.metadata._same(bound,TEMPLATE_BINDING,'Original failed native template binding')
    require(type(raw) is bytes and binding(TEMPLATE_PATH,raw)==bound,'Original explicit native template bytes')
    value=compiler._json_review(raw)
    require(type(value) is dict and all(k in value for k in ORIGINAL_FIELDS),'Original field source template')
    return value


def expected_configuration(template_raw,template_binding):
    value=template(template_raw,template_binding)
    return dict(runtime_snapshot=copy.deepcopy(value['runtime_snapshot']),
        stdlib_shell_source_snapshot=copy.deepcopy(value['stdlib_shell_source_snapshot']),
        gpu_target_snapshot=copy.deepcopy(value['gpu_target_snapshot']),target_gpu=copy.deepcopy(value['target_gpu']),
        material_profile=material.trusted_profile())


def material_stat(profile):
    """Only file identity/presence/size declarations. No material file is opened."""
    material.validate_profile(profile);rows=[]
    for item in profile['materials']:
        try:
            identity=_plain(ROOT/item['path']);exists=True;error=None
        except OSError as exc:
            identity=None;exists=False;error=type(exc).__name__
        rows.append(dict(role=item['role'],path=item['path'],exists=exists,identity=identity,
            size_matches=exists and identity['size']==item['bytes'],raw_hash_checked=False,error_type=error))
    return rows


def capture_prelaunch_inputs(expected_configuration,*,check,environment,read_bound=None,
        runtime_capture=None,observe_directory=None,material_stat=None):
    compiler.metadata._closed(expected_configuration,EXPECTED_KEYS,'expected prelaunch configuration')
    require(callable(check) and type(environment) is dict,'Explicit CPU observer and environment')
    material.validate_profile(expected_configuration['material_profile'])
    read_file=globals()['read_bound'] if read_bound is None else read_bound
    capture_runtime=runtime.capture_runtime if runtime_capture is None else runtime_capture
    directory=(lambda path:_plain(path,directory=True)) if observe_directory is None else observe_directory
    stat_material=globals()['material_stat'] if material_stat is None else material_stat
    require(all(callable(x) for x in (read_file,capture_runtime,directory,stat_material)),'Explicit bounded IO providers')
    partial={};origin='REAL_DEFAULT_IO' if all(x is None for x in (read_bound,runtime_capture,observe_directory,material_stat)) else 'SCRIPTED_EXPLICIT_IO_PROVIDERS'
    def action(name,operation):
        check();value=operation();partial[name]=_partial_value(value);check();return value
    try:
        snap=action('runtime_snapshot',lambda:capture_runtime(expected_configuration['runtime_snapshot']['profile']))
        compiler.metadata._same(snap,expected_configuration['runtime_snapshot'],'Fresh eight-file original runtime raw custody')
        observed=environment.get('COMSPEC')
        require(type(observed) is str and observed.replace('/','\\').casefold()==SHELL.casefold(),'Observed parent System32 COMSPEC')
        debug=action('debug_directory_identity',lambda:directory(DEBUG_DIRECTORY));_identity_shape(debug,directory=True)
        old=expected_configuration['stdlib_shell_source_snapshot']
        raw,identity=action('shell_read',lambda:read_file(Path(old['binding']['path']),1<<20))
        shell=dict(binding=binding(old['binding']['path'],raw),identity=identity)
        compiler.metadata._same(shell,old,'Fresh original stdlib shell raw and identity')
        old=expected_configuration['gpu_target_snapshot']
        compiler.metadata._same(old['path'],DLL_PATH,'Fixed original NVML file path')
        raw,identity=action('nvml_file_read',lambda:read_file(Path(DLL_PATH),4<<20))
        dll=dict(path=DLL_PATH,identity=identity,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        compiler.metadata._same(dll,old,'Fresh original NVML raw file only')
        rows=action('material_stat_declarations',lambda:stat_material(expected_configuration['material_profile']))
        value=dict(schema=PREFLIGHT_SCHEMA,status='CURRENT_PRELAUNCH_RAW_FILES_CAPTURED',origin=origin,
            runtime_snapshot=snap,closed_shell_environment={'COMSPEC':SHELL},observed_parent_comspec=observed,
            declared_child_comspec=SHELL,debug_system_directory=DEBUG_DIRECTORY,debug_directory_identity=debug,
            stdlib_shell_source_snapshot=shell,gpu_target_snapshot=dll,
            target_gpu=copy.deepcopy(expected_configuration['target_gpu']),target_policy_only=True,
            material_profile=copy.deepcopy(expected_configuration['material_profile']),material_stat_declarations=rows,
            raw_file_observations_current=True,runtime_raw_custody_current_verified=True,
            parent_env_and_child_declaration_are_distinct=True,native_GetSystemDirectoryW_observed=False,
            target_gpu_freshly_queried=False,material_raw_payload_read=False,arrays_decoded=False,
            physical_inputs_observed=False,resource_ready=False,native_authority_issued=False,gpu_queries=0,model_calls=0,
            original_configuration_sha256=hashlib.sha256(encoded(expected_configuration)).hexdigest(),deferred_checks=list(DEFERRED_CHECKS))
        validate_preflight(value,expected_configuration);return value
    except BaseException as error:
        try:error.prelaunch_partial=dict(returned_before_veto=copy.deepcopy(partial),origin=origin,
            physical_inputs_observed=False,resource_ready=False,original_error_type=type(error).__name__)
        except BaseException:pass
        raise


def validate_preflight(value,expected):
    compiler.metadata._closed(expected,EXPECTED_KEYS,'expected configuration')
    fixed=dict(schema=PREFLIGHT_SCHEMA,status='CURRENT_PRELAUNCH_RAW_FILES_CAPTURED',
        closed_shell_environment={'COMSPEC':SHELL},declared_child_comspec=SHELL,debug_system_directory=DEBUG_DIRECTORY,
        target_policy_only=True,raw_file_observations_current=True,runtime_raw_custody_current_verified=True,
        parent_env_and_child_declaration_are_distinct=True,native_GetSystemDirectoryW_observed=False,
        target_gpu_freshly_queried=False,material_raw_payload_read=False,arrays_decoded=False,physical_inputs_observed=False,
        resource_ready=False,native_authority_issued=False,gpu_queries=0,model_calls=0,
        original_configuration_sha256=hashlib.sha256(encoded(expected)).hexdigest(),deferred_checks=list(DEFERRED_CHECKS))
    compiler.metadata._closed(value,set(fixed)|{'origin','observed_parent_comspec','runtime_snapshot',
        'debug_directory_identity','stdlib_shell_source_snapshot','gpu_target_snapshot','target_gpu','material_profile','material_stat_declarations'},'captured prelaunch input receipt')
    for key,item in fixed.items():compiler.metadata._same(value[key],item,'Captured bounded declaration '+key)
    require(value['origin'] in ('REAL_DEFAULT_IO','SCRIPTED_EXPLICIT_IO_PROVIDERS'),'Declared IO provenance')
    require(type(value['observed_parent_comspec']) is str and value['observed_parent_comspec'].replace('/','\\').casefold()==SHELL.casefold(),'Current parent shell path observation')
    _identity_shape(value['debug_directory_identity'],directory=True)
    for key in ('runtime_snapshot','stdlib_shell_source_snapshot','gpu_target_snapshot','target_gpu','material_profile'):
        compiler.metadata._same(value[key],expected[key],'Original bound input '+key)
    material.validate_profile(value['material_profile'])
    rows=value['material_stat_declarations'];require(type(rows) is list and len(rows)==16,'Sixteen stat-only material declarations')
    for row,item in zip(rows,expected['material_profile']['materials']):
        compiler.metadata._closed(row,('role','path','exists','identity','size_matches','raw_hash_checked','error_type'),'stat-only material row')
        require(row['role']==item['role'] and row['path']==item['path'] and type(row['exists']) is bool
            and type(row['size_matches']) is bool and row['raw_hash_checked'] is False,'Fixed material stat role/provenance')
        if row['exists']:
            _identity_shape(row['identity']);require(row['size_matches'] is (row['identity']['size']==item['bytes']) and row['error_type'] is None,'Current material size declaration')
        else:require(row['identity'] is None and row['size_matches'] is False and type(row['error_type']) is str,'Missing material remains explicit')
    return dict(status='VALID_STAGED_PRELAUNCH_INPUTS',native_authority_issued=False,can_launch=False)


def build_staged_protocol(bundle,preflight,*,payloads,bindings,template_raw,template_binding,
        preservation_baseline_binding,current_preservation_baseline_binding,
        material_declaration_binding,control_interpreter,control_receipt_binding):
    old=template(template_raw,template_binding);expected=expected_configuration(template_raw,template_binding)
    validate_preflight(preflight,expected)
    contract=bundle['current_contract']
    for row in (preservation_baseline_binding,current_preservation_baseline_binding,
        material_declaration_binding,control_interpreter,control_receipt_binding):compiler.metadata._binding(row)
    compiler.metadata._same(preservation_baseline_binding,ORIGINAL_BASELINE_BINDING,
        'Original fixed E226 baseline remains the frozen bridge input')
    require(current_preservation_baseline_binding['path']==CPU_NAMESPACE+'/preservation_baseline_v1.json'
        and material_declaration_binding['path']==CPU_NAMESPACE+'/material_declaration_v1.json'
        and control_interpreter['path']=='.venv/Scripts/python.exe'
        and control_receipt_binding['path']==CPU_NAMESPACE+'/control_receipt_v1.json','Fixed staging configuration bindings')
    envelope=adapter.operational_envelope(contract)
    envelope['current_preservation_baseline_binding']=copy.deepcopy(current_preservation_baseline_binding)
    for key in ('closed_shell_environment','debug_system_directory','stdlib_shell_source_snapshot','gpu_target_snapshot','target_gpu'):
        envelope[key]=copy.deepcopy(preflight[key])
    envelope['external_material_context']=dict(schema=EXTERNAL_SCHEMA,binding=copy.deepcopy(material_declaration_binding),declaration_only=True)
    proof_bundle=copy.deepcopy(bundle);proof_bundle['operational_envelope']=envelope
    proof_bundle['reader_source_binding']=contract['current_canonical_bindings']['driver']
    checked=adapter.validate_reader_metadata(proof_bundle,reader_role='outer_run',payloads=payloads,bindings=bindings)
    require(checked['current_complete_CPU_controls_verified'] is True and checked['native_protocol_producer_ready'] is True
        and checked['can_launch'] is False,'Current complete fifty-four CPU proof before production')
    evidence=dict(protocol_binding=bundle['protocol_binding'],control_receipt_binding=copy.deepcopy(control_receipt_binding),
        marker_binding=bundle['marker_binding'],stderr_binding=bundle['stderr_binding'],stdout_binding=bundle['stdout_binding'],source_review_binding=bundle['source_review_binding'])
    adapter.validate_producer_evidence_descriptor(evidence)
    value={key:copy.deepcopy(old[key]) for key in ORIGINAL_FIELDS}
    value.update(copy.deepcopy(envelope));value.update(control_interpreter=copy.deepcopy(control_interpreter),
        preservation_baseline_binding=copy.deepcopy(preservation_baseline_binding),control_tests=54,fresh_control_tests=54,
        retained_control_tests=0,fresh_control_cases=copy.deepcopy(contract['control_contract']['cases']),
        control_attempts_allowed=1,native_parent_attempts_allowed=1,native_worker_attempts_allowed=1,
        native_execution_authorized=False,native_protocol_producer_ready=True,activation_pending=True,
        live_registration_verified=False,current_complete_CPU_controls_verified=True,
        current_adapter_controls_cover_complete_native_50=False,physical_inputs_observed=False,
        native_configuration_fresh_verified=False,resource_ready=False,producer_inputs_synthetic=preflight['origin']!='REAL_DEFAULT_IO',
        deferred_runtime_checks=list(DEFERRED_CHECKS),current_reader_descriptor=dict(current_reader_contract=copy.deepcopy(contract),
        reader_evidence=evidence,operational_envelope=envelope))
    return value


def _load(name):
    raw,unused=read_bound(OUT/name,4<<20);return compiler._json_review(raw),binding(CPU_NAMESPACE+'/'+name,raw)


def _saved_bundle(protocol,plan,control):
    require(control.get('native_protocol_producer_ready') is True
        and control.get('current_adapter_controls_cover_complete_native_50') is False,
        'Original producer readiness and unclaimed physical native completion')
    require(control['status']=='PASS' and all(type(control[k]) is int and control[k]==v for k,v in
        (('tests',54),('fresh_tests',54),('retained_tests',0),('control_attempts',1),('failures',0),('errors',0),('skipped',0))), 'Current actual saved fifty-four counts')
    require(control['exact_named_headers'] is True and control['case_facts_match_named_methods'] is True
        and set(control['case_facts'])=={n.split(' ',1)[0] for n in protocol['control_cases']},'Current saved fifty-four facts')
    compiler.metadata._same(control['current_contract_sha256'],plan['current_contract_sha256'],'Actual current source hash')
    compiler.metadata._same(control['sources'],plan['current_native_contract']['sources'],'Actual current source binding rows')
    obs_keys={'actual_native_jobs':'native_jobs_created','actual_native_processes':'native_process_launches',
        'actual_gpu_queries':'gpu_queries','model_calls':'model_calls','optimizer_updates':'optimizer_updates',
        'issued_live_capabilities':'issued_live_capabilities','arrays_decoded':'arrays_decoded','torch_imported':'torch_imported',
        'checkpoint_payload_read':'checkpoint_read','sealed_outputs_read':'sealed_outputs_read','native_authority':'actual_authority','can_launch':'can_launch'}
    obs={k:control[v] for k,v in obs_keys.items()};compiler.metadata._same(obs,compiler.OBSERVATIONS,'Actual original zero observations')
    pieces={}
    for k,n in (('marker','controls_consumed_v1.json'),('stderr','controls_stderr_v1.txt'),('stdout','controls_stdout_v1.txt'),('peer','source_peer_review_v1.json')):
        raw,unused=read_bound(OUT/n,512<<10 if k=='peer' else 128<<10);pieces[k]=(raw,binding(CPU_NAMESPACE+'/'+n,raw))
    cpu_raw,unused=read_bound(OUT/'protocol_v1.json',4<<20)
    proto=binding(CPU_NAMESPACE+'/protocol_v1.json',cpu_raw)
    compiler.metadata._same(compiler._json_review(cpu_raw),protocol,'Original current CPU protocol raw')
    current_baseline=protocol['preservation_baseline_binding'];compiler.metadata._binding(current_baseline)
    compiler.metadata._same(current_baseline['path'],CPU_NAMESPACE+'/preservation_baseline_v1.json',
        'Current CPU preservation original path')
    current_baseline_raw,unused=read_bound(ROOT/current_baseline['path'],4<<20)
    compiler.metadata._same(binding(current_baseline['path'],current_baseline_raw),current_baseline,
        'Fresh current CPU preservation original raw and SHA')
    for key,bound in (('protocol_binding',proto),('raw_log_binding',pieces['stderr'][1]),('raw_stdout_binding',pieces['stdout'][1]),('control_marker_binding',pieces['marker'][1]),('source_review_binding',pieces['peer'][1])):
        compiler.metadata._same(control[key],bound,'Actual original proof pointer '+key)
    receipt=dict(schema=compiler.RECEIPT_SCHEMA,status=control['status'],tests=control['tests'],fresh_tests=control['fresh_tests'],retained_tests=control['retained_tests'],
        failures=control['failures'],errors=control['errors'],skipped=control['skipped'],control_attempts=control['control_attempts'],
        protocol_binding=proto,contract_sha256=control['current_contract_sha256'],sources=control['sources'],
        log_binding=pieces['stderr'][1],stdout_binding=pieces['stdout'][1],marker_binding=pieces['marker'][1],source_review_binding=pieces['peer'][1],observations=obs)
    bundle=dict(current_contract=plan['current_native_contract'],control_receipt=receipt,marker_raw=pieces['marker'][0],
        stderr_raw=pieces['stderr'][0],stdout_raw=pieces['stdout'][0],protocol_binding=proto,stderr_binding=pieces['stderr'][1],
        stdout_binding=pieces['stdout'][1],marker_binding=pieces['marker'][1],source_review_raw=pieces['peer'][0],
        source_review_binding=pieces['peer'][1],operational_envelope=plan['operational_envelope'],
        reader_source_binding=plan['current_native_contract']['current_canonical_bindings']['driver'],
        cpu_protocol_raw=cpu_raw,current_preservation_baseline_raw=current_baseline_raw)
    return bundle


def _publish(name,value):
    require(name in ('staged_native_protocol_v1.json','stage_protocol_consumed_v1.json'),'Closed stage output name')
    from assets import development_sampling_export_size_v2 as export
    raw=encoded(value);require(len(raw)<=4<<20 and export.export_bytes(OUT)+len(raw)+(1<<20)<=32<<20,'Original CPU staging export reserve')
    with (OUT/name).open('xb') as stream:
        require(stream.write(raw)==len(raw),'Complete exclusive stage output');stream.flush();os.fsync(stream.fileno())
    return binding(CPU_NAMESPACE+'/'+name,raw)


def stage_protocol():
    for name in ('stage_protocol_consumed_v1.json','staged_native_protocol_v1.json'):
        try:(OUT/name).lstat()
        except FileNotFoundError:pass
        else:raise ValueError('One exclusive native protocol staging attempt')
    protocol,proto=_load('protocol_v1.json');plan,plan_binding=_load('integration_plan_v1.json')
    compiler.metadata._same(protocol['integration_plan_binding'],plan_binding,'Current frozen stage plan')
    control,control_binding=_load('control_receipt_v1.json');preflight,pb=_load('prelaunch_inputs_v1.json')
    compiler.metadata._same(protocol['prelaunch_inputs_binding'],pb,'Frozen prelaunch evidence')
    declaration,mb=_load('material_declaration_v1.json')
    compiler.metadata._same(protocol['material_declaration_binding'],mb,'Frozen material declaration')
    require(declaration==dict(schema='e237_material_profile_declaration_v1',profile=material.trusted_profile(),
        stat_declarations=preflight['material_stat_declarations'],declaration_only=True,raw_payload_read=False),'Only metadata material declaration')
    require(preflight['origin']=='REAL_DEFAULT_IO','Saved real IO capture before staged publication')
    _publish('stage_protocol_consumed_v1.json',dict(attempt=1,automatic_retries=0,protocol_binding=proto,staging_only=True))
    raw_template,unused=read_bound(ROOT/TEMPLATE_PATH,128<<10)
    payloads={};bindings={}
    for row in protocol['frozen_probe_sources']:
        b=row['binding'];raw,identity=read_bound(ROOT/b['path'],1<<20) if b['bytes'] else (b'',_plain(ROOT/b['path']))
        require(binding(b['path'],raw)==b and identity==row['identity'],'Fresh selected stage source bytes and identity')
        payloads[b['path']]=raw;bindings[b['path']]=b
    bundle=_saved_bundle(protocol,plan,control)
    staged=build_staged_protocol(bundle,preflight,payloads=payloads,bindings=bindings,template_raw=raw_template,
        template_binding=TEMPLATE_BINDING,preservation_baseline_binding=copy.deepcopy(ORIGINAL_BASELINE_BINDING),
        current_preservation_baseline_binding=protocol['preservation_baseline_binding'],
        material_declaration_binding=mb,control_interpreter=protocol['control_interpreter'],control_receipt_binding=control_binding)
    adapter.validate_producer_evidence_descriptor(staged['current_reader_descriptor']['reader_evidence'])
    from assets import development_sampling_native_model_init_bootstrap_v19 as boot
    from assets import probe_development_sampling_native_model_init_v19 as outer
    results={}
    for role in adapter.READER_ROLES:
        module=boot if role in ('bootstrap_load','worker_registration') else outer
        results[role]=module._read_current_reader_metadata(staged,reader_role=role)
    require(all(r['current_complete_CPU_controls_verified'] is True and r['can_launch'] is False
        and r['current_preservation_baseline_CPU_raw_join_verified'] is True for r in results.values()),
        'Four actual current CPU reader bodies rejoin emitted current preservation original')
    try:(ROOT/NATIVE_NAMESPACE).lstat()
    except FileNotFoundError:pass
    else:raise ValueError('No native namespace may be created by staging')
    saved=_publish('staged_native_protocol_v1.json',staged)
    return dict(status='PREPARED_CURRENT_NATIVE_PROTOCOL_STAGED',protocol_binding=saved,reader_results=results,
        native_protocol_producer_ready=True,native_execution_authorized=False,native_calls=0,gpu_queries=0,model_calls=0,
        resource_ready=False,physical_inputs_observed=False,can_launch=False)


def describe():return dict(status='DESCRIBE_ONLY_NO_IO',schema=SCHEMA,native_calls=0,gpu_queries=0,model_calls=0,can_launch=False)


def main():
    if sys.argv[1:] not in ([],['--describe']):return 2
    print(json.dumps(describe(),sort_keys=True));return 0


if __name__=='__main__':raise SystemExit(main())
