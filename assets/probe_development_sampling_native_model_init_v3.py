"""One E201 native E9 initialization and owned cleanup, with zero model forwards.

Only the explicit, reviewed, once-consumed entry launches a native diagnostic.
No resource token, metadata dictionary or saved PASS grants model authority.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
import ast
import stat

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e201_native_model_init_20261011'
PREVIOUS = ROOT / 'logs/e200_native_model_init_v2_20261011'
ORIGINAL = PREVIOUS
NEW = [
    'assets/development_sampling_native_model_init_bootstrap_v3.py',
    'assets/development_sampling_native_model_init_parent_v3.py',
    'assets/development_sampling_native_model_init_worker_v3.py',
    'assets/development_sampling_model_init_admission_v3.py',
    'assets/development_sampling_actual_model_monitor_v3.py',
    'assets/development_sampling_native_gpu_target_v3.py',
    'assets/development_sampling_inference_source_loader_v4.py',
    'assets/development_sampling_source_bound_model_init_backend_v3.py',
    'assets/probe_development_sampling_native_model_init_v3.py',
    'assets/development_sampling_identity_pass_v1.py',
    'tests/regression/development_sampling_model_init_progress_v1_checks.py']

DOCS = ['paper-workbench/' + name for name in ('tasks.md','claims.md','figures.md',
    'experiments.md','decisions.md','records/README.md','DASHBOARD.md')]
TEST_MODULES = ['tests.regression.development_sampling_model_init_progress_v1_checks']
# Fixed fresh case names are populated from the reviewed new test source before freeze.
FRESH_CONTROL_CASES = [name+' (tests.regression.development_sampling_model_init_progress_v1_checks.ModelInitProgressChecks)'
    for name in (
        'test_backend_scientific_initializer_is_exact_after_explicit_phase_removal',
        'test_material_capture_and_rechecks_use_original_native_phase',
        'test_monitor_action_records_return_before_postcheck_without_changing_gate',
        'test_monitor_phase_rejects_forged_before_forwarding',
        'test_original_cleanup_and_chain_have_only_declared_phase_adaptations',
        'test_phase_contract_is_fixed_bounded_and_observation_only')]
CONTROL_TESTS = 20 + len(FRESH_CONTROL_CASES)
FAILED_CASE = 'test_initializer_ast_preserves_every_other_e9_loading_and_bank_operation (tests.regression.development_sampling_model_init_backend_v1_checks.ModelInitBackendChecks)'
RETAINED_FILES = ['protocol_v1.json','source_peer_review_v1.json','control_receipt_v1.json',
                  'controls_stdout_v1.txt','controls_stderr_v1.txt','controls_consumed_v1.json',
                  'actual_outcome_v1.json','actual_independent_review_v1.json','final_receipt_v1.json']


def helpers():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from assets import probe_development_sampling_native_forced_stop_v1 as previous
    from assets import development_sampling_native_reference_support_v2 as support
    return previous, support


def binding(path):
    return helpers()[0].binding(path)


def load(name):
    return helpers()[1].read_json(OUT / name, max_bytes=4 << 20)


def publish(name, value):
    support = helpers()[1]
    raw = (support.canonical(value)+'\n').encode('utf8')
    support.require(len(raw) <= 4 << 20 and support.export_bytes(OUT)+len(raw)+support.SEAL_RESERVE
        <= support.CAPS['raw_export_bytes'], 'Original recursive export cap')
    with (OUT/name).open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    return binding(OUT/name)


def check_sources():
    previous, support = helpers()
    protocol = load('protocol_v1.json')
    for row in protocol['sources']:
        support.require(capture_source(row['binding']['path']) == row, 'Original exact source inode and raw bytes')
    previous.check_sources()
    check_retained_controls(protocol['retained_control_evidence'])
    support.require(binding(ROOT/'.venv/Scripts/python.exe') == protocol['control_interpreter'], 'Original control interpreter')
    return protocol


def check_retained_controls(expected=None):
    from assets import probe_development_sampling_native_model_init_v2 as original
    support=helpers()[1]
    old_protocol=original.check_sources()
    control=original.load('control_receipt_v1.json')
    peer=original.load('source_peer_review_v1.json')
    support.require(control['status']=='PASS' and control['tests']==20
        and all(type(control[k]) is int and control[k]==0 for k in ('failures','errors','skipped',
            'actual_native_jobs','actual_gpu_launches','model_calls','optimizer_updates'))
        and type(control['fresh_tests']) is int and control['fresh_tests']==1
        and type(control['retained_tests']) is int and control['retained_tests']==19
        and control['original_suite_status']=='FAIL' and control['scientific_arrays_decoded'] is False,
        'Original nineteen passing cases and the one saved correction, preserving the original suite FAIL')
    support.require(control['sources']==peer['sources']==old_protocol['sources'] and peer['status']=='PASS'
        and peer['protocol_binding']==control['protocol_binding']==binding(ORIGINAL/'protocol_v1.json'), 'Original source/control binding')
    marker=original.load('controls_consumed_v1.json')
    support.require(marker==dict(attempt=1,automatic_retries=0,protocol_binding=binding(ORIGINAL/'protocol_v1.json'))
        and type(marker['attempt']) is int and type(marker['automatic_retries']) is int
        and control['control_marker_binding']==binding(ORIGINAL/'controls_consumed_v1.json'),
        'Original unique control marker raw and protocol join')
    fresh=support.read_json(ORIGINAL/'controls_stdout_v1.txt')
    support.require(fresh['status']=='PASS' and type(fresh['tests']) is int and fresh['tests']==1
        and all(type(fresh[k]) is int and fresh[k]==0 for k in ('failures','errors','skipped'))
        and fresh['elapsed_seconds']==control['elapsed_seconds']
        and control['fresh_stdout_binding']==binding(ORIGINAL/'controls_stdout_v1.txt')
        and control['fresh_stderr_binding']==binding(ORIGINAL/'controls_stderr_v1.txt'),
        'Exactly the original saved one-case correction and its raw logs')
    headers=[line for line in (ORIGINAL/'controls_stderr_v1.txt').read_text(encoding='utf8').splitlines()
             if line.startswith('test_') and ' ... ' in line]
    fresh_case=('test_original_bound_eval_and_readonly_encoder_are_inherited_with_observed_facts '
        '(tests.regression.development_sampling_model_init_eval_v2_checks.ModelInitEvalCorrectionChecks)')
    support.require(headers==[fresh_case+' ... ok'], 'Original unique correction header; never rerun')
    failed=original.check_retained_controls(old_protocol['retained_control_evidence'])
    support.require(control['retained_control_evidence']==failed, 'Original nineteen-case raw proof remains bound')
    actual=original.load('actual_outcome_v1.json'); archived=original.load('final_receipt_v1.json')
    support.require(actual['status']=='FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT'
        and actual['automatic_retries']==0 and actual['budget_extension'] is False
        and archived['status']=='COMPLETE_FAILED_NATIVE_MODEL_INIT_ATTEMPT_AND_DOCUMENTATION_ARCHIVE'
        and archived['actual_attempt_succeeded'] is False and archived['actual_failure_preserved'] is True
        and archived['native_outcome_binding']==binding(ORIGINAL/'actual_outcome_v1.json')
        and binding(ORIGINAL/'final_receipt_v1.json')['sha256']==
            '8432b17ae0842c44fc100d4de1ac044296b0742813dc5acca2d43f3942909f60',
        'Original actual deadline FAIL and final archive stay byte-bound, never grant a fresh permission')
    evidence=dict(case_count=20,fresh_case=fresh_case,original_suite_status='FAIL',
                  original_failure_evidence=failed,
                  artifact_bindings=[binding(ORIGINAL/name) for name in RETAINED_FILES])
    if expected is not None:
        support.require(evidence==expected,'Original retained control raw evidence')
    return evidence


def capture_source(name):
    support=helpers()[1]
    path=ROOT/name
    for member in (*reversed(path.parents),path):
        info=member.lstat()
        support.require(not stat.S_ISLNK(info.st_mode)
            and not getattr(info,'st_file_attributes',0)&0x400,'Plain captured source ancestry')
    support.require(stat.S_ISREG(info.st_mode) and 0 <= info.st_size <= 1 << 20
        and (info.st_size>0 or name=='utils/__init__.py'),'Only original utils initializer may be empty')
    identity=dict(device=info.st_dev,inode=info.st_ino,size=info.st_size,
                  mtime_ns=info.st_mtime_ns,ctime_ns=info.st_ctime_ns)
    bound=binding(path)
    after=path.lstat()
    support.require(identity==dict(device=after.st_dev,inode=after.st_ino,size=after.st_size,
        mtime_ns=after.st_mtime_ns,ctime_ns=after.st_ctime_ns),'Stable captured source identity')
    return dict(binding=bound,identity=identity)


def check_history():
    support = helpers()[1]
    rows = load('preservation_baseline_v1.json')['protected_files']
    for row in rows:
        support.require(binding(ROOT/row['path']) == row, 'Protected raw drift: '+row['path'])
    return dict(files=len(rows), bytes=sum(row['bytes'] for row in rows),
        raw_sha256_unchanged=True, scientific_arrays_decoded=False)


def checked_cleanup(facts):
    support = helpers()[1]
    support.require(type(facts) is dict and facts['job_empty'] is True
        and facts['failure_facts'] == facts['ledger_failure_facts'] == []
        and type(facts['job_close']) is dict and facts['job_close'].get('closed') is True
        and facts['job_close'].get('close_handle_checked') is True
        and type(facts['popen_close']) is dict
        and facts['popen_close'].get('physical_handle_closed') is True
        and facts['popen_close'].get('primary_failure') is None
        and facts['popen_close'].get('secondary_failures') == [],
        'Complete original Job and Popen physical cleanup facts')



def source_names(old_protocol):
    names = set(NEW) | {row['binding']['path'] for row in old_protocol['sources']}
    from assets import development_sampling_preprobe_v7 as historical
    names.update(historical.MODEL_SOURCE_HASHES)
    names.update('assets/'+name+'.py' for name in ('development_sampling_full_material_v2',
        'development_sampling_full_backend_v2','prepare_development_sampling_v1',
        'development_sampling_preprobe_v7'))
    pending=list(names)
    while pending:
        path=pending.pop()
        for node in ast.walk(ast.parse((ROOT/path).read_bytes())):
            dependencies=[]
            if isinstance(node,ast.ImportFrom):
                if node.module=='assets':
                    dependencies=['assets/'+item.name+'.py' for item in node.names]
                elif (node.module or '').startswith('assets.'):
                    dependencies=[node.module.replace('.','/')+'.py']
            elif isinstance(node,ast.Import):
                dependencies=[item.name.replace('.','/')+'.py' for item in node.names
                              if item.name.startswith('assets.')]
            for dependency in dependencies:
                if (ROOT/dependency).is_file() and dependency not in names:
                    names.add(dependency); pending.append(dependency)
    helpers()[1].require(len(names)<=128,'Closed bounded project source cluster')
    return sorted(names)


def prepare():
    unused,support=helpers()
    from assets import probe_development_sampling_native_model_init_v2 as previous
    support.require(not OUT.exists(),'Fresh E201 namespace only')
    old_final=previous.load('final_receipt_v1.json')
    support.require(binding(PREVIOUS/'final_receipt_v1.json')['sha256']==
        '8432b17ae0842c44fc100d4de1ac044296b0742813dc5acca2d43f3942909f60'
        and old_final['status']=='COMPLETE_FAILED_NATIVE_MODEL_INIT_ATTEMPT_AND_DOCUMENTATION_ARCHIVE',
        'Original E200 final archive, including original controls and actual FAIL')
    old_protocol=previous.check_sources()
    previous.check_history()
    retained=check_retained_controls()
    protected={row['path']:row for row in previous.load('preservation_baseline_v1.json')['protected_files']}
    for row in old_final['artifact_bindings']:
        support.require(binding(ROOT/row['path'])==row,'Original E200 artifacts')
    for row in old_final['documentation_bindings']:
        support.require(binding(ROOT/row['path'])==row,'Original E200 reviewed documents')
        if row['path'] not in DOCS: protected[row['path']]=row
    for path in PREVIOUS.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            row=binding(path); protected[row['path']]=row
    for row in old_protocol['sources']:
        protected[row['binding']['path']]=row['binding']
    original_protocol=support.read_json(ORIGINAL/'protocol_v1.json')
    for row in original_protocol['sources']:
        protected[row['binding']['path']]=row['binding']
    for path in ORIGINAL.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            row=binding(path); protected[row['path']]=row
    for row in previous.load('identity_pass_cpu_receipt_v1.json')['source_bindings']:
        support.require(binding(ROOT/row['path'])==row,'Original metadata prototype and CPU evidence source')
        protected[row['path']]=row
    from assets import development_sampling_full_material_v2 as material
    for row in material.trusted_profile()['materials']:
        bound=dict(path=row['path'],bytes=row['bytes'],sha256=row['sha256'])
        protected[row['path']]=bound
    for row in protected.values():
        support.require(binding(ROOT/row['path'])==row,'Protected original raw bytes')
    sources=[capture_source(name) for name in source_names(old_protocol)]
    from assets import development_sampling_cpu_runtime_v1 as runtime
    runtime_snapshot=runtime.capture_runtime(old_protocol['runtime_snapshot']['profile'])
    support.require(runtime_snapshot==old_protocol['runtime_snapshot'],
        'Original eight-file base runtime and declared four-field identities retained')
    from assets import development_sampling_native_gpu_target_v3 as target
    dll=Path(target.DLL_PATH); before=dll.stat()
    dll_raw=dll.read_bytes()
    support.require(target._identity(dll.stat())==target._identity(before)
        and len(dll_raw)==before.st_size and 0<len(dll_raw)<=4<<20,'Stable captured NVML raw DLL')
    dll_snapshot=dict(path=target.DLL_PATH,identity=target._identity(before),bytes=len(dll_raw),
                      sha256=hashlib.sha256(dll_raw).hexdigest())
    support.require(dll_snapshot==old_protocol['gpu_target_snapshot'],
        'Original raw NVML DLL and five-field snapshot retained')
    OUT.mkdir()
    publish('preservation_baseline_v1.json',dict(
        protected_files=sorted(protected.values(),key=lambda row:row['path']),
        mutable_workbench_before=[binding(ROOT/path) for path in DOCS],
        formal_thesis_body=old_final['formal_thesis_body']))
    publish('protocol_v1.json',dict(schema='e200_native_model_init_protocol_v1',sources=sources,
        caps=support.CAPS,diagnostic_caps=dict(wall_seconds=240,host_rss_bytes=4<<30,field_calls=0),
        outer_watchdog=dict(wall_seconds=270,host_rss_bytes=4<<30,poll_seconds=.01,cleanup_seconds=2),
        runtime_profile=runtime_snapshot['profile'],runtime_snapshot=runtime_snapshot,
        prior_e199_final_binding=old_protocol['prior_e199_final_binding'],
        prior_e200_final_binding=binding(PREVIOUS/'final_receipt_v1.json'),
        old_failures_preserved=True,prior_native_repeated=False,control_tests=CONTROL_TESTS,
        source_peer_review_required=True,control_interpreter=binding(ROOT/'.venv/Scripts/python.exe'),
        retained_control_evidence=retained,fresh_control_tests=len(FRESH_CONTROL_CASES),retained_control_tests=20,
        fresh_control_cases=FRESH_CONTROL_CASES,identity_pass_scope='CURRENT_PASS_ONLY',
        gpu_target_snapshot=dll_snapshot,
        target_gpu=dict(gpu_uuid='GPU-bc4f9c40-f506-4fe8-bb2f-ece2f24edb54',gpu_name='NVIDIA GeForce RTX 4070 SUPER'),
        target_metadata_is_authority=False,
        model_init=dict(stage_initial='TARGET_QUERY_ONLY',stage_model='MODEL_INIT_ONLY',field_calls=0,
            expires_from_original_owner_start_seconds=240,full_job_authority=False,
            reference_authority=False,scientific_journal_authority=False),
        cpu_runtime_profile_retains_fixture_label=True,framework_and_dll_abi_closure_claimed=False,
        control_attempts_allowed=1,native_parent_attempts_allowed=1,native_worker_attempts_allowed=1,
        original_parent_seal_reservation_bytes=support.SEAL_RESERVE,
        default_execution_changed=False,full_gradient_scientific_completions='0/2',training_admission='NO_GO'))
    return dict(status='PREPARED_NATIVE_MODEL_INIT',sources=len(sources),protected_files=len(protected),
                model_calls=0,checkpoint_deserialized=False,arrays_decoded=False)


def verify_parent_completion(parent):
    from assets import development_sampling_native_model_init_parent_v3 as module
    from assets import development_sampling_native_model_init_bootstrap_v3 as boot
    support=helpers()[1]
    protocol=check_sources()
    review=module.validate_model_init_completion(parent)
    context=parent['context']
    boot.validate_context(context,protocol)
    captures={}
    expected={'request_v1.json':parent['request_publication']['final_capture'],
              'worker_ready_v1.json':parent['worker_ready_capture'],
              'worker_done_v1.json':parent['worker_done_capture']}
    for name,saved in expected.items():
        raw,identity=boot.read_raw(OUT/name,2<<20)
        current=dict(value=boot.strict_json(raw),identity=identity,
            binding=dict(path=boot.NAMESPACE+'/'+name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
        support.require(current==saved,'Root independent original raw publication join: '+name)
        captures[name]=current
    support.require(captures['request_v1.json']['value']==context
        and captures['worker_done_v1.json']['value']['native_entry']['request_capture']==captures['request_v1.json'],
        'Root original worker request capture joins parent publication')
    review.update(root_independent_raw_captures=captures,
                  root_original_protocol_binding=binding(OUT/'protocol_v1.json'),actual_authority=False)
    return review


def capture_phase_progress(protocol):
    """Read original saved stderr after exit; partial observations grant nothing."""
    support=helpers()[1]
    from assets import development_sampling_native_model_init_bootstrap_v3 as boot
    path=OUT/'worker_stderr_v1.txt'
    contract=boot.phase_contract()
    try: path.lstat()
    except FileNotFoundError:
        return dict(status='UNOBSERVED',log_binding=None,events=[],observation_only=True,actual_authority=False)
    raw,original_identity=boot.read_raw(path,contract['maximum_events']*contract['line_cap_bytes']+(32 << 10),allow_empty=True)
    bound=dict(path=path.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    events=[]; non_event_lines=0
    for line in raw.splitlines(keepends=True):
        try: event=boot.strict_json(line)
        except (ValueError,UnicodeError):
            non_event_lines+=1;continue
        if type(event) is not dict or event.get('schema')!=contract['schema']:
            non_event_lines+=1;continue
        support.require(len(line)<=contract['line_cap_bytes'], 'Bounded saved phase line')
        events.append(event)
    support.require(len(events)<=contract['maximum_events'],'Bounded original partial phase observations')
    context=load('request_v1.json') if events else None
    if context is not None: boot.validate_context(context,protocol)
    source_digest=hashlib.sha256(support.canonical(protocol['sources']).encode('ascii')).hexdigest()
    last_tick=None; pairs=set()
    for index,event in enumerate(events,1):
        pair=boot.validate_phase_request(event['name'],event['stage'])
        support.require(pair not in pairs and type(event['sequence']) is int and event['sequence']==index,
            'Original unique ordered phase pairs; no replay')
        pairs.add(pair)
        support.require(type(event['current_pid']) is int
            and event['current_pid']==event['original_worker_pid']==context['worker']['pid']
            and type(event['original_worker_native_create_time_100ns']) is int
            and event['original_worker_native_create_time_100ns']==context['worker']['native_create_time_100ns']
            and event['owner_nonce']==context['descriptor']['owner_nonce']
            and event['job_name']==context['job_name']
            and event['protocol_binding']==binding(OUT/'protocol_v1.json')
            and type(event['source_count']) is int and event['source_count']==len(protocol['sources'])
            and event['source_manifest_sha256']==source_digest
            and event['observation_only'] is True and event['actual_authority'] is False
            and event['scientific_completion'] is False and event['native_birth_freshly_requeried'] is False,
            'Same original protocol, source manifest, process registration and observation-only phase')
        sample=event['sample']
        if sample is not None:
            support.require(event['clock_observed'] is True and event['clock_failure_type'] is None
                and all(sample[k]==context['descriptor'][k] for k in ('backend','host_id','boot_id','frequency_hz'))
                and type(sample['tick']) is int and sample['tick']>=context['descriptor']['owner_start_tick']
                and (last_tick is None or sample['tick']>=last_tick), 'Original monotonic phase QPC domain')
            last_tick=sample['tick']
        else:
            support.require(event['clock_observed'] is False and type(event['clock_failure_type']) is str,
                'Missing phase clock stays an explicit observation failure')
    return dict(status='PASS_SAVED_PARTIAL_PHASE_OBSERVATIONS' if events else 'NO_PHASE_EVENT_SAVED',
        log_binding=bound,log_identity=original_identity,events=events,non_event_lines=non_event_lines,
        last_saved_phase=None if not events else dict(name=events[-1]['name'],stage=events[-1]['stage']),
        observation_only=True,actual_authority=False,scientific_completion=False,
        native_birth_freshly_requeried=False,callback_return_is_not_whole_init_completion=True)


def controls():
    support = helpers()[1]
    protocol = check_sources()
    peer = load('source_peer_review_v1.json')
    support.require(peer['status'] == 'PASS' and peer['sources'] == protocol['sources']
        and peer['protocol_binding'] == binding(OUT/'protocol_v1.json')
        and not peer['blocking_findings'], 'Exact independent source review required')
    protocol_binding = binding(OUT/'protocol_v1.json')
    marker_binding = publish('controls_consumed_v1.json', dict(attempt=1, automatic_retries=0,
                                                            protocol_binding=protocol_binding))
    before = check_history()
    script = """import json,time,unittest
start=time.perf_counter()
suite=unittest.defaultTestLoader.loadTestsFromNames(%r)
result=unittest.TextTestRunner(verbosity=2).run(suite)
print(json.dumps(dict(status='PASS' if result.wasSuccessful() else 'FAIL', tests=result.testsRun,
 failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped), elapsed_seconds=time.perf_counter()-start)))
raise SystemExit(0 if result.wasSuccessful() else 2)
""" % TEST_MODULES
    env = {key:os.environ[key] for key in ('SystemRoot','WINDIR','PATH','TEMP','TMP') if key in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', PYTHONUTF8='1')
    result = dict(status='FAIL', tests=0, failures=0, errors=1, skipped=0)
    try:
        with (OUT/'controls_stdout_v1.txt').open('xb') as stdout, (OUT/'controls_stderr_v1.txt').open('xb') as stderr:
            child = subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-c',script], cwd=str(ROOT),
                env=env, stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL, timeout=120, shell=False)
        result = support.read_json(OUT/'controls_stdout_v1.txt')
        support.require(child.returncode == 0 and result['status'] == 'PASS' and result['tests'] == len(FRESH_CONTROL_CASES)
            and result['failures'] == result['errors'] == result['skipped'] == 0
            and all(type(result[key]) is int for key in ('tests','failures','errors','skipped')),
            'Original complete fresh init-only control run')
        check_sources()
    except BaseException as error:
        result.update(status='FAIL', failure_type=type(error).__name__, failure_message=str(error))
    result.update(fresh_tests=result['tests'],retained_tests=20,original_suite_status='FAIL',
        retained_control_evidence=check_retained_controls(protocol['retained_control_evidence']))
    if result['status']=='PASS':
        result['tests']=CONTROL_TESTS
    result.update(history_before=before, history_after=check_history(), control_attempts=1, ordinary_python_control_processes=1,
        actual_native_jobs=0, actual_gpu_launches=0, model_calls=0, scientific_arrays_decoded=False, optimizer_updates=0)
    result.update(protocol_binding=protocol_binding, control_marker_binding=marker_binding, sources=protocol['sources'])
    result.update(fresh_stdout_binding=binding(OUT/'controls_stdout_v1.txt') if (OUT/'controls_stdout_v1.txt').is_file() else None,
                  fresh_stderr_binding=binding(OUT/'controls_stderr_v1.txt') if (OUT/'controls_stderr_v1.txt').is_file() else None)
    publish('control_receipt_v1.json', result)
    return result



def run():
    support = helpers()[1]
    protocol = check_sources()
    protocol_binding = binding(OUT/'protocol_v1.json')
    peer, control, marker = (load(name) for name in ('source_peer_review_v1.json',
                            'control_receipt_v1.json','controls_consumed_v1.json'))
    support.require(peer['status'] == 'PASS' and not peer['blocking_findings']
        and peer['sources'] == protocol['sources'] and peer['protocol_binding'] == protocol_binding,
        'Original exact source review before outer native Job')
    support.require(marker == dict(attempt=1,automatic_retries=0,protocol_binding=protocol_binding)
        and type(marker['attempt']) is int and type(marker['automatic_retries']) is int
        and control['status'] == 'PASS' and control['tests'] == CONTROL_TESTS
        and control['failures'] == control['errors'] == control['skipped'] == 0
        and all(type(control[key]) is int for key in ('tests','failures','errors','skipped'))
        and control['protocol_binding'] == protocol_binding and control['sources'] == protocol['sources']
        and control['control_marker_binding'] == binding(OUT/'controls_consumed_v1.json'),
        'Original one exact fresh init-only controls PASS before outer native Job')
    support.require(control['fresh_tests']==len(FRESH_CONTROL_CASES) and control['retained_tests']==20
        and control['original_suite_status']=='FAIL'
        and control['retained_control_evidence']==protocol['retained_control_evidence']
        and control['fresh_stdout_binding']==binding(OUT/'controls_stdout_v1.txt')
        and control['fresh_stderr_binding']==binding(OUT/'controls_stderr_v1.txt'),
        'Twenty preserved passing cases and the exact unique current integration controls')
    before = check_history()
    publish('native_parent_attempt_consumed_v1.json', dict(attempt=1, automatic_retries=0))
    from assets import development_sampling_cpu_runtime_v1 as runtime
    from assets import development_sampling_qpc_contract_v1 as qpc
    from assets import development_sampling_popen_close_v1 as closer
    support.require(runtime.recheck_runtime(protocol['runtime_snapshot']),
                    'Original complete runtime before outer native Job/Popen')
    clock = qpc.clock_module().NativeQPC()
    first = clock.sample(); frequency = first['frequency_hz']
    last_tick = first['tick']; deadline = first['tick']+protocol['outer_watchdog']['wall_seconds']*frequency
    job = process = cleanup = None
    peak_rss = 0
    errors, error_objects = [], []
    trace = [dict(stage='outer_watchdog_start', sample=first, receipt=clock.last_receipt)]
    def remember(stage, error):
        if not any(error is item for item in error_objects):
            error_objects.append(error); errors.append(support.failure(stage,error))
    def check(stage=None):
        nonlocal last_tick, peak_rss
        sample = clock.sample()
        support.require(all(sample[key]==first[key] for key in ('backend','host_id','boot_id','frequency_hz'))
            and last_tick <= sample['tick'] < deadline, 'Original independent outer watchdog deadline')
        last_tick = sample['tick']
        if stage is not None:
            support.require(len(trace)<32, 'Bounded outer clock trace')
            trace.append(dict(stage=stage, sample=sample, receipt=clock.last_receipt))
        if job is not None:
            members = job.members(); rss=sum(row['rss_bytes'] for row in members.values())
            peak_rss=max(peak_rss,rss)
            support.require(rss<=protocol['outer_watchdog']['host_rss_bytes'], 'Outer owned tree RSS limit')
        support.require(support.export_bytes(OUT)+support.SEAL_RESERVE<=support.CAPS['raw_export_bytes'], 'Outer aggregate export cap')
    profile = protocol['runtime_profile']
    command = [profile['base_executable'],'-I','-S','-B',str(ROOT/'assets/development_sampling_native_model_init_parent_v3.py'), '--native-model-init-parent']
    env = {key:os.environ[key] for key in ('SYSTEMROOT','WINDIR','TEMP','TMP') if key in os.environ}
    env.update(E200_NATIVE_MODEL_INIT_ONLY='1',CUDA_VISIBLE_DEVICES='')
    try:
        module = qpc.load_bound_module(dict(path='utils/rollout_process_supervisor.py', bytes=34068,
            sha256='3e97665cd91d46aacd975da1d4d0cb093fcaa31f680688d4b47bcf6fcedf5a4a'))
        class CheckedOuterJob(module._WindowsJob):
            def close(self):
                original=int(self.handle)
                if not self.kernel.CloseHandle(self.w.HANDLE(original)):
                    raise self.ctypes.WinError(self.ctypes.get_last_error())
                self.handle=None
                return dict(original_handle=original,closed=True,close_handle_checked=True)
        job=CheckedOuterJob()
        with (OUT/'parent_stdout_v1.txt').open('xb',buffering=0) as stdout, (OUT/'parent_stderr_v1.txt').open('xb',buffering=0) as stderr:
            check()
            process=subprocess.Popen(command,cwd=str(ROOT),env=env,stdin=subprocess.DEVNULL,
                stdout=stdout,stderr=stderr,shell=False,creationflags=profile['worker_creation_flags'])
            job.attach_and_resume(process); check('outer_original_parent_resumed')
            while process.poll() is None:
                check(); time.sleep(protocol['outer_watchdog']['poll_seconds'])
            check('outer_original_parent_exited')
            support.require(process.returncode==0,'Original parent failed: '+str(process.returncode))
    except BaseException as error:
        remember('outer_execution',error)
    finally:
        if job is not None:
            cleanup=support.cleanup_original(process,job,closer.close_original_popen_handle,remember)
    terminal = parent_binding = parent = history_after = None
    try:
        terminal=clock.sample()
        support.require(all(terminal[key]==first[key] for key in ('backend','host_id','boot_id','frequency_hz'))
            and last_tick <= terminal['tick'], 'Original terminal outer clock domain and floor')
    except BaseException as error:
        remember('outer_terminal_clock',error)
    try:
        check_sources()
        history_after = check_history()
    except BaseException as error:
        remember('outer_terminal_source_history',error)
    try:
        parent_binding = binding(OUT/'parent_receipt_v1.json') if (OUT/'parent_receipt_v1.json').exists() else None
        parent = load('parent_receipt_v1.json') if parent_binding is not None else None
    except BaseException as error:
        remember('outer_parent_receipt_read',error)
    completion_review = None
    try:
        support.require(parent is not None, 'Original model initialization parent completion is required')
        completion_review = verify_parent_completion(parent)
    except BaseException as error:
        remember('parent_terminal', error)
    try:
        checked_cleanup(cleanup)
    except BaseException as error:
        remember('outer_cleanup_terminal', error)
    worker,worker_binding={},None
    try:
        worker_binding=binding(OUT/'worker_done_v1.json')
        worker=load('worker_done_v1.json')
        support.require(type(worker) is dict,'Typed original worker terminal facts')
        support.require(binding(OUT/'worker_done_v1.json')==worker_binding,'Stable original worker terminal raw bytes')
    except BaseException as error:
        remember('outer_worker_terminal_read',error)
        worker={}
    monitor_fact=worker.get('monitor')
    progress=None
    try: progress=capture_phase_progress(protocol)
    except BaseException as error: remember('outer_saved_phase_observation',error)
    value=dict(status='PASS_NATIVE_MODEL_INIT_AND_CLEANUP' if not errors else 'FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT',
        native_parent_attempts=1, native_worker_attempts=1 if (OUT/'worker_attempt_consumed_v1.json').exists() else 0,
        outer_watchdog_job_attempts=1, inner_native_job_attempts=1 if type(parent) is dict and parent.get('descriptor') else 0,
        outer_clock_traces=trace, outer_terminal_sample=terminal,
        outer_elapsed_seconds=(terminal['tick']-first['tick'])/frequency if terminal is not None else None,
        outer_peak_tree_rss_bytes=peak_rss, outer_watchdog_caps=protocol['outer_watchdog'], outer_cleanup=cleanup,
        parent_receipt_binding=parent_binding, errors=errors, history_before=before, history_after=history_after,
        original_model_init_completion_review=completion_review, worker_done_binding=worker_binding,
        worker_observations=worker, forward_calls=monitor_fact.get('before_forward_calls') if type(monitor_fact) is dict else None,
        saved_phase_observations=progress,
        optimizer_updates=0, scientific_outputs_decoded=False, scientific_completion=False,
        full_job_authority=False, real_reference_issuer_connected=False,
        automatic_retries=0, budget_extension=False, default_execution_chain_changed=False,
        quality='NOT_EVALUATED', formal_margin='NOT_SET', full_gradient_scientific_completions='0/2', training_admission='NO_GO')
    try:
        publish('actual_outcome_v1.json',value)
    except BaseException as error:
        remember('outer_outcome_publication',error)
        value['status']='FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT'
        try:
            publish('actual_outcome_publication_failure_v1.json',value)
        except BaseException as error:
            remember('outer_failure_evidence_publication',error)
            print(support.canonical(value),file=sys.stderr,flush=True)
    return {key:value[key] for key in ('status','outer_elapsed_seconds','errors','native_parent_attempts','native_worker_attempts','history_after')}



def main():
    args=sys.argv[1:]
    if args in ([],['--describe']):
        print(json.dumps(dict(status='DESCRIBE_ONLY_NATIVE_MODEL_INIT',actual_gpu_launches=0,
            model_calls=0,process_launches=0,execution_ready=False))); return 0
    actions={'--prepare':prepare,'--controls':controls,'--run':run}
    if len(args)!=1 or args[0] not in actions:
        return 2
    result=actions[args[0]]()
    shown={key:result[key] for key in ('status','tests','fresh_tests','retained_tests','failures','errors','skipped','history_after')} if args==['--controls'] else result
    print(json.dumps(shown,sort_keys=True))
    return 2 if result['status'].startswith('FAIL') else 0


if __name__=='__main__':
    raise SystemExit(main())
