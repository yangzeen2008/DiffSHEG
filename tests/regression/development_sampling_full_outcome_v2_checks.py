"""Private synthetic JSON/raw byte controls. No native/model/array execution."""
import builtins
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assets import development_sampling_full_outcome_v2 as outcome


def raw(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode('utf8')


def bound(path, payload=b'private synthetic bytes'):
    return dict(path=path, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())


def sample(tick):
    return dict(backend=outcome.qpc.BACKEND, host_id='a'*64,
                boot_id='00000000-0000-0000-0000-000000000001', frequency_hz=1000, tick=tick)


def descriptor():
    return dict(schema=outcome.qpc.SCHEMA, backend=outcome.qpc.BACKEND,
        host_id='a'*64, boot_id='00000000-0000-0000-0000-000000000001', frequency_hz=1000,
        owner_nonce='b'*32, owner_pid=101, owner_create_time=10.0, owner_start_tick=1000,
        owner_deadline_tick=901000, wall_seconds=900)


def native_fact(tick):
    names = ('identity_before', 'frequency_before', 'counter_before_validation',
             'frequency_after', 'identity_after', 'counter_after_validation')
    values = [['a'*64, sample(0)['boot_id']], 1000, tick-1, 1000,
              ['a'*64, sample(0)['boot_id']], tick]
    return dict(status='NATIVE_SAMPLE_VALIDATED', calls=[dict(api=name, status='RETURNED', value=value) for name, value in zip(names, values)])


def runtime_fixture(root=ROOT, base=None):
    base = str(Path(sys.executable).absolute()) if base is None else str(Path(base).absolute())
    profile = dict(schema='development_sampling_cpu_runtime_v1',fixture_only=True,execution_ready=False,
        base_executable=base,base_version=[3,9,13],launch_flags=['-I','-S','-B'],worker_creation_flags=12,child_creation_flags=8,
        venv_config_binding=bound('.venv/pyvenv.cfg'),psutil_bindings=[bound(path) for path in outcome.PSUTIL_FILES],
        image_bindings=sorted([bound(base),bound(str(Path(base).parent/'python39.dll'))],key=lambda row:row['path']))
    bindings=sorted([profile['venv_config_binding'],*profile['psutil_bindings'],*profile['image_bindings']],key=lambda row:row['path'])
    snapshot=dict(schema='development_sampling_cpu_runtime_snapshot_v1',profile=copy.deepcopy(profile),files=[
        dict(binding=copy.deepcopy(row),path=row['path'],device=1,inode=i+1,size=row['bytes'],mtime_ns=1) for i,row in enumerate(bindings)])
    names={'psutil':'__init__.py','psutil._common':'_common.py','psutil._ntuples':'_ntuples.py',
        'psutil._pswindows':'_pswindows.py','psutil._psutil_windows':'_psutil_windows.pyd'}
    module_rows=[dict(name=name,path=str(Path(root).absolute()/('.venv/Lib/site-packages/psutil/'+names[name])),
                     sha256=hashlib.sha256(b'private synthetic bytes').hexdigest()) for name in sorted(names)]
    receipt=dict(schema='development_sampling_cpu_runtime_load_v1',profile=hashlib.sha256(raw(profile).rstrip(b'\n')).hexdigest(),
        source_bytecode_cache_bypassed=True,native_extension_exact_path=True,modules=module_rows,actual_authority=False)
    return profile,snapshot,receipt


def native_capture(*, stopped=False, root=ROOT):
    profile,runtime_snapshot,runtime_receipt=runtime_fixture(root)
    d = descriptor(); child = dict(pid=102, create_time=11.0, exe=profile['base_executable'],
        ppid=101, first_observed_sample=sample(1100), ownership='OWNED_POPEN_HANDLE')
    command=[profile['base_executable'],'-I','-S','-B',str(Path(root).absolute()/outcome.WORKER_SOURCE),'--cpu-worker']
    grandchild=dict(pid=103,create_time=11.5,exe=profile['base_executable'],ppid=102,
        first_observed_sample=sample(1200),ownership='WINDOWS_JOB',cmdline=[*command[:-1],'--cpu-child'])
    cleanup = dict(schema=outcome.qpc.CLEANUP_SCHEMA, descriptor=d, stop_tick=3100,
        cleanup_deadline_tick=5100, cleanup_grace_seconds=2)
    supervisor = dict(nonce='b'*32, owner=dict(pid=101, create_time=10.0), worker=dict(pid=102, create_time=11.0),
        original_owner_identity=dict(pid=101, create_time=10.0, exe=profile['base_executable'], ppid=100),
        original_popen_identity=child, original_worker_identity=copy.deepcopy(child), worker_role='ORIGINAL_POPEN',
        native_member_observations=[{**child, 'ownership':'WINDOWS_JOB','cmdline':command},grandchild],
        native_roles_at_stop=dict(actual_worker=dict(pid=102,create_time=11.0),actual_child=dict(pid=103,create_time=11.5)),
        platform='windows', native_containment='WINDOWS_JOB',
        owned_resource_operations={name:dict(entered=True, returned=True) for name in ('job_create', 'process_launch', 'original_birth_observation', 'attach_and_resume')},
        cleanup_verified=True, remaining_running=[], remaining_zombie=[], cleanup_errors=[],
        native_owned_members_after_cleanup=0, job_handle_closed=True,
        original_popen_cleanup=dict(entered=False, returned=False, verified=True, errors=[]),
        worker_returncode=15 if stopped else 0, original_handle_returncode=15 if stopped else 0,
        worker_returncode_scope='DIRECT_ORIGINAL_POPEN',
        original_worker_returncode=15 if stopped else 0,
        clock_descriptor=d, execution_stop_sample=sample(3100), cleanup_descriptor=cleanup,
        cleanup_end_sample=sample(3200), final_sample=sample(3300),
        execution_elapsed_ticks=2100, cleanup_elapsed_ticks=100, elapsed_ticks=2200,
        native_clock_verified=True, clock_failure=None,
        native_clock_receipts=[native_fact(tick) for tick in (1000,1100,1200,3100,3200,3300)],
        resource_caps=dict(outcome.CAPS), observed_worker_tree_peak_rss_bytes=32<<20,
        aggregate_encoded_bytes=10000, completed=not stopped,
        stop_reason='OWNED_STOP_REQUESTED' if stopped else None,
        primary_failure=dict(label='execution:OWNED_STOP_REQUESTED',failure_type='SupervisorError',message='OWNED_STOP_REQUESTED') if stopped else None,
        secondary_failures=[], automatic_retries=0, budget_extension=False)
    sources=sorted([bound(path) for path in set(outcome.MANDATORY_FULL_SOURCES+outcome.MANDATORY_NATIVE_SOURCES)
                   | {'.venv/pyvenv.cfg',*outcome.PSUTIL_FILES}],key=lambda row:row['path'])
    owner=dict(pid=101,create_time=10.0);worker=dict(pid=102,create_time=11.0)
    resource=dict(schema='development_sampling_full_resources_v2',nonce=d['owner_nonce'],owner=owner,worker=worker,
        clock_descriptor=d,sample=sample(1500),field_calls=0,cuda_allocated_bytes=0,worker_tree_rss_bytes=16<<20,
        fixture_only=True,cpu_only=True)
    child_metadata=dict(schema='e187_cpu_child_fixture_identity_v2',fixture_only=True,cpu_only=True,nonce=d['owner_nonce'],clock_descriptor=d,owner=owner,parent=worker,
        worker=dict(pid=103,create_time=11.5),source=next(row for row in sources if row['path']==outcome.WORKER_SOURCE),
        exe=profile['base_executable'],ppid=102,ancestors=[dict(**worker,exe=profile['base_executable'],ppid=101),
            copy.deepcopy(supervisor['original_owner_identity'])],model_calls=0,runtime_load_receipt=copy.deepcopy(runtime_receipt),sample=sample(1400))
    return dict(schema=outcome.NATIVE_SCHEMA, fixture_only=True, cpu_only=True,
                actual_gpu_launches=0, model_calls=0, cuda_calls=0, launch_count=1,
                actual_full_reference_runs=0,actual_full_timing_runs=0,arrays_decoded=False,
                actual_authority=False,gpu_evidence_admitted=False,sampling_dispatched=False,training_authorized=False,
                automatic_retries=0, budget_extension=False, supervisor=supervisor,
                supervision_error=None, raw_log_bindings=sorted([bound(outcome.CPU_NAMESPACE+'/worker_stdout.log'),bound(outcome.CPU_NAMESPACE+'/worker_stderr.log',b'')],key=lambda row:row['path']),
                worker_artifact_bindings=sorted([bound(outcome.CPU_NAMESPACE+'/'+name) for name in
                    ('original_popen_identity.json','cpu_worker_identity.json','cpu_child_identity.json','worker_resources.json','stop_requested.json')],key=lambda row:row['path']),
                command=command,command_sha256=hashlib.sha256(raw(command).rstrip(b'\n')).hexdigest(),
                runtime_profile=profile,runtime_snapshot=runtime_snapshot,runtime_load_receipt=runtime_receipt,
                worker_resources=resource,child_artifact_metadata=child_metadata,cpu_stop_trigger_milliseconds=2000,
                failed_window_status='UNKNOWN',resource_enforcement='NATIVE_JOB_CUSTODY_PLUS_POLLING; no OS hard RSS claim',
                source_bindings=sources,source_unchanged=True,
                original_file_snapshot=[dict(**row,device=1,inode=i+1,size=row['bytes'],mtime_ns=1) for i,row in enumerate(sources)])


def candidate(mode='reference', measured_order=(50,25)):
    sources = native_capture()['source_bindings']
    manifest = dict(schema=outcome.CLOSURE_SCHEMA, fixture_only=True, source_bindings=sources, actual_authority=False)
    closure = dict(binding=bound('source/source_cluster_manifest.json', raw(manifest)), manifest=manifest)
    plan = dict(seed=None, repetition=None, measured_order=None)
    if mode == 'reference':
        schedule = [(50,0,144123,'reference_warmup',None,False)]
        schedule += [(50,i,seed,'reference',None,False) for seed in (144123,244123) for i in range(16)]
    else:
        plan = dict(seed=244123, repetition=2, measured_order=list(measured_order))
        schedule = [(50,0,244123,'identity_gate_warmup',None,False)]
        schedule += [(50,i,244123,'identity_gate',None,False) for i in range(16)]
        for steps in measured_order:
            schedule += [(steps,0,244123,'measured_warmup',None,False)]
            schedule += [(steps,i,244123,'measured',2,True) for i in range(16)]
    windows=[]; publications=[]; calls=0
    def publish(name, payload):
        binding=bound(name,payload)
        publications.append(dict(name=name, encoded_bytes=binding['bytes'], status='DURABLE_REQUIRES_PARENT_REVIEW',
            accepted=True, binding=binding, original_file_identity=dict(device=1, inode=len(publications)+1)))
        return binding
    for number, (steps,index,seed,kind,rep,timed) in enumerate(schedule,1):
        meta=dict(mode=mode, steps=steps, window_index=index, seed_base=seed, seed=seed+index,
            kind=kind, repetition=rep, timed=timed, own_generated_history=not kind.endswith('warmup'),
            prefix_present=index!=0, prefix_raw_sha256=None if index==0 else 'c'*64,
            commit_slice=[0,30] if index==0 else [20,30], lookahead_discarded=4,
            fixture_only=True, schema='development_sampling_job_support_v1', window_number=number)
        started_meta=dict(**meta,status='WINDOW_STARTED_NOT_COMPLETE', entered_field_calls_before=calls,
                          actual_field_calls_before=0, simulated_field_calls_before=calls)
        started=publish('window_%04d_started.json'%number, raw(started_meta))
        output=publish('window_%04d_output.npz'%number,b'opaque private fixture bytes; never decoded')
        calls += 4*steps
        complete_meta=dict(**meta,status='WINDOW_COMPLETE_DURABLE_REQUIRES_PARENT_REVIEW',
            entered_field_calls=calls,window_field_calls=4*steps,sampling_seconds=0.002,
            normalized_sha256='d'*64,started=started,output=output)
        complete=publish('window_%04d_complete.json'%number,raw(complete_meta))
        windows.append(dict(number=number,started=started,complete=complete,output=output,
                            started_metadata=started_meta,complete_metadata=complete_meta))
    chains=[]
    for number,start in enumerate([2,18] if mode=='reference' else [2,19,36],1):
        document=windows[start-1]['complete_metadata']
        metadata=dict(status='CHAIN_COMPLETE_DURABLE_REQUIRES_PARENT_REVIEW',schema='development_sampling_job_support_v1',
            fixture_only=True,chain_number=number,windows=[row['complete'] for row in windows[start-1:start+15]],
            steps=document['steps'],seed=document['seed_base'],kind=document['kind'],repetition=document['repetition'],
            timed=document['timed'],entered_field_calls=windows[start+14]['complete_metadata']['entered_field_calls'],
            window_field_calls=[4*document['steps']]*16)
        binding=publish('chain_%02d_complete.json'%number,raw(metadata))
        chains.append(dict(binding=binding,metadata=metadata))
    journal_bytes=sum(row['encoded_bytes'] for row in publications)
    native=native_capture(); native['source_bindings']=copy.deepcopy(sources);native['source_unchanged']=True
    native['raw_log_bindings']=[]
    native['original_file_snapshot']=[dict(**row,device=1,inode=i+1,size=row['bytes'],mtime_ns=1) for i,row in enumerate(sources)]
    native['supervisor']['aggregate_encoded_bytes']=journal_bytes+10000+1000
    seal=dict(schema='development_sampling_full_postpublication_seal_v2',fixture_only=True,
        capture_binding=bound('native/capture.json'),capture_original_identity=dict(device=1,inode=2),
        original_qpc_descriptor=descriptor(),final_sample=sample(3400),native_receipt=native_fact(3400),
        publication_complete=True,automatic_task_retries=0,budget_extension=False)
    journal=dict(schema='development_sampling_job_support_v1',fixture_only=True,
        actual_ready=False,scientific_completion=False,parent_cleanup_verified=False,
        completed_windows=len(windows),completed_chains=len(chains),active_unknown_window=None,
        original_qpc_descriptor=descriptor(),completed_window_bindings=[row['complete'] for row in windows],
        completed_chain_bindings=[row['binding'] for row in chains],publications=publications,
        paths={row['name']:row['binding'] for row in publications},raw_export_bytes=journal_bytes+(256<<10),
        parent_seal_reservation_bytes=256<<10)
    terminal=dict(fixture_only=True,mode=mode,entered_field_calls=calls,completed_windows=len(windows),
        completed_chains=len(chains),owner_nonce='b'*32,owner_pid=101,owner_create_time=10.0,
        clock_descriptor=descriptor(),state_unchanged=True,backend_cleanup_finished=True,
        primary_failure=None,secondary_failures=[])
    state=dict(before_sha256='e'*64,after_sha256='e'*64,expected_sha256='e'*64,
        complete_state_dict=True,includes_persistent_bn_buffers=True,optimizer_updates=0,
        eval=True,no_grad=True,requires_grad=False,postprocess=False,gt_used=False)
    value=dict(schema=outcome.SCHEMA,status='CPU_FULL_OUTCOME_CANDIDATE',fixture_only=True,cpu_only=True,
        mode=mode,job_plan=plan,native_capture=native,source_closure=closure,model_state_contract=state,
        worker_terminal=terminal,journal=journal,window_joins=windows,chain_joins=chains,postpublication_seal=seal,
        encoded_export=dict(journal_file_bytes=journal_bytes,other_supervisor_file_bytes=10000,
            durable_file_bytes=journal_bytes+10000,reserved_parent_seal_bytes=256<<10,
            actual_parent_seal_bytes=1000,total_reserved_bytes=journal_bytes+10000+(256<<10)),
        primary_failure=None,secondary_failures=[],automatic_task_retries=0,budget_extension=False)
    return value,sources


def persist_runtime_fixture(root, native):
    root=Path(root);profile,snapshot,receipt=runtime_fixture(root,base=root/'runtime/python.exe')
    for binding in profile['image_bindings']:
        path=Path(binding['path']);path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'private synthetic bytes')
    for row in snapshot['files']:
        path=Path(row['path']);path=path if path.is_absolute() else root/path
        info=path.stat()
        row.update(device=info.st_dev,inode=info.st_ino,size=info.st_size,mtime_ns=info.st_mtime_ns)
    native.update(runtime_profile=profile,runtime_snapshot=snapshot,runtime_load_receipt=receipt)
    supervisor=native['supervisor'];base=profile['base_executable']
    for key in ('original_owner_identity','original_popen_identity','original_worker_identity'):
        supervisor[key]['exe']=base
    command=[base,'-I','-S','-B',str(root/outcome.WORKER_SOURCE),'--cpu-worker']
    native['command']=command;native['command_sha256']=hashlib.sha256(raw(command).rstrip(b'\n')).hexdigest()
    for row in supervisor['native_member_observations']:
        row['exe']=base;row['cmdline']=command if row['pid']==supervisor['worker']['pid'] else [*command[:-1],'--cpu-child']
    child=native['child_artifact_metadata'];child['exe']=base;child['runtime_load_receipt']=copy.deepcopy(receipt)
    for row in child['ancestors']:row['exe']=base
    native['original_file_snapshot']=[dict(**row,device=(root/row['path']).stat().st_dev,
        inode=(root/row['path']).stat().st_ino,size=(root/row['path']).stat().st_size,
        mtime_ns=(root/row['path']).stat().st_mtime_ns) for row in native['source_bindings']]


def persist_candidate(root, value, sources):
    """Publish private synthetic raw files before taking the original snapshot."""
    root=Path(root)
    def write(path,payload):
        target=root/path;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
        return target
    for row in sources:write(row['path'],b'private synthetic bytes')
    write(value['source_closure']['binding']['path'],raw(value['source_closure']['manifest']))
    metadata={row[key]['path']:raw(row[key+'_metadata']) for row in value['window_joins'] for key in ('started','complete')}
    metadata.update({row['binding']['path']:raw(row['metadata']) for row in value['chain_joins']})
    for publication in value['journal']['publications']:
        payload=metadata.get(publication['name'],b'opaque private fixture bytes; never decoded')
        target=write('journal/'+publication['name'],payload);info=target.stat()
        publication['original_file_identity']=dict(device=info.st_dev,inode=info.st_ino)
    capture_path=write('native/capture.json',b'')
    info=capture_path.stat()
    value['postpublication_seal']['capture_original_identity']=dict(device=info.st_dev,inode=info.st_ino)
    native=value['native_capture'];seal=value['postpublication_seal'];journal_bytes=value['encoded_export']['journal_file_bytes']
    persist_runtime_fixture(root,native)
    for _ in range(10):
        capture_raw=raw(native);seal['capture_binding']=bound('native/capture.json',capture_raw)
        seal_raw=raw(seal);total=journal_bytes+len(capture_raw)+len(seal_raw)
        if native['supervisor']['aggregate_encoded_bytes']==total:break
        native['supervisor']['aggregate_encoded_bytes']=total
    else:raise AssertionError('Private encoded fixture fixed point did not converge')
    capture_path.write_bytes(capture_raw);write('native/seal.json',seal_raw)
    export=value['encoded_export'];export['other_supervisor_file_bytes']=len(capture_raw)
    export['durable_file_bytes']=journal_bytes+len(capture_raw)
    export['actual_parent_seal_bytes']=len(seal_raw)
    export['total_reserved_bytes']=export['durable_file_bytes']+(256<<10)
    seal_binding=bound('native/seal.json',seal_raw)
    bindings=[*sources,value['source_closure']['binding'],seal['capture_binding'],seal_binding,
              *[{**row['binding'],'path':'journal/'+row['name']} for row in value['journal']['publications']]]
    bindings.sort(key=lambda row:row['path'])
    contexts={row['path']:'content' for row in bindings};contexts.update({row['path']:'source' for row in sources})
    snapshot=outcome.capture_original_files(root,bindings,binding_contexts=contexts)
    return snapshot,seal_binding


def persist_cpu_stop(root):
    root=Path(root);capture=native_capture(stopped=True)
    for row in capture['source_bindings']:
        path=root/row['path'];path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'private synthetic bytes')
    persist_runtime_fixture(root,capture)
    supervisor=capture['supervisor'];descriptor_value=supervisor['clock_descriptor']
    original=dict(schema='development_sampling_full_original_popen_identity_v2',fixture_only=True,
        nonce=descriptor_value['owner_nonce'],owner=supervisor['owner'],clock_descriptor=descriptor_value,
        original_popen_identity=supervisor['original_popen_identity'])
    worker={key:copy.deepcopy(item) for key,item in capture['child_artifact_metadata'].items() if key!='parent'}
    worker.update(schema='e187_cpu_direct_fixture_identity_v2',worker=copy.deepcopy(supervisor['worker']),
        ppid=supervisor['owner']['pid'],ancestors=[copy.deepcopy(supervisor['original_owner_identity'])],sample=sample(1300))
    stop=dict(schema='development_sampling_owned_qpc_stop_requested_v1',nonce=descriptor_value['owner_nonce'],
        owner_pid=supervisor['owner']['pid'],clock_descriptor=descriptor_value,
        execution_stop_sample=supervisor['execution_stop_sample'],reason='OWNED_STOP_REQUESTED',automatic_retries=0,budget_extension=False)
    documents={'original_popen_identity.json':original,'cpu_worker_identity.json':worker,
        'cpu_child_identity.json':capture['child_artifact_metadata'],'worker_resources.json':capture['worker_resources'],'stop_requested.json':stop}
    output=root/outcome.CPU_NAMESPACE;output.mkdir(parents=True)
    capture['worker_artifact_bindings']=[]
    for name,value in sorted(documents.items()):
        payload=raw(value);(output/name).write_bytes(payload);capture['worker_artifact_bindings'].append(bound(outcome.CPU_NAMESPACE+'/'+name,payload))
    claim=dict(schema='development_sampling_owned_worker_identity_v1',nonce=descriptor_value['owner_nonce'],
               owner_pid=supervisor['owner']['pid'],pid=supervisor['worker']['pid'])
    stdout=raw(claim);(output/'worker_stdout.log').write_bytes(stdout);(output/'worker_stderr.log').write_bytes(b'')
    capture['raw_log_bindings']=sorted([bound(outcome.CPU_NAMESPACE+'/worker_stdout.log',stdout),
        bound(outcome.CPU_NAMESPACE+'/worker_stderr.log',b'')],key=lambda row:row['path'])
    return capture


class StructuralChecks(unittest.TestCase):
    def setUp(self):
        self.value,self.sources=candidate()

    def review(self,value=None):
        return outcome.validate_full_outcome(self.value if value is None else value,expected_sources=self.sources)

    def test_default_no_file_native_model_or_process_io(self):
        original=builtins.__import__
        def controlled(name,*args,**kwargs):
            if name.split('.')[0] in ('ctypes','subprocess','psutil','numpy','torch','models','datasets'):
                raise AssertionError('Forbidden import '+name)
            return original(name,*args,**kwargs)
        output=io.StringIO()
        with mock.patch.object(builtins,'__import__',side_effect=controlled), mock.patch.object(Path,'open',side_effect=AssertionError('File I/O')), contextlib.redirect_stdout(output):
            runpy.run_path(str(ROOT/'assets/development_sampling_full_outcome_v2.py'),run_name='__main__')
        self.assertEqual(json.loads(output.getvalue())['native_calls'],0)

    def test_reference_complete_joins_stay_non_authority(self):
        value=self.review();self.assertEqual((value['entered_field_calls'],value['completed_windows'],value['completed_chains']),(6600,33,2))
        for key in ('actual_authority','real_reference_admitted','arrays_decoded','scientific_completion','execution_ready'):
            self.assertIs(value[key],False)

    def test_both_timing_orders_complete_gate_first(self):
        for order in ((50,25),(25,50)):
            value,sources=candidate('timing',order)
            result=outcome.validate_full_outcome(value,expected_sources=sources)
            self.assertEqual((result['entered_field_calls'],result['completed_windows'],result['completed_chains']),(8500,51,3))

    def test_native_stop_review_is_not_full_success(self):
        capture=native_capture(stopped=True)
        self.assertFalse(outcome.validate_native_capture(capture)['actual_authority'])
        with self.assertRaises(outcome.FullOutcomeError):outcome.validate_native_capture(capture,require_success=True)

    def test_native_caps_reject_bool_and_equal_float(self):
        for field in outcome.CAPS:
            for replacement in (float(outcome.CAPS[field]),True):
                capture=native_capture();capture['supervisor']['resource_caps'][field]=replacement
                with self.assertRaises(outcome.FullOutcomeError):outcome.validate_native_capture(capture)

    def test_venv_launcher_chain_is_rejected_by_direct_runtime_contract(self):
        capture=native_capture();supervisor=capture['supervisor']
        actual={**supervisor['original_popen_identity'],'pid':103,'create_time':11.5,'ppid':102,
                'exe':str(Path(sys.executable).with_name('base_python.exe').absolute()),'ownership':'WINDOWS_JOB'}
        supervisor['worker']=dict(pid=103,create_time=11.5);supervisor['original_worker_identity']=actual
        supervisor['worker_role']='VENV_REDIRECTOR_CHILD';supervisor['native_member_observations'].append(copy.deepcopy(actual))
        with self.assertRaises(outcome.FullOutcomeError):outcome.validate_native_capture(capture)

    def test_missing_native_terminal_fields_rejected(self):
        for field in ('primary_failure','secondary_failures','stop_reason','original_handle_returncode','job_handle_closed','final_sample','original_popen_identity'):
            capture=native_capture();del capture['supervisor'][field]
            with self.assertRaises((outcome.FullOutcomeError,outcome.qpc.QPCContractError)):outcome.validate_native_capture(capture)

    def test_residual_job_and_handle_close_failures_rejected(self):
        for field,replacement in (('native_owned_members_after_cleanup',1),('job_handle_closed',False),('remaining_running',[dict(pid=102,create_time=11.0)]),('remaining_zombie',[dict(pid=102,create_time=11.0)]),('cleanup_errors',['failed'])):
            capture=native_capture();capture['supervisor'][field]=replacement
            with self.assertRaises(outcome.FullOutcomeError):outcome.validate_native_capture(capture)

    def test_original_handle_birth_exe_parent_nonce_must_join(self):
        for field,replacement in (('ppid',999),('create_time',12.0),('exe','relative.exe'),('ownership','WINDOWS_JOB')):
            capture=native_capture();capture['supervisor']['original_popen_identity'][field]=replacement
            with self.assertRaises(outcome.FullOutcomeError):outcome.validate_native_capture(capture)
        capture=native_capture();capture['supervisor']['nonce']='c'*32
        with self.assertRaises(outcome.FullOutcomeError):outcome.validate_native_capture(capture)

    def test_owner_birth_bool_and_returncode_float_rejected(self):
        for field,replacement in (('owner',dict(pid=True,create_time=10.0)),('worker_returncode',0.0),('original_handle_returncode',False)):
            capture=native_capture();capture['supervisor'][field]=replacement
            with self.assertRaises(outcome.FullOutcomeError):outcome.validate_native_capture(capture)

    def test_native_qpc_origin_and_cleanup_integer_joins(self):
        for field,replacement in (('execution_elapsed_ticks',1100.0),('cleanup_elapsed_ticks',True),('elapsed_ticks',1201)):
            capture=native_capture();capture['supervisor'][field]=replacement
            with self.assertRaises(outcome.FullOutcomeError):outcome.validate_native_capture(capture)
        capture=native_capture();capture['supervisor']['clock_descriptor']['owner_deadline_tick']+=1
        with self.assertRaises(outcome.qpc.QPCContractError):outcome.validate_native_capture(capture)

    def test_native_endpoints_need_six_returned_api_facts(self):
        capture=native_capture();capture['supervisor']['native_clock_receipts'].pop(1)
        with self.assertRaises(outcome.FullOutcomeError):outcome.validate_native_capture(capture)
        capture=native_capture();capture['supervisor']['native_clock_receipts'][0]['calls'][2]['status']='ENTERED'
        with self.assertRaises(outcome.FullOutcomeError):outcome.validate_native_capture(capture)

    def test_fixture_false_cannot_request_actual_authority(self):
        self.value['fixture_only']=False
        with self.assertRaises(outcome.FullOutcomeError):self.review()
        capture=native_capture();capture['fixture_only']=False
        with self.assertRaises(outcome.FullOutcomeError):outcome.validate_native_capture(capture)
        for field in ('actual_authority','gpu_evidence_admitted','sampling_dispatched','training_authorized','arrays_decoded'):
            capture=native_capture();capture[field]=True
            with self.assertRaises(outcome.FullOutcomeError):outcome.validate_native_capture(capture)

    def test_primary_and_cleanup_failures_preserved(self):
        for field,replacement in (('primary_failure',dict(stage='full50_gate_failed')),('secondary_failures',[dict(stage='cleanup_failed')])):
            self.value,self.sources=candidate();self.value[field]=replacement
            with self.assertRaises(outcome.FullOutcomeError):self.review()
        capture=native_capture();capture['supervisor']['primary_failure']=dict(stage='STOP');capture['supervisor']['secondary_failures']=[dict(stage='close')]
        with self.assertRaises(outcome.FullOutcomeError):outcome.validate_native_capture(capture,require_success=True)

    def test_unknown_started_window_cannot_be_complete(self):
        self.value['journal']['active_unknown_window']=dict(number=34,status='UNKNOWN')
        with self.assertRaises(outcome.FullOutcomeError):self.review()
        self.value,self.sources=candidate();self.value['window_joins'][10]['complete_metadata']['status']='WINDOW_STARTED_NOT_COMPLETE'
        with self.assertRaises(outcome.FullOutcomeError):self.review()

    def test_partial_publication_and_close_failure_rejected(self):
        for field,replacement in (('accepted',False),('status','UNKNOWN_PARTIAL_OR_UNACCEPTED_PRESERVED'),('secondary_cleanup_failures',[dict(stage='close')])):
            self.value,self.sources=candidate();self.value['journal']['publications'][0][field]=replacement
            with self.assertRaises(outcome.FullOutcomeError):self.review()

    def test_window_counter_bool_and_float_rejected(self):
        for section,field,replacement in (('worker_terminal','entered_field_calls',6600.0),('journal','completed_chains',True)):
            self.value,self.sources=candidate();self.value[section][field]=replacement
            with self.assertRaises(outcome.FullOutcomeError):self.review()

    def test_missing_complete_window_or_chain_join_rejected(self):
        self.value['window_joins'].pop()
        with self.assertRaises(outcome.FullOutcomeError):self.review()
        self.value,self.sources=candidate();self.value['chain_joins'].pop()
        with self.assertRaises(outcome.FullOutcomeError):self.review()

    def test_start_complete_metadata_change_rejected(self):
        self.value['window_joins'][1]['complete_metadata']['seed_base']=244123
        with self.assertRaises(outcome.FullOutcomeError):self.review()

    def test_reference_chain_seed_drift_and_duplicate_seed_rejected(self):
        for positions in ((4,),tuple(range(17,33))):
            self.value,self.sources=candidate()
            for position in positions:
                for doc in ('started_metadata','complete_metadata'):
                    meta=self.value['window_joins'][position][doc];meta['seed_base']=144123 if position>=17 else 244123;meta['seed']=meta['seed_base']+meta['window_index']
            with self.assertRaises(outcome.FullOutcomeError):self.review()

    def test_chain_reuse_metadata_and_counts_rejected(self):
        self.value['chain_joins'][1]['metadata']['windows']=copy.deepcopy(self.value['chain_joins'][0]['metadata']['windows'])
        with self.assertRaises(outcome.FullOutcomeError):self.review()
        for field,replacement in (('seed',244123),('kind','measured'),('timed',True),('window_field_calls',[200.0]*16)):
            self.value,self.sources=candidate();self.value['chain_joins'][0]['metadata'][field]=replacement
            with self.assertRaises(outcome.FullOutcomeError):self.review()

    def test_timing_plan_mismatch_and_25_before_gate_rejected(self):
        value,sources=candidate('timing');value['job_plan']['repetition']=3
        with self.assertRaises(outcome.FullOutcomeError):outcome.validate_full_outcome(value,expected_sources=sources)
        value,sources=candidate('timing');value['window_joins'][1]['started_metadata']['steps']=25;value['window_joins'][1]['complete_metadata']['steps']=25
        with self.assertRaises(outcome.FullOutcomeError):outcome.validate_full_outcome(value,expected_sources=sources)

    def test_exact_all_state_hash_and_zero_update_contract(self):
        for field,replacement in (('after_sha256','f'*64),('includes_persistent_bn_buffers',False),('optimizer_updates',True),('requires_grad',True),('gt_used',True),('postprocess',True)):
            self.value,self.sources=candidate();self.value['model_state_contract'][field]=replacement
            with self.assertRaises(outcome.FullOutcomeError):self.review()

    def test_complete_source_subset_and_untrusted_exact_list_rejected(self):
        with self.assertRaises(outcome.FullOutcomeError):outcome.validate_full_outcome(self.value,expected_sources=self.sources[:-1])
        self.value['source_closure']['manifest']['source_bindings']=self.sources[:-1]
        with self.assertRaises(outcome.FullOutcomeError):outcome.validate_full_outcome(self.value,expected_sources=self.sources[:-1])

    def test_native_and_full_source_closures_must_match(self):
        self.value['native_capture']['source_bindings'].pop()
        with self.assertRaises(outcome.FullOutcomeError):self.review()
        self.value,self.sources=candidate();self.value['native_capture']['source_bindings'][0]['sha256']='f'*64
        with self.assertRaises(outcome.FullOutcomeError):self.review()

    def test_encoded_export_reservation_and_native_total_join(self):
        for field,replacement in (('reserved_parent_seal_bytes',0),('actual_parent_seal_bytes',(256<<10)+1),('total_reserved_bytes',32<<20),('journal_file_bytes',1)):
            self.value,self.sources=candidate();self.value['encoded_export'][field]=replacement
            with self.assertRaises(outcome.FullOutcomeError):self.review()
        self.value,self.sources=candidate();self.value['native_capture']['supervisor']['aggregate_encoded_bytes']+=1
        with self.assertRaises(outcome.FullOutcomeError):self.review()

    def test_missing_postpublication_or_reset_owner_rejected(self):
        self.value['postpublication_seal']['publication_complete']=False
        with self.assertRaises(outcome.FullOutcomeError):self.review()
        self.value,self.sources=candidate();self.value['postpublication_seal']['original_qpc_descriptor']['owner_start_tick']=0
        with self.assertRaises(outcome.FullOutcomeError):self.review()

    def test_postpublication_actual_tick_at_deadline_rejected(self):
        self.value['postpublication_seal']['final_sample']=sample(901000)
        self.value['postpublication_seal']['native_receipt']=native_fact(901000)
        with self.assertRaises(outcome.FullOutcomeError):self.review()

    def test_candidate_boolean_callback_or_serialized_pass_never_admits(self):
        for item in (True,False,dict(status='PASS',actual_authority=True),self.value,lambda:True,None):
            with self.assertRaisesRegex(outcome.FullOutcomeError,'not implemented'):outcome.require_real_reference_authority(item)


class FileCustodyChecks(unittest.TestCase):
    def test_complete_durable_raw_joins_remain_non_authority(self):
        with tempfile.TemporaryDirectory() as directory:
            value,sources=candidate();snapshot,seal=persist_candidate(directory,value,sources)
            result=outcome.verify_full_outcome_files(value,root=directory,expected_sources=sources,snapshot=snapshot,
                journal_directory='journal',postpublication_seal_binding=seal)
            self.assertIs(result['original_file_bindings_verified'],True)
            for key in ('actual_authority','real_reference_admitted','arrays_decoded','scientific_completion'):
                self.assertIs(result[key],False)

    def test_bound_json_cannot_be_replaced_by_candidate_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            value,sources=candidate();snapshot,seal=persist_candidate(directory,value,sources)
            value['window_joins'][1]['complete_metadata']['normalized_sha256']='f'*64
            with self.assertRaisesRegex(outcome.FullOutcomeError,'Durable window JSON differs'):
                outcome.verify_full_outcome_files(value,root=directory,expected_sources=sources,snapshot=snapshot,
                    journal_directory='journal',postpublication_seal_binding=seal)

    def test_original_journal_inode_must_join_exclusive_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            value,sources=candidate();snapshot,seal=persist_candidate(directory,value,sources)
            value['journal']['publications'][0]['original_file_identity']['inode']+=1
            with self.assertRaisesRegex(outcome.FullOutcomeError,'exclusive-created inode'):
                outcome.verify_full_outcome_files(value,root=directory,expected_sources=sources,snapshot=snapshot,
                    journal_directory='journal',postpublication_seal_binding=seal)

    def test_original_byte_identical_replace_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'source.py';path.write_bytes(b'original source')
            bindings=[bound('source.py',b'original source')]
            snapshot=outcome.capture_original_files(root,bindings)
            old=path.stat();path.rename(root/'original_preserved.py')
            path.write_bytes(b'original source');os.utime(path,ns=(old.st_atime_ns,old.st_mtime_ns))
            with self.assertRaisesRegex(outcome.FullOutcomeError,'custody changed'):outcome.verify_original_files(snapshot,root,bindings)

    def test_original_inplace_content_and_mtime_change_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'source.py';path.write_bytes(b'source')
            bindings=[bound('source.py',b'source')];snapshot=outcome.capture_original_files(root,bindings)
            path.write_bytes(b'SOURCE')
            with self.assertRaises(outcome.FullOutcomeError):outcome.verify_original_files(snapshot,root,bindings)

    def test_snapshot_missing_source_and_forged_identity_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'source.py').write_bytes(b'source')
            bindings=[bound('source.py',b'source')];snapshot=outcome.capture_original_files(root,bindings)
            self.assertFalse(outcome.verify_original_files(snapshot,root,bindings)['arrays_decoded'])
            snapshot['entries'][0]['identity']['inode']=True
            with self.assertRaises(outcome.FullOutcomeError):outcome.verify_original_files(snapshot,root,bindings)
            snapshot['entries']=[]
            with self.assertRaises(outcome.FullOutcomeError):outcome.verify_original_files(snapshot,root,bindings)

    def test_duplicate_path_traversal_and_wrong_empty_digest_rejected(self):
        for rows in ([bound('../source.py')],[bound('source.py'),bound('source.py')],[dict(path='empty.log',bytes=0,sha256='a'*64)]):
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(outcome.FullOutcomeError):outcome.capture_original_files(directory,rows)

    def test_duplicate_json_and_npz_decode_forbidden(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);payload=b'{"a":1,"a":2}'
            (root/'metadata.json').write_bytes(payload)
            with self.assertRaisesRegex(outcome.FullOutcomeError,'Duplicate'):outcome._strict_json_file(root,bound('metadata.json',payload))
            (root/'output.npz').write_bytes(b'opaque')
            with self.assertRaisesRegex(outcome.FullOutcomeError,'never decoded'):outcome._strict_json_file(root,bound('output.npz',b'opaque'))


class DirectCPUStopChecks(unittest.TestCase):
    def review(self, capture):
        return outcome.review_cpu_stop_capture(capture,expected_runtime_profile=capture['runtime_profile'],
                                                expected_sources=capture['source_bindings'])

    def test_original_intended_stop_is_explicitly_not_full_completion(self):
        review=self.review(native_capture(stopped=True))
        self.assertIs(review['intended_stop_verified'],True)
        for field in ('actual_authority','full_job_complete','scientific_completion','execution_ready',
                      'runtime_file_custody_verified','worker_artifact_bytes_verified','arrays_decoded'):
            self.assertIs(review[field],False)

    def test_failure_before_trigger_and_cleanup_failures_cannot_be_fixture_pass(self):
        for section,field,replacement in (('supervisor','primary_failure',dict(label='supervision',failure_type='ValueError',message='startup failed')),
                ('supervisor','secondary_failures',[dict(label='cleanup',failure_type='ValueError',message='failed')]),
                ('supervisor','stop_reason','SUPERVISION_OR_LAUNCH_ERROR'),('capture','cpu_stop_trigger_milliseconds',0),
                ('capture','supervision_error','failed')):
            capture=native_capture(stopped=True);target=capture if section=='capture' else capture[section];target[field]=replacement
            with self.assertRaises(outcome.FullOutcomeError):self.review(capture)

    def test_console_third_member_and_arbitrary_python_sibling_are_rejected(self):
        capture=native_capture(stopped=True);row=copy.deepcopy(capture['supervisor']['native_member_observations'][1])
        row['pid']=104;row['exe']=str(Path(sys.executable).parent/'conhost.exe');capture['supervisor']['native_member_observations'].append(row)
        with self.assertRaises(outcome.FullOutcomeError):self.review(capture)
        capture=native_capture(stopped=True);capture['supervisor']['native_member_observations'][1]['ppid']=101
        with self.assertRaises(outcome.FullOutcomeError):self.review(capture)

    def test_command_role_executable_and_birth_must_join(self):
        for field,replacement in (('exe',str(Path(sys.executable).parent/'other.exe')),('create_time',9.0),('cmdline',['python.exe','-c','pass'])):
            capture=native_capture(stopped=True);capture['supervisor']['native_member_observations'][1][field]=replacement
            with self.assertRaises(outcome.FullOutcomeError):self.review(capture)
        capture=native_capture(stopped=True);capture['command'][1]='-E'
        with self.assertRaises(outcome.FullOutcomeError):self.review(capture)

    def test_runtime_flags_version_and_positive_image_binding_are_exact(self):
        for field,replacement in (('base_version',[3,9,13.0]),('base_version',[3,9,True]),('launch_flags',['-I','-B']),
                ('worker_creation_flags',12.0),('child_creation_flags',True),('execution_ready',True)):
            capture=native_capture(stopped=True);capture['runtime_profile'][field]=replacement
            with self.assertRaises(outcome.FullOutcomeError):self.review(capture)
        capture=native_capture(stopped=True);capture['runtime_profile']['image_bindings'][0].update(bytes=0,sha256=outcome.EMPTY_SHA256)
        with self.assertRaises(outcome.FullOutcomeError):self.review(capture)

    def test_runtime_load_cache_path_digest_and_module_closure_cannot_drift(self):
        for field,replacement in (('source_bytecode_cache_bypassed',False),('native_extension_exact_path',False),('profile','f'*64),('actual_authority',True)):
            capture=native_capture(stopped=True);capture['runtime_load_receipt'][field]=replacement
            with self.assertRaises(outcome.FullOutcomeError):self.review(capture)
        for field,replacement in (('path',str(Path(sys.executable).absolute())),('sha256','f'*64),('name','psutil.other')):
            capture=native_capture(stopped=True);capture['runtime_load_receipt']['modules'][0][field]=replacement
            with self.assertRaises(outcome.FullOutcomeError):self.review(capture)

    def test_runtime_snapshot_and_source_closure_are_complete(self):
        capture=native_capture(stopped=True);capture['runtime_snapshot']['files'].pop()
        with self.assertRaises(outcome.FullOutcomeError):self.review(capture)
        capture=native_capture(stopped=True);capture['runtime_snapshot']['files'][0]['inode']=True
        with self.assertRaises(outcome.FullOutcomeError):self.review(capture)
        capture=native_capture(stopped=True);row=next(row for row in capture['source_bindings'] if row['path']=='.venv/pyvenv.cfg');row['sha256']='f'*64
        with self.assertRaises(outcome.FullOutcomeError):self.review(capture)

    def test_missing_or_drifted_child_handshake_and_telemetry_are_rejected(self):
        for field,replacement in (('nonce','f'*32),('parent',dict(pid=101,create_time=10.0)),('model_calls',True),('sample',sample(4000))):
            capture=native_capture(stopped=True);capture['child_artifact_metadata'][field]=replacement
            with self.assertRaises(outcome.FullOutcomeError):self.review(capture)
        for field,replacement in (('field_calls',1),('cuda_allocated_bytes',1),('worker_tree_rss_bytes',0),('sample',sample(4000))):
            capture=native_capture(stopped=True);capture['worker_resources'][field]=replacement
            with self.assertRaises(outcome.FullOutcomeError):self.review(capture)
        capture=native_capture(stopped=True);capture['child_artifact_metadata']=None
        with self.assertRaises(outcome.FullOutcomeError):self.review(capture)

    def test_native_artifacts_require_exact_e187_namespace_and_all_handshakes(self):
        capture=native_capture(stopped=True);capture['worker_artifact_bindings'].pop()
        with self.assertRaises(outcome.FullOutcomeError):self.review(capture)
        capture=native_capture(stopped=True);capture['raw_log_bindings'][0]['path']='logs/old/worker_stderr.log'
        with self.assertRaises(outcome.FullOutcomeError):self.review(capture)

    def test_zero_binding_exceptions_are_context_specific(self):
        empty=bound('worker_stderr.log',b'');self.assertEqual(outcome.validate_binding(empty,context='log'),empty)
        initializer=bound('utils/__init__.py',b'');self.assertEqual(outcome.validate_binding(initializer,context='source'),initializer)
        for value,context in ((empty,'content'),(empty,'source'),(initializer,'content'),(bound('source.py',b''),'source'),(empty,'unknown')):
            with self.assertRaises(outcome.FullOutcomeError):outcome.validate_binding(value,context=context)
        value,sources=candidate();value['window_joins'][0]['output']=bound('window_0001_output.npz',b'')
        with self.assertRaises(outcome.FullOutcomeError):outcome.validate_full_outcome(value,expected_sources=sources)

    def test_original_mixed_snapshot_contexts_cannot_be_relabelled(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'utils').mkdir();(root/'utils/__init__.py').write_bytes(b'');(root/'stderr.log').write_bytes(b'')
            bindings=[bound('stderr.log',b''),bound('utils/__init__.py',b'')]
            contexts={'stderr.log':'log','utils/__init__.py':'source'}
            snapshot=outcome.capture_original_files(root,bindings,binding_contexts=contexts)
            self.assertIs(outcome.verify_original_files(snapshot,root,bindings,binding_contexts=contexts)['actual_authority'],False)
            snapshot['entries'][0]['context']='source'
            with self.assertRaises(outcome.FullOutcomeError):outcome.verify_original_files(snapshot,root,bindings,binding_contexts=contexts)

    def test_runtime_original_image_replacement_even_same_bytes_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);capture=native_capture(stopped=True)
            for row in capture['source_bindings']:
                path=root/row['path'];path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'private synthetic bytes')
            persist_runtime_fixture(root,capture)
            self.assertIs(outcome.verify_runtime_files(capture,root=root,expected_runtime_profile=capture['runtime_profile'])['runtime_file_custody_verified'],True)
            path=Path(capture['runtime_profile']['base_executable']);old=path.stat();path.rename(path.with_name('original_preserved.exe'))
            path.write_bytes(b'private synthetic bytes');os.utime(path,ns=(old.st_atime_ns,old.st_mtime_ns))
            with self.assertRaises(outcome.FullOutcomeError):outcome.verify_runtime_files(capture,root=root,expected_runtime_profile=capture['runtime_profile'])

    def test_complete_original_cpu_stop_file_joins_remain_nonauthority(self):
        with tempfile.TemporaryDirectory() as directory:
            capture=persist_cpu_stop(directory)
            review=outcome.verify_cpu_stop_files(capture,root=directory,expected_runtime_profile=capture['runtime_profile'],expected_sources=capture['source_bindings'])
            for field in ('intended_stop_verified','runtime_file_custody_verified','worker_artifact_bytes_verified','original_file_bindings_verified'):
                self.assertIs(review[field],True)
            for field in ('actual_authority','full_job_complete','scientific_completion','arrays_decoded','training_authorized'):
                self.assertIs(review[field],False)

    def test_durable_stop_metadata_cannot_be_replaced_with_consistent_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            capture=persist_cpu_stop(directory);path=Path(directory)/outcome.CPU_NAMESPACE/'stop_requested.json'
            document=json.loads(path.read_text());document['reason']='OTHER';payload=raw(document);path.write_bytes(payload)
            row=next(row for row in capture['worker_artifact_bindings'] if Path(row['path']).name=='stop_requested.json');row.update(bound(row['path'],payload))
            with self.assertRaisesRegex(outcome.FullOutcomeError,'STOP marker'):
                outcome.verify_cpu_stop_files(capture,root=directory,expected_runtime_profile=capture['runtime_profile'],expected_sources=capture['source_bindings'])

    def test_original_child_and_stdout_facts_must_match_native_owner_birth(self):
        for filename,field,replacement in (('cpu_child_identity.json','nonce','f'*32),('worker_stdout.log','pid',104)):
            with tempfile.TemporaryDirectory() as directory:
                capture=persist_cpu_stop(directory);path=Path(directory)/outcome.CPU_NAMESPACE/filename
                document=json.loads(path.read_text());document[field]=replacement;payload=raw(document);path.write_bytes(payload)
                rows=capture['raw_log_bindings'] if filename.endswith('.log') else capture['worker_artifact_bindings']
                binding=next(row for row in rows if Path(row['path']).name==filename);binding.update(bound(binding['path'],payload))
                with self.assertRaises(outcome.FullOutcomeError):
                    outcome.verify_cpu_stop_files(capture,root=directory,expected_runtime_profile=capture['runtime_profile'],expected_sources=capture['source_bindings'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
