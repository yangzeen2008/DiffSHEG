"""Synthetic CPU controls for E187; never create a native clock or process."""
from __future__ import annotations

import builtins
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from assets import development_sampling_full_supervisor_v2 as full
from assets import development_sampling_qpc_contract_v1 as qpc
from assets import development_sampling_cpu_runtime_v1 as runtime


def sample(tick=1000):
    return dict(backend=qpc.BACKEND, host_id='a'*64,
        boot_id='01234567-89ab-cdef-0123-456789abcdef', frequency_hz=1000, tick=tick)


def descriptor():
    first = sample()
    return dict(schema=qpc.SCHEMA, **{k:v for k,v in first.items() if k!='tick'},
        owner_nonce='b'*32, owner_pid=31, owner_create_time=100.5,
        owner_start_tick=1000, owner_deadline_tick=901000, wall_seconds=900)


def runtime_profile():
    base=str(Path(__file__).absolute().parent/'python.exe')
    def b(path):return dict(path=path,bytes=10,sha256='a'*64)
    return dict(schema=runtime.SCHEMA,fixture_only=True,execution_ready=False,base_executable=base,
        base_version=[3,9,13],launch_flags=['-I','-S','-B'],worker_creation_flags=12,child_creation_flags=8,
        venv_config_binding=b(runtime.CONFIG_PATH),psutil_bindings=[b(p) for p in sorted(runtime.MODULE_FILES.values())],
        image_bindings=[b(p) for p in sorted([base,str(Path(base).parent/'python39.dll')])])


def context():
    desc = descriptor()
    owner = dict(pid=31, create_time=100.5)
    worker = dict(pid=32, create_time=101.5, ppid=31, exe=runtime_profile()['base_executable'])
    output = str(Path(__file__).absolute().parent/'synthetic-output')
    source = dict(path=full.WORKER_PATH, bytes=100, sha256='c'*64)
    env = dict(DIFFSHEG_FULL_FIXTURE_ONLY='1', CUDA_VISIBLE_DEVICES='',
        DIFFSHEG_OWNER_CAPS_JSON=full.canonical(full.CAPS),
        DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON=full.canonical(desc),
        DIFFSHEG_OWNER_PID='31', DIFFSHEG_OWNER_CREATE_TIME='100.5',
        DIFFSHEG_OWNER_NONCE='b'*32, DIFFSHEG_OWNER_OUTPUT_DIR=output,
        DIFFSHEG_FULL_WORKER_SOURCE_JSON=full.canonical(source),
        DIFFSHEG_FULL_RUNTIME_PROFILE_JSON=full.canonical(runtime_profile()),
        DIFFSHEG_FULL_ACTUAL_EXE=worker['exe'],DIFFSHEG_FULL_LAUNCH_EXE=worker['exe'])
    return env, output, owner, worker, desc


def resources():
    env, output, owner, observed, desc = context()
    return dict(schema=full.RESOURCE_SCHEMA, nonce=desc['owner_nonce'], owner=owner,
        worker={k:observed[k] for k in ('pid','create_time')}, clock_descriptor=desc,
        sample=sample(2000), field_calls=0, cuda_allocated_bytes=0,
        worker_tree_rss_bytes=1048576, fixture_only=True, cpu_only=True)


class Controls(unittest.TestCase):
    def test_full_caps_exact_and_separate_cold200(self):
        self.assertEqual(full.validate_caps(full.CAPS)['field_calls'],10000)
        self.assertEqual(full.SEAL_RESERVE_BYTES,256<<10)
        for name,value in [('field_calls',200),('wall_seconds',900.0),('field_calls',True),
            ('host_rss_bytes',1<<30),('raw_export_bytes',64<<20)]:
            with self.subTest(name=name,value=value):
                altered=copy.deepcopy(full.CAPS);altered[name]=value
                with self.assertRaises(full.SupervisorError):full.validate_caps(altered)

    def test_default_describe_has_no_native_or_source_io(self):
        with mock.patch.object(Path,'open',side_effect=AssertionError('source I/O')), \
             mock.patch.object(full,'_contract',side_effect=AssertionError('native helper')):
            result=full.describe()
        self.assertFalse(result['actual_entry_connected'])
        self.assertEqual(result['actual_gpu_launches'],0)

    def test_actual_entry_refuses_before_native_and_file_reads(self):
        from assets.development_sampling_job_admission_v1 import AdmissionError
        for candidate in (None,True,{},dict(admitted=True),lambda:True):
            with self.subTest(candidate=type(candidate).__name__), \
                 mock.patch.object(full,'_contract',side_effect=AssertionError('native entered')), \
                 mock.patch.object(Path,'open',side_effect=AssertionError('I/O entered')):
                with self.assertRaises(AdmissionError):full.execute_real_job(candidate)

    def test_cli_execute_aliases_refuse_without_native(self):
        for args in (['--execute'],['--cpu-worker'],['--request','any.json'],['--real']):
            with self.subTest(args=args),mock.patch.object(full,'_contract',side_effect=AssertionError()), \
                 mock.patch('sys.stdout',new_callable=io.StringIO):
                self.assertEqual(full.main(args),2)

    def test_original_worker_context_accepts_only_cpu_custody(self):
        env,output,owner,worker,desc=context()
        value=full.validate_cpu_worker_context(env,output=output,owner_observation=owner,
            worker_observation=worker,sample=sample(1100))
        self.assertTrue(value['fixture_only']);self.assertFalse(value['actual_authority'])
        self.assertEqual(value['clock_descriptor'],desc)

    def test_context_bad_owner_nonce_exe_parent_and_scope(self):
        env,output,owner,worker,_=context()
        cases=[]
        for key,value in [('DIFFSHEG_FULL_FIXTURE_ONLY','0'),('CUDA_VISIBLE_DEVICES','0'),
            ('DIFFSHEG_OWNER_NONCE','d'*32),('DIFFSHEG_OWNER_PID','32'),
            ('DIFFSHEG_OWNER_CREATE_TIME','100.500'),('DIFFSHEG_OWNER_OUTPUT_DIR',output+'x'),
            ('DIFFSHEG_OWNER_STARTED_MONOTONIC','1.0')]:
            changed=dict(env);changed[key]=value;cases.append((changed,owner,worker))
        for key,value in [('ppid',30),('ppid',True),('pid',31),('exe','relative.exe'),
                          ('create_time',True)]:
            changed=dict(worker);changed[key]=value;cases.append((env,owner,changed))
        for changed,own,work in cases:
            with self.subTest(changed=changed,work=work):
                with self.assertRaises(full.SupervisorError):
                    full.validate_cpu_worker_context(changed,output=output,
                        owner_observation=own,worker_observation=work,sample=sample(1100))

    def test_context_raw_qpc_deadline_domain_regression(self):
        env,output,owner,worker,_=context()
        for value in (sample(901000),sample(999),dict(sample(1100),host_id='d'*64)):
            with self.subTest(sample=value):
                with self.assertRaises((full.SupervisorError,qpc.QPCContractError)):
                    full.validate_cpu_worker_context(env,output=output,
                        owner_observation=owner,worker_observation=worker,sample=value)

    def test_venv_redirector_context_is_rejected(self):
        env,output,owner,worker,_=context()
        worker.update(ppid=33,ancestor_chain=[dict(pid=33,create_time=101.0,ppid=31,exe=worker['exe']),
            dict(pid=31,create_time=100.5,ppid=30,exe=worker['exe'])])
        with self.assertRaises(full.SupervisorError):full.validate_cpu_worker_context(env,output=output,
            owner_observation=owner,worker_observation=worker,sample=sample(1100))

    def test_native_two_roles_require_complete_child_at_stop(self):
        exe=runtime_profile()['base_executable'];source=str(Path(__file__).absolute().parent/'worker.py')
        owner=dict(pid=10,create_time=10.0)
        def row(pid,parent,role,birth):return dict(pid=pid,create_time=birth,ppid=parent,exe=exe,
            cmdline=[exe,'-I','-S','-B',source,role],first_observed_sample=sample(1100+pid),ownership='WINDOWS_JOB')
        rows={11:row(11,10,'--cpu-worker',11.0),12:row(12,11,'--cpu-child',12.0)}
        kw=dict(original=rows[11],owner=owner,launch_exe=exe,actual_exe=exe,command=rows[11]['cmdline'],
            worker=dict(pid=11,create_time=11.0),descriptor=descriptor())
        self.assertEqual(set(full.validate_native_tree(rows,require_complete=True,**kw)),{'actual_worker','actual_child'})
        self.assertEqual(set(full.validate_native_tree({11:rows[11]},**kw)),{'actual_worker'})
        with self.assertRaises(full.SupervisorError):full.validate_native_tree({11:rows[11]},require_complete=True,**kw)
        for key,value in [('ppid',10),('create_time',10.5),('exe',str(Path(exe).parent/'conhost.exe')),
            ('cmdline',[exe,'-B',source,'--cpu-child']),('first_observed_sample',sample(1000))]:
            changed=copy.deepcopy(rows);changed[12][key]=value
            with self.subTest(key=key),self.assertRaises(full.SupervisorError):full.validate_native_tree(changed,require_complete=True,**kw)
        changed=copy.deepcopy(rows);changed[13]=row(13,11,'--cpu-child',13.0)
        with self.assertRaises(full.SupervisorError):full.validate_native_tree(changed,require_complete=True,**kw)
        with self.assertRaises(full.SupervisorError):full.validate_native_tree(rows,**dict(kw,launch_exe=str(Path(exe).parent/'venv.exe')))

    def test_child_handshake_has_original_clock_runtime_source_and_birth(self):
        env,output,owner,observed,desc=context();work={k:observed[k] for k in ('pid','create_time')}
        child=dict(pid=33,create_time=102.5,exe=observed['exe'],ppid=32)
        source=dict(path=full.WORKER_PATH,bytes=10,sha256='c'*64);receipt=dict(profile='d'*64)
        row=dict(schema='e187_cpu_child_fixture_identity_v2',fixture_only=True,cpu_only=True,nonce=desc['owner_nonce'],clock_descriptor=desc,
            owner=owner,parent=work,worker={k:child[k] for k in ('pid','create_time')},source=source,exe=child['exe'],ppid=32,
            ancestors=[dict(**work,ppid=31,exe=child['exe']),dict(**owner,ppid=30,exe=child['exe'])],
            model_calls=0,runtime_load_receipt=receipt,sample=sample(2000))
        kw=dict(owner=owner,worker=work,child=child,source=source,runtime_receipt=receipt,descriptor=desc,sample=sample(3000))
        self.assertEqual(full.validate_child_metadata(row,**kw),row)
        for key,value in [('nonce','e'*32),('parent',owner),('worker',work),('ppid',31),('model_calls',True),
            ('source',dict(source,bytes=11)),('runtime_load_receipt',{}),('sample',sample(3001)),('clock_descriptor',dict(desc,owner_nonce='e'*32))]:
            changed=copy.deepcopy(row);changed[key]=value
            with self.subTest(key=key),self.assertRaises((full.SupervisorError,qpc.QPCContractError)):full.validate_child_metadata(changed,**kw)

    def test_duplicate_and_nonfinite_environment_json(self):
        for raw in ('{"nonce":"a","nonce":"b"}','{"tick":NaN}'):
            with self.assertRaises(full.SupervisorError):full.strict_json(raw)
        with self.assertRaises(full.SupervisorError):full.strict_json('x'*16385)

    def test_cpu_resources_exact_birth_no_model_claim(self):
        row=resources()
        kwargs={k:row[k] for k in ('owner','worker','nonce')};kwargs['descriptor']=row['clock_descriptor']
        self.assertEqual(full.validate_resources(row,**kwargs),row)
        for key,value in [('field_calls',1),('cuda_allocated_bytes',1),('worker_tree_rss_bytes',True),
                          ('fixture_only',False),('cpu_only',False),('nonce','e'*32)]:
            changed=copy.deepcopy(row);changed[key]=value
            with self.subTest(key=key),self.assertRaises(full.SupervisorError):
                full.validate_resources(changed,**kwargs)
        changed=copy.deepcopy(row);changed['worker']['create_time']=102.5
        with self.assertRaises(full.SupervisorError):full.validate_resources(changed,**kwargs)

    def test_cpu_resources_regression_rejected(self):
        row=resources()
        kwargs={k:row[k] for k in ('owner','worker','nonce')};kwargs['descriptor']=row['clock_descriptor']
        previous=copy.deepcopy(row);previous['sample']=sample(2001)
        with self.assertRaises(full.SupervisorError):full.validate_resources(row,previous=previous,**kwargs)

    def test_each_full_resource_stop_boundary(self):
        desc=descriptor();zero=dict(field_calls=10000,cuda_allocated_bytes=2<<30,
            worker_tree_rss_bytes=8<<30)
        def decide(**kw):
            return full.budget_reason(kw.pop('clock',sample(1100)),desc,rss=kw.pop('rss',8<<30),
                encoded_bytes=kw.pop('export', (32<<20)-(256<<10)),resource=kw.pop('resource',zero))
        self.assertIsNone(decide())
        self.assertEqual(decide(clock=sample(901000)),'WALL_DEADLINE')
        self.assertEqual(decide(rss=(8<<30)+1),'OWNED_RSS_LIMIT')
        self.assertEqual(decide(export=(32<<20)-(256<<10)+1),'ENCODED_EXPORT_LIMIT')
        for key,expected in [('field_calls','FIELD_CALL_LIMIT'),('cuda_allocated_bytes','CUDA_ALLOCATED_LIMIT'),
                             ('worker_tree_rss_bytes','OWNED_RSS_LIMIT')]:
            changed=dict(zero);changed[key]+=1
            self.assertEqual(decide(resource=changed),expected)

    def test_typed_resource_stop_no_bool_clock_fallback(self):
        with self.assertRaises(full.SupervisorError):
            full.budget_reason(sample(),descriptor(),rss=True,encoded_bytes=0)
        bad=dict(descriptor(),owner_deadline_tick=901001)
        with self.assertRaises(qpc.QPCContractError):
            full.budget_reason(sample(),bad,rss=0,encoded_bytes=0)

    def test_stop_primary_preserved_across_cleanup_failure(self):
        ledger=full.FailureLedger();ledger.record('execution:OWNED_STOP_REQUESTED',RuntimeError('STOP'))
        seen={}
        def cleanup(*args,**kwargs):
            seen.update(kwargs)
            return dict(cleanup_errors=[dict(label='close',failure_facts=dict(message='failed'))],
                cleanup_verified=False)
        process=object();job=object();reader=lambda:sample(2000)
        full.cleanup_full_owned(owned=types.SimpleNamespace(cleanup_qpc=cleanup),process=process,
            job=job,ledger={},username='synthetic',helpers=object(),descriptor=descriptor(),
            stop_sample=None,sample_reader=reader,failures=ledger)
        self.assertEqual(ledger.primary['message'],'STOP');self.assertEqual(len(ledger.secondary),1)
        self.assertIsNone(seen['stop_sample']);self.assertIs(seen['sample_reader'],reader)

    def test_checked_close_preserves_original_handle_on_os_failure(self):
        for answer in (0,False):
            calls=[];job=types.SimpleNamespace(handle=111,native_close_verified=False,
                kernel=types.SimpleNamespace(CloseHandle=lambda h:(calls.append(h),answer)[1]))
            with self.assertRaises(full.SupervisorError):full.close_native_job_handle(job)
            self.assertEqual(job.handle,111);self.assertFalse(job.native_close_verified)
            self.assertEqual(calls,[111])

    def test_checked_close_native_return_join_and_no_second_close(self):
        calls=[];job=types.SimpleNamespace(handle=222,native_close_verified=False,
            kernel=types.SimpleNamespace(CloseHandle=lambda h:(calls.append(h),1)[1]))
        self.assertTrue(full.close_native_job_handle(job));self.assertIsNone(job.handle)
        self.assertTrue(full.close_native_job_handle(job));self.assertEqual(calls,[222])

    def test_binding_rejects_noncanonical_and_bool_size(self):
        for path in ('../x','C:/x','a\\b','/absolute','a//b'):
            with self.assertRaises(full.SupervisorError):
                full.validate_binding(dict(path=path,bytes=1,sha256='f'*64))
        with self.assertRaises(full.SupervisorError):
            full.validate_binding(dict(path='a.py',bytes=True,sha256='f'*64))

    def test_complete_sources_reject_missing_supervisor_worker_helpers(self):
        worker=dict(path=full.WORKER_PATH,bytes=10,sha256='a'*64)
        own=dict(path=full.SELF_PATH,bytes=10,sha256='b'*64)
        for rows in ([worker,own],list(full.DEPENDENCIES)+[worker],list(full.DEPENDENCIES)+[own],
            list(full.DEPENDENCIES)+[worker,own,own]):
            with self.assertRaises(full.SupervisorError):full.capture_sources(rows,worker)

    def test_original_same_bytes_replacement_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix='e187-custody-') as temp:
            root=Path(temp).absolute();path=root/'source.py';path.write_bytes(b'fixture source\n')
            row=full.binding(path,root=root);info=path.stat()
            snapshot=[dict(**row,device=info.st_dev,inode=info.st_ino,size=info.st_size,mtime_ns=info.st_mtime_ns)]
            self.assertTrue(full.recheck_sources(snapshot,root=root))
            other=root/'replacement.py';other.write_bytes(path.read_bytes())
            os.utime(other,ns=(info.st_atime_ns,info.st_mtime_ns));os.replace(other,path)
            self.assertEqual(full.binding(path,root=root),row)
            with self.assertRaises(full.SupervisorError):full.recheck_sources(snapshot,root=root)

    def test_exclusive_parent_publication_never_overwrites(self):
        with tempfile.TemporaryDirectory(prefix='e187-exclusive-') as temp:
            path=Path(temp)/'receipt.json'
            full._write_exclusive(path,dict(fixture_only=True,actual_authority=False))
            original=path.read_bytes()
            with self.assertRaises(FileExistsError):full._write_exclusive(path,dict(fixture_only=False))
            self.assertEqual(path.read_bytes(),original)

    def test_cpu_trigger_cannot_request_arbitrary_lifetime(self):
        for trigger in (True,1000,900000,2000.0):
            with self.subTest(trigger=trigger),mock.patch.object(full,'_contract',side_effect=AssertionError('native')):
                with self.assertRaises(full.SupervisorError):
                    full.run_cpu_native_rehearsal('any',source_manifest=[],worker_binding={},
                        runtime_profile={},stop_after_milliseconds=trigger)


if __name__=='__main__':
    unittest.main()
