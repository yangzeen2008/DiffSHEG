"""E228 integration controls in isolated scripted source namespaces.

No production native registry is populated. No Native/GPU/model API or actor
entry executes. Original initializer leaves use the frozen closed fake fixture;
its old test methods are never called or counted as fresh controls.
"""
import ast
import builtins
import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

from tests.regression.development_sampling_owned_job_construction_v1_checks import _Fixture
from tests.regression.development_sampling_owned_stop_v1_checks import owner_fixture

ROOT = Path(__file__).absolute().parents[2]
CUSTODY = 'assets/development_sampling_native_custody_v4.py'
STOP = 'assets/development_sampling_owned_stop_v2.py'
NATIVE_NAMESPACE = 'logs/e228_native_executor_candidate_20261012'
CASE_FACTS = {}


def save(case, **facts):
    if case in CASE_FACTS:
        raise ValueError('One completed fact per named control')
    CASE_FACTS[case] = dict(CPU_control_only=True, synthetic_only=True,
        source_execution_origin='ISOLATED_SCRIPTED_SOURCE_NAMESPACE',
        native_calls=0, gpu_calls=0, gpu_queries=0, model_calls=0, process_launches=0,
        optimizer_updates=0, actual_authority=False, can_launch=False,
        physical_resource_release_certified=False, native_registry_modified=False,
        actual_job_created=False, actual_STOP_issued=False, **facts)


def tree(path):
    return ast.parse((ROOT/path).read_bytes(), filename=path)


def definitions(path, importer):
    nodes = [node for node in tree(path).body if not isinstance(node,ast.If)]
    namespace = dict(__file__=str(ROOT/path), __name__='SCRIPTED_'+Path(path).stem,
        __builtins__=dict(vars(builtins), __import__=importer))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),path,'exec'),namespace)
    return namespace


def custody_fixture(*, configure=1, close=(1,)):
    fixture = _Fixture(configure=configure,close=close)
    owned = SimpleNamespace(**fixture.owned_namespace())
    def imports(name, globals=None, locals=None, fromlist=(), level=0):
        if name=='assets':
            if tuple(fromlist)!=('development_sampling_owned_job_construction_v1',):
                raise AssertionError('Closed custody fixture asset import')
            return SimpleNamespace(development_sampling_owned_job_construction_v1=owned)
        return builtins.__import__(name,globals,locals,fromlist,level)
    ns=definitions(CUSTODY,imports)
    descriptor=dict(owner_pid=os.getpid(),owner_nonce='b'*32,wall_seconds=900,
        owner_deadline_tick=9100,owner_start_tick=100,frequency_hz=10)
    clock=SimpleNamespace(sample=lambda:dict(tick=101))
    qpc=SimpleNamespace(validate_descriptor=lambda value:copy.deepcopy(value),
        clock_module=lambda:SimpleNamespace(NativeQPC=lambda:clock),
        require_domain=lambda descriptor,sample:sample['tick'])
    ns['_qpc']=lambda:qpc
    ns['_windows']=lambda:(fixture.ctypes,fixture.ctypes.wintypes,fixture.kernel)
    raw_ids=[]
    ns['_member_ids']=lambda api,handle:list(raw_ids)
    original_call=fixture.call
    def call(name,args):
        if name=='TerminateJobObject':
            fixture.trace.append(dict(api=name,argument_count=len(args)))
            if args!=(301,2):
                raise AssertionError('Original borrowed Job stop arguments')
            return 1
        return original_call(name,args)
    fixture.call=call
    return fixture,ns,descriptor,raw_ids


class ScriptedPath:
    def __init__(self, store, name='directory'):
        self.store,self.name=store,name
    def __truediv__(self,name):
        return ScriptedPath(self.store,name)
    def lstat(self):
        if self.name not in self.store:
            raise FileNotFoundError(self.name)
        return SimpleNamespace()


def intent_fixture(*, present=True):
    descriptor,owner,payload=owner_fixture()
    worker=dict(pid=3,create_time=11.,executable='SCRIPTED/python.exe',parent_pid=1,native_create_time_100ns=201)
    context=dict(schema='e200_original_native_model_init_context_v1',descriptor=descriptor,
        owner=owner,worker=worker,command=['SCRIPTED/worker'],
        job_name='DUPLICATED_ORIGINAL_JOB_'+descriptor['owner_nonce'],query_handle=17,
        source_bindings=[],source_snapshot=[],runtime_profile=dict(base_executable='SCRIPTED/python.exe'),
        runtime_snapshot={},caps={})
    class Job:
        pass
    job=Job();process=object();record=dict(descriptor=descriptor,process=process)
    def registered(value):
        if value is not job:
            raise ValueError('SCRIPTED private local entry identity')
        return record
    native=SimpleNamespace(_job=registered)
    def imports(name, globals=None, locals=None, fromlist=(), level=0):
        if name=='assets' and tuple(fromlist)==('development_sampling_native_custody_v4',):
            return SimpleNamespace(development_sampling_native_custody_v4=native)
        return builtins.__import__(name,globals,locals,fromlist,level)
    ns=definitions(STOP,imports)
    ns['os']=SimpleNamespace(getpid=lambda:1)
    request_raw=json.dumps(context,sort_keys=True).encode()
    request_binding=dict(path=NATIVE_NAMESPACE+'/request_v1.json',bytes=len(request_raw),
        sha256=hashlib.sha256(request_raw).hexdigest())
    intent=ns['_intent_payload'](context,request_binding)
    store={'request_v1.json':request_raw}
    if present:
        store[ns['INTENT_NAME']]=json.dumps(intent,sort_keys=True).encode()
    ns['_namespace']=lambda namespace,root:ScriptedPath(store)
    ns['_read_raw']=lambda path,maximum:dict(raw=store[path.name],identity=dict(device=1,inode=2,
        size=len(store[path.name]),mtime_ns=3,ctime_ns=4))
    calls=[]
    def scripted_issuer(observed_job,observed_process,observed_context,*,namespace,root):
        assert observed_job is job and observed_process is process and observed_context==context
        calls.append('SCRIPTED_PARENT_ISSUER_BOUNDARY')
        store['STOP.json']=json.dumps(payload,sort_keys=True).encode()
        return dict(status='SCRIPTED_OWNER_ISSUER_ONLY',native_authority_issued=False)
    ns['issue_owned_stop']=scripted_issuer
    return ns,context,job,process,store,calls,request_binding


class NativeExecutorComponentsChecks(unittest.TestCase):
    def test_normal_inner_wrapper_delegates_original_owned_checked_close_and_maps_required_field(self):
        fixture,ns,descriptor,unused=custody_fixture()
        checks=[]
        job=ns['create_native_job'](descriptor,check=lambda:checks.append('original_guard'))
        self.assertEqual(len(checks),3)
        result=job.close()
        self.assertIs(result['closed'],True)
        self.assertIs(result['close_handle_checked'],True)
        self.assertEqual(result['owned_factory_close']['return_value'],1)
        self.assertFalse(result['physical_resource_release_certified'])
        with self.assertRaises(ValueError):job.close()
        save(self._testMethodName,checked_close_receipt_field_join=True,
            scripted_guard_calls=len(checks),closed_fake_API_trace=fixture.trace)

    def test_inner_double_failure_recovers_cleanup_only_without_normal_private_job_authority(self):
        fixture,ns,descriptor,raw_ids=custody_fixture(configure=0,close=(0,1))
        with self.assertRaises(OSError) as caught:
            ns['create_native_job'](descriptor,check=lambda:None)
        self.assertIs(caught.exception,fixture.configure_error)
        self.assertTrue(ns['native_job_construction_failed'](caught.exception))
        job=ns['recover_failed_native_job'](caught.exception)
        self.assertIs(type(job),ns['FailedNativeJobCleanup'])
        self.assertNotIsInstance(job,ns['NativeJob'])
        with self.assertRaises(ValueError):ns['_job'](job)
        self.assertFalse(hasattr(job,'duplicate_to'))
        self.assertFalse(hasattr(job,'attach_and_resume'))
        raw_ids[:]=[777]
        self.assertEqual(ns['cleanup_member_ids'](job),[777])
        raw_ids[:]=[]
        job.hard_stop()
        result=job.close()
        self.assertTrue(result['close_handle_checked'])
        self.assertFalse(result['physical_resource_release_certified'])
        with self.assertRaises(ValueError):ns['recover_failed_native_job'](caught.exception)
        save(self._testMethodName,original_exception_identity_preserved=True,
            recovery_not_normal_execution_token=True,complete_raw_members_not_RSS_filter=True,
            separate_cleanup_close_consumer=True,closed_fake_API_trace=fixture.trace)

    def test_original_post_init_budget_veto_is_not_replaced_or_renewed_during_recovery(self):
        fixture,ns,descriptor,unused=custody_fixture(close=(1,))
        error=RuntimeError('SCRIPTED original post-init budget veto');checks=[]
        def check():
            checks.append(1)
            if len(checks)==3:raise error
        with self.assertRaises(RuntimeError) as caught:ns['create_native_job'](descriptor,check=check)
        self.assertIs(caught.exception,error)
        job=ns['recover_failed_native_job'](error)
        self.assertEqual(len(checks),3)
        self.assertTrue(job.close()['close_handle_checked'])
        self.assertEqual(len(checks),3)
        save(self._testMethodName,original_budget_error_identity=True,recovery_does_not_call_normal_guard=True,
            cleanup_new_budget_granted=False,closed_fake_API_trace=fixture.trace)

    def test_wrapper_registration_failure_keeps_already_returned_owned_instance_for_cleanup(self):
        fixture,ns,descriptor,unused=custody_fixture(close=(1,))
        error=RuntimeError('SCRIPTED wrapper registration failure')
        class DeniedRegistry(dict):
            def __setitem__(self,key,value):raise error
        ns['_jobs']=DeniedRegistry()
        with self.assertRaises(RuntimeError) as caught:ns['create_native_job'](descriptor,check=lambda:None)
        self.assertIs(caught.exception,error)
        receipt=ns['native_job_construction_failure_receipt'](error)
        self.assertTrue(receipt['owned_instance_returned_to_native_wrapper'])
        self.assertTrue(ns['recover_failed_native_job'](error).close()['close_handle_checked'])
        save(self._testMethodName,isolated_scripted_registry_failure=True,
            allocated_unreturned_instance_preserved=True,closed_fake_API_trace=fixture.trace)

    def test_constructor_closed_or_unallocated_handle_has_no_live_recovery_or_release_certificate(self):
        fixture,ns,descriptor,unused=custody_fixture(configure=0,close=(1,))
        with self.assertRaises(OSError) as caught:ns['create_native_job'](descriptor,check=lambda:None)
        self.assertIs(caught.exception,fixture.configure_error)
        self.assertIsNone(ns['recover_failed_native_job'](caught.exception))
        self.assertFalse(ns['native_job_construction_failure_receipt'](caught.exception)['physical_resource_release_certified'])
        fixture,ns,descriptor,unused=custody_fixture()
        error=RuntimeError('SCRIPTED guard before allocation')
        with self.assertRaises(RuntimeError):ns['create_native_job'](descriptor,check=lambda:(_ for _ in ()).throw(error))
        self.assertFalse(ns['native_job_construction_failed'](error))
        self.assertEqual(fixture.trace,[])
        save(self._testMethodName,closed_or_unallocated_not_live_job=True,unknown_release_not_upgraded=True)

    def test_copied_errors_JSON_and_forged_cleanup_objects_cannot_issue_or_recover_resources(self):
        fixture,ns,descriptor,unused=custody_fixture(configure=0,close=(0,1))
        with self.assertRaises(OSError) as caught:ns['create_native_job'](descriptor,check=lambda:None)
        for fake in (copy.copy(caught.exception),dict(error=str(caught.exception)),OSError(str(caught.exception))):
            self.assertFalse(ns['native_job_construction_failed'](fake))
            with self.assertRaises(ValueError):ns['recover_failed_native_job'](fake)
        real=ns['recover_failed_native_job'](caught.exception)
        forged=object.__new__(ns['FailedNativeJobCleanup'])
        with self.assertRaises(ValueError):forged.close()
        with self.assertRaises(ValueError):ns['_job'](real)
        with self.assertRaises(ValueError):copy.copy(real)
        self.assertTrue(real.close()['close_handle_checked'])
        save(self._testMethodName,JSON_error_copy_and_cleanup_forge_denied=True)

    def test_close_receipt_bool_unknown_or_false_return_cannot_map_to_checked_release(self):
        fixture,ns,descriptor,unused=custody_fixture()
        good=dict(closed=True,attempted=True,status='RETURNED',return_value=1,original_handle=301,last_error=0)
        self.assertTrue(ns['_validate_owned_close_fact'](good,301))
        self.assertTrue(ns['_validate_owned_close_fact'](dict(good,return_value=-1),301))
        for bad in (dict(good,return_value=True),dict(good,return_value=0),dict(good,status='ENTERED'),
            dict(good,attempted=False),dict(good,closed=False),dict(good,original_handle=302)):
            with self.assertRaises(ValueError):ns['_validate_owned_close_fact'](bad,301)
        self.assertEqual(fixture.trace,[])
        save(self._testMethodName,typed_observed_success_required=True,no_metadata_release_upgrade=True)

    def test_metadata_intent_parent_boundary_and_outer_consumer_are_separate_source_operations(self):
        ns,context,job,process,store,calls,unused=intent_fixture()
        result=ns['issue_if_requested'](job,process,context,namespace=NATIVE_NAMESPACE)
        self.assertTrue(result['intent_accepted'])
        self.assertTrue(result['STOP_issued'])
        self.assertEqual(calls,['SCRIPTED_PARENT_ISSUER_BOUNDARY'])
        consumed=ns['consume_stop_file'](NATIVE_NAMESPACE,descriptor=context['descriptor'],owner=context['owner'])
        self.assertTrue(consumed['metadata_only'])
        self.assertFalse(consumed['native_authority_issued'])
        self.assertFalse(consumed['cleanup_authority_issued'])
        with self.assertRaises(ValueError):ns['consume_stop_file'](NATIVE_NAMESPACE,descriptor=context['descriptor'],owner=context['owner'])
        save(self._testMethodName,scripted_intent_to_owner_boundary_to_outer_metadata=True,
            actual_public_native_issuer_not_executed=True,production_registry_not_populated=True)

    def test_absent_or_wrong_context_intent_never_calls_owner_issuer(self):
        ns,context,job,process,store,calls,bound=intent_fixture(present=False)
        self.assertIsNone(ns['issue_if_requested'](job,process,context,namespace=NATIVE_NAMESPACE))
        self.assertEqual(calls,[])
        value=ns['_intent_payload'](context,bound);value['owner_nonce']='c'*32
        store[ns['INTENT_NAME']]=json.dumps(value).encode()
        with self.assertRaises(ValueError):ns['issue_if_requested'](job,process,context,namespace=NATIVE_NAMESPACE)
        self.assertEqual(calls,[])
        with self.assertRaises(ValueError):ns['issue_if_requested'](job,process,context,namespace=NATIVE_NAMESPACE)
        save(self._testMethodName,absent_request_no_issuance=True,foreign_intent_spent_without_issuance=True)

    def test_expired_or_identity_failed_owner_boundary_preserves_first_error_and_intent_partial(self):
        ns,context,job,process,store,calls,unused=intent_fixture()
        error=RuntimeError('SCRIPTED expired original owner')
        def deny(*args,**kwargs):raise error
        ns['issue_owned_stop']=deny
        with self.assertRaises(RuntimeError) as caught:ns['issue_if_requested'](job,process,context,namespace=NATIVE_NAMESPACE)
        self.assertIs(caught.exception,error)
        self.assertTrue(error.owned_stop_intent_observation['intent_accepted'])
        self.assertFalse(error.owned_stop_intent_observation['STOP_issued'])
        self.assertNotIn('STOP.json',store)
        save(self._testMethodName,scripted_expired_owner_not_renewed=True,original_error_and_partial_kept=True,
            caller_original_finally_cleanup_still_required=True)

    def test_intent_requires_exact_request_raw_binding_and_is_not_a_native_job_token(self):
        ns,context,job,process,store,calls,bound=intent_fixture()
        good=ns['_intent_payload'](context,bound)
        self.assertTrue(good['metadata_intent_only'])
        for bad in (dict(good,owner_pid=True),dict(good,stop=1),dict(good,metadata_intent_only=1),
            dict(good,request_binding=dict(bound,bytes=True)),dict(good,request_binding=dict(bound,sha256='0'*64))):
            with self.assertRaises(ValueError):ns['_validate_intent'](bad,context,bound)
        with self.assertRaises(ValueError):ns['issue_if_requested'](good,process,context,namespace=NATIVE_NAMESPACE)
        self.assertEqual(calls,[])
        save(self._testMethodName,typed_raw_request_intent_joins=True,metadata_not_inner_owner_custody=True)

    def test_debug_and_process_observer_use_new_registry_with_old_native_algorithm_preserved(self):
        for old,new,replacements in (
            ('assets/development_sampling_model_init_debug_pump_v2.py','assets/development_sampling_model_init_debug_pump_v3.py',
                [('development_sampling_native_custody_v3','development_sampling_native_custody_v4')]),
            ('assets/development_sampling_process_observer_v1.py','assets/development_sampling_process_observer_v2.py',
                [('development_sampling_native_custody_v3','development_sampling_native_custody_v4'),
                 ('development_sampling_process_observer_v1','development_sampling_process_observer_v2')])):
            expected=(ROOT/old).read_text(encoding='utf8')
            for before,after in replacements:expected=expected.replace(before,after)
            self.assertEqual(ast.dump(ast.parse(expected),include_attributes=False),ast.dump(tree(new),include_attributes=False))
        save(self._testMethodName,pure_canonical_helper_migration=True,old_native_algorithm_not_executed=True)

    def test_parent_new_source_wires_original_guard_recovery_raw_empty_and_owned_intent_issuer(self):
        source=tree('assets/development_sampling_native_model_init_parent_v16.py')
        calls=[n for n in ast.walk(source) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
        creations=[n for n in calls if n.func.attr=='create_native_job']
        self.assertEqual(len(creations),1)
        self.assertTrue(any(k.arg=='check' and isinstance(k.value,ast.Name) and k.value.id=='check' for k in creations[0].keywords))
        self.assertEqual(sum(n.func.attr=='recover_failed_native_job' for n in calls),1)
        self.assertEqual(sum(n.func.attr=='cleanup_member_ids' for n in calls),1)
        self.assertEqual(sum(n.func.attr=='issue_if_requested' for n in calls),1)
        self.assertIn('job_construction_error',(ROOT/'assets/development_sampling_native_model_init_parent_v16.py').read_text(encoding='utf8'))
        self.assertIn('development_sampling_native_model_init_parent_v16',(ROOT/STOP).read_text(encoding='utf8'))
        save(self._testMethodName,actual_current_source_call_wiring_checked=True,parent_actor_not_executed=True)

    def test_outer_checked_close_adapter_maps_frozen_factory_return_without_execution_methods(self):
        fixture=_Fixture()
        owned=SimpleNamespace(**fixture.owned_namespace())
        job=owned.create_owned_job(check=lambda:None)
        source=tree('assets/probe_development_sampling_native_model_init_v16.py')
        selected=[node for node in source.body if isinstance(node,ast.FunctionDef)
            and node.name=='_owned_outer_cleanup_adapter']
        self.assertEqual(len(selected),1)
        def imports(name,globals=None,locals=None,fromlist=(),level=0):
            if name=='assets' and tuple(fromlist)==('development_sampling_owned_job_construction_v1',):
                return SimpleNamespace(development_sampling_owned_job_construction_v1=owned)
            raise AssertionError('Closed outer adapter fixture import')
        def require(ok,message):
            if not ok:raise ValueError(message)
        namespace=dict(require=require,__builtins__=dict(vars(builtins),__import__=imports))
        exec(compile(ast.Module(body=selected,type_ignores=[]),'SCRIPTED_OUTER_ADAPTER','exec'),namespace)
        adapter=namespace['_owned_outer_cleanup_adapter'](job)
        self.assertFalse(hasattr(adapter,'attach_and_resume'))
        value=adapter.close()
        self.assertTrue(value['close_handle_checked'])
        self.assertEqual(value['return_value'],1)
        self.assertFalse(value['resource_release_certified'])
        with self.assertRaises(ValueError):adapter.close()
        save(self._testMethodName,actual_outer_adapter_source_under_closed_fake_API=True,
            legacy_cleanup_checked_close_field_join=True,adapter_grants_no_execution_methods=True)

    def test_outer_source_cancellation_publishes_metadata_and_immediately_enters_original_finally(self):
        source=tree('assets/probe_development_sampling_native_model_init_v16.py')
        function=next(node for node in source.body if isinstance(node,ast.FunctionDef)
            and node.name=='_poll_outer_owned_stop')
        calls=[node for node in ast.walk(function) if isinstance(node,ast.Call)]
        attrs=[node.func.attr for node in calls if isinstance(node.func,ast.Attribute)]
        self.assertEqual(attrs.count('write_owner_stop_intent'),1)
        self.assertEqual(attrs.count('consume_stop_file'),1)
        self.assertIn('_native_birth',attrs)
        self.assertNotIn('issue_owned_stop',attrs)
        self.assertNotIn('sleep',attrs)
        self.assertNotIn('wait',attrs)
        last=function.body[-1]
        self.assertIsInstance(last,ast.Raise)
        self.assertEqual(last.exc.args[0].value,'OWNED_STOP')
        text=(ROOT/'assets/probe_development_sampling_native_model_init_v16.py').read_text(encoding='utf8')
        self.assertIn('check=_check_without_stop',text)
        self.assertIn('owned_job.recover_failed_job(state[\'first_error\'])',text)
        self.assertIn('unreturned_job_cleanup_recovered',text)
        save(self._testMethodName,actual_outer_cancel_source_edge_checked=True,
            intent_no_inner_custody_or_native_issuance=True,immediate_finally_no_added_wait_horizon=True,
            constructor_returned_flag_not_upgraded_by_cleanup_recovery=True)

    def test_metadata_intent_publisher_source_uses_scripted_exclusive_IO_and_caller_checks_only(self):
        ns,context,job,process,store,calls,unused=intent_fixture(present=False)
        trace=[];check_calls=[]
        def write(path,raw):
            self.assertNotIn(path.name,store)
            store[path.name]=raw
            trace.append('SCRIPTED_XB_FLUSH_FSYNC')
            return dict(device=1,inode=2,size=len(raw),mtime_ns=3,ctime_ns=4)
        def rename(pending,final):
            self.assertNotIn(final.name,store)
            store[final.name]=store.pop(pending.name)
            trace.append('SCRIPTED_NONREPLACING_RENAME')
        ns['_write_pending']=write
        ns['_rename_nonreplace']=rename
        # The exported-byte leaf is CPU scripted; it observes no real namespace.
        original_import=ns['__builtins__']['__import__']
        def imports(name,globals=None,locals=None,fromlist=(),level=0):
            if name=='assets' and tuple(fromlist)==('development_sampling_export_size_v2',):
                return SimpleNamespace(development_sampling_export_size_v2=SimpleNamespace(export_bytes=lambda directory:0))
            return original_import(name,globals,locals,fromlist,level)
        ns['__builtins__']['__import__']=imports
        result=ns['write_owner_stop_intent'](context,NATIVE_NAMESPACE,check=lambda:check_calls.append(1))
        self.assertTrue(result['metadata_intent_only'])
        self.assertFalse(result['native_authority_issued'])
        self.assertFalse(result['cleanup_authority_issued'])
        self.assertEqual(trace,['SCRIPTED_XB_FLUSH_FSYNC','SCRIPTED_NONREPLACING_RENAME'])
        self.assertEqual(len(check_calls),6)
        self.assertEqual(calls,[])
        with self.assertRaises(ValueError):ns['write_owner_stop_intent'](context,NATIVE_NAMESPACE,check=lambda:None)
        save(self._testMethodName,source_metadata_publisher_only_under_scripted_IO=True,
            real_stop_or_native_authority_not_issued=True,original_caller_checks_not_new_budget=True)

    def test_components_default_paths_do_not_construct_job_publish_intent_or_grant_new_budget(self):
        fixture,ns,descriptor,unused=custody_fixture()
        description=ns['describe']()
        self.assertEqual(fixture.trace,[])
        self.assertFalse(description['actual_authority'])
        stopns,context,job,process,store,calls,unused=intent_fixture(present=False)
        value=stopns['describe']()
        self.assertEqual(value['native_calls'],0)
        self.assertFalse(value['native_authority_issued'])
        self.assertEqual(calls,[])
        save(self._testMethodName,default_no_native_or_publication=True,new_budget_or_release_authority=False)


if __name__=='__main__':
    unittest.main(verbosity=2)
