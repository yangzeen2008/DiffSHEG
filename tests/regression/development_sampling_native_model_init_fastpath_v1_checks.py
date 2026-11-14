"""Three CPU controls for the E204 actor delta; no native/model/GPU calls.

The controls compare the complete actor AST to the frozen original after only
declared adaptations and exercise private metadata seams with explicit mocks.
Invented records are not registered entries, Jobs or execution capabilities.
"""
import ast
import copy
from pathlib import Path
import re
import unittest
from unittest import mock

from assets import development_sampling_native_model_init_bootstrap_v4 as boot
from assets import development_sampling_identity_plan_v1 as planning
from assets import development_sampling_process_observer_v1 as observer
from assets import development_sampling_export_size_v1 as exporting

ROOT = Path(__file__).absolute().parents[2]
MAPPING = {
    'development_sampling_native_model_init_bootstrap_v3':'development_sampling_native_model_init_bootstrap_v4',
    'development_sampling_native_model_init_parent_v3':'development_sampling_native_model_init_parent_v4',
    'development_sampling_native_model_init_worker_v3':'development_sampling_native_model_init_worker_v4',
    'development_sampling_model_init_admission_v3':'development_sampling_model_init_admission_v4',
    'development_sampling_actual_model_monitor_v3':'development_sampling_actual_model_monitor_v4',
    'development_sampling_native_gpu_target_v3':'development_sampling_native_gpu_target_v4',
    'development_sampling_inference_source_loader_v4':'development_sampling_inference_source_loader_v5',
    'development_sampling_source_bound_model_init_backend_v3':'development_sampling_source_bound_model_init_backend_v4',
    'probe_development_sampling_native_model_init_v3':'probe_development_sampling_native_model_init_v4',
    'logs/e201_native_model_init_20261011':'logs/e204_guard_fastpath_model_init_20261012',
}
EXTRA_SOURCES = {
    'assets/development_sampling_identity_plan_v1.py',
    'assets/development_sampling_process_observer_v1.py',
    'assets/development_sampling_export_size_v1.py',
}
RECORD_KEYS = {'identity_plan','identity_plan_receipt','identity_plan_compile_attempts',
    'identity_plan_compilations','process_observer_invocations','process_parent_query_receipts'}
RECEIPT_KEYS = {'identity_plan','identity_plan_compile_attempts','identity_plan_compilations',
    'process_observer_invocations','process_parent_query_receipts','process_parent_query_receipt_cap',
    'process_parent_query_receipt_scope','export_observation_policy'}


def _dump(node):
    return ast.dump(node,include_attributes=False)


def _functions(tree):
    return {node.name:node for node in tree.body if isinstance(node,ast.FunctionDef)}


def _mechanical(actor):
    path=ROOT/('assets/development_sampling_native_model_init_'+actor+'_v3.py')
    text=path.read_text(encoding='utf8')
    pattern=re.compile('|'.join(re.escape(key) for key in MAPPING))
    return ast.parse(pattern.sub(lambda match:MAPPING[match.group(0)],text))


def _candidate(actor):
    return ast.parse((ROOT/('assets/development_sampling_native_model_init_'+actor+'_v4.py')).read_text(encoding='utf8'))


def _call_name(call):
    if not isinstance(call,ast.Call):return ''
    if isinstance(call.func,ast.Name):return call.func.id
    if isinstance(call.func,ast.Attribute):return call.func.attr
    return ''


class _DeclaredBootstrapDelta(ast.NodeTransformer):
    def __init__(self,case,old):
        self.case,self.old,self.scope=case,_functions(old),None
        self.extra_sources_seen=0;self.export_calls=0;self.observer_calls=0
        self.plan_setup_seen=0

    def visit_Module(self,node):
        node.body=[member for member in node.body
            if not (isinstance(member,ast.FunctionDef) and member.name in ('export_bytes','_process_observation'))
            and not (isinstance(member,ast.Assign) and any(isinstance(target,ast.Name)
                and target.id in ('PROCESS_PARENT_QUERY_RECEIPT_CAP','EXPORT_OBSERVATION_POLICY') for target in member.targets))]
        return self.generic_visit(node)

    def visit_Assign(self,node):
        if any(isinstance(target,ast.Name) and target.id=='MINIMUM_SOURCES' for target in node.targets):
            self.case.assertIsInstance(node.value,ast.Set)
            seen={value.value for value in node.value.elts if isinstance(value,ast.Constant)
                and value.value in EXTRA_SOURCES}
            self.case.assertEqual(seen,EXTRA_SOURCES)
            self.extra_sources_seen+=len(seen)
            node.value.elts=[value for value in node.value.elts
                if not isinstance(value,ast.Constant) or value.value not in EXTRA_SOURCES]
        return self.generic_visit(node)

    def visit_FunctionDef(self,node):
        previous=self.scope;self.scope=node.name
        if node.name=='_identity_checks':
            expected=ast.parse("""def _identity_checks(r):
    from assets import development_sampling_identity_plan_v1 as metadata
    observed = metadata.check_plan(r['identity_plan'])
    r['identity_pass_invocations'] += 1
    r['identity_pass_last_result'] = observed
""").body[0]
            self.case.assertEqual(_dump(node),_dump(expected))
            self.scope=previous
            return copy.deepcopy(self.old['_identity_checks'])
        if node.name=='register_current_worker':
            added=ast.parse("""from assets import development_sampling_identity_plan_v1 as metadata
r['identity_plan_compile_attempts'] += 1
r['identity_plan'] = metadata.compile_plan(protocol['sources'],protocol['runtime_snapshot']['files'],root=ROOT)
r['identity_plan_compilations'] += 1
r['identity_plan_receipt'] = r['identity_plan'].receipt()
""").body
            attempts=[item for item in node.body if isinstance(item,ast.Try)]
            self.case.assertEqual(len(attempts),1)
            self.case.assertEqual([_dump(value) for value in attempts[0].body[:5]],[_dump(value) for value in added])
            attempts[0].body=attempts[0].body[5:];self.plan_setup_seen+=1
        result=self.generic_visit(node);self.scope=previous
        return result

    def visit_Call(self,node):
        if isinstance(node.func,ast.Name) and node.func.id=='export_bytes':
            self.case.assertEqual((node.args,node.keywords),([],[]));self.export_calls+=1
            target='support' if self.scope=='publish_atomic' else "r['support']"
            return ast.parse(target+'.export_bytes(OUT)',mode='eval').body
        if isinstance(node.func,ast.Name) and node.func.id=='_process_observation':
            self.case.assertEqual(self.scope,'_check');self.observer_calls+=1
            role='OWNER' if self.observer_calls==1 else 'WORKER'
            self.case.assertEqual([_dump(value) for value in node.args],
                [_dump(value) for value in ast.parse("(r,ctx['owner']['pid'])" if role=='OWNER' else '(r,os.getpid())',mode='eval').body.elts])
            self.case.assertEqual([(value.arg,value.value.value) for value in node.keywords],[('role',role)])
            pid="ctx['owner']['pid']" if role=='OWNER' else 'os.getpid()'
            return ast.parse("native._observe_process(r['psutil'],api,"+pid+')',mode='eval').body
        if isinstance(node.func,ast.Name) and node.func.id=='dict':
            keys=RECORD_KEYS if self.scope=='register_current_worker' else RECEIPT_KEYS if self.scope=='receipt' else set()
            present=[value.arg for value in node.keywords if value.arg in keys]
            if present:
                self.case.assertEqual(set(present),keys)
                self.case.assertEqual(len(present),len(keys))
                node.keywords=[value for value in node.keywords if value.arg not in keys]
        return self.generic_visit(node)


class _DeclaredParentDelta(ast.NodeTransformer):
    def __init__(self,case,old):
        self.case,self.old,self.block_seen,self.export_calls=case,_functions(old),0,0

    def visit_Assign(self,node):
        if any(isinstance(target,ast.Name) and target.id=='process_parent_query_receipts' for target in node.targets):
            self.case.assertEqual(_dump(node.value),_dump(ast.parse('[]',mode='eval').body))
            return None
        return self.generic_visit(node)

    def visit_FunctionDef(self,node):
        if node.name=='run':
            expected=ast.parse("""from assets import development_sampling_process_observer_v1 as observer
owner_result,owner_query=observer.observe_process_with_receipt(psutil,record['api'],os.getpid())
owner,owner_argv,unused=owner_result
process_parent_query_receipts.append(dict(role='OWNER',pid=os.getpid(),returned=True,query=owner_query))
worker_result,worker_query=observer.observe_process_with_receipt(psutil,record['api'],process.pid,handle=binding['handle_value'])
worker,worker_argv,unused=worker_result
process_parent_query_receipts.append(dict(role='WORKER',pid=process.pid,returned=True,query=worker_query))
""").body
            original=ast.parse("""owner,owner_argv,unused=native._observe_process(psutil,record['api'],os.getpid())
worker,worker_argv,unused=native._observe_process(psutil,record['api'],process.pid,handle=binding['handle_value'])
""").body
            for item in ast.walk(node):
                if isinstance(item,(ast.With,ast.Try)):
                    for index,value in enumerate(item.body):
                        if isinstance(value,ast.ImportFrom) and value.module=='assets' and any(alias.name=='development_sampling_process_observer_v1' for alias in value.names):
                            self.case.assertEqual([_dump(value) for value in item.body[index:index+7]],[_dump(value) for value in expected])
                            item.body[index:index+7]=original;self.block_seen+=1
                            break
        return self.generic_visit(node)

    def visit_For(self,node):
        if isinstance(node.target,ast.Name) and node.target.id=='name' and isinstance(node.iter,ast.Tuple):
            values=[value.value for value in node.iter.elts if isinstance(value,ast.Constant)]
            extras=['process_basic_information_receipt','process_observer_parent_receipt','native_observer_close_failure']
            if any(value in extras for value in values):
                self.case.assertEqual(values[-3:],extras)
                node.iter.elts=node.iter.elts[:-3]
        return self.generic_visit(node)

    def visit_Call(self,node):
        if (isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name)
                and node.func.value.id=='boot' and node.func.attr=='export_bytes'):
            self.case.assertEqual((node.args,node.keywords),([],[]));self.export_calls+=1
            return ast.parse('support.export_bytes(OUT)',mode='eval').body
        if isinstance(node.func,ast.Name) and node.func.id=='dict':
            extras={'process_parent_query_receipts','export_observation_policy'}
            present=[value.arg for value in node.keywords if value.arg in extras]
            if present:
                self.case.assertEqual(set(present),extras)
                node.keywords=[value for value in node.keywords if value.arg not in extras]
        return self.generic_visit(node)


class NativeModelInitFastpathChecks(unittest.TestCase):
    def test_actor_changes_are_declared_and_remaining_ast_matches_original(self):
        old=_mechanical('bootstrap');new=_candidate('bootstrap')
        normalized=_DeclaredBootstrapDelta(self,old)
        restored=normalized.visit(copy.deepcopy(new))
        self.assertEqual(_dump(restored),_dump(old))
        self.assertEqual((normalized.extra_sources_seen,normalized.export_calls,normalized.observer_calls,normalized.plan_setup_seen),(3,3,2,1))
        old_parent=_mechanical('parent');parent_delta=_DeclaredParentDelta(self,old_parent)
        self.assertEqual(_dump(parent_delta.visit(_candidate('parent'))),_dump(old_parent))
        self.assertEqual((parent_delta.block_seen,parent_delta.export_calls),(1,1))
        self.assertEqual(_dump(_candidate('worker')),_dump(_mechanical('worker')))
        # Complete native close, deadlines, STOP, source raw reader and final SHA
        # functions therefore remain equal, not just selected success markers.
        old_functions,new_functions=_functions(old),_functions(new)
        for name in ('_sample','_stop','read_raw','read_source','validate_context','observe_active',
                     'close_current_worker','require_current_worker','enable_frameworks','describe'):
            with self.subTest(function=name):
                self.assertEqual(_dump(new_functions[name]),_dump(old_functions[name]))
        self.assertEqual(boot.DIAGNOSTIC_CAPS,dict(wall_seconds=240,host_rss_bytes=4<<30,field_calls=0))
        self.assertEqual(boot.OUTER_WATCHDOG,dict(wall_seconds=270,host_rss_bytes=4<<30,poll_seconds=.01,cleanup_seconds=2))

    def test_identity_plan_is_registered_once_and_every_check_reads_fresh_metadata(self):
        token=object();first=dict(round=1,actual_authority=False);second=dict(round=2,actual_authority=False)
        record=dict(identity_plan=token,identity_pass_invocations=0,identity_pass_last_result=None)
        with mock.patch.object(planning,'compile_plan',side_effect=AssertionError('must not compile during a check')) as compile_plan, \
             mock.patch.object(planning,'check_plan',side_effect=[first,second]) as check_plan:
            boot._identity_checks(record);boot._identity_checks(record)
        self.assertEqual(check_plan.call_args_list,[mock.call(token),mock.call(token)])
        compile_plan.assert_not_called()
        self.assertEqual(record['identity_pass_invocations'],2)
        self.assertIs(record['identity_pass_last_result'],second)
        self.assertEqual(first,dict(round=1,actual_authority=False))
        bad=dict(identity_plan=object(),identity_pass_invocations=0,identity_pass_last_result=None)
        with self.assertRaises(planning.IdentityPlanError):boot._identity_checks(bad)
        self.assertEqual(bad['identity_pass_invocations'],0)
        self.assertIsNone(bad['identity_pass_last_result'])
        registered=_functions(_candidate('bootstrap'))['register_current_worker']
        compile_calls=[value for value in ast.walk(registered) if isinstance(value,ast.Call) and _call_name(value)=='compile_plan']
        self.assertEqual(len(compile_calls),1)
        self.assertEqual(_dump(compile_calls[0]),_dump(ast.parse("metadata.compile_plan(protocol['sources'],protocol['runtime_snapshot']['files'],root=ROOT)",mode='eval').body))
        self.assertTrue(any(isinstance(value,ast.For) and any(_call_name(item)=='read_source' for item in ast.walk(value))
            and value.lineno<compile_calls[0].lineno for value in ast.walk(registered)))
        self.assertTrue(any(isinstance(value,ast.Call) and _call_name(value)=='recheck_runtime'
            and value.lineno<compile_calls[0].lineno for value in ast.walk(registered)))
        self.assertTrue(any(isinstance(value,ast.Assign) and any(isinstance(target,ast.Subscript)
            and isinstance(target.value,ast.Name) and target.value.id=='_ENTRIES' for target in value.targets)
            and value.lineno<compile_calls[0].lineno for value in ast.walk(registered)))
        class_node=next(value for value in _candidate('bootstrap').body if isinstance(value,ast.ClassDef) and value.name=='NativeWorkerObservation')
        terminal=next(value for value in class_node.body if isinstance(value,ast.FunctionDef) and value.name=='recheck_inputs')
        original_class=next(value for value in _mechanical('bootstrap').body if isinstance(value,ast.ClassDef) and value.name=='NativeWorkerObservation')
        old_terminal=next(value for value in original_class.body if isinstance(value,ast.FunctionDef) and value.name=='recheck_inputs')
        self.assertEqual(_dump(terminal),_dump(old_terminal))

    def test_observer_ownership_bounded_failure_facts_export_policy_and_cleanup_are_preserved(self):
        record=dict(psutil=object(),api=object(),process_observer_invocations=0,process_parent_query_receipts=[])
        observed=(dict(pid=17),['synthetic'],4096);query=dict(actual_authority=False,ntstatus=0)
        with mock.patch.object(observer,'observe_process_with_receipt',return_value=(observed,query)) as mocked:
            for _ in range(boot.PROCESS_PARENT_QUERY_RECEIPT_CAP+2):
                self.assertIs(boot._process_observation(record,17,role='OWNER'),observed)
        self.assertEqual(mocked.call_count,66)
        self.assertEqual(mocked.call_args,mock.call(record['psutil'],record['api'],17))
        self.assertEqual(record['process_observer_invocations'],66)
        self.assertEqual(len(record['process_parent_query_receipts']),64)
        query['ntstatus']=-1
        self.assertEqual(record['process_parent_query_receipts'][-1]['query']['ntstatus'],0)
        class OriginalFailure(BaseException):pass
        primary=OriginalFailure('same original first failure')
        primary.process_basic_information_receipt=dict(status='PARENT_QUERY_FAILED',actual_authority=False)
        primary.native_observer_close_failure=dict(close_handle_checked=False)
        with mock.patch.object(observer,'observe_process_with_receipt',side_effect=primary),self.assertRaises(OriginalFailure) as caught:
            boot._process_observation(record,17,role='WORKER')
        self.assertIs(caught.exception,primary)
        self.assertEqual(record['process_observer_invocations'],67)
        self.assertEqual(len(record['process_parent_query_receipts']),64)
        partial=record['process_parent_query_receipts'][-1]
        self.assertIs(partial['returned'],False)
        self.assertEqual(partial['process_basic_information_receipt'],primary.process_basic_information_receipt)
        self.assertEqual(partial['native_observer_close_failure'],primary.native_observer_close_failure)
        with mock.patch.object(exporting,'export_bytes',side_effect=[123,456]) as exported:
            self.assertEqual(boot.export_bytes(),123);self.assertEqual(boot.export_bytes(),456)
        self.assertEqual(exported.call_args_list,[mock.call(boot.OUT),mock.call(boot.OUT)])
        policy=boot.EXPORT_OBSERVATION_POLICY
        self.assertEqual(policy['namespace'],boot.NAMESPACE)
        self.assertEqual(policy['directory_cache_scope'],'ONE_CALL_FIRST_USE_ONLY')
        self.assertEqual(policy['file_observations'],['lstat','stat_follow_symlinks_false','final_stat'])
        for key in ('persistent_cache','atomic_snapshot','repeated_directory_observation_equivalent','actual_authority'):
            self.assertIs(policy[key],False)
        self.assertEqual(boot.PROCESS_PARENT_QUERY_RECEIPT_CAP,64)
        for actor,function in (('bootstrap','close_current_worker'),('parent','_cleanup_original')):
            self.assertEqual(_dump(_functions(_candidate(actor))[function]),_dump(_functions(_mechanical(actor))[function]))
        self.assertEqual(boot.describe(),dict(status='DESCRIBE_ONLY_NO_IO',native_calls=0,
            process_launches=0,model_calls=0,actual_authority=False,gpu_capability_issued=False,
            scientific_completion=False))
