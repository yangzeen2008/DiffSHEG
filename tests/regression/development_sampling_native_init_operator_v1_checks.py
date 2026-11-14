"""Eight bounded CPU controls for the additive native-init operator.

Import and describe perform no explicit material IO. Explicit controls execute
fresh held operator definitions and synthetic callbacks only; they do not load
Gate2, core actors, Torch, project arrays, or native resources.
"""
from pathlib import Path
import ast
import copy
import hashlib
import io
import json
import os
import stat
import sys
import types
import unittest
from contextlib import redirect_stdout

ROOT = Path(__file__).absolute().parents[2]
OPERATOR_SOURCE = 'assets/probe_development_sampling_native_init_operator_v1.py'
OUTER_SOURCE = 'assets/probe_development_sampling_native_model_init_v19.py'
GATE_SOURCE = 'assets/development_sampling_native_activation_gate_v2.py'
CALLBACKS = ('verify_cpu_archive','publish_authorized_scope','load_outer_token',
             'load_outer_source','run_outer','capture_native_actual')
CASE_NAMES = (
    'test_01_default_and_unknown_cli_are_pure_and_keep_process_argv',
    'test_02_same_owner_sequence_preserves_order_objects_and_scope',
    'test_03_typed_owner_rejects_bool_and_renewed_deadlines_before_publication',
    'test_04_wrong_owner_and_publication_failure_preserve_primary_and_partial',
    'test_05_wrong_raw_source_ownership_blocks_original_outer_dispatch',
    'test_06_outer_failure_survives_terminal_capture_failure',
    'test_07_success_and_failure_attempts_cannot_replay',
    'test_08_fixture_capabilities_reject_native_mode_and_capture_failure_is_not_pass',
)
CASE_FACTS = {}


def _identity(value):
    return dict(device=value.st_dev,inode=value.st_ino,size=value.st_size,
                mtime_ns=value.st_mtime_ns,ctime_ns=value.st_ctime_ns)


def _fresh_operator(label):
    path = ROOT / OPERATOR_SOURCE
    before = path.lstat()
    if (not stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode)
            or getattr(before,'st_file_attributes',0)&0x400 or not 0<before.st_size<=1<<20):
        raise ValueError('Bounded ordinary held operator source required')
    with path.open('rb') as stream:
        if _identity(os.fstat(stream.fileno())) != _identity(before):
            raise ValueError('Original held operator source identity')
        raw = stream.read((1<<20)+1)
        if _identity(os.fstat(stream.fileno())) != _identity(before):
            raise ValueError('Held operator source changed')
    if len(raw)!=before.st_size or _identity(path.lstat())!=_identity(before):
        raise ValueError('Operator source path changed')
    tree = ast.parse(raw,filename=str(path))
    module = types.ModuleType('bounded_cpu_operator_fixture_'+label)
    module.__file__ = str(path)
    module.__package__ = None
    exec(compile(raw,str(path),'exec',dont_inherit=True),vars(module))
    binding = dict(path=OPERATOR_SOURCE,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    return module,tree,binding


def _owner():
    start = 1000000
    return dict(pid=os.getpid(),nonce='11111111-1111-4111-8111-111111111111',
        started_monotonic_ns=start,diagnostic_deadline_monotonic_ns=start+240*10**9,
        outer_deadline_monotonic_ns=start+270*10**9)


class FixtureFailure(ValueError):
    pass


class ScriptedProviders:
    def __init__(self, owner, *, fail_stage=None, primary=None, capture_error=None, wrong_source=False):
        self.original_owner = copy.deepcopy(owner)
        self.fail_stage,self.primary,self.capture_error = fail_stage,primary,capture_error
        self.wrong_source = wrong_source
        self.calls = []
        self.args = {}
        self.token = object()
        self.held_outer = object()
        self.raw_source_facts = dict(source_binding=dict(path=OUTER_SOURCE,bytes=96524,sha256='a'*64),
            gate_source=GATE_SOURCE,canonical_name='assets.probe_development_sampling_native_model_init_v19',
            fixture_metadata_only=True,held_code_owned=True,native_authority=False)
        self.actual = dict(status='SYNTHETIC_TERMINAL_FACTS_ONLY',fixture_only=True,
            first_failure_present=fail_stage is not None,model_calls=0,native_jobs=0,native_authority=False)
        self.run_value = dict(status='SYNTHETIC_OUTER_RETURN_ONLY',model_calls=0,native_authority=False)

    def enter(self, stage, args):
        self.calls.append(stage)
        self.args[stage] = args
        if stage==self.fail_stage:
            raise self.primary

    def verify_cpu_archive(self, owner):
        self.enter('verify_cpu_archive',(copy.deepcopy(owner),))
        if owner != self.original_owner or owner['pid'] != os.getpid():
            error = FixtureFailure('Fixture original owner binding differs')
            error.operator_partial_receipt = dict(stage='verify_cpu_archive',original_owner=self.original_owner,
                observed_owner=copy.deepcopy(owner),fixture_only=True,native_authority=False)
            raise error
        return dict(status='SYNTHETIC_CPU_ARCHIVE_ONLY',source_count=80,native_source_count=76,
                    fixture_only=True,native_authority=False)

    def publish_authorized_scope(self, owner):
        self.enter('publish_authorized_scope',(copy.deepcopy(owner),))
        return dict(status='SYNTHETIC_PUBLICATION_ONLY',owner=copy.deepcopy(owner),fixture_only=True)

    def load_outer_token(self):
        self.enter('load_outer_token',())
        return self.token

    def load_outer_source(self):
        self.enter('load_outer_source',())
        if self.wrong_source:
            error = FixtureFailure('Fixture held outer canonical source differs')
            error.operator_partial_receipt = copy.deepcopy(self.raw_source_facts)
            error.operator_partial_receipt['source_binding']['path'] = 'assets/probe_development_sampling_native_model_init_v18.py'
            raise error
        return self.held_outer

    def run_outer(self, held_outer, token):
        self.enter('run_outer',(held_outer,token))
        if held_outer is not self.held_outer or token is not self.token:
            raise FixtureFailure('Fixture original held outer/token identity changed')
        return copy.deepcopy(self.run_value)

    def capture_native_actual(self):
        self.enter('capture_native_actual',())
        if self.capture_error is not None:
            raise self.capture_error
        return copy.deepcopy(self.actual)

    def callbacks(self):
        return {name:getattr(self,name) for name in CALLBACKS}


class NativeInitOperatorChecks(unittest.TestCase):
    def setUp(self):
        self.operator,self.tree,self.source_binding = _fresh_operator(self._testMethodName)
        self.original_argv = list(sys.argv)
        self.native_modules_before = {name:sys.modules.get(name) for name in
            ('assets.development_sampling_native_activation_gate_v2','torch',
             'assets.development_sampling_native_model_init_bootstrap_v19')}

    def tearDown(self):
        self.assertEqual(sys.argv,self.original_argv)
        self.assertEqual({name:sys.modules.get(name) for name in self.native_modules_before},
                         self.native_modules_before)

    def execute(self, script, owner=None, *, operator=None):
        module = self.operator if operator is None else operator
        providers = module.make_fixture_providers(script.callbacks())
        return module.execute_sequence(providers,_owner() if owner is None else owner,fixture_only=True)

    def save(self, **facts):
        row = dict(case=self._testMethodName,operator_source_binding=self.source_binding,
            fixture_only=True,actual_gate_registry_touched=False,actual_core_module_loaded=False,
            native_process_launches=0,native_jobs=0,gpu_queries=0,model_calls=0,optimizer_updates=0,
            actual_owner_clock_verified=False,actual_raw_loader_ownership_verified=False,
            physical_cleanup_verified=False,native_authority=False,actual_authority=False)
        row.update(facts)
        encoded = json.dumps(row,sort_keys=True,allow_nan=False)
        self.assertLessEqual(len(encoded.encode('utf8')),16384)
        CASE_FACTS[self._testMethodName] = json.loads(encoded)

    def assert_cpu_receipt(self, value, *, failed):
        self.assertEqual(value['status'],'SEQUENCE_FAILED' if failed else 'SEQUENCE_RETURNED')
        self.assertIs(value['fixture_only'],True)
        for name in ('actual_authority','native_authority','physical_cleanup_verified'):
            self.assertIs(value[name],False)

    def test_01_default_and_unknown_cli_are_pure_and_keep_process_argv(self):
        described = self.operator.describe()
        self.assertEqual(described['status'],'DESCRIBE_ONLY_NO_IO')
        limits=described['original_limits']
        for name,expected in (('owner_seconds',900),('diagnostic_seconds',240),
                ('outer_seconds',270),('cleanup_seconds',2)):
            self.assertIs(type(limits[name]),int)
            self.assertEqual(limits[name],expected)
        for name in ('native_calls','gpu_queries','model_calls'):
            if name in described:self.assertEqual(described[name],0)
        shown = []
        for args in ([],['--unknown-operator-control']):
            output = io.StringIO()
            with redirect_stdout(output):result=self.operator.main(argv=args)
            self.assertEqual(result,0 if not args else 2)
            shown.append(dict(args=args,result=result,stdout=output.getvalue()))
        self.assertEqual(sys.argv,self.original_argv)
        self.save(default_and_unknown_cli=shown,real_process_argv_changed=False)

    def test_02_same_owner_sequence_preserves_order_objects_and_scope(self):
        owner = _owner();before = copy.deepcopy(owner);script=ScriptedProviders(owner)
        receipt = self.execute(script,owner)
        self.assert_cpu_receipt(receipt,failed=False)
        self.assertEqual(script.calls,list(CALLBACKS))
        self.assertEqual(receipt['callback_order'],list(CALLBACKS))
        self.assertEqual(owner,before)
        self.assertEqual(script.args['verify_cpu_archive'][0],before)
        self.assertEqual(script.args['publish_authorized_scope'][0],before)
        self.assertIs(script.args['run_outer'][0],script.held_outer)
        self.assertIs(script.args['run_outer'][1],script.token)
        self.assertEqual(receipt['run_return_value'],script.run_value)
        self.assertEqual(receipt['captured_native_actual'],script.actual)
        self.assertIsNone(receipt['first_operation_failure'])
        self.assertEqual(receipt['secondary_failures'],[])
        self.assertTrue(all(receipt['attempts'][name]==1 for name in CALLBACKS))
        self.save(receipt=receipt,original_owner_unchanged=True,
                  same_fixture_held_outer_and_token=True,raw_source_metadata=script.raw_source_facts)

    def test_03_typed_owner_rejects_bool_and_renewed_deadlines_before_publication(self):
        scenarios = []
        for label,changed in (('bool_pid',dict(pid=True)),
                ('bool_start',dict(started_monotonic_ns=True)),
                ('renewed_diagnostic',dict(diagnostic_deadline_monotonic_ns=_owner()['diagnostic_deadline_monotonic_ns']+1)),
                ('renewed_outer',dict(outer_deadline_monotonic_ns=_owner()['outer_deadline_monotonic_ns']+1))):
            module,unused_tree,unused_binding=_fresh_operator(label)
            owner=_owner();script=ScriptedProviders(owner);owner.update(changed)
            receipt=self.execute(script,owner,operator=module)
            self.assert_cpu_receipt(receipt,failed=True)
            self.assertEqual(script.calls,['capture_native_actual'])
            self.assertEqual(receipt['attempts']['publish_authorized_scope'],0)
            self.assertEqual(receipt['attempts']['run_outer'],0)
            self.assertEqual(receipt['attempts']['capture_native_actual'],1)
            self.assertIsNotNone(receipt['first_operation_failure'])
            scenarios.append(dict(label=label,receipt=receipt))
        self.save(rejections=scenarios,no_publication_or_outer_dispatch=True)

    def test_04_wrong_owner_and_publication_failure_preserve_primary_and_partial(self):
        original=_owner();script=ScriptedProviders(original);changed=copy.deepcopy(original);changed['pid']+=1
        wrong=self.execute(script,changed)
        self.assert_cpu_receipt(wrong,failed=True)
        self.assertEqual(script.calls,['verify_cpu_archive','capture_native_actual'])
        self.assertEqual(wrong['first_operation_failure']['stage'],'verify_cpu_archive')
        wrong_partial=wrong['first_operation_failure']['partial_receipts']['operator_partial_receipt']
        self.assertEqual(wrong_partial['original_owner'],original)
        self.assertEqual(wrong_partial['observed_owner'],changed)
        module,unused_tree,unused_binding=_fresh_operator('publication_failure')
        primary=FixtureFailure('Original fixture publication rejected')
        primary.operator_partial_receipt=dict(stage='publish_authorized_scope',fixture_only=True,
            owner=original,published=False,native_authority=False)
        script=ScriptedProviders(original,fail_stage='publish_authorized_scope',primary=primary)
        failed=self.execute(script,original,operator=module)
        self.assert_cpu_receipt(failed,failed=True)
        self.assertEqual(script.calls,['verify_cpu_archive','publish_authorized_scope','capture_native_actual'])
        self.assertEqual(failed['first_operation_failure']['stage'],'publish_authorized_scope')
        self.assertEqual(failed['first_operation_failure']['message'],str(primary))
        self.assertEqual(failed['first_operation_failure']['partial_receipts']['operator_partial_receipt'],
                         primary.operator_partial_receipt)
        self.assertEqual(failed['attempts']['run_outer'],0)
        self.assertEqual(failed['captured_native_actual'],script.actual)
        self.save(wrong_owner=wrong,publication_failure=failed,
                  wrong_pid_validation_scope='EXPLICIT_CPU_PROVIDER_ONLY')

    def test_05_wrong_raw_source_ownership_blocks_original_outer_dispatch(self):
        script=ScriptedProviders(_owner(),wrong_source=True)
        receipt=self.execute(script)
        self.assert_cpu_receipt(receipt,failed=True)
        self.assertEqual(script.calls,list(CALLBACKS[:4])+['capture_native_actual'])
        self.assertEqual(receipt['first_operation_failure']['stage'],'load_outer_source')
        partial=receipt['first_operation_failure']['partial_receipts']['operator_partial_receipt']
        self.assertEqual(partial['source_binding']['path'],
                         'assets/probe_development_sampling_native_model_init_v18.py')
        self.assertIs(partial['fixture_metadata_only'],True)
        self.assertEqual(receipt['attempts']['run_outer'],0)
        self.assertIsNone(receipt['run_return_value'])
        self.save(receipt=receipt,raw_source_check_scope='SYNTHETIC_METADATA_CALLBACK_ONLY',
                  actual_raw_source_loaded=False)

    def test_06_outer_failure_survives_terminal_capture_failure(self):
        primary=FixtureFailure('Original fixture outer initialization failed')
        primary.operator_partial_receipt=dict(stage='run_outer',fixture_only=True,cleanup_attempted=True,
            cleanup_returned=False,forward_guard_partial=dict(attempts=1,restoration_complete=True))
        secondary=FixtureFailure('Fixture terminal read also failed')
        script=ScriptedProviders(_owner(),fail_stage='run_outer',primary=primary,capture_error=secondary)
        receipt=self.execute(script)
        self.assert_cpu_receipt(receipt,failed=True)
        self.assertEqual(script.calls,list(CALLBACKS))
        self.assertEqual(receipt['first_operation_failure']['stage'],'run_outer')
        self.assertEqual(receipt['first_operation_failure']['message'],str(primary))
        self.assertEqual(receipt['first_operation_failure']['partial_receipts']['operator_partial_receipt'],
                         primary.operator_partial_receipt)
        self.assertEqual(len(receipt['secondary_failures']),1)
        self.assertEqual(receipt['secondary_failures'][0]['stage'],'capture_native_actual')
        self.assertEqual(receipt['secondary_failures'][0]['message'],str(secondary))
        self.assertEqual(receipt['attempts']['run_outer'],1)
        self.assertEqual(receipt['attempts']['capture_native_actual'],1)
        self.save(receipt=receipt,extra_resource_cleanup_callbacks=0,primary_not_replaced=True)

    def test_07_success_and_failure_attempts_cannot_replay(self):
        observations=[]
        for label,fail_stage in (('returned',None),('failed','verify_cpu_archive')):
            module,unused_tree,unused_binding=_fresh_operator('replay_'+label)
            script=ScriptedProviders(_owner(),fail_stage=fail_stage,primary=FixtureFailure('Fixture spent failed attempt'))
            receipt=self.execute(script,operator=module)
            self.assert_cpu_receipt(receipt,failed=fail_stage is not None)
            prior_calls=list(script.calls)
            providers=module.make_fixture_providers(script.callbacks())
            with self.assertRaises((ValueError,RuntimeError)):
                module.execute_sequence(providers,_owner(),fixture_only=True)
            self.assertEqual(script.calls,prior_calls)
            observations.append(dict(prior_status=receipt['status'],callback_calls_unchanged=True,
                run_attempts=receipt['attempts']['run_outer']))
        self.save(attempt_once=observations,failed_attempt_is_also_spent=True)

    def test_08_fixture_capabilities_reject_native_mode_and_capture_failure_is_not_pass(self):
        script=ScriptedProviders(_owner())
        with self.assertRaises((ValueError,RuntimeError)):
            self.operator.execute_sequence(script.callbacks(),_owner(),fixture_only=True)
        self.assertEqual(script.calls,[])
        providers=self.operator.make_fixture_providers(script.callbacks())
        with self.assertRaises((ValueError,RuntimeError)):
            self.operator.execute_sequence(providers,_owner(),fixture_only=False)
        self.assertEqual(script.calls,[])
        for invalid in (1,'true',None):
            with self.assertRaises((ValueError,RuntimeError)):
                self.operator.execute_sequence(providers,_owner(),fixture_only=invalid)
        self.assertEqual(script.calls,[])
        module,unused_tree,unused_binding=_fresh_operator('capture_only_failure')
        secondary=FixtureFailure('Fixture archive evidence capture failed')
        script=ScriptedProviders(_owner(),capture_error=secondary)
        receipt=self.execute(script,operator=module)
        self.assert_cpu_receipt(receipt,failed=True)
        self.assertEqual(receipt['first_operation_failure']['stage'],'capture_native_actual')
        self.assertEqual(receipt['run_return_value'],script.run_value)
        self.assertEqual(script.calls,list(CALLBACKS))
        self.assertEqual(receipt['secondary_failures'],[])
        self.save(receipt=receipt,fixture_mode_never_grants_native_mode=True,
                  capture_failure_is_not_success=True,actual_offline_archive_executed=False)


def describe():
    return dict(status='DESCRIBE_ONLY_NO_IO',case_names=list(CASE_NAMES),tests=8,
        explicit_control_execution_required=True,native_calls=0,gpu_queries=0,model_calls=0,
        actual_gate_registry_touched=False,native_authority=False)


if __name__=='__main__':
    print(json.dumps(describe(),sort_keys=True))
