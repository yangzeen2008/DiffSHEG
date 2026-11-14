"""Six direct CPU controls for E218's serial-identity/export-only contrast.

Source AST is read for binding. Metadata readings and declarations are synthetic;
no project/runtime metadata, checkpoint payload, old suite, model/native/GPU,
thread or executor is executed by these controls. Real current driver functions
are called with closed fake callbacks rather than mirrored implementations.
"""
import ast
import builtins
from contextlib import ExitStack, redirect_stdout
import copy
import io
import os
from pathlib import Path
import stat
import types
import unittest
from unittest import mock

from assets import development_sampling_identity_plan_v1 as serial
from assets import development_sampling_export_size_v2 as old_export
from assets import development_sampling_export_size_v3 as new_export
from assets import probe_development_sampling_serial_export_pair_v1 as driver

ROOT = Path(__file__).absolute().parents[2]
DRIVER = 'assets/probe_development_sampling_serial_export_pair_v1.py'
THIS_CONTROL = 'tests/regression/development_sampling_serial_export_pair_v1_checks.py'
SCOPES = ('identity_control', 'export_pair', 'combined_serial_proxy')
ABBA = ('baseline', 'candidate', 'candidate', 'baseline')


def info(mode, *, inode=20, size=7, mtime=30, ctime=40, attrs=0):
    return types.SimpleNamespace(st_mode=mode, st_dev=1, st_ino=inode, st_size=size,
        st_mtime_ns=mtime, st_ctime_ns=ctime, st_file_attributes=attrs)


class FakeFS:
    """Serial fresh-read seam; exception objects retain their original identity."""
    def __init__(self, infos, walk=(), changes=None):
        self.infos, self.walk = copy.deepcopy(infos), list(walk)
        self.changes, self.trace, self.counts = dict(changes or {}), [], {}
    def read(self, kind, path, follow):
        key = str(Path(path)); ordinal_key = kind, key, follow
        ordinal = self.counts.get(ordinal_key, 0)+1; self.counts[ordinal_key] = ordinal
        self.trace.append((kind, key, follow))
        value = self.changes.get((kind, key, follow, ordinal), self.infos.get(key))
        if isinstance(value, BaseException): raise value
        if value is None: raise FileNotFoundError(key)
        return copy.deepcopy(value)
    def lstat(self, path): return self.read('lstat', path, False)
    def stat(self, path, *, follow_symlinks=True): return self.read('stat', path, follow_symlinks)
    def walking(self, path, *, followlinks):
        if followlinks is not False: raise AssertionError('No following walk')
        self.trace.append(('walk', str(Path(path)), False))
        yield from copy.deepcopy(self.walk)
    def patches(self):
        stack = ExitStack()
        stack.enter_context(mock.patch.object(Path, 'lstat', lambda path:self.lstat(path)))
        stack.enter_context(mock.patch.object(Path, 'stat', lambda path:self.stat(path)))
        stack.enter_context(mock.patch.object(os, 'lstat', self.lstat))
        stack.enter_context(mock.patch.object(os, 'stat', self.stat))
        stack.enter_context(mock.patch.object(os, 'walk', self.walking))
        return stack


def identity_fixture():
    root, images = Path('C:/E218-fake-root').absolute(), Path('C:/E218-fake-images').absolute()
    sources, runtime, infos = [], [], {}
    for index, name in enumerate(('assets/a.py', 'assets/b.py', 'assets/later/c.py')):
        identity = dict(device=1, inode=100+index, size=7, mtime_ns=30, ctime_ns=40)
        sources.append(dict(binding=dict(path=name, bytes=7, sha256='a'*64), identity=identity))
        infos[str(root/name)] = info(stat.S_IFREG | 0o600, inode=100+index)
    names = list(serial.original.RUNTIME_RELATIVE_FILES)+[str(images/'python.exe'), str(images/'python39.dll')]
    for index, name in enumerate(sorted(names)):
        path = Path(name); path = path if path.is_absolute() else root/path
        runtime.append(dict(binding=dict(path=name, bytes=7, sha256='b'*64), path=name,
            device=1, inode=200+index, size=7, mtime_ns=30))
        infos[str(path)] = info(stat.S_IFREG | 0o600, inode=200+index)
    for path in list(infos):
        for parent in Path(path).parents: infos.setdefault(str(parent), info(stat.S_IFDIR | 0o700))
    return root, sources, runtime, infos


def export_fixture():
    root = Path('C:/E218-fake-export').absolute()
    infos = {str(path):info(stat.S_IFDIR | 0o700) for path in (root, *root.parents)}
    infos[str(root/'sub')] = info(stat.S_IFDIR | 0o700)
    for name, size in [('a.json', 7), ('write.pending.json', 11), ('sub/c.json', 13)]:
        infos[str(root/name)] = info(stat.S_IFREG | 0o600, size=size)
    walk = [(str(root), ['sub'], ['a.json', 'write.pending.json']), (str(root/'sub'), [], ['c.json'])]
    return root, infos, walk


class SerialExportPairChecks(unittest.TestCase):
    def test_real_schedule_dispatch_uses_one_serial_identity_for_both_variants(self):
        self.assertEqual((driver.SCOPES, driver.ABBA, driver.BLOCKS), (SCOPES, ABBA, 32))
        expected = [dict(scope=scope, block=block, position=position, variant=variant)
            for block in range(1, 33) for scope in SCOPES for position, variant in enumerate(ABBA, 1)]
        self.assertEqual(driver.pair_schedule(), expected); self.assertEqual(len(expected), 384)
        root, sources, runtime, infos = identity_fixture()
        plan = serial.compile_plan(sources, runtime, root=root); fs = FakeFS(infos); trace = []
        def identity(variant):
            trace.append(('identity', variant)); return serial.check_plan(plan)
        def export_pair(variant):
            trace.append(('export_pair', variant))
            return driver.execute_export_pair(lambda directory:23, 'synthetic-export')
        baseline = None
        with fs.patches():
            for row in expected:
                start = len(trace)
                facts = driver.execute_operation(row['scope'], row['variant'], identity=identity, export_pair=export_pair)
                wanted = [('identity', row['variant'])] if row['scope'] == 'identity_control' else \
                    [('export_pair', row['variant'])] if row['scope'] == 'export_pair' else \
                    [('identity', row['variant']), ('export_pair', row['variant'])]
                self.assertEqual(trace[start:], wanted)
                if row['scope'] == 'export_pair': self.assertEqual(facts, dict(bytes=[23, 23]))
                else:
                    current = facts['identity'] if row['scope'] == 'combined_serial_proxy' else facts
                    baseline = current if baseline is None else baseline
                    self.assertEqual(current, baseline)
                    if row['scope'] == 'combined_serial_proxy': self.assertEqual(facts['export_pair'], dict(bytes=[23, 23]))
        self.assertEqual(sum(row[0] == 'identity' for row in trace), 256)
        self.assertEqual(sum(row[0] == 'export_pair' for row in trace), 256)
        self.assertEqual(fs.counts[('lstat', str(root/'assets/a.py'), False)], 512)

    def test_serial_identity_failure_prevents_any_export_and_preserves_original_cause(self):
        root, sources, runtime, infos = identity_fixture()
        plan = serial.compile_plan(sources, runtime, root=root)
        first = str(root/'assets/a.py'); cause = PermissionError('original serial first file refusal')
        fs = FakeFS(infos, changes={('lstat', first, False, 1):cause}); exports = []
        def identity(variant): return serial.check_plan(plan)
        def export_pair(variant): exports.append(variant); raise AssertionError('Identity failure reached export')
        with fs.patches(), self.assertRaises(PermissionError) as caught:
            driver.execute_operation('combined_serial_proxy', 'candidate', identity=identity, export_pair=export_pair)
        self.assertIs(caught.exception, cause); self.assertEqual(exports, [])
        self.assertEqual(cause.pair_combined_partial, {})
        self.assertEqual(fs.counts[('lstat', first, False)], 1)
        self.assertFalse(any(row[1] == str(root/'assets/b.py') for row in fs.trace))
        fs = FakeFS(infos, changes={('lstat', first, False, 1):cause})
        with fs.patches(), self.assertRaises(PermissionError) as caught:
            driver.execute_operation('identity_control', 'baseline', identity=identity, export_pair=export_pair)
        self.assertIs(caught.exception, cause); self.assertEqual(exports, [])

    def test_export_first_and_second_failure_keep_only_returned_prefix_and_combo_identity(self):
        identity_facts = dict(status='PASS_METADATA_IDENTITIES_ONLY', metadata_only=True, actual_authority=False)
        for fail_at in (1, 2):
            for scope in ('export_pair', 'combined_serial_proxy'):
                calls, trace = [], []; cause = OSError('original export refusal '+str(fail_at))
                def read(directory):
                    calls.append(directory)
                    if len(calls) == fail_at: raise cause
                    return 17
                def identity(variant): trace.append(('identity', variant)); return identity_facts
                def exports(variant):
                    trace.append(('export_pair', variant)); return driver.execute_export_pair(read, 'synthetic-export')
                with self.assertRaises(OSError) as caught:
                    driver.execute_operation(scope, 'candidate', identity=identity, export_pair=exports)
                self.assertIs(caught.exception, cause); self.assertEqual(len(calls), fail_at)
                self.assertEqual(cause.pair_export_partial, dict(completed=[] if fail_at == 1 else [17]))
                self.assertEqual(trace, [('export_pair', 'candidate')] if scope == 'export_pair' else
                    [('identity', 'candidate'), ('export_pair', 'candidate')])
                if scope == 'combined_serial_proxy':
                    self.assertEqual(cause.pair_combined_partial, dict(identity=identity_facts))
                    self.assertIs(cause.pair_combined_partial['identity'], identity_facts)

    def test_real_timed_pair_after_veto_keeps_returned_combo_and_rejects_unknown_facts(self):
        row = dict(scope='combined_serial_proxy', block=1, position=2, variant='candidate')
        root, sources, runtime, infos = identity_fixture()
        plan = serial.compile_plan(sources, runtime, root=root); fs = FakeFS(infos)
        with fs.patches(): identity_facts = serial.check_plan(plan)
        returned = driver.execute_operation(row['scope'], row['variant'], identity=lambda variant:identity_facts,
            export_pair=lambda variant:driver.execute_export_pair(lambda directory:17, 'synthetic-export'))
        veto = ValueError('original pair_after budget refusal'); samples = []
        class Budget:
            last = 90
            def __init__(self, failure=None): self.values, self.failure = iter((100, 150)), failure
            def timer(self): return next(self.values)
            def check(self, label):
                if label == 'pair_after' and self.failure is not None: raise self.failure
        with self.assertRaises(ValueError) as caught:
            samples.append(driver.timed_pair(row, lambda:returned, Budget(veto)))
        self.assertIs(caught.exception, veto); self.assertEqual(samples, [])
        partial = veto.pair_operation_partial
        self.assertTrue(partial['entered']); self.assertTrue(partial['operation_returned'])
        self.assertIs(partial['facts'], returned); self.assertEqual(partial['elapsed_ns'], 50)
        with self.assertRaises(ValueError): driver.timed_pair(row, lambda:copy.deepcopy(returned), Budget(veto))
        self.assertIs(veto.pair_operation_partial, partial)
        for unknown in (None, [], True, dict(unknown=True)):
            samples = []
            with self.assertRaises(ValueError) as caught:
                samples.append(driver.timed_pair(row, lambda:unknown, Budget()))
            self.assertEqual(samples, [])
            saved = caught.exception.pair_operation_partial
            self.assertTrue(saved['operation_returned']); self.assertIs(saved['facts'], unknown)
        completed = driver.timed_pair(row, lambda:returned, Budget())
        self.assertEqual(completed['elapsed_ns'], 50); self.assertIs(completed['facts'], returned)

    def test_export_v3_same_fresh_order_negative_rules_pending_case_and_next_pass(self):
        root, infos, walk = export_fixture(); traces = []
        for module in (old_export, new_export):
            fs = FakeFS(infos, walk)
            with fs.patches(): self.assertEqual(module.export_bytes(root), 31)
            traces.append(fs.trace)
        self.assertEqual(traces[0], traces[1]); self.assertIs(new_export.ExportSizeError, old_export.ExportSizeError)
        fs = FakeFS(infos, walk)
        with fs.patches():
            self.assertEqual(new_export.export_bytes(root), 31)
            before = list(fs.trace); fs.infos[str(root/'a.json')].st_size = 11
            self.assertEqual(new_export.export_bytes(root), 35)
        self.assertEqual(fs.trace[len(before):], before)
        for kind, follow in (('lstat', False), ('stat', False), ('stat', True)):
            self.assertEqual(fs.counts[(kind, str(root/'a.json'), follow)], 2)
        self.assertEqual([row[:3] for row in before if row[1] == str(root/'a.json')],
            [('lstat', str(root/'a.json'), False), ('stat', str(root/'a.json'), False), ('stat', str(root/'a.json'), True)])
        if os.name == 'nt':
            seen, fs = {Path(str(root).upper())}, FakeFS(infos)
            with fs.patches(): new_export._directory(Path(str(root).lower()), seen)
            self.assertEqual(fs.trace, [])
        for kind, follow in (('lstat', False), ('stat', False), ('stat', True)):
            for bad in ('symlink', 'permission')+(() if follow is True else ('reparse',)):
                cause = PermissionError('original '+kind+' refusal')
                value = cause if bad == 'permission' else info(stat.S_IFLNK | 0o600) if bad == 'symlink' else \
                    info(stat.S_IFREG | 0o600, attrs=stat.FILE_ATTRIBUTE_REPARSE_POINT)
                fs = FakeFS(infos, walk, {(kind, str(root/'a.json'), follow, 1):value})
                with fs.patches(), self.assertRaises(PermissionError if bad == 'permission' else new_export.ExportSizeError) as caught:
                    new_export.export_bytes(root)
                if bad == 'permission': self.assertIs(caught.exception, cause)
            fs = FakeFS(infos, walk, {(kind, str(root/'write.pending.json'), follow, 1):FileNotFoundError('pending disappeared')})
            with fs.patches(): self.assertEqual(new_export.export_bytes(root), 20)
            fs = FakeFS(infos, walk, {(kind, str(root/'a.json'), follow, 1):FileNotFoundError('ordinary disappeared')})
            with fs.patches(), self.assertRaises(new_export.ExportSizeError): new_export.export_bytes(root)
        fs = FakeFS(infos, walk, {('stat', str(root/'a.json'), True, 1):info(stat.S_IFREG | 0o600,
            size=7, attrs=stat.FILE_ATTRIBUTE_REPARSE_POINT)})
        with fs.patches(): self.assertEqual(new_export.export_bytes(root), 31)
        missing = root/'unseen'
        fs = FakeFS(infos, [(str(root), [], []), (str(missing), [], ['write.pending.json'])])
        fs.infos[str(missing/'write.pending.json')] = info(stat.S_IFREG | 0o600, size=11)
        with fs.patches(): self.assertEqual(new_export.export_bytes(root), 0)
        fs = FakeFS(infos, walk, {('lstat', str(root/'sub'), False, 1):FileNotFoundError('directory disappeared')})
        with fs.patches(), self.assertRaises(FileNotFoundError): new_export.export_bytes(root)

    def test_default_describe_invalid_dispatch_and_closed_driver_are_pure_without_threads(self):
        import concurrent.futures
        import threading
        parsed = ast.parse((ROOT/DRIVER).read_bytes(), filename=DRIVER)
        assignments = {node.targets[0].id:node.value for node in parsed.body if isinstance(node, ast.Assign)
            and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)}
        self.assertIn(THIS_CONTROL, ast.literal_eval(assignments['NEW']))
        self.assertEqual(ast.literal_eval(assignments['TEST_MODULE']),
            'tests.regression.development_sampling_serial_export_pair_v1_checks')
        own = ast.parse((ROOT/THIS_CONTROL).read_bytes())
        cls = next(node for node in own.body if isinstance(node, ast.ClassDef) and node.name == 'SerialExportPairChecks')
        self.assertEqual(len([node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name.startswith('test_')]), 6)
        calls = [node for node in ast.walk(parsed) if isinstance(node, ast.Call)]
        forbidden_names = {'Thread', 'FilePool', 'ThreadPoolExecutor', 'ProcessPoolExecutor'}
        forbidden_attributes = {'Popen', 'NativeQPC', 'observe_process_with_receipt', 'scan', 'hash_encoder'}
        self.assertFalse(any(isinstance(node.func, ast.Name) and node.func.id in forbidden_names or
            isinstance(node.func, ast.Attribute) and node.func.attr in forbidden_names | forbidden_attributes for node in calls))
        for node in ast.walk(parsed):
            if isinstance(node, ast.ImportFrom):
                self.assertFalse(any('identity_threaded' in alias.name for alias in node.names))
        touched = []
        def denied(*args, **kwargs): touched.append(True); raise AssertionError('Pure dispatch touched IO or threads')
        with ExitStack() as stack:
            for owner, attribute in ((Path, 'open'), (Path, 'read_bytes'), (Path, 'lstat'), (Path, 'stat'),
                    (builtins, 'open'), (os, 'lstat'), (os, 'stat'), (threading.Thread, 'start'),
                    (concurrent.futures.ThreadPoolExecutor, '__init__')):
                stack.enter_context(mock.patch.object(owner, attribute, denied))
            for name in ('prepare', 'controls', 'measure', 'archive'):
                stack.enter_context(mock.patch.object(driver, name, denied))
            for args, expected in (([], 0), (['--describe'], 0), (['--unknown'], 2), (['--prepare', '--prepare'], 2)):
                stream = io.StringIO()
                with mock.patch.object(driver.sys, 'argv', ['fake-driver']+args), redirect_stdout(stream):
                    self.assertEqual(driver.main(), expected)
                if expected == 0:
                    import json
                    result = json.loads(stream.getvalue()); self.assertFalse(result['actual_authority'])
                    self.assertFalse(result['production_wired'])
            for scope, variant in ((None, 'baseline'), (True, 'candidate'), ('identity', 'baseline'),
                    ('identity_control', None), ('identity_control', 'unknown')):
                with self.assertRaises(ValueError):
                    driver.execute_operation(scope, variant, identity=denied, export_pair=denied)
            with self.assertRaises(ValueError):
                driver.execute_operation('combined_serial_proxy', 'baseline', identity=None, export_pair=denied)
        self.assertEqual(touched, [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
