"""Six source-bound CPU controls for E214's unwired metadata candidates.

The production definitions execute with synthetic metadata readers only. The
shared recorder represents ordinary CPython Path.lstat/Path.stat dispatch and
direct os.lstat/os.stat dispatch at the same system-call boundary. This does
not claim equivalence for a custom pathlib accessor or a Path monkeypatch.
No historical scientific bytes, native API, model, GPU, or training execute.
"""
import ast
import builtins
from collections import namedtuple
import copy
import json
import os
from pathlib import Path
import stat
import types
import unittest
from unittest import mock
import weakref


ROOT = Path(__file__).absolute().parents[2]
IDENTITY_ORIGINAL = 'assets/development_sampling_identity_pass_v1.py'
IDENTITY_BASELINE = 'assets/development_sampling_identity_plan_v1.py'
IDENTITY_CANDIDATE = 'assets/development_sampling_identity_plan_v2.py'
EXPORT_BASELINE = 'assets/development_sampling_export_size_v1.py'
EXPORT_CANDIDATE = 'assets/development_sampling_export_size_v2.py'
OLD_DRIVER = 'assets/probe_development_sampling_hash_resource_cost_v1.py'
DRIVER = 'assets/probe_development_sampling_metadata_pair_v1.py'
THIS_CONTROL = 'tests/regression/development_sampling_metadata_pair_v1_checks.py'


def source_tree(relative):
    return ast.parse((ROOT / relative).read_bytes(), filename=relative)


def select_definition(tree, name):
    found = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
             and node.name == name]
    if len(found) != 1:
        raise AssertionError('One exact source definition: ' + name)
    return found[0]


def assignments(tree):
    return {node.targets[0].id: node.value for node in tree.body
            if isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)}


def literal(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        values = [literal(value) for value in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else set(values) if isinstance(node, ast.Set) else values
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
        return literal(node.left) << literal(node.right)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return literal(node.left) * literal(node.right)
    raise AssertionError('Closed literal required')


def execute_definitions(relative, namespace=None, selected=None):
    tree = source_tree(relative)
    namespace = dict(namespace or {})
    namespace.setdefault('__name__', '<E214-synthetic-control>')
    if selected is None:
        nodes = [node for node in tree.body if isinstance(node,
                 (ast.Assign, ast.AnnAssign, ast.ClassDef, ast.FunctionDef))]
    else:
        nodes = [select_definition(tree, name) for name in selected]
    module = ast.fix_missing_locations(ast.Module(body=copy.deepcopy(nodes), type_ignores=[]))
    exec(compile(module, '<E214-source-bound-synthetic-only>', 'exec'), namespace)
    return namespace


def identity_modules():
    original_ns = execute_definitions(IDENTITY_ORIGINAL, dict(Path=Path, stat=stat))
    original = types.SimpleNamespace(**original_ns)
    common = dict(original=original, namedtuple=namedtuple, weakref=weakref, os=os)
    baseline = execute_definitions(IDENTITY_BASELINE, common)
    candidate = execute_definitions(IDENTITY_CANDIDATE, common)
    return original, baseline, candidate


def export_modules():
    baseline = execute_definitions(EXPORT_BASELINE, dict(Path=Path, stat=stat, os=os))
    candidate = execute_definitions(EXPORT_CANDIDATE, dict(Path=Path, stat=stat, os=os,
                                    original=types.SimpleNamespace(**baseline)))
    return baseline, candidate


def metadata(mode, *, inode=20, size=7, mtime=30, ctime=40, attributes=0):
    return types.SimpleNamespace(st_mode=mode, st_dev=1, st_ino=inode, st_size=size,
        st_mtime_ns=mtime, st_ctime_ns=ctime, st_file_attributes=attributes)


def normalized(path):
    return str(Path(path))


class RecordingFS:
    """Explicit fake system seam, retaining call kind/order and returned reads."""
    def __init__(self, infos, walk=(), mutations=None):
        self.infos = copy.deepcopy(infos)
        self.walk_rows = copy.deepcopy(list(walk))
        self.mutations = dict(mutations or {})
        self.trace = []
        self.reads = []
        self.counts = {}

    def _read(self, operation, path, follow):
        key = normalized(path)
        self.trace.append((operation, key, follow))
        ordinal_key = operation, key, follow
        ordinal = self.counts.get(ordinal_key, 0) + 1
        self.counts[ordinal_key] = ordinal
        result = self.mutations.get((operation, key, follow, ordinal), self.infos.get(key))
        if isinstance(result, BaseException):
            raise result
        if result is None:
            raise FileNotFoundError(key)
        result = copy.deepcopy(result)
        self.reads.append(result)
        return result

    def lstat(self, path, **kwargs):
        if kwargs:
            raise AssertionError('No changed fake lstat options')
        return self._read('lstat', path, False)

    def stat(self, path, *, follow_symlinks=True, **kwargs):
        if kwargs:
            raise AssertionError('No changed fake stat options')
        return self._read('stat', path, follow_symlinks)

    def walk(self, directory, *, followlinks):
        self.trace.append(('walk', normalized(directory), followlinks))
        if followlinks is not False:
            raise AssertionError('Original walk never follows links')
        for row in self.walk_rows:
            if isinstance(row, BaseException):
                raise row
            yield copy.deepcopy(row)

    def patched(self):
        fs = self
        # CPython 3.9 Path's normal accessor captured os.lstat/os.stat at import.
        # Route both ordinary Path wrappers and v2's direct os calls through
        # this one recorder. No business validator or production loop is faked.
        return mock.patch.multiple(os, lstat=self.lstat, stat=self.stat, walk=self.walk), \
            mock.patch.object(Path, 'lstat', lambda path: fs.lstat(path)), \
            mock.patch.object(Path, 'stat', lambda path: fs.stat(path))


def run_fake(fs, operation):
    patches = fs.patched()
    try:
        with patches[0], patches[1], patches[2]:
            return dict(value=operation(), error=None, trace=list(fs.trace))
    except BaseException as error:
        return dict(value=None, error=error, trace=list(fs.trace))


def identity_fixture(original):
    root = Path('C:/e214-identity-fixture').absolute()
    base = Path('C:/e214-base-images').absolute()
    sources = []
    runtimes = []
    infos = {}
    names = ['assets/a.py', 'assets/nested/b.py']
    for index, name in enumerate(names):
        info = metadata(stat.S_IFREG | 0o600, inode=100+index, size=7+index)
        identity = dict(device=1, inode=info.st_ino, size=info.st_size, mtime_ns=30, ctime_ns=40)
        sources.append(dict(binding=dict(path=name, bytes=info.st_size, sha256='a'*64), identity=identity))
        path = root / name
        infos[normalized(path)] = info
        for parent in path.parents:
            infos[normalized(parent)] = metadata(stat.S_IFDIR | 0o700)
    runtime_names = sorted(list(original.RUNTIME_RELATIVE_FILES) +
                           [str(base / 'python.exe'), str(base / 'python39.dll')])
    for index, name in enumerate(runtime_names):
        info = metadata(stat.S_IFREG | 0o600, inode=200+index, size=20+index)
        runtimes.append(dict(binding=dict(path=name, bytes=info.st_size, sha256='b'*64), path=name,
            device=1, inode=info.st_ino, size=info.st_size, mtime_ns=30))
        path = Path(name) if Path(name).is_absolute() else root / name
        infos[normalized(path)] = info
        for parent in path.parents:
            infos[normalized(parent)] = metadata(stat.S_IFDIR | 0o700)
    return root, sources, runtimes, infos


def export_fixture():
    root = Path('C:/e214-export-fixture').absolute()
    infos = {normalized(path): metadata(stat.S_IFDIR | 0o700) for path in (root,) + tuple(root.parents)}
    infos[normalized(root / 'sub')] = metadata(stat.S_IFDIR | 0o700)
    for name, size in [('a.json', 7), ('b.pending', 11), ('sub/c.json', 13), ('sub/alias.json', 13)]:
        infos[normalized(root / name)] = metadata(stat.S_IFREG | 0o600, inode=80, size=size)
    walk = [(str(root), ['sub'], ['a.json', 'b.pending']),
            (str(root / 'sub'), [], ['c.json', 'alias.json']), (str(root / 'empty'), [], [])]
    return root, infos, walk


class FakeTimer:
    def __init__(self, values=None):
        self.values = iter(values) if values is not None else None
        self.next = 1000
        self.calls = []

    def __call__(self):
        value = next(self.values) if self.values is not None else self.next
        self.next += 1000
        self.calls.append(value)
        return value


class MetadataPairChecks(unittest.TestCase):
    """Exactly six controls; only the root-reviewed driver executes them."""

    def assert_same_outcome(self, results, expected_message=None):
        left, right = results
        self.assertEqual(left['trace'], right['trace'])
        if left['error'] is None:
            self.assertIsNone(right['error'])
            self.assertEqual(left['value'], right['value'])
        else:
            self.assertIsNotNone(right['error'])
            self.assertIs(type(left['error']), type(right['error']))
            self.assertEqual(str(left['error']), str(right['error']))
            if expected_message is not None:
                self.assertEqual(str(left['error']), expected_message)

    def test_identity_pure_compile_registry_and_invalid_input_without_io(self):
        original, baseline, candidate = identity_modules()
        root, sources, runtimes, infos = identity_fixture(original)
        def reject(*args, **kwargs):
            raise AssertionError('Compiler and description must perform no I/O')
        tokens = []
        with mock.patch.object(Path, 'lstat', reject), mock.patch.object(Path, 'stat', reject), \
             mock.patch.object(Path, 'read_bytes', reject), mock.patch.object(os, 'lstat', reject), \
             mock.patch.object(os, 'stat', reject), mock.patch.object(builtins, 'open', reject):
            for module in (baseline, candidate):
                token = module['compile_plan'](sources, runtimes, root=root)
                tokens.append(token)
                receipt = token.receipt()
                self.assertEqual(receipt['source_files'], 2)
                self.assertEqual(receipt['runtime_files'], 8)
                self.assertFalse(receipt['raw_sha256_verified'])
                self.assertFalse(receipt['observed_metadata_stored'])
                self.assertFalse(module['describe']()['actual_authority'])
                with self.assertRaisesRegex(original.IdentityPassError, 'concrete pure compiler'):
                    module['IdentityPlan']()
                forged = object.__new__(module['IdentityPlan'])
                with self.assertRaisesRegex(original.IdentityPassError, 'compiler-registered'):
                    module['check_plan'](forged)
                class Subclass(module['IdentityPlan']):
                    pass
                with self.assertRaisesRegex(original.IdentityPassError, 'concrete pure compiler'):
                    Subclass(module['_factory_key'])
                malformed = []
                bad = copy.deepcopy(sources); bad[0]['binding']['path'] = '../a.py'; malformed.append((bad, runtimes, root))
                bad = copy.deepcopy(sources); bad[0]['binding']['sha256'] = 'A'*64; malformed.append((bad, runtimes, root))
                bad = copy.deepcopy(sources); bad[0]['identity']['inode'] = True; malformed.append((bad, runtimes, root))
                malformed.append((list(reversed(sources)), runtimes, root))
                malformed.append((sources + [copy.deepcopy(sources[-1])], runtimes, root))
                malformed.append((sources, runtimes[:-1], root))
                malformed.append((sources, runtimes, 'relative-root'))
                malformed.append((sources, runtimes, types.SimpleNamespace(__fspath__=lambda: str(root))))
                for source_rows, runtime_rows, declared_root in malformed:
                    with self.assertRaises(original.IdentityPassError):
                        module['compile_plan'](source_rows, runtime_rows, root=declared_root)
        # The inputs may subsequently mutate; tokens retain only immutable declarations.
        prior = [token.receipt() for token in tokens]
        sources[0]['identity']['inode'] = 999
        runtimes[0]['inode'] = 999
        self.assertEqual([token.receipt() for token in tokens], prior)
        candidate_record = candidate['_records'][tokens[1]]
        self.assertTrue(all(type(operation[1]) is str for operation in candidate_record.operations))
        self.assertTrue(all(type(operation) is tuple for operation in candidate_record.operations))
        self.assertEqual(set(candidate_record._fields), {'operations', 'declarations', 'source_count',
                         'source_bytes', 'root', 'directory_count'})

    def test_identity_fresh_order_fields_and_same_bytes_replacement_rejected(self):
        original, baseline, candidate = identity_modules()
        root, sources, runtimes, infos = identity_fixture(original)
        plans = [module['compile_plan'](sources, runtimes, root=root) for module in (baseline, candidate)]
        traces = []
        for module, plan in zip((baseline, candidate), plans):
            fs = RecordingFS(infos)
            first = run_fake(fs, lambda: module['check_plan'](plan))
            self.assertIsNone(first['error'])
            original_reads = list(fs.reads)
            second = run_fake(fs, lambda: module['check_plan'](plan))
            self.assertIsNone(second['error'])
            count = len(first['trace'])
            self.assertEqual(second['trace'][count:], first['trace'])
            self.assertTrue(all(a is not b for a, b in zip(original_reads, fs.reads[count:])))
            self.assertEqual(first['value']['file_lstat_calls'], 20)
            self.assertEqual(first['value']['source_identity_fields'], ['device', 'inode', 'size', 'mtime_ns', 'ctime_ns'])
            self.assertEqual(first['value']['runtime_identity_fields'], ['device', 'inode', 'size', 'mtime_ns'])
            self.assertFalse(first['value']['raw_sha256_verified'])
            traces.append(first)
        self.assert_same_outcome(traces)
        declarations = [(root / row['binding']['path'], True) for row in sources] + \
            [(Path(row['path']) if Path(row['path']).is_absolute() else root / row['path'], False) for row in runtimes]
        file_names = {normalized(path) for path, unused in declarations}
        file_trace = [row for row in traces[0]['trace'] if row[1] in file_names]
        self.assertEqual(file_trace, [(operation, normalized(path), False)
            for path, unused in declarations for operation in ('lstat', 'lstat')])
        directories = [row[1] for row in traces[0]['trace'] if row[1] not in file_names]
        self.assertEqual(len(directories), len(set(directories)))
        source_path = normalized(root / sources[0]['binding']['path'])
        runtime_path = normalized(declarations[-1][0])
        mutations = [
            ({('lstat', source_path, False, 1): metadata(stat.S_IFREG, inode=999, size=7)}, 'Original source identity before final check'),
            ({('lstat', source_path, False, 2): metadata(stat.S_IFREG, inode=999, size=7)}, 'Original source final identity'),
            ({('lstat', source_path, False, 1): metadata(stat.S_IFREG, inode=100, size=7, ctime=999)}, 'Original source identity before final check'),
            ({('lstat', runtime_path, False, 2): metadata(stat.S_IFREG, inode=999, size=infos[runtime_path].st_size)}, 'Original runtime final identity'),
            ({('lstat', source_path, False, 1): metadata(stat.S_IFLNK, inode=100, size=7)}, 'No links or reparse points'),
            ({('lstat', source_path, False, 1): metadata(stat.S_IFREG, inode=100, size=7, attributes=0x400)}, 'No links or reparse points'),
            ({('lstat', directories[0], False, 1): metadata(stat.S_IFREG)}, 'Plain directory ancestry'),
            ({('lstat', source_path, False, 2): PermissionError('synthetic underlying lstat failure')}, 'synthetic underlying lstat failure'),
        ]
        for changes, message in mutations:
            outcomes = [run_fake(RecordingFS(infos, mutations=changes), lambda module=module, plan=plan:
                        module['check_plan'](plan)) for module, plan in zip((baseline, candidate), plans)]
            self.assert_same_outcome(outcomes, message)
            self.assertIsNotNone(outcomes[0]['error'])
        # Runtime ctime is intentionally absent from the four-field contract.
        changed = copy.deepcopy(infos[runtime_path]); changed.st_ctime_ns = 999
        changes = {('lstat', runtime_path, False, 1): changed, ('lstat', runtime_path, False, 2): changed}
        outcomes = [run_fake(RecordingFS(infos, mutations=changes), lambda module=module, plan=plan:
                    module['check_plan'](plan)) for module, plan in zip((baseline, candidate), plans)]
        self.assert_same_outcome(outcomes)
        self.assertIsNone(outcomes[0]['error'])

    def test_export_nested_pending_duplicate_bytes_and_fresh_repeated_reads(self):
        baseline, candidate = export_modules()
        root, infos, walk = export_fixture()
        outcomes = []
        for module in (baseline, candidate):
            fs = RecordingFS(infos, walk)
            first = run_fake(fs, lambda: module['export_bytes'](root))
            self.assertIsNone(first['error'])
            self.assertEqual(first['value'], 44)
            count = len(first['trace'])
            read_objects = list(fs.reads)
            second = run_fake(fs, lambda: module['export_bytes'](root))
            self.assertEqual(second['value'], 44)
            self.assertEqual(second['trace'][count:], first['trace'])
            self.assertTrue(all(a is not b for a, b in zip(read_objects, fs.reads[len(read_objects):])))
            outcomes.append(first)
        self.assert_same_outcome(outcomes)
        for name in ('a.json', 'b.pending', 'sub/c.json', 'sub/alias.json'):
            path = normalized(root / name)
            self.assertEqual([row for row in outcomes[0]['trace'] if row[1] == path],
                [('lstat', path, False), ('stat', path, False), ('stat', path, True)])
        sub = normalized(root / 'sub')
        self.assertEqual([row for row in outcomes[0]['trace'] if row[1] == sub and row[0] != 'walk'],
                         [('lstat', sub, False), ('stat', sub, False), ('stat', sub, True)])
        # Bytes for two names sharing an inode are both included; no file dedup.
        self.assertEqual(infos[normalized(root / 'sub/c.json')].st_ino,
                         infos[normalized(root / 'sub/alias.json')].st_ino)
        pending = normalized(root / 'b.pending')
        for operation, follow in [('lstat', False), ('stat', False), ('stat', True)]:
            changes = {(operation, pending, follow, 1): FileNotFoundError('pending publication vanished')}
            results = [run_fake(RecordingFS(infos, walk, changes), lambda module=module:
                       module['export_bytes'](root)) for module in (baseline, candidate)]
            self.assert_same_outcome(results)
            self.assertEqual(results[0]['value'], 33)
        # A fresh later invocation counts a larger final stat; no saved total.
        changed = copy.deepcopy(infos); changed[pending].st_size = 17
        results = [run_fake(RecordingFS(changed, walk), lambda module=module:
                   module['export_bytes'](root)) for module in (baseline, candidate)]
        self.assert_same_outcome(results)
        self.assertEqual(results[0]['value'], 50)
        description = candidate['describe']()
        self.assertFalse(description['persistent_cache'])
        self.assertFalse(description['atomic_snapshot'])
        self.assertFalse(description['production_wired'])
        self.assertEqual(description['lexical_cache'], 'ONE_WALK_BASE_WITHIN_ONE_CALL_METADATA_FREE')

    def test_export_link_reparse_second_final_race_and_pending_first_cause(self):
        baseline, candidate = export_modules()
        self.assertIs(candidate['ExportSizeError'], baseline['ExportSizeError'])
        self.assertIs(candidate['_require'], baseline['_require'])
        root, infos, walk = export_fixture()
        target = normalized(root / 'a.json')
        pending = normalized(root / 'b.pending')
        root_name = normalized(root)
        cases = [
            ({('lstat', target, False, 1): metadata(stat.S_IFLNK)}, 'Plain metadata without symbolic links or reparse points'),
            ({('lstat', target, False, 1): metadata(stat.S_IFREG, attributes=0x400)}, 'Plain metadata without symbolic links or reparse points'),
            ({('stat', target, False, 1): metadata(stat.S_IFLNK)}, 'Fresh second metadata without symbolic links or reparse points'),
            ({('stat', target, False, 1): metadata(stat.S_IFREG, attributes=0x400)}, 'Fresh second metadata without symbolic links or reparse points'),
            ({('stat', target, True, 1): metadata(stat.S_IFDIR)}, 'Expected regular file'),
            ({('stat', root_name, True, 1): metadata(stat.S_IFREG)}, 'Expected plain directory'),
            ({('lstat', target, False, 1): FileNotFoundError('nonpending vanished')}, 'Only journal pending publication may disappear'),
            ({('stat', pending, True, 1): PermissionError('pending permission denied')}, 'pending permission denied'),
            ({('lstat', normalized(root / 'sub'), False, 1): FileNotFoundError('direct directory vanished')}, 'direct directory vanished'),
        ]
        for changes, message in cases:
            results = [run_fake(RecordingFS(infos, walk, changes), lambda module=module:
                       module['export_bytes'](root)) for module in (baseline, candidate)]
            self.assert_same_outcome(results, message)
            self.assertIsNotNone(results[0]['error'])
        # Both first reads happen before either pair validation; a second-read
        # failure retains that underlying first cause even if first was a link.
        changes = {('lstat', target, False, 1): metadata(stat.S_IFLNK),
                   ('stat', target, False, 1): OSError('second syscall is first raised error')}
        results = [run_fake(RecordingFS(infos, walk, changes), lambda module=module:
                   module['export_bytes'](root)) for module in (baseline, candidate)]
        self.assert_same_outcome(results, 'second syscall is first raised error')
        self.assertEqual(results[0]['trace'][-2:], [('lstat', target, False), ('stat', target, False)])
        # Final inode/size replacement is observed, not identity-rejected: this
        # helper promises metadata size, never an atomic file identity snapshot.
        changes = {('stat', target, True, 1): metadata(stat.S_IFREG, inode=999, size=19)}
        results = [run_fake(RecordingFS(infos, walk, changes), lambda module=module:
                   module['export_bytes'](root)) for module in (baseline, candidate)]
        self.assert_same_outcome(results)
        self.assertEqual(results[0]['value'], 56)
        # Existing pending rule also skips ancestry-origin FileNotFoundError.
        orphan = root / 'unreported'
        orphan_infos = copy.deepcopy(infos)
        orphan_infos[normalized(orphan)] = metadata(stat.S_IFDIR)
        orphan_infos[normalized(orphan / 'child.pending')] = metadata(stat.S_IFREG, size=23)
        orphan_walk = [(str(orphan), [], ['child.pending'])]
        changes = {('lstat', normalized(orphan), False, 1): FileNotFoundError('pending ancestry vanished')}
        results = [run_fake(RecordingFS(orphan_infos, orphan_walk, changes), lambda module=module:
                   module['export_bytes'](root)) for module in (baseline, candidate)]
        self.assert_same_outcome(results)
        self.assertEqual(results[0]['value'], 0)
        # The same ancestry failure for an ordinary name is vetoed.
        orphan_infos[normalized(orphan / 'ordinary.json')] = metadata(stat.S_IFREG, size=23)
        orphan_walk = [(str(orphan), [], ['ordinary.json'])]
        results = [run_fake(RecordingFS(orphan_infos, orphan_walk, changes), lambda module=module:
                   module['export_bytes'](root)) for module in (baseline, candidate)]
        self.assert_same_outcome(results, 'Only journal pending publication may disappear')

    def test_abba_schedule_fixed_budget_partial_first_cause_and_once_consume(self):
        # Root publishes the runner interface before source freeze; selected
        # definitions bind exclusively to fake clocks/readers/publication.
        tree = source_tree(DRIVER)
        declared = assignments(tree)
        self.assertEqual(literal(declared['PAIR_COMPONENTS']), ('identity', 'export_pair'))
        self.assertEqual(literal(declared['VARIANTS']), ('baseline', 'candidate'))
        self.assertEqual(literal(declared['ABBA']), ('baseline', 'candidate', 'candidate', 'baseline'))
        self.assertEqual(literal(declared['BLOCKS']), 32)
        self.assertEqual(literal(assignments(source_tree(OLD_DRIVER))['WALL_SECONDS']), 60)
        self.assertEqual(literal(assignments(source_tree(OLD_DRIVER))['RSS_BYTES']), 512 << 20)
        timer = FakeTimer()
        budget_ns = execute_definitions(OLD_DRIVER, dict(copy=copy,
            time=types.SimpleNamespace(perf_counter_ns=timer), WALL_SECONDS=60, RSS_BYTES=512 << 20),
            selected=('CostError', 'require', 'CpuBudget'))
        namespace = dict(copy=copy, PAIR_COMPONENTS=('identity', 'export_pair'),
            VARIANTS=('baseline', 'candidate'), ABBA=('baseline', 'candidate', 'candidate', 'baseline'), BLOCKS=32)
        ns = execute_definitions(DRIVER, namespace,
            selected=('PairError', 'require', 'pair_schedule', 'timed_pair', 'consume'))
        schedule = ns['pair_schedule']()
        self.assertEqual(len(schedule), 256)
        self.assertEqual(len({tuple(row.items()) for row in schedule}), 256)
        for block in range(32):
            rows = schedule[block*8:(block+1)*8]
            self.assertEqual([row['component'] for row in rows], ['identity']*4 + ['export_pair']*4)
            self.assertEqual([row['variant'] for row in rows], list(namespace['ABBA'])*2)
            self.assertEqual([row['position'] for row in rows], [1, 2, 3, 4]*2)
            self.assertTrue(all(row['block'] == block+1 for row in rows))
        for component in namespace['PAIR_COMPONENTS']:
            for variant in namespace['VARIANTS']:
                self.assertEqual(sum(row['component'] == component and row['variant'] == variant for row in schedule), 64)
        # Successful component observations do not renew the one fixed budget.
        budget = budget_ns['CpuBudget'](timer=timer, rss_reader=lambda: 2048)
        deadline = budget.deadline
        called = []
        facts = dict(fresh=True, raw_sha256_verified=False)
        result = ns['timed_pair'](schedule[0], lambda: called.append('fresh') or facts, budget)
        self.assertEqual(called, ['fresh'])
        self.assertEqual(result, dict(schedule[0], elapsed_ns=1000, facts=facts))
        self.assertEqual(budget.deadline, deadline)
        self.assertEqual(budget.peak_rss, 2048)
        # A postcheck veto retains returned evidence and the first cause object.
        budget = budget_ns['CpuBudget'](timer=FakeTimer([0, 1, 2, 3, 60*10**9]), rss_reader=lambda: 2048)
        with self.assertRaises(budget_ns['CostError']) as caught:
            ns['timed_pair'](schedule[0], lambda: facts, budget)
        first = caught.exception
        partial = copy.deepcopy(first.metadata_pair_partial)
        self.assertEqual(partial, dict(schedule=schedule[0], entered=True, operation_returned=True,
                                      elapsed_ns=1, facts=facts))
        self.assertIs(budget._first_failure, first)
        self.assertEqual(budget.deadline, 60*10**9)
        with self.assertRaises(budget_ns['CostError']) as repeated:
            ns['timed_pair'](schedule[1], lambda: self.fail('No operation after first veto'), budget)
        self.assertIs(repeated.exception, first)
        self.assertEqual(first.metadata_pair_partial, partial)
        # Operation failures retain their own first object; no postcheck replaces it.
        operation_error = OSError('synthetic operation first cause')
        budget = budget_ns['CpuBudget'](timer=FakeTimer(), rss_reader=lambda: 2048)
        def failed_operation():
            raise operation_error
        with self.assertRaises(OSError) as caught:
            ns['timed_pair'](schedule[0], failed_operation, budget)
        self.assertIs(caught.exception, operation_error)
        self.assertTrue(operation_error.metadata_pair_partial['entered'])
        self.assertFalse(operation_error.metadata_pair_partial['operation_returned'])
        self.assertIsNone(operation_error.metadata_pair_partial['elapsed_ns'])
        # Fixed RSS is observed after the operation as well as before it.
        rss = iter([512 << 20, (512 << 20)+1])
        budget = budget_ns['CpuBudget'](timer=FakeTimer(), rss_reader=lambda: next(rss))
        with self.assertRaisesRegex(budget_ns['CostError'], 'self RSS cap') as caught:
            ns['timed_pair'](schedule[0], lambda: [7, 7], budget)
        self.assertEqual(caught.exception.metadata_pair_partial['facts'], [7, 7])
        self.assertTrue(caught.exception.metadata_pair_partial['operation_returned'])
        # Exact integers, closed ABBA slots, and monotonic start counters.
        invalid = [dict(schedule[0], block=True), dict(schedule[0], position=True),
                   dict(schedule[0], variant='candidate'), dict(schedule[0], component='process_pair'),
                   dict(schedule[0], extra=1)]
        for row in invalid:
            budget = budget_ns['CpuBudget'](timer=FakeTimer())
            with self.assertRaisesRegex(ns['PairError'], 'Closed ABBA') as caught:
                ns['timed_pair'](row, lambda: self.fail('Invalid schedule cannot execute'), budget)
            self.assertFalse(caught.exception.metadata_pair_partial['entered'])
            self.assertIsNone(caught.exception.metadata_pair_partial['schedule'])
        callbacks = []
        class CallbackRow(dict):
            def __deepcopy__(self, memo):
                callbacks.append('deepcopy')
                raise AssertionError('Rejected custom row must not deepcopy')
            def __iter__(self):
                callbacks.append('iterate')
                raise AssertionError('Rejected custom row must not iterate')
        class CallbackValue:
            def __deepcopy__(self, memo):
                callbacks.append('value-deepcopy')
                raise AssertionError('Rejected custom value must not deepcopy')
            def __eq__(self, other):
                callbacks.append('value-equality')
                raise AssertionError('Rejected custom value must not compare')
        for row in (CallbackRow(schedule[0]), dict(schedule[0], component=CallbackValue()),
                    dict(schedule[0], variant=CallbackValue()), dict(schedule[0], block=CallbackValue())):
            budget = budget_ns['CpuBudget'](timer=FakeTimer())
            with self.assertRaisesRegex(ns['PairError'], 'Closed ABBA') as caught:
                ns['timed_pair'](row, lambda: self.fail('Rejected callback row cannot execute'), budget)
            self.assertIsNone(caught.exception.metadata_pair_partial['schedule'])
            self.assertIs(budget._first_failure, caught.exception)
        self.assertEqual(callbacks, [])
        budget = budget_ns['CpuBudget'](timer=FakeTimer([0, 10, 9]))
        with self.assertRaisesRegex(ns['PairError'], 'Ordered pair operation start'):
            ns['timed_pair'](schedule[0], lambda: self.fail('Regressing timer cannot execute'), budget)
        # consume performs a fresh frozen-source equality check and exactly one
        # exclusive publication. The mock writer models xb, never retries.
        protocol = dict(synthetic=True)
        published = {}
        publication_calls = []
        def publish(name, value):
            publication_calls.append(name)
            if name in published:
                raise FileExistsError('exclusive once-only marker already exists')
            published[name] = copy.deepcopy(value)
            return dict(path=name, bytes=1, sha256='c'*64)
        ns.update(OUT=Path('C:/e214-fake-output').absolute(),
            check_sources=lambda: copy.deepcopy(protocol), publish=publish,
            binding=lambda path: dict(path='synthetic/protocol_v1.json', bytes=1, sha256='d'*64))
        for name in ('controls_consumed_v1.json', 'measurement_consumed_v1.json'):
            ns['consume'](name, protocol)
            self.assertEqual(published[name], dict(attempt=1, automatic_retries=0,
                protocol_binding=dict(path='synthetic/protocol_v1.json', bytes=1, sha256='d'*64)))
            with self.assertRaises(FileExistsError):
                ns['consume'](name, protocol)
        self.assertEqual(publication_calls, ['controls_consumed_v1.json']*2 + ['measurement_consumed_v1.json']*2)
        prior_count = len(publication_calls)
        for name, candidate_protocol in [('worker_attempt_consumed_v1.json', protocol),
                                         ('controls_consumed_v1.json', dict(synthetic=False))]:
            with self.assertRaises(ns['PairError']):
                ns['consume'](name, candidate_protocol)
        self.assertEqual(len(publication_calls), prior_count)
        # The real measurement appends all four rows before comparing facts;
        # mismatch evidence remains saved by the surrounding failure receipt.
        measure = select_definition(tree, 'measure')
        loop = next(node for node in measure.body if isinstance(node, ast.Try)).body
        loop = next(node for node in loop if isinstance(node, ast.For))
        self.assertEqual(loop.body[1].value.func.attr, 'append')
        self.assertIsInstance(loop.body[2], ast.If)
        self.assertEqual(ast.dump(loop.body[2].test, include_attributes=False),
            ast.dump(ast.parse("row['position']==4", mode='eval').body, include_attributes=False))
        checks = [node for node in ast.walk(loop.body[2]) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Name) and node.func.id == 'require']
        self.assertEqual(len(checks), 1)
        self.assertEqual(checks[0].args[1].value, 'Equal paired identity receipts or export totals')

    def test_frozen_raw_identity_custody_and_describe_without_automatic_authority(self):
        tree = source_tree(DRIVER)
        # Selected exact custody code sees only synthetic declaration snapshots.
        # It must reject raw changes AND same-bytes physical replacement.
        root = Path('C:/e214-fake-custody').absolute()
        row = dict(binding=dict(path='synthetic/source.py', bytes=7, sha256='e'*64),
                   identity=dict(device=1, inode=2, size=7, mtime_ns=3, ctime_ns=4))
        records = {str(root / row['binding']['path']): copy.deepcopy(row)}
        ns = execute_definitions(DRIVER, dict(ROOT=root,
            load=lambda name: dict(protected_snapshots=[copy.deepcopy(row)]),
            snapshot=lambda path: copy.deepcopy(records[str(path)])),
            selected=('PairError', 'require', 'check_history', 'policy'))
        result = ns['check_history']()
        self.assertEqual(result, dict(files=1, bytes=7, identity_five_fields_unchanged=True,
            raw_sha256_unchanged=True, scientific_arrays_decoded=False))
        for kind, key, value in [('binding', 'sha256', 'f'*64), ('binding', 'bytes', 8),
                                 ('identity', 'device', 9), ('identity', 'inode', 9),
                                 ('identity', 'size', 9), ('identity', 'mtime_ns', 9), ('identity', 'ctime_ns', 9)]:
            changed = copy.deepcopy(row); changed[kind][key] = value
            records[str(root / row['binding']['path'])] = changed
            with self.assertRaisesRegex(ns['PairError'], 'raw bytes and five physical fields'):
                ns['check_history']()
        records[str(root / row['binding']['path'])] = copy.deepcopy(row)
        self.assertEqual(ns['check_history'](), result)
        policy = ns['policy']()
        for key in ('actual_authority', 'production_wired', 'phase_plan_connected_to_native',
                    'default_execution_chain_changed', 'original_native_attempt_repeated',
                    'budget_extension', 'scientific_completion', 'arrays_decoded'):
            self.assertIs(policy[key], False)
        for key in ('native_worker_launches', 'gpu_queries', 'model_calls', 'field_calls',
                    'optimizer_updates', 'automatic_retries'):
            self.assertEqual(policy[key], 0)
        self.assertEqual((policy['quality'], policy['formal_margin'], policy['training_admission'],
                          policy['full_gradient_scientific_completions']), ('NOT_EVALUATED', 'NOT_SET', 'NO_GO', '0/2'))
        for module in (identity_modules()[1], identity_modules()[2]) + export_modules():
            def reject(*args, **kwargs):
                raise AssertionError('Description performs no I/O')
            with mock.patch.object(Path, 'lstat', reject), mock.patch.object(Path, 'stat', reject), \
                 mock.patch.object(Path, 'read_bytes', reject), mock.patch.object(os, 'lstat', reject), \
                 mock.patch.object(os, 'stat', reject), mock.patch.object(builtins, 'open', reject):
                description = module['describe']()
                self.assertIs(description['actual_authority'], False)
        # A fresh driver import contains only definitions, lexical constants,
        # and the inactive __main__ guard; it cannot call a stage or native API.
        top_calls = [node for node in tree.body if isinstance(node, ast.Expr)
                     and isinstance(node.value, ast.Call)]
        self.assertEqual(top_calls, [])
        self.assertTrue(all(not isinstance(node, (ast.With, ast.Try, ast.For, ast.While)) for node in tree.body))
        main = select_definition(tree, 'main')
        default = next(node for node in main.body if isinstance(node, ast.If))
        called_names = {node.func.id for node in ast.walk(default) if isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)}
        self.assertEqual(called_names, {'print', 'dict', 'policy'})
        self.assertTrue(any(isinstance(node, ast.Return) and node.value.value == 0 for node in default.body))
        default_dict = next(node for node in ast.walk(default) if isinstance(node, ast.Call)
                            and isinstance(node.func, ast.Name) and node.func.id == 'dict')
        keywords = {keyword.arg: keyword.value for keyword in default_dict.keywords if keyword.arg}
        self.assertEqual(keywords['status'].value, 'DESCRIBE_ONLY_CPU_METADATA_PAIR')
        self.assertIs(keywords['execution_ready'].value, False)
        self.assertEqual(keywords['native_calls'].value, 0)
        emitted = []
        main_ns = execute_definitions(DRIVER, dict(sys=types.SimpleNamespace(argv=['synthetic-driver']),
            json=json, print=lambda value: emitted.append(json.loads(value))), selected=('policy', 'main'))
        def reject_io(*args, **kwargs):
            raise AssertionError('Default description cannot observe a file')
        with mock.patch.object(Path, 'lstat', reject_io), mock.patch.object(Path, 'stat', reject_io), \
             mock.patch.object(Path, 'read_bytes', reject_io), mock.patch.object(os, 'lstat', reject_io), \
             mock.patch.object(os, 'stat', reject_io), mock.patch.object(builtins, 'open', reject_io):
            self.assertEqual(main_ns['main'](), 0)
            main_ns['sys'].argv = ['synthetic-driver', '--describe']
            self.assertEqual(main_ns['main'](), 0)
        self.assertEqual(len(emitted), 2)
        self.assertEqual(emitted[0], emitted[1])
        self.assertFalse(emitted[0]['execution_ready'])
        self.assertEqual(emitted[0]['training_admission'], 'NO_GO')
        prepare = select_definition(tree, 'prepare')
        prepare_text = ast.dump(prepare, include_attributes=False)
        self.assertIn('protected_snapshots', prepare_text)
        self.assertIn('frozen_probe_sources', prepare_text)
        self.assertIn('previous_artifacts', prepare_text)
        self.assertIn('formal_thesis_body', prepare_text)
        self.assertIn('OLD_RECORD', prepare_text)
        declarations = assignments(tree)
        self.assertEqual(literal(declarations['NEW']), [IDENTITY_CANDIDATE, EXPORT_CANDIDATE, DRIVER, THIS_CONTROL])
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module or '')
                imports.extend(alias.name for alias in node.names)
        self.assertFalse(any(name.startswith(prefix) for name in imports for prefix in
            ('torch', 'numpy', 'scipy', 'pynvml', 'subprocess', 'models', 'datasets')))
        forbidden = {'Popen', 'create_job', 'CreateJobObjectW', 'CreateProcessW', 'ShellExecuteW',
            'native_entry', 'initialize_encoder_state', 'state_hash', 'forward', 'backward',
            'step', 'Optimizer', 'nvmlInit', 'empty_cache', 'synchronize'}
        self.assertFalse(any(isinstance(node, ast.Call) and
            ((isinstance(node.func, ast.Name) and node.func.id in forbidden) or
             (isinstance(node.func, ast.Attribute) and node.func.attr in forbidden)) for node in ast.walk(tree)))
        cls = select_definition(source_tree(THIS_CONTROL), 'MetadataPairChecks')
        methods = [node.name for node in cls.body if isinstance(node, ast.FunctionDef) and node.name.startswith('test_')]
        self.assertEqual(len(methods), 6)
        self.assertEqual(len(set(methods)), 6)
        # No source-bound check reads or decodes historical scientific arrays.
        self.assertFalse(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                             and node.func.attr in ('load', 'read_csv', 'loadtxt', 'fromfile')
                             for node in ast.walk(source_tree(THIS_CONTROL))))


if __name__ == '__main__':
    unittest.main(verbosity=2)
