"""Eight source-bound CPU controls for the unwired E217 metadata candidates.

Source AST is read for binding; metadata guards use synthetic declarations and
readings with tiny CPU threads. No actual source/runtime metadata or checkpoint
payload is observed, no model/native/GPU capability or old suite is executed.
Threaded file reads preserve per-file order and declared error selection;
global file observation order and fail-fast side effects are explicitly changed.
"""
import ast
import builtins
from contextlib import ExitStack
import copy
import os
from pathlib import Path
import stat
import threading
import types
import unittest
from unittest import mock

from assets import development_sampling_identity_plan_v1 as baseline_identity
from assets import development_sampling_identity_threaded_v2 as threaded
from assets import development_sampling_export_size_v2 as baseline_export
from assets import development_sampling_export_size_v3 as candidate_export

ROOT = Path(__file__).absolute().parents[2]
DRIVER = 'assets/probe_development_sampling_metadata_thread_pair_v2.py'
THIS_CONTROL = 'tests/regression/development_sampling_metadata_thread_pair_v2_checks.py'

def info(mode, *, inode=20, size=7, mtime=30, ctime=40, attrs=0):
    return types.SimpleNamespace(st_mode=mode, st_dev=1, st_ino=inode, st_size=size,
        st_mtime_ns=mtime, st_ctime_ns=ctime, st_file_attributes=attrs)

def tree(relative):
    return ast.parse((ROOT/relative).read_bytes(), filename=relative)

def definition(parsed, name):
    matches = [node for node in parsed.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name]
    if len(matches) != 1: raise AssertionError('One exact source definition: '+name)
    return matches[0]

def assignments(parsed):
    return {node.targets[0].id:node.value for node in parsed.body if isinstance(node, ast.Assign)
        and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)}

def execute(nodes, namespace):
    result = dict(namespace)
    module = ast.fix_missing_locations(ast.Module(body=copy.deepcopy(nodes), type_ignores=[]))
    exec(compile(module, '<E217-source-bound-fake-only>', 'exec'), result)
    return result

class FakeFS:
    """Thread-safe fresh-read recorder; hooks execute outside its metadata lock."""
    def __init__(self, infos, walk=(), changes=None, hook=None):
        self.infos, self.walk = copy.deepcopy(infos), list(walk)
        self.changes, self.hook = dict(changes or {}), hook
        self.trace, self.counts, self.lock = [], {}, threading.Lock()
    def read(self, kind, path, follow):
        key = str(Path(path)); ordinal_key = kind, key, follow
        with self.lock:
            ordinal = self.counts.get(ordinal_key, 0)+1; self.counts[ordinal_key] = ordinal
            self.trace.append((kind, key, follow, ordinal, threading.get_ident()))
            value = self.changes.get((kind, key, follow, ordinal), self.infos.get(key))
            if not isinstance(value, BaseException): value = copy.deepcopy(value)
        if self.hook is not None: self.hook(kind, key, ordinal)
        if isinstance(value, BaseException): raise value
        if value is None: raise FileNotFoundError(key)
        return value
    def lstat(self, path): return self.read('lstat', path, False)
    def stat(self, path, *, follow_symlinks=True): return self.read('stat', path, follow_symlinks)
    def walking(self, path, *, followlinks):
        if followlinks is not False: raise AssertionError('No following walk')
        with self.lock: self.trace.append(('walk', str(Path(path)), False, 1, threading.get_ident()))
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
    root, images = Path('C:/E217-fake-root').absolute(), Path('C:/E217-fake-images').absolute()
    sources, runtime, infos = [], [], {}
    source_names = ['assets/a%03d.py' % value for value in range(8)]+['assets/later/z.py']
    for index, name in enumerate(source_names):
        identity = dict(device=1, inode=100+index, size=7, mtime_ns=30, ctime_ns=40)
        sources.append(dict(binding=dict(path=name, bytes=7, sha256='a'*64), identity=identity))
        infos[str(root/name)] = info(stat.S_IFREG | 0o600, inode=100+index)
    names = list(baseline_identity.original.RUNTIME_RELATIVE_FILES)+[str(images/'python.exe'), str(images/'python39.dll')]
    for index, name in enumerate(sorted(names)):
        path = Path(name); path = path if path.is_absolute() else root/path
        runtime.append(dict(binding=dict(path=name, bytes=7, sha256='b'*64), path=name,
            device=1, inode=200+index, size=7, mtime_ns=30))
        infos[str(path)] = info(stat.S_IFREG | 0o600, inode=200+index)
    for path in list(infos):
        for parent in Path(path).parents: infos.setdefault(str(parent), info(stat.S_IFDIR | 0o700))
    return root, sources, runtime, infos

def export_fixture():
    root = Path('C:/E217-fake-export').absolute()
    infos = {str(path):info(stat.S_IFDIR | 0o700) for path in (root, *root.parents)}
    infos[str(root/'sub')] = info(stat.S_IFDIR | 0o700)
    for name, size in [('a.json', 7), ('write.pending.json', 11), ('sub/c.json', 13)]:
        infos[str(root/name)] = info(stat.S_IFREG | 0o600, size=size)
    walk = [(str(root), ['sub'], ['a.json', 'write.pending.json']),
            (str(root/'sub'), [], ['c.json']), (str(root/'empty'), [], [])]
    return root, infos, walk

def normalized_trace(fs):
    return [row[:3] for row in fs.trace]

class MetadataThreadPairChecks(unittest.TestCase):
    def test_identity_success_fresh_passes_four_file_batches_and_directory_barriers(self):
        root, sources, runtime, infos = identity_fixture()
        plan = threaded.compile_plan(sources, runtime, root=root)
        baseline = FakeFS(infos)
        with baseline.patches(): expected = baseline_identity.check_plan(plan)
        first_batch = {str(root/('assets/a%03d.py' % index)) for index in range(4)}
        barrier, active, maximum = threading.Barrier(4), set(), [0]
        lock = threading.Lock()
        def hook(kind, path, ordinal):
            if kind != 'lstat': return
            if stat.S_ISDIR(infos[path].st_mode):
                with lock: self.assertFalse(active, 'Directory cannot cross a file batch barrier')
                return
            if ordinal % 2:
                with lock:
                    active.add(path); maximum[0] = max(maximum[0], len(active))
                if path in first_batch: barrier.wait(timeout=5)
            else:
                with lock: active.remove(path)
        fs = FakeFS(infos, hook=hook)
        pool = threaded.FilePool(max_workers=4)
        try:
            with fs.patches():
                self.assertEqual(threaded.check_plan(plan, pool=pool), expected)
                one = len(fs.trace)
                self.assertEqual(threaded.check_plan(plan, pool=pool), expected)
            self.assertEqual(maximum[0], 4)
            self.assertEqual(len(fs.trace), 2*one)
            for name in [str(root/row['binding']['path']) for row in sources]+[
                    str(Path(row['path']) if Path(row['path']).is_absolute() else root/row['path']) for row in runtime]:
                self.assertEqual([row[3] for row in fs.trace if row[1] == name], [1, 2, 3, 4])
            self.assertEqual(pool.receipt()['passes_completed'], 2)
            self.assertFalse(pool.receipt()['pass_active'])
        finally: pool.close()
        self.assertEqual(pool.receipt()['threads_alive'], 0)

    def test_identity_reverse_completion_chooses_declared_cause_and_stops_next_batch(self):
        root, sources, runtime, infos = identity_fixture()
        plan = threaded.compile_plan(sources, runtime, root=root)
        first, second = PermissionError('ordinal first'), OSError('ordinal secondary')
        released = threading.Event()
        zero, one, three = [str(root/('assets/a%03d.py' % index)) for index in (0, 1, 3)]
        def hook(kind, path, ordinal):
            if path == zero and ordinal == 1:
                self.assertTrue(released.wait(timeout=5))
            if path == three and ordinal == 2: released.set()
        fs = FakeFS(infos, changes={('lstat', zero, False, 1):first, ('lstat', one, False, 1):second}, hook=hook)
        pool = threaded.FilePool(max_workers=4)
        try:
            with fs.patches(), self.assertRaises(PermissionError) as caught:
                threaded.check_plan(plan, pool=pool)
            self.assertIs(caught.exception, first)
            self.assertTrue(released.is_set())
            self.assertFalse(any(row[1] == str(root/'assets/a004.py') for row in fs.trace))
            self.assertFalse(any(row[1] == str(root/'assets/later') for row in fs.trace))
            partial = first.identity_threaded_partial
            self.assertTrue(partial['drained'])
            self.assertEqual(partial['future_results_completed'], 4)
            self.assertEqual(pool.receipt()['passes_failed'], 1)
            self.assertFalse(pool.receipt()['pass_active'])
        finally: pool.close()

    def test_identity_submission_failure_drains_and_close_failure_never_retries(self):
        root, sources, runtime, infos = identity_fixture()
        plan = threaded.compile_plan(sources, runtime, root=root); fs = FakeFS(infos)
        pool = threaded.FilePool(max_workers=4)
        original_submit = threaded.ThreadPoolExecutor.submit
        submitted, rejection = [], OSError('original submission refusal')
        def submit(executor, *args, **kwargs):
            submitted.append(True)
            if len(submitted) == 2: raise rejection
            return original_submit(executor, *args, **kwargs)
        try:
            with fs.patches(), mock.patch.object(threaded.ThreadPoolExecutor, 'submit', submit), self.assertRaises(OSError) as caught:
                threaded.check_plan(plan, pool=pool)
            self.assertIs(caught.exception, rejection)
            self.assertEqual(len(submitted), 2)
            self.assertIsNone(rejection.identity_threaded_partial['drained'])
            self.assertTrue(rejection.identity_threaded_partial['returned_futures_drained'])
            self.assertEqual(rejection.identity_threaded_partial['future_results_completed'], 1)
            self.assertFalse(any(row[1] == str(root/'assets/a004.py') for row in fs.trace))
        finally: pool.close()
        orphaned = threaded.FilePool(max_workers=4); fs = FakeFS(infos)
        refusal = OSError('metadata queued but submit returned no Future'); enqueued = []
        def enqueue_then_raise(executor, *args, **kwargs):
            future = original_submit(executor, *args, **kwargs); enqueued.append(future)
            future.result(); raise refusal
        try:
            with fs.patches(), mock.patch.object(threaded.ThreadPoolExecutor, 'submit', enqueue_then_raise), \
                    self.assertRaises(OSError) as caught: threaded.check_plan(plan, pool=orphaned)
            self.assertIs(caught.exception, refusal); partial = refusal.identity_threaded_partial
            self.assertTrue(partial['possible_unreturned_task']); self.assertIsNone(partial['drained'])
            self.assertTrue(partial['returned_futures_drained']); self.assertEqual(partial['future_results_completed'], 0)
            for kind in ('file', 'total'):
                for field in ('attempted', 'returned'): self.assertIsNone(partial[kind+'_lstat_'+field])
            possible = partial['batches'][0]['possibly_unreturned_task']
            self.assertEqual((possible['attempted'], possible['returned'], possible['completion']), (None, None, None))
            self.assertTrue(partial['batches'][0]['submission_failure']['task_possible'])
            self.assertEqual(fs.counts[('lstat', str(root/'assets/a000.py'), False)], 2)
            receipt = orphaned.receipt(); self.assertTrue(receipt['poisoned']); self.assertTrue(receipt['close_required'])
            before = list(fs.trace)
            with fs.patches(), self.assertRaises(ValueError): threaded.check_plan(plan, pool=orphaned)
            self.assertEqual(fs.trace, before); self.assertEqual(len(enqueued), 1)
        finally: orphaned.close()
        closed = orphaned.receipt(); self.assertTrue(closed['final_custody_closed']); self.assertTrue(closed['closed'])
        self.assertFalse(closed['close_required']); self.assertEqual(closed['threads_alive'], 0)
        with self.assertRaises(ValueError): orphaned.close()
        for seam in ('_register_future', '_finish_batch'):
            pending = threaded.FilePool(max_workers=4); fs = FakeFS(infos)
            failure = InterruptedError('original '+seam+' boundary interruption')
            def registration(futures, item, future, batch, partial):
                future.result(); raise failure
            def aggregation(futures, batch, partial, errors): raise failure
            try:
                with fs.patches(), mock.patch.object(threaded, seam,
                        registration if seam == '_register_future' else aggregation), \
                        self.assertRaises(InterruptedError) as caught: threaded.check_plan(plan, pool=pending)
                self.assertIs(caught.exception, failure); partial = failure.identity_threaded_partial
                self.assertIsNone(partial['drained']); self.assertTrue(partial['returned_futures_drained'])
                for kind in ('file', 'total'):
                    for field in ('attempted', 'returned'): self.assertIsNone(partial[kind+'_lstat_'+field])
                if seam == '_register_future':
                    self.assertTrue(partial['possible_unreturned_task'])
                    self.assertEqual(partial['file_lstat_attempted_known'], 0)
                    self.assertEqual(partial['future_results_completed'], 0)
                else:
                    self.assertFalse(partial['failure_selection_complete']); self.assertIsNone(partial['primary_ordinal'])
                    self.assertEqual(partial['batches'][0]['boundary_failure']['message'], str(failure))
                    self.assertEqual((partial['file_lstat_attempted_known'], partial['file_lstat_returned_known']), (8, 8))
                self.assertEqual(fs.counts[('lstat', str(root/'assets/a000.py'), False)], 2)
                self.assertFalse(any(row[1] == str(root/'assets/a004.py') for row in fs.trace))
                receipt = pending.receipt(); self.assertTrue(receipt['poisoned']); self.assertTrue(receipt['close_required'])
                before = list(fs.trace)
                with fs.patches(), self.assertRaises(ValueError): threaded.check_plan(plan, pool=pending)
                self.assertEqual(fs.trace, before)
            finally: pending.close()
            closed = pending.receipt(); self.assertTrue(closed['final_custody_closed'])
            self.assertFalse(closed['close_required']); self.assertEqual(closed['threads_alive'], 0)
            with self.assertRaises(ValueError): pending.close()
        joined = threaded.FilePool(max_workers=4); fs = FakeFS(infos)
        interrupted, submitted = InterruptedError('main join interrupted after actual task done'), []
        class InterruptOnce:
            def __init__(self, future): self.future, self.calls = future, 0
            def result(self, *args, **kwargs):
                self.calls += 1
                if self.calls == 1: raise interrupted
                return self.future.result(*args, **kwargs)
            def __getattr__(self, name): return getattr(self.future, name)
        wrapper_kind = InterruptOnce
        def completed_then_interrupt(executor, *args, **kwargs):
            future = original_submit(executor, *args, **kwargs); submitted.append(future)
            if len(submitted) == 1:
                future.result()  # A real fixture task did its two reads already.
                self.assertTrue(future.done())
                return wrapper_kind(future)
            return future
        try:
            with fs.patches(), mock.patch.object(threaded.ThreadPoolExecutor, 'submit', completed_then_interrupt), \
                    self.assertRaises(InterruptedError) as caught:
                threaded.check_plan(plan, pool=joined)
            self.assertIs(caught.exception, interrupted)
            partial = interrupted.identity_threaded_partial
            self.assertTrue(partial['drained']); self.assertEqual(partial['future_results_completed'], 4)
            self.assertEqual((partial['file_lstat_attempted'], partial['file_lstat_returned']), (8, 8))
            self.assertEqual(len(submitted), 4)
            self.assertEqual(fs.counts[('lstat', str(root/'assets/a000.py'), False)], 2)
            self.assertFalse(any(row[1] == str(root/'assets/a004.py') for row in fs.trace))
        finally: joined.close()
        unknown = threaded.FilePool(max_workers=4); fs = FakeFS(infos)
        interrupted, unavailable = InterruptedError('first join cause'), OSError('completed result unavailable')
        submitted = []
        class UnavailableResult(InterruptOnce):
            def result(self, *args, **kwargs):
                self.calls += 1
                raise interrupted if self.calls == 1 else unavailable
        wrapper_kind = UnavailableResult
        try:
            with fs.patches(), mock.patch.object(threaded.ThreadPoolExecutor, 'submit', completed_then_interrupt), \
                    self.assertRaises(InterruptedError) as caught:
                threaded.check_plan(plan, pool=unknown)
            self.assertIs(caught.exception, interrupted)
            partial = interrupted.identity_threaded_partial; first = partial['batches'][0]['tasks'][0]
            self.assertFalse(first['result_counts_known'])
            self.assertEqual((first['attempted'], first['returned']), (None, None))
            for kind in ('file', 'total'):
                for field in ('attempted', 'returned'): self.assertIsNone(partial[kind+'_lstat_'+field])
            self.assertEqual((partial['file_lstat_attempted_known'], partial['file_lstat_returned_known']), (6, 6))
            self.assertTrue(partial['drained']); self.assertEqual(partial['future_results_completed'], 4)
            self.assertEqual(fs.counts[('lstat', str(root/'assets/a000.py'), False)], 2)
            self.assertFalse(any(row[1] == str(root/'assets/a004.py') for row in fs.trace))
            self.assertTrue(any(row['error']['message'] == str(unavailable) for row in partial['secondary_errors']))
        finally: unknown.close()
        closing = threaded.FilePool(max_workers=4)
        original_shutdown = threaded.ThreadPoolExecutor.shutdown
        calls, failure = [], OSError('shutdown returned then fixture veto')
        def shutdown(executor, *args, **kwargs):
            calls.append((args, kwargs)); original_shutdown(executor, *args, **kwargs); raise failure
        with mock.patch.object(threaded.ThreadPoolExecutor, 'shutdown', shutdown):
            with self.assertRaises(OSError) as caught: closing.close()
            self.assertIs(caught.exception, failure)
            with self.assertRaises(ValueError): closing.close()
        self.assertEqual(calls, [((), {'wait': True})])
        self.assertTrue(closing.receipt()['close_attempted'])
        self.assertIsNotNone(closing.receipt()['close_failure'])
        self.assertEqual(closing.receipt()['threads_alive'], 0)
        guarded = threaded.FilePool(max_workers=4)
        executor = threaded._pool(guarded)['executor']; actual_threads = set(executor._threads)
        class FakeAlive:
            def is_alive(self): return True
        calls = []
        def alive_after_shutdown(owner, *args, **kwargs):
            calls.append((args, kwargs)); original_shutdown(owner, *args, **kwargs)
            owner._threads = {FakeAlive()}
        try:
            with mock.patch.object(threaded.ThreadPoolExecutor, 'shutdown', alive_after_shutdown):
                with self.assertRaises(ValueError) as caught: guarded.close()
                saved = guarded.receipt()
                self.assertTrue(saved['shutdown_returned']); self.assertFalse(saved['closed'])
                self.assertTrue(saved['close_attempted']); self.assertEqual(saved['threads_alive'], 1)
                self.assertIsNotNone(saved['close_failure'])
                self.assertEqual(caught.exception.identity_threaded_pool_partial, saved)
                with self.assertRaises(ValueError): guarded.close()
            self.assertEqual(calls, [((), {'wait': True})])
        finally: executor._threads = actual_threads
        self.assertTrue(all(not thread.is_alive() for thread in actual_threads))

    def test_identity_active_pass_refuses_overlap_and_close_without_losing_fresh_failure(self):
        root, sources, runtime, infos = identity_fixture()
        plan = threaded.compile_plan(sources, runtime, root=root)
        entered, release, errors = threading.Event(), threading.Event(), []
        zero = str(root/'assets/a000.py')
        def hook(kind, path, ordinal):
            if path == zero and ordinal == 1:
                entered.set(); self.assertTrue(release.wait(timeout=5))
        fs = FakeFS(infos, hook=hook); pool = threaded.FilePool(max_workers=4)
        def pass_():
            try: threaded.check_plan(plan, pool=pool)
            except BaseException as error: errors.append(error)
        caller = threading.Thread(target=pass_)
        try:
            with fs.patches():
                caller.start(); self.assertTrue(entered.wait(timeout=5))
                self.assertTrue(pool.receipt()['pass_active'])
                before = list(fs.trace)
                with self.assertRaises(ValueError): threaded.check_plan(plan, pool=pool)
                with self.assertRaises(ValueError): pool.close()
                self.assertFalse(pool.receipt()['close_attempted'])
                release.set(); caller.join(timeout=5); self.assertFalse(caller.is_alive())
                self.assertEqual(errors, [])
                self.assertGreaterEqual(len(fs.trace), len(before))
                changed = copy.copy(infos[zero]); changed.st_ctime_ns += 1
                fs.changes[('lstat', zero, False, 3)] = changed
                with self.assertRaises(ValueError): threaded.check_plan(plan, pool=pool)
                self.assertEqual(fs.counts[('lstat', zero, False)], 3)
                self.assertFalse(pool.receipt()['pass_active'])
        finally:
            release.set(); caller.join(timeout=5)
            if not pool.receipt()['close_attempted']: pool.close()

    def test_export_string_dispatch_same_fresh_trace_ancestor_cache_and_case_keys(self):
        root, infos, walk = export_fixture()
        base_fs, next_fs = FakeFS(infos, walk), FakeFS(infos, walk)
        with base_fs.patches(): baseline = baseline_export.export_bytes(root)
        with next_fs.patches(): candidate = candidate_export.export_bytes(root)
        self.assertEqual((baseline, candidate), (31, 31))
        self.assertEqual(normalized_trace(next_fs), normalized_trace(base_fs))
        before = normalized_trace(next_fs)
        with next_fs.patches(): self.assertEqual(candidate_export.export_bytes(root), 31)
        self.assertEqual(normalized_trace(next_fs), before+before)
        file_reads = [row[:3] for row in next_fs.trace[:len(base_fs.trace)] if row[1] == str(root/'a.json')]
        self.assertEqual(file_reads, [('lstat', str(root/'a.json'), False), ('stat', str(root/'a.json'), False),
                                     ('stat', str(root/'a.json'), True)])
        self.assertEqual(candidate_export.ExportSizeError, baseline_export.ExportSizeError)
        owner = candidate_export._WalkBase(str(root))
        self.assertIsNone(owner._child_ancestors)
        self.assertEqual(owner.child('a.json'), str(root/'a.json'))
        self.assertIsNone(owner._child_ancestors)
        self.assertTrue(all(isinstance(path, Path) for path in owner.child_ancestors()))
        parsed = tree('assets/development_sampling_export_size_v3.py')
        directory = definition(parsed, '_directory')
        self.assertTrue(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                            and node.func.id == 'Path' for node in ast.walk(directory)))
        if os.name == 'nt': self.assertEqual(Path(str(root).upper()), root)

    def test_export_reparse_errors_pending_any_origin_and_final_metadata_freshness(self):
        root, infos, walk = export_fixture(); target = str(root/'a.json')
        changed = copy.copy(infos[target]); changed.st_size = 99
        for helper in (baseline_export.export_bytes, candidate_export.export_bytes):
            fs = FakeFS(infos, walk, {('stat', target, True, 1):changed})
            with fs.patches(): self.assertEqual(helper(root), 123)
            for kind, follow in (('lstat', False), ('stat', False), ('stat', True)):
                bad_values = [info(stat.S_IFLNK | 0o777), PermissionError('original filesystem permission refusal')]
                if follow is False: bad_values.append(info(stat.S_IFREG | 0o600, attrs=0x400))
                for bad in bad_values:
                    fs = FakeFS(infos, walk, {(kind, target, follow, 1):bad})
                    with fs.patches(), self.assertRaises(ValueError if not isinstance(bad, BaseException) else PermissionError):
                        helper(root)
            pending = str(root/'write.pending.json')
            for kind, follow in (('lstat', False), ('stat', False), ('stat', True)):
                fs = FakeFS(infos, walk, {(kind, pending, follow, 1):FileNotFoundError('pending vanished')})
                with fs.patches(): self.assertEqual(helper(root), 20)
            # A newly yielded fake walk base models an ancestor which was not
            # previously checked. The file's FNF catch includes this origin.
            module = baseline_export if helper is baseline_export.export_bytes else candidate_export
            parent = str(root/'unseen')
            child = str(Path(parent)/'write.pending.json')
            local = dict(infos); local[child] = info(stat.S_IFREG | 0o600)
            fs = FakeFS(local, changes={('lstat', parent, False, 1):FileNotFoundError('ancestry vanished')})
            with fs.patches(), self.assertRaises(FileNotFoundError): module._file(Path(child), set())
            fs = FakeFS(local, [(str(root), [], []), (parent, [], ['write.pending.json'])])
            with fs.patches(): self.assertEqual(helper(root), 0)
            directory_fs = FakeFS(local, [(str(root), ['unseen'], [])])
            with directory_fs.patches(), self.assertRaises(FileNotFoundError): helper(root)
            ordinary = FakeFS(infos, walk, {('lstat', target, False, 1):FileNotFoundError('ordinary vanished')})
            with ordinary.patches(), self.assertRaises(module.ExportSizeError): helper(root)

    def test_describe_compile_invalid_tokens_and_thread_count_are_pure(self):
        root, sources, runtime, unused = identity_fixture(); touched = []
        def forbidden(*args, **kwargs):
            touched.append(True); raise AssertionError('Pure declaration operation touched files or threads')
        with mock.patch.object(Path, 'lstat', forbidden), mock.patch.object(Path, 'stat', forbidden), \
                mock.patch.object(os, 'lstat', forbidden), mock.patch.object(os, 'stat', forbidden), \
                mock.patch.object(threaded.ThreadPoolExecutor, '__init__', forbidden):
            plan = threaded.compile_plan(sources, runtime, root=root)
            self.assertEqual(type(plan), baseline_identity.IdentityPlan)
            self.assertFalse(plan.receipt()['actual_authority'])
            for module in (threaded, candidate_export):
                desc = module.describe()
                self.assertFalse(desc['actual_authority'])
                self.assertFalse(desc.get('production_wired', False))
            for bad in (None, True, {}, [], sources[::-1]):
                with self.assertRaises(ValueError): threaded.compile_plan(bad, runtime, root=root)
            for workers in (True, False, 0, 1, 8, '4'):
                with self.assertRaises(ValueError): threaded.FilePool(max_workers=workers)
            for pool in (None, True, {}, object()):
                with self.assertRaises(ValueError): threaded.check_plan(plan, pool=pool)
        self.assertEqual(touched, [])
        startup = OSError('queued readiness thread.start fixture refusal')
        with mock.patch.object(threading.Thread, 'start', side_effect=startup), self.assertRaises(OSError) as caught:
            threaded.FilePool(max_workers=4)
        self.assertIs(caught.exception, startup)
        self.assertEqual(startup.identity_threaded_partial['stage'], 'pool_initialization')
        self.assertEqual(startup.identity_threaded_partial['filesystem_observations_attempted'], 0)
        self.assertFalse(startup.file_pool_initialization_partial['queued_readiness_completion_claimed'])
        self.assertTrue(startup.file_pool_initialization_partial['close_attempted'])
        self.assertEqual(startup.file_pool_initialization_partial['threads_alive'], 0)
        self.assertEqual(startup.file_pool_initialization_partial['readiness_completion_observed'], 0)

    def test_driver_closed_schedule_default_dispatch_and_once_only_boundaries(self):
        parsed = tree(DRIVER); names = assignments(parsed)
        scopes = ast.literal_eval(names['SCOPES'])
        abba = ast.literal_eval(names['ABBA']); blocks = ast.literal_eval(names['BLOCKS'])
        self.assertEqual((scopes, abba, blocks),
                         (('identity', 'export_pair', 'combined_proxy'), ('baseline', 'candidate', 'candidate', 'baseline'), 32))
        expected = [dict(scope=scope, block=block, position=position, variant=variant)
            for block in range(1, 33) for scope in scopes for position, variant in enumerate(abba, 1)]
        schedule = definition(parsed, 'pair_schedule')
        namespace = execute([schedule], dict(SCOPES=scopes, ABBA=abba, BLOCKS=blocks))
        self.assertEqual(namespace['pair_schedule'](), expected)
        self.assertEqual(len(expected), 384)
        main = definition(parsed, 'main'); printed, attempted = [], []
        def denied(): attempted.append(True); raise AssertionError('Default path dispatched an explicit stage')
        import json
        fake_sys = types.SimpleNamespace(argv=['fake-driver'])
        namespace = execute([main], dict(sys=fake_sys, json=json, print=printed.append,
            prepare=denied, controls=denied, measure=denied, archive=denied,
            policy=lambda:dict(actual_authority=False), require=lambda condition, message:
                self.assertTrue(condition, message)))
        for args in ([], ['--describe']):
            fake_sys.argv = ['fake-driver']+args; self.assertEqual(namespace['main'](), 0)
        self.assertEqual(attempted, [])
        for value in printed: self.assertFalse(json.loads(value)['actual_authority'])
        self.assertIn(THIS_CONTROL, ast.literal_eval(names['NEW']))
        self.assertEqual(ast.literal_eval(names['TEST_MODULE']),
                         'tests.regression.development_sampling_metadata_thread_pair_v2_checks')
        methods = [node.name for node in definition(tree(THIS_CONTROL), 'MetadataThreadPairChecks').body
                   if isinstance(node, ast.FunctionDef) and node.name.startswith('test_')]
        self.assertEqual(len(methods), 8)
        returned, failure = dict(metadata_only=True), ValueError('CPU pair postcheck veto')
        class Budget:
            last = 90
            def __init__(self): self.values = iter((100, 150))
            def timer(self): return next(self.values)
            def check(self, label):
                if label == 'pair_after': raise failure
        def require(condition, message):
            if not condition: raise ValueError(message)
        timed = execute([definition(parsed, 'timed_pair')], dict(require=require, SCOPES=scopes,
            BLOCKS=blocks, ABBA=abba))['timed_pair']
        with self.assertRaises(ValueError) as caught:
            timed(expected[0], lambda:returned, Budget())
        self.assertIs(caught.exception, failure)
        partial = failure.pair_operation_partial
        self.assertTrue(partial['entered']); self.assertTrue(partial['operation_returned'])
        self.assertIs(partial['facts'], returned); self.assertEqual(partial['elapsed_ns'], 50)
        with self.assertRaises(ValueError): timed(expected[0], lambda:dict(other=True), Budget())
        self.assertIs(failure.pair_operation_partial, partial)
        calls = [node for node in ast.walk(definition(parsed, 'measure')) if isinstance(node, ast.Call)]
        self.assertFalse(any(isinstance(node.func, ast.Attribute) and node.func.attr in
            ('NativeQPC', 'load_psutil', 'observe_process_with_receipt', 'Popen', 'scan', 'hash_encoder') for node in calls))
        measure = definition(parsed, 'measure')
        protected = [node for node in measure.body if isinstance(node, ast.Try) and node.finalbody]
        self.assertEqual(len(protected), 1)
        final_calls = [node for statement in protected[0].finalbody for node in ast.walk(statement) if isinstance(node, ast.Call)]
        close_at = [index for index, node in enumerate(final_calls) if isinstance(node.func, ast.Attribute)
                    and node.func.attr == 'close']
        budget_at = [index for index, node in enumerate(final_calls) if isinstance(node.func, ast.Attribute)
            and node.func.attr == 'check' and node.args and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == 'including_pool_cleanup']
        self.assertEqual(len(close_at), 1); self.assertEqual(len(budget_at), 1)
        self.assertLess(close_at[0], budget_at[0])

if __name__ == '__main__':
    unittest.main(verbosity=2)
