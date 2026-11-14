"""One filesystem CPU control; temporary metadata is never execution authority."""
import copy
import hashlib
import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from assets import development_sampling_identity_pass_v1 as implementation


class IdentityPassChecks(unittest.TestCase):
    def test_complete_pass_deduplicates_only_current_directory_ancestry_and_rejects_drift(self):
        with tempfile.TemporaryDirectory(prefix='identity_pass_cpu_') as temporary:
            root = Path(temporary)
            source_names = sorted(['src/group%d/file%03d.py' % (i % 3, i) for i in range(92)]
                + ['utils/__init__.py'])
            runtime_names = sorted(list(implementation.RUNTIME_RELATIVE_FILES)
                + [str(root/'base/bin/python.exe'), str(root/'base/bin/python39.dll')])
            for name in source_names+runtime_names:
                path = Path(name) if Path(name).is_absolute() else root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'' if name == 'utils/__init__.py' else b'bound_cpu_metadata\n')

            def snapshot():
                sources, runtime = [], []
                for kind,names in (('source',source_names), ('runtime',runtime_names)):
                    for name in names:
                        path = Path(name) if Path(name).is_absolute() else root/name
                        info = path.lstat()
                        binding = dict(path=name, bytes=info.st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                        identity = dict(device=info.st_dev,inode=info.st_ino,size=info.st_size,mtime_ns=info.st_mtime_ns)
                        if kind == 'source':
                            identity['ctime_ns'] = info.st_ctime_ns
                            sources.append(dict(binding=binding,identity=identity))
                        else:
                            runtime.append(dict(binding=binding,path=name,**identity))
                return sources,runtime

            sources,runtime = snapshot()
            original = copy.deepcopy((sources,runtime))
            files = {root/name for name in source_names} | {
                Path(name) if Path(name).is_absolute() else root/name for name in runtime_names}
            directories = {parent for path in files for parent in path.parents}
            saved_lstat = Path.lstat
            calls = []

            def counted(path, *args, **kwargs):
                calls.append(path)
                return saved_lstat(path,*args,**kwargs)

            with mock.patch.object(Path,'lstat',new=counted), mock.patch.object(Path,'open',side_effect=AssertionError('content read')):
                first = implementation.identity_pass(sources,runtime,root=root)
                first_calls = list(calls)
                calls.clear()
                second = implementation.identity_pass(sources,runtime,root=root)
                second_calls = list(calls)
            self.assertEqual(first,second)
            self.assertEqual(first['source_files'],93)
            self.assertEqual(first['runtime_files'],8)
            self.assertEqual(first['file_lstat_calls'],202)
            self.assertEqual(first['directory_lstat_calls'],len(directories))
            self.assertEqual(first['total_lstat_calls'],202+len(directories))
            for observed in (first_calls,second_calls):
                self.assertEqual(set(observed),files|directories)
                self.assertTrue(all(observed.count(path) == 1 for path in directories))
                self.assertTrue(all(observed.count(path) == 2 for path in files))
            self.assertEqual((sources,runtime),original)
            self.assertFalse(first['actual_authority'])
            self.assertFalse(first['raw_sha256_verified'])
            self.assertFalse(first['execution_ready'])

            # A new invocation must notice metadata changes after the first pass.
            source_path = root/source_names[0]
            source_path.write_bytes(source_path.read_bytes()+b'drift')
            with self.assertRaises(implementation.IdentityPassError):
                implementation.identity_pass(sources,runtime,root=root)
            sources,runtime = snapshot()
            runtime_path = root/'.venv/pyvenv.cfg'
            before = runtime_path.lstat()
            os.utime(runtime_path,ns=(before.st_atime_ns,before.st_mtime_ns+1_000_000_000))
            with self.assertRaises(implementation.IdentityPassError):
                implementation.identity_pass(sources,runtime,root=root)
            sources,runtime = snapshot()

            # Simulated lstat flags test the boundary without requiring symlink privilege.
            metadata_fields = ('st_mode','st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns')
            directory = root/'src'
            for target,changes in ((directory,dict(st_file_attributes=0x400)),
                                   (source_path,dict(st_mode=stat.S_IFLNK|stat.S_IRWXU))):
                def altered(path, *args, **kwargs):
                    info = saved_lstat(path,*args,**kwargs)
                    if path != target:
                        return info
                    values = {key:getattr(info,key) for key in metadata_fields}
                    values['st_file_attributes'] = getattr(info,'st_file_attributes',0)
                    values.update(changes)
                    return SimpleNamespace(**values)
                with mock.patch.object(Path,'lstat',new=altered), self.assertRaises(implementation.IdentityPassError):
                    implementation.identity_pass(sources,runtime,root=root)

            # The final file identity is independently read, including source ctime.
            count = [0]
            def final_drift(path, *args, **kwargs):
                info = saved_lstat(path,*args,**kwargs)
                if path == source_path:
                    count[0] += 1
                    if count[0] == 2:
                        values = {key:getattr(info,key) for key in metadata_fields}
                        values['st_ctime_ns'] += 1
                        return SimpleNamespace(**values)
                return info
            with mock.patch.object(Path,'lstat',new=final_drift), self.assertRaises(implementation.IdentityPassError):
                implementation.identity_pass(sources,runtime,root=root)
            self.assertEqual(count[0],2)

            # Even a malformed final row fails before any filesystem inspection.
            variants = []
            bad = copy.deepcopy(sources);bad[-1]['identity']['ctime_ns'] = True
            variants.append((bad,runtime))
            bad = copy.deepcopy(sources);bad[0]['binding']['path'] = '../escape.py'
            variants.append((bad,runtime))
            bad = copy.deepcopy(sources);bad[0]['binding']['bytes'] = (1 << 20)+1
            variants.append((bad,runtime))
            bad = copy.deepcopy(runtime);bad[-1]['binding']['sha256'] = 'z'*64
            variants.append((sources,bad))
            bad = copy.deepcopy(runtime);bad[-1]['device'] = True
            variants.append((sources,bad))
            bad = copy.deepcopy(runtime);bad[-1]['extra'] = 'unknown'
            variants.append((sources,bad))
            variants.append((sources,runtime[:-1]))
            with mock.patch.object(Path,'lstat',side_effect=AssertionError('schema must precede IO')) as no_io:
                for source_rows,runtime_rows in variants:
                    with self.assertRaises(implementation.IdentityPassError):
                        implementation.identity_pass(source_rows,runtime_rows,root=root)
                with self.assertRaises(implementation.IdentityPassError):
                    implementation.identity_pass(sources,runtime,root=object())
                self.assertFalse(implementation.describe()['actual_authority'])
                no_io.assert_not_called()
