"""Two fresh controls after the frozen E195 v1 harness ERROR.

The corrected reparse fixture supplies the st_mode used by Path.is_symlink.
The old 68 successful controls are not inherited or executed again. Source
equivalence below observes raw bytes only and grants no native/GPU authority.
"""
import ast
import hashlib
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]
from assets import development_sampling_native_reference_support_v2 as support


# Each mapping is fixed before the fresh controls are consumed. It may change
# only namespace and bound-source labels, never an executable statement.
COMMON_REPLACEMENTS = (
    (b'logs/e195_native_cpu_reference_20261011', b'logs/e195_native_cpu_reference_20261011_v2'),
    (b'development_sampling_native_reference_support_v1', b'development_sampling_native_reference_support_v2'),
    (b'development_sampling_native_reference_parent_v1', b'development_sampling_native_reference_parent_v2'),
    (b'development_sampling_native_reference_worker_v1', b'development_sampling_native_reference_worker_v2'),
    (b'probe_development_sampling_native_reference_v1', b'probe_development_sampling_native_reference_v2'),
)


class CorrectedParentChecks(unittest.TestCase):
    def test_corrected_reparse_fixture_refuses_linked_directory_before_traversal(self):
        with tempfile.TemporaryDirectory(prefix='e195_reparse_correction_') as directory:
            root = Path(directory)
            linked = root / 'linked'
            linked.mkdir()
            original_lstat = Path.lstat
            def lstat(path):
                info = original_lstat(path)
                if path == linked:
                    return types.SimpleNamespace(st_mode=info.st_mode,
                        st_file_attributes=getattr(info, 'st_file_attributes', 0) | 0x400)
                return info
            with mock.patch.object(Path, 'lstat', lstat):
                with self.assertRaisesRegex(support.ReferenceError, 'without reparse'):
                    support.export_bytes(root)

    def test_v2_production_copies_have_only_fixed_namespace_and_source_label_changes(self):
        def assignment(tree, name):
            matched = [node for node in tree.body if isinstance(node, ast.Assign)
                and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == name]
            self.assertEqual(len(matched), 1, 'One exact source manifest assignment: ' + name)
            return matched[0]
        def strip_assignment(raw, node):
            lines = raw.splitlines(keepends=True)
            return b''.join(lines[:node.lineno-1] + lines[node.end_lineno:])
        for name in ('support', 'parent', 'worker'):
            original_path = ROOT / ('assets/development_sampling_native_reference_' + name + '_v1.py')
            copied_path = ROOT / ('assets/development_sampling_native_reference_' + name + '_v2.py')
            original, copied = original_path.read_bytes(), copied_path.read_bytes()
            expected = original
            for before, after in COMMON_REPLACEMENTS:
                expected = expected.replace(before, after)
            if name != 'parent':
                self.assertEqual(copied, expected, 'Only exact fixed namespace/source labels: ' + name)
            else:
                expected_tree, copied_tree = ast.parse(expected), ast.parse(copied)
                old_assignment = assignment(expected_tree, 'EXPECTED_SOURCE_PATHS')
                new_assignment = assignment(copied_tree, 'EXPECTED_SOURCE_PATHS')
                self.assertEqual(strip_assignment(copied, new_assignment), strip_assignment(expected, old_assignment),
                    'Parent executable bytes outside its bound-source manifest are unchanged')
                expected_tree.body.remove(old_assignment)
                copied_tree.body.remove(new_assignment)
                self.assertEqual(ast.dump(copied_tree, include_attributes=False),
                                 ast.dump(expected_tree, include_attributes=False))
                expression = new_assignment.value
                self.assertIsInstance(expression, ast.Call)
                self.assertIsInstance(expression.func, ast.Name)
                self.assertEqual(expression.func.id, 'tuple')
                self.assertEqual(len(expression.args), 1)
                self.assertEqual(expression.keywords, [])
                sorted_expression = expression.args[0]
                self.assertIsInstance(sorted_expression, ast.Call)
                self.assertIsInstance(sorted_expression.func, ast.Name)
                self.assertEqual(sorted_expression.func.id, 'sorted')
                self.assertEqual(len(sorted_expression.args), 1)
                self.assertEqual(sorted_expression.keywords, [])
                declared = ast.literal_eval(sorted_expression.args[0])
                driver_tree = ast.parse((ROOT / 'assets/probe_development_sampling_native_reference_v2.py').read_bytes())
                driver_new = ast.literal_eval(assignment(driver_tree, 'NEW').value)
                driver_frozen = ast.literal_eval(assignment(driver_tree, 'FROZEN').value)
                self.assertEqual(len(declared), 29)
                self.assertEqual(len(set(declared)), 29)
                self.assertEqual(declared, sorted(driver_new + driver_frozen))
            self.assertNotEqual(hashlib.sha256(copied).hexdigest(), hashlib.sha256(original).hexdigest())


if __name__ == '__main__':
    unittest.main()
