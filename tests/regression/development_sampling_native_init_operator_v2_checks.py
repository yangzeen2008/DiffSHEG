"""Two actual Gate/outer raw-loader checks; no callback substitution."""
from pathlib import Path
import hashlib
import json
import sys
import types
import unittest

ROOT=Path(__file__).absolute().parents[2]
SOURCE="assets/probe_development_sampling_native_init_operator_v2.py"
CPU="logs/e239_stable_native_loader_cpu_20261013"
CASE_FACTS={}

class ActualNativeLoaderChecks(unittest.TestCase):
    def setUp(self):
        self.assertNotIn("assets",sys.modules)
        self.assertFalse(any(name.startswith("assets.") for name in sys.modules))
        raw=(ROOT/SOURCE).read_bytes()
        module=types.ModuleType("real_native_operator_CPU_definitions")
        module.__file__=str(ROOT/SOURCE)
        module.__package__="assets"
        module.__cached__=None
        exec(compile(raw,module.__file__,"exec",dont_inherit=True),vars(module))
        self.operator=module
        protocol=json.loads((ROOT/CPU/"protocol_v1.json").read_bytes())
        self.rows={row["binding"]["path"]:row for row in protocol["frozen_probe_sources"]}
        self.initial_argv=list(sys.argv)
        self.loaded=[]

    def tearDown(self):
        for name in reversed(self.loaded):
            sys.modules.pop(name,None)
        self.assertEqual(sys.argv,self.initial_argv)
        self.assertFalse((ROOT/"logs/e239_native_entry_candidate_20261013").exists())

    def gate(self):
        operator=self.operator
        self.loaded.append(operator.GATE_MODULE)
        module=operator.load_held_source(self.rows[operator.GATE_SOURCE],operator.GATE_MODULE,gate=True)
        self.assertIs(module,sys.modules[operator.GATE_MODULE])
        self.assertEqual(len(module._TOKENS),0)
        self.assertIs(module._RUNTIME_ISSUED,False)
        self.assertIs(module._ARCHIVE_ISSUED,False)
        self.assertIs(module._PUBLICATION_ATTEMPTED,False)
        return module

    def save(self,name,modules):
        CASE_FACTS[name]=dict(actual_source_modules_loaded=modules,real_raw_loader_called=True,
            mock_callbacks=0,issued_tokens=0,native_namespace_created=False,
            model_calls=0,gpu_queries=0,optimizer_updates=0,argv_unchanged=sys.argv==self.initial_argv,
            source_row_bindings=[self.rows[path]["binding"] for path in modules],
            independent_review=False)

    def test_01_actual_gate_raw_loader_and_private_identity(self):
        gate=self.gate()
        self.assertIs(gate.__held_source_namespace__,vars(gate))
        originals=gate.__held_source_ownership__["originals"]
        self.assertTrue(all(vars(gate)[name] is value for name,value in originals.items()))
        self.save(self._testMethodName,[self.operator.GATE_SOURCE])

    def test_02_actual_outer_raw_loader_and_gate_validator(self):
        gate=self.gate()
        operator=self.operator
        self.loaded.append(operator.OUTER_MODULE)
        outer=operator.load_held_source(self.rows[operator.OUTER_SOURCE],operator.OUTER_MODULE)
        raw=operator.read_bound(self.rows[operator.GATE_SOURCE]["binding"],
            self.rows[operator.GATE_SOURCE]["identity"])
        self.assertIs(outer._verify_activation_gate_namespace(gate,raw,self.rows[operator.GATE_SOURCE]),gate)
        self.assertIs(outer.__held_source_namespace__,vars(outer))
        self.assertEqual(len(gate._TOKENS),0)
        self.save(self._testMethodName,[operator.GATE_SOURCE,operator.OUTER_SOURCE])

if __name__=="__main__":
    unittest.main()

