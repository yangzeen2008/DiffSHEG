"""Only new admission/runtime phase distinction; fake metrics and no model IO."""
from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile
import types
import unittest

from assets import c010_antithetic_post_restore_phase_v2 as V
from assets import c010_antithetic_observer_v1 as O


def metrics(**changes):
    value=dict(host_RSS_bytes=3 << 30,cuda_allocated_bytes=2 << 30,cuda_reserved_bytes=3 << 30,
        output_bytes=0,GPU_free_bytes=8 << 30,host_available_bytes=14 << 30,disk_free_bytes=40 << 30)
    value.update(changes)
    return value


class Role:
    grant=dict(nonce='a'*64,provenance_sha256='b'*64)
    def __call__(self):return dict(role_scope='ZERO_UPDATE_OBSERVATION_ONLY')


class StopBeforeGraph:
    authenticate_parent=types.SimpleNamespace(receipt={'synthetic':True})
    opened=False
    @contextmanager
    def open(self,ledger):
        self.opened=True
        raise LookupError('synthetic adapter reached; no graph')
        yield
    def verify_closed(self):pass


class PhaseTests(unittest.TestCase):
    def test_original_failure_reproduced_and_candidate_reaches_adapter_within_caps(self):
        with tempfile.TemporaryDirectory() as tmp:
            original=V.W.compile_owned_body(Role())
            old_budget=O.Budget(sample=metrics,stop_requested=lambda:False)
            old_budget.active_started=old_budget.started
            old=StopBeforeGraph()
            with self.assertRaisesRegex(O.ObservationStop,'GPU_free_bytes'):
                original(old,Path(tmp)/'old',old_budget,O.disabled_contract())
            self.assertFalse(old.opened)
            self.assertFalse((Path(tmp)/'old').exists())
            new_budget=O.Budget(sample=metrics,stop_requested=lambda:False)
            new_budget.active_started=new_budget.started
            new=StopBeforeGraph()
            with self.assertRaisesRegex(LookupError,'synthetic adapter reached'):
                V.compile_candidate(Role())(new,Path(tmp)/'candidate',new_budget,O.disabled_contract())
            self.assertTrue(new.opened)

    def test_pre_restore_admission_floors_are_unchanged(self):
        budget=O.Budget(sample=metrics,stop_requested=lambda:False)
        with self.assertRaisesRegex(O.ObservationStop,'GPU_free_bytes'):budget.begin_active()

    def test_after_restore_resource_caps_and_stop_still_reject(self):
        fn=V.compile_candidate(Role())
        for field,cap in [('host_RSS_bytes',12 << 30),('cuda_allocated_bytes',8 << 30),
                          ('cuda_reserved_bytes',9 << 30),('output_bytes',8 << 30)]:
            with tempfile.TemporaryDirectory() as tmp,self.subTest(field=field):
                b=O.Budget(sample=lambda:metrics(**{field:cap+1}),stop_requested=lambda:False)
                b.active_started=b.started
                a=StopBeforeGraph()
                with self.assertRaises(O.ObservationStop):fn(a,Path(tmp)/'candidate',b,O.disabled_contract())
                self.assertFalse(a.opened)
        with tempfile.TemporaryDirectory() as tmp:
            b=O.Budget(sample=metrics,stop_requested=lambda:True);b.active_started=b.started
            with self.assertRaisesRegex(O.ObservationStop,'stop requested'):
                fn(StopBeforeGraph(),Path(tmp)/'candidate',b,O.disabled_contract())

    def test_candidate_has_no_execution_or_retry_entry_and_imports_no_torch(self):
        self.assertTrue(callable(V.compiled_candidate_child_body()))
        with self.assertRaisesRegex(RuntimeError,'NO_ACTIVATION_OR_RETRY'):V.child_main()
        self.assertNotIn('torch',sys.modules)


if __name__=='__main__':unittest.main()
