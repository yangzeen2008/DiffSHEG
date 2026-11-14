"""Only the new synthetic integration suite; no research execution dispatch."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['CUDA_VISIBLE_DEVICES'] = ''


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Result(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed_ids = []
    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed_ids.append(test.id())


def main():
    out = Path(sys.argv[1]).resolve()
    if out.parent != (ROOT/'logs').resolve() or not out.name.startswith('c010_antithetic_observer_CPU_'):
        raise ValueError('Dedicated new observer fixture output required')
    out.mkdir(exist_ok=False)
    sources = [Path(__file__).resolve(), ROOT/'assets/c010_antithetic_observer_v1.py',
        ROOT/'assets/c010_antithetic_nine_term_adapter_v1.py',
        ROOT/'tests/regression/test_c010_antithetic_observer_v1.py',
        ROOT/'assets/c010_antithetic_components_v1.py',
        ROOT/'logs/c010_C7_real_20261107_single_v1/bound_sources/models/flow_matching.py',
        ROOT/'logs/c010_C7_real_20261107_single_v1/bound_sources/trainers/ddpm_beat_trainer.py',
        ROOT/'assets/c010_c7_readonly_training_state_v1.py']
    before = {str(p.relative_to(ROOT)):sha(p) for p in sources}
    for p in sources[:4]: compile(p.read_text(encoding='utf-8'), str(p), 'exec')
    started = time.monotonic()
    spec = importlib.util.spec_from_file_location('c010_observer_new_integration_fixtures', sources[3])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old_threads = module.torch.get_num_threads()
    module.torch.set_num_threads(1)
    try:
        suite = unittest.defaultTestLoader.loadTestsFromModule(module)
        with (out/'unittest.txt').open('x', encoding='utf-8') as stream:
            result = unittest.TextTestRunner(stream=stream, verbosity=2, resultclass=Result).run(suite)
        # Compile the new adapter's two unmodified archived methods, no body call.
        text = sources[6].read_text(encoding='utf-8')
        methods = module.A._original_methods(text, hashlib.sha256(text.encode()).hexdigest(), {})
        original_method_compile = sorted(methods) == ['backward_G', 'forward']
    finally:
        module.torch.set_num_threads(old_threads)
    after = {str(p.relative_to(ROOT)):sha(p) for p in sources}
    contract = module.O.disabled_contract()
    with (out/'disabled_contract_v1.json').open('x', encoding='utf-8') as f:
        json.dump(dict(contract=contract, contract_sha256=module.O.digest(contract),
                       source_sha256=before, activation=None, permit=None, claim=None), f, indent=2)
        f.write('\n')
    receipt = dict(schema='c010_antithetic_observer_fixture_v1',
        status='PASS' if result.wasSuccessful() and before == after and original_method_compile else 'STOP',
        tests_run=result.testsRun, passed=result.passed_ids,
        failures=[dict(test=t.id(), traceback=tb) for t,tb in result.failures],
        errors=[dict(test=t.id(), traceback=tb) for t,tb in result.errors],
        skipped=[dict(test=t.id(), reason=reason) for t,reason in result.skipped],
        source_sha256_before=before, source_sha256_after=after, sources_unchanged=before == after,
        original_method_compile_only=original_method_compile,
        seconds=time.monotonic()-started, torch_version=module.torch.__version__,
        CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'], cuda_initialized=module.torch.cuda.is_initialized(),
        synthetic_only=True, synthetic_CPU_autograd_exercised=True,
        synthetic_parent_authenticator=True, synthetic_buffer_guard=True,
        synthetic_telemetry=True, independent_owner_supervision_tested=False,
        actual_research_model_calls=0, actual_research_VJPs=0, real_parent_Adam_observations=0,
        optimizer_instances=0, optimizer_updates=0, generated_clips=0, quality_scores=0,
        old_suites_rerun=False, real_owner_started=False, permits_created=0, claims_created=0,
        real_dispatch_enabled=False, admission=False)
    if receipt['cuda_initialized']: receipt['status'] = 'STOP'
    with (out/'fixture_result_v1.json').open('x', encoding='utf-8') as f:
        json.dump(receipt, f, indent=2, ensure_ascii=False); f.write('\n')
    print(json.dumps(dict(status=receipt['status'], tests=result.testsRun,
        failures=len(result.failures), errors=len(result.errors), report=str(out/'fixture_result_v1.json'),
        cuda_initialized=receipt['cuda_initialized']), ensure_ascii=False))
    return 0 if receipt['status'] == 'PASS' else 1


if __name__ == '__main__': raise SystemExit(main())
