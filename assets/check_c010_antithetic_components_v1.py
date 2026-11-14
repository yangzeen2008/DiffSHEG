"""Run only the new synthetic component fixtures, without a real-model entry."""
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


class RecordedResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed_ids = []
    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed_ids.append(test.id())


def main():
    out = Path(sys.argv[1]).resolve()
    if out.parent != (ROOT/'logs').resolve() or not out.name.startswith('c010_antithetic_components_CPU_'):
        raise ValueError('New dedicated CPU fixture output under logs required')
    out.mkdir(exist_ok=False)
    sources = [Path(__file__).resolve(), ROOT/'assets/c010_antithetic_components_v1.py',
        ROOT/'tests/regression/test_c010_antithetic_components_v1.py',
        ROOT/'logs/c010_C7_real_20261107_single_v1/bound_sources/models/flow_matching.py']
    before = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    for path in sources[:3]:
        compile(path.read_text(encoding='utf-8'), str(path), 'exec')
    started = time.monotonic()
    spec = importlib.util.spec_from_file_location('c010_synthetic_fixtures', sources[2])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    suite = unittest.defaultTestLoader.loadTestsFromModule(module)
    with (out/'unittest.txt').open('x', encoding='utf-8') as stream:
        result = unittest.TextTestRunner(stream=stream, verbosity=2, resultclass=RecordedResult).run(suite)
    after = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    receipt = dict(schema='c010_antithetic_components_fixture_v1',
        status='PASS' if result.wasSuccessful() and before == after else 'STOP',
        scope='new synthetic CPU components only; archived method compiled without importing its module',
        tests_run=result.testsRun, passed=result.passed_ids,
        failures=[dict(test=t.id(), traceback=tb) for t, tb in result.failures],
        errors=[dict(test=t.id(), traceback=tb) for t, tb in result.errors],
        skipped=[dict(test=t.id(), reason=reason) for t, reason in result.skipped],
        source_sha256_before=before, source_sha256_after=after, sources_unchanged=before == after,
        cpu_fixture_seconds=time.monotonic()-started,
        torch_version=module.torch.__version__, numpy_version=module.np.__version__,
        CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],
        cuda_initialized=module.torch.cuda.is_initialized(),
        synthetic_callback_evaluations=3, synthetic_gradient_coordinates=15,
        actual_research_model_calls=0, actual_VJPs=0, actual_Adam_formula_observations=0,
        optimizer_instances=0, optimizer_updates=0, generated_clips=0, quality_scores=0,
        real_executor_implemented=False, owner_started=False, permits_created=0, claims_created=0,
        old_regression_suites_rerun=False, admission=False)
    if receipt['cuda_initialized']:
        receipt['status'] = 'STOP'
    target = out/'fixture_result_v1.json'
    target.write_text(json.dumps(receipt, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps(dict(status=receipt['status'], tests=result.testsRun,
        failures=len(result.failures), errors=len(result.errors), report=str(target),
        cuda_initialized=receipt['cuda_initialized']), ensure_ascii=False))
    return 0 if receipt['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
