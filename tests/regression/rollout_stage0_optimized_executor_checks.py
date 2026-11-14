"""Complete synthetic CPU differential check; never load study weights or CUDA.

Optional --evidence-out writes an exclusive evidence directory. It records
synthetic equivalence only, not real E154 case completion or GPU speedup.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from assets import evaluate_v5_rollout_stage0_optimized as candidate
from assets.run_v5_rollout_stage0 import evaluate_case
from models.flow_matching import FlowMatching
from tests.regression.rollout_stage0_executor_checks import SyntheticField, fixture, case
from utils.rollout_stage0_runtime import GradientBank, ResourceGuard, nested_tensor_hash, execution_state_hash
from utils.rollout_stage0_optimized_runtime import CachedGradientBank, PhaseJournal, read_phase_journal

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_DIGEST = hashlib.sha256(b'E155 synthetic differential fixture v1; not a remote execution protocol').hexdigest()
EVIDENCE_DIRECTORY = None
EVIDENCE_CASES = []


def complete_adam(model):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    # Synthetic optimizer initialization only; never call optimizer.step().
    for parameter in model.parameters():
        optimizer.state[parameter] = dict(step=torch.tensor(0.), exp_avg=torch.zeros_like(parameter),
                                          exp_avg_sq=torch.zeros_like(parameter))
    return optimizer


def capture_bank(base, destination):
    class RecordingBank(base):
        def report(self, before_pair=None):
            result = super().report(before_pair)
            destination.update({name: [None if value is None else value.clone() for value in values]
                                for name, values in self.gradients.items()})
            return result
    return RecordingBank


def array_report(unit, generated, entry):
    return dict(case=unit, state_unchanged=True, optimizer_updates=0, training_authorized=False,
                protocol_sha256=PROTOCOL_DIGEST, phase_journal_head_sha256='a'*64,
                array_value_sha256={'committed': nested_tensor_hash(generated), 'entry_history': nested_tensor_hash(entry)})


def evidence_status(successful, rows):
    if not successful:
        return 'FAIL'
    expected = {f'synthetic{source}/{seed}/{mode}' for source in range(2) for seed in (144123, 244123)
                for mode in ('cold_start', 'self_history')}
    covered = len(rows) == 8 and {row.get('case_id') for row in rows} == expected
    counts = all((row.get('original_field_calls'), row.get('optimized_field_calls')) ==
                 ((9800, 8600) if row.get('case_id', '').endswith('/cold_start') else (10200, 9000))
                 for row in rows)
    return 'CPU_SYNTHETIC_EQUIVALENCE_PASS' if covered and counts else 'PARTIAL_SYNTHETIC_COVERAGE'


class OptimizedExecutorChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_eight_synthetic_cases_all_outputs_ten_gradients_and_45_pairs_exact(self):
        EVIDENCE_CASES.clear()
        with tempfile.TemporaryDirectory() as temporary:
            output = EVIDENCE_DIRECTORY or Path(temporary)
            cached_cold = {}
            for source in range(2):
                for seed in (144123, 244123):
                    for mode in ('cold_start', 'self_history'):
                        with self.subTest(source=source, seed=seed, mode=mode):
                            unit = case(mode)
                            unit.update(source_index=source, seed=seed, case_id=f'synthetic{source}/{seed}/{mode}')
                            opt, bank, budget = fixture()
                            model = SyntheticField(opt).eval()
                            optimizer = complete_adam(model)
                            sampler = FlowMatching(opt)
                            state = (nested_tensor_hash(model.state_dict()), nested_tensor_hash(optimizer.state_dict()),
                                     execution_state_hash(model, opt.device))
                            raw_old, raw_new = {}, {}
                            old_guard = ResourceGuard(budget, opt.device)
                            with patch('utils.rollout_stage0_runtime.GradientBank', capture_bank(GradientBank, raw_old)):
                                old, baseline = evaluate_case(model, sampler, opt, bank, unit, budget, old_guard, epoch=10)
                            journal_path = output / (unit['case_id']+'.phases.jsonl')
                            journal_path.parent.mkdir(parents=True, exist_ok=True)
                            new_guard = ResourceGuard(budget, opt.device)
                            with PhaseJournal(journal_path, protocol_sha256=PROTOCOL_DIGEST) as journal, \
                                 patch.object(candidate, 'CachedGradientBank', capture_bank(CachedGradientBank, raw_new)):
                                new, generated, entry = candidate.evaluate_verified_case(
                                    model, optimizer, sampler, opt, bank, unit, budget, new_guard,
                                    epoch=10, journal=journal, expected_adam_step=0)
                            np.testing.assert_array_equal(generated, baseline)
                            for key in ('case', 'parity_max_abs_by_window', 'later_to_earlier_history_gradient_l1',
                                        'cfm_loss_log', 'gradients', 'objective_definition', 'supports', 'metrics',
                                        'quality_admission', 'optimizer_updates'):
                                self.assertEqual(new[key], old[key], key)
                            self.assertEqual(len(raw_new), 10)
                            self.assertEqual(len(new['gradients']['pairwise']), 45)
                            self.assertEqual(list(raw_old), list(raw_new))
                            compared = 0
                            for name in raw_old:
                                for a, b in zip(raw_old[name], raw_new[name]):
                                    if a is None:
                                        self.assertIsNone(b)
                                    else:
                                        self.assertTrue(torch.equal(a, b), name)
                                        compared += a.numel()
                            for a, b in zip(old['local_gradient_ownership'], new['local_gradient_ownership']):
                                self.assertEqual(a, {key: b[key] for key in a})
                            self.assertEqual(state, (nested_tensor_hash(model.state_dict()), nested_tensor_hash(optimizer.state_dict()),
                                                    execution_state_hash(model, opt.device)))
                            self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
                            expected_old, expected_new = (9800, 8600) if mode == 'cold_start' else (10200, 9000)
                            self.assertEqual((old_guard.calls, new_guard.calls), (expected_old, expected_new))
                            self.assertEqual(new['sampler_counts']['model_forward_calls_total'], expected_new-(800 if mode == 'cold_start' else 1000))
                            if mode == 'cold_start':
                                self.assertIsNone(entry)
                                cached_cold[(source, seed)] = generated
                            else:
                                # The actual detached warmup is the same first source window used by the cold branch.
                                np.testing.assert_array_equal(entry, cached_cold[(source, seed)][:, 10:30])
                                np.testing.assert_array_equal(generated[:, :30], cached_cold[(source, seed)][:, 30:60])
                            records = read_phase_journal(journal_path, protocol_sha256=PROTOCOL_DIGEST,
                                                         expected_head_sha256=new['phase_journal_head_sha256'])
                            self.assertEqual(records[-1]['stage'], 'state_verified')
                            self.assertEqual(records[-1]['field_calls'], expected_new)
                            self.assertEqual(len([row for row in records if row['stage'].startswith('gradient.')]), 10)
                            ownership = next(row for row in records if row['stage'] == 'ownership_finished')
                            self.assertEqual(ownership['details']['additional_field_calls'], 0)
                            report_path = candidate.save_verified_case(output/'cases', unit, new, generated, entry,
                                                                        protocol_sha256=PROTOCOL_DIGEST)
                            saved = json.loads(report_path.read_text(encoding='utf-8'))
                            for relative, digest in saved['artifacts_sha256'].items():
                                self.assertEqual(hashlib.sha256((output/'cases'/relative).read_bytes()).hexdigest(), digest)
                            self.assertEqual(saved['saved_entry_history'], mode == 'self_history')
                            self.assertFalse(saved['full_eight_case_run_completed'])
                            original_window = unit['window_indices'][0]
                            unit['window_indices'][0] = 99
                            self.assertEqual(new['case']['window_indices'][0], original_window)
                            with self.assertRaises(ValueError):
                                candidate.save_verified_case(output/'invalid', unit, new, generated, entry,
                                                             protocol_sha256=PROTOCOL_DIGEST)
                            unit['window_indices'][0] = original_window
                            if EVIDENCE_DIRECTORY is not None:
                                old_path = output/'baseline'/(unit['case_id']+'.json')
                                old_path.parent.mkdir(parents=True, exist_ok=True)
                                old_path.write_text(json.dumps(old, indent=2, allow_nan=False)+'\n', encoding='utf-8')
                                np.save(old_path.with_suffix('.npy'), baseline, allow_pickle=False)
                            EVIDENCE_CASES.append(dict(case_id=unit['case_id'], output_max_abs=0.,
                                raw_parameter_gradient_max_abs=0., raw_gradient_elements=compared,
                                exact_component_reports=10, exact_pair_reports=45,
                                original_field_calls=old_guard.calls, optimized_field_calls=new_guard.calls,
                                model_adam_rng_unchanged=True, history_artifact_verified=entry is not None,
                                journal_records=len(records), journal_head_sha256=new['phase_journal_head_sha256']))
            self.assertEqual(len(EVIDENCE_CASES), 8)
            self.assertEqual(sum(row['original_field_calls'] for row in EVIDENCE_CASES), 80000)
            self.assertEqual(sum(row['optimized_field_calls'] for row in EVIDENCE_CASES), 70400)

    def test_optimizer_missing_fractional_step_and_wrong_groups_fail_before_execution(self):
        opt, bank, budget = fixture()
        for defect in ('missing', 'fractional_step', 'wrong_groups', 'existing_gradient'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as directory:
                model = SyntheticField(opt).eval()
                optimizer = complete_adam(model)
                first = next(model.parameters())
                if defect == 'missing':
                    del optimizer.state[first]
                elif defect == 'fractional_step':
                    optimizer.state[first]['step'].fill_(.5)
                elif defect == 'wrong_groups':
                    optimizer.param_groups[0]['params'].pop()
                else:
                    first.grad = torch.zeros_like(first)
                with PhaseJournal(Path(directory)/'log', protocol_sha256=PROTOCOL_DIGEST) as journal, \
                     patch.object(candidate, 'evaluate_case_optimized', side_effect=AssertionError('must not execute')):
                    with self.assertRaises(ValueError):
                        candidate.evaluate_verified_case(model, optimizer, FlowMatching(opt), opt, bank, case('cold_start'), budget,
                            ResourceGuard(budget, opt.device), epoch=10, journal=journal, expected_adam_step=0)
                self.assertEqual((Path(directory)/'log').read_text(), '')

    def test_mutated_state_never_gets_verified_record(self):
        opt, bank, budget = fixture()
        model = SyntheticField(opt).eval()
        optimizer = complete_adam(model)
        def changed(*args, **kwargs):
            with torch.no_grad():
                next(model.parameters()).add_(1)
            return {}, np.zeros((1, 60, 192), np.float32), None
        with tempfile.TemporaryDirectory() as directory, \
             PhaseJournal(Path(directory)/'log', protocol_sha256=PROTOCOL_DIGEST) as journal, \
             patch.object(candidate, 'evaluate_case_optimized', side_effect=changed):
            with self.assertRaisesRegex(RuntimeError, 'state identity'):
                candidate.evaluate_verified_case(model, optimizer, FlowMatching(opt), opt, bank, case('cold_start'), budget,
                    ResourceGuard(budget, opt.device), epoch=10, journal=journal, expected_adam_step=0)
            self.assertEqual(journal.head_sha256, '0'*64)

    def test_journal_write_failure_aborts_before_model_forward(self):
        opt, bank, budget = fixture()
        model = SyntheticField(opt).eval()
        with tempfile.TemporaryDirectory() as directory, \
             PhaseJournal(Path(directory)/'log', protocol_sha256=PROTOCOL_DIGEST) as journal, \
             patch.object(journal, 'record', side_effect=OSError('disk failure')), \
             patch.object(model, 'forward', side_effect=AssertionError('must not execute')):
            with self.assertRaisesRegex(OSError, 'disk failure'):
                candidate.evaluate_case_optimized(model, FlowMatching(opt), opt, bank, case('cold_start'), budget,
                                                   ResourceGuard(budget, opt.device), epoch=10, journal=journal)

    def test_save_rejects_wrong_arrays_protocol_history_and_existing_files(self):
        generated = np.zeros((1, 40, 192), np.float32)
        entry = np.ones((1, 20, 192), np.float32)
        unit = case('self_history')
        report = array_report(unit, generated, entry)
        with tempfile.TemporaryDirectory() as directory:
            for values, history, digest in ((generated+1, entry, PROTOCOL_DIGEST),
                                           (generated, entry+1, PROTOCOL_DIGEST),
                                           (generated, None, PROTOCOL_DIGEST), (generated, entry, 'b'*64)):
                with self.assertRaises(ValueError):
                    candidate.save_verified_case(directory, unit, report, values, history, protocol_sha256=digest)
            self.assertEqual(list(Path(directory).iterdir()), [])
            candidate.save_verified_case(directory, unit, report, generated, entry, protocol_sha256=PROTOCOL_DIGEST)
            with self.assertRaises(FileExistsError):
                candidate.save_verified_case(directory, unit, report, generated, entry, protocol_sha256=PROTOCOL_DIGEST)

    def test_save_rejects_escape_and_partial_array_write_has_no_final_report(self):
        generated = np.zeros((1, 60, 192), np.float32)
        with tempfile.TemporaryDirectory() as directory:
            for identifier in ('../escape', '/absolute', 'C:/absolute', 'a\\b'):
                unit = dict(case('cold_start'), case_id=identifier)
                with self.assertRaises(ValueError):
                    candidate.save_verified_case(directory, unit, array_report(unit, generated, None), generated, None,
                                                 protocol_sha256=PROTOCOL_DIGEST)
            unit = case('cold_start')
            def partial(stream, array, **kwargs):
                stream.write(b'partial')
                raise OSError('array write failed')
            with patch.object(candidate.np, 'save', side_effect=partial):
                with self.assertRaisesRegex(OSError, 'array write failed'):
                    candidate.save_verified_case(directory, unit, array_report(unit, generated, None), generated, None,
                                                 protocol_sha256=PROTOCOL_DIGEST)
            self.assertFalse((Path(directory)/(unit['case_id']+'.json')).exists())
            self.assertTrue((Path(directory)/(unit['case_id']+'.npy')).exists())

    def test_filtered_or_duplicate_case_evidence_cannot_claim_full_coverage(self):
        rows = [dict(case_id=f'synthetic{source}/{seed}/{mode}', original_field_calls=old, optimized_field_calls=new)
                for source in range(2) for seed in (144123, 244123)
                for mode, old, new in (('cold_start', 9800, 8600), ('self_history', 10200, 9000))]
        self.assertEqual(evidence_status(True, rows), 'CPU_SYNTHETIC_EQUIVALENCE_PASS')
        for incomplete in ([], rows[:1], rows[:-1]+[rows[0]], [dict(row, optimized_field_calls=0) for row in rows]):
            self.assertEqual(evidence_status(True, incomplete), 'PARTIAL_SYNTHETIC_COVERAGE')
        self.assertEqual(evidence_status(False, rows), 'FAIL')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-out', type=Path)
    args, remaining = parser.parse_known_args()
    if args.evidence_out is not None:
        EVIDENCE_DIRECTORY = args.evidence_out.resolve()
        EVIDENCE_DIRECTORY.mkdir(parents=True, exist_ok=False)
    program = unittest.main(argv=[sys.argv[0]]+remaining, exit=False)
    if EVIDENCE_DIRECTORY is not None:
        evidence = dict(schema_version=1, status=evidence_status(program.result.wasSuccessful(), EVIDENCE_CASES),
            tests_run=program.result.testsRun, errors=len(program.result.errors), failures=len(program.result.failures),
            cases=EVIDENCE_CASES, synthetic_protocol_sha256=PROTOCOL_DIGEST,
            original_field_calls=sum(row['original_field_calls'] for row in EVIDENCE_CASES),
            optimized_field_calls=sum(row['optimized_field_calls'] for row in EVIDENCE_CASES),
            field_calls_exclude_one_batch4_cfm_forward_per_case=True,
            python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
            device='cpu', cpu_threads=1, real_research_weights_loaded=False, gpu_executed=False,
            real_e154_cases_newly_completed=0, optimizer_updates=0, remote_execution_admitted=False)
        (EVIDENCE_DIRECTORY/'cpu_equivalence.json').write_text(json.dumps(evidence, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    raise SystemExit(0 if program.result.wasSuccessful() else 1)
