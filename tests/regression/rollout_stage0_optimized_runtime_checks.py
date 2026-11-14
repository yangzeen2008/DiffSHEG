"""CPU contracts for cached diagnostics and fail-closed stage observations."""
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from utils.rollout_stage0_runtime import GradientBank, ResourceStop, nested_tensor_hash
from utils.rollout_stage0_optimized_runtime import CachedGradientBank, PhaseJournal, read_phase_journal


class CachedBankChecks(unittest.TestCase):
    def setUp(self):
        self.named = [(name, torch.nn.Parameter(torch.arange(6.).reshape(2, 3) / 7 + index))
                      for index, name in enumerate(('encoder_aud.weight', 'encoder_exp.weight',
                                                     'encoder_ges.weight', 'other.weight'))]

    def test_all_45_reports_exact_with_disconnected_and_connected_zero_gradients(self):
        original = GradientBank(self.named, 100000)
        cached = CachedGradientBank(self.named, 100000)
        a, b, c, d = [parameter for _, parameter in self.named]
        losses = [a.square().sum() + c.sum()*0, -a.sum() + b.square().sum(),
                  c.sum()*0, torch.tensor(3.), (a*b).sum(), (c-d).square().sum(),
                  -d.square().sum(), (a+b+c+d).sum(), a.sum(), -a.sum()]
        before = [parameter.detach().clone() for _, parameter in self.named]
        for index, loss in enumerate(losses):
            original.add(str(index), loss)
            cached.add(str(index), loss)
        visits = []
        self.assertEqual(original.report(), cached.report(before_pair=lambda: visits.append(1)))
        self.assertEqual(len(visits), 45)
        self.assertEqual(len(cached.report()['pairwise']), 45)
        self.assertIsNone(cached.gradients['0'][1])
        self.assertTrue(torch.equal(cached.gradients['0'][2], torch.zeros_like(c)))
        self.assertEqual(cached.summaries['0']['groups']['gesture']['connected_tensors'], 1)
        self.assertEqual(cached.summaries['0']['groups']['gesture']['nonzero_tensors'], 0)
        self.assertTrue(all(parameter.grad is None for _, parameter in self.named))
        self.assertTrue(all(torch.equal(parameter, prior) for (_, parameter), prior in zip(self.named, before)))

    def test_each_parameter_energy_is_reduced_once_and_not_again_in_report(self):
        bank = CachedGradientBank(self.named, 100000)
        original_square = torch.Tensor.square
        counts = []
        def counted(value, *args, **kwargs):
            counts.append(value.numel())
            return original_square(value, *args, **kwargs)
        # Losses are built before instrumentation; count only diagnostic reductions.
        losses = [(sum(parameter.sum() for _, parameter in self.named) * scale)
                  for scale in (1., -2., 0.)]
        with patch.object(torch.Tensor, 'square', counted):
            for index, loss in enumerate(losses):
                bank.add(str(index), loss)
            self.assertEqual(len(counts), 12)
            bank.report(); bank.report()
            self.assertEqual(len(counts), 12)

    def test_storage_admission_and_failures_match_v1_before_autograd(self):
        loss = self.named[0][1].sum()
        for cls in (GradientBank, CachedGradientBank):
            with self.subTest(cls=cls.__name__):
                bank = cls(self.named, 95)  # Conservative full-parameter requirement is 96.
                with patch('torch.autograd.grad', side_effect=AssertionError('Must reject before allocation')):
                    with self.assertRaises(ResourceStop):
                        bank.add('too_large', loss)
                self.assertEqual(bank.bytes, 0)
                bank = cls(self.named, 96)
                bank.add('first', loss)
                self.assertEqual(bank.bytes, 24)  # Only one parameter is connected.
                with self.assertRaises(ResourceStop):
                    bank.add('second', loss)  # 24 + conservative 96 exceeds 96.
                with self.assertRaises(ValueError):
                    bank.add('first', loss)
                with self.assertRaises(FloatingPointError):
                    bank.add('bad', torch.tensor(float('nan')))

    def test_nonfinite_gradient_is_rejected_and_guard_errors_propagate(self):
        zero = torch.nn.Parameter(torch.zeros(1))
        for cls in (GradientBank, CachedGradientBank):
            with self.assertRaises(FloatingPointError):
                cls([('encoder_aud.weight', zero)], 100).add('bad', zero.sqrt().sum())
        bank = CachedGradientBank(self.named, 1000)
        bank.add('a', self.named[0][1].sum()); bank.add('b', self.named[1][1].sum())
        with self.assertRaisesRegex(RuntimeError, 'stop budget'):
            bank.report(before_pair=lambda: (_ for _ in ()).throw(RuntimeError('stop budget')))


class PhaseJournalChecks(unittest.TestCase):
    protocol = 'a' * 64

    @staticmethod
    def rng_hash():
        return nested_tensor_hash((random.getstate(), np.random.get_state(), torch.random.get_rng_state()))

    def test_flushed_bound_records_restore_no_rng_and_can_be_verified_while_open(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'events.jsonl'
            before = self.rng_hash()
            with PhaseJournal(path, protocol_sha256=self.protocol,
                              clock=iter((10., 10.5, 11.)).__next__) as journal:
                first = journal.record('source/seed/cold_start', 'normal_done', field_calls=800,
                                       details={'parity': 0., 'label': '阶段'})
                self.assertEqual(read_phase_journal(path, protocol_sha256=self.protocol), [first])
                second = journal.record('source/seed/self_history', 'graph_done', field_calls=1800)
                head = journal.head_sha256
            rows = read_phase_journal(path, protocol_sha256=self.protocol, expected_head_sha256=head)
            self.assertEqual(rows, [first, second])
            self.assertEqual([row['seq'] for row in rows], [1, 2])
            self.assertEqual([row['elapsed_seconds'] for row in rows], [.5, 1.])
            self.assertEqual(before, self.rng_hash())
            with self.assertRaises(RuntimeError):
                journal.record('c', 'closed', field_calls=1800)
            with self.assertRaises(FileExistsError):
                PhaseJournal(path, protocol_sha256=self.protocol)

    def test_protocol_alteration_reordering_and_duplicate_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'events.jsonl'
            with PhaseJournal(path, protocol_sha256=self.protocol) as journal:
                journal.record('case', 'first', field_calls=1)
                journal.record('case', 'second', field_calls=2)
            text = path.read_text(encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'protocol identity'):
                read_phase_journal(path, protocol_sha256='b'*64)
            for invalid in (text.replace('first', 'other'), '\n'.join(reversed(text.splitlines()))+'\n',
                            text.replace('"schema_version":1', '"schema_version":1,"schema_version":1', 1)):
                path.write_text(invalid, encoding='utf-8')
                with self.assertRaises(ValueError):
                    read_phase_journal(path, protocol_sha256=self.protocol)

    def test_partial_line_and_whole_record_truncation_need_no_silent_repair(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'events.jsonl'
            with PhaseJournal(path, protocol_sha256=self.protocol) as journal:
                journal.record('case', 'first', field_calls=1)
                journal.record('case', 'second', field_calls=2)
                head = journal.head_sha256
            text = path.read_text(encoding='utf-8')
            path.write_text(text[:-5], encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Truncated'):
                read_phase_journal(path, protocol_sha256=self.protocol)
            path.write_text(text.splitlines()[0]+'\n', encoding='utf-8')
            # A valid prefix can be read as partial evidence, never called complete.
            self.assertEqual(len(read_phase_journal(path, protocol_sha256=self.protocol)), 1)
            with self.assertRaisesRegex(ValueError, 'receipt head'):
                read_phase_journal(path, protocol_sha256=self.protocol, expected_head_sha256=head)

    def test_write_flush_and_short_write_fail_closed(self):
        for operation, result in (('write', OSError('disk full')), ('flush', OSError('flush failed')), ('write', 0)):
            with self.subTest(operation=operation, result=str(result)), tempfile.TemporaryDirectory() as directory:
                journal = PhaseJournal(Path(directory)/'events.jsonl', protocol_sha256=self.protocol)
                arguments = {'side_effect': result} if isinstance(result, Exception) else {'return_value': result}
                with patch.object(journal._stream, operation, **arguments):
                    with self.assertRaises(OSError):
                        journal.record('case', 'done', field_calls=1)
                self.assertEqual(journal.head_sha256, '0'*64)
                with self.assertRaises(RuntimeError):
                    journal.record('case', 'continue', field_calls=2)
                journal.close()

    def test_invalid_observations_do_not_write_or_advance_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'events.jsonl'
            with PhaseJournal(path, protocol_sha256=self.protocol) as journal:
                for fields in ({'case_id': '', 'stage': 'x', 'field_calls': 0},
                               {'case_id': 'c', 'stage': 'x', 'field_calls': True},
                               {'case_id': 'c', 'stage': 'x', 'field_calls': -1},
                               {'case_id': 'c', 'stage': 'x', 'field_calls': 0, 'details': {'bad': float('nan')}}):
                    with self.assertRaises(ValueError):
                        journal.record(**fields)
                self.assertEqual(path.read_bytes(), b'')
                self.assertEqual(journal.record('c', 'ok', field_calls=5)['seq'], 1)
                with self.assertRaises(ValueError):
                    journal.record('c', 'backward', field_calls=4)
            with self.assertRaises(ValueError):
                PhaseJournal(Path(directory)/'bad.jsonl', protocol_sha256='not-a-hash')


if __name__ == '__main__':
    unittest.main()
