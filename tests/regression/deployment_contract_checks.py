"""CPU-only positive/negative deployment identity and eligibility contracts."""
import ast
import copy
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

import numpy as np

from utils import deployment_contract as dc


class DeploymentContractTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stats = self.root / 'facial52'; self.stats.mkdir()
        np.save(self.stats / 'json_mean.npy', np.linspace(0., 1., 51))
        np.save(self.stats / 'json_std.npy', np.linspace(.0001, .5, 51))
        self.checkpoint = self.root / 'small-checkpoint.bin'
        self.checkpoint.write_bytes(b'not a deserializable checkpoint; hash only')
        self.checkpoint_sha = dc.hash_file(self.checkpoint)
        self.axis = 'a' * 64
        self.audio = {'recipe_id': 'legacy_windowed', 'snapshot_id': 'snapshot-fixture',
                      'model_sha256': '1'*64, 'processor_sha256': '2'*64, 'model_config_sha256': '3'*64,
                      'sample_rate': 16000, 'normalization_scope': 'window'}
        self.audit = self.root / 'speaker-audit.json'
        modules = {}
        for name, ids in zip(dc.PID_MODULES, ([1, 2, 4], [2, 4, 6])):
            sums = [0.] * 30
            for speaker in ids: sums[speaker-1] = 1.
            modules[name] = {'step': 15., 'nonzero_second_moment_speaker_ids': ids,
                             'second_moment_sum_by_column': sums}
        self.evidence = {'status': 'PASS', 'evidence': {'fixture': {
            'checkpoint_sha256': self.checkpoint_sha, 'modules': modules}}}
        self.audit.write_text(json.dumps(self.evidence))
        self.coverage = dc.speaker_coverage_from_optimizer_audit(self.audit,
            checkpoint_sha256=self.checkpoint_sha, model_key='fixture')
        self.contract = dc.make_deployment_contract(facial_stats=dc.facial_stats_identity(self.stats),
            speaker_coverage=self.coverage, axis_angle_stats_id=self.axis, audio_protocol=self.audio)

    def validate(self, **overrides):
        kwargs = dict(stats_directory=self.stats, current_axis_angle_stats_id=self.axis,
                      current_audio_protocol=self.audio, requested_speaker_ids=[2, 4], checkpoint_sha256=self.checkpoint_sha)
        kwargs.update(overrides)
        return dc.validate_deployment_contract(self.contract, **kwargs)

    def test_identity_uses_exact_std_without_floor_and_canonical_channel_order(self):
        value = self.contract['facial_stats']
        self.assertEqual(value['scaling']['std_floor'], None)
        self.assertEqual(np.load(self.stats / 'json_std.npy')[0], .0001)
        self.assertEqual(value['files']['json_std.npy']['sha256'], dc.hash_file(self.stats / 'json_std.npy'))
        tree = ast.parse((Path(__file__).resolve().parents[2] / 'trainers/ddpm_beat_trainer.py').read_text(encoding='utf-8-sig'))
        assignments = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and
                       any(isinstance(t, ast.Attribute) and t.attr == 'facial_list' for t in n.targets)]
        self.assertEqual(len(assignments), 1)
        expression = ast.Expression(assignments[0].value)
        actual = eval(compile(expression, '<trainer facial_list>', 'eval'),
                      {'__builtins__': {}, 'list': list, 'FACIAL_CHANNELS': dc.FACIAL_CHANNELS})
        self.assertEqual(tuple(actual), dc.FACIAL_CHANNELS)

    def test_positive_joint_coverage_and_legacy_roundtrip(self):
        self.assertEqual(self.coverage['allowed_speaker_ids'], [2, 4])
        payload = dc.write_legacy_deployment_sidecar(self.checkpoint, self.contract)
        self.assertEqual(dc.load_legacy_deployment_sidecar(self.checkpoint), payload)
        self.assertEqual(self.validate()['status'], 'PASS')

    def test_stats_tampering_fails_even_with_valid_shape(self):
        a = np.load(self.stats / 'json_mean.npy'); a[1] += .1
        np.save(self.stats / 'json_mean.npy', a)
        with self.assertRaisesRegex(ValueError, 'Facial statistics identity mismatch'): self.validate()

    def test_std_zero_negative_nan_and_wrong_shape_fail(self):
        for bad in (np.zeros(51), -np.ones(51), np.full(51, np.nan), np.ones(52)):
            np.save(self.stats / 'json_std.npy', bad)
            with self.assertRaises(ValueError): dc.facial_stats_identity(self.stats)

    def test_channel_reordering_and_scale_policy_fail(self):
        reordered = list(dc.FACIAL_CHANNELS); reordered[0], reordered[1] = reordered[1], reordered[0]
        with self.assertRaisesRegex(ValueError, 'channel order'): self.validate(channel_names=reordered)
        self.contract['facial_stats']['scaling']['std_floor'] = .01
        with self.assertRaisesRegex(ValueError, 'normalization policy'): self.validate()

    def test_requested_ids_cannot_add_coverage_or_use_zero_based(self):
        for requested in ([1], [6], [0], [31], [2, 2], [True], ['2'], []):
            with self.subTest(requested=requested), self.assertRaises(ValueError): self.validate(requested_speaker_ids=requested)
        self.contract['speaker_coverage']['allowed_speaker_ids'] = [1, 2, 4]
        with self.assertRaisesRegex(ValueError, 'intersection'): self.validate()

    def test_false_declared_optimizer_ids_and_wrong_checkpoint_evidence_fail(self):
        self.evidence['evidence']['fixture']['modules'][dc.PID_MODULES[0]]['nonzero_second_moment_speaker_ids'] = [2, 4]
        self.audit.write_text(json.dumps(self.evidence))
        with self.assertRaisesRegex(ValueError, 'disagree'):
            dc.speaker_coverage_from_optimizer_audit(self.audit, checkpoint_sha256=self.checkpoint_sha, model_key='fixture')
        with self.assertRaisesRegex(ValueError, 'SHA'):
            dc.speaker_coverage_from_optimizer_audit(self.audit, checkpoint_sha256='b'*64, model_key='fixture')

    def test_audio_required_and_all_recipe_fields_are_bound(self):
        for missing in ('recipe_id', 'snapshot_id', 'model_sha256', 'processor_sha256', 'model_config_sha256'):
            bad = dict(self.audio); del bad[missing]
            with self.assertRaises(ValueError): self.validate(current_audio_protocol=bad)
        with self.assertRaises(ValueError): self.validate(current_audio_protocol=None)
        changed = dict(self.audio); changed['normalization_scope'] = 'whole_clip'
        with self.assertRaisesRegex(ValueError, 'Audio recipe'): self.validate(current_audio_protocol=changed)
        with self.assertRaisesRegex(ValueError, 'Axis-angle'): self.validate(current_axis_angle_stats_id='b'*64)

    def test_bare_legacy_actionable_and_no_overwrite(self):
        with self.assertRaisesRegex(ValueError, 'python -m utils.deployment_contract bind'):
            dc.load_legacy_deployment_sidecar(self.checkpoint)
        dc.write_legacy_deployment_sidecar(self.checkpoint, self.contract)
        with self.assertRaises(FileExistsError): dc.write_legacy_deployment_sidecar(self.checkpoint, self.contract)

    def test_checkpoint_and_sidecar_tampering_fail(self):
        dc.write_legacy_deployment_sidecar(self.checkpoint, self.contract)
        original = self.checkpoint.read_bytes(); self.checkpoint.write_bytes(original + b'changed')
        with self.assertRaisesRegex(ValueError, 'checkpoint SHA'): dc.load_legacy_deployment_sidecar(self.checkpoint)
        self.checkpoint.write_bytes(original)
        path = dc.legacy_sidecar_path(self.checkpoint); payload = json.loads(path.read_text())
        payload['contract']['audio_protocol']['recipe_id'] = 'different'
        path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, 'contract digest'): dc.load_legacy_deployment_sidecar(self.checkpoint)

    def test_cannot_bind_parent_evidence_to_new_weights(self):
        other = self.root / 'new.bin'; other.write_bytes(b'newly saved weights')
        with self.assertRaisesRegex(ValueError, 'different checkpoint'): dc.write_legacy_deployment_sidecar(other, self.contract)
        with self.assertRaisesRegex(ValueError, 'different checkpoint'): self.validate(checkpoint_sha256=dc.hash_file(other))

    def test_bound_source_audit_missing_or_stale_fails_on_load_and_validation(self):
        dc.write_legacy_deployment_sidecar(self.checkpoint, self.contract)
        original = self.audit.read_bytes()
        self.audit.write_bytes(original + b'\n')
        with self.assertRaisesRegex(ValueError, 'source audit SHA mismatch'): self.validate()
        with self.assertRaisesRegex(ValueError, 'source audit SHA mismatch'):
            dc.load_legacy_deployment_sidecar(self.checkpoint)
        self.audit.unlink()
        with self.assertRaisesRegex(ValueError, 'source audit is missing'):
            dc.load_legacy_deployment_sidecar(self.checkpoint)

    def test_rehashed_sidecar_coverage_must_still_match_source_audit(self):
        dc.write_legacy_deployment_sidecar(self.checkpoint, self.contract)
        path = dc.legacy_sidecar_path(self.checkpoint)
        payload = json.loads(path.read_text())
        coverage = payload['contract']['speaker_coverage']
        for name in dc.PID_MODULES: coverage['ids_by_module'][name] = [1, 2, 4]
        coverage['allowed_speaker_ids'] = [1, 2, 4]
        payload['contract_sha256'] = dc._identity(payload['contract'])
        path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, 'disagrees with the current bound source audit'):
            dc.load_legacy_deployment_sidecar(self.checkpoint)

    def test_local_audio_directory_identity_no_remote_model_load(self):
        directory = self.root / 'local-snapshot'; directory.mkdir()
        for name, content in [('pytorch_model.bin', b'weights'), ('config.json', b'{}'), ('preprocessor_config.json', b'{"normalize":true}')]:
            (directory / name).write_bytes(content)
        protocol = dc.audio_protocol_from_local_directory(directory, conditioning_spec={'sample_rate': 16000})
        self.assertEqual(protocol['model_sha256'], dc.hash_file(directory / 'pytorch_model.bin'))
        self.assertEqual(protocol['snapshot_id'], 'local-snapshot')
        (directory / 'model.safetensors').write_bytes(b'ambiguous')
        with self.assertRaisesRegex(ValueError, 'exactly one'): dc.audio_protocol_from_local_directory(directory, conditioning_spec={'sample_rate': 16000})
        (directory / 'model.safetensors').unlink()
        (directory / 'model.safetensors.index.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Sharded'):
            dc.audio_protocol_from_local_directory(directory, conditioning_spec={'sample_rate': 16000})

    def test_cli_bind_validate_tiny_fixture_checkpoint(self):
        audio = self.root / 'audio.json'; audio.write_text(json.dumps(self.audio))
        common = ['--checkpoint', str(self.checkpoint), '--facial-stats-directory', str(self.stats),
                  '--axis-angle-stats-id', self.axis, '--audio-protocol-json', str(audio)]
        with redirect_stdout(io.StringIO()) as output:
            dc.main(['bind', *common, '--speaker-audit', str(self.audit), '--audit-model-key', 'fixture'])
        self.assertEqual(json.loads(output.getvalue())['allowed_speaker_ids'], [2, 4])
        with redirect_stdout(io.StringIO()) as output:
            dc.main(['validate', *common, '--speaker-ids', '2', '4'])
        self.assertEqual(json.loads(output.getvalue())['status'], 'PASS')


if __name__ == '__main__':
    unittest.main()
