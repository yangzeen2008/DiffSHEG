"""Synthetic fail-closed gates; no training, real checkpoints or evaluation data."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from utils.deployment_admission import (
    DeploymentAdmissionError, REQUIRED_GROUPS, REQUIRED_IDENTITIES,
    canonical_json_sha256, diagnostic_checkpoint_metadata, file_sha256,
    validate_deployment_admission,
)


class DeploymentAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        bindings = {}
        for role in sorted(REQUIRED_IDENTITIES):
            path = self.root/(role+'.txt'); path.write_text(role, encoding='utf-8')
            bindings[role] = [{'path': path.name, 'sha256': file_sha256(path)}]
        cases = []
        for seed in (1, 2):
            for mode in ('cold_start', 'self_history'):
                cases.append({'case_id': mode+'/'+str(seed), 'clip_id': 'open_clip',
                              'speaker_id': 2, 'seed': seed, 'mode': mode,
                              'bounds': {group: {'synthetic_score': {'min': 0., 'max': 1.}}
                                         for group in sorted(REQUIRED_GROUPS)}})
        self.policy = {'schema_version': 1, 'policy_kind': 'frozen_deployment_policy',
                       'identities': bindings, 'cases': cases}
        self.frozen_hash = canonical_json_sha256(self.policy)
        self.report = {'schema_version': 1, 'report_kind': 'deployment_evaluation',
                       'policy_sha256': self.frozen_hash, 'identities': copy.deepcopy(bindings),
                       'cases': [{**{k: v for k, v in row.items() if k != 'bounds'},
                                  'metrics': {group: {'synthetic_score': .5} for group in REQUIRED_GROUPS}}
                                 for row in cases]}

    def validate(self, policy=None, report=None, digest=None):
        return validate_deployment_admission(self.policy if policy is None else policy,
            self.report if report is None else report, artifact_root=self.root,
            expected_policy_sha256=self.frozen_hash if digest is None else digest)

    def test_all_groups_modes_and_cases_must_pass(self):
        out = self.validate()
        self.assertEqual(out['status'], 'PASS')
        self.assertEqual(out['check_count'], 32)
        self.assertFalse(out['training_authorized'])
        self.assertFalse(out['model_copied'])
        for endpoint in (0., 1.):
            self.report['cases'][0]['metrics']['pose']['synthetic_score'] = endpoint
            self.assertEqual(self.validate()['status'], 'PASS')

    def test_one_regression_cannot_hide_behind_other_passes(self):
        self.report['cases'][3]['metrics']['fingers_right']['synthetic_score'] = 1.01
        out = self.validate()
        self.assertEqual(out['status'], 'REJECT')
        self.assertEqual(len(out['failures']), 1)
        self.assertEqual(out['failures'][0]['group'], 'fingers_right')

    def test_missing_or_extra_cases_and_metrics_reject(self):
        for mutate in (lambda r: r['cases'].pop(),
                       lambda r: r['cases'][0]['metrics'].pop('diversity'),
                       lambda r: r['cases'][0]['metrics']['pose'].clear(),
                       lambda r: r['cases'][0]['metrics']['pose'].update(unregistered=.5)):
            report = copy.deepcopy(self.report); mutate(report)
            with self.assertRaises(DeploymentAdmissionError): self.validate(report=report)

    def test_duplicate_id_or_same_case_under_new_id_rejects(self):
        for rename in (False, True):
            report = copy.deepcopy(self.report); duplicate = copy.deepcopy(report['cases'][0])
            if rename: duplicate['case_id'] = 'renamed_duplicate'
            report['cases'].append(duplicate)
            with self.assertRaisesRegex(DeploymentAdmissionError, 'duplicate'): self.validate(report=report)

    def test_nonfinite_and_boolean_metrics_reject(self):
        for value in (float('nan'), float('inf'), -float('inf'), True, '0.5'):
            report = copy.deepcopy(self.report)
            report['cases'][0]['metrics']['pose']['synthetic_score'] = value
            with self.assertRaises(DeploymentAdmissionError): self.validate(report=report)

    def test_frozen_policy_cannot_be_relaxed_after_result(self):
        self.policy['cases'][0]['bounds']['pose']['synthetic_score']['max'] = 10.
        with self.assertRaisesRegex(DeploymentAdmissionError, 'externally frozen'): self.validate()

    def test_malformed_bounds_are_not_defaulted(self):
        for bounds in ({}, {'minimum': 0}, {'min': 2, 'max': 1}, {'max': True}, {'max': float('inf')}):
            policy, report = copy.deepcopy(self.policy), copy.deepcopy(self.report)
            policy['cases'][0]['bounds']['pose']['synthetic_score'] = bounds
            if bounds == {'max': float('inf')}:
                with self.assertRaises(DeploymentAdmissionError): canonical_json_sha256(policy)
                continue
            digest = canonical_json_sha256(policy); report['policy_sha256'] = digest
            with self.assertRaises(DeploymentAdmissionError): self.validate(policy, report, digest)

    def test_policy_itself_must_require_both_modes(self):
        policy, report = copy.deepcopy(self.policy), copy.deepcopy(self.report)
        policy['cases'] = [r for r in policy['cases'] if r['mode'] == 'cold_start']
        report['cases'] = [r for r in report['cases'] if r['mode'] == 'cold_start']
        digest = canonical_json_sha256(policy); report['policy_sha256'] = digest
        with self.assertRaisesRegex(DeploymentAdmissionError, 'both|cold_start and self_history'):
            self.validate(policy, report, digest)

    def test_stale_artifact_and_missing_role_reject(self):
        (self.root/'checkpoint.txt').write_text('new checkpoint', encoding='utf-8')
        with self.assertRaisesRegex(DeploymentAdmissionError, 'SHA256 mismatch'): self.validate()
        policy, report = copy.deepcopy(self.policy), copy.deepcopy(self.report)
        del policy['identities']['audio']; report['identities'] = copy.deepcopy(policy['identities'])
        digest = canonical_json_sha256(policy); report['policy_sha256'] = digest
        with self.assertRaisesRegex(DeploymentAdmissionError, 'identities required'):
            self.validate(policy, report, digest)

    def test_changed_binding_case_identity_or_report_policy_reject(self):
        for mutate in (lambda r: r.update(policy_sha256='0'*64),
                       lambda r: r['identities']['statistics'][0].update(sha256='0'*64),
                       lambda r: r['cases'][0].update(speaker_id=4)):
            report = copy.deepcopy(self.report); mutate(report)
            with self.assertRaises(DeploymentAdmissionError): self.validate(report=report)

    def test_malformed_metadata_and_missing_file_reject(self):
        for mutate in (lambda r: r.update(schema_version=True),
                       lambda r: r['cases'][0].update(mode=[]),
                       lambda r: r['cases'][0].update(seed=True)):
            report = copy.deepcopy(self.report); mutate(report)
            with self.assertRaises(DeploymentAdmissionError): self.validate(report=report)
        (self.root/'audio.txt').unlink()
        with self.assertRaisesRegex(DeploymentAdmissionError, 'artifact missing'): self.validate()

    def test_generic_best_metadata_is_diagnostic_only(self):
        for name in ('mse_best', 'pck_best', None):
            metadata = diagnostic_checkpoint_metadata(name)
            self.assertEqual(metadata['deployment_status'], 'NOT_EVALUATED')
            with self.assertRaises(DeploymentAdmissionError): self.validate(report=metadata)
        report = copy.deepcopy(self.report); report['report_kind'] = 'mse_best'
        with self.assertRaisesRegex(DeploymentAdmissionError, 'not deployment'): self.validate(report=report)

    def test_artifacts_cannot_escape_root(self):
        policy, report = copy.deepcopy(self.policy), copy.deepcopy(self.report)
        policy['identities']['checkpoint'][0]['path'] = '../outside.txt'
        report['identities'] = copy.deepcopy(policy['identities'])
        digest = canonical_json_sha256(policy); report['policy_sha256'] = digest
        with self.assertRaisesRegex(DeploymentAdmissionError, 'escapes'): self.validate(policy, report, digest)

    def test_cli_writes_only_manifest_and_never_overwrites(self):
        for name, value in (('policy.json', self.policy), ('report.json', self.report)):
            (self.root/name).write_text(json.dumps(value), encoding='utf-8')
        before = set(self.root.iterdir())
        out = self.root/'admission.json'
        command = [sys.executable, str(Path(__file__).resolve().parents[2]/'assets/check_deployment_admission.py'),
                   '--policy', str(self.root/'policy.json'), '--report', str(self.root/'report.json'),
                   '--policy-sha256', self.frozen_hash, '--artifact-root', str(self.root), '--out', str(out)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(self.root.iterdir())-before, {out})
        self.assertEqual(json.loads(out.read_text())['status'], 'PASS')
        saved = out.read_bytes()
        self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
        self.assertEqual(saved, out.read_bytes())

    def test_cli_missing_metrics_writes_reject_without_model_copy(self):
        self.report['cases'][0]['metrics'].pop('expression')
        for name, value in (('policy.json', self.policy), ('report.json', self.report)):
            (self.root/name).write_text(json.dumps(value), encoding='utf-8')
        before = set(self.root.iterdir()); out = self.root/'rejected.json'
        command = [sys.executable, str(Path(__file__).resolve().parents[2]/'assets/check_deployment_admission.py'),
                   '--policy', str(self.root/'policy.json'), '--report', str(self.root/'report.json'),
                   '--policy-sha256', self.frozen_hash, '--artifact-root', str(self.root), '--out', str(out)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(set(self.root.iterdir())-before, {out})
        manifest = json.loads(out.read_text())
        self.assertEqual(manifest['status'], 'REJECT')
        self.assertFalse(manifest['deployment_eligible'])


if __name__ == '__main__':
    unittest.main()
