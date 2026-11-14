"""Validate a frozen external deployment policy/report; never load a model."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.deployment_admission import DeploymentAdmissionError, validate_deployment_admission


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--policy-sha256', required=True,
                        help='Trusted pre-evaluation canonical_json_sha256(policy), not a newly chosen threshold set')
    parser.add_argument('--artifact-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True,
                        help='New JSON manifest path; existing files are never overwritten')
    args = parser.parse_args(argv)
    try:
        policy = json.loads(args.policy.read_text(encoding='utf-8'))
        report = json.loads(args.report.read_text(encoding='utf-8'))
        manifest = validate_deployment_admission(policy, report,
            artifact_root=args.artifact_root, expected_policy_sha256=args.policy_sha256)
        code = 0 if manifest['status'] == 'PASS' else 1
    except (DeploymentAdmissionError, OSError, ValueError) as exc:
        manifest = {'schema_version': 1, 'manifest_kind': 'deployment_admission',
                    'status': 'REJECT', 'deployment_eligible': False,
                    'error': str(exc), 'policy_sha256': args.policy_sha256,
                    'training_authorized': False, 'model_copied': False}
        code = 2
    # Writing only the manifest is intentional: the model is not copied or
    # promoted, regardless of the decision. The caller chooses an existing dir.
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({'status': manifest['status'], 'manifest': str(args.out),
                      'check_count': manifest.get('check_count', 0)}))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
