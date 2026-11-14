"""E162 model-free successful-run acceptance; failure integrity never implies PASS."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import prepare_v5_rollout_combination as prep
from assets import prepare_v5_rollout_combination_diagnostic as diagnostic_prep
from assets.verify_v5_rollout_combination import (
    read_json, verify_case, verify_parent_receipt, LIMITATIONS,
)


def verify_run(protocol_path, output, *, root=ROOT):
    protocol, _, _, _ = diagnostic_prep.validate_protocol(protocol_path, root=root)
    digest = prep.sha(protocol_path)
    base = Path(output).resolve()
    prep.require(not (base / 'failed_cases').exists(), 'Failure evidence cannot coexist with a passing run')
    result = read_json(prep.confined(base, 'result.json'))
    prep.require(type(result.get('schema_version')) is int and result['schema_version'] == 1
                 and result.get('status') == 'COMPLETE_REQUIRES_INDEPENDENT_REVIEW'
                 and result.get('protocol_sha256') == digest and result.get('optimizer_updates') == 0
                 and type(result.get('optimizer_updates')) is int and result.get('training_authorized') is False
                 and result.get('quality_admission') == 'NOT_EVALUATED', 'Run identity/training status differs')
    items = result['cases']
    prep.require(isinstance(items, list) and len(items) == 2
                 and [item['case_id'] for item in items] == protocol['budget']['case_ids'], 'Full two-case coverage missing')
    prep.require(isinstance(result.get('runtime_environment'), dict)
                 and bool(result['runtime_environment'].get('cuda')), 'Executed CUDA runtime evidence missing')
    receipt = verify_parent_receipt(base, protocol)
    elapsed = result['worker_elapsed_seconds']
    prep.require(type(elapsed) in (int, float) and math.isfinite(elapsed)
                 and 0 <= elapsed <= prep.BUDGET['wall_time_seconds'], 'Aggregate worker budget exceeded')
    parent_elapsed = result['parent_elapsed_seconds']
    prep.require(type(parent_elapsed) in (int, float) and math.isfinite(parent_elapsed)
                 and elapsed <= parent_elapsed <= prep.BUDGET['wall_time_seconds'], 'Parent-inclusive worker budget exceeded')
    cases = [verify_case(base, item, case, protocol_sha256=digest) for item, case in zip(items, protocol['cases'])]
    prep.require(sum(c['field_calls'] for c in cases) == prep.BUDGET['max_field_calls'], 'Aggregate calls differ')
    return {'status': 'PASS_GPU_ZERO_UPDATE_COMBINATION_DIAGNOSTIC_ENGINEERING_ONLY', 'passed': True, 'protocol_sha256': digest,
            'cases': cases, 'optimizer_updates': 0, 'quality_admission': 'NOT_EVALUATED',
            'training_authorized': False, 'limitations': LIMITATIONS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--output', type=Path)
    source.add_argument('--failure-manifest', type=Path)
    parser.add_argument('--case-id')
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args(argv)
    if args.failure_manifest is not None:
        from assets.rollout_combination_failure_evidence import verify_failure_evidence
        protocol, _, _, _ = diagnostic_prep.validate_protocol(args.protocol, root=args.root)
        selected = [case for case in protocol['cases'] if case['case_id'] == args.case_id]
        if len(selected) != 1:
            parser.error('Failure review requires a frozen --case-id')
        result = verify_failure_evidence(args.failure_manifest, protocol_sha256=prep.sha(args.protocol),
                                         expected_case=selected[0], expected_parameters=552)
    else:
        result = verify_run(args.protocol, args.output, root=args.root)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result.get('passed') is True else 2


if __name__ == '__main__':
    raise SystemExit(main())
