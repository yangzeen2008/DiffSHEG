"""Bounded CPU-only full-component artifact review; never promotes a model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def verify_run(protocol_path, directory, *, root=ROOT):
    from assets.prepare_v5_rollout_component_diagnostic import read_envelope, sha
    from assets.rollout_component_evidence_contract import validate_parameter_layout
    from assets.rollout_component_evidence import read_json, verify_component_evidence
    envelope, execution, _ = read_envelope(protocol_path)
    directory = Path(directory).resolve()
    manifest_path = directory / 'component_evidence/component_manifest.json'
    manifest = read_json(manifest_path)
    validate_parameter_layout(manifest['parameters'], production=True)
    started = time.monotonic()
    from assets.rollout_component_accumulation import peak_rss_bytes
    peak = 0
    def check():
        nonlocal peak
        if any(n == 'torch' or n in ('models', 'trainers') or n.startswith(('torch.', 'models.', 'trainers.')) for n in sys.modules):
            raise RuntimeError('Model-free review must not import a model runtime')
        if time.monotonic() - started > 300:
            raise TimeoutError('Separate CPU artifact review exceeded 300 seconds')
        peak = max(peak, peak_rss_bytes())
        if peak > 8 << 30:
            raise MemoryError('Separate CPU artifact review exceeded 8 GiB RSS')
    check()
    result = verify_component_evidence(manifest_path, protocol_sha256=sha(protocol_path), check=check,
                                       expected_case=execution['cases'][0], production_layout=True)
    check()
    result.update(elapsed_seconds=time.monotonic() - started, peak_rss_bytes=peak,
                  review_wall_cap_seconds=300, review_rss_cap_bytes=8 << 30,
                  model_runtime_imported=False, full_parameter_count=552,
                  additional_parameter_vjps=0, additional_field_calls=0)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    result = verify_run(args.protocol, args.run, root=args.root)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({k: result[k] for k in ('passed', 'passed_scope', 'observed_equivalence', 'scientific_passed', 'elapsed_seconds')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
