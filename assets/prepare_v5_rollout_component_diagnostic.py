"""Freeze a new cold-only full-component observation contract; CPU by default."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import prepare_v5_rollout_combination_diagnostic as inherited
from assets import rollout_component_evidence_contract as contract

BASE_SHA = 'a5eeeb7766b7b7138f4579269e64dbcb1346d635fcfeeb633ecd0f5e6b3f4ce9'
BASE_PATH = 'bvh_output/root_motion_validation/principal_v5_temporalA/rollout_combination_diagnostic_v1'
OUT = 'bvh_output/root_motion_validation/principal_v5_temporalA/rollout_component_diagnostic_v1'
ORIGINS = {
    'failure_manifest.json': ('logs/rollout_combination_diagnostic_remote_20261010/collected_v1/run/failed_cases/cold_start/failure_manifest.json', '6972c5781fed39f12bd09893e6a745a81168c2ddd5d4d6eb39339b9d46559b3b'),
    'diagnostic_report.json': ('logs/rollout_combination_diagnostic_remote_20261010/collected_v1/run/failed_cases/cold_start/diagnostic_report.json', 'b1580316e77d49049d7b27e6ac2f0e095bf7d9b21d253e8fab341624507f29e6'),
    'posthoc_analysis.json': ('logs/rollout_combination_diagnostic_remote_20261010/raw_gradient_rounding_output_v1.json', '2a8023ad387d4b1fd8f0c8626907406a03d7c98c77beebab009f22b64871f692'),
}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    from assets.rollout_component_evidence import read_json
    return read_json(Path(path))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def execution_view(original):
    value = copy.deepcopy(original)
    value['cases'] = [copy.deepcopy(contract.CASE)]
    value['budget'] = copy.deepcopy(contract.EXECUTION_BUDGET)
    contract.validate_execution_budget(value['budget'])
    return value


def read_envelope(protocol_path):
    original_path = Path(protocol_path).absolute()
    require(not original_path.is_symlink() and all(not p.is_symlink() for p in original_path.parents), 'Protocol symlink rejected')
    path = original_path.resolve()
    require(path.name == 'protocol.json' and path.is_file() and path.stat().st_size <= 256 << 10,
            'Protocol must be bounded protocol.json')
    sidecar = path.with_suffix('.sha256')
    require(sidecar.is_file() and not sidecar.is_symlink() and sidecar.stat().st_size <= 128,
            'Missing or oversized digest sidecar')
    require(sidecar.read_text(encoding='utf-8').split() == [sha(path), 'protocol.json'], 'Protocol digest differs')
    envelope = read(path)
    expected = {'schema': 'rollout_component_diagnostic_protocol_v1', 'experiment': 'E-163',
        'decision': 'D-114', 'status': 'FROZEN_CPU_PREPARED_NOT_EXECUTED',
        'purpose': 'full_component_vjp_and_reference_accumulation_observability',
        'base_diagnostic_protocol': {'path': 'base_e162/protocol.json', 'sha256': BASE_SHA},
        'evidence_contract': contract.contract(), 'budget': contract.EXECUTION_BUDGET,
        'origins': {name: {'path': 'origin_e162/' + name, 'sha256': identity[1]} for name, identity in ORIGINS.items()},
        'optimizer_updates': 0, 'training_authorized': False, 'quality_admission': 'NOT_EVALUATED',
        'automatic_retry_or_extension': False}
    require(set(envelope) == set(expected) | {'additional_source_bindings'}, 'Envelope inventory differs')
    for name, value in expected.items():
        require(inherited.base.exact_json(envelope[name], value), 'Envelope semantic differs: ' + name)
    base_path = inherited.base.confined(path.parent, 'base_e162/protocol.json')
    require(sha(base_path) == BASE_SHA, 'Frozen E162 protocol changed')
    old_envelope, original, _ = inherited.read_envelope(base_path)
    bindings = dict(original['source_bindings'])
    bindings.update(old_envelope['additional_source_bindings'])
    contract.validate_source_inventory(bindings, envelope['additional_source_bindings'])
    for identity in envelope['origins'].values():
        require(sha(inherited.base.confined(path.parent, identity['path'])) == identity['sha256'], 'Origin evidence changed')
    return envelope, execution_view(original), base_path


def load_envelope(protocol_path):
    return read_envelope(protocol_path)[1]


def validate_protocol(protocol_path, *, root=ROOT):
    root = Path(root).resolve()
    envelope, execution, base_path = read_envelope(protocol_path)
    original, inputs, config, statistics = inherited.validate_protocol(base_path, root=root)
    require(execution_view(original) == execution, 'Inherited execution contract differs')
    for name, expected in envelope['additional_source_bindings'].items():
        require(sha(inherited.base.confined(root, name)) == expected, 'New source changed: ' + name)
    return execution, inputs, config, statistics


def freeze(*, root=ROOT, output=None):
    root = Path(root).resolve()
    original_dir = root / BASE_PATH
    require(sha(original_dir / 'protocol.json') == BASE_SHA, 'E162 protocol identity differs')
    original, _, _, _ = inherited.validate_protocol(original_dir / 'protocol.json', root=root)
    destination = Path(output).resolve() if output else root / OUT
    require(root in destination.parents and not destination.exists(), 'Freeze destination must be fresh and confined')
    additional = {name: sha(inherited.base.confined(root, name)) for name in contract.NEW_SOURCE_PATHS}
    require(len(additional) == 13, 'New source inventory differs')
    for source, expected in ORIGINS.values():
        require(sha(root / source) == expected, 'Prior evidence identity differs')
    destination.mkdir(parents=True, exist_ok=False)
    # Copy only the sealed E162 protocol materials, never run outputs or checkpoints.
    relatives = ['protocol.json', 'protocol.sha256', 'origin_failure.tar',
                 'base_e161/protocol.json', 'base_e161/protocol.sha256',
                 'base_e161/' + original['inputs_path'], 'base_e161/' + original['local_config_bundle_path'],
                 'base_e161/' + original['provenance']['bundled_path']]
    relatives.extend('base_e161/' + name for name in original['statistics']['bundled_files'])
    for relative in relatives:
        source = inherited.base.confined(original_dir, relative)
        target = destination / 'base_e162' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open('rb') as incoming, target.open('xb') as outgoing:
            shutil.copyfileobj(incoming, outgoing, 1 << 20)
        require(sha(target) == sha(source), 'Copied inherited file differs')
    (destination / 'origin_e162').mkdir()
    for name, (relative, _) in ORIGINS.items():
        with (root / relative).open('rb') as incoming, (destination / 'origin_e162' / name).open('xb') as outgoing:
            shutil.copyfileobj(incoming, outgoing, 1 << 20)
    envelope = {'schema': 'rollout_component_diagnostic_protocol_v1', 'experiment': 'E-163',
        'decision': 'D-114', 'status': 'FROZEN_CPU_PREPARED_NOT_EXECUTED',
        'purpose': 'full_component_vjp_and_reference_accumulation_observability',
        'base_diagnostic_protocol': {'path': 'base_e162/protocol.json', 'sha256': BASE_SHA},
        'evidence_contract': contract.contract(), 'budget': contract.EXECUTION_BUDGET,
        'origins': {name: {'path': 'origin_e162/' + name, 'sha256': identity[1]} for name, identity in ORIGINS.items()},
        'additional_source_bindings': additional, 'optimizer_updates': 0, 'training_authorized': False,
        'quality_admission': 'NOT_EVALUATED', 'automatic_retry_or_extension': False}
    path = destination / 'protocol.json'
    write(path, envelope)
    digest = sha(path)
    with path.with_suffix('.sha256').open('x', encoding='utf-8') as stream:
        stream.write(digest + '  protocol.json\n')
    validate_protocol(path, root=root)
    return {'status': 'CPU_PREPARED_REAL_GPU_NOT_RUN', 'protocol': str(path), 'sha256': digest,
            'inherited_sources': 97, 'new_sources': 13, 'checkpoint_deserialized': False,
            'optimizer_updates': 0, 'training_authorized': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--validate', type=Path)
    args = parser.parse_args(argv)
    if args.validate:
        validate_protocol(args.validate, root=args.root)
        result = {'status': 'VALIDATED_NOT_EXECUTED', 'protocol_sha256': sha(args.validate), 'optimizer_updates': 0}
    else:
        result = freeze(root=args.root, output=args.out)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
