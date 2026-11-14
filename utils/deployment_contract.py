"""Explicit contracts for the new BEAT custom-audio entry point.

This module never imports torch, loads a checkpoint, downloads a model, or opts
old diagnostic paths into validation. Legacy weights require a separately reviewed
sidecar bound to their file SHA. Speaker coverage comes from saved optimizer
evidence, never from requested inference IDs. These hashes provide identity and
reproducibility, not cryptographic authenticity of an untrusted evidence author.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

FACIAL_CHANNELS = (
    'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft',
    'browOuterUpRight', 'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight',
    'eyeBlinkLeft', 'eyeBlinkRight', 'eyeLookDownLeft', 'eyeLookDownRight',
    'eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft', 'eyeLookOutRight',
    'eyeLookUpLeft', 'eyeLookUpRight', 'eyeSquintLeft', 'eyeSquintRight',
    'eyeWideLeft', 'eyeWideRight', 'jawForward', 'jawLeft', 'jawOpen',
    'jawRight', 'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight',
    'mouthFrownLeft', 'mouthFrownRight', 'mouthFunnel', 'mouthLeft',
    'mouthLowerDownLeft', 'mouthLowerDownRight', 'mouthPressLeft',
    'mouthPressRight', 'mouthPucker', 'mouthRight', 'mouthRollLower',
    'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper', 'mouthSmileLeft',
    'mouthSmileRight', 'mouthStretchLeft', 'mouthStretchRight', 'mouthUpperUpLeft',
    'mouthUpperUpRight', 'noseSneerLeft', 'noseSneerRight',
)
CONTRACT_SCHEMA = 'diffsheg_custom_deployment_v1'
SIDECAR_SCHEMA = 'diffsheg_legacy_deployment_binding_v1'
FACIAL_SCHEMA = 'beat_facial51_stats_v1'
COVERAGE_KIND = 'saved_adam_second_moment_intersection_v1'
PID_MODULES = ('encoder_exp.pid_embed.0.weight', 'encoder_ges.pid_embed.0.weight')
FACIAL_SCALING = {'normalize': '(raw-mean)/std', 'denormalize': 'normalized*std+mean',
                  'std_floor': None, 'clipping': False}


def hash_file(path):
    """Hash bytes incrementally; does not deserialize checkpoint/model files."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _identity(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _sha(value, label):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
        raise ValueError(f'{label} must be a lowercase SHA256 digest')
    return value


def _read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def _speaker_ids(values, dimension, label):
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f'{label} must be a nonempty explicit list of one-based speaker IDs')
    if any(type(v) is not int or not 1 <= v <= dimension for v in values):
        raise ValueError(f'{label} must contain integer one-based IDs within 1..{dimension}')
    if len(set(values)) != len(values):
        raise ValueError(f'{label} contains duplicate speaker IDs')
    return sorted(values)


def facial_stats_identity(stats_directory, channel_names=FACIAL_CHANNELS):
    """Identify the directory containing json_mean.npy/json_std.npy, no floor.

    Rotation statistics and their existing 0.01 floor are intentionally untouched.
    A caller supplying channel names must provide this exact BEAT 51-channel order.
    """
    if tuple(channel_names) != FACIAL_CHANNELS:
        raise ValueError('Facial channel order must match the fixed BEAT 51-channel order')
    directory = Path(stats_directory)
    files = {}
    for name in ('json_mean.npy', 'json_std.npy'):
        path = directory / name
        values = np.load(path, allow_pickle=False)
        if values.shape != (51,) or not np.issubdtype(values.dtype, np.floating) or not np.isfinite(values).all():
            raise ValueError(f'{name} must contain 51 finite floating-point values')
        if name == 'json_std.npy' and (values <= 0).any():
            raise ValueError('Facial std must be strictly positive; no rotation-style floor is applied')
        files[name] = {'sha256': hash_file(path), 'dtype': str(values.dtype), 'shape': [51]}
    payload = {'schema': FACIAL_SCHEMA, 'channels': list(FACIAL_CHANNELS),
               'scaling': copy.deepcopy(FACIAL_SCALING), 'files': files}
    return {**payload, 'facial_stats_id': _identity(payload)}


def _validate_facial_identity(value):
    if not isinstance(value, dict) or value.get('schema') != FACIAL_SCHEMA:
        raise ValueError('Missing/unsupported facial statistics identity')
    if value.get('channels') != list(FACIAL_CHANNELS) or value.get('scaling') != FACIAL_SCALING:
        raise ValueError('Facial channel order or raw-std normalization policy mismatch')
    if set(value.get('files', {})) != {'json_mean.npy', 'json_std.npy'}:
        raise ValueError('Facial identity must bind both original statistics files')
    for name, item in value['files'].items():
        _sha(item.get('sha256'), name)
        if item.get('shape') != [51] or not isinstance(item.get('dtype'), str):
            raise ValueError('Invalid facial statistics shape/dtype metadata')
    payload = {k: v for k, v in value.items() if k != 'facial_stats_id'}
    if value.get('facial_stats_id') != _identity(payload):
        raise ValueError('Facial identity digest mismatch')


def validate_audio_protocol(protocol):
    """Require a complete, explicit local-model identity plus recipe identity.

    Additional shared extraction-spec fields are retained and compared in full.
    """
    if not isinstance(protocol, dict):
        raise ValueError('audio_protocol is required; it cannot be omitted')
    for key in ('recipe_id', 'snapshot_id'):
        if not isinstance(protocol.get(key), str) or not protocol[key].strip():
            raise ValueError(f'audio_protocol requires nonempty {key}')
    for key in ('model_sha256', 'processor_sha256', 'model_config_sha256'):
        _sha(protocol.get(key), f'audio_protocol.{key}')
    _json_bytes(protocol)
    return copy.deepcopy(protocol)


def audio_protocol_from_local_directory(model_directory, *, conditioning_spec, recipe_id='legacy_windowed'):
    """Bind an explicit local HuBERT snapshot; caller must load this same directory.

    Single-file PyTorch or safetensors weights only. Reject ambiguity, sharded
    weights, missing local files and remote aliases instead of selecting silently.
    """
    directory = Path(model_directory).expanduser().resolve(strict=True)
    if not directory.is_dir():
        raise ValueError('HuBERT snapshot must be an explicit existing local directory')
    if any((directory / name).exists() for name in ('pytorch_model.bin.index.json', 'model.safetensors.index.json')):
        raise ValueError('Sharded HuBERT weights/index files are unsupported; provide one unambiguous local model')
    candidates = [directory / name for name in ('pytorch_model.bin', 'model.safetensors') if (directory / name).is_file()]
    if len(candidates) != 1:
        raise ValueError('Expected exactly one local pytorch_model.bin or model.safetensors; sharded/ambiguous weights unsupported')
    if not isinstance(conditioning_spec, dict) or not conditioning_spec:
        raise ValueError('A nonempty shared conditioning_spec is required')
    identity_keys = {'recipe_id', 'snapshot_id', 'model_sha256', 'processor_sha256', 'model_config_sha256'}
    if identity_keys.intersection(conditioning_spec):
        raise ValueError('conditioning_spec must not replace the local model identity fields')
    protocol = copy.deepcopy(conditioning_spec)
    protocol.update(recipe_id=recipe_id, snapshot_id=directory.name,
                    model_sha256=hash_file(candidates[0]),
                    processor_sha256=hash_file(directory / 'preprocessor_config.json'),
                    model_config_sha256=hash_file(directory / 'config.json'))
    return validate_audio_protocol(protocol)


def speaker_coverage_from_optimizer_audit(audit_path, *, checkpoint_sha256, model_key):
    """Derive joint expression/gesture coverage from the existing saved audit.

    Both explicit nonzero-ID lists and underlying positive second-moment column
    sums are checked. Zero is absence of saved update evidence, not proof of the
    authors' complete training split. Requested inference IDs are never inputs.
    The resolved audit path is part of this local binding and is rechecked on
    use. Relocating evidence requires an explicit new reviewed binding.
    """
    _sha(checkpoint_sha256, 'checkpoint_sha256')
    audit_path = Path(audit_path).expanduser().resolve(strict=True)
    audit = _read_json(audit_path)
    if audit.get('status') != 'PASS':
        raise ValueError('Speaker audit must have status PASS')
    record = audit.get('evidence', {}).get(model_key)
    if not isinstance(record, dict) or record.get('checkpoint_sha256') != checkpoint_sha256:
        raise ValueError('Speaker audit model/checkpoint SHA does not match requested checkpoint')
    by_module, dimension = {}, None
    for name in PID_MODULES:
        item = record.get('modules', {}).get(name, {})
        raw_sums = item.get('second_moment_sum_by_column')
        if not isinstance(raw_sums, list) or not raw_sums:
            raise ValueError(f'Speaker audit lacks saved second-moment columns for {name}')
        sums = np.asarray(raw_sums, dtype=np.float64)
        step = item.get('step')
        if sums.ndim != 1 or not np.isfinite(sums).all() or (sums < 0).any():
            raise ValueError('Speaker audit second moments must be finite and nonnegative')
        if isinstance(step, bool) or not isinstance(step, (float, int)) or not math.isfinite(step) or step <= 0:
            raise ValueError('Speaker audit must identify a positive saved optimizer step')
        if dimension is not None and dimension != len(sums):
            raise ValueError('Expression and gesture speaker dimensions differ')
        dimension = len(sums)
        derived = (np.flatnonzero(sums > 0) + 1).tolist()
        declared = _speaker_ids(item.get('nonzero_second_moment_speaker_ids'), dimension, name)
        if derived != declared:
            raise ValueError('Speaker audit declared IDs disagree with saved second-moment columns')
        by_module[name] = derived
    allowed = sorted(set(by_module[PID_MODULES[0]]) & set(by_module[PID_MODULES[1]]))
    _speaker_ids(allowed, dimension, 'joint speaker coverage')
    return {'kind': COVERAGE_KIND, 'source_audit_path': str(audit_path), 'source_audit_sha256': hash_file(audit_path),
            'source_checkpoint_sha256': checkpoint_sha256, 'model_key': model_key,
            'speaker_dimension': dimension, 'ids_by_module': by_module, 'allowed_speaker_ids': allowed}


def _validate_speaker_coverage(coverage):
    if not isinstance(coverage, dict) or coverage.get('kind') != COVERAGE_KIND:
        raise ValueError('An explicit supported speaker-coverage evidence record is required')
    _sha(coverage.get('source_audit_sha256'), 'speaker source_audit_sha256')
    _sha(coverage.get('source_checkpoint_sha256'), 'speaker source_checkpoint_sha256')
    dimension = coverage.get('speaker_dimension')
    if type(dimension) is not int or dimension < 1 or not isinstance(coverage.get('model_key'), str) or not coverage['model_key']:
        raise ValueError('Invalid speaker evidence dimension/model key')
    modules = coverage.get('ids_by_module', {})
    if set(modules) != set(PID_MODULES):
        raise ValueError('Speaker coverage must include expression and gesture evidence')
    ids = [_speaker_ids(modules[name], dimension, name) for name in PID_MODULES]
    expected = sorted(set(ids[0]) & set(ids[1]))
    allowed = _speaker_ids(coverage.get('allowed_speaker_ids'), dimension, 'allowed_speaker_ids')
    if allowed != expected:
        raise ValueError('Allowed speaker IDs must equal the saved joint evidence intersection')
    source = coverage.get('source_audit_path')
    if not isinstance(source, str) or not Path(source).is_absolute() or not Path(source).is_file():
        raise ValueError('Speaker source audit is missing; restore the bound local file or explicitly rebind reviewed evidence')
    if hash_file(source) != coverage['source_audit_sha256']:
        raise ValueError('Speaker source audit SHA mismatch; reviewed evidence has changed')
    current = speaker_coverage_from_optimizer_audit(source,
        checkpoint_sha256=coverage['source_checkpoint_sha256'], model_key=coverage['model_key'])
    if coverage != current:
        raise ValueError('Speaker coverage disagrees with the current bound source audit')
    return allowed


def make_deployment_contract(*, facial_stats, speaker_coverage, axis_angle_stats_id, audio_protocol):
    """Return a complete JSON deployment contract for an already saved checkpoint.

    New training checkpoints can embed facial_stats/audio_protocol input metadata.
    Checkpoint-specific optimizer evidence is audited after saving and bound in a
    sidecar, avoiding a circular hash of metadata containing its own file SHA.
    Absence of speaker evidence never implies all 30 IDs are eligible.
    """
    _validate_facial_identity(facial_stats)
    _validate_speaker_coverage(speaker_coverage)
    _sha(axis_angle_stats_id, 'axis_angle_stats_id')
    return {'schema': CONTRACT_SCHEMA, 'facial_stats': copy.deepcopy(facial_stats),
            'axis_angle_stats_id': axis_angle_stats_id, 'audio_protocol': validate_audio_protocol(audio_protocol),
            'speaker_coverage': copy.deepcopy(speaker_coverage)}


def _validate_contract_schema(contract):
    if not isinstance(contract, dict) or contract.get('schema') != CONTRACT_SCHEMA:
        raise ValueError('Missing/unsupported deployment contract; bind reviewed evidence explicitly')
    _validate_facial_identity(contract.get('facial_stats'))
    _sha(contract.get('axis_angle_stats_id'), 'axis_angle_stats_id')
    validate_audio_protocol(contract.get('audio_protocol'))
    return _validate_speaker_coverage(contract.get('speaker_coverage'))


def validate_deployment_contract(contract, *, stats_directory, current_axis_angle_stats_id,
                                 current_audio_protocol, requested_speaker_ids,
                                 checkpoint_sha256, channel_names=FACIAL_CHANNELS):
    """Validate the new custom entry before loading/generating, return a receipt."""
    allowed = _validate_contract_schema(contract)
    _sha(checkpoint_sha256, 'checkpoint_sha256')
    _sha(current_axis_angle_stats_id, 'current_axis_angle_stats_id')
    if contract['speaker_coverage']['source_checkpoint_sha256'] != checkpoint_sha256:
        raise ValueError('Speaker update evidence belongs to a different checkpoint')
    actual_stats = facial_stats_identity(stats_directory, channel_names)
    if contract['facial_stats'] != actual_stats:
        raise ValueError('Facial statistics identity mismatch; do not replace statistics for existing weights')
    if contract['axis_angle_stats_id'] != current_axis_angle_stats_id:
        raise ValueError('Axis-angle statistics identity mismatch')
    actual_audio = validate_audio_protocol(current_audio_protocol)
    if contract['audio_protocol'] != actual_audio:
        raise ValueError('Audio recipe/local model identity mismatch; use the explicitly bound extraction protocol')
    requested = _speaker_ids(requested_speaker_ids, contract['speaker_coverage']['speaker_dimension'], 'requested_speaker_ids')
    missing = sorted(set(requested) - set(allowed))
    if missing:
        raise ValueError(f'No joint saved optimizer-update evidence for one-based speaker IDs {missing}; allowed IDs are {allowed}')
    return {'status': 'PASS', 'checkpoint_sha256': checkpoint_sha256, 'contract_sha256': _identity(contract),
            'facial_stats_id': actual_stats['facial_stats_id'], 'axis_angle_stats_id': current_axis_angle_stats_id,
            'audio_protocol': actual_audio, 'requested_speaker_ids': requested, 'allowed_speaker_ids': allowed,
            'scope': 'Input identity and evidenced speaker eligibility; not output quality approval'}


def legacy_sidecar_path(checkpoint_path):
    return Path(str(checkpoint_path) + '.deployment.json')


def write_legacy_deployment_sidecar(checkpoint_path, contract, sidecar_path=None):
    """Explicitly bind reviewed legacy evidence; exclusively create, never replace."""
    _validate_contract_schema(contract)
    checkpoint_hash = hash_file(checkpoint_path)
    if contract['speaker_coverage']['source_checkpoint_sha256'] != checkpoint_hash:
        raise ValueError('Cannot bind coverage from a different checkpoint')
    target = Path(sidecar_path) if sidecar_path is not None else legacy_sidecar_path(checkpoint_path)
    payload = {'schema': SIDECAR_SCHEMA, 'checkpoint_sha256': checkpoint_hash,
               'contract_sha256': _identity(contract), 'contract': contract}
    # Prepare serializable bytes before opening, so validation failure leaves no file.
    text = json.dumps(payload, indent=2, allow_nan=False) + '\n'
    with target.open('x', encoding='utf-8') as stream:
        stream.write(text)
    return payload


def load_legacy_deployment_sidecar(checkpoint_path, sidecar_path=None):
    """Read an explicit binding and rehash the actual checkpoint without loading it."""
    path = Path(sidecar_path) if sidecar_path is not None else legacy_sidecar_path(checkpoint_path)
    if not path.is_file():
        raise ValueError(f'Missing legacy deployment sidecar: {path}. Bind reviewed statistics, local audio protocol and checkpoint-specific speaker evidence with python -m utils.deployment_contract bind; do not infer coverage from requested IDs.')
    payload = _read_json(path)
    if not isinstance(payload, dict) or payload.get('schema') != SIDECAR_SCHEMA:
        raise ValueError('Unsupported legacy deployment sidecar')
    _validate_contract_schema(payload.get('contract'))
    actual_hash = hash_file(checkpoint_path)
    if payload.get('checkpoint_sha256') != actual_hash:
        raise ValueError('Legacy deployment sidecar checkpoint SHA mismatch')
    if payload.get('contract_sha256') != _identity(payload['contract']):
        raise ValueError('Legacy deployment contract digest mismatch')
    if payload['contract']['speaker_coverage']['source_checkpoint_sha256'] != actual_hash:
        raise ValueError('Legacy speaker update evidence checkpoint SHA mismatch')
    return payload


def _cli_audio(args):
    if args.audio_protocol_json:
        if args.conditioning_spec_json:
            raise ValueError('--conditioning-spec-json is used only with --hubert-directory')
        return validate_audio_protocol(_read_json(args.audio_protocol_json))
    if not args.conditioning_spec_json:
        raise ValueError('--hubert-directory requires --conditioning-spec-json from the shared extractor')
    return audio_protocol_from_local_directory(args.hubert_directory,
            conditioning_spec=_read_json(args.conditioning_spec_json), recipe_id=args.recipe_id)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('bind', 'validate'):
        p = sub.add_parser(command)
        p.add_argument('--checkpoint', required=True)
        p.add_argument('--facial-stats-directory', required=True)
        p.add_argument('--axis-angle-stats-id', required=True)
        p.add_argument('--sidecar')
        audio = p.add_mutually_exclusive_group(required=True)
        audio.add_argument('--audio-protocol-json')
        audio.add_argument('--hubert-directory')
        p.add_argument('--conditioning-spec-json')
        p.add_argument('--recipe-id', default='legacy_windowed')
        if command == 'bind':
            p.add_argument('--speaker-audit', required=True)
            p.add_argument('--audit-model-key', required=True)
        else:
            p.add_argument('--speaker-ids', nargs='+', type=int, required=True)
    args = parser.parse_args(argv)
    audio_protocol = _cli_audio(args)
    if args.command == 'bind':
        checkpoint_hash = hash_file(args.checkpoint)
        coverage = speaker_coverage_from_optimizer_audit(args.speaker_audit,
                    checkpoint_sha256=checkpoint_hash, model_key=args.audit_model_key)
        contract = make_deployment_contract(facial_stats=facial_stats_identity(args.facial_stats_directory),
                    speaker_coverage=coverage, axis_angle_stats_id=args.axis_angle_stats_id, audio_protocol=audio_protocol)
        payload = write_legacy_deployment_sidecar(args.checkpoint, contract, args.sidecar)
        print(json.dumps({'status': 'BOUND', 'sidecar': str(args.sidecar or legacy_sidecar_path(args.checkpoint)),
                          'checkpoint_sha256': payload['checkpoint_sha256'], 'allowed_speaker_ids': coverage['allowed_speaker_ids']}))
    else:
        payload = load_legacy_deployment_sidecar(args.checkpoint, args.sidecar)
        receipt = validate_deployment_contract(payload['contract'], stats_directory=args.facial_stats_directory,
                    current_axis_angle_stats_id=args.axis_angle_stats_id, current_audio_protocol=audio_protocol,
                    requested_speaker_ids=args.speaker_ids, checkpoint_sha256=payload['checkpoint_sha256'])
        print(json.dumps(receipt))


if __name__ == '__main__':
    main()
