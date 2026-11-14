"""Separate zero-update capture from CPU scoring; never a training launcher.

Capture takes no targets/statistics/skeleton and loads no model. Score takes no
model and accepts only an explicitly bound completed capture and explicit labels.
Neither function can create the eight-update/gradient/resource evidence required
by the frozen learning screen. This separation is deliberate, not a missing-data
waiver. Hashes establish consistency, not authenticity of an untrusted producer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))
from utils import c010_arm_screen_gate as gate

CAPTURE_SCHEMA = 'c010_arm_zero_update_capture_v1'
LABEL_SCHEMA = 'c010_arm_zero_update_labels_v1'


def _save(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def _file_binding(path):
    path = Path(path)
    return dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _tensor_hash(value):
    import torch
    if torch.is_tensor(value):
        array = value.detach().cpu().contiguous().numpy()
        header = json.dumps(dict(shape=list(array.shape), dtype=array.dtype.str), sort_keys=True).encode('ascii')
        return hashlib.sha256(header+array.tobytes()).hexdigest()
    if isinstance(value, dict):
        return {key: _tensor_hash(v) for key, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_tensor_hash(v) for v in value]
    gate.require(value is None or type(value) in (int, float, str, bool), 'Digest accepts plain features only')
    return value


def _tree_hash(value):
    return hashlib.sha256(json.dumps(_tensor_hash(value), sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode('utf8')).hexdigest()


def _identity(identity):
    gate.require(isinstance(identity, dict) and set(identity) == {'clip', 'seed', 'source_speaker_id', 'window_indices'},
                 'Explicit one-case identity required')
    gate.require(isinstance(identity['clip'], str) and bool(identity['clip'])
                 and type(identity['seed']) is int and 0 <= identity['seed'] < 2**63-4
                 and type(identity['source_speaker_id']) is int and identity['source_speaker_id'] >= 0,
                 'Typed source identity required')
    indices = identity['window_indices']
    gate.require(isinstance(indices, list) and len(indices) == 4
                 and all(type(i) is int and i >= 0 for i in indices)
                 and indices == list(range(indices[0], indices[0]+4)), 'Four explicit consecutive cache indices required')
    return identity


def _expected_capture_arrays():
    fields = {name: ((1, 60, 192), 'f') for name in ('reference_committed', 'candidate_committed')}
    for index in range(4):
        for kind in ('reference_window', 'candidate_window', 'reference_prefix', 'candidate_prefix',
                     'noise_initial', 'noise_prefix'):
            fields[f'{kind}_{index}'] = ((1, 34, 192), 'f')
        for kind in ('reference_mask', 'candidate_mask'):
            fields[f'{kind}_{index}'] = ((1, 34, 192), 'b')
    return fields


def _verify_arrays(arrays, np):
    # Recompute ownership from saved final windows/commits/histories. Stage
    # checks remain the executor's live counters: stage tensors are not archived.
    from utils.c010_arm_dual_executor import arm_coordinates
    protected = [i for i in range(192) if i not in set(arm_coordinates())]
    gate.require(set(arrays) == set(_expected_capture_arrays()), 'All34 raw capture arrays required')
    for name, (shape, kind) in _expected_capture_arrays().items():
        a = arrays[name]
        gate.require(a.shape == shape and a.dtype.kind == kind and a.dtype.itemsize == (4 if kind == 'f' else 1)
                     and np.isfinite(a).all(), 'Capture shape/dtype/value mismatch: '+name)
    history_count = 0
    for track in ('reference', 'candidate'):
        pieces = []
        for i in range(4):
            window, prefix, mask = [arrays[f'{track}_{kind}_{i}'] for kind in ('window', 'prefix', 'mask')]
            expected = np.zeros_like(mask)
            if i:
                expected[:, :20] = True
                gate.require(np.array_equal(prefix[:, :20], arrays[f'{track}_window_{i-1}'][:, 10:30]),
                             'Own committed10:30 history mismatch')
            gate.require(np.array_equal(mask, expected) and np.array_equal(window[mask], prefix[mask]),
                         'Whole-frame prefix mask/anchor mismatch')
            gate.require(not np.any(prefix[~mask]), 'Unknown prefix must not contain hidden future motion')
            pieces.append(window[:, (0 if i == 0 else 20):30])
        gate.require(np.array_equal(arrays[track+'_committed'], np.concatenate(pieces, axis=1)),
                     'Unique60-frame commit stitch mismatch')
    for i in range(1, 4):
        gate.require(np.array_equal(arrays[f'reference_prefix_{i}'][:, :20, protected],
                                    arrays[f'candidate_prefix_{i}'][:, :20, protected]),
                     'Protected history changed')
        history_count += 20*168
    gate.require(np.array_equal(arrays['reference_committed'][..., protected],
                                arrays['candidate_committed'][..., protected]), 'Protected committed values changed')
    return dict(committed_values_recomputed=60*168, history_values_recomputed=history_count,
                protected_values_equal=True, stage_arrays_archived=False,
                stage_comparisons_independently_recomputed=False)


def capture_zero_update_case(executor, feature_windows, noises, *, identity, origin,
                             output_dir, deadline_monotonic, cancelled=None):
    """Only capture: no GT argument, no metric imports, no optimization.

    The owner supplies loaded exclusive parents. This function counts actual
    root field attempts through temporary hooks and removes those hooks even on
    failure. It neither closes caller-owned models/processes nor certifies their
    checkpoint origin. Only a COMPLETE manifest is eligible for later scoring.
    """
    import torch
    import numpy as np
    from utils.c010_arm_dual_executor import ArmDualTrajectoryExecutor, make_noise_schedule
    gate.require(isinstance(executor, ArmDualTrajectoryExecutor), 'Original dual executor required')
    gate.require(origin in ('synthetic_fixture', 'prospective_capture'), 'Explicit capture origin required')
    identity = json.loads(json.dumps(_identity(identity)))
    if origin == 'prospective_capture':
        plan = gate.load_protocol()
        allowed = [r for r in plan['data']['development'] if r['clip'] == identity['clip']]
        gate.require(len(allowed) == 1 and identity['seed'] in allowed[0]['noise_seeds']
                     and identity['source_speaker_id'] == allowed[0]['source_speaker_id']
                     and identity['window_indices'] == allowed[0]['window_indices'], 'Frozen exposed development case required')
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    calls = dict(reference=0, candidate=0)
    hooks = []
    metadata = dict(schema=CAPTURE_SCHEMA, origin=origin, identity=identity,
                    optimizer_updates=0, endpoint_update=None, backward_calls=0,
                    residual_training_lineage='NOT_OBSERVED_BY_CAPTURE',
                    build_graph=False, actual_parent_checkpoint_verified=False,
                    actual_motion_cache_identity_verified=False,
                    parent_classes={name: type(model).__module__+'.'+type(model).__qualname__
                                    for name, model in (('reference', executor.reference), ('candidate', executor.candidate))},
                    owner_process_and_peak_resource_evidence='NOT_PRODUCED',
                    protocol_sha256=gate.PROTOCOL_SHA256)
    _save(out/'capture_plan_v1.json', metadata)
    try:
        expected_noise = make_noise_schedule(1, identity['seed'], device=executor.device)
        gate.require(len(noises) == 4 and all(torch.equal(a.initial, b.initial) and torch.equal(a.prefix, b.prefix)
                                              for a, b in zip(noises, expected_noise)),
                     'Supplied noise must match the declared original window-seed schedule')
        before_features = _tree_hash(feature_windows)
        before_noises = _tree_hash([dict(initial=n.initial, prefix=n.prefix) for n in noises])
        head_before = _tree_hash(dict(executor.residual.state_dict()))
        for track, model in (('reference', executor.reference), ('candidate', executor.candidate)):
            def count(module, arguments, track=track):
                calls[track] += 1
            hooks.append(model.register_forward_pre_hook(count))
        try:
            result = executor.run(feature_windows, noises, deadline_monotonic=deadline_monotonic,
                                  cancelled=cancelled, build_graph=False)
        finally:
            for hook in hooks:
                hook.remove()
            hooks.clear()
        gate.require(calls == {name: result['counts'][name] for name in calls} == dict(reference=800, candidate=800),
                     'Observed root field calls must match the complete executor count')
        gate.require(not result['build_graph'] and all(not result[k].requires_grad for k in (
            'reference_committed', 'candidate_committed')), 'Zero-update capture must not retain an autograd graph')
        gate.require(_tree_hash(feature_windows) == before_features
                     and _tree_hash([dict(initial=n.initial, prefix=n.prefix) for n in noises]) == before_noises,
                     'Caller feature/noise tensors changed')
        gate.require(_tree_hash(dict(executor.residual.state_dict())) == head_before, 'Residual changed during capture')
        arrays = {name: result[name].detach().cpu().numpy().copy()
                  for name in ('reference_committed', 'candidate_committed')}
        for i in range(4):
            for track in ('reference', 'candidate'):
                arrays[f'{track}_window_{i}'] = result[track+'_windows'][i].detach().cpu().numpy().copy()
                prefix = result[track+'_prefix_history'][i]
                arrays[f'{track}_prefix_{i}'] = prefix['gt'].detach().cpu().numpy().copy()
                arrays[f'{track}_mask_{i}'] = prefix['outpainting_mask'].detach().cpu().numpy().copy()
            arrays[f'noise_initial_{i}'] = noises[i].initial.detach().cpu().numpy().copy()
            arrays[f'noise_prefix_{i}'] = noises[i].prefix.detach().cpu().numpy().copy()
        protection = _verify_arrays(arrays, np)
        gate.require(result['counts']['stage_protected_values'] == 4569600
                     and result['counts']['history_protected_values'] == protection['history_values_recomputed']
                     and result['counts']['committed_protected_values'] == protection['committed_values_recomputed'],
                     'Executor live protection counters must agree with archived support')
        gate.require(time.monotonic() < deadline_monotonic, 'Owner deadline expired before capture export')
        with (out/'capture_arrays_v1.npz').open('xb') as stream:
            np.savez(stream, **arrays)
        metadata.update(status='COMPLETE_ZERO_UPDATE_CAPTURE', arrays_binding=_file_binding(out/'capture_arrays_v1.npz'),
                        attempted_field_calls=calls.copy(), executor_counts=result['counts'],
                        recomputed_protection=protection, conditions_sha256=before_features,
                        noise_sha256=before_noises, residual_sha256=head_before,
                        temporary_hooks_removed=True, owner_resources_closed=None,
                        elapsed_seconds=time.monotonic()-start,
                        elapsed_scope='Capture function only, excludes parent construction/loading',
                        quality_admission='NOT_EVALUATED')
        gate.require(time.monotonic() < deadline_monotonic, 'Owner deadline expired during capture export')
        _save(out/'capture_manifest_v1.json', metadata)
        return metadata
    except BaseException as exc:
        _save(out/'capture_failure_v1.json', dict(status='CAPTURE_RUNTIME_STOP', origin=origin,
            error_type=type(exc).__name__, message=str(exc), attempted_field_calls=calls.copy(),
            optimizer_updates=0, backward_calls=0, metrics_produced=False,
            partial_outputs_are_not_scoreable=True))
        raise
    finally:
        for hook in hooks:
            hook.remove()


def _read_capture_arrays(path, np):
    expected = _expected_capture_arrays()
    gate.require(Path(path).stat().st_size <= 1 << 20, 'Capture archive limit is1MiB')
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        gate.require(len(members) == len(expected) and {v.filename for v in members} == {k+'.npy' for k in expected},
                     'Exactly34 unique capture arrays required')
        gate.require(sum(v.file_size for v in members) <= 1 << 20, 'Expanded capture limit is1MiB')
        for member in members:
            shape, kind = expected[member.filename[:-4]]
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                gate.require(version in ((1, 0), (2, 0)), 'Simple capture NPY header required')
                read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                actual, unused_fortran, dtype = read(stream)
                gate.require(actual == shape and dtype.kind == kind and dtype.itemsize == (4 if kind == 'f' else 1),
                             'Capture array header mismatch')
                gate.require(member.file_size-stream.tell() == math_product(shape)*dtype.itemsize, 'Capture payload length mismatch')
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def math_product(shape):
    value = 1
    for n in shape:
        value *= n
    return value


def score_zero_update_capture(capture_dir, labels_json, output_dir):
    """Fresh CPU-process entry. GT enters here only after capture completion.

    Does not claim a checkpoint SHA, eight optimizer steps, gradient validity,
    owner cleanup or resource peaks that this zero-update path did not observe.
    """
    from utils import c010_arm_screen_metrics as producer
    deps = producer._dependencies()
    np = deps['np']
    folder = Path(capture_dir)
    manifest = gate.read_json(folder/'capture_manifest_v1.json')
    gate.require(manifest.get('schema') == CAPTURE_SCHEMA and manifest.get('status') == 'COMPLETE_ZERO_UPDATE_CAPTURE',
                 'Only a complete zero-update capture is scoreable')
    gate.require(manifest.get('origin') in ('synthetic_fixture', 'prospective_capture'), 'Explicit capture provenance required')
    _identity(manifest.get('identity'))
    gate.require(type(manifest.get('optimizer_updates')) is int and manifest['optimizer_updates'] == 0
                 and manifest.get('endpoint_update') is None
                 and type(manifest.get('backward_calls')) is int and manifest['backward_calls'] == 0,
                 'This scorer cannot upgrade a zero-update capture to another endpoint')
    expected_counts = dict(reference=800, candidate=800, stage_protected_values=4569600,
                           committed_protected_values=10080, history_protected_values=10080)
    actual = manifest.get('executor_counts')
    calls = manifest.get('attempted_field_calls')
    gate.require(calls == dict(reference=800, candidate=800) and all(type(n) is int for n in calls.values()),
                 'Complete typed field counters required')
    gate.require(actual == expected_counts and all(type(n) is int for n in actual.values()),
                 'Complete live executor support counters required')
    gate.require(_file_binding(folder/'capture_arrays_v1.npz') == manifest['arrays_binding'], 'Capture array byte binding mismatch')
    labels = gate.read_json(labels_json)
    gate.require(labels.get('schema') == LABEL_SCHEMA and labels.get('identity') == manifest['identity'], 'Exact paired label identity required')
    gate.require(labels.get('origin') == manifest['origin'], 'Synthetic and prospective provenance cannot be merged')
    gate.require(set(labels) == {'schema', 'origin', 'identity', 'target', 'statistics', 'source'}, 'Explicit labels/statistics/skeleton only')
    arrays = _read_capture_arrays(folder/'capture_arrays_v1.npz', np)
    protection = _verify_arrays(arrays, np)
    gate.require(protection == manifest['recomputed_protection'], 'Archived protection readback mismatch')
    expected_noise = [dict(initial=arrays[f'noise_initial_{i}'], prefix=arrays[f'noise_prefix_{i}']) for i in range(4)]
    # Rebuild exactly the tensor feature-digest format for the exported noises,
    # without constructing a model or trusting a caller-supplied noise claim.
    noise_hashes = [{key: _numpy_hash(value) for key, value in row.items()} for row in expected_noise]
    actual_noise = hashlib.sha256(json.dumps(noise_hashes, sort_keys=True, separators=(',', ':')).encode('utf8')).hexdigest()
    gate.require(actual_noise == manifest['noise_sha256'], 'Archived noise identity mismatch')
    target = np.asarray(labels['target'])
    statistics = {key: np.asarray(value) for key, value in labels['statistics'].items()}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    metrics = {}
    for track in ('reference', 'candidate'):
        metrics[track] = producer.produce(arrays[track+'_committed'][0], target, statistics, labels['source'],
            conditions_sha256=manifest['conditions_sha256'], noise_sha256=manifest['noise_sha256'])
    case = dict(**manifest['identity'], endpoint_update=None,
                protected_values_equal=protection['protected_values_equal'],
                protected_coverage=dict(committed=protection['committed_values_recomputed'],
                    history=protection['history_values_recomputed'], stages=manifest['executor_counts']['stage_protected_values']),
                baseline=metrics['reference'], candidate=metrics['candidate'])
    payload = dict(schema=gate.SCHEMA, origin=('synthetic_fixture' if manifest['origin'] == 'synthetic_fixture' else 'prospective_run'),
        protocol_sha256=gate.PROTOCOL_SHA256, parent_checkpoint_sha256=None,
        precision='float32', motion_cache_id=None,
        expected_motion_cache_id=gate.load_protocol()['data']['motion_cache_id'],
        definition=dict(unit_kind='cold_start', dt_seconds=1/15, committed_frames=60,
            seams=[30, 40, 50], amplitude_block_frames=10,
            angular_convention='preceding_body_log_then_untransported_component_differences'),
        runtime=dict(optimizer_updates=0, endpoint_update=None, discarded_smoke_updates=0,
                     actual_full_field_calls_including_recompute=sum(manifest['attempted_field_calls'].values()),
                     candidate_full_history_gradient=False, resources_closed=None), cases=[case])
    result = gate.evaluate(payload, gate.load_protocol())
    gate.require(result['gate_decision'] == 'INCOMPLETE_OR_RUNTIME_STOP', 'Zero-update work must not pass the8-update screen')
    _save(out/'paired_metrics_v1.json', dict(origin=manifest['origin'], cases=[case], actual_case_count=1,
                                           actual_optimizer_updates=0, raw_capture_binding=manifest['arrays_binding']))
    _save(out/'non_admission_gate_input_v1.json', payload)
    _save(out/'non_admission_gate_result_v1.json', result)
    receipt = dict(status=('SYNTHETIC_ZERO_UPDATE_PIPELINE_ONLY' if manifest['origin'] == 'synthetic_fixture'
                          else 'ZERO_UPDATE_DIAGNOSTIC_NOT_QUALITY_ADMISSION'),
        origin=manifest['origin'], optimizer_updates=0, backward_calls=0,
        captured_field_calls=manifest['attempted_field_calls'], scoring_model_calls=0,
        protection=protection, strict_gate_decision=result['gate_decision'],
        non_admission_reasons=['Zero updates, not the fixed8-update endpoint',
                              'One case, not all16 development cases',
                              'No authenticated E9 checkpoint identity',
                              'No actual dataset-cache identity attestation',
                              'No gradient or owner-resource completion evidence'],
        parent_checkpoint_verified=False, actual_motion_cache_identity_verified=False,
        independent_confirmation=False, quality='NOT_EVALUATED',
        world_hand_coordination='NOT_ESTABLISHED', default_changed=False, training_enabled=False,
        label_binding=_file_binding(labels_json), capture_manifest_binding=_file_binding(folder/'capture_manifest_v1.json'),
        conditions_hash_independently_recomputed=False, noise_hash_independently_recomputed=True)
    _save(out/'pipeline_receipt_v1.json', receipt)
    return receipt


def _numpy_hash(array):
    header = json.dumps(dict(shape=list(array.shape), dtype=array.dtype.str), sort_keys=True).encode('ascii')
    return hashlib.sha256(header+array.tobytes(order='C')).hexdigest()


def main():
    parser = argparse.ArgumentParser(description='CPU score one completed zero-update capture; no model loading')
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = score_zero_update_capture(args.capture, args.labels, args.out)
    print(json.dumps(dict(status=result['status'], gate_decision=result['strict_gate_decision'], updates=0)))


if __name__ == '__main__':
    main()
