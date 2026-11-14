"""CPU-only metric producer for explicitly supplied60-frame paired motion.

Reuses the original physical/native173 functions and the existing diagnostic FK
function. It neither generates motion nor constructs runtime/gradient/isolation
receipts. Fixed-root, identity-unmodelled-joint FK is the existing diagnostic
convention, not a measurement of real world root motion or contact semantics.
"""
from __future__ import annotations

import argparse
import ast
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))
from utils import c010_arm_screen_gate as gate

SEAMS = (30, 40, 50)
DT = 1/15
STATS = ('aa_mean', 'aa_std', 'face_mean', 'face_std')
FROZEN_MATH = {
    'utils/rollout_objectives.py': '0767097d742430bb0723ee1a25cb34e27edac1114a91ec21c7d9fb0558ccf3c5',
    'datasets/rotation_converter.py': '282b2e40f4895c318a15e9b66a2807485044b50d4e094748b4c18332683c072c',
    'datasets/beat_bvh_layout.py': '3c25fdb70704be3246392311ff484688bd512c425d0ef49b74b6a98e8a6afc79',
    'utils/deployment_contract.py': 'b0403e496b9ca6cc42a16226398a6328d240ec122cdd735f658c222c195df453',
    'assets/experimental_rollout_pair_quality_v1.py': '128c3e458b32a8bd3b08783a703d3b9fb94b5d48d3fcbf3a60aa43f5730fda64',
    'assets/localize_c010_reported_motion_v1.py': '9a3a5b6470a737c18b58d586218aa5677f01eb2020bd2bce837407bac1ae11f7',
    'assets/e580_paired_recipe_methods_v1.py': 'd9890b8d95999c997977956374fa9e8a76783ffff2df8ef3db4453f5be7d31ac',
}


@lru_cache(maxsize=1)
def _dependencies():
    for path, expected in FROZEN_MATH.items():
        gate.require(hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == expected,
                     'Frozen metric source changed: '+path)
    # Run in a dedicated CPU scorer, avoiding datasets.__init__ (dataloaders).
    if 'datasets' not in sys.modules:
        from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
        route_dataset_leaves()
    gate.require(not any(n.split('.')[0] in ('models', 'trainers') for n in sys.modules),
                 'Dedicated scoring process required; no model/trainer imports')
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS
    from utils.rollout_objectives import (
        compute_rollout_objectives, _physical, _temporal, _groups, rollout_support, _rotation_log,
    )
    from assets.experimental_rollout_pair_quality_v1 import profile
    gate.require(not torch.cuda.is_initialized(), 'CPU scorer must not initialize CUDA')
    torch.set_num_threads(1)
    # Extract only the established fk function and its coordinate-basis constant.
    path = ROOT/'assets/localize_c010_reported_motion_v1.py'
    tree = ast.parse(path.read_text('utf8'), filename=str(path))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'fk'
            or isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'C' for t in n.targets)]
    gate.require(len(keep) == 2, 'Existing FK function and basis required')
    namespace = dict(np=np, Rotation=Rotation)
    exec(compile(ast.fix_missing_locations(ast.Module(body=keep, type_ignores=[])), str(path), 'exec'), namespace)
    return dict(np=np, torch=torch, Rotation=Rotation, names=CANONICAL_SPINE_NECK_141_JOINTS,
                compute=compute_rollout_objectives, physical=_physical, temporal=_temporal,
                groups=_groups, support=rollout_support, rotation_log=_rotation_log,
                profile=profile, fk=namespace['fk'])


def _array(value, shape, label, np):
    array = np.asarray(value)
    gate.require(array.shape == shape and array.dtype.kind == 'f'
                 and array.dtype.itemsize in (4, 8) and np.isfinite(array).all(),
                 f'Finite floating array with shape{shape} required: {label}')
    return np.array(array, dtype=np.float64, copy=True, order='C')


def _array_sha(array):
    # Canonical semantic array digest, not the original NPZ file digest.
    header = json.dumps(dict(shape=list(array.shape), dtype='float64-le'), sort_keys=True).encode('ascii')
    return hashlib.sha256(header+array.astype('<f8', copy=False).tobytes(order='C')).hexdigest()


def _source(source, names, np):
    gate.require(isinstance(source, dict) and source.get('offset_unit') == 'centimeter'
                 and source.get('root_policy') == 'fixed_zero_unmodeled_identity',
                 'Explicit existing diagnostic FK units/root policy required')
    gate.require(source.get('model_joint_order') == list(names), 'Canonical47 joint mapping required')
    nodes, joint_nodes = source.get('nodes'), source.get('joint_nodes')
    gate.require(isinstance(nodes, list) and 47 <= len(nodes) <= 256, 'Full bounded skeleton required')
    gate.require(isinstance(joint_nodes, list) and len(joint_nodes) == 47
                 and all(type(i) is int and 0 < i < len(nodes) for i in joint_nodes)
                 and len(set(joint_nodes)) == 47, '47 distinct non-root mapped nodes required')
    labels = set()
    for i, node in enumerate(nodes):
        gate.require(isinstance(node, dict) and isinstance(node.get('name'), str)
                     and node['name'] not in labels, 'Unique named skeleton nodes required')
        labels.add(node['name'])
        parent = node.get('parent')
        gate.require(type(parent) is int and ((i == 0 and parent == -1) or (i > 0 and 0 <= parent < i)),
                     'One root and topologically ordered skeleton required')
        offset = np.asarray(node.get('offset'))
        gate.require(offset.shape == (3,) and offset.dtype.kind in ('i', 'u', 'f')
                     and np.isfinite(offset).all(), 'Finite three-coordinate skeleton offset required')
    for canonical, node in zip(names, joint_nodes):
        if canonical.startswith(('R', 'L')):
            side = 'Right' if canonical[0] == 'R' else 'Left'
            suffix = canonical[1:]
            if suffix.startswith('Hand') and suffix != 'Hand':
                finger = dict(M='Middle', R='Ring', P='Pinky', I='Index', T='Thumb')[suffix[4]]
                expanded = side+'Hand'+finger+suffix[5:]
            else:
                expanded = side+dict(Arm1='ForeArm').get(suffix, suffix)
        else:
            expanded = canonical
        gate.require(nodes[node]['name'] in (canonical, expanded), 'Mapped joint name/order mismatch: '+canonical)
    return source


def _world_errors(aa, gt_aa, source, deps):
    np = deps['np']
    positions = deps['fk'](aa, source)[2]
    target_positions = deps['fk'](gt_aa, source)[2]
    result = {}
    for hand, canonical in (('LeftHand', 'LHand'), ('RightHand', 'RHand')):
        node = source['joint_nodes'][deps['names'].index(canonical)]
        p, t = positions[:, node], target_positions[:, node]
        # Pose support uses the first committed frame at each actual boundary.
        for region in gate.REGIONS:
            mask = deps['support']('cold_start', 0)['masks'][region].numpy()
            result[f'position_RMS_error_cm/{region}/{hand}'] = float(np.sqrt(
                np.square(p[mask]-t[mask]).sum(-1).mean())*100)
        for order, field in ((1, 'speed_RMS_absolute_GT_error_m_s'),
                             (2, 'acceleration_RMS_absolute_GT_error_m_s2'),
                             (3, 'jerk_RMS_absolute_GT_error_m_s3')):
            pred = np.diff(p, n=order, axis=0)/DT**order
            truth = np.diff(t, n=order, axis=0)/DT**order
            for region in gate.REGIONS:
                mask = deps['support']('cold_start', order)['masks'][region].numpy()
                a = float(np.sqrt(np.square(pred[mask]).sum(-1).mean()))
                b = float(np.sqrt(np.square(truth[mask]).sum(-1).mean()))
                result[f'{field}/{region}/{hand}'] = abs(a-b)
        # Preserve the earlier supplementary unique unordered-pair convention.
        # This differs intentionally from native173's ordered/self-inclusive SO3 pairs.
        for span in gate.BLOCKS + ('0:60',):
            start, stop = map(int, span.split(':'))
            i, j = np.triu_indices(stop-start, 1)
            pd = np.linalg.norm(p[start+i]-p[start+j], axis=-1)*100
            td = np.linalg.norm(t[start+i]-t[start+j], axis=-1)*100
            result[f'pairwise_RMS_absolute_GT_error_cm/{span}/{hand}'] = abs(
                float(np.sqrt(np.square(pd).mean()))-float(np.sqrt(np.square(td).mean())))
            result[f'max_pairwise_absolute_GT_error_cm/{span}/{hand}'] = abs(float(pd.max())-float(td.max()))
    return gate.numeric_profile(result, gate.world_fields(), 'world_hand_errors')


def produce(prediction, target, statistics, source, *, conditions_sha256, noise_sha256):
    """Produce one metric record from arrays, never a whole-run PASS receipt.

    Caller provides genuine normalized outputs/labels and their bound skeleton.
    Imported original metrics use Float64 CPU scoring, regardless of capture
    Float32 dtype; this does not change model/training precision.
    """
    deps = _dependencies()
    np, torch = deps['np'], deps['torch']
    gate.digest(conditions_sha256, 'conditions'); gate.digest(noise_sha256, 'noise')
    p = _array(prediction, (60, 192), 'prediction', np)
    t = _array(target, (60, 192), 'target', np)
    gate.require(isinstance(statistics, dict) and set(statistics) == set(STATS), 'Four bound statistics required')
    stats = {key: _array(statistics[key], (141 if key.startswith('aa_') else 51,), key, np)
             for key in STATS}
    gate.require((stats['aa_std'] >= 0).all() and (stats['face_std'] > 0).all(), 'Valid normalization scales required')
    source = _source(source, deps['names'], np)
    source_hash = hashlib.sha256(json.dumps(source, sort_keys=True, separators=(',', ':'),
                                          allow_nan=False).encode('utf8')).hexdigest()
    stats_hash = hashlib.sha256(''.join(_array_sha(stats[key]) for key in STATS).encode('ascii')).hexdigest()
    # Bind labels to their scales and FK definition too, not merely normalized
    # numbers that could be interpreted with different statistics or skeletons.
    target_hash = hashlib.sha256((_array_sha(t)+stats_hash+source_hash).encode('ascii')).hexdigest()
    normalized_stats = dict(mean_axis_angle=stats['aa_mean'], std_axis_angle=stats['aa_std'],
                            face_mean=stats['face_mean'], face_std=stats['face_std'])
    with torch.no_grad():
        pt, tt = torch.from_numpy(p[None]), torch.from_numpy(t[None])
        full = deps['compute'](pt, tt, unit_kind='cold_start', dt=DT, amplitude_block_frames=10,
                               **normalized_stats)
        native = gate.numeric_profile(deps['profile'](full['metrics']), gate.native_fields(), 'native173')
        rp, fp = deps['physical'](pt, **normalized_stats)
        rt, ft = deps['physical'](tt, **normalized_stats)
        ag, af = deps['temporal'](rp, fp, DT)
        tg, tf = deps['temporal'](rt, ft, DT)
        gestures, faces = deps['groups'](deps['names'])
        self_motion = {}
        for family, pred_terms, gt_terms, groups in (
                ('gesture', ag, tg, gestures), ('face', af[1:], tf[1:], faces)):
            for order, (pred, truth) in enumerate(zip(pred_terms, gt_terms), 1):
                for region, mask in deps['support']('cold_start', order)['masks'].items():
                    for group, ids in groups.items():
                        u, v = pred[:, mask][:, :, ids], truth[:, mask][:, :, ids]
                        reduction = lambda x: x.square().sum(-1).mean() if family == 'gesture' else x.square().mean()
                        key = f'{family}_{("velocity", "acceleration", "jerk")[order-1]}/{region}/{group}'
                        self_motion[key] = dict(prediction_energy=float(reduction(u)), target_energy=float(reduction(v)))
        # Form full-sequence derivative errors, then partition by destination
        # frame. The later segment keeps the cross-frame30 derivative stencil.
        errors = [deps['rotation_log'](rp.transpose(-1, -2) @ rt).square().sum(-1)]
        errors += [(a-b).square().sum(-1) for a, b in zip(ag, tg)]
        errors += [(a-b).square() for a, b in zip(af, tf)]
        segments, supports = {}, {}
        components = gate.GESTURE_COMPONENTS + gate.FACE_COMPONENTS
        for i, (component, error) in enumerate(zip(components, errors)):
            endpoints = np.arange(i % 4, 60)
            groups = gestures if i < 4 else faces
            supports[component] = {}
            for label, mask in (('first_0:30', endpoints < 30), ('later_30:60', endpoints >= 30)):
                supports[component][label] = endpoints[mask].tolist()
                for group, ids in groups.items():
                    segments[f'{component}/{label}/{group}'] = float(error[:, mask][:, :, ids].mean())
        segments = gate.numeric_profile(segments, gate.segment_fields(), 'segment_errors')
    physical_p = (p[:, :141]*np.maximum(stats['aa_std'], .01)+stats['aa_mean']).reshape(60, 47, 3)
    physical_t = (t[:, :141]*np.maximum(stats['aa_std'], .01)+stats['aa_mean']).reshape(60, 47, 3)
    world = _world_errors(physical_p, physical_t, source, deps)
    gate.require(set(self_motion) == gate.self_fields(), 'Complete72 self-motion fields required')
    for name, energies in self_motion.items():
        for kind, value in energies.items():
            gate.number(value, name+'/'+kind)
    gate.require(not torch.cuda.is_initialized() and not any(
        n.split('.')[0] in ('models', 'trainers') for n in sys.modules), 'CPU-only scorer boundary')
    return dict(native173=native, self_motion=self_motion, segment_errors=segments,
                world_hand_errors=world, target_sha256=target_hash, capture_sha256=_array_sha(p),
                conditions_sha256=conditions_sha256, noise_sha256=noise_sha256,
                measurement_definition=dict(schema='c010_arm_motion_metrics_v1', fps=15,
                    unique_committed_frames=60, segment_derivative_endpoints=supports,
                    world_root_policy='fixed_zero_unmodeled_identity', skeleton_offset_unit='centimeter',
                    world_amplitude_pair_policy='unique_unordered_without_self',
                    native_SO3_amplitude_pair_policy='ordered_including_self',
                    source_metadata_sha256=source_hash, statistics_sha256=stats_hash,
                    target_digest_binds_normalized_labels_statistics_skeleton=True,
                    world_metrics_do_not_cover_finger_landmarks_orientation_or_contact=True,
                    capture_digest_is_canonical_array_not_file=True))


def _load_bundle(path, np):
    import zipfile
    expected = {'prediction', 'target', *STATS}
    with zipfile.ZipFile(path) as compressed:
        members = compressed.infolist()
        gate.require(len(members) == len(expected) and {i.filename for i in members} == {n+'.npy' for n in expected},
                     'Exactly six unique selected NPY entries required')
        gate.require(sum(item.file_size for item in members) <= 1 << 20, 'Expanded arrays exceed1MiB')
        for item in members:
            name = item.filename[:-4]
            shape = (60, 192) if name in ('prediction', 'target') else (141 if name.startswith('aa_') else 51,)
            with compressed.open(item) as stream:
                version = np.lib.format.read_magic(stream)
                gate.require(version in ((1, 0), (2, 0)), 'Simple NPY header required')
                reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                actual_shape, unused_fortran, dtype = reader(stream)
                gate.require(actual_shape == shape and dtype.kind == 'f' and dtype.itemsize in (4, 8),
                             'Declared NPY shape and dtype mismatch: '+name)
                gate.require(item.file_size-stream.tell() == math_product(shape)*dtype.itemsize,
                             'Declared NPY payload length mismatch')
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def math_product(values):
    result = 1
    for value in values:
        result *= value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    gate.require(args.bundle.suffix.lower() == '.npz' and args.metadata.suffix.lower() == args.out.suffix.lower() == '.json',
                 'Explicit NPZ arrays and JSON metadata/output required')
    gate.require(not args.out.exists(), 'Exclusive new output required')
    gate.require(args.bundle.stat().st_size <= 1 << 20, 'Selected single-case bundle limit is1MiB')
    metadata = gate.read_json(args.metadata)
    gate.require(metadata.get('origin') in ('synthetic_fixture', 'prospective_capture'), 'Explicit data origin required')
    deps = _dependencies()
    arrays = _load_bundle(args.bundle, deps['np'])
    result = produce(arrays['prediction'], arrays['target'], {key: arrays[key] for key in STATS},
                     metadata['source'], conditions_sha256=metadata['conditions_sha256'],
                     noise_sha256=metadata['noise_sha256'])
    packet = dict(status=('SYNTHETIC_METRICS_ONLY' if metadata['origin'] == 'synthetic_fixture'
                          else 'OFFLINE_CAPTURE_METRICS_NOT_QUALITY_PASS'),
                  origin=metadata['origin'], metrics=result, model_calls=0, optimizer_updates=0,
                  runtime_and_protection_receipts_created=False, quality_admission='NOT_EVALUATED',
                  input_bundle_sha256=hashlib.sha256(args.bundle.read_bytes()).hexdigest(),
                  metadata_sha256=hashlib.sha256(args.metadata.read_bytes()).hexdigest(),
                  frozen_math_bindings=FROZEN_MATH)
    with args.out.open('x', encoding='utf8') as stream:
        json.dump(packet, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(dict(status=packet['status'], native_fields=len(result['native173']),
                          self_motion_fields=len(result['self_motion']), world_fields=len(result['world_hand_errors']))))


if __name__ == '__main__':
    # Support direct invocation while keeping import side effects framework-free.
    main()
