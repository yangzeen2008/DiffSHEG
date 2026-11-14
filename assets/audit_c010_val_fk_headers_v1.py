"""Bind five previously exposed val chains to their BVH hierarchy only.

Standard library only. Unbuffered BVH reads stop at MOTION, before frame
counts, timestamps or frame values. Never open a cache/NPZ/weight payload.
"""
import ast
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_val_fk_source_metadata_CPU_20261102'
VAL = ROOT / 'data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/val'
MAP = ROOT / 'paper-workbench/records/2026-09-25-val-source-index-map.json'
STARTS = (0, 1000, 2000, 3000, 4000)


def require(value, message):
    if not value:
        raise ValueError(message)


def binding(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(name, value):
    with (OUT / name).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def expanded(name):
    if not name.startswith(('R', 'L')):
        return name
    side = 'Right' if name[0] == 'R' else 'Left'
    suffix = name[1:]
    if suffix.startswith('Hand') and suffix != 'Hand':
        return side + 'Hand' + dict(M='Middle', R='Ring', P='Pinky', I='Index', T='Thumb')[suffix[4]] + suffix[5:]
    return side + dict(Arm1='ForeArm').get(suffix, suffix)


def header_only(path, channels, names):
    nodes, stack, pending, count = [], [], None, 0
    header = bytearray()
    before = path.stat()
    # buffering=0 prevents a buffered reader from fetching later motion bytes.
    with path.open('rb', buffering=0) as stream:
        while True:
            line = stream.readline(4097)
            require(line and len(line) <= 4096 and len(header) + len(line) <= 1 << 20,
                    'Missing or oversized hierarchy')
            header.extend(line)
            words = line.decode('utf-8').strip().split()
            if words == ['MOTION']:
                require(stream.tell() == len(header), 'Read endpoint differs from header length')
                break
            if not words or words == ['HIERARCHY']:
                continue
            if words[0] in ('ROOT', 'JOINT') or words == ['End', 'Site']:
                require(pending is None and len(nodes) < 256, 'Invalid node declaration')
                pending = len(nodes)
                require((not nodes and words[0] == 'ROOT') or (nodes and stack and words[0] != 'ROOT'),
                        'Single parented hierarchy required')
                nodes.append(dict(name=words[1] if words[0] != 'End' else 'end_' + str(pending),
                                  parent=stack[-1] if stack else -1, offset=None, channels=[]))
            elif words == ['{']:
                require(pending is not None, 'Missing node before brace')
                stack.append(pending)
                pending = None
            elif words == ['}']:
                require(stack and pending is None, 'Unbalanced close brace')
                stack.pop()
            elif words[0] == 'OFFSET':
                require(stack and len(words) == 4 and nodes[stack[-1]]['offset'] is None, 'Invalid offset')
                offset = [float(v) for v in words[1:]]
                require(all(math.isfinite(v) for v in offset), 'Nonfinite offset')
                nodes[stack[-1]]['offset'] = offset
            elif words[0] == 'CHANNELS':
                require(stack and int(words[1]) == len(words[2:]) and not nodes[stack[-1]]['channels'],
                        'Invalid channel declaration')
                nodes[stack[-1]]['channels'] = list(zip(words[2:], range(count, count + len(words[2:]))))
                count += len(words[2:])
            else:
                raise ValueError('Unexpected hierarchy token: ' + words[0])
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'BVH changed while reading')
    require(not stack and pending is None and count == 228 and 47 <= len(nodes) <= 256, 'Incomplete hierarchy')
    require(len({n['name'] for n in nodes}) == len(nodes) and all(n['offset'] is not None for n in nodes),
            'Unique named nodes and offsets required')
    mapped = []
    for j, name in enumerate(names):
        triple = list(channels[3*j:3*j+3])
        matches = [i for i, n in enumerate(nodes) if [v[1] for v in n['channels']] == triple]
        require(len(matches) == 1 and matches[0] > 0, 'Unique non-root canonical mapping required')
        node = nodes[matches[0]]
        require(node['name'] in (name, expanded(name)), 'Canonical name mismatch: ' + name)
        require([v[0] for v in node['channels']] == ['Xrotation', 'Yrotation', 'Zrotation'], 'XYZ triplet required')
        mapped.append(matches[0])
    require(len(set(mapped)) == 47, 'Distinct canonical nodes required')
    source = dict(nodes=nodes, joint_nodes=mapped, model_joint_order=list(names),
                  offset_unit='centimeter', root_policy='fixed_zero_unmodeled_identity')
    return source, bytes(header), dict(path=str(path), file_bytes=before.st_size, mtime_ns=before.st_mtime_ns,
                                      header_bytes=len(header), header_sha256=hashlib.sha256(header).hexdigest(),
                                      whole_BVH_hashed=False, motion_rows_read=0, unbuffered=True)


def main():
    require(not OUT.exists(), 'Exclusive output required; no automatic rerun')
    motion_path = VAL / 'bvh_rot_cache_len34_stride10/motion_manifest.json'
    temporal_path = VAL / 'temporal_alignment_manifest.json'
    log_path = ROOT / 'logs/build_beat_4english_15_141_sync_v3_principal_v4.log'
    mapping, motion, temporal = read(MAP), read(motion_path), read(temporal_path)
    require(mapping['status'] == 'GT_SOURCE_MAP_VERIFIED', 'Existing verified mapping required')
    require(mapping['cache_id'] == motion['cache_id'] == '95337d7cf22c4b16b4a7c3906ad40658', 'Val cache ID')
    require(mapping['temporal_manifest_id'] == temporal['manifest_id'] == motion['temporal_manifest_id'], 'Temporal identity')
    require(motion['sample_count'] == 4609 and motion['pose_length'] == 34 and motion['stride'] == 10, 'Window contract')
    for key, path in [('motion_manifest', motion_path), ('temporal_manifest', temporal_path), ('build_log', log_path)]:
        require(binding(path)['sha256'] == mapping['input_sha256'][key], 'Historical metadata changed: ' + key)
    layout_path = ROOT / 'datasets/beat_bvh_layout.py'
    require(binding(layout_path)['sha256'] == '3c25fdb70704be3246392311ff484688bd512c425d0ef49b74b6a98e8a6afc79', 'Canonical layout changed')
    literals = {}
    wanted = ('CANONICAL_SPINE_NECK_141_CHANNELS', 'CANONICAL_SPINE_NECK_141_JOINTS', 'CANONICAL_SPINE_NECK_141_LAYOUT_ID')
    for node in ast.parse(layout_path.read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    literals[target.id] = ast.literal_eval(node.value)
    channels, names = (literals[wanted[i]] for i in (0, 1))
    require(len(channels) == len(set(channels)) == 141 and len(names) == 47, 'Canonical dimensions')
    require(motion['gesture_layout'] == temporal['gesture_layout'] == literals[wanted[2]], 'Canonical layout identity')
    prior = read(ROOT / 'logs/c010_auxiliary_bundle_prepare_CPU_20261102/final_handoff_v1.json')
    for old in prior['protected_unchanged']:
        require(binding(old['path']) == old, 'Protected evidence changed')
    OUT.mkdir()
    rows = []
    for start in STARTS:
        matches = [c for c in mapping['clips'] if c['first_index'] <= start and start + 4 <= c['end_index_exclusive']]
        require(len(matches) == 1, 'Chain crosses source boundary')
        clip = matches[0]
        matches = [c for c in temporal['clips'] if c['clip'] == clip['clip']]
        require(len(matches) == 1, 'Unique temporal source required')
        source_path = (ROOT / matches[0]['source']['motion_path']).resolve()
        expected = ROOT / 'data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1' / str(clip['speaker_id'] + 1) / (clip['clip'] + '.bvh')
        require(source_path == expected.resolve(), 'Explicit manifest source/speaker path correspondence')
        source, header, receipt = header_only(source_path, channels, names)
        file_name = 'source_{:05d}_v1.json'.format(start)
        save(file_name, source)
        with (OUT / 'header_{:05d}_v1.bvh-header'.format(start)).open('xb') as stream:
            stream.write(header)
        offset_fingerprint = hashlib.sha256(json.dumps(source, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        rows.append(dict(start=start, source_key='val_chain_{:05d}'.format(start), clip=clip['clip'],
                         speaker_bank_id=clip['speaker_id'], cache_window_range=[clip['first_index'], clip['end_index_exclusive']],
                         window_indices=list(range(start, start+4)), source_frame_start_15fps=10*(start-clip['first_index']),
                         cold_committed_frames=60, window_union_frames=64,
                         source_binding=binding(OUT/file_name), bvh_header=receipt, node_count=len(source['nodes']),
                         modeled_joints=len(source['joint_nodes']), source_semantic_sha256=offset_fingerprint,
                         cases=['val_chain_{:05d}_seed_{}'.format(start, seed) for seed in (1234, 4321)]))
    inputs = [MAP, motion_path, temporal_path, log_path, layout_path,
              ROOT/'assets/verify_validation_source_map.py', ROOT/'utils/c010_arm_opened_bank_adapter.py',
              ROOT/'utils/c010_arm_screen_metrics.py', ROOT/'assets/localize_c010_reported_motion_v1.py', Path(__file__)]
    save('result_v1.json', dict(status='VAL_FIVE_SOURCE_HIERARCHIES_BOUND_METADATA_ONLY', cache_id=motion['cache_id'],
         source_count=5, speaker_count=len({r['speaker_bank_id'] for r in rows}), cases=10, sources=rows,
         distinct_raw_headers=len({r['bvh_header']['header_sha256'] for r in rows}),
         distinct_source_semantics=len({r['source_semantic_sha256'] for r in rows}), input_bindings=[binding(p) for p in inputs],
         protected_unchanged=prior['protected_unchanged'],
         provenance='Reuse historical GT_SOURCE_MAP_VERIFIED only after its three metadata hashes match; no LMDB recheck.',
         FK_policy='Existing diagnostic FK: fixed zero root and identity unmodeled rotations, same per-source skeleton for prediction and GT.',
         units='centimeter is the retained existing scorer convention; BVH hierarchy syntax does not independently certify physical units.',
         limits=['Current headers have no historical whole-BVH byte certificate.',
                 'No actual val arrays or overlap continuity were rechecked.',
                 'A hierarchy is not a real-world root trajectory or full unmodeled pose.',
                 'No original train skeleton borrowed; each val source has its own artifact.'],
         actual=dict(BVH_headers_read=5, motion_rows_read=0, real_label_payload_reads=0, weight_payload_reads=0,
                     model_calls=0, parameter_VJPs=0, synthetic_VJPs=0, training_updates=0, new_quality_scores=0),
         real_val_arrays_checked=False, real_state_or_RNG_authenticated=False, runtime_adapter_implemented=False,
         execution_ready=False, training_authorized=False, new_repair_admitted=False, queue_created=False))
    for old in prior['protected_unchanged']:
        require(binding(old['path']) == old, 'Protected evidence changed after audit')
    print(json.dumps(dict(status='VAL_FIVE_SOURCE_HIERARCHIES_BOUND_METADATA_ONLY',
                         rows=[{k:r[k] for k in ('start', 'clip', 'node_count', 'source_frame_start_15fps')} for r in rows],
                         distinct_source_semantics=len({r['source_semantic_sha256'] for r in rows})), ensure_ascii=False))


if __name__ == '__main__':
    main()
