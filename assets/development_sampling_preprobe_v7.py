"""E183 raw QPC staged metadata gate for one owned cold 200-call probe.

This gate deliberately has no source_cost prerequisite. Target, independent
CPU stop evidence and their review must precede the cost observation. A PASS
is metadata permission only: current checkpoint/encoder verification and a
trusted owned worker remain necessary. No arrays, model imports or processes.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import development_sampling_admission_v7 as gate

SCHEMA = 'development_sampling_preprobe_request_v2'
BUNDLE_SCHEMA = 'development_sampling_preprobe_bundle_v2'
REVIEW_SCHEMA = 'development_sampling_preprobe_independent_review_v2'
MATERIAL_SCHEMA = 'development_sampling_model_material_preparation_v1'
KINDS = ('target', 'owned_stop_wall', 'owned_stop_rss')
OUTCOME_PHASES = (*KINDS, 'preprobe_review')
PROOF_PATHS = {kind: gate.PROOF_PATHS[kind] for kind in KINDS}
REVIEW_PATH = gate.PROOF_ROOT + '/preprobe_review.json'
MATERIAL_PATH = gate.PROOF_ROOT + '/model_material_preparation.json'
REQUEST_PATH = gate.PROOF_ROOT + '/preprobe_request.json'
SELF_REL = 'assets/development_sampling_preprobe_v7.py'
PRODUCERS = {kind: gate.PRODUCERS[kind] for kind in KINDS}
PRODUCERS['independent_review'] = gate.PRODUCERS['independent_review']
PRODUCERS['source_cost'] = gate.PRODUCERS['source_cost']
LEGACY_PROTOCOL = dict(path='bvh_output/official_diffsheg/e9_single_window_cost_probe_v2/protocol.json',
    bytes=37837, sha256='de75665544ad885f71abc35b6162ff2d1fa7ba775695fdd99ce475083acf63bc')
CONFIG = dict(path='bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1/config.json',
    bytes=7033, sha256='6e908f185973bf23be2fb21c8ed90970ef1c53be44fab7bcb2c9bdf8ce0e8011')
CHECKPOINT = dict(path='checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar',
    bytes=1878148394, sha256=gate.EXPECTED_CHECKPOINT)
MODEL_SOURCE_HASHES = {
    'models/__init__.py': 'd99327b6d0c3a5ce697674a35635091e55bca18d8d4c5a8d4c3bc3a4e090e034',
    'models/transformer.py': '71523cfd8e7fcfdb2ca9331a5b4905f3598cf76ff33fdcddd14974a07a50f0df',
    'models/flow_matching.py': '984d866307318913b2e319e5eb70c2544ba08f8e926ea342eaf11404c07bfe7e',
    'datasets/__init__.py': '155a3a32ecebd535fbb24bc28dcf9d072d8491706b1444e8c37150c4bd59b232',
    'datasets/rotation_converter.py': '282b2e40f4895c318a15e9b66a2807485044b50d4e094748b4c18332683c072c',
    'utils/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    'utils/motion_metrics.py': '4df7373312791f69589a65c8a0e624f856654e6121f7db12ce8c983e6536e74f',
    'utils/rotation_repair.py': '3d9435c688b9834ecca4a2eacd8b77f8735e627bd0e65f49fbea2b1a78bfa9be',
    'utils/prefix_conditioning.py': '44bcc838bfba4ea8944141ae05a1989a5688e422cf36a071e8e3025123697d57',
}
SCOPE = dict(execution_ready=False, real_backend_admitted=False, model_material_current_verified=False,
    gpu_entry_connected=False, full_sampling_completion_proven=False, full_reference_admitted=False,
    full_timing_admitted=False, training_authorized=False, optimizer_updates=0, sealed_holdout_read=False,
    automatic_retries=0, budget_extension=False, default_promotion_authorized=False,
    new_generated_quality_evaluated=False)


def material_template():
    """Historical identity metadata; no checkpoint/config is opened or hashed."""
    return dict(schema=MATERIAL_SCHEMA, fixture_only=False, identity_source_protocol=copy.deepcopy(LEGACY_PROTOCOL),
        config=copy.deepcopy(CONFIG), checkpoint=copy.deepcopy(CHECKPOINT),
        expected_encoder_sha256=gate.EXPECTED_ENCODER, model_source_hashes=copy.deepcopy(MODEL_SOURCE_HASHES),
        checkpoint_bytes_current_verified=False, encoder_current_verified=False, model_imported=False,
        requires_worker_material_recheck=True)


def material_shape(value, *, fixture_only):
    expected = material_template(); expected['fixture_only'] = fixture_only
    gate.require(gate.exact(value, expected), 'Fixed historical material metadata; worker verification still pending')


def current_material(root=ROOT, *, guard=None):
    """Hash only safe small producer/model SOURCE text and old protocol JSON."""
    gate.verify_binding(LEGACY_PROTOCOL, root, maximum=gate.MAX_METADATA_BYTES,guard=guard)
    prior = gate.strict_json(gate.confined(LEGACY_PROTOCOL['path'], root),guard=guard)
    backend = prior['backend_identity_protocol']
    gate.require(gate.exact(backend['inputs']['config'], CONFIG)
        and gate.exact(backend['inputs']['checkpoint'], CHECKPOINT)
        and backend['historical_identity']['encoder_state_sha256'] == gate.EXPECTED_ENCODER,
        'Frozen legacy identity metadata differs')
    bindings = {}
    for rel, expected in MODEL_SOURCE_HASHES.items():
        gate.require(prior['source_hashes'].get(rel) == expected
            and backend['source_hashes'].get(rel) == expected, 'Frozen model source whitelist differs')
        path = gate.confined(rel, root)
        gate.require(path.is_file() and path.stat().st_size <= gate.MAX_METADATA_BYTES, 'Bounded current model SOURCE only')
        item = gate.binding(path, root,guard=guard)
        gate.require(item['sha256'] == expected, 'Current model SOURCE drift: ' + rel)
        bindings[rel] = item  # __init__.py can correctly have zero bytes.
    gate.verify_binding(LEGACY_PROTOCOL, root, maximum=gate.MAX_METADATA_BYTES,guard=guard)
    return material_template(), bindings


def make_preprobe_request(root=ROOT, *, guard=None):
    context = gate.load_context(root,guard=guard)
    material, model_bindings = current_material(root,guard=guard)
    producers = {key: gate.metadata_binding(rel, root,guard=guard) for key, rel in PRODUCERS.items()}
    return dict(schema=SCHEMA, experiment='E-183', context=context, material=material,
        material_path=MATERIAL_PATH, material_binding=gate.metadata_binding(MATERIAL_PATH, root,guard=guard),
        model_source_bindings=model_bindings, proof_paths=copy.deepcopy(PROOF_PATHS), review_path=REVIEW_PATH,
        producer_bindings=producers, preprobe_binding=gate.metadata_binding(SELF_REL, root,guard=guard),
        admission_verifier_binding=gate.metadata_binding(gate.VERIFIER_REL, root,guard=guard),
        ttl_seconds=gate.TTL_SECONDS, scope=copy.deepcopy(SCOPE))


def validate_request(request, root=ROOT, *, guard=None):
    value = gate.strict_json(request,guard=guard) if not isinstance(request, dict) else request
    gate.json_value(value)
    gate.keys(value, ('schema','experiment','context','material','material_path','material_binding',
        'model_source_bindings','proof_paths','review_path','producer_bindings','preprobe_binding',
        'admission_verifier_binding','ttl_seconds','scope'), 'Exact preprobe request')
    gate.require(value['schema'] == SCHEMA and value['experiment'] == 'E-183'
        and type(value['ttl_seconds']) is int and value['ttl_seconds'] == gate.TTL_SECONDS
        and gate.exact(value['scope'], SCOPE), 'Closed limited preprobe request')
    gate.require(gate.exact(value, make_preprobe_request(root,guard=guard)), 'Current context/material/source metadata changed')
    material_shape(value['material'], fixture_only=False)
    gate.require(gate.exact(gate.strict_json(gate.confined(MATERIAL_PATH, root),guard=guard), value['material']),
        'Historical material preparation file differs')
    return value


def validate_preprobe_bundle(bundle, context, *, now_epoch):
    """Pure CPU structural control; it never returns an execution capability."""
    gate.json_value(bundle); gate.context_shape(context); gate.number(now_epoch, 1)
    gate.keys(bundle, ('schema','fixture_only','context_nonce','proofs','independent_review','material'), 'Exact staged bundle')
    gate.require(bundle['schema'] == BUNDLE_SCHEMA and type(bundle['fixture_only']) is bool, 'Staged schema/fixture marker')
    gate.require(type(bundle['context_nonce']) is str and re.fullmatch('[0-9a-f]{32}', bundle['context_nonce']) is not None,
        'Staged context nonce')
    material_shape(bundle['material'], fixture_only=bundle['fixture_only'])
    gate.keys(bundle['proofs'], KINDS, 'Only target/wall/RSS; source cost cannot be a preprobe prerequisite')
    identity = None; window = None; nonces = set(); workers = set()
    producer_bindings = {}
    for kind in KINDS:
        record = bundle['proofs'][kind]
        gate.keys(record, ('schema','kind','fixture_only','context_nonce','issued_utc','expires_utc','identity',
            'producer','supervisor','observations','raw_capture'), 'Exact staged ' + kind)
        gate.require(record['schema'] == gate.EVIDENCE_SCHEMA and record['kind'] == kind
            and record['fixture_only'] is bundle['fixture_only'] and record['context_nonce'] == bundle['context_nonce'],
            'Proof kind/fixture/context nonce differs')
        current = gate.fresh(record, now_epoch); gate.identity_shape(record['identity'], context)
        if identity is None:
            identity = record['identity']; window = current
        else:
            gate.require(gate.exact(record['identity'], identity), 'Same current target/software/material context')
            gate.require(window[0] <= current[0] and current[1] <= window[1], 'Stop evidence within target lifetime')
        gate.binding_shape(record['producer'], expected_path=PRODUCERS[kind], maximum=gate.MAX_METADATA_BYTES)
        gate.binding_shape(record['raw_capture'], expected_path=gate.PROOF_ROOT+'/'+kind+'_capture.json',
            maximum=gate.MAX_METADATA_BYTES)
        producer_bindings[kind] = record['producer']
        receipt, obs = record['supervisor'], record['observations']
        if kind == 'target':
            caps = dict(wall_seconds=60, rss_bytes=1 << 30, export_bytes=1 << 20)
            gate.owned_shape(receipt, completed=True, stop_reason=None, caps=caps, issued_epoch=current[0])
            gate.require(receipt['cleanup_end_sample']['tick'] < receipt['clock_descriptor']['owner_deadline_tick']
                and receipt['observed_worker_tree_peak_rss_bytes'] <= caps['rss_bytes'],
                'Actual target query within caps')
            gate.require(gate.exact(obs, dict(actual_device_query=True, model_calls=0, checkpoint_read=False, archive_read=False)),
                'Target actual query without model/checkpoint/archive')
        else:
            reason = 'WALL_DEADLINE' if kind == 'owned_stop_wall' else 'OWNED_RSS_LIMIT'
            gate.owned_shape(receipt, completed=False, stop_reason=reason, caps=gate.STOP_CAPS, issued_epoch=current[0])
            gate.require(gate.exact(obs, dict(cpu_only=True, model_calls=0, cuda_calls=0, arrays_decoded=False, trigger_observed=True)),
                'Observed CPU stop trigger only')
            frequency=receipt['clock_descriptor']['frequency_hz']
            gate.require(100*receipt['elapsed_ticks'] <= 401*frequency, 'Original total stop bound [0,4.010] seconds')
            gate.integer(receipt['observed_worker_tree_peak_rss_bytes'], 1, context['resource_caps']['host_rss_bytes'])
            if kind == 'owned_stop_wall':
                gate.require(receipt['execution_elapsed_ticks'] >= 2*frequency
                    and 100*receipt['execution_elapsed_ticks'] <= 201*frequency,
                    'Actual decision tick outside original [2.000,2.010] seconds')
                gate.require(receipt['observed_worker_tree_peak_rss_bytes'] <= gate.STOP_CAPS['rss_bytes'], 'Wall proof RSS did not stop')
            else:
                gate.require(receipt['observed_worker_tree_peak_rss_bytes'] > gate.STOP_CAPS['rss_bytes']
                    and receipt['execution_elapsed_ticks'] < 2*frequency, 'Actual RSS trigger before original wall deadline')
        gate.require(receipt['clock_descriptor']['host_id'] == record['identity']['host_id']
            and receipt['clock_descriptor']['boot_id'] == record['identity']['boot_id'],
            'Raw clock domain joins current actual target host and boot')
        first=bundle['proofs']['target']['supervisor']['clock_descriptor']
        gate.require(all(receipt['clock_descriptor'][key] == first[key]
            for key in ('backend','host_id','boot_id','frequency_hz')), 'All staged proof jobs share current raw QPC domain')
        worker = gate.pid_identity(receipt['worker'])
        gate.require(receipt['nonce'] not in nonces and worker not in workers, 'Separate independently owned proof jobs')
        nonces.add(receipt['nonce']); workers.add(worker)
    review = bundle['independent_review']
    gate.keys(review, ('schema','status','fixture_only','context_nonce','issued_utc','expires_utc','identity','producer',
        'reviewer_id','reviewer_process','reviewed_proof_bindings','reviewed_capture_bindings','reviewed_producer_bindings',
        'issues','independent'), 'Exact staged independent review')
    gate.require(review['schema'] == REVIEW_SCHEMA and review['status'] == 'PASS_CURRENT_TARGET_AND_STOPS_FOR_COLD200'
        and review['fixture_only'] is bundle['fixture_only'] and review['context_nonce'] == bundle['context_nonce']
        and review['independent'] is True and type(review['issues']) is list and not review['issues'], 'Independent staged PASS')
    gate.require(type(review['reviewer_id']) is str and 0 < len(review['reviewer_id']) <= 128, 'Named independent reviewer')
    reviewer = gate.pid_identity(review['reviewer_process'])
    occupied = {r['supervisor']['owner']['pid'] for r in bundle['proofs'].values()}
    occupied.update(row['pid'] for r in bundle['proofs'].values() for row in r['supervisor']['owned_identities'])
    gate.require(reviewer[0] not in occupied, 'Independent reviewer is outside every owned job')
    reviewed_window = gate.fresh(review, now_epoch)
    gate.require(reviewed_window[0]-gate.TTL_SECONDS <= reviewer[1] <= reviewed_window[0]+1
        and window[0] <= reviewed_window[0] and reviewed_window[1] <= window[1]
        and gate.exact(review['identity'], identity), 'Fresh reviewer process and target identity')
    gate.require(reviewed_window[0] >= max(gate.utc_epoch(r['issued_utc']) for r in bundle['proofs'].values()),
        'Review follows all three proof jobs')
    gate.binding_shape(review['producer'], expected_path=PRODUCERS['independent_review'], maximum=gate.MAX_METADATA_BYTES)
    for label in ('reviewed_proof_bindings','reviewed_capture_bindings','reviewed_producer_bindings'):
        gate.keys(review[label], KINDS, 'Three exact reviewed staged identities')
        for kind, item in review[label].items():
            rel = PROOF_PATHS[kind] if label == 'reviewed_proof_bindings' else (
                gate.PROOF_ROOT+'/'+kind+'_capture.json' if label == 'reviewed_capture_bindings' else PRODUCERS[kind])
            gate.binding_shape(item, expected_path=rel, maximum=gate.MAX_METADATA_BYTES)
    gate.require(gate.exact(review['reviewed_capture_bindings'], {k:bundle['proofs'][k]['raw_capture'] for k in KINDS})
        and gate.exact(review['reviewed_producer_bindings'], producer_bindings), 'Staged review exact capture/source joins')
    return dict(status='STRUCTURAL_VALIDATION_ONLY', preprobe_metadata_passed=False, cold_probe_field_calls=200,
        source_cost_required=False, full_reference_field_calls=6600, full_timing_field_calls=8500, **copy.deepcopy(SCOPE))


def verify_preprobe(request=None, *, root=ROOT, guard=None):
    """Real clock, fixed production namespace, no caller-provided admission bool."""
    guard=gate._observe_inherited_guard() if guard is None else guard
    guard.check('preprobe:entry')
    authority = gate.verify_outcomes(OUTCOME_PHASES, root=root, guard=guard)
    required = [REQUEST_PATH, MATERIAL_PATH, *PROOF_PATHS.values(), REVIEW_PATH]
    missing = [rel for rel in required if not guard.guarded_action('preprobe:proof-existence:'+rel,
        lambda path=rel:gate.confined(path, root).is_file())]
    if missing:
        gate.recheck_outcomes(authority, OUTCOME_PHASES, root=root, guard=guard)
        guard.check('preprobe:missing-proof-return')
        return dict(status='NOT_ADMITTED', reason='MISSING_CURRENT_PREPROBE_PROOFS', missing_paths=missing,
            fixture_only=False, preprobe_metadata_passed=False, model_calls=0, cuda_calls=0,
            process_launches=0, arrays_decoded=False, **copy.deepcopy(SCOPE))
    current = validate_request(gate.confined(REQUEST_PATH, root) if request is None else request, root,guard=guard)
    request_binding = gate.metadata_binding(REQUEST_PATH, root,guard=guard)
    gate.require(gate.exact(gate.strict_json(gate.confined(REQUEST_PATH, root),guard=guard), current), 'Fixed request file/current request join')
    proof_bindings = {k:gate.metadata_binding(rel, root,guard=guard) for k, rel in PROOF_PATHS.items()}
    records = {k:gate.strict_json(gate.confined(rel, root),guard=guard) for k, rel in PROOF_PATHS.items()}
    review_binding = gate.metadata_binding(REVIEW_PATH, root,guard=guard)
    review = gate.strict_json(gate.confined(REVIEW_PATH, root),guard=guard)
    for kind, record in records.items():
        guard.guarded_action('preprobe:outer-child-join:'+kind, lambda label=kind, value=record:
            gate.outcome.match_record(label, value, authority[label]))
    guard.guarded_action('preprobe:review-outer-child-join', lambda:
        gate.outcome.match_record('preprobe_review', review, authority['preprobe_review']))
    bundle = dict(schema=BUNDLE_SCHEMA, fixture_only=False, context_nonce=records['target'].get('context_nonce'),
        proofs=records, independent_review=review, material=current['material'])
    guard.guarded_action('preprobe:pure-evidence-validation',lambda:
        validate_preprobe_bundle(bundle, current['context'], now_epoch=time.time()))
    gate.require(all(r['fixture_only'] is False for r in records.values()) and review['fixture_only'] is False,
        'Synthetic rehearsal cannot provide current GPU permission')
    gate.require(gate.exact(review['reviewed_proof_bindings'], proof_bindings), 'Review current proof bytes')
    verified = [request_binding, review_binding, current['material_binding'], current['preprobe_binding'],
        current['admission_verifier_binding'], *proof_bindings.values()]
    for kind, record in records.items():
        gate.require(gate.exact(record['producer'], current['producer_bindings'][kind]), 'Current producer source differs')
        for item in (record['producer'], record['raw_capture']):
            gate.verify_binding(item, root, maximum=gate.MAX_METADATA_BYTES,guard=guard); verified.append(item)
        capture = gate.strict_json(gate.confined(record['raw_capture']['path'], root),guard=guard)
        expected = {k:v for k,v in record.items() if k != 'raw_capture'}
        expected['schema'] = gate.RAW_SCHEMA
        gate.require(gate.exact(capture, expected), 'Current staged raw capture differs')
    gate.require(gate.exact(review['producer'], current['producer_bindings']['independent_review']), 'Current reviewer source differs')
    verified.extend(current['producer_bindings'].values())
    for item in verified:
        gate.verify_binding(item, root, maximum=gate.MAX_METADATA_BYTES,guard=guard)
    gate.require(gate.exact(validate_request(current, root,guard=guard), current), 'Context/material sources changed during staged verification')
    gate.require(gate.exact({k:gate.strict_json(gate.confined(rel, root),guard=guard) for k,rel in PROOF_PATHS.items()}, records)
        and gate.exact(gate.strict_json(gate.confined(REVIEW_PATH, root),guard=guard), review), 'Staged proof files changed during verification')
    for item in verified:
        gate.verify_binding(item, root, maximum=gate.MAX_METADATA_BYTES,guard=guard)
    guard.guarded_action('preprobe:final-fresh-evidence-validation',lambda:
        validate_preprobe_bundle(bundle, current['context'], now_epoch=time.time()))
    gate.recheck_outcomes(authority, OUTCOME_PHASES, root=root, guard=guard)
    guard.check('preprobe:verified-return')
    target = records['target']
    return dict(status='LIMITED_COLD200_PERMISSION', reason='OWNED_WORKER_AND_CURRENT_MATERIAL_RECHECK_PENDING',
        fixture_only=False, preprobe_metadata_passed=True, context_nonce=bundle['context_nonce'],
        context=current['context'], identity=target['identity'], material=current['material'],
        issued_utc=target['issued_utc'], expires_utc=target['expires_utc'], request_binding=request_binding,
        review_binding=review_binding, verified_bindings=verified,
        verified_outcome_bindings={phase:item['binding'] for phase,item in authority.items()},
        model_source_bindings=current['model_source_bindings'],
        cold_probe_field_calls=200, source_cost_required=False, model_calls=0, cuda_calls=0,
        process_launches=0, arrays_decoded=False, **copy.deepcopy(SCOPE))


def fixture_bundle(context, now_epoch):
    """Finite CPU schema fixture, never saved in the production namespace."""
    complete = gate.fixture_bundle(context, now_epoch)
    review = complete['independent_review']
    review['schema'] = REVIEW_SCHEMA; review['status'] = 'PASS_CURRENT_TARGET_AND_STOPS_FOR_COLD200'
    for label in ('reviewed_proof_bindings','reviewed_capture_bindings','reviewed_producer_bindings'):
        review[label] = {k:review[label][k] for k in KINDS}
    material = material_template(); material['fixture_only'] = True
    return dict(schema=BUNDLE_SCHEMA, fixture_only=True, context_nonce=complete['context_nonce'],
        proofs={k:complete['proofs'][k] for k in KINDS}, independent_review=review, material=material)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--execute' in argv:
        print(json.dumps(dict(status='NOT_ADMITTED', reason='METADATA_PERMISSION_IS_NOT_EXECUTION', **SCOPE), sort_keys=True)); return 2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='Read only fixed current preprobe metadata')
    args = parser.parse_args(argv)
    try:
        result = verify_preprobe() if args.verify else dict(schema=SCHEMA, status='STATIC_DESCRIPTION_ONLY',
            proof_paths=PROOF_PATHS, review_path=REVIEW_PATH, material_path=MATERIAL_PATH,
            request_path=REQUEST_PATH, ttl_seconds=gate.TTL_SECONDS, cold_probe_field_calls=200,
            source_cost_required=False, model_calls=0, cuda_calls=0, process_launches=0, arrays_decoded=False, **SCOPE)
    except (gate.AdmissionError, OSError, KeyError, TypeError, RecursionError, ValueError) as error:
        print(json.dumps(dict(status='NOT_ADMITTED', reason='INVALID_CURRENT_PREPROBE_METADATA', error=str(error), **SCOPE), sort_keys=True)); return 2
    gate.require('numpy' not in sys.modules and 'torch' not in sys.modules, 'Metadata path imported runtime')
    print(json.dumps(result, sort_keys=True)); return 0


if __name__ == '__main__':
    raise SystemExit(main())
