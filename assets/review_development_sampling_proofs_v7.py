"""E183 independent raw QPC metadata reviewer for staged and complete GPU evidence.

Default invocation describes the closed scope without opening evidence or
launching processes. Explicit review reads fixed current proof/capture/source
bytes, validates them independently, and publishes one exclusive review. It
does not load weights, decode arrays or grant sampling/training authority.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import development_sampling_admission_v7 as gate
from assets import development_sampling_preprobe_v7 as stage

SELF_REL = gate.PRODUCERS['independent_review']
RAW_SCHEMA = gate.RAW_SCHEMA


def verify_review_binding(item, root, *, guard=None):
    # The frozen model whitelist includes an empty utils/__init__.py. The
    # E177 nonempty proof rule still applies to every proof/capture/producer.
    if item.get('bytes') == 0:
        gate.require(item.get('path') in stage.MODEL_SOURCE_HASHES
            and item.get('sha256') == stage.MODEL_SOURCE_HASHES[item['path']]
            and gate.exact(gate.binding(gate.confined(item['path'], root), root,guard=guard), item),
            'Exact frozen empty model source binding')
    else:
        gate.verify_binding(item, root, maximum=gate.MAX_METADATA_BYTES,guard=guard)


def utc(epoch):
    return datetime.fromtimestamp(int(epoch), timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def review_snapshot(proofs, context, *, phase, proof_bindings, producer,
                    reviewer_process, now_epoch, fixture_only=False, material=None):
    """Pure structural review. File-backed authenticity is a separate step."""
    gate.require(phase in ('preprobe', 'complete'), 'Exact review phase')
    kinds = stage.KINDS if phase == 'preprobe' else gate.KINDS
    gate.keys(proofs, kinds, 'Closed review proof set')
    gate.keys(proof_bindings, kinds, 'Closed proof byte bindings')
    for kind in kinds:
        gate.binding_shape(proof_bindings[kind], expected_path=gate.PROOF_PATHS[kind],
                           maximum=gate.MAX_METADATA_BYTES)
    issued = utc(now_epoch)
    expires = min(gate.utc_epoch(row['expires_utc']) for row in proofs.values())
    review = dict(schema=stage.REVIEW_SCHEMA if phase == 'preprobe' else gate.REVIEW_SCHEMA,
        status='PASS_CURRENT_TARGET_AND_STOPS_FOR_COLD200' if phase == 'preprobe'
            else 'PASS_CURRENT_TARGET_STOP_AND_SOURCE_COST',
        fixture_only=fixture_only, context_nonce=proofs['target']['context_nonce'],
        issued_utc=issued, expires_utc=utc(expires), identity=copy.deepcopy(proofs['target']['identity']),
        producer=copy.deepcopy(producer), reviewer_id='E183_FIXED_RAW_QPC_METADATA_REVIEWER_V2',
        reviewer_process=copy.deepcopy(reviewer_process),
        reviewed_proof_bindings=copy.deepcopy(proof_bindings),
        reviewed_capture_bindings={k:copy.deepcopy(proofs[k]['raw_capture']) for k in kinds},
        reviewed_producer_bindings={k:copy.deepcopy(proofs[k]['producer']) for k in kinds},
        issues=[], independent=True)
    bundle = dict(schema=stage.BUNDLE_SCHEMA if phase == 'preprobe' else gate.EVIDENCE_SCHEMA,
        fixture_only=fixture_only, context_nonce=proofs['target']['context_nonce'],
        proofs=copy.deepcopy(proofs), independent_review=review)
    if phase == 'preprobe':
        bundle['material'] = copy.deepcopy(material)
        stage.validate_preprobe_bundle(bundle, context, now_epoch=now_epoch)
    else:
        gate.validate_evidence_bundle(bundle, context, now_epoch=now_epoch)
    return review


def read_current_proofs(phase, *, root=ROOT, guard=None):
    """Bind-before/read/rebind every fixed proof and its exact raw capture."""
    gate.require(phase in ('preprobe', 'complete'), 'Exact review phase')
    kinds = stage.KINDS if phase == 'preprobe' else gate.KINDS
    authority = gate.verify_outcomes(kinds, root=root, guard=guard)
    context = gate.load_context(root,guard=guard)
    bindings = {k:gate.metadata_binding(gate.PROOF_PATHS[k], root,guard=guard) for k in kinds}
    records = {k:gate.strict_json(gate.confined(gate.PROOF_PATHS[k], root),guard=guard) for k in kinds}
    bound = list(bindings.values())
    for kind, record in records.items():
        gate.require(record.get('fixture_only') is False, 'CPU fixture is not current GPU evidence')
        gate.require(record.get('kind') == kind, 'Fixed proof kind')
        gate.outcome.match_record(kind, record, authority[kind])
        for label, path in [('producer', gate.PRODUCERS[kind]),
                            ('raw_capture', gate.PROOF_ROOT+'/'+kind+'_capture.json')]:
            item = record[label]
            gate.binding_shape(item, expected_path=path, maximum=gate.MAX_METADATA_BYTES)
            gate.verify_binding(item, root, maximum=gate.MAX_METADATA_BYTES,guard=guard)
            bound.append(item)
        raw = gate.strict_json(gate.confined(record['raw_capture']['path'], root),guard=guard)
        expected = {k:v for k,v in record.items() if k != 'raw_capture'}
        expected['schema'] = RAW_SCHEMA
        gate.require(gate.exact(raw, expected), 'Exact proof/raw capture join: '+kind)
    for item in bound:
        verify_review_binding(item, root,guard=guard)
    gate.require(gate.exact(records, {k:gate.strict_json(gate.confined(gate.PROOF_PATHS[k], root),guard=guard)
                                    for k in kinds}), 'Proof changed during independent read')
    gate.recheck_outcomes(authority, kinds, root=root, guard=guard)
    return context, records, bindings, bound


def publish_review(path, value, post_validate, *, guard=None, root=ROOT, publication_custody=None):
    """Exclusive publication; any write/sync/final-check failure is revoked."""
    if publication_custody is not None:
        gate.require(type(publication_custody) is list and not publication_custody,
            'Fresh exclusive review publication collector')
    path = Path(path)
    gate.require(not path.exists(), 'Independent review refuses overwrite or retry')
    encoded = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode('utf8')
    gate.require(len(encoded) <= gate.MAX_METADATA_BYTES, 'Bounded review export')
    created_identity = None
    try:
        if guard is not None: guard.check('review-publication:before-open')
        with path.open('xb') as stream:
            info = os.fstat(stream.fileno())
            created_identity = (info.st_dev, info.st_ino)
            if guard is not None:
                guard.check('review-publication:after-open')
                guard.guarded_action('review-publication:write',lambda:stream.write(encoded))
                guard.guarded_action('review-publication:flush',stream.flush)
                guard.guarded_action('review-publication:fsync',lambda:os.fsync(stream.fileno()))
            else:
                stream.write(encoded); stream.flush(); os.fsync(stream.fileno())
        if guard is not None:
            guard.check('review-publication:after-close')
            guard.guarded_action('review-publication:final-validation',post_validate)
        else:
            post_validate()
        def verify_original_creation():
            info = path.lstat()
            gate.require(not path.is_symlink()
                and not getattr(info, 'st_file_attributes', 0) & 0x400
                and (info.st_dev, info.st_ino) == created_identity,
                'Published review must retain its original creation identity')
        if guard is not None:
            guard.guarded_action('review-publication:original-creation-check', verify_original_creation)
        else:
            verify_original_creation()
        if publication_custody is not None:
            gate.require(type(publication_custody) is list and not publication_custody,
                'Fresh exclusive review publication collector')
            publication_custody.append(gate.outcome.capture_created(path, created_identity, root=root, guard=guard))
        return created_identity
    except BaseException as original:
        # Revocation is containment; its secondary errors cannot replace the primary failure.
        fact = dict(schema='development_sampling_publication_revocation_v1',
            revoked=[], skipped_foreign=[], errors=[])
        try:
            if created_identity is not None and path.exists():
                info = path.lstat()
                if path.is_symlink() or getattr(info,'st_file_attributes',0) & 0x400 \
                        or (info.st_dev,info.st_ino) != created_identity:
                    fact['skipped_foreign'].append(dict(path=str(path), reason='REPLACED_OR_UNOWNED_FILE'))
                else:
                    rejected = path.with_name(path.stem+'.rejected.'+uuid.uuid4().hex+'.json')
                    gate.require(rejected.parent == path.parent and not rejected.exists(), 'Fresh rejection history path')
                    path.rename(rejected)
                    fact['revoked'].append(str(rejected))
        except BaseException as secondary:
            fact['errors'].append(dict(type=type(secondary).__name__,message=repr(secondary)))
        original.owned_publication_revocation_receipt = fact
        original.owned_publication_revocation_errors = fact['errors']
        raise


def _observe_review_guard():
    """Observe the existing administrative owner before any proof/source read."""
    return gate._observe_inherited_guard()


def run_review(phase, *, root=ROOT, guard=None):
    """Current fixed namespace only; old or synthetic evidence cannot publish."""
    guard=_observe_review_guard() if guard is None else guard
    guard.check('review:entry')
    gate.require(phase in ('preprobe', 'complete'), 'Exact review phase')
    kinds = stage.KINDS if phase == 'preprobe' else gate.KINDS
    authority = gate.verify_outcomes(kinds, root=root, guard=guard)
    context, records, bindings, bound = read_current_proofs(phase, root=root,guard=guard)
    material = None
    request = None
    if phase == 'preprobe':
        request = stage.validate_request(gate.confined(stage.REQUEST_PATH, root), root,guard=guard)
        gate.require(gate.exact(request['context'], context), 'Current staged request/context join')
        material = request['material']
        bound.extend([gate.metadata_binding(stage.REQUEST_PATH, root,guard=guard), request['material_binding'],
            request['preprobe_binding'], request['admission_verifier_binding'],
            *request['producer_bindings'].values(), *request['model_source_bindings'].values()])
    producer = gate.metadata_binding(SELF_REL, root,guard=guard)
    bound.append(producer)
    # Process metadata is read only in this explicit path. It is a fresh
    # independent reviewer, outside every owner and native owned ledger.
    import psutil
    process = guard.guarded_action('review:actual-process-observation',lambda:psutil.Process(os.getpid()))
    reviewer_process=guard.guarded_action('review:actual-process-birth',
        lambda:dict(pid=process.pid,create_time=process.create_time()))
    review = guard.guarded_action('review:pure-snapshot-validation',lambda:review_snapshot(records, context, phase=phase, proof_bindings=bindings,
        producer=producer, reviewer_process=reviewer_process,
        now_epoch=time.time(), fixture_only=False, material=material))
    for item in bound:
        verify_review_binding(item, root,guard=guard)
    gate.require(gate.exact(gate.load_context(root,guard=guard), context), 'Context changed during independent review')
    if request is not None:
        gate.require(gate.exact(stage.validate_request(request, root,guard=guard), request), 'Staged request changed during review')
    gate.require(gate.exact(records, {k:gate.strict_json(gate.confined(gate.PROOF_PATHS[k], root),guard=guard)
                                    for k in records}), 'Proof files changed before review publication')
    # Final real-clock validation prevents expiration during hashing/review.
    fresh = guard.guarded_action('review:final-fresh-snapshot-validation',lambda:review_snapshot(records, context, phase=phase, proof_bindings=bindings,
        producer=producer, reviewer_process=review['reviewer_process'], now_epoch=time.time(),
        fixture_only=False, material=material))
    path = gate.confined(stage.REVIEW_PATH if phase == 'preprobe' else gate.REVIEW_PATH, root)
    def post_validate():
        gate.recheck_outcomes(authority, kinds, root=root, guard=guard)
        for item in bound:
            verify_review_binding(item, root,guard=guard)
        gate.require(gate.exact(gate.strict_json(path,guard=guard), fresh), 'Published review bytes differ')
        gate.fresh(fresh, time.time())
    gate.recheck_outcomes(authority, kinds, root=root, guard=guard)
    publications = []
    publish_review(path, fresh, post_validate,guard=guard,root=root,publication_custody=publications)
    gate.require(len(publications) == 1, 'One original review publication')
    publication = publications[0]
    terminal = gate.outcome.make_terminal('preprobe_review' if phase == 'preprobe' else 'independent_review',
        publications, root=root, guard=guard)
    return dict(status=fresh['status'], phase=phase, review=publication['binding'],
        publication_terminal=terminal,
        metadata_only=True, model_calls=0, cuda_calls=0, arrays_decoded=False, checkpoint_read=False,
        execution_ready=False, full_sampling_completion_proven=False, new_generated_quality_evaluated=False,
        training_authorized=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('preprobe','complete'))
    args = parser.parse_args(argv)
    try:
        result = run_review(args.phase) if args.phase else dict(status='STATIC_DESCRIPTION_ONLY',
            preprobe_review_path=stage.REVIEW_PATH, complete_review_path=gate.REVIEW_PATH,
            model_calls=0, cuda_calls=0, process_launches=0, arrays_decoded=False, checkpoint_read=False,
            output_written=False, execution_ready=False)
        print(json.dumps(result, sort_keys=True, allow_nan=False)); return 0
    except (gate.AdmissionError, OSError, KeyError, TypeError, ValueError) as error:
        print(json.dumps(dict(status='NOT_ADMITTED', error=str(error), execution_ready=False,
            training_authorized=False), sort_keys=True)); return 2


if __name__ == '__main__':
    raise SystemExit(main())
