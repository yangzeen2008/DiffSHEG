"""Dormant bounded JSON consumer for the new fixed-val full-network panel.

Reads only an explicit manifest, its thirty owned metric/input bindings and the
fixed source metadata. It never decodes motion arrays or runs a metric producer.
Numerical decisions are not runtime admission or producer authentication.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))
from utils import c010_auxiliary_bundle_prepare_v1 as C
from utils import c010_arm_screen_gate as G
from utils import c010_auxiliary_bundle_quality_v1 as Q

REGISTRY = ROOT/'logs/c010_val_fk_source_metadata_CPU_20261102/source_registry_v1.json'
REGISTRY_SHA256 = '2ee1a05ae53d18a3b0b805248bcc5015b44c25d74021f0d3bfa89cf5932e677a'
MAX_SECONDS = 60
MAX_INPUT_BYTES = 32 << 20
MAX_OUTPUT_BYTES = 32 << 20
MAX_FILE_BYTES = 1 << 20


class Consumer:
    def __init__(self, root):
        self.root = Path(root).resolve()
        C.require(self.root.parent == (ROOT/'logs').resolve() and self.root.is_dir(),
                  'Explicit existing run immediately under workspace logs')
        self.out = self.root/'quality_decision'
        C.require(not self.out.exists(), 'Exclusive quality output; no overwrite or retry')
        self.started = time.monotonic()
        self.input_bytes = self.output_bytes = 0
        self.bindings = []

    def check(self):
        C.require(time.monotonic()-self.started < MAX_SECONDS, 'Consumer CPU wall limit')
        C.require(self.input_bytes <= MAX_INPUT_BYTES and self.output_bytes <= MAX_OUTPUT_BYTES,
                  'Consumer byte budget')
        C.require(not (self.root/'STOP_REQUESTED').exists(), 'Owner stop')
        C.require(not any(k.split('.')[0] in ('torch', 'numpy', 'models', 'trainers', 'datasets')
                          for k in sys.modules), 'JSON-only consumer, no numerical/model imports')

    def raw(self, path, *, owned=True, binding=None, cap=MAX_FILE_BYTES):
        self.check()
        path = Path(path).resolve()
        C.require(not owned or path.is_relative_to(self.root), 'Owned input path')
        C.require(path.is_file() and path.stat().st_size <= cap, 'Bounded explicit file')
        with path.open('rb') as stream:
            raw = stream.read(cap+1)
        C.require(len(raw) <= cap, 'File grew past bounded input size')
        self.input_bytes += len(raw)
        actual = dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        if binding is not None:
            C.require(Path(binding['path']).resolve() == path and binding['sha256'] == actual['sha256'],
                      'Exact input file binding')
            if 'bytes' in binding:
                G.integer(binding['bytes'], len(raw), 'binding byte length')
        self.bindings.append(actual)
        self.check()
        return raw

    def read(self, path, **kwargs):
        return G._parse_json(self.raw(path, **kwargs))

    def _sources(self, binding):
        C.require(Path(binding['path']).resolve() == REGISTRY.resolve()
                  and binding['sha256'] == REGISTRY_SHA256, 'Fixed five-source registry')
        registry = self.read(REGISTRY, owned=False, binding=binding)
        C.require(registry['schema'] == 'c010_val_fk_source_registry_v1'
                  and registry['status'] == 'METADATA_ONLY_NO_RUNTIME_ADMISSION', 'Original source metadata')
        C.require(len(registry['sources']) == 5, 'Five source definitions')
        sources = {}
        for row in registry['sources']:
            key = row['source_key']
            cases = [case for case in C.cases() if case['source_key'] == key]
            C.require(key not in sources and len(cases) == 2 and row['cache_id'] == C.VAL_CACHE_ID
                      and row['window_indices'] == cases[0]['window_indices']
                      and row['cases'] == [c['id'] for c in cases], 'Source/case metadata binding')
            expected = REGISTRY.parent/('source_%05d_v1.json' % cases[0]['window_indices'][0])
            C.require(Path(row['source_binding']['path']).resolve() == expected.resolve()
                      and row['source_binding_sha256'] == row['source_binding']['sha256'], 'Exact source JSON path')
            source = self.read(expected, owned=False, binding=row['source_binding'])
            C.require(source == row['source'], 'Original source definition bytes')
            sources[key] = source
        return sources

    def collect(self):
        # These are source checks, not imports/calls of a scorer or old evaluator.
        for relative, expected in {**Q.FROZEN_RULES, **Q.FROZEN_MATH}.items():
            raw = self.raw(ROOT/relative, owned=False)
            C.require(hashlib.sha256(raw).hexdigest() == expected, 'Frozen source: '+relative)
        manifest = self.read(self.root/'quality_consumer_manifest.json')
        C.require(manifest['schema'] == 'c010_auxiliary_bundle_quality_consumer_manifest_v1'
                  and manifest['origin'] == 'prospective_capture', 'Explicit new metric-only manifest')
        C.require(manifest['parent_checkpoint_sha256'] == Q.PARENT_SHA256
                  and manifest['motion_cache_id'] == C.VAL_CACHE_ID
                  and manifest['precision'] == 'float32', 'Fixed lineage')
        generation = self.read(self.root/'generation_complete.json', binding=manifest['generation_binding'])
        G.integer(generation['label_payload_reads'], 0, 'declared generation label reads')
        C.check_generation_barrier(generation['receipts'])
        receipts = {(r['case_id'], r['track']): r for r in generation['receipts']}
        jobs_file = self.read(self.root/'scoring_jobs.json', binding=manifest['jobs_binding'])
        metrics_file = self.read(self.root/'metric_only_result.json', binding=manifest['metrics_binding'])
        C.require(metrics_file['status'] == 'METRICS_COMPLETE_NOT_JOINT_QUALITY_ADMISSION'
                  and metrics_file['quality_admission'] == 'NOT_EVALUATED', 'Original metric-only stage')
        C.require(len(jobs_file['jobs']) == len(metrics_file['cases']) == 30, 'All30 fresh jobs/packets')
        jobs = {(r['case_id'], r['track']): r for r in jobs_file['jobs']}
        metrics = {(r['case_id'], r['track']): r for r in metrics_file['cases']}
        C.require(set(jobs) == set(metrics) == set(receipts), 'Unique complete fixed panel')
        sources = self._sources(manifest['source_registry_binding'])
        records = []
        for case in C.cases():
            for track in C.TRACKS:
                key = case['id'], track
                job, measured, receipt = jobs[key], metrics[key], receipts[key]
                name = case['id']+'_'+track
                packet = self.read(self.root/'metrics'/(name+'.json'), binding=measured)
                metadata = self.read(self.root/'scoring_inputs'/(name+'.json'), binding=job['metadata'])
                self.raw(self.root/'scoring_inputs'/(name+'.npz'), binding=job['bundle'])
                self.raw(self.root/'captures'/(name+'.npz'), binding=receipt['file'])
                C.require(packet['input_bundle_sha256'] == job['bundle']['sha256']
                          and packet['metadata_sha256'] == job['metadata']['sha256'], 'Packet binds exact scoring inputs')
                C.require(metadata['origin'] == 'prospective_capture'
                          and metadata['source'] == sources[case['source_key']], 'Matched source for this case')
                for field in ('conditions_sha256', 'noise_sha256'):
                    C.require(metadata[field] == receipt[field] == packet['metrics'][field],
                              'Generation/input/metric '+field+' mismatch')
                records.append(dict(case=case, track=track, packet=packet))
        return dict(schema=Q.SCHEMA, origin='prospective_capture', structural_protection=Q.STRUCTURE,
                    parent_checkpoint_sha256=Q.PARENT_SHA256, motion_cache_id=C.VAL_CACHE_ID,
                    precision='float32', rule_bindings=Q.FROZEN_RULES,
                    generation_receipts=generation['receipts'], sources=sources, records=records)

    def write(self, path, value, *, terminal=False):
        if not terminal:
            self.check()
        path = Path(path).resolve()
        C.require(path.is_relative_to(self.out) and not path.exists(), 'Exclusive owned decision output')
        raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
        C.require(len(raw) <= MAX_FILE_BYTES and self.output_bytes+len(raw) <= MAX_OUTPUT_BYTES,
                  'Bounded JSON output')
        with path.open('xb') as stream:
            stream.write(raw)
        self.output_bytes += len(raw)
        if not terminal:
            self.check()
        return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())

    def pack(self, value, path=()):
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if key in ('regressions', 'all_cost_differences'):
                    C.require(type(item) is list, 'Only full physical detail lists are sharded')
                    parts = [self.write(self.out/('_'.join(path+(key,))+('_%03d.json' % (i//256))), item[i:i+256])
                             for i in range(0, len(item), 256)]
                    result[key] = dict(storage='bounded_lossless_JSON_shards_v1', length=len(item),
                                       canonical_sha256=C.digest(item), parts=parts)
                else:
                    result[key] = self.pack(item, path+(key,))
            return result
        if isinstance(value, list):
            return [self.pack(item, path) for item in value]
        return value

    def unpack(self, value):
        if isinstance(value, dict) and value.get('storage') == 'bounded_lossless_JSON_shards_v1':
            rows = []
            for binding in value['parts']:
                path = Path(binding['path']).resolve()
                C.require(path.is_relative_to(self.out), 'Owned output shard')
                rows.extend(self.read(path, binding=binding))
            C.require(len(rows) == value['length'] and C.digest(rows) == value['canonical_sha256'],
                      'Lossless complete physical detail reconstruction')
            return rows
        if isinstance(value, dict):
            return {key: self.unpack(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.unpack(item) for item in value]
        return value

    def run(self):
        self.out.mkdir()
        error = None
        try:
            payload = self.collect()
            decision = Q.evaluate(payload)
            # A regression/no-gain decision is a completed screen, not a runtime failure.
            C.require(decision['decision'] != 'INCOMPLETE_EVIDENCE_STOP', 'Incomplete quality evidence')
            decision.update(input_file_bindings_checked=True,
                capture_to_bundle_array_equality_recomputed=False,
                provenance_boundary='Exact supplied file hashes; original backend checked arrays; no independent producer authentication')
            index = self.pack(decision)
            self.write(self.out/'index.json', index)
            C.require(self.unpack(self.read(self.out/'index.json')) == decision,
                      'Exact full decision readback; no dropped costs or benefits')
        except BaseException as exc:
            error = type(exc).__name__+': '+str(exc)
            raise
        finally:
            self.write(self.out/'consumer_status.json', dict(
                status='STOP_NO_AUTOMATIC_RETRY' if error else 'JSON_DECISION_CONSUMER_COMPLETED', error=error,
                elapsed_seconds=time.monotonic()-self.started, input_bytes=self.input_bytes,
                decision_bytes_before_status=self.output_bytes, input_bindings=self.bindings,
                new_measurements=0, model_calls=0, optimizer_updates=0, runtime_admission='NOT_EVALUATED',
                training_authorized=False, automatic_retry=False, queue_created=False), terminal=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    Consumer(args.root).run()


if __name__ == '__main__':
    main()
