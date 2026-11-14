"""Default-disabled, in-memory synthetic orchestration for the A/B diagnostic.

No file loader, real model backend, optimizer, backward, scorer or launcher.
Providers are trusted collaborators, not sandboxed code. A synthetic-origin
declaration is a caller contract, not authentication of arbitrary callbacks.
"""
import copy
import hashlib

from utils import c010_auxiliary_bundle_prepare_v1 as C

ORIGIN = 'SYNTHETIC_TEST_ONLY'


def disabled_status():
    return dict(schema='c010_auxiliary_bundle_adapter_v1', execution_enabled=False,
                training_authorized=False, execution_ready=False,
                synthetic_orchestration_implemented=True, real_runtime_implemented=False,
                optimizer_updates=0, model_calls=0, quality_scores=0, queue=[])


def array_digest(array):
    import numpy as np
    a = np.ascontiguousarray(array)
    meta = C.digest(dict(dtype=a.dtype.str, shape=list(a.shape)))
    return hashlib.sha256(meta.encode('ascii') + a.tobytes(order='C')).hexdigest()


def feature_digest(features):
    return C.digest({k: array_digest(v) for k, v in sorted(features.items())})


def frozen_copy(array):
    a = array.copy()
    a.setflags(write=False)
    return a


def _synthetic_package(envelope):
    C.require(type(envelope) is dict and set(envelope) == {'origin', 'package'}
              and envelope['origin'] == ORIGIN, 'Explicit synthetic package envelope')
    return envelope['package']


class DisabledAdapter:
    """One-shot rehearsal. Public real execution always stops before providers."""

    def __init__(self, *, pair_provider=None, loss_provider=None, condition_provider=None,
                 window_backend=None, source_provider=None, label_provider=None,
                 source_registry=None, contract=None):
        self._contract = copy.deepcopy(C.disabled_contract() if contract is None else contract)
        self._providers = dict(pair=pair_provider, loss=loss_provider, conditions=condition_provider,
                               window=window_backend, source=source_provider, labels=label_provider)
        self._registry = copy.deepcopy(source_registry)
        self._state = 'NEW'
        self._attempts = {k: 0 for k in self._providers}
        self._events = []
        self._receipts = []

    def snapshot(self):
        return dict(state=self._state, attempts=copy.deepcopy(self._attempts),
                    events=copy.deepcopy(self._events), generation_receipts=copy.deepcopy(self._receipts),
                    **disabled_status())

    def run(self):
        raise RuntimeError('REAL_EXECUTION_DISABLED: no runtime admission or training backend')

    def _call(self, name, *args):
        self._attempts[name] += 1
        self._events.append(dict(event='provider_attempt', provider=name,
                                 ordinal=self._attempts[name], phase=self._state))
        return self._providers[name](*args)

    def _source_preflight(self):
        r = self._registry
        C.require(type(r) is dict and r.get('schema') == 'c010_val_fk_source_registry_v1'
                  and r.get('status') == 'METADATA_ONLY_NO_RUNTIME_ADMISSION', 'Bound metadata registry')
        expected_keys = {c['source_key'] for c in C.cases()}
        rows = r.get('sources')
        C.require(type(rows) is list and len(rows) == 5, 'All five source metadata rows')
        index = {row.get('source_key'): row for row in rows}
        C.require(set(index) == expected_keys, 'Unique exact source registry')
        result = {}
        for key in sorted(expected_keys):
            expected = index[key]
            cases = [c for c in C.cases() if c['source_key'] == key]
            C.require(expected.get('cache_id') == C.VAL_CACHE_ID
                      and expected.get('window_indices') == cases[0]['window_indices']
                      and expected.get('cases') == [c['id'] for c in cases]
                      and C.sha(expected.get('source_binding_sha256'))
                      and expected['source_binding_sha256'] == expected['source_binding']['sha256'],
                      'Registry source/cache/window binding')
            actual = self._call('source', key)
            C.require(type(actual) is dict and actual.get('source_key') == key
                      and actual.get('cache_id') == C.VAL_CACHE_ID
                      and actual.get('source_binding_sha256') == expected['source_binding_sha256']
                      and actual.get('source') == expected['source'],
                      'Provider must match this source metadata, not a borrowed skeleton')
            result[key] = copy.deepcopy(actual)
        return result

    def rehearse_synthetic(self, *, origin):
        C.require(self._state == 'NEW', 'One-shot adapter; STOP/COMPLETE cannot retry')
        # Consume even failed admission; failure never leaves a silently reusable run.
        self._state = 'ADMISSION'
        try:
            C.check_disabled_contract(self._contract)
            C.require(origin == ORIGIN and all(callable(v) for v in self._providers.values()),
                      'Explicit synthetic origin and all six providers required')
            import numpy as np

            self._state = 'PAIR_DECLARATIONS'
            pair = self._call('pair')
            C.require(type(pair) in (tuple, list) and len(pair) == 3
                      and all(p.get('origin') == ORIGIN for p in pair), 'Synthetic matched declarations only')
            paired = C.check_pair_metadata(*pair)

            self._state = 'LOSS_PREVIEW'
            previews = {}
            for arm in C.ARMS:
                packet = self._call('loss', arm)
                C.require(type(packet) is dict and set(packet) == {'origin', 'terms', 'original_total'}
                          and packet['origin'] == ORIGIN, 'Synthetic loss graph only')
                values = list(packet['terms'].values()) + [packet['original_total']]
                C.require(all(getattr(getattr(v, 'device', None), 'type', None) == 'cpu' for v in values),
                          'CPU-only graph preview')
                selected = C.select_backward_scalar(packet['terms'], packet['original_total'], arm)
                previews[arm] = dict(original_total=float(packet['original_total'].detach()),
                                     selected_total=float(selected.detach()),
                                     selected_is_original_object=selected is packet['original_total'],
                                     all_nine={k: float(v.detach()) for k, v in packet['terms'].items()})
                # No backward/grad/step; release the synthetic graph immediately.
                del selected, packet, values

            C.require(previews[C.ARMS[0]]['all_nine'] == previews[C.ARMS[1]]['all_nine']
                      and previews[C.ARMS[0]]['original_total'] == previews[C.ARMS[1]]['original_total'],
                      'Synthetic matched-draw previews must start from the same nine values')

            self._state = 'CONDITION_SNAPSHOT'
            package = _synthetic_package(self._call('conditions'))
            conditions = {c['id']: C.select_conditions(package, c['id']) for c in C.cases()}
            del package

            self._state = 'GENERATION'
            receipts, captures = self._receipts, {}
            for case in C.cases():
                selected = conditions[case['id']]
                condition_sha = feature_digest(selected)
                # Local synthetic schedule only; not the original sampler RNG contract.
                local_seed = int(C.digest(case['id'])[:8], 16)
                rng = np.random.RandomState(local_seed)
                noise = [{k: rng.standard_normal((34, 192)).astype(np.float32)
                          for k in ('initial', 'prefix')} for _ in range(4)]
                noise_sha = C.digest([feature_digest(n) for n in noise])
                for track in C.TRACKS:
                    windows, pieces = [], []
                    for wi in range(4):
                        features = {k: frozen_copy(v[wi:wi+1]) for k, v in selected.items()}
                        prefix = None if wi == 0 else frozen_copy(windows[-1][10:30])
                        noise_arg = {k: frozen_copy(v) for k, v in noise[wi].items()}
                        before = (feature_digest(features), None if prefix is None else array_digest(prefix),
                                  feature_digest(noise_arg))
                        packet = self._call('window', track, copy.deepcopy(case), wi, features, prefix, noise_arg)
                        after = (feature_digest(features), None if prefix is None else array_digest(prefix),
                                 feature_digest(noise_arg))
                        C.require(before == after, 'Backend mutated supplied conditions/history/noise')
                        C.require(type(packet) is dict and set(packet) == {'origin', 'window'}
                                  and packet['origin'] == ORIGIN, 'Synthetic window envelope only')
                        win = packet['window']
                        C.require(isinstance(win, np.ndarray) and win.shape == (34, 192)
                                  and win.dtype == np.float32 and np.isfinite(win).all(), 'Complete finite FP32 window')
                        C.require(prefix is None or np.array_equal(win[:20], prefix), 'Own committed10:30 history required')
                        win = frozen_copy(win)
                        windows.append(win)
                        pieces.append(win[:30] if wi == 0 else win[20:30])
                    committed = frozen_copy(np.concatenate(pieces, axis=0))
                    captures[case['id'], track] = dict(windows=windows, committed=committed)
                    receipts.append(dict(case_id=case['id'], track=track, status='GENERATION_COMPLETE',
                                         frames=60, split='val', cache_id=C.VAL_CACHE_ID, mode='cold_self_history',
                                         conditions_sha256=condition_sha, noise_sha256=noise_sha,
                                         committed_sha256=array_digest(committed), label_payload_reads=0, origin=ORIGIN))
            barrier = C.check_generation_barrier(receipts)
            for row in receipts:
                C.require(row['committed_sha256'] == array_digest(captures[row['case_id'], row['track']]['committed']),
                          'Captured payload differs from its receipt')
            self._events.append(dict(event='all30_synthetic_outputs_bound', phase=self._state))

            # Validate ALL five providers before the first scoring-label callback.
            self._state = 'SOURCE_PREFLIGHT'
            sources = self._source_preflight()
            self._events.append(dict(event='all5_source_metadata_matched', phase=self._state))
            self._state = 'SCORING_INPUT_ASSEMBLY'

            def labels():
                return _synthetic_package(self._call('labels'))

            deferred = C.DeferredScoringLabels(labels, lambda key: copy.deepcopy(sources[key]))
            score_inputs = []
            for case in C.cases():
                label = deferred.assemble(case['id'], receipts)
                for track in C.TRACKS:
                    score_label = copy.deepcopy(label)
                    score_label['target'].setflags(write=False)
                    for value in score_label['statistics'].values():
                        value.setflags(write=False)
                    score_inputs.append(dict(case_id=case['id'], track=track, labels=score_label,
                        prediction=frozen_copy(captures[case['id'], track]['committed']), origin=ORIGIN))
            self._state = 'COMPLETE_SYNTHETIC'
            return dict(status='SYNTHETIC_ORCHESTRATION_PASS_NOT_REAL_RUNTIME_ADMISSION',
                        pair_declarations=paired, loss_previews=previews, generation_barrier=barrier,
                        receipts=receipts, captures=captures, score_inputs=score_inputs,
                        source_metadata_matches_registry=True, real_output_payload_authenticated=False,
                        real_val_arrays_checked=False, real_model_state_authenticated=False,
                        real_RNG_restore_authenticated=False, actual=self.snapshot())
        except BaseException:
            stopped_phase = self._state
            self._state = 'STOP'
            self._events.append(dict(event='STOP_NO_RETRY', phase=stopped_phase))
            raise
