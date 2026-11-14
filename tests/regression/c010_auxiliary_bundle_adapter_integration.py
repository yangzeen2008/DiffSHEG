"""New synthetic orchestration checks only; do not rerun component tests.

Reads only the existing source metadata and protected receipts/code. Every
condition, label, loss scalar, noise draw and window array here is synthetic.
"""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import unittest

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils import c010_auxiliary_bundle_adapter_v1 as A
from utils import c010_auxiliary_bundle_prepare_v1 as C

# Capture BEFORE loading the test's numerical dependencies.
DEFAULT_IMPORT_NUMERICAL = any(k.split('.')[0] in ('numpy', 'torch', 'models', 'trainers', 'datasets') for k in sys.modules)
import numpy as np
import torch

OUT = ROOT/'logs/c010_auxiliary_bundle_adapter_CPU_20261102'
SOURCE = ROOT/'logs/c010_val_fk_source_metadata_CPU_20261102'
COUNTS = {k: 0 for k in ('pair', 'loss', 'conditions', 'window', 'source', 'labels')}
START = time.monotonic()
REGISTRY = None


def bind(path):
    p = Path(path).resolve()
    data = p.read_bytes()
    return dict(path=str(p), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def budget():
    if time.monotonic() - START > 90:
        raise RuntimeError('New integration CPU90s budget')
    if torch.cuda.is_initialized():
        raise RuntimeError('CUDA must remain uninitialized')
    if any(k.split('.')[0] in ('models', 'trainers', 'datasets', 'transformers') for k in sys.modules):
        raise RuntimeError('No research model, trainer, dataset or pretrained import')


def count(name):
    budget()
    COUNTS[name] += 1


class Fixture:
    def __init__(self, fail=None):
        self.fail = fail
        self.outputs, self.noises = {}, {}
        self.leaves = []
        self.bank = None

    def pair(self):
        count('pair')
        x = {k: C.digest('INTEGRATION_SYNTHETIC/' + k) for k in C.MATCH_FIELDS}
        x.update(scope='FULL_ORIGINAL_ENCODER_PARAMETERS', train_cache_id=C.TRAIN_CACHE_ID,
                 adam_step=1510, origin=A.ORIGIN)
        result = (x, dict(x, arm='A_nine'), dict(x, arm='B_four'))
        if self.fail == 'pair':
            result[2]['initial_rng_state_sha256'] = C.digest('mismatch')
        return result

    def loss(self, arm):
        count('loss')
        weights = (1000, 1000, 250, 500, 100, 1000, 500, 100, 100)
        leaves = [torch.tensor(float(i+1), requires_grad=True) for i in range(9)]
        self.leaves.extend(leaves)
        terms = {name: leaf.square()*w for name, leaf, w in zip(C.ORIGINAL_TERMS, leaves, weights)}
        if self.fail == 'loss' and arm == 'B_four':
            terms['loss_model_pred'] = terms['loss_model_pred'] * 2
        total = terms[C.ORIGINAL_TERMS[0]].clone()
        for name in C.ORIGINAL_TERMS[1:]:
            total = total + terms[name]
        return dict(origin=A.ORIGIN, terms=terms, original_total=total)

    def conditions(self):
        count('conditions')
        indices = np.array(C.OPENED_INDICES[::-1], dtype=np.int64)
        self.bank = dict(indices=indices, aud_feat=np.zeros((100,34,128),np.float32),
                         pretrain_aud_feat=np.zeros((100,34,1024),np.float32), id=np.zeros((100,1),np.int32))
        ids = {int(r['source_key'][-5:]): int(r['clip'].split('_')[0])-1 for r in REGISTRY['sources']}
        for pos, index in enumerate(indices):
            self.bank['aud_feat'][pos].fill(float(index))
            self.bank['pretrain_aud_feat'][pos].fill(float(index)+.25)
            self.bank['id'][pos] = ids[(int(index)//1000)*1000]
        return dict(origin=A.ORIGIN, package=self.bank)

    def window(self, track, case, wi, features, history, noise):
        count('window')
        assert set(features) == C.CONDITION_KEYS
        index = case['window_indices'][wi]
        assert features['indices'].tolist() == [index]
        assert np.all(features['aud_feat'] == index) and np.all(features['pretrain_aud_feat'] == index+.25)
        assert not any(v.flags.writeable for v in features.values())
        assert not any(v.flags.writeable for v in noise.values())
        key = (case['id'], wi)
        noise_digest = A.feature_digest(noise)
        if key in self.noises:
            assert self.noises[key] == noise_digest
        self.noises[key] = noise_digest
        if wi:
            assert not history.flags.writeable
            assert np.array_equal(history, self.outputs[case['id'], track, wi-1][10:30])
        else:
            assert history is None
        if self.fail == 'mutate':
            features['aud_feat'].setflags(write=True)
            features['aud_feat'][0,0,0] += 1
        value = C.TRACKS.index(track)*1000 + wi*100
        window = np.full((34,192), value, np.float32)
        if history is not None:
            window[:20] = history
        # Deliberate unused lookahead sentinel must never enter later histories/commits.
        window[30:] = -999999
        if self.fail == 'history' and wi == 1:
            window[0,0] += 1
        self.outputs[case['id'], track, wi] = window.copy()
        return dict(origin=A.ORIGIN, window=window)

    def source(self, key):
        count('source')
        row = next(r for r in REGISTRY['sources'] if r['source_key'] == key)
        source = copy.deepcopy(row['source'])
        if self.fail == 'source' and key == 'val_chain_04000':
            # Borrow a different source's geometry, preserving all other declarations.
            source = copy.deepcopy(REGISTRY['sources'][0]['source'])
        return dict(cache_id=C.VAL_CACHE_ID, source_key=key,
                    source_binding_sha256=row['source_binding_sha256'], source=source)

    def labels(self):
        count('labels')
        targets = []
        for si in range(5):
            sequence = np.arange(224*192, dtype=np.float32).reshape(224,192) + np.float32(si*100000)
            for wi in range(20):
                targets.append(sequence[wi*10:wi*10+34])
        package = dict(indices=np.array(C.OPENED_INDICES, dtype=np.int64), target=np.stack(targets),
                       sem=np.zeros((100,34),np.float32), aa_mean=np.zeros(141,np.float32),
                       aa_std=np.ones(141,np.float32), face_mean=np.zeros(51,np.float32),
                       face_std=np.ones(51,np.float32))
        if self.fail == 'labels':
            package['target'][1,0,0] += 1
        return dict(origin=A.ORIGIN, package=package)

    def adapter(self, contract=None):
        return A.DisabledAdapter(pair_provider=self.pair, loss_provider=self.loss, condition_provider=self.conditions,
                                 window_backend=self.window, source_provider=self.source, label_provider=self.labels,
                                 source_registry=REGISTRY, contract=contract)


class NewOrchestrationChecks(unittest.TestCase):
    def check_stop(self, adapter):
        before = adapter.snapshot()
        self.assertEqual(before['state'], 'STOP')
        with self.assertRaises(ValueError):
            adapter.rehearse_synthetic(origin=A.ORIGIN)
        self.assertEqual(adapter.snapshot(), before)

    def test_default_and_real_entry_never_invoke_providers(self):
        self.assertFalse(DEFAULT_IMPORT_NUMERICAL)
        a = Fixture().adapter()
        with self.assertRaisesRegex(RuntimeError, 'REAL_EXECUTION_DISABLED'):
            a.run()
        self.assertEqual(a.snapshot()['state'], 'NEW')
        self.assertFalse(any(a.snapshot()['attempts'].values()))

    def test_complete_panel_own_histories_noise_pairing_and_deferred_labels(self):
        f = Fixture(); a = f.adapter(); r = a.rehearse_synthetic(origin=A.ORIGIN)
        s = a.snapshot()
        self.assertEqual(s['state'], 'COMPLETE_SYNTHETIC')
        self.assertEqual(s['attempts'], dict(pair=1, loss=2, conditions=1, window=120, source=5, labels=1))
        self.assertEqual(len(r['receipts']), 30); self.assertEqual(len(r['score_inputs']), 30)
        markers = [e.get('event') for e in s['events']]
        label_index = next(i for i,e in enumerate(s['events']) if e.get('provider') == 'labels')
        self.assertLess(markers.index('all30_synthetic_outputs_bound'), markers.index('all5_source_metadata_matched'))
        self.assertLess(markers.index('all5_source_metadata_matched'), label_index)
        self.assertTrue(r['loss_previews']['A_nine']['selected_is_original_object'])
        self.assertLess(r['loss_previews']['B_four']['selected_total'], r['loss_previews']['A_nine']['selected_total'])
        self.assertTrue(all(v.grad is None for v in f.leaves))
        for item in r['score_inputs']:
            case = C.case_by_id(item['case_id']); si = C.STARTS.index(case['window_indices'][0])
            want = np.arange(60*192,dtype=np.float32).reshape(60,192)+np.float32(si*100000)
            self.assertTrue(np.array_equal(item['labels']['target'], want))
            self.assertFalse(item['labels']['target'].flags.writeable)
            self.assertFalse(item['prediction'].flags.writeable)
            self.assertFalse(np.any(item['prediction'] == -999999))
            track = item['track']; windows = [f.outputs[item['case_id'],track,i] for i in range(4)]
            expected = np.concatenate([windows[0][:30]]+[w[20:30] for w in windows[1:]])
            self.assertTrue(np.array_equal(item['prediction'], expected))
        self.assertFalse(s['execution_enabled']); self.assertFalse(s['training_authorized'])
        before = a.snapshot()
        with self.assertRaises(ValueError): a.rehearse_synthetic(origin=A.ORIGIN)
        self.assertEqual(a.snapshot(), before)

    def test_pair_failure_precedes_graphs_features_and_labels(self):
        a = Fixture('pair').adapter()
        with self.assertRaisesRegex(ValueError, 'Paired metadata mismatch'): a.rehearse_synthetic(origin=A.ORIGIN)
        self.assertEqual(a.snapshot()['attempts'], dict(pair=1, loss=0, conditions=0, window=0, source=0, labels=0))
        self.check_stop(a)

    def test_matched_loss_preview_failure_precedes_condition_reads(self):
        a = Fixture('loss').adapter()
        with self.assertRaisesRegex(ValueError, 'matched-draw'): a.rehearse_synthetic(origin=A.ORIGIN)
        self.assertEqual(a.snapshot()['attempts'], dict(pair=1, loss=2, conditions=0, window=0, source=0, labels=0))
        self.check_stop(a)

    def test_broken_history_stops_generation_before_source_or_labels(self):
        a = Fixture('history').adapter()
        with self.assertRaisesRegex(ValueError, 'Own committed'): a.rehearse_synthetic(origin=A.ORIGIN)
        self.assertEqual(a.snapshot()['attempts'], dict(pair=1, loss=2, conditions=1, window=2, source=0, labels=0))
        self.check_stop(a)

    def test_mutating_feature_callback_is_stopped_before_second_window(self):
        a = Fixture('mutate').adapter()
        with self.assertRaisesRegex(ValueError, 'mutated supplied'): a.rehearse_synthetic(origin=A.ORIGIN)
        self.assertEqual(a.snapshot()['attempts'], dict(pair=1, loss=2, conditions=1, window=1, source=0, labels=0))
        self.check_stop(a)

    def test_fifth_source_mismatch_releases_no_labels(self):
        a = Fixture('source').adapter()
        with self.assertRaisesRegex(ValueError, 'borrowed skeleton'): a.rehearse_synthetic(origin=A.ORIGIN)
        self.assertEqual(a.snapshot()['attempts'], dict(pair=1, loss=2, conditions=1, window=120, source=5, labels=0))
        self.check_stop(a)

    def test_label_assembly_failure_keeps_completed_generation_and_stops(self):
        a = Fixture('labels').adapter()
        with self.assertRaisesRegex(ValueError, 'overlaps'): a.rehearse_synthetic(origin=A.ORIGIN)
        self.assertEqual(a.snapshot()['attempts'], dict(pair=1, loss=2, conditions=1, window=120, source=5, labels=1))
        self.assertEqual(len(a.snapshot()['generation_receipts']), 30)
        self.check_stop(a)

    def test_activation_edit_cannot_bypass_disabled_contract(self):
        contract = C.disabled_contract(); contract['execution_enabled'] = True
        a = Fixture().adapter(contract)
        with self.assertRaisesRegex(ValueError, 'Exact disabled'): a.rehearse_synthetic(origin=A.ORIGIN)
        self.assertFalse(any(a.snapshot()['attempts'].values()))
        self.check_stop(a)


def main():
    global REGISTRY
    if OUT.exists():
        raise RuntimeError('Exclusive new integration output; no automatic rerun')
    OUT.mkdir()
    # Audit only after numerical imports, so library startup cannot obscure payload access.
    forbidden = ('.npz', '.npy', '.tar', '.pth', '.pt', '.ckpt', '.bvh', '.mdb')
    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            name = os.fsdecode(args[0]).lower()
            if name.endswith(forbidden) or 'sealed' in name or name.endswith(('data.mdb','lock.mdb')):
                raise RuntimeError('Forbidden real payload open: '+name)
    sys.addaudithook(audit)
    prior = json.loads((SOURCE/'final_handoff_v1.json').read_text(encoding='utf-8'))
    registry_path = SOURCE/'source_registry_v1.json'
    expected = next(b for b in prior['artifacts'] if Path(b['path']) == registry_path)
    assert bind(registry_path) == expected
    REGISTRY = json.loads(registry_path.read_text(encoding='utf-8'))
    # Existing metadata only; verify the five source files still match the registry.
    for row in REGISTRY['sources']:
        assert bind(row['source_binding']['path']) == row['source_binding']
    for b in prior['protected_unchanged']:
        assert bind(b['path']) == b
    for path in (ROOT/'utils/c010_auxiliary_bundle_adapter_v1.py', Path(__file__)):
        ast.parse(path.read_text(encoding='utf-8'))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(NewOrchestrationChecks)
    with (OUT/'test_output_v1.txt').open('x', encoding='utf-8') as stream:
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    budget()
    preserved = []
    for b in prior['protected_unchanged']:
        assert bind(b['path']) == b
        preserved.append(b)
    report = dict(status='PASS_NEW_SYNTHETIC_ORCHESTRATION_ONLY' if result.wasSuccessful() else 'FAIL_NO_AUTOMATIC_RETRY',
                  checks=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                  provider_attempts=COUNTS, default_import_numerical_dependencies=DEFAULT_IMPORT_NUMERICAL,
                  CUDA_initialized=torch.cuda.is_initialized(), real_model_calls=0, real_parameter_VJPs=0,
                  synthetic_VJPs=0, optimizer_updates=0, new_quality_scores=0, real_payload_reads=0,
                  old_component_tests_rerun=False, CPU_wall_seconds=time.monotonic()-START,
                  input_bindings=[expected, bind(ROOT/'utils/c010_auxiliary_bundle_prepare_v1.py')],
                  code_bindings=[bind(ROOT/'utils/c010_auxiliary_bundle_adapter_v1.py'),bind(Path(__file__))],
                  protected_unchanged=preserved, real_runtime_implemented=False, execution_ready=False,
                  training_authorized=False, new_repair_admitted=False, queue_created=False)
    with (OUT/'CPU_result_v1.json').open('x', encoding='utf-8') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(report,ensure_ascii=False))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == '__main__':
    main()
