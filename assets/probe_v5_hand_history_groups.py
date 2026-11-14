"""E143: local fixed-state finger/rest-history factorial; no training or server use."""
from pathlib import Path
import argparse
import gc
import json
import os
import time
import numpy as np
import torch
import run_v5_hand_field_preservation_remote_v1 as r
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS as NAMES

ROOT = r.ROOT
SOURCE = r.OUT
PRIOR = SOURCE.parent / 'hand_history_factorial_v1'
OUT = SOURCE.parent / 'hand_history_groups_v1'
OFFSETS = (1, 5, 10, 15, 19)
MODELS = ('e9', 'gesture_only')
# 00/11 are controls; the two mixed cells are evaluated afterwards.
CELLS = ('00', '11', '10', '01')
FINGERS = [i for i, n in enumerate(NAMES) if n.startswith(('RHand', 'LHand')) and n not in ('RHand', 'LHand')]
CHANNELS = [3*j+k for j in FINGERS for k in range(3)]
REST = [i for i in range(141) if i not in CHANNELS]
CAP_SECONDS = 600


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(name, value):
    path = OUT / name
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(temp, path)


def mixed_context(old, new, cell):
    """Swap complete axis-angle triplets; face is identical and retained from old."""
    assert old.shape == new.shape and old.shape[-2:] == (20, 192)
    np.testing.assert_array_equal(old[..., 141:], new[..., 141:])
    result = old.copy()
    if cell[0] == '1':
        result[..., CHANNELS] = new[..., CHANNELS]
    if cell[1] == '1':
        result[..., REST] = new[..., REST]
    return result


def prepare():
    assert not OUT.exists(), 'Do not overwrite a frozen experiment'
    assert len(FINGERS) == 36 and len(CHANNELS) == 108 and len(REST) == 33
    assert sorted(CHANNELS + REST) == list(range(141))
    assert read(PRIOR/'verification.json')['status'] == 'PASS'
    assert read(SOURCE/'verification.json')['status'] == 'PASS'
    original = read(SOURCE/'protocol.json')
    report = read(SOURCE/'report.json')
    assert r.sources() == original['source_hashes']
    assert r.cache_bindings() == original['cache_bindings']
    checkpoints = {'e9': r.PARENT, 'gesture_only': ROOT/'checkpoints/beat/beat_FM_aa_principal_v5_hand_field_preservation_gesture_only_remote_v1/model/ckpt_e014.tar'}
    expected = {'e9': r.PARENT_SHA, 'gesture_only': report['endpoints']['gesture_only']['sha256']}
    for label, path in checkpoints.items():
        assert r.digest(path) == expected[label]
    inputs = [SOURCE/name for name in ('config.json', 'protocol.json', 'report.json', 'evaluation_data.npz', 'e9_rolling.npy', 'gesture_only_rolling.npy')]
    prior_report = read(PRIOR/'report.json')
    inputs += [PRIOR/'report.json', PRIOR/'verification.json', ROOT/'paper-workbench/records/2026-09-25-val-source-index-map.json']
    for key, expected_hash in prior_report['output_hashes'].items():
        path = PRIOR/(key+'.npy')
        assert r.digest(path) == expected_hash
        inputs.append(path)
    assert r.digest(SOURCE/'evaluation_data.npz') == report['evaluation_data_sha256']
    for label in MODELS:
        assert r.digest(SOURCE/(label+'_rolling.npy')) == report['evaluation'][label]['outputs']['rolling']
    # Synthetic selector contract does not invoke the network or read new cases.
    old = np.arange(2*20*192, dtype=np.float32).reshape(2, 20, 192)
    new = old.copy(); new[..., :141] += 10
    for cell in CELLS:
        actual = mixed_context(old, new, cell)
        np.testing.assert_array_equal(actual[..., CHANNELS], (new if cell[0]=='1' else old)[..., CHANNELS])
        np.testing.assert_array_equal(actual[..., REST], (new if cell[1]=='1' else old)[..., REST])
        np.testing.assert_array_equal(actual[..., 141:], old[..., 141:])
    OUT.mkdir()
    write('protocol.json', {
        'experiment': 'E-143', 'status': 'FROZEN_BEFORE_MODEL_CALLS',
        'question': 'On the same 25 known fixed states, which history group changes the next-window response: fingers, other gesture joints, or interaction?',
        'design': '2 unchanged models x 2 finger sources x 2 rest-gesture sources x 5 offsets x 5 clips. Face remains identical. Every context is archived preceding [10:30]; no cross-cell rollout.',
        'selection': 'Exactly E142 starts and offsets, no new ranking or clip selection. Post-hoc descriptive interventions, not a candidate quality or generalization test.',
        'starts': r.STARTS, 'offsets': OFFSETS, 'models': MODELS, 'cells': CELLS,
        'cell_bits': ['finger source: 0 E9, 1 E140', 'other gesture source: 0 E9, 1 E140'],
        'finger_joints': [NAMES[i] for i in FINGERS], 'finger_channels': CHANNELS,
        'other_joints': [n for i, n in enumerate(NAMES) if i not in FINGERS], 'other_channels': REST,
        'new_model_windows': 210, 'factorial_windows': 200, 'same_device_repeat_windows': 10,
        'optimizer_updates': 0, 'checkpoint_paths': {k: str(v) for k,v in checkpoints.items()},
        'checkpoint_sha256': expected, 'model_sha256': {'e9': original['parent_model_sha256'], 'gesture_only': report['endpoints']['gesture_only']['model_sha256']},
        'input_hashes': {p.relative_to(ROOT).as_posix(): r.digest(p) for p in inputs},
        'production_source_hashes': r.sources(), 'cache_bindings': r.cache_bindings(),
        'probe_sha256': r.digest(Path(__file__)), 'synthetic_selector_contract': 'PASS',
        'runtime': 'Local Torch 2.1.0+cu121; FP32 deterministic, TF32 off, batch5, seed1234+offset, unchanged RK4/50; zero postprocessing. No SSH or server start.',
        'cross_device_control': {'source': 'E142 server all-E9/all-E140 history for both models', 'max_abs_normalized_output_difference': 0.0001, 'purpose': 'Numerical binding guard only; no bitwise identity assumption across GPUs. All contrasts use newly recomputed local controls.'},
        'resources': {'max_seconds': CAP_SECONDS, 'external_watchdog_seconds': 630, 'max_allocated_mib': 4096, 'min_free_gib': 6, 'allocator_fraction': .35},
        'analysis': 'All cells and all cases: SO(3) pose, speed, jerk, excursion for fingers and arms; seam metrics and exact face invariant; squared-error main effects and interaction. No independent-window statistics or winner selection.',
        'stop': 'Any binding/state/nonfinite/prefix/face/control/repeat failure, time or memory cap stops. Preserve partial evidence; no automatic retry, coefficient changes or training.',
        'limits': 'Mixed joint histories may be off the joint distribution; conditional intervention does not identify total training cause or a deployable repair. First-window no-history failure is unchanged. Sealed outputs and new clips remain unread.'})
    write('status.json', {'stage': 'PREPARED', 'active_model_work': False})
    print('E143_PREPARED', flush=True)


def run():
    protocol = read(OUT/'protocol.json')
    started = time.perf_counter()
    with (OUT/'run_started.json').open('x') as f:
        json.dump({'pid': os.getpid(), 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, f)
    def status(stage, **extra):
        row = {'stage': stage, 'elapsed_seconds': time.perf_counter()-started, 'active_model_work': stage not in ('STOPPED', 'COMPLETE_PENDING_CPU_ANALYSIS'), **extra}
        write('status.json', row); print(json.dumps(row), flush=True)
    def check():
        assert time.perf_counter()-started < CAP_SECONDS, 'Time cap'
        assert torch.cuda.max_memory_allocated()/2**20 <= 4096, 'Memory cap'
    try:
        assert torch.__version__ == '2.1.0+cu121'
        assert r.digest(Path(__file__)) == protocol['probe_sha256']
        assert r.sources() == protocol['production_source_hashes']
        assert r.cache_bindings() == protocol['cache_bindings']
        for rel, expected in protocol['input_hashes'].items():
            assert r.digest(ROOT/rel) == expected, rel
        torch.set_num_threads(4)
        assert torch.cuda.mem_get_info()[0] >= 6*2**30, 'Need 6GiB free local VRAM'
        torch.cuda.set_per_process_memory_fraction(.35)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        cfg = read(SOURCE/'config.json')
        opt = r.make_options(cfg, 'groups_probe', cfg['lr']); opt.mode = 'test'
        validation = r.p.BeatDataset(opt, 'val', build_cache=False)
        batches = [torch.utils.data.default_collate([validation[s+i] for s in r.STARTS]) for i in OFFSETS]
        del validation
        bank = dict(np.load(SOURCE/'evaluation_data.npz', allow_pickle=False))
        for i, batch in zip(OFFSETS, batches):
            np.testing.assert_array_equal(torch.cat((batch['pose_axis_angle'], batch['facial']), -1).numpy(), bank['target'][:, i])
            np.testing.assert_array_equal(batch['audio'].numpy(), bank['audio'][:, i])
        archived = {m: np.load(SOURCE/(m+'_rolling.npy'), allow_pickle=False) for m in MODELS}
        outputs = {}; controls = []; repeats = []
        for model in MODELS:
            check()
            path = Path(protocol['checkpoint_paths'][model])
            assert r.digest(path) == protocol['checkpoint_sha256'][model]
            trainer = r.p.construct(opt)
            saved = torch.load(str(path), map_location='cpu', mmap=True)
            trainer.encoder.load_state_dict(saved['encoder'], strict=True); del saved
            expected = protocol['model_sha256'][model]
            assert r.nested_hash(trainer.encoder.state_dict()) == expected
            trainer.eval_mode()
            def sample(i, batch, cell):
                check(); r.seed(r.EVAL_SEED+i)
                prefix = mixed_context(archived['e9'][:, i-1, 10:30], archived['gesture_only'][:, i-1, 10:30], cell)
                context = torch.zeros(5, 34, 192, device=opt.device)
                context[:, :20] = torch.from_numpy(prefix).to(opt.device)
                mask = torch.zeros_like(context, dtype=torch.bool); mask[:, :20] = True
                condition = {'gt': context, 'outpainting_mask': mask}
                with torch.no_grad():
                    pred = trainer.diffusion.sample_with_inpaint(trainer.encoder, (5,34,192),
                        model_kwargs={'audio_emb': batch['aud_feat'].to(opt.device),
                            'length': torch.full((5,), 34, dtype=torch.long, device=opt.device),
                            'person_id': trainer.one_hot(batch['id'], opt.speaker_dim).to(opt.device),
                            'add_cond': {'pretrain_aud_feat': batch['pretrain_aud_feat'].to(opt.device)},
                            'y': condition, 'pe_type': opt.PE}, inpaint_dict=condition, progress=False, device=opt.device)
                assert torch.isfinite(pred).all() and torch.equal(pred[:, :20], context[:, :20])
                return pred.cpu().numpy()
            for cell in CELLS:
                values = []
                reference = np.load(PRIOR/(model+'__'+('e9' if cell=='00' else 'gesture_only')+'.npy'), allow_pickle=False) if cell in ('00','11') else None
                for wi, (i, batch) in enumerate(zip(OFFSETS, batches)):
                    observed = sample(i, batch, cell); values.append(observed)
                    if reference is not None:
                        delta = float(np.max(np.abs(observed-reference[:, wi])))
                        controls.append({'model': model, 'cell': cell, 'offset': i, 'max_abs_normalized': delta})
                        assert delta <= protocol['cross_device_control']['max_abs_normalized_output_difference'], 'Cross-GPU control guard'
                    if cell == '00' and wi == 0:
                        repeat = sample(i, batch, cell)
                        np.testing.assert_array_equal(repeat, observed)
                        repeats.append({'model': model, 'windows': 5, 'max_abs': 0})
                    status('PROBING', model=model, cell=cell, offset=i)
                key = model+'__'+cell
                outputs[key] = np.stack(values, axis=1)
                np.save(OUT/(key+'.npy'), outputs[key])
            assert r.nested_hash(trainer.encoder.state_dict()) == expected
            assert all(p.grad is None for p in trainer.encoder.parameters())
            del trainer; gc.collect(); torch.cuda.empty_cache()
        for value in outputs.values():
            np.testing.assert_array_equal(value[..., 141:], outputs['e9__00'][..., 141:])
        assert r.sources() == protocol['production_source_hashes'] and r.cache_bindings() == protocol['cache_bindings']
        check()
        write('report.json', {'status': 'COMPLETE_PENDING_CPU_ANALYSIS',
            'output_hashes': {key: r.digest(OUT/(key+'.npy')) for key in outputs},
            'cross_device_controls': controls, 'same_device_repeats': repeats,
            'same_face_all_cells': True, 'model_state_unchanged': True, 'optimizer_updates': 0,
            'new_model_windows': 210, 'factorial_windows': 200,
            'elapsed_seconds': time.perf_counter()-started,
            'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
            'gpu': torch.cuda.get_device_name(), 'sealed_outputs_read': False})
        status('COMPLETE_PENDING_CPU_ANALYSIS')
    except Exception as error:
        status('STOPPED', error=repr(error)); raise


if __name__ == '__main__':
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('prepare','run'))
    args = parser.parse_args()
    (prepare if args.action=='prepare' else run)()
