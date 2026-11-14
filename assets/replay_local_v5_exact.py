"""Side-channel capture through the original runner; bounded exact replay, no training.

Preserves the original 100-window selection/batch shape and stops after window 69.
Archives are immutable. Only a new diagnostic directory and a new result tag are used.
"""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import local_v5_pilot as pilot
import server_root_motion_validation as protocol
import runner
from trainers.ddpm_beat_trainer import DDPMTrainer_beat as DDPMTrainer
import datasets.rotation_converter as rotation
from diagnose_local_v5_prefix import grouped_metrics
from probe_local_v5_gradients import state_hash

ROOT = pilot.ROOT
BASE = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA'
OUT = BASE / 'exact_replay_v2'
RANGES = '0:20,1000:20,2000:20,3000:20,4000:20'
SELECTED = (3, 5, 61, 69)
TAG = 'v5A_e4_exact_capture_v2_20260924'


def cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_copy(v) for v in value)
    return value


def to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: to_device(v, device) for k, v in value.items()}
    return value


def rng_snapshot():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'cpu': torch.get_rng_state().clone(),
            'cuda': [s.clone() for s in torch.cuda.get_rng_state_all()]}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state_all(state['cuda'])


def tensor_digest(value):
    digest = hashlib.sha256()
    def visit(item):
        if torch.is_tensor(item):
            tensor = item.detach().cpu().contiguous()
            digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            digest.update(tensor.numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item):
                digest.update(key.encode()); visit(item[key])
        else:
            digest.update(repr(item).encode())
    visit(value)
    return digest.hexdigest()


def replace_prefix(prefix, target, mode):
    """Change only the already-known modality, never introduce future targets."""
    if mode not in ('rolling', 'gt_gesture', 'gt_expression', 'gt_both'):
        raise ValueError(mode)
    result = cpu_copy(prefix)
    for start, stop, enabled in ((0, 141, mode in ('gt_gesture', 'gt_both')),
                                 (141, 192, mode in ('gt_expression', 'gt_both'))):
        if enabled:
            mask = result['outpainting_mask'][..., start:stop]
            result['gt'][..., start:stop] = torch.where(
                mask, target[..., start:stop], result['gt'][..., start:stop])
    return result


def exported(raw, dataset):
    denorm = raw * dataset.motion_std + dataset.motion_mean
    aa = denorm[..., :141].reshape(-1, 47, 3)
    euler = rotation.axis_angle_to_euler_angles(aa).reshape(1, 34, 141) * (180 / np.pi)
    return ((euler - dataset.mean_pose) / dataset.std_pose).numpy()[0], denorm.numpy()[0, :, 141:]


def physical_difference(raw, saved_euler, dataset):
    # Use the effective normalization (including its 0.01 floor), not raw statistics.
    aa = (raw[..., :141].numpy() * dataset.motion_std[:141] + dataset.motion_mean[:141]).reshape(-1, 3)
    euler = (saved_euler * dataset.std_pose + dataset.mean_pose).reshape(-1, 3)
    r1 = Rotation.from_rotvec(aa).as_matrix()
    r2 = Rotation.from_euler('XYZ', euler, degrees=True).as_matrix()
    return float(np.rad2deg(Rotation.from_matrix(r1.swapaxes(-1, -2) @ r2).magnitude()).max())


class CaptureComplete(Exception):
    pass


def main():
    OUT.mkdir(exist_ok=False)
    started = time.perf_counter()
    def save(name, value):
        with (OUT / name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2)
    def status(stage, **extra):
        value = {'stage': stage, 'seconds': time.perf_counter() - started, **extra}
        (OUT / 'status.json').write_text(json.dumps(value, indent=2), encoding='utf-8')
        print(json.dumps(value), flush=True)
    try:
        checkpoint = ROOT / 'checkpoints/beat' / pilot.PILOT / 'model/ckpt_e004.tar'
        audit = json.loads((BASE / 'checkpoint_audit.json').read_text())
        expected = next(x['sha256'] for x in audit['files'] if x['name'] == checkpoint.name)
        assert pilot.file_hash(checkpoint) == expected
        assert pilot.code_fingerprint() == audit['training_code_sha256']
        jobs = json.loads((BASE / 'jobs.json').read_text())
        archived = Path(jobs[1]['root'])
        protocol.EXPERIMENT, protocol.CACHE_NAME = pilot.PILOT, pilot.CACHE
        protocol.PREFIX_FRAMES, protocol.COMMIT_FRAMES, protocol.LOOKAHEAD_FRAMES = 20, 10, 4
        protocol.configure_base('sequential', checkpoint.name)
        args = protocol.base.build_args(blend=0, tag=TAG, ranges=RANGES, output_gt=False)
        args[args.index('--workers') + 1] = '0'
        args.extend(('--seed', '1234'))
        result = ROOT / protocol.base.result_relative(TAG, output_gt=False)
        assert not result.exists(), 'Preserve existing result'
        save('protocol.json', {'checkpoint_sha256': expected, 'code_sha256': pilot.code_fingerprint(),
             'runner_argv': args[1:], 'original_tag': jobs[1]['tag'], 'capture_stop_output_index': 69,
             'batch_size': 60, 'selected_output_indices': SELECTED, 'postprocessing': False,
             'torch': torch.__version__, 'cuda': torch.version.cuda,
             'gpu': torch.cuda.get_device_name(0), 'OMP_NUM_THREADS': os.getenv('OMP_NUM_THREADS')})
        context, captures, raw_outputs, checks = {}, {}, [], []
        original_test, original_generate = DDPMTrainer.test, DDPMTrainer.generate_batch

        def observed_test(trainer, dataset):
            context.update(trainer=trainer, dataset=dataset)
            return original_test(trainer, dataset)

        def observed_generate(trainer, audio_emb, p_id, dim_pose, add_cond={}, inpaint_dict=None):
            index = len(raw_outputs)
            before_rng = rng_snapshot()
            input_values = {'audio_emb': audio_emb, 'p_id': p_id,
                            'dim_pose': dim_pose, 'add_cond': add_cond, 'inpaint_dict': inpaint_dict}
            result = original_generate(trainer, **input_values)
            after_rng = rng_snapshot()
            raw = cpu_copy(result)
            assert torch.isfinite(raw).all()
            data = context['dataset']
            pose, face = exported(raw, data)
            ref_pose = np.load(archived / 'gesture' / f'{index:05d}.npy')
            ref_face = np.load(archived / 'expression' / f'{index:05d}.npy')
            row = {'index': index, 'pose_export_max_abs': float(np.max(np.abs(pose - ref_pose))),
                   'face_max_abs': float(np.max(np.abs(face - ref_face))),
                   'raw_to_archived_rotation_max_deg': physical_difference(raw, ref_pose, data)}
            checks.append(row)
            assert row['pose_export_max_abs'] < 1e-4 and row['face_max_abs'] <= 1e-6, row
            assert row['raw_to_archived_rotation_max_deg'] < .001, row
            raw_outputs.append(raw)
            if index in SELECTED:
                batch = data[index]
                target = torch.cat((batch['pose_axis_angle'], batch['facial']), dim=-1)[None]
                capture = {'inputs': cpu_copy(input_values), 'rng_before': before_rng,
                           'rng_after': after_rng, 'output': raw, 'target': target,
                           'previous_raw': raw_outputs[index - 1], 'cache_index': data.indices[index],
                           'output_index': index, 'input_sha256': tensor_digest(input_values)}
                captures[index] = capture
                torch.save(capture, OUT / f'capture_{index:05d}.pt')
            # Side-channel export, hashing, dataset reads, and saves must not consume RNG.
            now = rng_snapshot()
            assert torch.equal(now['cpu'], after_rng['cpu'])
            assert all(torch.equal(a, b) for a, b in zip(now['cuda'], after_rng['cuda']))
            status('CAPTURING', windows=len(raw_outputs), latest_match=row)
            if index == 69:
                raise CaptureComplete()
            return result

        DDPMTrainer.test, DDPMTrainer.generate_batch = observed_test, observed_generate
        previous_argv = sys.argv
        try:
            sys.argv = args[1:]
            runner.main()
            raise RuntimeError('Expected bounded capture stop was not reached')
        except CaptureComplete:
            pass
        finally:
            DDPMTrainer.test, DDPMTrainer.generate_batch = original_test, original_generate
            sys.argv = previous_argv
        save('capture_checks.json', checks)
        torch.save(torch.cat(raw_outputs), OUT / 'raw_first70.pt')
        trainer, dataset = context['trainer'], context['dataset']
        before_weights = state_hash(trainer.encoder)
        stats = {'stats__axis_angle_mean.npy': dataset.mean_pose_axis_angle,
                 'stats__axis_angle_std.npy': dataset.std_pose_axis_angle,
                 'stats__facial52__json_std.npy': dataset.std_facial}
        save('runtime_config.json', {k: str(v) if isinstance(v, (Path, torch.device)) else v
                                   for k, v in vars(trainer.opt).items()})
        rows, arrays = [], {}
        # Two independently selected symptoms; other two exact captures remain available.
        for index in (5, 69):
            capture = captures[index]
            runs = [(mode, 50) for mode in ('rolling', 'gt_gesture', 'gt_expression', 'gt_both')]
            if index == 69:
                runs += [('rolling', 100), ('rolling', 200)]
            for mode, steps in runs:
                inputs = cpu_copy(capture['inputs'])
                inputs['inpaint_dict'] = replace_prefix(inputs['inpaint_dict'], capture['target'], mode)
                inputs = to_device(inputs, trainer.device)
                trainer.diffusion.sample_steps = steps
                restore_rng(capture['rng_before'])
                out = cpu_copy(original_generate(trainer, **inputs))
                assert torch.isfinite(out).all()
                end = rng_snapshot()
                assert torch.equal(end['cpu'], capture['rng_after']['cpu'])
                assert all(torch.equal(a, b) for a, b in zip(end['cuda'], capture['rng_after']['cuda']))
                known = inputs['inpaint_dict']['outpainting_mask'].cpu()
                torch.testing.assert_close(out[known], inputs['inpaint_dict']['gt'].cpu()[known], rtol=0, atol=0)
                replay_diff = float((out - capture['output']).abs().max())
                if mode == 'rolling' and steps == 50:
                    assert replay_diff == 0, ('Single-window exact replay failed', index, replay_diff)
                row = {'output_index': index, 'cache_index': capture['cache_index'], 'mode': mode,
                       'steps': steps, 'max_abs_from_original_raw': replay_diff,
                       'metrics': grouped_metrics(out.numpy(), capture['target'].numpy(), stats)}
                rows.append(row); arrays[f'{index}__{mode}__{steps}'] = out.numpy()
                status('INTERVENTION', latest=row)
            arrays[f'{index}__target'] = capture['target'].numpy()
            assert tensor_digest(capture['inputs']) == capture['input_sha256']
        trainer.diffusion.sample_steps = 50
        after_weights = state_hash(trainer.encoder)
        assert before_weights == after_weights
        assert all(p.grad is None for p in trainer.encoder.parameters())
        assert pilot.file_hash(checkpoint) == expected
        np.savez_compressed(OUT / 'interventions.npz', **arrays)
        save('report.json', {'status': 'EXACT_REPLAY_AND_BOUNDED_INTERVENTIONS_COMPLETE',
             'matched_archived_windows': len(checks), 'single_window_raw_replay_bitwise_equal': True,
             'max_rotation_difference_deg': max(r['raw_to_archived_rotation_max_deg'] for r in checks),
             'weights_sha256_before': before_weights, 'weights_sha256_after': after_weights,
             'checkpoint_sha256': expected, 'rng_end_states_paired': True, 'rows': rows,
             'scope': 'Two selected windows, original fixed histories and original current-window noise. Oracle-prefix and solver diagnostics, not a quality benchmark or confirmed training cause.',
             'seconds': time.perf_counter() - started})
        status('COMPLETE', windows=70, intervention_calls=len(rows))
    except Exception as error:
        status('FAILED', error=repr(error))
        raise


if __name__ == '__main__':
    main()
