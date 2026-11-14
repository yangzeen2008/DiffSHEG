"""E140: E9 hand/wrist field preservation on E138 isolated training shell.

Actual production BeatDataset, forward, base loss, accumulation, update, clipping and
RK4 sampler. Only scheduling/logging are local; no broad validation pass during
training, so reserved confirmation candidates remain unread.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
import types
import zipfile
import weakref

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader
import local_v5_pilot as p
from v5_gesture_isolation_contract import install as install_isolation, verify as verify_isolation
import v5_hand_field_preservation_offload as hand_field
from utils.training_safety import accumulation_batch_plan, validate_accumulation_checkpoint
from utils.temporal_training import validate_auxiliary_options

REFERENCE = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/full_cache_lr_pair_v1'
OUT = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1'
PAIRED = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
PARENT = ROOT/'checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar'
PARENT_SHA = '7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9'
CACHE = ROOT/'data/BEAT/beat_cache'/p.CACHE
BRANCHES = {'gesture_only': .00002}
STARTS = (0, 1000, 2000, 3000, 4000)
TRAIN_SECONDS, EVAL_SECONDS, TOTAL_SECONDS = 1800, 900, 4200
PERM_SEED, TRAIN_SEED, EVAL_SEED = 620925, 720925, 1234


def write(name, value):
    target = OUT/name
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temporary, target)


def digest(path):
    return p.file_hash(Path(path))


def nested_hash(value):
    h = hashlib.sha256()
    def visit(x):
        if isinstance(x, torch.Tensor):
            h.update(str((str(x.dtype), tuple(x.shape))).encode())
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x, dict):
            h.update(b'dict')
            for k in sorted(x, key=lambda k: (type(k).__name__, str(k))):
                visit(k); visit(x[k])
        elif isinstance(x, (tuple, list)):
            h.update(type(x).__name__.encode())
            for v in x: visit(v)
        else:
            h.update(repr((type(x).__name__, x)).encode())
    visit(value)
    return h.hexdigest()


def sources():
    files = [f for sub in ('models', 'trainers', 'datasets', 'utils', 'options')
             for f in sorted((ROOT/sub).rglob('*.py'))]
    files += [ROOT/'assets/v5_hand_field_preservation_offload.py', Path(__file__), ROOT/'assets/analyze_v5_hand_field_preservation_remote_v1.py',
              ROOT/'assets/v5_gesture_isolation_contract.py', ROOT/'assets/run_v5_late_lr_pair.py',
              ROOT/'assets/analyze_v5_late_lr_pair.py',
              ROOT/'assets/run_v5_memorization_benchmark.py',
              ROOT/'assets/render_v5_memorization_review.py', ROOT/'assets/sync_v1_bvh_export.py',
              ROOT/'runner.py', ROOT/'assets/local_v5_pilot.py',
              ROOT/'assets/probe_local_v5_gradients.py', ROOT/'assets/train_local_v5_paired_short.py', ROOT/'assets/prepare_v5_hand_field_remote.py', ROOT/'assets/probe_local_prefix_modalities.py', ROOT/'assets/verify_v5_remote_inputs.py']
    return {f.relative_to(ROOT).as_posix(): digest(f) for f in files}


def cache_bindings():
    files = []
    for split in ('train', 'val'):
        base = CACHE/split
        files += [base/'bvh_rot_cache_len34_stride10/motion_manifest.json',
                  base/'aud_feat_cache/hubert_large_ls960_ft/manifest.json',
                  base/'axis_angle_mean.npy', base/'axis_angle_std.npy',
                  base/'facial52/json_mean.npy', base/'facial52/json_std.npy']
    return {f.relative_to(ROOT).as_posix(): digest(f) for f in files}


def prepare():
    input_receipt = json.loads((ROOT/'remote_input_verification.json').read_text())
    assert input_receipt['status'] == 'PASS_HASH_VERIFIED'
    assert torch.__version__ == "2.1.0+cu121", "Use project .venv runtime"
    assert digest(PARENT) == PARENT_SHA
    checkpoint = torch.load(str(PARENT), map_location='cpu', mmap=True)
    cfg = checkpoint['config']
    p.validate_training_logic_checkpoint(cfg)
    validate_accumulation_checkpoint(cfg, 2)
    assert checkpoint['ep'] == 9 and checkpoint['total_it'] == 3010
    assert sorted({int(v['step']) for v in checkpoint['opt_encoder']['state'].values()}) == [1510]
    assert (cfg['batch_size'], cfg['grad_accum_steps'], cfg['lr']) == (128, 2, .0002)
    assert (cfg['fm_prefix_unconditional_prob'], cfg['fm_prefix_context_noise_std']) == (.2, .02)
    assert not any(cfg[k] for k in ('remove_audio', 'remove_style', 'use_single_style',
                                  'addTextCond', 'addEmoCond', 'overlap_len', 'rot_6d'))
    for split, count in (('train', 38468), ('val', 4609)):
        base = CACHE/split
        m = json.loads((base/'bvh_rot_cache_len34_stride10/motion_manifest.json').read_text())
        h = json.loads((base/'aud_feat_cache/hubert_large_ls960_ft/manifest.json').read_text())
        assert m['cache_id'] == h['source_motion_cache_id'] == cfg['motion_cache_ids'][split]
        assert m['sample_count'] == h['sample_count'] == count
        assert p.validate_axis_angle_stats(base) == cfg['axis_angle_stats_id']
    previous = json.loads((REFERENCE/'protocol.json').read_text())
    previous_report = json.loads((REFERENCE/'report.json').read_text())
    assert json.loads((REFERENCE/'completion.json').read_text())['status'] == 'COMPLETE_VERIFIED_NOT_PRODUCTION'
    assert json.loads((REFERENCE/'verification.json').read_text())['status'] == 'PASS'
    for relative, expected in previous['source_hashes'].items():
        assert digest(ROOT/relative) == expected, relative
    assert cache_bindings() == previous['cache_bindings']
    assert previous_report['endpoints']['control']['sha256'] == PARENT_SHA
    assert nested_hash(checkpoint['encoder']) == previous_report['endpoints']['control']['model_sha256']
    assert nested_hash(checkpoint['opt_encoder']) == previous_report['endpoints']['control']['adam_sha256']
    assert digest(REFERENCE/'evaluation_data.npz') == previous_report['evaluation_data_sha256']
    reference_hashes = {name: digest(REFERENCE/name) for name in ('protocol.json','report.json','summary.json','evaluation_data.npz')}
    for mode in ('teacher','rolling'):
        actual = digest(REFERENCE/('control_'+mode+'.npy'))
        assert actual == previous_report['evaluation']['control']['outputs'][mode]
        reference_hashes['control_'+mode+'.npy'] = actual
    OUT.mkdir(exist_ok=False)
    orders = np.stack([torch.randperm(38468, generator=torch.Generator().manual_seed(PERM_SEED+e)).numpy()
                       for e in range(10, 15)])
    np.save(OUT/'epoch_orders.npy', orders)
    protocol = {
        'experiment': 'E-138 late-LR intervention at E9', 'status': 'FROZEN_BEFORE_UPDATES',
        'authorization': 'User continued the concrete E094 proposal: common E9/Adam1510, keep LR vs reduce10x, paired bounded continuation.',
        'question': 'At E9, does reducing LR improve the matched five-epoch continuation while preserving amplitude and rolling fidelity?',
        'timing_boundary': 'Only the LR intervention conditional on the E9 original-LR parent is randomized/paired. This does not establish late-vs-early decay superiority at equal total training: an early-decay E14 arm is not included.',
        'reference_directory': str(REFERENCE), 'reference_hashes': reference_hashes,
        'parent': str(PARENT), 'parent_sha256': PARENT_SHA,
        'parent_model_sha256': nested_hash(checkpoint['encoder']),
        'parent_adam_sha256': nested_hash(checkpoint['opt_encoder']),
        'parent_adam_state_sha256': nested_hash(checkpoint['opt_encoder']['state']),
        'source_hashes': sources(), 'cache_bindings': cache_bindings(),
        'train_count': 38468, 'start_epoch_zero_based': 9, 'additional_epochs': 5,
        'start_adam_step': 1510, 'end_adam_step': 2265,
        'microbatches_per_epoch': 301, 'updates_per_epoch': 151,
        'branches_in_order': BRANCHES, 'microbatch': 128, 'grad_accum_steps': 2,
        'last_microbatch': 68, 'effective_full_batch': 256, 'precision': 'FP32',
        'optimizer': 'Restore complete Adam1510, including all moments and counters; change param-group LR only; clip0.5 via unchanged production update.',
        'training': 'Full 38468 windows every epoch; unchanged formal v5 losses and GT prefix mixture (.2 unconditional, .02 context noise). Actual BeatDataset; no validation, model selection or schedule during training.',
        'epoch_orders_sha256': digest(OUT/'epoch_orders.npy'),
        'training_rng': f'Order randperm seed {PERM_SEED}+epoch. Reset Python/NumPy/Torch/CUDA to {TRAIN_SEED}+epoch*1000+microbatch before each production forward, equally for both branches.',
        'smoke': 'One discarded full256 update from identical E9/Adam1510; compare first actual control and low-LR losses and clipped gradient hashes against smoke. Reload checkpoint file separately for each.',
        'baseline_replay': 'Before any update, exactly replay E9 first5 unconditioned windows plus next5 teacher and next5 rolling windows against E094 control arrays; verify model and full Adam unchanged. Cap180seconds; fail closed.',
        'evaluation_indices': [s+i for s in STARTS for i in range(20)],
        'evaluation': 'Reuse hash-bound E094 control E9 baseline only after exact runtime replay and full GT-data equality. Generate both E14 endpoints on the same100 windows, teacher/rolling, RK4/50,20+10+4, no postprocessing. First window unconditional; later GT20 or own previous[10:30].',
        'evaluation_rng': 'Unchanged E094 schedule: seed1234+window_offset, batch5 independent chains per call. Same seeds for both endpoints and archived E9 baseline.',
        'evaluation_batch_note': 'Five independent chains batched for runtime, unchanged production sample_with_inpaint. 400 newly generated endpoint windows +15 replayed baseline windows; 200 reused baseline windows,600 arrays scored.',
        'evaluation_support': 'Only predicted frames20:30; stitch200 committed frames per chain, exclude each initial20; report each of five chains, arms/fingers, fidelity, excursion, speed, expression. One seed; descriptive regression, no independent confirmation or significance claim.',
        'decision': 'Report lowLR vs matched originalLR and parentE9, including every chain. No new quality gate or automatic promotion. Predeclared descriptive J/V=jerk_ratio/speed_ratio provides amplitude context, not causal/perceptual proof.',
        'reserved_confirmation': 'R016/R017/R052 candidate chains are not read. No full validation/internal epoch validation pass.',
        'max_training_seconds_per_branch': TRAIN_SECONDS,
        'max_evaluation_seconds_per_model_both_modes': EVAL_SECONDS,
        'max_total_seconds': TOTAL_SECONDS, 'max_cuda_allocated_mib': 24576,
        'stop': 'Nonfinite/state/source/cache mismatch/OOM/time cap stops; preserve partial receipts, do not retry, shrink batch, reset Adam or increase budget. Save each endpoint before evaluation.',
        'limitations': 'Single initialization, fixed known100 windows, no independent confirmation. Tests reducing LR at E9, not an equal-budget early-vs-late schedule comparison or optimal timing. No generalization, convergence or naturalness certification.'}
    assert json.loads((PAIRED/'verification.json').read_text())['status'] == 'PASS'
    assert json.loads((PAIRED/'status.json').read_text())['stage'] == 'COMPLETE_VERIFIED_NOT_PRODUCTION'
    paired_protocol = json.loads((PAIRED/'protocol.json').read_text())
    for relative, expected in paired_protocol['source_hashes'].items():
        assert digest(ROOT/relative) == expected, relative
    protocol.update(
        experiment='E-138 full-cache gesture-only late-LR ablation',
        authorization='User approved proceeding with the proposed concrete training-plan/admission workflow. This frozen bounded five-epoch ablation proceeds only after restore, zero-update gradient parity and discarded smoke pass; no long run or sealed confirmation.',
        question='From the same E9/Adam1510 and low LR as E095, can gesture-only optimizer updates retain arm gains while exactly preserving E9 facial outputs?',
        timing_boundary='Not a new continuity loss or a repeat of E024 small-batch screen: full38468, effective256, E9 parent, paired755 updates against archived E095. It does not resolve all jitter mechanisms.',
        optimizer='Keep all parameters in autograd and global norm0.5 clipping, then set non-encoder_ges gradients None before Adam.step; restore every non-gesture buffer after each optimizer step. Gesture steps1510->2265, all frozen Adam states/moments stay exact1510.',
        smoke='Require clipped gradient hash equal archived E095 BEFORE optimizer.step. One isolated discarded update; exact frozen model/buffer/Adam verification, then reload E9. Actual first update must match this smoke.',
        evaluation='200 new endpoint windows: known100 teacher plus rolling. Same RK4/50/20+10+4, first window empty, own history afterwards; all51 face coefficients must equal E9 per value. Compare E9 and archived E095 lowLR, not sealed chains.',
        evaluation_batch_note='200 new endpoint windows +15 parent replay; reuse200 E9 and200 E095 lowLR arrays. No new control training.',
        decision='Relative development gates below only decide whether isolation is promising; never promote or open sealed confirmation automatically. Failed gate stops this candidate, no additional training.',
        relative_gates={'arm_pose_and_interior_jerk_each_improve_vs_e9_percent':5.0,
            'boundary_jerk_not_worse_vs_e9':True,
            'per_clip_pose_jerk_finger_max_regression_percent':5.0,
            'speed_and_excursion_distance_to_gt_not_worse_vs_e9':True,
            'all_face_values_exact_e9':True,
            'first_window_arm_pose_max_regression_percent':5.0},
        long_training_admitted=False,
        uncertainty='Five previously observed clips, four speakers, one seed. No independent naturalness, diversity or generalization confirmation. GT low/high activity is descriptive only, not an online input.',
        paired_hashes={name:digest(PAIRED/name) for name in
            ('protocol.json','verification.json','report.json','summary.json','smoke.json','low_lr_teacher.npy','low_lr_rolling.npy')})
    protocol['runtime'] = {'python':sys.executable,'torch':torch.__version__,'cuda_build':torch.version.cuda}
    protocol['remote_input_verification'] = input_receipt
    protocol['remote_input_verification_sha256'] = digest(ROOT/'remote_input_verification.json')
    protocol['implementation_repair'] = 'v1 stopped before sampling/backward/update: conda Torch2.7.1 injects decoupled_weight_decay=False into Adam groups; CPU audit found moments/step exact. Project Torch2.1.0 has no group changes. v1 source/log/status preserved, no quality results read; same candidate and gates, remaining main-run budget3576seconds. Full runtime replay still required.'
    protocol['implementation_repair_v3'] = 'v2 passed full state,15 replay windows,exact clipped gradient and one discarded isolated smoke, then stopped OOM at microbatch1 with zero retained optimizer updates. The run-scope group loop variable retained discarded smoke parameter tensors. v3 deletes that reference and asserts a weakref is dead after disposal. Same .67 allocator cap/8192MiB allocated cap, batch, candidate and gates. No parameter or quality change; v2 retained. Remaining cumulative main-run budget3495seconds.'
    for key in ('implementation_repair','implementation_repair_v3'):
        protocol.pop(key,None)
    isolation_control = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_gesture_isolation_v3'
    assert json.loads((isolation_control/'verification.json').read_text())['status']=='PASS'
    protocol.update(
        experiment='E-140 E9 hand/wrist field preservation',
        authorization='User approved E139 localization followed by one revised five-epoch full-data trial, then evaluation. No long training or sealed confirmation authorized.',
        question='Can a frozen E9 hand/wrist field reference reduce the hand regressions of E138 while retaining body gains?',
        timing_boundary='Same E9 parent, complete Adam1510, full data/order/RNG/LR/isolation as E138. New training-only field penalty is the sole strategy change.',
        training='Unchanged formal losses plus 1000*mean_per_sample_free_frame(sum114 hand/wrist velocity-field squared differences /192). Reference E9 gesture branch at exactly the same FM input/conditions/dropout; reference is detached and has restored BN buffers and RNG. 38 hand/wrist joints; coefficient equals primary per-channel FM weight. No GT future rewriting or new rollout target.',
        preservation={'joints':list(hand_field.JOINTS),'columns':list(hand_field.COLUMNS),'coefficient':hand_field.COEFFICIENT,'denominator':hand_field.DENOMINATOR,'teacher':PARENT_SHA,
            'teacher_mode':'train, same dropout as student, buffers restored after each call; upstream shared inputs are common',
            'scope':'Training distribution only: 20% no-prefix, 80% noisy GT-prefix. Does not guarantee equality under self-history or full ODE.',
            'coefficient_choice':'One prespecified unit per-channel primary-loss strength; no sweep or retuning on observed outputs.'},
        smoke='Exact first E9 field agreement => zero auxiliary loss and E095/E138 first clipped-gradient parity. Discarded isolated update; zero-update next-forward checks positive finite auxiliary gradient and immutable teacher. Then reload E9.',
        evaluation='200 new endpoint windows, teacher/rolling known100, RK4/50,20+10+4, no postprocessing. Reuse hash-bound E9, E095 and E138 only; independent sealed candidates stay unread.',
        evaluation_batch_note='200 new endpoint windows +15 E9 replay; reuse600 known E9/E095/E138 outputs. No fresh control training.',
        decision='All original E138 joint gates plus global rolling finger pose not worse than E9 and per-clip first-window finger regression <=5%. Failure stops this one candidate without tuning coefficients or adding epochs.',
        limitations='An experiment testing preservation during optimization, not a proven solution to exposure mismatch, naturalness or diversity. Five known clips/four speakers/one seed. The frozen teacher is used only while training.',
        isolation_control_hashes={name:digest(isolation_control/name) for name in ('protocol.json','report.json','summary.json','verification.json','gesture_only_teacher.npy','gesture_only_rolling.npy')})
    protocol['relative_gates'].update(global_rolling_finger_pose_not_worse_vs_e9=True,per_clip_first_window_finger_pose_max_regression_percent=5.0)
    protocol['memory_execution_repair']='v2 stopped at first microbatch base loss, before backward or any optimizer update, after exact15-window replay. Frozen gesture teacher adds GPU residency. v3 moves only that teacher CPU->GPU for its identical GPU forward and back to CPU before student gesture forward. Same FP32/batch/RNG/loss/gates, .67 allocator cap and8192MiB allocation cap. v2 sources and failure kept. Main-run remaining budget3532seconds after67.76second v2.'
    protocol['probe_state_repair']='v3 passed15-window replay, zero initial auxiliary loss, original clipped-gradient parity and a discarded isolated update. Added zero-update train-mode probe then changed student BN before isolation assertion. v4 restores all student buffers around that diagnostic. No candidate, mathematical, batch, or budget expansion; no retained updates in v2/v3. Remaining cumulative main-run budget3461seconds.'
    for key in ('memory_execution_repair', 'probe_state_repair'):
        protocol.pop(key, None)
    protocol.update(
        authorization='User supplied the larger server to continue the previously authorized single five-epoch E140 trial. Resource admission restarted on the server; no additional strategy, long run, or sealed confirmation.',
        remote_execution={'gpu':'RTX4090 48GiB', 'allocation_cap_mib':24576,
            'allocator_fraction':0.60, 'minimum_free_gib':32,
            'teacher':'unchanged v4 CPU offload', 'precision':'FP32, TF32 off',
            'training_cap_seconds':1800, 'each_model_eval_cap_seconds':900,
            'whole_run_cap_seconds':4200,
            'prior_local_attempts':'Preserved as resource failures, not candidate quality evidence.'},
        smoke='One discarded same-server E138 isolated base update, then one discarded preservation update: clipped gradients and base losses must match exactly and initial auxiliary must be zero. Positive auxiliary derivative after update and immutable teacher. Reload E9 before the retained five epochs.',
        baseline_replay='Fifteen E9 windows compared with archived local arrays diagnostically only. Cross-GPU equality is not assumed. Model/full Adam must remain exact; all200 E9 windows regenerated on the same server for every gate.',
        evaluation='Generate fresh same-server E9 and candidate, each known100 teacher+rolling, identical RK4/50, seeds and pure output. Archived E095/E138 outputs are historical descriptive comparisons across hardware, not a matched causal control for the new term.',
        evaluation_batch_note='400 newly generated scored windows plus15 diagnostic replay windows. Two discarded smoke updates; retained training remains755 updates and192340 sample visits.',
        implementation_boundary='Only resource/runtime evidence changes. Same parent, objective, coefficient, full data, order, batch128/accum2, optimizer isolation and quality gates. No cross-hardware bitwise requirement; same-server initial gradient and facial equality remain exact.',
        stop='Nonfinite/source/cache/state mismatch/OOM/time cap stops and retains receipts. No automatic resume, extra epochs, coefficient tuning, or sealed confirmation.')
    write('protocol.json', protocol)
    write('config.json', cfg)
    with zipfile.ZipFile(OUT/'source_snapshot.zip', 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for rel in protocol['source_hashes']: z.write(ROOT/rel, rel)
    write('status.json', {'stage': 'PREPARED'})
    print('E140_PREPARED '+str(OUT), flush=True)


def seed(value):
    random.seed(value); np.random.seed(value); torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def make_options(cfg, label, lr):
    opt = types.SimpleNamespace(**copy.deepcopy(cfg))
    opt.name = 'beat_FM_aa_principal_v5_hand_field_preservation_'+label+'_remote_v1'
    opt.save_root = str(ROOT/'checkpoints/beat'/opt.name)
    opt.model_dir = str(Path(opt.save_root)/'model')
    opt.meta_dir = str(Path(opt.save_root)/'meta')
    opt.lr = lr
    opt.experiment_only_hand_field_preservation = {'coefficient':1000.0,'denominator':192,'joints':list(hand_field.JOINTS),'teacher':PARENT_SHA}
    opt.reset_lr = True
    opt.resume = True
    opt.num_epochs = 15
    opt.device = torch.device('cuda:0')
    opt.ckpt = 'ckpt_e014.tar'
    return opt


def restore(cfg, label, lr, dataset, protocol, preserve=True):
    opt = make_options(cfg, label, lr)
    validate_auxiliary_options(opt)
    p.validate_beat_prefix_options(opt)
    seed(1234)
    opt.mode = 'test'  # Avoid creating a W&B run; all training methods remain unchanged.
    trainer = p.construct(opt)
    opt.mode = 'train'
    state = torch.load(str(PARENT), map_location='cpu', mmap=True)
    trainer.encoder.load_state_dict(state['encoder'], strict=True)
    trainer.opt_encoder = torch.optim.Adam(trainer.encoder.parameters(), lr=cfg['lr'])
    trainer.opt_encoder.load_state_dict(state['opt_encoder'])
    model_hash = nested_hash(trainer.encoder.state_dict())
    adam_hash = nested_hash(trainer.opt_encoder.state_dict())
    assert model_hash == protocol['parent_model_sha256']
    assert adam_hash == protocol['parent_adam_sha256']
    for group in trainer.opt_encoder.param_groups: group['lr'] = lr
    assert nested_hash(trainer.opt_encoder.state_dict()['state']) == protocol['parent_adam_state_sha256']
    normalized = trainer.opt_encoder.state_dict()
    normalized['param_groups'] = copy.deepcopy(normalized['param_groups'])
    for group, old in zip(normalized['param_groups'], state['opt_encoder']['param_groups']):
        group['lr'] = old['lr']
    assert nested_hash(normalized) == protocol['parent_adam_sha256']
    del state, normalized
    trainer.axis_angle_mean = torch.as_tensor(dataset.mean_pose_axis_angle, device=opt.device, dtype=torch.float32)
    trainer.axis_angle_std = torch.as_tensor(np.maximum(dataset.std_pose_axis_angle, .01), device=opt.device, dtype=torch.float32)
    trainer.train_mode()
    trainer.zero_grad([trainer.opt_encoder])
    write(label+'/restore.json', {'model_sha256': model_hash, 'adam_sha256_before_lr': adam_hash,
        'adam_state_unchanged': True, 'actual_lr': [g['lr'] for g in trainer.opt_encoder.param_groups],
        'adam_steps': sorted({int(v['step']) for v in trainer.opt_encoder.state.values()})})
    install_isolation(trainer)
    if not preserve:
        return trainer
    teacher = hand_field.install(trainer)
    trainer._hand_teacher_sha = nested_hash(teacher.state_dict())
    assert trainer._hand_teacher_sha == nested_hash(trainer.encoder.encoder_ges.state_dict())
    return trainer


def feed(trainer, batch):
    motion = torch.cat((batch['pose_axis_angle'], batch['facial']), dim=-1)
    trainer.in_sem = batch['sem'].to(trainer.device)
    cond = {'pretrain_aud_feat': batch['pretrain_aud_feat'].to(trainer.device)}
    trainer.forward([batch['aud_feat'], motion, trainer.one_hot(batch['id'], trainer.opt.speaker_dim)],
                    add_cond=cond, inpaint_dict={})


def finite_state(trainer):
    for v in trainer.encoder.state_dict().values():
        assert torch.isfinite(v).all()
    for st in trainer.opt_encoder.state.values():
        for v in st.values():
            if torch.is_tensor(v): assert torch.isfinite(v).all()


def replay_parent(trainer, protocol):
    started = time.perf_counter()
    adam_before = nested_hash(trainer.opt_encoder.state_dict())
    trainer.eval_mode()
    validation = p.BeatDataset(trainer.opt, 'val', build_cache=False)
    batches = [torch.utils.data.default_collate([validation[s+i] for s in STARTS]) for i in range(2)]
    archived = {mode: np.load(REFERENCE/('control_'+mode+'.npy')) for mode in ('teacher','rolling')}
    first = None
    receipts = []
    with torch.no_grad():
        for mode, offset in (('first',0), ('teacher',1), ('rolling',1)):
            if time.perf_counter()-started > 180: raise TimeoutError('Parent replay budget')
            batch = batches[offset]
            seed(EVAL_SEED+offset)
            gt = torch.cat((batch['pose_axis_angle'],batch['facial']),-1).to(trainer.device)
            context = torch.zeros_like(gt); mask = torch.zeros_like(gt,dtype=torch.bool)
            if offset:
                context[:,:20] = gt[:,:20] if mode=='teacher' else first[:,10:30]
                mask[:,:20] = True
            condition = {'gt':context,'outpainting_mask':mask}
            pred = trainer.diffusion.sample_with_inpaint(trainer.encoder,(5,34,192),
                model_kwargs={'audio_emb':batch['aud_feat'].to(trainer.device),
                    'length':torch.full((5,),34,dtype=torch.long,device=trainer.device),
                    'person_id':trainer.one_hot(batch['id'],trainer.opt.speaker_dim).to(trainer.device),
                    'add_cond':{'pretrain_aud_feat':batch['pretrain_aud_feat'].to(trainer.device)},
                    'y':condition,'pe_type':trainer.opt.PE},
                inpaint_dict=condition,progress=False,device=trainer.device)
            observed = pred.cpu().numpy()
            expected = archived['teacher' if mode=='first' else mode][:,offset]
            assert np.isfinite(observed).all()
            if not offset:
                first = pred
            receipts.append({'mode':mode,'offset':offset,'windows':5,'max_abs_difference':float(np.max(np.abs(observed-expected))), 'exact':bool(np.array_equal(observed,expected))})
    assert nested_hash(trainer.encoder.state_dict()) == protocol['parent_model_sha256']
    assert nested_hash(trainer.opt_encoder.state_dict()) == adam_before == protocol['parent_adam_sha256']
    assert time.perf_counter()-started <= 180
    write('parent_replay.json',{'status':'PASS_RUNTIME_CHECK','model_adam_unchanged':True,
        'seconds':time.perf_counter()-started,'generated_windows':15,'cases':receipts})
    trainer.train_mode()


def _audit_preservation_after_update(trainer, batch):
    seed(TRAIN_SEED+10000)
    feed(trainer,batch)
    logs=trainer.backward_G()
    aux=trainer.loss_hand_field_preservation
    assert torch.isfinite(aux) and float(aux)>0
    grads=torch.autograd.grad(aux,tuple(trainer.encoder.encoder_ges.parameters()),allow_unused=True)
    norm=float(torch.sqrt(sum(g.square().sum() for g in grads if g is not None)))
    assert np.isfinite(norm) and norm>0
    assert all(p.grad is None and p.device.type=='cpu' for p in trainer._hand_teacher.parameters())
    assert nested_hash(trainer._hand_teacher.state_dict())==trainer._hand_teacher_sha
    return {'status':'PASS_NO_UPDATE','auxiliary_loss':float(aux.detach()),'gesture_gradient_norm':norm,
        'teacher_sha256':trainer._hand_teacher_sha,'teacher_exact':True,'extra_optimizer_updates':0}


def audit_preservation_after_update(trainer, batch):
    # A train-mode forward changes student BN even without optimizer updates.
    # This discarded diagnostic must restore those buffers before isolation QA.
    buffers={name:value.detach().clone() for name,value in trainer.encoder.named_buffers()}
    try:
        return _audit_preservation_after_update(trainer,batch)
    finally:
        with torch.no_grad():
            for name,value in trainer.encoder.named_buffers():value.copy_(buffers[name])


def run():
    assert torch.__version__ == '2.1.0+cu121', 'Use project .venv runtime'
    started = time.perf_counter()
    protocol = json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    cfg = json.loads((OUT/'config.json').read_text(encoding='utf-8'))
    assert sources() == protocol['source_hashes']
    assert digest(ROOT/'remote_input_verification.json') == protocol['remote_input_verification_sha256']
    for name, expected in protocol['paired_hashes'].items():
        assert digest(PAIRED/name) == expected, name
    assert cache_bindings() == protocol['cache_bindings']
    assert digest(PARENT) == protocol['parent_sha256']
    for name,expected in protocol['isolation_control_hashes'].items():
        assert digest(ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_gesture_isolation_v3'/name)==expected
    assert digest(OUT/'epoch_orders.npy') == protocol['epoch_orders_sha256']
    for relative, expected in protocol['reference_hashes'].items():
        assert digest(REFERENCE/relative) == expected, relative
    with (OUT/'run_started.json').open('x') as f:
        json.dump({'pid': os.getpid(), 'local_time': time.strftime('%Y-%m-%d %H:%M:%S')}, f)
    def status(stage, **extra):
        value = {'stage': stage, 'elapsed_seconds': time.perf_counter()-started, **extra}
        write('status.json', value); print(json.dumps(value), flush=True)
    def check(stage_started=None, cap=None):
        if time.perf_counter()-started > TOTAL_SECONDS: raise TimeoutError('Total budget')
        if stage_started is not None and time.perf_counter()-stage_started > cap: raise TimeoutError('Stage budget')
        if torch.cuda.max_memory_allocated()/2**20 > 24576: raise RuntimeError('CUDA allocated cap')
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    assert torch.cuda.mem_get_info()[0] >= 32*1024**3, 'Need 32GiB GPU headroom'
    torch.cuda.set_per_process_memory_fraction(0.60)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    orders = np.load(OUT/'epoch_orders.npy')
    for order in orders: assert np.array_equal(np.sort(order), np.arange(38468))
    try:
        status('TRAIN_CACHE_PREFLIGHT')
        opt = make_options(cfg, 'preflight', cfg['lr'])
        train = p.BeatDataset(opt, 'train', build_cache=False)
        assert len(train) == 38468
        p.validate_beat_training_data(train, opt, sample_count=16)
        mutable_order = orders[0].tolist()
        loader = DataLoader(train, batch_size=128, sampler=mutable_order, num_workers=2,
                            pin_memory=True, persistent_workers=True, prefetch_factor=2)
        iterator = iter(loader)
        smoke_batches = [next(iterator), next(iterator)]
        for batch in smoke_batches:
            assert batch['pose_axis_angle'].shape == (128, 34, 141)
            assert batch['pretrain_aud_feat'].shape == (128, 34, 1024)
            assert all(torch.isfinite(batch[k]).all() for k in ('pose_axis_angle', 'facial', 'aud_feat', 'pretrain_aud_feat'))
        del iterator
        write('preflight.json', {'status': 'PASS', 'train_count': len(train), 'workers': 2,
            'batch': 128, 'accumulation': 2, 'order_permutations_complete': True,
            'read_validation_candidates': False, 'cuda_free_mib': torch.cuda.mem_get_info()[0]/2**20})
        status('SAME_SERVER_BASE_GRADIENT_CONTROL')
        control = restore(cfg, 'base_smoke', BRANCHES['gesture_only'], train, protocol, preserve=False)
        control.epoch = 10
        control_grad = {}
        original_step = control.opt_encoder.step
        def control_step(*args, **kwargs):
            control_grad['clipped_gradient_sha256'] = nested_hash({n:v.grad for n,v in control.encoder.named_parameters()})
            return original_step(*args, **kwargs)
        control.opt_encoder.step = control_step
        control_logs = []
        for i, batch in enumerate(smoke_batches):
            seed(TRAIN_SEED+10000+i); feed(control, batch)
            div, step = accumulation_batch_plan(i, 38468, 128, 2, len(batch['id']))
            control_logs.append(control.update(loss_divisor=div, step_optimizer=step))
            check()
        finite_state(control)
        write('base_smoke_isolation.json', verify_isolation(control, 1511))
        write('base_smoke.json', {'status':'PASS_DISCARDED', 'losses':control_logs, **control_grad})
        del control, original_step, control_step
        gc.collect(); torch.cuda.empty_cache()
        status('RESTORE_SMOKE')
        trainer = restore(cfg, 'smoke', cfg['lr'], train, protocol)
        status('REPLAYING_PARENT_WITHOUT_UPDATES')
        replay_parent(trainer, protocol)
        check()
        status('RESTORED_UPDATE_SMOKE')
        for group in trainer.opt_encoder.param_groups:
            group['lr'] = BRANCHES['gesture_only']
        del group  # Do not retain smoke parameter tensors across trainer disposal.
        first_grad = {}
        def capture_first(t, target):
            original = t.opt_encoder.step
            def wrapped(*args, **kwargs):
                if not target:
                    target['clipped_gradient_sha256'] = nested_hash({n: v.grad for n, v in t.encoder.named_parameters()})
                    assert target['clipped_gradient_sha256'] == json.loads((OUT/'base_smoke.json').read_text())['clipped_gradient_sha256'], 'Same-server base gradient mismatch BEFORE update'
                return original(*args, **kwargs)
            t.opt_encoder.step = wrapped
        capture_first(trainer, first_grad)
        smoke_logs = []
        trainer.epoch = 10
        for i, batch in enumerate(smoke_batches):
            seed(TRAIN_SEED+10000+i); feed(trainer, batch)
            div, step = accumulation_batch_plan(i, 38468, 128, 2, len(batch['id']))
            smoke_logs.append(trainer.update(loss_divisor=div, step_optimizer=step))
            check()
        finite_state(trainer)
        assert all(row['loss_hand_field_preservation']==0.0 for row in smoke_logs)
        for new, old in zip(smoke_logs, control_logs):
            assert {k:v for k,v in new.items() if k!='loss_hand_field_preservation'} == old
        write('preservation_smoke.json', audit_preservation_after_update(trainer,smoke_batches[0]))
        smoke_isolation = verify_isolation(trainer, 1511)
        write('smoke_isolation.json', smoke_isolation)
        smoke = {'status': 'PASS_DISCARDED', 'losses': smoke_logs, **first_grad,
                 'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
                 'steps_after_gesture': 1511, 'steps_after_frozen': 1510, 'lr': .00002}
        write('smoke.json', smoke)
        smoke_param_ref = weakref.ref(next(trainer.encoder.parameters()))
        del trainer, smoke_batches
        gc.collect(); torch.cuda.empty_cache()
        assert smoke_param_ref() is None, 'Discarded smoke parameters are still referenced'
        write('smoke_release.json', {'status':'PASS_RELEASED','allocated_mib':torch.cuda.memory_allocated()/2**20,'reserved_mib':torch.cuda.memory_reserved()/2**20})
        endpoints = {}
        for label, lr in BRANCHES.items():
            status('RESTORING_BRANCH', branch=label)
            trainer = restore(cfg, label, lr, train, protocol)
            save_root = Path(trainer.opt.save_root)
            if save_root.exists(): raise FileExistsError(str(save_root))
            Path(trainer.opt.model_dir).mkdir(parents=True)
            Path(trainer.opt.meta_dir).mkdir()
            actual_cfg = {k: str(v) if isinstance(v, torch.device) else v for k, v in vars(trainer.opt).items()}
            (save_root/'local_config.json').write_text(json.dumps(actual_cfg, indent=2))
            first_grad = {}; capture_first(trainer, first_grad)
            training_started = time.perf_counter()
            updates = 0
            epoch_reports = []
            with (OUT/label/'training.jsonl').open('x', encoding='utf-8') as log:
                for epoch in range(10, 15):
                    trainer.epoch = epoch; trainer.train_mode()
                    trainer.zero_grad([trainer.opt_encoder])
                    mutable_order[:] = orders[epoch-10].tolist()
                    total_loss = 0.
                    for i, batch in enumerate(loader):
                        check(training_started, TRAIN_SECONDS)
                        seed(TRAIN_SEED+epoch*1000+i); feed(trainer, batch)
                        div, step = accumulation_batch_plan(i, 38468, 128, 2, len(batch['id']))
                        losses = trainer.update(loss_divisor=div, step_optimizer=step)
                        updates += int(step)
                        row = {'epoch': epoch, 'microbatch': i, 'batch_count': len(batch['id']),
                               'loss_divisor': div, 'optimizer_step': step, 'adam_step': 1510+updates,
                               'rng_seed': TRAIN_SEED+epoch*1000+i, 'losses': losses}
                        log.write(json.dumps(row)+'\n')
                        total_loss += float(trainer.final_loss.detach())*len(batch['id'])
                        if epoch == 10 and i < 2: assert losses == smoke_logs[i], (label, i, 'first losses differ')
                        if epoch == 10 and i == 1:
                            assert first_grad == {'clipped_gradient_sha256': smoke['clipped_gradient_sha256']}
                            write(label+'/first_update.json', {'status': 'PASS', **first_grad, 'actual_lr': lr})
                        if i % 25 == 0:
                            log.flush()
                            status('TRAINING', branch=label, epoch=epoch, microbatch=i,
                                   updates=updates, training_seconds=time.perf_counter()-training_started,
                                   loss=float(trainer.final_loss.detach()))
                    assert i == 300 and len(batch['id']) == 68 and div == 1 and step
                    assert updates == (epoch-9)*151
                    epoch_reports.append({'epoch': epoch, 'samples': 38468,
                        'weighted_mean_loss': total_loss/38468, 'updates': updates})
                    finite_state(trainer); check(training_started, TRAIN_SECONDS)
                    assert nested_hash(trainer._hand_teacher.state_dict()) == trainer._hand_teacher_sha
                    write(label+'/teacher_epoch_'+str(epoch)+'.json', {'status':'PASS_EXACT','sha256':trainer._hand_teacher_sha,'calls':trainer._hand_teacher_calls})
                    write(label+'/isolation_epoch_'+str(epoch)+'.json', verify_isolation(trainer, 1510+updates))
                    write(label+'/epochs.json', epoch_reports)
            assert trainer._hand_teacher_calls == 1505
            train_elapsed = time.perf_counter()-training_started
            assert updates == 755
            steps = sorted({int(v['step']) for v in trainer.opt_encoder.state.values()})
            assert steps == [1510, 2265]
            write(label+'/isolation_final.json', verify_isolation(trainer, 2265))
            status('SAVING_ENDPOINT', branch=label)
            checkpoint = Path(trainer.opt.model_dir)/'ckpt_e014.tar'
            model_hash = nested_hash(trainer.encoder.state_dict())
            adam_hash = nested_hash(trainer.opt_encoder.state_dict())
            trainer.save(str(checkpoint), 14, 4515, None, None, None, 99999, 99999, 0)
            saved = torch.load(str(checkpoint), map_location='cpu', mmap=True)
            assert nested_hash(saved['encoder']) == model_hash
            assert nested_hash(saved['opt_encoder']) == adam_hash
            del saved
            endpoints[label] = {'path': str(checkpoint), 'sha256': digest(checkpoint),
                'model_sha256': model_hash, 'adam_sha256': adam_hash, 'adam_steps': steps,
                'additional_updates': updates, 'training_seconds': train_elapsed,
                'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20}
            write(label+'/endpoint.json', endpoints[label])
            del trainer
            gc.collect(); torch.cuda.empty_cache()
        del loader, train
        gc.collect(); torch.cuda.empty_cache()
        status('PREPARING_KNOWN100_ONLY')
        eval_opt = make_options(cfg, 'evaluation', cfg['lr'])
        validation = p.BeatDataset(eval_opt, 'val', build_cache=False)
        assert len(validation) == 4609
        # Never iterate the full validation dataset: materialize only original100.
        batches = [torch.utils.data.default_collate([validation[s+i] for s in STARTS]) for i in range(20)]
        target = np.stack([torch.cat((b['pose_axis_angle'], b['facial']), -1).numpy() for b in batches], axis=1)
        from utils.window_stitching import audio_windows_are_consecutive
        for i in range(1, 20):
            for ci in range(5):
                assert torch.allclose(batches[i-1]['pose_axis_angle'][ci, 10:], batches[i]['pose_axis_angle'][ci, :24], atol=1e-5, rtol=0)
                assert audio_windows_are_consecutive(batches[i-1]['audio'][ci], batches[i]['audio'][ci], pose_stride=10, pose_fps=15, audio_fps=16000)
        np.savez_compressed(OUT/'evaluation_data.npz', target=target,
            audio=np.stack([x['audio'].numpy() for x in batches], axis=1),
            aa_mean=validation.mean_pose_axis_angle, aa_std=np.maximum(validation.std_pose_axis_angle, .01),
            face_mean=np.load(CACHE/'train/facial52/json_mean.npy'), face_std=np.load(CACHE/'train/facial52/json_std.npy'))
        del validation
        with np.load(OUT/'evaluation_data.npz') as current, np.load(REFERENCE/'evaluation_data.npz') as previous:
            assert set(current.files) == set(previous.files)
            for key in current.files: np.testing.assert_array_equal(current[key],previous[key])
        assert json.loads((OUT/'parent_replay.json').read_text())['status'] == 'PASS_RUNTIME_CHECK'
        eval_reports = {}
        eval_models = [('e9', PARENT)] + [(k, Path(v['path'])) for k,v in endpoints.items()]
        for label, checkpoint in eval_models:
            status('RESTORING_EVALUATION', branch=label)
            eo = make_options(cfg, label, BRANCHES.get(label, cfg['lr']))
            eo.mode = 'test'
            trainer = p.construct(eo)
            saved = torch.load(str(checkpoint), map_location='cpu', mmap=True)
            trainer.encoder.load_state_dict(saved['encoder'], strict=True)
            assert nested_hash(trainer.encoder.state_dict()) == (protocol['parent_model_sha256'] if label=='e9' else endpoints[label]['model_sha256'])
            del saved
            trainer.eval_mode()
            evaluation_started = time.perf_counter()
            modes = {}
            with torch.no_grad():
                for mode in ('teacher', 'rolling'):
                    rows = []; previous = None
                    for i, batch in enumerate(batches):
                        check(evaluation_started, EVAL_SECONDS)
                        seed(EVAL_SEED+i)
                        gt = torch.cat((batch['pose_axis_angle'], batch['facial']), -1).to(eo.device)
                        context = torch.zeros_like(gt); mask = torch.zeros_like(gt, dtype=torch.bool)
                        if i:
                            context[:, :20] = gt[:, :20] if mode == 'teacher' else previous[:, 10:30]
                            mask[:, :20] = True
                        condition = {'gt': context, 'outpainting_mask': mask}
                        # Same production sampler and kwargs as generate_batch; progress only disabled.
                        pred = trainer.diffusion.sample_with_inpaint(trainer.encoder, (5, 34, 192),
                            model_kwargs={'audio_emb': batch['aud_feat'].to(eo.device),
                                'length': torch.full((5,), 34, dtype=torch.long, device=eo.device),
                                'person_id': trainer.one_hot(batch['id'], eo.speaker_dim).to(eo.device),
                                'add_cond': {'pretrain_aud_feat': batch['pretrain_aud_feat'].to(eo.device)},
                                'y': condition, 'pe_type': eo.PE},
                            inpaint_dict=condition, progress=False, device=eo.device)
                        assert pred.shape == (5, 34, 192) and torch.isfinite(pred).all()
                        if i: assert torch.equal(pred[:, :20], context[:, :20])
                        rows.append(pred.cpu().numpy()); previous = pred
                        status('EVALUATING', branch=label, mode=mode, offset=i,
                               evaluation_seconds=time.perf_counter()-evaluation_started)
                    modes[mode] = np.stack(rows, axis=1)
                    np.save(OUT/(label+'_'+mode+'.npy'), modes[mode])
                assert np.array_equal(modes['teacher'][:, 0], modes['rolling'][:, 0])
                for mode in modes:
                    baseline = np.load(OUT/('e9_'+mode+'.npy'))
                    np.testing.assert_array_equal(modes[mode][...,141:], baseline[...,141:])
            check(evaluation_started, EVAL_SECONDS)
            eval_reports[label] = {'seconds': time.perf_counter()-evaluation_started,
                'first_window_teacher_rolling_exact': True,
                'outputs': {m: digest(OUT/(label+'_'+m+'.npy')) for m in modes}}
            write(label+'/evaluation.json', eval_reports[label])
            del trainer, previous, pred
            gc.collect(); torch.cuda.empty_cache()
        assert sources() == protocol['source_hashes'] and cache_bindings() == protocol['cache_bindings']
        check()
        write('report.json', {'status': 'COMPLETE_PENDING_OFFLINE_METRICS', 'endpoints': endpoints,
            'evaluation': eval_reports, 'elapsed_seconds': time.perf_counter()-started,
            'new_endpoint_windows':200,'parent_replay_windows':15,'new_baseline_windows':200,'reused_baseline_windows':0,
            'source_unchanged': True, 'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
            'evaluation_data_sha256': digest(OUT/'evaluation_data.npz')})
        status('COMPLETE_PENDING_OFFLINE_METRICS')
    except Exception as error:
        status('STOPPED', error=repr(error))
        write('failure.json', {'error': repr(error), 'elapsed_seconds': time.perf_counter()-started})
        raise


if __name__ == '__main__':
    os.chdir(ROOT)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('prepare', 'run'))
    args = ap.parse_args()
    (prepare if args.action == 'prepare' else run)()
