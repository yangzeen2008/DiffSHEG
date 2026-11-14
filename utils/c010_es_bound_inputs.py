"""Bound opened inputs with lazy labels; import is standard-library only.

The real parent and arrays are read only inside explicit future worker calls.
Tests can use separate tiny fixture files; they never touch real bank payloads.
"""
import hashlib
import io
import json
from pathlib import Path

from utils.c010_es_control_driver import ROOT, PROTOCOL_SHA256, require

DATA = ROOT/'logs/c010_arm_opened_bank_adapter_20261024/export_v3'
CONFIG = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1/config.json'


def checked_bytes(binding, *, root=None, cap=None, check_budget=lambda: None):
    p = Path(binding['path']).resolve(strict=True)
    if root is not None:
        require(p.is_relative_to(Path(root).resolve(strict=True)), 'Bound input escaped selected folder')
    require(type(binding['bytes']) is int and binding['bytes'] >= 0, 'Bound byte count required')
    if cap is not None:
        require(binding['bytes'] <= cap, 'Bound input exceeds role size cap')
    check_budget()
    # Hash and parse exactly the SAME bytes; reject replacement/truncation.
    with p.open('rb') as f:
        raw = f.read(binding['bytes']+1)
    check_budget()
    require(len(raw) == binding['bytes'] and hashlib.sha256(raw).hexdigest() == binding['sha256'],
            'Bound content changed: '+str(p))
    return raw


def stream_verify(binding, *, check_budget):
    p = Path(binding['path']).resolve(strict=True)
    h, size = hashlib.sha256(), 0
    check_budget()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            size += len(block)
            require(size <= binding['bytes'], 'Oversized bound streamed input')
            h.update(block); check_budget()
    require(size == binding['bytes'] and h.hexdigest() == binding['sha256'], 'Streamed input binding changed')


class BoundInputs:
    def __init__(self, plan, *, data_root=DATA, check_budget, read_receipt):
        self.plan, self.root, self.check = plan, Path(data_root).resolve(strict=True), check_budget
        self.read_receipt, self.payload_reads = read_receipt, 0

    def conditions(self, row, *, device):
        import zipfile
        import numpy as np
        import torch
        from utils.c010_arm_opened_bank_adapter import FEATURE_SHAPES, _validate_features
        b = row['generation_binding_copied_from_manifest']
        raw = checked_bytes(b, root=self.root/'generation', cap=1 << 20, check_budget=self.check)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            require(len(z.namelist()) == len(FEATURE_SHAPES)
                    and set(z.namelist()) == {k+'.npy' for k in FEATURE_SHAPES}, 'Exact condition-only archive members')
            require(sum(x.file_size for x in z.infolist()) < 1 << 20, 'Bounded condition expansion')
            for key, shape in FEATURE_SHAPES.items():
                with z.open(key+'.npy') as f:
                    require(np.lib.format.read_magic(f) == (1, 0), 'Original simple condition NPY required')
                    actual, fortran, dtype = np.lib.format.read_array_header_1_0(f)
                    require(actual == shape and not fortran and dtype == np.dtype(
                        'int64' if key in ('indices', 'length') else 'float32'), 'Exact condition header required')
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            arrays = {k:z[k] for k in FEATURE_SHAPES}
        _validate_features(arrays)
        require(arrays['indices'].tolist() == row['window_indices']
                and np.all(arrays['person_id'][:,0,row['speaker_bank_value']] == 1), 'Bound source condition identity')
        # Lookup seed is part of the fixed old export, not the new draw PRNG.
        lookup = row.get('noise_seed', row.get('noise_seeds', [None])[0])
        windows = []
        for i in range(4):
            tensor = lambda key: torch.from_numpy(arrays[key][i].copy()).to(device)
            windows.append(dict(audio_emb=tensor('audio_emb'), person_id=tensor('person_id'),
                length=tensor('length'), add_cond={'pretrain_aud_feat':tensor('pretrain_aud_feat')}, pe_type='pe_sinu'))
        identity = {k:row[k] for k in ('clip','source_speaker_id','window_indices')}
        identity['seed'] = lookup
        self.check()
        require(all(identity[k] == row[k] for k in ('clip', 'source_speaker_id', 'window_indices')),
                'Bound feature identity mismatch')
        return windows, identity

    def _label(self, row, identity):
        matches = [b for b in row['label_bindings_copied_from_manifest'] if b['identity'] == identity]
        require(len(matches) == 1, 'One exact bound opened label required')
        raw = checked_bytes(matches[0], root=self.root/'scoring', cap=1 << 20, check_budget=self.check)
        from utils.c010_arm_screen_gate import _parse_json
        label = _parse_json(raw)
        require(label['schema'] == 'c010_arm_zero_update_labels_v1' and label['origin'] == 'prospective_capture'
                and label['identity'] == identity, 'Post-read label role/identity mismatch')
        self.payload_reads += 1
        return label

    def training_labels(self, row, *, ledger):
        task = ledger.active
        require(task is not None and task.kind in ('update', 'monitor')
                and row == self.plan['data']['train'][task.source_index], 'Exact active training/monitor source')
        identity = {k: row[k] for k in ('clip', 'source_speaker_id', 'window_indices')}
        identity['seed'] = row['noise_seed']
        consumed = False
        def load():
            nonlocal consumed
            require(not consumed and ledger.active is task and ledger.active_calls == 3200,
                    'Labels only once, after two complete paired generations')
            consumed = True
            # generate_conditional_endpoint_pair invokes this only after both
            # run() returns; the count alone is not a generation-order proof.
            label = self._label(row, identity)
            self.read_receipt(dict(role='train_or_monitor', task=task.index, recipe=task.recipe,
                pair_seed=task.seed, feature_label_lookup_seed=identity['seed'], actual_fields_at_read=3200,
                label_identity=identity, content_sha256=hashlib.sha256(json.dumps(label, sort_keys=True).encode()).hexdigest()))
            return label
        return load

    def development_label(self, identity):
        matches = [row for row in self.plan['data']['development']
                   if all(identity.get(k) == row[k] for k in ('clip','source_speaker_id','window_indices'))
                   and identity.get('seed') in row['noise_seeds']]
        require(len(matches) == 1, 'Only selected opened development labels')
        label = self._label(matches[0], identity)
        self.read_receipt(dict(role='development_CPU_score', label_identity=identity))
        return label


def load_original_parents(plan, *, check_budget):
    """Future GPU worker only. No sampling/update; rehash checkpoint after load."""
    import copy
    import types
    check_budget()
    source = next(b for b in plan['source_bindings'] if b['path'].endswith('runtime_protocol_v1.json'))
    history = json.loads(checked_bytes(source, cap=1 << 20, check_budget=check_budget))
    config_b = next(b for b in history['input_bindings'] if Path(b['path']).resolve() == CONFIG.resolve())
    cfg = json.loads(checked_bytes(config_b, cap=1 << 20, check_budget=check_budget))
    require(cfg['PE'] == 'pe_sinu' and cfg['n_poses'] == 34 and cfg['audio_dim'] == 128
            and cfg['style_dim'] == 30, 'Original condition/configuration convention')
    checkpoint = ROOT/plan['common']['parent']['checkpoint']
    expected = dict(path=str(checkpoint), bytes=checkpoint.stat().st_size,
                    sha256=plan['common']['parent']['expected_checkpoint_sha256_from_archive'])
    stream_verify(expected, check_budget=check_budget)
    import torch
    require(torch.cuda.is_available(), 'Original CUDA worker required')
    torch.set_num_threads(4); torch.set_grad_enabled(False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
    route_dataset_leaves()
    from models.transformer import UniDiffuser
    from utils.c010_arm_dual_executor import ArmDualTrajectoryExecutor
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    opt = types.SimpleNamespace(**cfg); opt.device = torch.device('cuda:0')
    reference = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
        aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
        num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip,
        no_eff=opt.no_eff, pe_type=opt.PE)
    saved = torch.load(str(checkpoint), map_location='cpu', mmap=True, weights_only=False)
    reference.load_state_dict(saved['encoder'], strict=True); del saved
    candidate = copy.deepcopy(reference)
    reference.to(opt.device); candidate.to(opt.device)
    executor = ArmDualTrajectoryExecutor(reference, candidate)
    expected_state = plan['common']['parent']['expected_model_state_sha256_from_archive']
    require(model_hash(reference) == model_hash(candidate) == expected_state, 'Exact separate E9 parent states')
    stream_verify(expected, check_budget=check_budget)
    check_budget()
    return executor
