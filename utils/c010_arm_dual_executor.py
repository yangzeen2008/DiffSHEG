"""Experimental arm-only, independently referenced four-window executor.

No checkpoint loader, dataset, optimizer, update step, trainer or CLI is provided.
Callers supply two exclusively owned equal frozen parents, constant features and
an explicit noise schedule. Real E9 inference/quality is not certified by this
implementation. The production model and sampler files remain untouched.
"""
from __future__ import annotations

import ast
import copy
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import threading
import time

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from utils.rollout_stage0 import _EvaluationGuard, _copy_features
from utils.window_stitching import make_prefix_inpaint

ROOT = Path(__file__).resolve().parents[1]
SHAPE_TAIL = (34, 192)
ARM_NAMES = frozenset(('RShoulder', 'RArm', 'RArm1', 'RHand',
                       'LShoulder', 'LArm', 'LArm1', 'LHand'))
FROZEN_SOURCE = {
    'datasets/beat_bvh_layout.py': '3c25fdb70704be3246392311ff484688bd512c425d0ef49b74b6a98e8a6afc79',
    'models/transformer.py': '71523cfd8e7fcfdb2ca9331a5b4905f3598cf76ff33fdcddd14974a07a50f0df',
    'models/flow_matching.py': '984d866307318913b2e319e5eb70c2544ba08f8e926ea342eaf11404c07bfe7e',
    'utils/rollout_stage0.py': '90d02d2f39e5abd86416dea5660abfb3f1a8823f589afd2648f6e9d8137c552b',
    'utils/window_stitching.py': 'b5ba1f28ebfae8e5b9e46fdeeb6cccc18c58a022892b22b962ba9cae5a73cb86',
}


class ExecutorError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ExecutorError(message)


def arm_coordinates():
    """Read only the existing literal layout, without importing dataloaders."""
    path = ROOT/'datasets/beat_bvh_layout.py'
    tree = ast.parse(path.read_text('utf8'))
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == 'CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets))
    names = ast.literal_eval(node.value)
    require(len(names) == 47 and len(set(names) & ARM_NAMES) == 8, 'Canonical arm layout required')
    return tuple(3*i+j for i, name in enumerate(names) if name in ARM_NAMES for j in range(3))


@dataclass(frozen=True)
class WindowNoise:
    initial: torch.Tensor
    prefix: torch.Tensor


def make_noise_schedule(batch_size, seed, *, device='cpu'):
    """Four local per-window RNG streams, without changing global RNG state.

    Match the existing stage0 cold path: its explicit zero-mask prefix still
    supplies a gt tensor, so sample_with_inpaint draws BOTH tensors in all four
    windows. The two trajectories share these two draws; they do not resample.
    """
    require(type(batch_size) is int and batch_size > 0, 'Positive batch size required')
    require(type(seed) is int and 0 <= seed < 2**63-4, 'Bounded integer seed required')
    device = torch.device(device)
    rows = []
    for index in range(4):
        generator = torch.Generator(device=device).manual_seed(seed+index)
        initial = torch.randn(batch_size, 34, 192, generator=generator, device=device, dtype=torch.float32)
        prefix = torch.randn(batch_size, 34, 192, generator=generator, device=device, dtype=torch.float32)
        rows.append(WindowNoise(initial, prefix))
    return tuple(rows)


class ArmVelocityResidual(nn.Module):
    """Only the24 canonical arm output coordinates are represented here."""
    def __init__(self, latent_dim, *, seed=241024):
        super().__init__()
        require(type(latent_dim) is int and latent_dim > 0, 'Positive latent dimension required')
        require(type(seed) is int and 0 <= seed < 2**63, 'Integer initialization seed required')
        with torch.random.fork_rng(devices=[], enabled=True):
            torch.random.default_generator.manual_seed(seed)
            self.layers = nn.Sequential(nn.Linear(latent_dim, 64, device='cpu', dtype=torch.float32),
                                        nn.SiLU(), nn.Linear(64, 24, device='cpu', dtype=torch.float32))
            nn.init.zeros_(self.layers[-1].weight)
            nn.init.zeros_(self.layers[-1].bias)

    def forward(self, hidden):
        return self.layers(hidden)


def _mutable_ids(value, seen=None):
    seen = set() if seen is None else seen
    if value is None or isinstance(value, (str, bytes, int, float, bool, tuple, frozenset)):
        # Tuples may contain mutable containers.
        if isinstance(value, tuple):
            for item in value:
                _mutable_ids(item, seen)
        return seen
    if id(value) in seen:
        return seen
    seen.add(id(value))
    children = value.values() if isinstance(value, dict) else value if isinstance(value, (list, set)) else vars(value).values() if hasattr(value, '__dict__') else ()
    for item in children:
        _mutable_ids(item, seen)
    return seen


def _same_tree(a, b):
    if type(a) is not type(b):
        return False
    if torch.is_tensor(a):
        return a.shape == b.shape and a.dtype == b.dtype and a.device == b.device and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_tree(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same_tree(x, y) for x, y in zip(a, b))
    if hasattr(a, '__dict__'):
        return _same_tree(vars(a), vars(b))
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False


def _storage_key(tensor):
    return (str(tensor.device), tensor.untyped_storage().data_ptr()) if tensor.numel() else None


def _clone_features(row):
    result = {}
    for key, value in row.items():
        if key == 'add_cond':
            require(all(torch.is_tensor(v) for v in value.values()), 'Tensor-only pretrained audio required')
            result[key] = {name: item.detach().clone() for name, item in value.items()}
        elif torch.is_tensor(value):
            result[key] = value.detach().clone()
        elif key == 'pe_type':
            require(value in ('learnable', 'pe_sinu', 'pe_sinu_repeat', 'ppe_sinu'),
                    'Only deterministic existing position encodings supported')
            result[key] = value
        else:
            raise ExecutorError('Only explicit constant tensor features are supported: '+key)
    # Never expose a model function's shared mutable add_cond={} default.
    result.setdefault('add_cond', {})
    return result


def _tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _tensors(child)


@contextmanager
def _stable_rng(device):
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices, enabled=True):
        cpu = torch.random.get_rng_state()
        gpu = torch.cuda.get_rng_state(devices[0]) if devices else None
        try:
            yield
        finally:
            changed = not torch.equal(cpu, torch.random.get_rng_state())
            changed |= bool(devices) and not torch.equal(gpu, torch.cuda.get_rng_state(devices[0]))
            if changed:
                raise ExecutorError('A frozen evaluation field consumed RNG; restored and rejected')


class ArmDualTrajectoryExecutor:
    """Own two separate equal parents; the only new parameters are residual.

    Construction freezes/evals these exclusively supplied experimental objects.
    No production singleton should be passed. No automatic copying/loading of
    large parents or use of this component as a training launcher is performed.
    """
    def __init__(self, reference, candidate, *, residual=None):
        for path, expected in FROZEN_SOURCE.items():
            require(hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == expected,
                    'Bound source changed: '+path)
        require(isinstance(reference, nn.Module) and isinstance(candidate, nn.Module), 'Two model instances required')
        require(not ({id(m) for m in reference.modules()} & {id(m) for m in candidate.modules()}),
                'Reference and candidate must not share modules')
        a, b = reference.state_dict(keep_vars=True), candidate.state_dict(keep_vars=True)
        require(a.keys() == b.keys() and bool(a), 'Matching nonempty frozen parent states required')
        ref_storage = {_storage_key(v) for v in a.values()} - {None}
        cand_storage = {_storage_key(v) for v in b.values()} - {None}
        require(not ref_storage & cand_storage, 'Parent tensor storage must be independent')
        for key in a:
            require(_same_tree(a[key], b[key]), 'Parents differ at '+key)
        ref_options, cand_options = set(), set()
        for model, ids in ((reference, ref_options), (candidate, cand_options)):
            for module in model.modules():
                opt = getattr(module, 'opt', None)
                if opt is not None:
                    ids.update(_mutable_ids(opt))
            require(hasattr(model, 'opt') and bool(getattr(model.opt, 'fm_prefix_condition', False)),
                    'Explicit original prefix-conditioned parent required')
            require(getattr(model.opt, 'split_pos', None) == 141, '141+51 joint parent required')
            require(not bool(getattr(model.opt, 'visualize_unify_x0_step', False)), 'Field file-output side effects forbidden')
        require(not ref_options & cand_options, 'Parent options/containers must be independently owned')
        require(_same_tree(reference.opt, candidate.opt), 'Parent inference options must match')
        out = getattr(getattr(candidate, 'encoder_ges', None), 'out', None)
        ref_out = getattr(getattr(reference, 'encoder_ges', None), 'out', None)
        require(isinstance(out, nn.Linear) and isinstance(ref_out, nn.Linear)
                and out.out_features == ref_out.out_features == 141, 'Original gesture output affine required')
        require(not out._forward_hooks and not out._forward_pre_hooks
                and not ref_out._forward_hooks and not ref_out._forward_pre_hooks, 'No preexisting output hooks allowed')
        self.reference, self.candidate = reference, candidate
        parent_params = list(reference.parameters()) + list(candidate.parameters())
        require(bool(parent_params) and all(p.dtype == torch.float32 and p.grad is None for p in parent_params),
                'FP32 parents without stale gradients required')
        self.device = parent_params[0].device
        require(all(p.device == self.device for p in parent_params), 'One explicit parent device required')
        for model in (reference, candidate):
            model.requires_grad_(False)
            model.eval()
        self.residual = ArmVelocityResidual(out.in_features) if residual is None else residual
        require(isinstance(self.residual, ArmVelocityResidual)
                and self.residual.layers[0].in_features == out.in_features, 'Fixed regional residual architecture required')
        require(not ({id(p) for p in self.residual.parameters()} & {id(p) for p in parent_params}), 'Residual ownership required')
        self.residual.to(device=self.device, dtype=torch.float32)
        require(not ({_storage_key(p) for p in self.residual.parameters()} & (ref_storage | cand_storage)),
                'Residual tensor storage must not alias a parent')
        require(sum(p.numel() for p in self.residual.parameters()) == 64*out.in_features+1624,
                'Fixed64-wide residual parameter budget required')
        self.residual.eval()
        self.arm = torch.tensor(arm_coordinates(), device=self.device, dtype=torch.long)
        arm_set = set(self.arm.tolist())
        self.protected = torch.tensor([i for i in range(192) if i not in arm_set], device=self.device)
        self._parent_versions = [(p, p._version) for p in parent_params]
        self._state_versions = [(p, p._version) for p in (*a.values(), *b.values())]
        self._options = []
        seen_options = set()
        for model in (reference, candidate):
            for module in model.modules():
                opt = getattr(module, 'opt', None)
                if opt is not None and id(opt) not in seen_options:
                    seen_options.add(id(opt))
                    self._options.append((opt, copy.deepcopy(opt)))
        self._run_lock, self._field_lock = threading.Lock(), threading.Lock()

    def _unchanged_parents(self):
        require(all(not p.requires_grad and p.grad is None and p._version == version
                    for p, version in self._parent_versions), 'Parent parameter state changed')
        require(all(p._version == v for p, v in self._state_versions), 'Parent buffer/state changed')
        require(all(not m.training for model in (self.reference, self.candidate) for m in model.modules()),
                'Owned frozen parents must remain in eval mode')
        require(all(_same_tree(opt, saved) for opt, saved in self._options), 'Parent inference options changed')

    def run(self, features, noises, *, deadline_monotonic, cancelled=None, build_graph=False):
        """Run one cold four-window chain, without targets or optimizer steps.

        build_graph constructs only the candidate graph, not an authorization
        to train. Synthetic CPU graph checks are recorded separately and do not
        certify an actual E9 parent. Returned counters also include any later
        non-reentrant candidate rematerialization. No truncated history path is
        provided. Caller must keep all states unchanged until graph consumption.
        """
        require(self._run_lock.acquire(blocking=False), 'Executor is already running')
        try:
            return self._run(features, noises, deadline_monotonic, cancelled, build_graph)
        finally:
            self._run_lock.release()

    def _run(self, features, noises, deadline, cancelled, build_graph):
        require(type(build_graph) is bool, 'Explicit graph flag required')
        require(isinstance(deadline, (int, float)) and not isinstance(deadline, bool)
                and math.isfinite(deadline) and time.monotonic() < deadline, 'Live external monotonic deadline required')
        require(cancelled is None or callable(cancelled), 'Cancellation callback required')
        self._unchanged_parents()
        require(len(features) == len(noises) == 4, 'Exactly four source windows required')
        features = _copy_features(features)
        owned_noise = []
        batch = None
        for index, (row, noise) in enumerate(zip(features, noises)):
            require(isinstance(noise, WindowNoise), 'Explicit initial AND prefix noises required')
            for value in (noise.initial, noise.prefix):
                require(torch.is_tensor(value) and value.ndim == 3 and tuple(value.shape[1:]) == SHAPE_TAIL
                        and value.dtype == torch.float32 and value.device == self.device
                        and not value.requires_grad and torch.isfinite(value).all(), 'Finite constant FP32 noise on parent device required')
            require(noise.initial.shape == noise.prefix.shape, 'Matching noise shapes required')
            batch = noise.initial.shape[0] if batch is None else batch
            require(batch == 1 and noise.initial.shape[0] == batch, 'Fixed single-case microbatch required')
            require(torch.is_tensor(row.get('audio_emb')) and tuple(row['audio_emb'].shape[:2]) == (batch, 34),
                    'Aligned34-frame audio features required')
            require('person_id' in row and 'length' in row, 'Explicit speaker and lengths required')
            require(torch.is_tensor(row['length']) and row['length'].shape == (batch,)
                    and torch.equal(row['length'], torch.full_like(row['length'], 34)), 'Full window lengths required')
            for tensor in _tensors(row):
                require(tensor.device == self.device and not tensor.requires_grad and torch.isfinite(tensor).all(),
                        'Constant features on parent device required')
            owned_noise.append(WindowNoise(noise.initial.detach().clone(), noise.prefix.detach().clone()))
        ref_features = [_clone_features(row) for row in features]
        cand_features = [_clone_features(row) for row in features]
        counts = dict(reference=0, candidate=0, stage_protected_values=0,
                      committed_protected_values=0, history_protected_values=0)
        guard_counts = [dict(model_forward_calls_total=0), dict(model_forward_calls_total=0)]
        head_versions = [(p, p._version) for p in self.residual.parameters()]

        def budget():
            require(time.monotonic() < deadline, 'External executor deadline exceeded')
            require(cancelled is None or not cancelled(), 'Executor cancelled')
            require(sum(g['model_forward_calls_total'] for g in guard_counts) < 3200,
                    'Per-chain forward/rematerialization cap exceeded')
            self._unchanged_parents()
            require(all(p._version == v for p, v in head_versions), 'Residual changed during this chain/graph')

        guards = [_EvaluationGuard(self.reference, budget, guard_counts[0]),
                  _EvaluationGuard(self.candidate, budget, guard_counts[1])]

        def field(branch, state, prefix, mask, t, row):
            require(self._field_lock.acquire(blocking=False), 'Concurrent model field/hook use forbidden')
            hook = None
            hook_count = [0]
            try:
                kwargs = dict(row, add_cond=dict(row['add_cond']),
                              y=dict(gt=prefix, outpainting_mask=mask))
                versions = [(v, v._version) for v in (state, prefix, mask, *_tensors(row))]
                if branch == 1:
                    def add_residual(module, inputs, output):
                        hook_count[0] += 1
                        delta = self.residual(inputs[0])
                        require(delta.shape == (*output.shape[:-1], 24), 'Residual hidden/output shape mismatch')
                        return output.index_add(-1, self.arm, delta)
                    hook = self.candidate.encoder_ges.out.register_forward_hook(add_residual)
                with _stable_rng(self.device):
                    timesteps = torch.full((batch,), t, device=self.device, dtype=torch.float32)*1000.0
                    value = guards[branch](state, timesteps=timesteps, **kwargs)
                require(all(v._version == version for v, version in versions), 'Frozen field mutated its inputs/history/features')
                require(branch == 0 or hook_count[0] == 1, 'Exactly one original gesture output call required')
                require(value.shape == state.shape and value.dtype == torch.float32 and torch.isfinite(value).all(),
                        'Finite full192 FP32 velocity field required')
                self._unchanged_parents()
                require(time.monotonic() < deadline, 'External executor deadline exceeded after field')
                return value
            finally:
                if hook is not None:
                    hook.remove()
                counts['reference'], counts['candidate'] = [g['model_forward_calls_total'] for g in guard_counts]
                self._field_lock.release()

        def clamp(state, prefix, mask, noise, t):
            return torch.where(mask, (1.0-t)*prefix+t*noise, state)

        def candidate_field(arm_state, ref_state, prefix, mask, t, row):
            state = ref_state.clone().index_copy(-1, self.arm, arm_state)
            require(torch.equal(state.index_select(-1, self.protected), ref_state.index_select(-1, self.protected)),
                    'Candidate protected stage ownership violated')
            counts['stage_protected_values'] += batch*34*168
            def call(x, history):
                return field(1, x, history, mask, t, row).index_select(-1, self.arm)
            return (checkpoint(call, state, prefix, use_reentrant=False, preserve_rng_state=True)
                    if build_graph else call(state, prefix))

        ref_windows, cand_windows, ref_prefixes, cand_prefixes = [], [], [], []
        pieces_r, pieces_a = [], []
        zero = torch.zeros(batch, 34, 192, device=self.device, dtype=torch.float32)
        rp = dict(gt=zero.clone(), outpainting_mask=torch.zeros_like(zero, dtype=torch.bool))
        ap = dict(gt=zero.clone(), outpainting_mask=torch.zeros_like(zero, dtype=torch.bool))
        times = torch.linspace(1.0, 0.0, 51, device=self.device, dtype=torch.float32)
        with torch.set_grad_enabled(build_graph):
            for window, noise in enumerate(owned_noise):
                r, a = noise.initial.clone(), noise.initial.index_select(-1, self.arm).clone()
                mask, arm_mask = rp['outpainting_mask'], ap['outpainting_mask'].index_select(-1, self.arm)
                ha = ap['gt'].index_select(-1, self.arm)
                na = noise.prefix.index_select(-1, self.arm)
                require(torch.equal(rp['outpainting_mask'], ap['outpainting_mask']), 'Whole-frame masks must match')
                require(torch.equal(ap['gt'].index_select(-1, self.protected), rp['gt'].index_select(-1, self.protected)),
                        'Protected prefix ownership violated')
                ref_prefixes.append({k: v.detach().clone() for k, v in rp.items()})
                cand_prefixes.append({k: v.clone() for k, v in ap.items()})
                if window:
                    counts['history_protected_values'] += batch*20*168
                for step in range(50):
                    t, nxt = times[step].item(), times[step+1].item()
                    h = nxt-t; mid = t+.5*h
                    # Acyclic dependency: all four R stages depend solely on R.
                    with torch.no_grad():
                        r0 = clamp(r, rp['gt'], mask, noise.prefix, t)
                        kr1 = field(0, r0, rp['gt'], mask, t, ref_features[window])
                        r1 = clamp(r0+.5*h*kr1, rp['gt'], mask, noise.prefix, mid)
                        kr2 = field(0, r1, rp['gt'], mask, mid, ref_features[window])
                        r2 = clamp(r0+.5*h*kr2, rp['gt'], mask, noise.prefix, mid)
                        kr3 = field(0, r2, rp['gt'], mask, mid, ref_features[window])
                        r3 = clamp(r0+h*kr3, rp['gt'], mask, noise.prefix, nxt)
                        kr4 = field(0, r3, rp['gt'], mask, nxt, ref_features[window])
                        r = r0+(h/6.0)*(kr1+2*kr2+2*kr3+kr4)
                    a0 = clamp(a, ha, arm_mask, na, t)
                    ka1 = candidate_field(a0, r0, ap['gt'], mask, t, cand_features[window])
                    a1 = clamp(a0+.5*h*ka1, ha, arm_mask, na, mid)
                    ka2 = candidate_field(a1, r1, ap['gt'], mask, mid, cand_features[window])
                    a2 = clamp(a0+.5*h*ka2, ha, arm_mask, na, mid)
                    ka3 = candidate_field(a2, r2, ap['gt'], mask, mid, cand_features[window])
                    a3 = clamp(a0+h*ka3, ha, arm_mask, na, nxt)
                    ka4 = candidate_field(a3, r3, ap['gt'], mask, nxt, cand_features[window])
                    a = a0+(h/6.0)*(ka1+2*ka2+2*ka3+ka4)
                with torch.no_grad():
                    r = torch.where(mask, rp['gt'], r)
                a = torch.where(arm_mask, ha, a)
                output = r.clone().index_copy(-1, self.arm, a)
                require(torch.isfinite(r).all() and torch.isfinite(output).all(), 'Finite window outputs required')
                require(torch.equal(output[mask], ap['gt'][mask]) and torch.equal(r[mask], rp['gt'][mask]),
                        'Final own-prefix equality violated')
                ref_windows.append(r)
                cand_windows.append(output)
                start = 0 if window == 0 else 20
                pieces_r.append(r[:, start:30]); pieces_a.append(output[:, start:30])
                counts['committed_protected_values'] += batch*(30-start)*168
                if window < 3:
                    rp = make_prefix_inpaint(torch.zeros_like(r), r, 20, lookahead_frames=4)
                    ap = make_prefix_inpaint(torch.zeros_like(output), output, 20, lookahead_frames=4)
            reference = torch.cat(pieces_r, dim=1)
            candidate = torch.cat(pieces_a, dim=1)
        require(counts['reference'] == counts['candidate'] == 800, 'Complete dual RK4/50 forward required')
        require(torch.equal(reference.index_select(-1, self.protected), candidate.index_select(-1, self.protected)),
                'Protected committed sequence changed')
        self._unchanged_parents()
        require(time.monotonic() < deadline, 'External executor deadline exceeded at completion')
        return dict(reference_committed=reference, candidate_committed=candidate,
                    reference_windows=ref_windows, candidate_windows=cand_windows,
                    reference_prefix_history=ref_prefixes, candidate_prefix_history=cand_prefixes,
                    counts=counts, build_graph=build_graph,
                    receipt=dict(status='EXECUTOR_OUTPUT_NOT_QUALITY_OR_TRAINING_ADMISSION',
                        reference_independent_by_construction=True, protected_values_equal=True,
                        original_noise_draws_per_stage0_window=2, noise_draws_shared_between_tracks=True,
                        model_parameters_updated=0, optimizer_created=False, baseline_E9_parity='NOT_TESTED',
                        runtime_and_gradient_authentication='NOT_CERTIFIED', default_changed=False))
