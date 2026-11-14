"""Experimental two-rollout endpoint assembly, never a training launcher.

Supplied executor must implement the existing dual-trajectory run interface.
This module owns the two noise schedules and post-generation label callback,
but supplies no models, data loader, update, data admission or quality gate.
Only synthetic arithmetic execution has been validated; real execution needs
its own caller-owned budget and data authorization, not an old screen permit.
"""
from dataclasses import dataclass
from functools import lru_cache
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import time

import torch

from utils.c010_arm_dual_executor import WindowNoise
from utils.c010_conditional_energy_score import (
    ARM_ORDER, ConditionalPairDeclaration, conditional_energy_score)
from utils.rollout_stage0 import _copy_features

ROOT = Path(__file__).resolve().parents[1]
LAYOUT_SHA = '3c25fdb70704be3246392311ff484688bd512c425d0ef49b74b6a98e8a6afc79'
ROTATION_SHA = '282b2e40f4895c318a15e9b66a2807485044b50d4e094748b4c18332683c072c'


def require(ok, message):
    if not ok:
        raise ValueError(message)


@lru_cache(maxsize=1)
def _physical_helpers():
    """Load exact existing leaf math without datasets.__init__/data loaders."""
    layout = ROOT / 'datasets/beat_bvh_layout.py'
    rotation = ROOT / 'datasets/rotation_converter.py'
    require(hashlib.sha256(layout.read_bytes()).hexdigest() == LAYOUT_SHA, 'Bound joint layout changed')
    require(hashlib.sha256(rotation.read_bytes()).hexdigest() == ROTATION_SHA, 'Bound rotation conversion changed')
    tree = ast.parse(layout.read_text('utf8'))
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == 'CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets))
    names = ast.literal_eval(node.value)
    require(len(names) == 47 and len(set(names)) == 47, 'Canonical47 layout required')
    indices = tuple(names.index(name) for name in ARM_ORDER)
    spec = importlib.util.spec_from_file_location('_c010_pair_rotation_leaf', rotation)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return indices, module.axis_angle_to_matrix


def physical_arm_rotations(motion, mean, std):
    """Existing AA floor and converter; label/stat constants, live motion path."""
    require(torch.is_tensor(motion) and motion.shape == (1,60,192)
            and motion.dtype in (torch.float32,torch.float64) and torch.isfinite(motion).all(),
            'Finite normalized [1,60,192] trajectory required')
    stats = []
    for raw in (mean,std):
        value = torch.as_tensor(raw,device=motion.device,dtype=motion.dtype)
        require(value.shape == (141,) and not value.requires_grad and torch.isfinite(value).all(),
                'Constant finite141 AA statistics required')
        stats.append(value)
    mean,std = stats
    require((std >= 0).all(), 'Nonnegative AA standard deviation required')
    indices,convert = _physical_helpers()
    aa = (motion[...,:141] * std.clamp_min(.01) + mean).reshape(1,60,47,3)
    return convert(aa.index_select(2,torch.tensor(indices,device=motion.device)))


def _clone(value):
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value,dict):
        return {k:_clone(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return type(value)(_clone(v) for v in value)
    require(type(value) is str, 'Only tensor conditions and position encoding strings allowed')
    return value


def _same(a,b):
    if type(a) is not type(b):
        return False
    if torch.is_tensor(a):
        return a.shape == b.shape and a.device == b.device and a.dtype == b.dtype and torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys() == b.keys() and all(_same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a) == len(b) and all(_same(x,y) for x,y in zip(a,b))
    return a == b


def _head_snapshot(executor):
    params = tuple(executor.residual.parameters())
    require(params and all(p.requires_grad and p.grad is None for p in params), 'Live small head without stale gradients required')
    return tuple((p,p._version,p.detach().clone()) for p in params)


def _guard(executor,snapshot,deadline,cancelled):
    require(time.monotonic() < deadline and (cancelled is None or not cancelled()), 'Pair deadline/cancelled')
    params = tuple(executor.residual.parameters())
    require(tuple(id(p) for p in params) == tuple(id(p) for p,_,_ in snapshot), 'Small head replaced')
    require(all(p._version == v and torch.equal(p.detach(),saved) and p.grad is None
                for p,v,saved in snapshot), 'Small head changed during live pair')
    executor._unchanged_parents()


def _verify_rollout(value,arm,protected):
    """Observed histories and commits, not authentication of arbitrary code."""
    for branch in ('reference','candidate'):
        windows = value[branch+'_windows']
        history = value[branch+'_prefix_history']
        require(len(windows) == len(history) == 4, 'Four windows and own history observations required')
        pieces = []
        for i,(window,prefix) in enumerate(zip(windows,history)):
            require(torch.is_tensor(window) and window.shape == (1,34,192)
                    and window.dtype == torch.float32 and torch.isfinite(window).all(), 'Finite34-frame FP32 window required')
            gt,mask = prefix['gt'],prefix['outpainting_mask']
            require(gt.shape == mask.shape == window.shape and mask.dtype == torch.bool, 'Whole-frame observed prefix required')
            expected_mask = torch.zeros_like(mask)
            if i:
                expected_mask[:,:20] = True
                require(torch.equal(gt[:,:20],windows[i-1][:,10:30]), 'History must equal this draw and branch previous commit')
                require(torch.count_nonzero(gt[:,20:]) == 0, 'No future/history data beyond prefix')
                if branch == 'candidate':
                    require(gt.requires_grad, 'Candidate history graph was detached')
            else:
                require(torch.count_nonzero(gt) == 0, 'Each draw must start with empty history')
            require(torch.equal(mask,expected_mask) and torch.equal(window[mask],gt[mask]), 'Own-prefix mask/clamp mismatch')
            pieces.append(window[:,0:30] if i == 0 else window[:,20:30])
        committed = value[branch+'_committed']
        require(committed.shape == (1,60,192) and torch.equal(committed,torch.cat(pieces,1)), 'Unique60-frame commit mismatch')
        require(committed.requires_grad == (branch == 'candidate'), 'Reference must be constant and candidate graph live')
    require(torch.equal(value['reference_committed'].index_select(-1,protected),
                        value['candidate_committed'].index_select(-1,protected)), 'Own-reference protected values changed')


@dataclass
class ConditionalEndpointPair:
    executor: object
    rollouts: tuple
    terms: object
    declaration: ConditionalPairDeclaration
    receipt: dict
    snapshot: tuple
    deadline: float
    cancelled: object
    consumed: bool = False

    def head_gradients(self):
        """One shared-head readout, including both graphs; never writes .grad."""
        require(not self.consumed, 'Pair gradient readout once only')
        self.consumed = True
        _guard(self.executor,self.snapshot,self.deadline,self.cancelled)
        params = tuple(p for p,_,_ in self.snapshot)
        gradients = torch.autograd.grad(self.terms.score,params,allow_unused=False)
        require(all(torch.isfinite(g).all() for g in gradients), 'Nonfinite pair-to-head derivatives')
        _guard(self.executor,self.snapshot,self.deadline,self.cancelled)
        return dict(gradients=tuple(g.detach() for g in gradients),
                    gradient_L2=float(torch.sqrt(sum(g.double().square().sum() for g in gradients))),
                    counts_live=[dict(r['counts']) for r in self.rollouts],optimizer_updates=0,
                    status='PAIR_DERIVATIVE_READOUT_ONLY_NOT_TRAINING_ADMISSION')


def generate_conditional_endpoint_pair(executor,feature_windows,*,source_identity,pair_seed,
                                       load_labels,deadline_monotonic,cancelled=None):
    """Same shared head/conditions, two complete local-noise runs, then labels.

    Per-draw reference/candidate share noise as in the original dual executor.
    Across draws, all16 Gaussian tensors use different positions in one local
    PRNG stream. This enforces no intentional reuse or antithetic construction,
    not a statistical test/proof of ideal conditional iid for arbitrary fields.
    No feature cache, dataset admission or old training permit is consulted.
    """
    require(isinstance(deadline_monotonic,(int,float)) and not isinstance(deadline_monotonic,bool)
            and math.isfinite(deadline_monotonic), 'Explicit finite owner deadline required')
    require(cancelled is None or callable(cancelled), 'Cancellation callback required')
    require(callable(load_labels), 'Lazy label provider required')
    require(type(pair_seed) is int and 0 <= pair_seed < 2**63, 'One explicit bounded pair seed required')
    require(isinstance(source_identity,dict) and set(source_identity) == {'clip','source_speaker_id','window_indices'}, 'Source identity excludes draw seeds')
    require(type(source_identity['clip']) is str and bool(source_identity['clip'])
            and type(source_identity['source_speaker_id']) is int
            and type(source_identity['window_indices']) is list and len(source_identity['window_indices']) == 4
            and all(type(v) is int for v in source_identity['window_indices']), 'Four-window source identity required')
    identity = json.loads(json.dumps(source_identity))
    features = _clone(_copy_features(feature_windows))
    require(len(features) == 4, 'Same four condition windows required')
    snapshot = _head_snapshot(executor)
    _guard(executor,snapshot,deadline_monotonic,cancelled)
    generator = torch.Generator(device=executor.device).manual_seed(pair_seed)
    schedules = tuple(tuple(WindowNoise(
        torch.randn(1,34,192,dtype=torch.float32,device=executor.device,generator=generator),
        torch.randn(1,34,192,dtype=torch.float32,device=executor.device,generator=generator))
        for _ in range(4)) for _ in range(2))
    indices,_ = _physical_helpers()
    arm = torch.tensor([3*j+k for j in indices for k in range(3)],device=executor.device)
    protected = torch.tensor([j for j in range(192) if j not in set(arm.tolist())],device=executor.device)
    rollouts,events = [],[]
    for draw,schedule in enumerate(schedules):
        _guard(executor,snapshot,deadline_monotonic,cancelled)
        local_features = _clone(features)
        noise_before = tuple((n.initial.clone(),n.prefix.clone()) for n in schedule)
        events.append('generation_'+str(draw+1)+'_start')
        result = executor.run(local_features,schedule,deadline_monotonic=deadline_monotonic,
                              cancelled=cancelled,build_graph=True)
        _guard(executor,snapshot,deadline_monotonic,cancelled)
        require(_same(features,local_features), 'Executor changed condition values')
        require(all(torch.equal(n.initial,a) and torch.equal(n.prefix,b) for n,(a,b) in zip(schedule,noise_before)), 'Executor changed owned noise')
        _verify_rollout(result,arm,protected)
        rollouts.append(result)
        events.append('generation_'+str(draw+1)+'_return')
    _guard(executor,snapshot,deadline_monotonic,cancelled)
    labels = load_labels()  # Only after both complete generation returns.
    events.append('labels_read')
    _guard(executor,snapshot,deadline_monotonic,cancelled)
    require(isinstance(labels,dict) and labels.get('schema') == 'c010_arm_zero_update_labels_v1'
            and labels.get('origin') == 'prospective_capture', 'Explicit compatible labels required')
    require(isinstance(labels.get('identity'),dict) and all(labels['identity'].get(k) == v for k,v in identity.items()), 'Label/source condition mismatch')
    prediction = rollouts[0]['candidate_committed']
    target = torch.as_tensor(labels['target'],device=prediction.device,dtype=prediction.dtype)
    require(target.shape == (60,192) and not target.requires_grad and torch.isfinite(target).all(), 'Constant finite normalized60-frame labels required')
    stats = labels['statistics']
    with torch.enable_grad():
        matrices = [physical_arm_rotations(r['candidate_committed'],stats['aa_mean'],stats['aa_std']) for r in rollouts]
        observed = physical_arm_rotations(target[None],stats['aa_mean'],stats['aa_std'])
        key = hashlib.sha256(json.dumps(identity,sort_keys=True).encode('utf8')).hexdigest()
        declaration = ConditionalPairDeclaration((key,)*3,(str(pair_seed)+':draw1',str(pair_seed)+':draw2'))
        terms = conditional_energy_score(*matrices,observed,declaration=declaration)
    _guard(executor,snapshot,deadline_monotonic,cancelled)
    receipt = dict(status='TWO_ROLLOUT_PAIR_ASSEMBLY_NOT_QUALITY_OR_TRAINING_ADMISSION',
        events=events,source_identity=identity,pair_seed=pair_seed,
        noise_construction='16 distinct Gaussian draws from one local PRNG; shared only within each reference/candidate pair',
        distinct_full_draws=2,cold_start_each=True,own_observed_histories_checked=True,
        labels_read_after_both_returns=True,head_shared_and_unchanged=True,
        caller_executor_not_authenticated=True,ideal_statistical_iid_not_proven=True,
        original_quality_gate_changed=False,optimizer_updates=0)
    return ConditionalEndpointPair(executor,tuple(rollouts),terms,declaration,receipt,snapshot,deadline_monotonic,cancelled)
