"""Standalone experimental endpoint score; no sampler, models, data or optimizer.

Inputs are ordered physical arm rotations, not normalized axis angles. This
unit does not generate samples or establish conditional independence. A caller
declaration can reject inconsistent metadata but cannot authenticate sampling,
history isolation, label timing or connectivity to upstream model parameters.
"""
from dataclasses import dataclass
import math

import torch


SHAPE = (1, 60, 8, 3, 3)
ARM_ORDER = ('RShoulder', 'RArm', 'RArm1', 'RHand',
             'LShoulder', 'LArm', 'LArm1', 'LHand')
EMBEDDING_SCALE = math.sqrt(2 * SHAPE[1] * SHAPE[2])


@dataclass(frozen=True)
class ConditionalPairDeclaration:
    """Caller assertions, explicitly not a provenance or iid certificate."""
    condition_keys: tuple  # x1, x2, target; same source/audio/person condition
    draw_ids: tuple  # distinct full-rollout draws, not window or reference ids
    sampling: str = 'independent_full_rollouts'
    history: str = 'cold_start_own_generated_history'
    label_use: str = 'after_generation_only'
    arm_order: tuple = ARM_ORDER

    def validate(self):
        if (type(self.condition_keys) is not tuple or len(self.condition_keys) != 3
                or any(type(k) is not str or not k.strip() for k in self.condition_keys)
                or len(set(self.condition_keys)) != 1):
            raise ValueError('Declare the same condition for both draws and target')
        if (type(self.draw_ids) is not tuple or len(self.draw_ids) != 2
                or any(type(k) is not str or not k.strip() for k in self.draw_ids)
                or self.draw_ids[0] == self.draw_ids[1]):
            raise ValueError('Declare two distinct full-rollout draw identities')
        if (self.sampling != 'independent_full_rollouts'
                or self.history != 'cold_start_own_generated_history'
                or self.label_use != 'after_generation_only'
                or self.arm_order != ARM_ORDER):
            raise ValueError('Conditional iid cold-start declaration/layout required')


@dataclass(frozen=True)
class EnergyScoreTerms:
    score: torch.Tensor
    attraction: torch.Tensor
    repulsion: torch.Tensor
    distance_x1_target: torch.Tensor
    distance_x2_target: torch.Tensor
    distance_x1_x2: torch.Tensor


def _validate_rotation(value, name):
    if (not isinstance(value, torch.Tensor) or tuple(value.shape) != SHAPE
            or value.dtype not in (torch.float32, torch.float64)):
        raise ValueError(name + ' must be float32/float64 [1,60,8,3,3]')
    # Input checks only: the actual objective below keeps both candidate graphs.
    # Reject malformed rotations; never project, normalize or clamp the input.
    with torch.no_grad():
        if not torch.isfinite(value).all():
            raise ValueError(name + ' must be finite')
        tol = 2e-5 if value.dtype == torch.float32 else 1e-9
        eye = torch.eye(3, dtype=value.dtype, device=value.device)
        gram = value.transpose(-1, -2) @ value
        if ((gram - eye).abs().max() > tol
                or (torch.linalg.det(value) - 1).abs().max() > tol):
            raise ValueError(name + ' must contain physical SO(3) matrices')


def conditional_energy_score(sample1, sample2, target, *, declaration,
                             differentiable=True):
    """Return 0.5*(d(x1,y)+d(x2,y))-0.5*d(x1,x2), with exact norms.

    d is the unsquared Euclidean norm of ordered matrices / sqrt(2*T*J).
    There is no epsilon, squared-distance fallback, term detach or loss weight.
    PyTorch vector_norm selects the zero subgradient at exactly zero distance;
    the norm remains nonsmooth there and offers no symmetry-breaking guarantee.

    Differentiable mode requires both candidate tensor graphs and constant
    labels. It cannot detect a caller detaching and re-enabling gradients, nor
    prove that these graphs reach a model. Readout mode requires no-grad inputs.
    Only one cold-start pair is supported; batching/masking/continuation and
    conversion from normalized 192D motion remain outside this standalone unit.
    """
    if not isinstance(declaration, ConditionalPairDeclaration):
        raise ValueError('Explicit caller pair declaration required')
    declaration.validate()
    if type(differentiable) is not bool:
        raise ValueError('Explicit boolean differentiable mode required')
    for value, name in ((sample1, 'sample1'), (sample2, 'sample2'), (target, 'target')):
        _validate_rotation(value, name)
    if any(v.dtype != sample1.dtype or v.device != sample1.device
           for v in (sample2, target)):
        raise ValueError('All three physical trajectories must share dtype/device')
    if sample1 is sample2 or sample1.data_ptr() == sample2.data_ptr():
        raise ValueError('The same tensor/view cannot stand for two independent draws')
    if target.requires_grad:
        raise ValueError('Labels must be constant; no silent target detach')
    if differentiable:
        if not torch.is_grad_enabled() or not (sample1.requires_grad and sample2.requires_grad):
            raise ValueError('Both candidate graphs must remain live')
    elif sample1.requires_grad or sample2.requires_grad:
        raise ValueError('Readout mode requires no-grad candidate inputs')

    def distance(a, b):
        return torch.linalg.vector_norm(((a - b) / EMBEDDING_SCALE).reshape(-1))

    d1, d2, d12 = distance(sample1, target), distance(sample2, target), distance(sample1, sample2)
    attraction = .5 * (d1 + d2)
    repulsion = .5 * d12
    return EnergyScoreTerms(attraction - repulsion, attraction, repulsion, d1, d2, d12)
