"""Restricted causal SO(3) amplitude geometry; not a model/runtime candidate.

One joint, all rotations on a common axis, total angle span strictly below pi.
The decoder returns only new free angles. Requested block/prefix quantities are
energies (the original pairwise RMS amplitude squared), not new quality scores.
No model, tensor framework, optimizer, GT reader or fallback is provided.
"""
import math


class InfeasibleGeometry(ValueError):
    pass


def _finite(values):
    result = tuple(float(v) for v in values)
    if not result or not all(math.isfinite(v) for v in result):
        raise ValueError('Nonempty finite scalar angles required')
    return result


def _mean(values):
    return math.fsum(values)/len(values)


def same_axis_energy(values):
    """Exact pairwise geodesic energy in the declared no-wrap subgroup."""
    values = _finite(values)
    if max(values)-min(values) >= math.pi:
        raise InfeasibleGeometry('Angle span must be strictly below pi')
    center = _mean(values)
    return 2*math.fsum((v-center)**2 for v in values)/len(values)


def prefix_energy(history, free):
    return same_axis_energy(tuple(history)+tuple(free))


def causal_feasibility(history, free_count, block_energy):
    history = _finite(history)
    if type(free_count) is not int or free_count < 2:
        raise ValueError('At least two free frames required in this prototype')
    if not math.isfinite(block_energy) or block_energy < 0:
        raise ValueError('Finite nonnegative block energy required')
    n, m = len(history), free_count
    total = n+m
    history_energy = same_axis_energy(history)
    # This floor is exact in this subgroup before adding the angle-span domain.
    floor = n/total*history_energy + m/total*block_energy
    coefficient = 2*n*m/total**2
    return dict(history_count=n, free_count=m, total_count=total,
                history_mean=_mean(history), history_energy=history_energy,
                block_energy=block_energy, minimum_prefix_energy=floor,
                mean_offset_squared_coefficient=coefficient)


def decode_same_axis(history, unit_shape, *, block_energy, requested_prefix_energy,
                     reference_free_mean):
    """Finite constructive inverse in a deliberately limited geometry.

    reference_free_mean is the current raw prediction's mean, observable at
    inference. It chooses the closer of the two exact mean roots, not the root
    closer to GT. Invalid geometry is rejected, never silently clipped.
    """
    history = _finite(history)
    shape = _finite(unit_shape)
    if not math.isfinite(requested_prefix_energy) or requested_prefix_energy < 0:
        raise ValueError('Finite nonnegative prefix energy required')
    if not math.isfinite(reference_free_mean):
        raise ValueError('Finite inference-visible reference mean required')
    if abs(_mean(shape)) > 1e-12 or abs(_mean(tuple(v*v for v in shape))-1) > 1e-12:
        raise ValueError('Centered unit-RMS scalar shape required; no epsilon substitute')
    domain = causal_feasibility(history, len(shape), block_energy)
    excess = requested_prefix_energy-domain['minimum_prefix_energy']
    if excess < 0:
        raise InfeasibleGeometry('Block and prefix energies conflict with fixed history')
    offset = math.sqrt(excess/domain['mean_offset_squared_coefficient'])
    center = domain['history_mean']
    roots = (center-offset, center+offset)
    scale = math.sqrt(block_energy/2)
    admissible = []
    for branch, mean in enumerate(roots):
        free = tuple(mean+scale*v for v in shape)
        combined = history+free
        if max(combined)-min(combined) < math.pi:
            admissible.append((abs(mean-reference_free_mean), branch, mean, free))
    if not admissible:
        raise InfeasibleGeometry('No mean root remains inside the no-wrap subgroup')
    _, branch, mean, free = min(admissible, key=lambda row: (row[0], row[1]))
    return dict(free_angles=free, selected_branch=branch, free_mean=mean,
                mean_displacement_from_reference=mean-reference_free_mean,
                theoretical_domain=domain, requested_prefix_energy=requested_prefix_energy,
                block_energy=block_energy, symmetric_mean_offset=offset,
                finite_prefix_energy=prefix_energy(history, free),
                finite_block_energy=same_axis_energy(free))
