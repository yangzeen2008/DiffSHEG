"""Read-only, selected-parameter endpoint accumulation diagnostics.

No tensor framework, model, checkpoint, VJP or device is loaded.  The caller
must first validate its evidence files and supply bound raw-array identities.
This module validates those identities again before and after computation.

The observed source uses first.clone().mul_(.125), then add_(value, alpha=.125).
NumPy split float32 arithmetic and one-round alpha-add are both described:
their agreement with the saved fresh map is measured, never assumed.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from collections.abc import Mapping

import numpy as np


COMPONENTS = ('gesture_pose', 'gesture_velocity', 'gesture_acceleration', 'gesture_jerk',
              'face_reconstruction', 'face_velocity', 'face_acceleration', 'face_jerk')
COEFFICIENT = np.float32(1 / 8)
ATOL, RTOL = np.float32(1e-6), np.float32(1e-4)
CHUNK_BYTES = 1024 * 1024
MAX_WALL_SECONDS = 300
MAX_RSS_BYTES = 8 * 1024**3
_SHA = re.compile(r'^[0-9a-f]{64}$')


class InputIdentityError(ValueError):
    """Bound evidence and supplied arrays disagree."""


class ResourceLimitError(RuntimeError):
    """The bounded, read-only analysis must stop."""


def _peak_rss_bytes():
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
        current = ctypes.windll.kernel32.GetCurrentProcess
        current.restype = wintypes.HANDLE
        query = ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        query.restype = wintypes.BOOL
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not query(current(), ctypes.byref(counters), counters.cb):
            raise ResourceLimitError('RSS observation unavailable')
        return int(counters.PeakWorkingSetSize)
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == 'darwin' else value * 1024)


class _Budget:
    def __init__(self, wall_seconds, rss_limit_bytes, resource_check_callback=None):
        if (isinstance(wall_seconds, bool) or not isinstance(wall_seconds, (int, float))
                or not math.isfinite(wall_seconds) or not 0 < wall_seconds <= MAX_WALL_SECONDS):
            raise ValueError('wall_seconds must be positive and at most 300')
        if type(rss_limit_bytes) is not int or not 0 < rss_limit_bytes <= MAX_RSS_BYTES:
            raise ValueError('rss_limit_bytes must be positive and at most 8 GiB')
        self.start = time.monotonic()
        self.deadline = self.start + wall_seconds
        self.rss_limit = rss_limit_bytes
        self.peak_rss = 0
        if resource_check_callback is not None and not callable(resource_check_callback):
            raise ValueError('resource_check_callback must be callable')
        self.resource_check_callback = resource_check_callback

    def check(self):
        if self.resource_check_callback is not None:
            self.resource_check_callback()
        self.peak_rss = max(self.peak_rss, _peak_rss_bytes())
        if time.monotonic() > self.deadline:
            raise ResourceLimitError('CPU analysis wall limit exceeded')
        if self.peak_rss > self.rss_limit:
            raise ResourceLimitError('CPU analysis RSS limit exceeded')


peak_rss_bytes = _peak_rss_bytes


def raw_array_sha256(array, *, _budget=None):
    """Hash C-order float32 bytes in <=1 MiB blocks, including signed zeros."""
    if not isinstance(array, np.ndarray) or array.dtype != np.dtype('float32') or not array.flags.c_contiguous:
        raise InputIdentityError('Only C-contiguous native float32 arrays are admitted')
    digest = hashlib.sha256()
    view = memoryview(array.reshape(-1)).cast('B')
    for offset in range(0, len(view), CHUNK_BYTES):
        if _budget is not None:
            _budget.check()
        digest.update(view[offset:offset + CHUNK_BYTES])
    return digest.hexdigest()


def array_identity(array, *, _budget=None):
    """Build raw identities; this does NOT validate the source evidence files."""
    if array is None:
        return {'state': 'disconnected'}
    return {'state': 'connected', 'shape': list(array.shape), 'dtype': 'float32',
            'sha256': raw_array_sha256(array, _budget=_budget)}


def _banks(endpoint_maps, combined, fresh, selected, identity):
    if not isinstance(selected, tuple) or not selected or len(set(selected)) != len(selected) \
            or any(not isinstance(name, str) or not name for name in selected):
        raise InputIdentityError('An explicit nonempty unique selected_parameters tuple is required')
    if not isinstance(endpoint_maps, Mapping) or tuple(endpoint_maps) != COMPONENTS:
        raise InputIdentityError('The eight components must retain the frozen source order')
    banks = {'endpoint.' + name: endpoint_maps[name] for name in COMPONENTS}
    banks.update(combined_weighted=combined, fresh_weighted=fresh)
    if not isinstance(identity, dict) or identity.get('validated') is not True:
        raise InputIdentityError('Evidence identities must already be validated by the caller')
    if (any(not isinstance(identity.get(key), str) or not _SHA.fullmatch(identity[key])
            for key in ('protocol_sha256', 'manifest_sha256'))
            or identity.get('component_order') != list(COMPONENTS)
            or identity.get('parameter_order') != list(selected)
            or not isinstance(identity.get('arrays'), dict) or set(identity['arrays']) != set(banks)):
        raise InputIdentityError('Protocol/manifest/ordered array identity binding is missing')
    for role, bank in banks.items():
        if not isinstance(bank, Mapping) or set(bank) != set(selected):
            raise InputIdentityError('Every bank must contain exactly the selected parameter set: ' + role)
        if not isinstance(identity['arrays'][role], dict) or set(identity['arrays'][role]) != set(selected):
            raise InputIdentityError('Bound parameter identities differ: ' + role)
        for name, value in bank.items():
            if value is not None and (not isinstance(value, np.ndarray) or value.dtype != np.dtype('float32')
                                      or not value.flags.c_contiguous or value.size == 0):
                raise InputIdentityError('Nonempty C-contiguous native float32 is required: ' + role + '/' + name)
    for name in selected:
        shapes = {bank[name].shape for bank in banks.values() if bank[name] is not None}
        if len(shapes) > 1:
            raise InputIdentityError('Parameter shape mismatch: ' + name)
    return banks


def _validate_arrays(banks, identity, budget):
    for role, bank in banks.items():
        for name, value in bank.items():
            budget.check()
            if identity['arrays'][role][name] != array_identity(value, _budget=budget):
                raise InputIdentityError('Raw array identity mismatch: ' + role + '/' + name)
            if value is not None:
                flat = value.reshape(-1)
                for start in range(0, flat.size, CHUNK_BYTES // 4):
                    budget.check()
                    if not np.isfinite(flat[start:start + CHUNK_BYTES // 4]).all():
                        raise InputIdentityError('Nonfinite input rejected: ' + role + '/' + name)


def _round_even_integer(value, shift):
    if shift <= 0:
        return value << -shift
    quotient, remainder = divmod(value, 1 << shift)
    midpoint = 1 << (shift - 1)
    return quotient + int(remainder > midpoint or (remainder == midpoint and quotient & 1))


def _exact_integer_to_float32_bits(value):
    """Round an integer times 2**-152 directly to IEEE binary32, ties to even."""
    if value == 0:
        return 0  # Exact real cancellation has no inherited negative-zero sign.
    sign = 0x80000000 if value < 0 else 0
    value = abs(value)
    exponent = value.bit_length() - 26
    if exponent < 1:
        mantissa = _round_even_integer(value, 3)
        return sign | mantissa  # May round into the smallest normal (0x00800000).
    mantissa = _round_even_integer(value, value.bit_length() - 24)
    if mantissa == 1 << 24:
        mantissa >>= 1
        exponent += 1
    if exponent >= 255:
        return sign | 0x7f800000
    return sign | (exponent << 23) | (mantissa & 0x7fffff)


def _exact_scaled_chunk(terms, budget, oracle_remaining):
    """Float64 sum plus directly rounded exact dyadic fallback where needed.

    Binary32 endpoint values / 8 are integer multiples of 2**-152.  A
    conservative 53-bit span certificate proves every float64 intermediate
    exact.  Outside it, Python integers provide the exact sum and binary32
    rounding for a bounded declared sample. Uncertified, unsampled cells are
    NEVER compared as exact values; every coordinate has a float64 error bound.
    """
    count = terms[0].size
    result64 = np.zeros(count, dtype=np.float64)
    abs_sum = np.zeros(count, dtype=np.float64)
    low = np.full(count, 10000, dtype=np.int32)
    high = np.full(count, -10000, dtype=np.int32)
    encoded = []
    for term in terms:
        bits = term.view(np.uint32)
        exponent = (bits >> np.uint32(23)) & np.uint32(255)
        mantissa = bits & np.uint32(0x7fffff)
        mantissa = np.where(exponent != 0, mantissa | np.uint32(0x800000), mantissa).astype(np.uint32)
        shifts = np.maximum(exponent.astype(np.int32) - 1, 0)
        signs = np.where((bits & np.uint32(0x80000000)) != 0, -1, 1)
        encoded.append((mantissa, shifts, signs))
        nonzero = mantissa != 0
        term_high = shifts + np.frexp(mantissa.astype(np.float64))[1] - 1
        low = np.minimum(low, np.where(nonzero, shifts, 10000))
        high = np.maximum(high, np.where(nonzero, term_high, -10000))
        scaled = term.astype(np.float64) * 0.125
        result64 += scaled
        abs_sum += np.abs(scaled)
    certified = (high - low + 1 + math.ceil(math.log2(len(terms))) <= 53)
    with np.errstate(over='ignore', under='ignore'):
        exact32 = result64.astype(np.float32)
    exact64_rounded = result64.copy()
    float64_inexact = 0
    oracle_indices = np.flatnonzero(~certified)[:oracle_remaining]
    exact_computed = certified.copy()
    exact_computed[oracle_indices] = True
    for ordinal, index in enumerate(oracle_indices):
        if ordinal % 1024 == 0:
            budget.check()
        integer = sum(int(signs[index]) * (int(mantissa[index]) << int(shifts[index]))
                      for mantissa, shifts, signs in encoded)
        exact32.view(np.uint32)[index] = _exact_integer_to_float32_bits(integer)
        rounded64 = math.ldexp(float(integer), -152)
        exact64_rounded[index] = rounded64
        # Exact value representability and exact computation are distinct.
        nonzero = abs(integer)
        precision = nonzero.bit_length() - ((nonzero & -nonzero).bit_length() - 1) if nonzero else 0
        float64_inexact += int(precision > 53 or result64[index] != rounded64)
    # Scaling binary32 by 1/8 is exactly representable in binary64, including
    # binary32 subnormals. Float64 additions obey gamma_(n-1); also account for
    # rounding of the separately accumulated positive absolute-value sum.
    operations, unit64 = len(terms) - 1, 2.0**-53
    if operations:
        gamma64 = np.nextafter(operations * unit64 / (1 - operations * unit64), np.inf)
        denominator = np.nextafter(1 - gamma64, -np.inf)
        abs_sum = np.nextafter(abs_sum / denominator, np.inf)
        bound64 = np.nextafter(gamma64 * abs_sum, np.inf)
    else:
        bound64 = np.zeros_like(abs_sum)
    return (exact32, result64, exact64_rounded, abs_sum, int(np.count_nonzero(certified)),
            float64_inexact, exact_computed, len(oracle_indices), bound64)


def _metric():
    return {'compared_coordinates': 0, 'failed_coordinates': 0, 'bitwise_different_coordinates': 0,
            'nonfinite_arithmetic_coordinates': 0, 'signed_zero_only_differences': 0,
            'max_abs_difference': 0.0, 'max_failed_abs_difference': 0.0,
            'max_abs_flat_index': None, 'max_failed_abs_flat_index': None, 'failure_samples': []}


def _compare(metric, expected, actual, flat_offset=0, flat_indices=None):
    """Use the existing float32 reference-directed atol + rtol * abs(ref)."""
    finite = np.isfinite(expected) & np.isfinite(actual)
    with np.errstate(over='ignore', invalid='ignore'):
        difference = np.abs(np.subtract(expected, actual, dtype=np.float32))
        allowed = np.add(ATOL, np.multiply(RTOL, np.abs(expected), dtype=np.float32), dtype=np.float32)
        failed = ~finite | ~np.isfinite(difference) | ~(difference <= allowed)
    metric['compared_coordinates'] += expected.size
    metric['failed_coordinates'] += int(np.count_nonzero(failed))
    bitdiff = expected.view(np.uint32) != actual.view(np.uint32)
    metric['bitwise_different_coordinates'] += int(np.count_nonzero(bitdiff))
    metric['nonfinite_arithmetic_coordinates'] += int(np.count_nonzero(~finite | ~np.isfinite(difference)))
    metric['signed_zero_only_differences'] += int(np.count_nonzero(bitdiff & (expected == 0) & (actual == 0)))
    if finite.any():
        delta64 = np.abs(expected[finite].astype(np.float64) - actual[finite].astype(np.float64))
        maximum = float(delta64.max())
        if maximum > metric['max_abs_difference']:
            metric['max_abs_difference'] = maximum
            index = int(np.flatnonzero(finite)[int(np.argmax(delta64))])
            metric['max_abs_flat_index'] = flat_offset + int(flat_indices[index] if flat_indices is not None else index)
    selected = failed & finite
    if selected.any():
        delta64 = np.abs(expected[selected].astype(np.float64) - actual[selected].astype(np.float64))
        maximum = float(delta64.max())
        if maximum > metric['max_failed_abs_difference']:
            metric['max_failed_abs_difference'] = maximum
            index = int(np.flatnonzero(selected)[int(np.argmax(delta64))])
            metric['max_failed_abs_flat_index'] = flat_offset + int(flat_indices[index] if flat_indices is not None else index)
        for index in np.flatnonzero(selected)[:max(0, 3 - len(metric['failure_samples']))]:
            metric['failure_samples'].append({'flat_index': flat_offset + int(flat_indices[index] if flat_indices is not None else index),
                'reference': float(expected[index]), 'actual': float(actual[index]),
                'absolute_difference': float(difference[index]) if np.isfinite(difference[index]) else None,
                'allowed_difference': float(allowed[index])})


def _finish(metric):
    metric['matches'] = metric['failed_coordinates'] == 0
    metric['bitwise_matches'] = metric['bitwise_different_coordinates'] == 0
    return metric


def _accumulate(terms, reverse=False, alpha_one_round=False):
    terms = terms[::-1] if reverse else terms
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        result = np.multiply(terms[0], COEFFICIENT, dtype=np.float32)
        for term in terms[1:]:
            if alpha_one_round:
                result = (result.astype(np.float64) + term.astype(np.float64) * 0.125).astype(np.float32)
            else:
                result = np.add(result, np.multiply(term, COEFFICIENT, dtype=np.float32), dtype=np.float32)
    return result


def _pairwise(terms):
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        nodes = [np.multiply(term, COEFFICIENT, dtype=np.float32) for term in terms]
        while len(nodes) > 1:
            nodes = [np.add(nodes[index], nodes[index + 1], dtype=np.float32)
                     if index + 1 < len(nodes) else nodes[index] for index in range(0, len(nodes), 2)]
    return nodes[0]


def analyze_components(endpoint_maps, combined_weighted, fresh_weighted, *, identity_validated_inputs,
                       selected_parameters, output_path=None, wall_seconds=300, rss_limit_bytes=MAX_RSS_BYTES,
                       exact_oracle_limit_coordinates=4096, resource_check_callback=None):
    """Analyze ten bound maps for explicitly selected parameters only.

    identity_validated_inputs requires validated=True, protocol_sha256,
    manifest_sha256, component_order, parameter_order and arrays.  arrays is
    keyed by endpoint.<component>, combined_weighted and fresh_weighted;
    each bank is keyed by selected parameter names and uses array_identity.
    File-level provenance validation belongs to the caller and cannot be
    manufactured by array_identity.  None denotes a saved disconnected cell,
    never a missing/uncomputed cell.
    """
    if type(exact_oracle_limit_coordinates) is not int or not 0 <= exact_oracle_limit_coordinates <= 4096:
        raise ValueError('exact_oracle_limit_coordinates must be an integer in [0,4096]')
    oracle_remaining = exact_oracle_limit_coordinates
    budget = _Budget(wall_seconds, rss_limit_bytes, resource_check_callback)
    banks = _banks(endpoint_maps, combined_weighted, fresh_weighted, selected_parameters,
                   identity_validated_inputs)
    _validate_arrays(banks, identity_validated_inputs, budget)
    all_order = identity_validated_inputs.get('all_parameter_order')
    if all_order is not None and (not isinstance(all_order, list) or not all_order
            or any(not isinstance(name, str) or not name for name in all_order)
            or len(set(all_order)) != len(all_order) or not set(selected_parameters).issubset(all_order)):
        raise InputIdentityError('Bound all_parameter_order is invalid')
    report = {'schema': 'rollout_component_accumulation_v1',
        'scope': 'ALL_PARAMETERS' if all_order == list(selected_parameters) else 'EXPLICIT_SELECTED_PARAMETERS_ONLY',
        'selected_parameters': list(selected_parameters),
        'component_order': list(COMPONENTS), 'coefficient': float(COEFFICIENT),
        'gate': {'atol': float(ATOL), 'rtol': float(RTOL), 'arithmetic': 'float32',
                 'direction': 'expected=fresh_weighted, actual=combined_weighted'},
        'bindings': {key: identity_validated_inputs[key] for key in ('protocol_sha256', 'manifest_sha256')},
        'input_array_identities': identity_validated_inputs['arrays'],
        'source_operation': 'first.clone().mul_(.125); subsequent.add_(value, alpha=.125)',
        'replay_caveat': 'Split float32 and one-round alpha-add are descriptive CPU replays; bitwise agreement with fresh is measured.',
        'float64_caveat': 'Ordinary float64 accumulation is exact only where certified. Bounded first-uncertified-coordinate integer oracles supply additional exact values; all other cells have only float64 error intervals.',
        'exact_oracle_limit_coordinates': exact_oracle_limit_coordinates,
        'exact_oracle_sampling_rule': 'First uncertified coordinates in selected parameter and flat-coordinate order; total limit shared by this call.',
        'exact_oracle_computed_coordinates': 0,
        'float64_error_bound_definition': 'gamma_(n-1)*rounded_sum_abs/(1-gamma_(n-1)), gamma_k=k*2^-53/(1-k*2^-53); each bound operation rounds outward with nextafter',
        'float64_sum_not_exact_count_scope': 'Only certified cells and the declared bounded integer-oracle sample are evaluated; other cells remain unevaluated.',
        'interval_allowance': 'Unchanged float32 atol+rtol*abs(fresh); interval statistics describe residuals and do not replace the frozen gate.',
        'parameters': [], 'coordinate_chunks': 0, 'maximum_input_chunk_bytes': 0,
        'parameter_vjps': 0, 'field_calls': 0, 'optimizer_updates': 0,
        'model_loaded': False, 'gpu_used': False, 'scientific_passed': False,
        'quality': 'NOT_EVALUATED', 'training_authorized': False}
    for name in selected_parameters:
        budget.check()
        endpoint = [endpoint_maps[component][name] for component in COMPONENTS]
        connected = [value for value in endpoint if value is not None]
        fresh, combined = fresh_weighted[name], combined_weighted[name]
        expected_connected = bool(connected)
        row = {'parameter': name, 'endpoint_connected': [value is not None for value in endpoint],
               'fresh_connected': fresh is not None, 'combined_connected': combined is not None,
               'topology_matches': (fresh is not None) == expected_connected == (combined is not None),
               'connected_zero': {'fresh': fresh is not None, 'combined': combined is not None},
               'comparisons': {key: _metric() for key in (
                   'fresh_vs_combined', 'fresh_vs_forward_split32', 'fresh_vs_alpha_one_round',
                   'fresh_vs_reverse_split32', 'fresh_vs_pairwise_split32', 'fresh_vs_float64_sum_cast32',
                   'fresh_vs_exact_sum32', 'exact_sum32_vs_forward_split32', 'exact_sum32_vs_combined')},
               'float64_exact_intermediates_certified_coordinates': 0,
               'float64_sum_not_exact_coordinates': 0, 'coordinates': 0,
               'float64_sum_exactness_unevaluated_coordinates': 0,
               'exact_sum32_computed_coordinates': 0, 'exact_oracle_computed_coordinates': 0,
               'float64_sum_absolute_error_bound_max': 0.0,
               'combined_to_exact_sum_interval': {'definitely_exceeds_fresh_allowance': 0, 'within_fresh_allowance': 0, 'uncertain': 0,
                   'max_lower_abs_difference': 0.0, 'max_upper_abs_difference': 0.0},
               'fresh_to_exact_sum_interval': {'definitely_exceeds_fresh_allowance': 0, 'within_fresh_allowance': 0, 'uncertain': 0,
                   'max_lower_abs_difference': 0.0, 'max_upper_abs_difference': 0.0},
               'forward_rounding_bound_max': 0.0, 'forward_rounding_bound_violations': 0,
               'forward_rounding_bound_interval_uncertain_coordinates': 0,
               'forward_to_float64_sum_max_abs_difference': 0.0}
        if expected_connected and row['topology_matches']:
            flat = [value.reshape(-1) for value in connected]
            actual_flat, fresh_flat = combined.reshape(-1), fresh.reshape(-1)
            step = max(1, CHUNK_BYTES // (4 * (len(flat) + 2)))
            for start in range(0, fresh.size, step):
                budget.check()
                stop = min(start + step, fresh.size)
                terms = [value[start:stop] for value in flat]
                saved_fresh, saved_combined = fresh_flat[start:stop], actual_flat[start:stop]
                report['coordinate_chunks'] += 1
                report['maximum_input_chunk_bytes'] = max(report['maximum_input_chunk_bytes'],
                                                          (stop - start) * 4 * (len(flat) + 2))
                forward = _accumulate(terms)
                alpha = _accumulate(terms, alpha_one_round=True)
                reverse, pairwise = _accumulate(terms, reverse=True), _pairwise(terms)
                exact32, sum64, exact64, abs_sum, certified, inexact, exact_computed, oracle_used, bound64 = \
                    _exact_scaled_chunk(terms, budget, oracle_remaining)
                oracle_remaining -= oracle_used
                report['exact_oracle_computed_coordinates'] += oracle_used
                with np.errstate(over='ignore', under='ignore'):
                    sum64_cast32 = sum64.astype(np.float32)
                values = {'fresh_vs_combined': saved_combined, 'fresh_vs_forward_split32': forward,
                          'fresh_vs_alpha_one_round': alpha, 'fresh_vs_reverse_split32': reverse,
                          'fresh_vs_pairwise_split32': pairwise, 'fresh_vs_float64_sum_cast32': sum64_cast32}
                for key, value in values.items():
                    _compare(row['comparisons'][key], saved_fresh, value, start)
                exact_indices = np.flatnonzero(exact_computed)
                if exact_indices.size:
                    _compare(row['comparisons']['fresh_vs_exact_sum32'], saved_fresh[exact_computed], exact32[exact_computed], start, exact_indices)
                    _compare(row['comparisons']['exact_sum32_vs_forward_split32'], exact32[exact_computed], forward[exact_computed], start, exact_indices)
                    _compare(row['comparisons']['exact_sum32_vs_combined'], exact32[exact_computed], saved_combined[exact_computed], start, exact_indices)
                row['connected_zero']['fresh'] &= not np.count_nonzero(saved_fresh)
                row['connected_zero']['combined'] &= not np.count_nonzero(saved_combined)
                row['coordinates'] += stop - start
                row['float64_exact_intermediates_certified_coordinates'] += certified
                row['float64_sum_not_exact_coordinates'] += inexact
                row['float64_sum_exactness_unevaluated_coordinates'] += stop - start - certified - oracle_used
                row['exact_sum32_computed_coordinates'] += len(exact_indices)
                row['exact_oracle_computed_coordinates'] += oracle_used
                row['float64_sum_absolute_error_bound_max'] = max(row['float64_sum_absolute_error_bound_max'], float(bound64.max()))
                allowed = np.add(ATOL, np.multiply(RTOL, np.abs(saved_fresh), dtype=np.float32), dtype=np.float32).astype(np.float64)
                for key, observed in (('combined_to_exact_sum_interval', saved_combined), ('fresh_to_exact_sum_interval', saved_fresh)):
                    distance = np.abs(observed.astype(np.float64) - sum64)
                    # One float64 ULP conservatively covers subtract rounding.
                    radius = np.nextafter(bound64 + np.abs(np.spacing(distance)), np.inf)
                    lower = np.maximum(0, np.nextafter(distance - radius, -np.inf))
                    upper = np.nextafter(distance + radius, np.inf)
                    statistics = row[key]
                    definite, within = lower > allowed, upper <= allowed
                    statistics['definitely_exceeds_fresh_allowance'] += int(np.count_nonzero(definite))
                    statistics['within_fresh_allowance'] += int(np.count_nonzero(within))
                    statistics['uncertain'] += int(np.count_nonzero(~definite & ~within))
                    statistics['max_lower_abs_difference'] = max(statistics['max_lower_abs_difference'], float(lower.max()))
                    statistics['max_upper_abs_difference'] = max(statistics['max_upper_abs_difference'], float(upper.max()))
                # gamma_(n-1) and absolute underflow allowance cover split f32
                # multiply/add, including subnormal scaling; overflow is counted.
                operations = len(terms) - 1
                unit = 2.0**-24
                gamma32 = np.nextafter(operations * unit / (1 - operations * unit), np.inf) if operations else 0.0
                bound = np.nextafter(np.nextafter(gamma32 * abs_sum, np.inf)
                        + (2 * len(terms) - 1) * 2.0**-150, np.inf)
                error = np.abs(forward.astype(np.float64) - sum64)
                radius = np.nextafter(bound64 + np.abs(np.spacing(error)), np.inf)
                lower_error = np.maximum(0, np.nextafter(error - radius, -np.inf))
                upper_error = np.nextafter(error + radius, np.inf)
                row['forward_rounding_bound_max'] = max(row['forward_rounding_bound_max'], float(bound.max()))
                finite = np.isfinite(error)
                row['forward_rounding_bound_violations'] += int(np.count_nonzero(~finite | (lower_error > bound)))
                row['forward_rounding_bound_interval_uncertain_coordinates'] += int(np.count_nonzero(
                    finite & (lower_error <= bound) & (upper_error > bound)))
                if finite.any():
                    row['forward_to_float64_sum_max_abs_difference'] = max(
                        row['forward_to_float64_sum_max_abs_difference'], float(error[finite].max()))
        for key, metric in row['comparisons'].items():
            _finish(metric)
            metric['complete_coordinate_coverage'] = metric['compared_coordinates'] == row['coordinates']
            metric['evaluated'] = row['topology_matches'] and (not expected_connected or metric['compared_coordinates'] > 0)
            if not metric['evaluated']:
                metric['matches'] = metric['bitwise_matches'] = False
        report['parameters'].append(row)
    _validate_arrays(banks, identity_validated_inputs, budget)
    report['input_identities_revalidated_after_analysis'] = True
    report['topology_matches'] = all(row['topology_matches'] for row in report['parameters'])
    report['selected_fresh_gate_matches'] = report['topology_matches'] and all(
        row['comparisons']['fresh_vs_combined']['matches'] for row in report['parameters'])
    report['selected_forward_replay_bitwise_matches_fresh'] = report['topology_matches'] and all(
        row['comparisons']['fresh_vs_forward_split32']['bitwise_matches'] for row in report['parameters'])
    report['selected_alpha_one_round_bitwise_matches_fresh'] = report['topology_matches'] and all(
        row['comparisons']['fresh_vs_alpha_one_round']['bitwise_matches'] for row in report['parameters'])
    report['interpretation'] = (
        'Reference accumulation effects are quantified for the selected parameters. Remaining combined-VJP '
        'differences cannot identify a unique operator root cause; alternative sum orders do not change the frozen gate.')
    budget.check()
    report['elapsed_seconds'] = time.monotonic() - budget.start
    report['rss_peak_bytes'] = budget.peak_rss
    report['status'] = 'SELECTED_DATA_ANALYSIS_COMPLETED'
    if output_path is not None:
        path = Path(output_path)
        if path.exists():
            raise FileExistsError('Refusing to overwrite an analysis report')
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
    return report
