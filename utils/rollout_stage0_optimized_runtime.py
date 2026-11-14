"""Opt-in stage-0 diagnostics; the frozen v1 implementation remains unchanged."""
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from utils.rollout_stage0_runtime import GradientBank, ResourceStop, parameter_group


class CachedGradientBank(GradientBank):
    """Keep v1 gradient/report semantics, computing each stored energy once.

    Stored gradients are owned by the bank and must not be mutated by callers.
    The original tensor-storage cap is unchanged; the small Python energy cache
    is ordinary host memory and belongs to the enclosing RSS budget.
    """

    def __init__(self, named_parameters, max_bytes):
        super().__init__(named_parameters, max_bytes)
        self._energies = {}

    def add(self, name, loss, *, retain_graph=True):
        # Preserve v1 validation, conservative admission and accumulation order.
        if name in self.gradients:
            raise ValueError('Duplicate gradient component')
        if loss.numel() != 1 or not torch.isfinite(loss).all():
            raise FloatingPointError('Nonfinite or nonscalar objective')
        required = sum(parameter.numel() * 4 for _, parameter in self.parameters)
        if self.bytes + required > self.max_bytes:
            raise ResourceStop('CPU gradient storage cap reached before allocation')
        gradients = (torch.autograd.grad(loss, [p for _, p in self.parameters],
                                        allow_unused=True, retain_graph=retain_graph)
                     if loss.requires_grad else (None,) * len(self.parameters))
        stored, energies, groups = [], [], {}
        for (param_name, parameter), gradient in zip(self.parameters, gradients):
            group = groups.setdefault(parameter_group(param_name),
                                      {'squared_norm': 0., 'connected_tensors': 0,
                                       'nonzero_tensors': 0, 'parameter_tensors': 0})
            group['parameter_tensors'] += 1
            if gradient is None:
                stored.append(None); energies.append(0.)
                continue
            if not torch.isfinite(gradient).all():
                raise FloatingPointError('Nonfinite parameter gradient: ' + param_name)
            cpu = gradient.detach().to(device='cpu', dtype=torch.float32, copy=True)
            stored.append(cpu)
            self.bytes += cpu.numel() * cpu.element_size()
            energy = float(cpu.double().square().sum())
            energies.append(energy)
            group['squared_norm'] += energy
            group['connected_tensors'] += 1
            group['nonzero_tensors'] += int(energy > 0)
        for group in groups.values():
            group['l2'] = math.sqrt(group.pop('squared_norm'))
        self.gradients[name] = stored
        self._energies[name] = energies
        self.summaries[name] = {'loss': float(loss.detach()), 'groups': groups,
                                'l2': math.sqrt(sum(group['l2']**2 for group in groups.values()))}

    def report(self, before_pair=None):
        comparisons = []
        names = list(self.gradients)
        for index, left in enumerate(names):
            for right in names[index + 1:]:
                if before_pair is not None:
                    before_pair()
                stats = {key: [0., 0., 0.] for key in ('all', 'audio', 'expression', 'gesture', 'other')}
                for (param_name, _), a, b, ea, eb in zip(
                        self.parameters, self.gradients[left], self.gradients[right],
                        self._energies[left], self._energies[right]):
                    dot = float((a.double() * b.double()).sum()) if a is not None and b is not None else 0.
                    for group in ('all', parameter_group(param_name)):
                        stats[group][0] += ea; stats[group][1] += eb; stats[group][2] += dot
                by_group = {}
                for group, (ea, eb, dot) in stats.items():
                    by_group[group] = {
                        'cosine': max(-1., min(1., dot / math.sqrt(ea * eb))) if ea and eb else None,
                        'right_to_left_norm_ratio': math.sqrt(eb / ea) if ea else None,
                    }
                comparisons.append({'left': left, 'right': right, 'groups': by_group})
        return {'components': self.summaries, 'pairwise': comparisons,
                'cpu_storage_bytes': self.bytes,
                'parameter_tensor_count': len(self.parameters),
                'zero_or_unused_gradients_are_reported_not_filled_with_fake_connections': True}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


def _valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _nonnegative_integer(value):
    return type(value) is int and value >= 0


class PhaseJournal:
    """Exclusive, flushed observation log, never a resume or completion signal.

    The hash chain detects accidental record alteration. It is not an
    authenticated signature. Save head_sha256 in a separate completion receipt
    to detect removal of complete trailing records when reading later.
    """

    def __init__(self, path, *, protocol_sha256, clock=time.monotonic):
        if not _valid_digest(protocol_sha256):
            raise ValueError('Expected a lowercase SHA256 protocol identity')
        self.protocol_sha256, self.clock = protocol_sha256, clock
        self._started = clock()
        self._sequence, self._elapsed, self._field_calls = 0, 0., 0
        self._head, self._failed = '0' * 64, False
        self._stream = Path(path).open('x', encoding='utf-8', newline='\n')

    @property
    def head_sha256(self):
        return self._head

    def record(self, case_id, stage, *, field_calls, details=None):
        if self._failed or self._stream.closed:
            raise RuntimeError('Phase journal is failed or closed')
        if not isinstance(case_id, str) or not case_id or not isinstance(stage, str) or not stage:
            raise ValueError('Case and stage must be nonempty strings')
        if not _nonnegative_integer(field_calls) or field_calls < self._field_calls:
            raise ValueError('Field calls must be nonnegative and monotonic')
        if details is not None and not isinstance(details, dict):
            raise ValueError('Details must be a JSON object')
        elapsed = self.clock() - self._started
        if not math.isfinite(elapsed) or elapsed < self._elapsed:
            raise ValueError('Elapsed time must be finite and monotonic')
        entry = {'schema_version': 1, 'protocol_sha256': self.protocol_sha256,
                 'seq': self._sequence + 1, 'case_id': case_id, 'stage': stage,
                 'elapsed_seconds': elapsed, 'field_calls': field_calls,
                 'details': {} if details is None else details,
                 'previous_record_sha256': self._head}
        digest = hashlib.sha256(_canonical(entry).encode('ascii')).hexdigest()
        entry['record_sha256'] = digest
        line = _canonical(entry) + '\n'
        try:
            if self._stream.write(line) != len(line):
                raise OSError('Incomplete phase journal write')
            self._stream.flush()
        except Exception:
            self._failed = True
            raise
        self._sequence += 1
        self._elapsed, self._field_calls, self._head = elapsed, field_calls, digest
        return entry

    def close(self):
        self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON field in phase journal')
        result[key] = value
    return result


def read_phase_journal(path, *, protocol_sha256, expected_head_sha256=None):
    """Strictly verify complete records; an unsealed valid prefix stays partial.

    This validates integrity and chronology, not scientific stage completion.
    An incomplete last line is rejected; no automatic repair or resume occurs.
    """
    if not _valid_digest(protocol_sha256):
        raise ValueError('Expected a lowercase SHA256 protocol identity')
    if expected_head_sha256 is not None and not _valid_digest(expected_head_sha256):
        raise ValueError('Expected a lowercase SHA256 receipt head')
    records, head, elapsed, calls = [], '0' * 64, 0., 0
    keys = {'schema_version', 'protocol_sha256', 'seq', 'case_id', 'stage',
            'elapsed_seconds', 'field_calls', 'details', 'previous_record_sha256', 'record_sha256'}
    with Path(path).open(encoding='utf-8', newline='') as stream:
        for line in stream:
            if not line.endswith('\n'):
                raise ValueError('Truncated phase journal record')
            entry = json.loads(line, object_pairs_hook=_unique_pairs)
            if not isinstance(entry, dict) or set(entry) != keys:
                raise ValueError('Unexpected phase journal record structure')
            if type(entry['schema_version']) is not int or entry['schema_version'] != 1:
                raise ValueError('Unsupported phase journal schema')
            if entry['protocol_sha256'] != protocol_sha256:
                raise ValueError('Phase journal protocol identity mismatch')
            if type(entry['seq']) is not int or entry['seq'] != len(records) + 1:
                raise ValueError('Phase journal sequence mismatch')
            if any(not isinstance(entry[key], str) or not entry[key] for key in ('case_id', 'stage')):
                raise ValueError('Missing case or stage identity')
            if not isinstance(entry['details'], dict):
                raise ValueError('Unexpected phase journal details')
            current = entry['elapsed_seconds']
            if type(current) not in (int, float) or not math.isfinite(current) or current < elapsed:
                raise ValueError('Phase journal elapsed time is invalid')
            if not _nonnegative_integer(entry['field_calls']) or entry['field_calls'] < calls:
                raise ValueError('Phase journal field calls are invalid')
            if entry['previous_record_sha256'] != head:
                raise ValueError('Phase journal chain mismatch')
            payload = {key: value for key, value in entry.items() if key != 'record_sha256'}
            digest = hashlib.sha256(_canonical(payload).encode('ascii')).hexdigest()
            if entry['record_sha256'] != digest:
                raise ValueError('Phase journal record hash mismatch')
            records.append(entry)
            head, elapsed, calls = digest, current, entry['field_calls']
    if expected_head_sha256 is not None and head != expected_head_sha256:
        raise ValueError('Phase journal receipt head mismatch; trailing records may be missing')
    return records
