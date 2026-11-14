"""CPU tensor/autodiff prototype only; not wired into any model or trainer.

Inputs use [batch, frames, 192]: 141 normalized gesture coordinates followed
by 51 expression coordinates. True in known_mask means a known coordinate.
"""
import torch
import torch.nn.functional as F

ALPHA = 0.5
GESTURE = 141
FEATURES = 192


def _validate(left, right, times, known_mask):
    if not all(torch.is_tensor(v) for v in (left, right, times, known_mask)):
        raise ValueError("Tensor inputs required")
    if left.ndim != 3 or left.shape[-1] != FEATURES or min(left.shape[:2]) < 1:
        raise ValueError("Nonempty [B,T,192] input required")
    if right.shape != left.shape or known_mask.shape != left.shape:
        raise ValueError("State, field/noise and known mask shapes must match exactly")
    if times.shape != (left.shape[0],):
        raise ValueError("One flow time per batch row required, shape [B]")
    if any(v.device.type != 'cpu' for v in (left, right, times, known_mask)):
        raise ValueError("This isolated prototype is CPU only")
    if left.dtype not in (torch.float32, torch.float64) or right.dtype != left.dtype or times.dtype != left.dtype:
        raise ValueError("Matching float32 or float64 state, field/noise and times required")
    if known_mask.dtype != torch.bool:
        raise ValueError("Explicit Boolean known mask required")
    if not all(bool(torch.isfinite(v).all()) for v in (left, right, times)):
        raise ValueError("Finite inputs required")
    if not bool(((times >= 0) & (times <= 1)).all()):
        raise ValueError("Flow times must be in [0,1]")


def _edges(known_mask, dtype):
    free = ~known_mask[..., :GESTURE]
    return (free[:, :-1] & free[:, 1:]).to(dtype=dtype)


def _gesture_laplacian(values, edges):
    delta = (values[:, :-1, :GESTURE] - values[:, 1:, :GESTURE]) * edges / 4
    return F.pad(delta, (0, 0, 0, 1)) - F.pad(delta, (0, 0, 1, 0))


def bridge(clean, noise, times, known_mask):
    _validate(clean, noise, times, known_mask)
    t = times[:, None, None]
    base_state = (1 - t) * clean + t * noise
    base_field = noise - clean
    lz = _gesture_laplacian(noise, _edges(known_mask, clean.dtype))
    gesture_state = base_state[..., :GESTURE] - ALPHA * t * (1 - t) * lz
    gesture_field = base_field[..., :GESTURE] - ALPHA * (1 - 2 * t) * lz
    return (torch.cat((gesture_state, base_state[..., GESTURE:]), dim=-1),
            torch.cat((gesture_field, base_field[..., GESTURE:]), dim=-1))


def recover_clean(state, predicted_field, times, known_mask):
    _validate(state, predicted_field, times, known_mask)
    edges = _edges(known_mask, state.dtype)
    t = times[:, None, None]
    ls, lv = (_gesture_laplacian(v, edges) for v in (state, predicted_field))
    rhs = (state[..., :GESTURE] - ALPHA * (1 - 2 * t) * ls
           - t * predicted_field[..., :GESTURE] + ALPHA * t * (1 - t) * lv)
    factor = (ALPHA * (1 - times).square() / 4)[:, None]
    # Lists preserve the complete graph, including time dependence of M.
    # No in-place elimination, tensor detach, or custom backward is used.
    off = [factor * edges[:, i] for i in range(state.shape[1] - 1)]
    diagonals, work = [], []
    zero = torch.zeros_like(rhs[:, 0])
    for i in range(state.shape[1]):
        left = edges[:, i - 1] if i else zero
        right = edges[:, i] if i < len(off) else zero
        diagonal, row = 1 - factor * (left + right), rhs[:, i]
        if i:
            ratio = off[i - 1] / diagonals[-1]
            diagonal = diagonal - ratio * off[i - 1]
            row = row - ratio * work[-1]
        diagonals.append(diagonal)
        work.append(row)
    solution = []
    for i in range(state.shape[1] - 1, -1, -1):
        row = work[i] - off[i] * solution[-1] if i < len(off) else work[i]
        solution.append(row / diagonals[i])
    gesture = torch.stack(list(reversed(solution)), dim=1)
    expression = state[..., GESTURE:] - t * predicted_field[..., GESTURE:]
    return torch.cat((gesture, expression), dim=-1)
