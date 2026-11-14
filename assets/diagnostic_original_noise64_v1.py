"""Diagnostic-only precision boundary for original sampler's two noise draws.

Use only around one original sample_with_inpaint invocation. The real factories
draw float32 in the original order; image promotion occurs before production
normalize_prefix_condition, preserving a live double history. This is neither a
new sampler nor a change to the production precision defaults.
"""
import torch
from torch.overrides import TorchFunctionMode


class OriginalNoise64Boundary(TorchFunctionMode):
    def __init__(self, gt, shape):
        super().__init__()
        if gt.dtype not in (torch.float32, torch.float64) or tuple(gt.shape) != tuple(shape):
            raise ValueError('Original [B,T,D] floating prefix required')
        if torch.get_default_dtype() != torch.float32:
            raise ValueError('Original random factory default must be float32')
        self.gt, self.shape, self.draws = gt, tuple(shape), []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func is torch.randn:
            if self.draws or tuple(args) != self.shape or set(kwargs) != {'device'}:
                raise ValueError('Unexpected sampler image factory signature/order')
            raw = func(*args, **kwargs)
            if raw.dtype != torch.float32 or raw.requires_grad:
                raise ValueError('Original float32 image draw required')
            self.draws.append(('image', raw))
            return raw.to(torch.float64)
        if func is torch.randn_like:
            if len(self.draws) != 1 or len(args) != 1 or args[0] is not self.gt or kwargs:
                raise ValueError('Unexpected sampler known-noise factory signature/order')
            raw = func(*args, dtype=torch.float32)
            if raw.requires_grad:
                raise ValueError('Known-region random draw must have no gradient')
            self.draws.append(('known', raw))
            return raw
        return func(*args, **kwargs)

    def __exit__(self, exc_type, exc_val, exc_tb):
        result = super().__exit__(exc_type, exc_val, exc_tb)
        if exc_type is None and len(self.draws) != 2:
            raise ValueError('Both original sampler draws must be observed')
        return result
