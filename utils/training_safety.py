"""Numerical guards and comparable validation randomness for long training."""

from contextlib import contextmanager
import math
import random

import numpy as np
import torch


def accumulation_batch_plan(batch_index, sample_count, batch_size, accumulation_steps, actual_batch_size):
    """Sample-weight microbatch means, including an incomplete final group.

    Assumes a standard fixed-batch-size DataLoader with drop_last=False.
    sample_count is the sampler length (per rank for distributed training).
    """
    if min(sample_count,batch_size,accumulation_steps,actual_batch_size)<=0 or batch_index<0:
        raise ValueError('Invalid accumulation batch dimensions')
    batches=(sample_count+batch_size-1)//batch_size
    if batch_index>=batches:
        raise ValueError('Batch index outside sampler')
    expected=min(batch_size,sample_count-batch_index*batch_size)
    if actual_batch_size!=expected:
        raise ValueError('Actual batch size differs from fixed DataLoader plan')
    group_start=(batch_index//accumulation_steps)*accumulation_steps
    group_end=min(group_start+accumulation_steps,batches)
    group_samples=min(sample_count,group_end*batch_size)-group_start*batch_size
    return group_samples/actual_batch_size,batch_index+1==group_end


def validate_accumulation_checkpoint(saved_config, accumulation_steps):
    """Do not silently resume an old mean-of-microbatches experiment."""
    config=saved_config or {}
    if max(int(accumulation_steps),int(config.get('grad_accum_steps',1)))>1:
        if config.get('gradient_accumulation_weighting')!='sample_mean_v1':
            raise RuntimeError('Checkpoint lacks sample-weighted gradient accumulation binding; start a new experiment')


def weighted_prediction_mse(prediction, target, split_pos, expression_weight, expression_only=False):
    """Per-frame channel mean; changing expression weight never rescales gesture."""
    weight = float(expression_weight)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('expr_weight must be finite and non-negative')
    errors = (prediction - target).square()
    if expression_only or split_pos >= errors.shape[-1]:
        return errors.mean(dim=-1)
    return (errors[..., :split_pos].sum(dim=-1)
            + weight * errors[..., split_pos:].sum(dim=-1)) / errors.shape[-1]


def require_finite_loss(loss):
    if loss.numel() != 1 or not torch.isfinite(loss).all():
        raise FloatingPointError('Nonfinite/scalar-invalid training loss; optimizer and checkpoints were not updated')


def validate_validation_metrics(metrics):
    if metrics is None:
        return
    fgd, mse, pck = metrics
    if mse is None or pck is None or not all(math.isfinite(float(v)) for v in metrics if v is not None):
        raise FloatingPointError('Nonfinite/missing validation metrics; refusing checkpoint update')
    if mse < 0 or not 0 <= pck <= 1:
        raise ValueError('Validation MSE/PCK outside valid range; refusing checkpoint update')


@contextmanager
def isolated_validation_rng(seed, device):
    """Repeat validation noise without advancing the training random streams."""
    device = torch.device(device)
    cuda_devices = ([device.index if device.index is not None else torch.cuda.current_device()]
                    if device.type == 'cuda' else [])
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            random.seed(int(seed))
            np.random.seed(int(seed) % (2**32))
            torch.random.default_generator.manual_seed(int(seed))
            for index in cuda_devices:
                torch.cuda.default_generators[index].manual_seed(int(seed))
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
