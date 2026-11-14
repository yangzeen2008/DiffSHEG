"""State isolation for read-only model scoring, including failure paths."""

from contextlib import contextmanager
from pathlib import Path

import torch


def require_existing_lmdb(path):
    """Refuse cache preparation before a read-only dataset is opened."""
    directory = Path(path)
    if not (directory / 'data.mdb').is_file():
        raise FileNotFoundError(
            f'Read-only evaluation requires an existing LMDB: {directory}. '
            'Prepare the cache separately with --mode prepare_cache.'
        )


@contextmanager
def preserved_evaluation_state(*models):
    """Use eval mode temporarily and restore mixed modes and mutable buffers.

    Parameters and existing gradients are not copied or cleared. Scoring must
    run under ``torch.no_grad()``; this guard also restores accidental buffer
    mutations without incrementing unchanged tensors' autograd versions.
    """
    modules = {}
    buffers = {}
    for model in models:
        if model is None:
            continue
        for module in model.modules():
            modules.setdefault(id(module), (module, module.training))
        for buffer in model.buffers():
            buffers.setdefault(id(buffer), (buffer, buffer.detach().clone()))
    try:
        for model in models:
            if model is not None:
                model.eval()
        yield
    finally:
        with torch.no_grad():
            for buffer, saved in buffers.values():
                # equal() treats NaNs as unequal: restoring them is appropriate.
                if not torch.equal(buffer, saved):
                    buffer.copy_(saved)
        for module, training in modules.values():
            module.training = training
