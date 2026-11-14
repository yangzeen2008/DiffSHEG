"""Data binding and actual torch VJP primitive for the42 physical normals.

Loading a bank does not authorize GPU execution or verify the model graph.
The owned executor must independently bind complete-reference sources,
theta1/B1, checkpoint parity, generated-history graph, seed, and resource caps.
"""
import hashlib
from assets.individual_activity_intervals_e310_v1 import KEYS

def load_individual_output_normals(path,manifest,live_committed):
    import numpy as np,torch
    if not isinstance(live_committed,torch.Tensor) or live_committed.shape!=(1,60,192) or live_committed.dtype!=torch.float64:
        raise ValueError('Exact full60 Float64 committed tensor required')
    with open(path,'rb') as file:
        raw=file.read()
    if len(raw)!=manifest['gradient_binding']['bytes'] or hashlib.sha256(raw).hexdigest()!=manifest['gradient_binding']['sha256']:
        raise ValueError('Frozen42-normal bank binding differs')
    live=live_committed.detach().cpu().contiguous().numpy()
    if hashlib.sha256(live.tobytes(order='C')).hexdigest()!=manifest['committed_float64_bytes_sha256']:
        raise ValueError('Live committed point differs from the validated physical anchor')
    result=[]
    import io
    with np.load(io.BytesIO(raw),allow_pickle=False) as archive:
        if tuple(archive.files)!=KEYS or tuple(manifest['region_keys'])!=KEYS:
            raise ValueError('Exact ordered original42 region bank required')
        for key in KEYS:
            value=archive[key]
            if value.shape!=(1,60,192) or value.dtype!=np.float64 or not np.isfinite(value).all() or not np.any(value):
                raise ValueError('Every normal must have full finite nonzero Float64 coordinates')
            result.append((key,torch.from_numpy(value.copy()).to(live_committed.device)))
    return tuple(result)

def individual_parameter_pullback(live_committed,named_parameters,normal,*,retain_graph):
    import torch
    pairs=tuple(named_parameters)
    if len(pairs)!=552 or len({name for name,value in pairs})!=552 or sum(value.numel() for name,value in pairs)!=156042224:
        raise ValueError('Original complete552-parameter/156M topology required')
    if not live_committed.requires_grad or live_committed.shape!=(1,60,192) or live_committed.dtype!=torch.float64:
        raise ValueError('Live original checkpoint output graph required')
    if normal.shape!=live_committed.shape or normal.dtype!=live_committed.dtype or normal.device!=live_committed.device or normal.requires_grad:
        raise ValueError('Validated detached output normal on the actual device required')
    if any(value.dtype!=torch.float64 or not value.requires_grad or value.device!=live_committed.device for name,value in pairs):
        raise ValueError('Every real temporary parameter must be live and match the checkpoint output')
    gradients=torch.autograd.grad(live_committed,[value for name,value in pairs],grad_outputs=normal,
        allow_unused=True,retain_graph=retain_graph)
    return tuple((name,gradient) for (name,value),gradient in zip(pairs,gradients))
