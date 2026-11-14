"""Graph-free history validation, separate from the unchanged training validator."""
from utils.c010_es_owned_process import require


def arrays_from_rollout(result,noises):
    """Copy raw observations before semantic checks, for failure diagnostics."""
    require(len(noises)==4,'Four complete raw noise windows')
    arrays={k:result[k].detach().cpu().numpy().copy() for k in ('reference_committed','candidate_committed')}
    for i in range(4):
        for track in ('reference','candidate'):
            arrays[f'{track}_window_{i}']=result[track+'_windows'][i].detach().cpu().numpy().copy()
            arrays[f'{track}_prefix_{i}']=result[track+'_prefix_history'][i]['gt'].detach().cpu().numpy().copy()
            arrays[f'{track}_mask_{i}']=result[track+'_prefix_history'][i]['outpainting_mask'].detach().cpu().numpy().copy()
        arrays[f'noise_initial_{i}']=noises[i].initial.detach().cpu().numpy().copy()
        arrays[f'noise_prefix_{i}']=noises[i].prefix.detach().cpu().numpy().copy()
    return arrays


def verify_inference_rollout(result,arrays):
    import numpy as np
    import torch
    from utils.c010_arm_zero_update_pipeline import _verify_arrays
    from utils.c010_arm_dual_executor import arm_coordinates
    require(result['build_graph'] is False,'Inference rollout must explicitly disable the graph')
    tensors=[]
    for track in ('reference','candidate'):
        require(len(result[track+'_windows'])==len(result[track+'_prefix_history'])==4,'Complete four-window inference observations')
        tensors.append((track+'_committed',result[track+'_committed']))
        for i in range(4):
            tensors.append((f'{track}_window_{i}',result[track+'_windows'][i]))
            tensors.append((f'{track}_prefix_{i}',result[track+'_prefix_history'][i]['gt']))
            tensors.append((f'{track}_mask_{i}',result[track+'_prefix_history'][i]['outpainting_mask']))
    require(all(torch.is_tensor(q) and q.requires_grad is False and q.grad_fn is None for _,q in tensors),'No live inference output or history graph allowed')
    require(all(np.array_equal(q.detach().cpu().numpy(),arrays[key]) for key,q in tensors),'Raw inference archive exactly matches live observations')
    # Detach-to-archive cannot conceal live graph flags: those are checked above.
    # The original inference checker verifies exact own histories, no future
    # data, masks, clamping, stitching and protected commits/history values.
    protection=_verify_arrays(arrays,np)
    protected=[i for i in range(192) if i not in set(arm_coordinates())]
    for i in range(4):
        for kind in ('window','prefix'):
            require(np.array_equal(arrays[f'candidate_{kind}_{i}'][...,protected],arrays[f'reference_{kind}_{i}'][...,protected]),'Protected inference windows/history exact')
    return protection
