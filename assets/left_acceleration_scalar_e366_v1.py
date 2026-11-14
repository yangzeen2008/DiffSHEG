"""One fixed native left-finger interior acceleration scalar."""
def scalar(committed,bank,metric):
    import torch
    from utils.rollout_objectives import compute_rollout_objectives
    if metric!='component_mse/gesture_acceleration/interior/left_fingers':
        raise ValueError('Only the fixed left-finger interior acceleration metric')
    truth=torch.as_tensor(bank['gt_normalized'][0,:60][None],dtype=committed.dtype,device=committed.device)
    result=compute_rollout_objectives(committed,truth,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,
        mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    return result['group_losses']['gesture_acceleration']['interior']['left_fingers']
