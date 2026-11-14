"""Two right-finger pose supports from the original physical objective."""
def scalar(committed,bank,metric):
    import torch
    from utils.rollout_objectives import compute_rollout_objectives
    if metric not in ('component_mse/gesture_pose/seam/right_fingers','component_mse/gesture_pose/interior/right_fingers'):
        raise ValueError('Only the fixed right-finger pose seam/interior scalars')
    truth=torch.as_tensor(bank['gt_normalized'][0,:60][None],dtype=committed.dtype,device=committed.device)
    result=compute_rollout_objectives(committed,truth,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,
        mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    _,kind,support,group=metric.split('/')
    return result['group_losses'][kind][support][group]
