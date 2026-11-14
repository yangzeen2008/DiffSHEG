"""Two right-arm pose supports from the original native physical objective."""
def scalar(committed,bank,metric):
    import torch
    from utils.rollout_objectives import compute_rollout_objectives
    if metric not in ('component_mse/gesture_pose/seam/right_arm','component_mse/gesture_pose/interior/right_arm'):
        raise ValueError('Only the fixed right-arm pose seam/interior metrics')
    truth=torch.as_tensor(bank['gt_normalized'][0,:60][None],dtype=committed.dtype,device=committed.device)
    result=compute_rollout_objectives(committed,truth,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,
        mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    return result['group_losses']['gesture_pose'][metric.split('/')[2]]['right_arm']
