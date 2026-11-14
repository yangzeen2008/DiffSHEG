"""Two native seam MSEs evaluated by the original physical objective module."""
def scalar(committed,bank,metric):
    import torch
    from utils.rollout_objectives import compute_rollout_objectives
    if metric not in ('component_mse/face_reconstruction/seam/mouth_jaw','component_mse/gesture_pose/seam/left_fingers'):
        raise ValueError('Only the two frozen seam scalar expressions')
    truth=torch.as_tensor(bank['gt_normalized'][0,:60][None],dtype=committed.dtype,device=committed.device)
    losses=compute_rollout_objectives(committed,truth,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,
        mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    _,kind,support,group=metric.split('/')
    return losses['group_losses'][kind][support][group]
