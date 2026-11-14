"""Three fixed physical scalars, using the original differentiable objective."""
def scalar(committed,bank,metric):
    import torch
    from utils.rollout_objectives import compute_rollout_objectives,_physical,_groups,_rotation_log,CANONICAL_SPINE_NECK_141_JOINTS
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    if metric.startswith('component_mse/'):
        if metric not in ('component_mse/face_reconstruction/interior/mouth_jaw','component_mse/gesture_pose/interior/left_fingers'):raise ValueError('Unrequested component scalar')
        truth=torch.as_tensor(bank['gt_normalized'][0,:60][None],dtype=committed.dtype,device=committed.device)
        result=compute_rollout_objectives(committed,truth,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats)
        _,kind,support,group=metric.split('/');return result['group_losses'][kind][support][group]
    if metric!='amplitude_absolute_error/block/0:10/gesture_pairwise_rms_radians/right_fingers':raise ValueError('Unrequested energy scalar')
    rotation,unused=_physical(committed,**stats);groups,unused=_groups(CANONICAL_SPINE_NECK_141_JOINTS);part=rotation[:,:10,groups['right_fingers']]
    return _rotation_log(part[:,:,None].transpose(-1,-2)@part[:,None,:]).square().sum(-1).mean()
