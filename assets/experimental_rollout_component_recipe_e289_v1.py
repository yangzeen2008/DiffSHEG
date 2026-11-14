"""Exact loss ablation recipes; no configurable coefficients or runtime calls."""
COMPONENTS=('gesture_pose','gesture_velocity','gesture_acceleration','gesture_jerk','face_reconstruction','face_velocity','face_acceleration','face_jerk')
RECIPES={
    'original_only':(0.,)*8,
    'original_plus_rollout_reconstruction':(.125,0.,0.,0.,.125,0.,0.,0.),
    'original_plus_rollout':(.125,)*8,
}

def coefficients(arm):
    if arm not in RECIPES:raise ValueError('Exact frozen component recipe required')
    return RECIPES[arm]

def weighted_objective(losses,arm):
    if tuple(losses)!=COMPONENTS:raise ValueError('All eight native losses required in original order')
    total=None
    for loss,weight in zip(losses.values(),coefficients(arm)):
        if weight:
            total=loss*weight if total is None else total+loss*weight
    return total
