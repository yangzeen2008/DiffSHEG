"""Offline candidate only: differentiable block activity energy discrepancy.

No production integration/optimizer/model. This candidate needs its gradient
boundary checks; an activity value alone is not a motion-quality guarantee.
"""

def relative_activity_objective(prediction,target,*,scope,mean_axis_angle,std_axis_angle,face_mean,face_std):
    import torch
    from utils.rollout_objectives import _motion,_physical,_groups,_rotation_log,CANONICAL_SPINE_NECK_141_JOINTS
    _motion(prediction,'prediction');_motion(target,'target',reference=prediction)
    if prediction.shape[1] not in (40,60) or scope not in ('block10','full'):
        raise ValueError('Complete real submitted unit and frozen activity scope required')
    stats=dict(mean_axis_angle=mean_axis_angle,std_axis_angle=std_axis_angle,face_mean=face_mean,face_std=face_std)
    rp,fp=_physical(prediction,**stats);rg,fg=_physical(target.detach(),**stats)
    gestures,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS)
    # Disjoint subgroup objectives; all/body and face/all remain diagnostics.
    gesture_groups={k:v for k,v in gestures.items() if k!='all'}
    face_groups={k:v for k,v in faces.items() if k!='face'}
    step=10 if scope=='block10' else prediction.shape[1];rows=[]
    for start in range(0,prediction.shape[1],step):
        stop=min(start+step,prediction.shape[1]);energy={}
        for label,r,f in [('prediction',rp,fp),('target',rg,fg)]:
            rr=r[:,start:stop];ff=f[:,start:stop]
            # Same ordered SO3 pair distances as the established metric.
            ge=_rotation_log(rr[:,:,None].transpose(-1,-2)@rr[:,None,:]).square().sum(-1).mean(dim=(1,2))
            # Pair-difference variance is exactly zero on identical frames and
            # equals population temporal variance (metric uses mean-centering).
            fe=(ff[:,:,None,:]-ff[:,None,:,:]).square().mean(dim=(1,2))*.5
            energy[label]=(ge,fe)
        for kind,groups,index in [('gesture',gesture_groups,0),('face',face_groups,1)]:
            for group,ids in groups.items():
                P=energy['prediction'][index][:,ids].mean();G=energy['target'][index][:,ids].mean().detach();S=P+G
                denominator=torch.where(S>0,S,torch.ones_like(S))
                loss=(P-G).square()/denominator.square()
                if not torch.isfinite(loss) or not torch.isfinite(P) or not torch.isfinite(G):raise ValueError('Nonfinite activity component')
                rows.append(dict(scope=scope,start=start,stop=stop,kind=kind,group=group,prediction_energy=P,target_energy=G,loss=loss))
    return dict(loss=torch.stack([x['loss'] for x in rows]).mean(),rows=rows,definition='mean((P-G)^2/(P+G)^2), both0 ->0, no epsilon/fitted scale; target detached',training_admitted=False)
