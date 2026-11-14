"""Case-local native scalar and independent physical adjoint including face acceleration."""
def torch_scalar(torch,y,truth,bank,packet,native,budget):
    from utils.rollout_objectives import _physical,_rotation_log
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    R,F=_physical(y,**stats)
    with torch.no_grad():Rt,Ft=_physical(truth,**stats)
    R=R[0];F=F[0];Rt=Rt[0];Ft=Ft[0];terms=[];weighted=[];pairs={}
    for term in packet['primitive_terms']:
        budget();kind=term['family'];lineage=term.get('physical_primitive_lineage',term.get('active_raw_coordinate_lineage'))
        if kind=='amplitude_energy':
            row=native[lineage['native']];start,stop=row['span'];gesture=row['amplitude_kind'].startswith('gesture')
            group=native['component_mse/%s/full/%s'%('gesture_pose' if gesture else 'face_reconstruction',row['group'])]['group_indices']
            if gesture:
                key=(start,stop,tuple(group))
                if key not in pairs:
                    part=R[start:stop][:,group];pairs[key]=_rotation_log(part[:,None].transpose(-1,-2)@part[None,:])
                value=pairs[key].square().sum(-1).mean()
            else:
                f=F[start:stop][:,group];value=(f-f.mean(dim=0,keepdim=True)).square().mean()
            value=(value.sqrt()-row['target_amplitude']).abs()
        elif kind=='native_face_extreme':
            row=native[term['key']];ids=row['group_indices'];part=F[:,ids];maximum=part.max()
            with torch.no_grad():
                active=(part==maximum).nonzero().tolist();cells=[dict(frame=i,channel_index=ids[j]) for i,j in active]
                if cells!=term['active_branch']['active_cells'] or float(maximum-row['target_extreme'])<=0:raise ValueError('Actual unique max/abs branch changed')
            value=(maximum-row['target_extreme']).abs()
        elif kind=='raw_face':
            value=F[lineage['frame'],lineage['channel_index']]
        elif kind=='MSE':
            row=native[term['key']];frames=row['committed_endpoints'];ids=row['group_indices']
            if row['component']=='gesture_pose':
                error=_rotation_log(R[frames][:,ids].transpose(-1,-2)@Rt[frames][:,ids]);value=error.square().sum(-1).mean()
            elif row['component']=='gesture_velocity':
                # Same physical temporal definition as rollout_objectives:
                # body-angular log divided by dt, then squared velocity error.
                dt=1/15
                velocity=_rotation_log(R[:-1].transpose(-1,-2)@R[1:])/dt
                with torch.no_grad():target_velocity=_rotation_log(Rt[:-1].transpose(-1,-2)@Rt[1:])/dt
                endpoints=[frame-1 for frame in frames]
                error=velocity[endpoints][:,ids]-target_velocity[endpoints][:,ids]
                value=error.square().sum(-1).mean()
            elif row['component']=='gesture_jerk':
                dt=1/15;velocity=_rotation_log(R[:-1].transpose(-1,-2)@R[1:])/dt
                with torch.no_grad():target=_rotation_log(Rt[:-1].transpose(-1,-2)@Rt[1:])/dt
                acceleration=torch.diff(velocity,dim=0)/dt;jerk=torch.diff(acceleration,dim=0)/dt
                target_acceleration=torch.diff(target,dim=0)/dt;target_jerk=torch.diff(target_acceleration,dim=0)/dt
                endpoints=[frame-3 for frame in frames];error=jerk[endpoints][:,ids]-target_jerk[endpoints][:,ids]
                value=error.square().sum(-1).mean()
            elif row['component']=='face_acceleration':
                dt=1/15
                acceleration=(F[1:]-F[:-1])/dt
                acceleration=(acceleration[1:]-acceleration[:-1])/dt
                target=(Ft[1:]-Ft[:-1])/dt
                target=(target[1:]-target[:-1])/dt
                endpoints=[frame-2 for frame in frames]
                error=acceleration[endpoints][:,ids]-target[endpoints][:,ids]
                value=error.square().mean()
            elif row['component']=='face_velocity':
                dt=1/15
                right=frames;left=[frame-1 for frame in frames]
                error=(F[right][:,ids]-F[left][:,ids])/dt-(Ft[right][:,ids]-Ft[left][:,ids])/dt
                value=error.square().mean()
            else:
                if row['component']!='face_reconstruction':raise ValueError('Only observed certificate MSE components')
                value=(F[frames][:,ids]-Ft[frames][:,ids]).square().mean()
        else:
            if kind!='transition_energy':raise ValueError('Fixed certificate primitive kind')
            i,j,k=lineage['frame_from'],lineage['frame_to'],lineage['joint_index'];value=_rotation_log(R[i,k].T@R[j,k]).square().sum()
        terms.append(value);weighted.append((value-term['reference_cap'])*term['actual_signed_Float64_scalar_coefficient'])
    return torch.stack(weighted).sum(),torch.stack(terms)

def analytic_adjoint(np,Rotation,y,truth,bank,packet,native,budget,need):
    """Analytic transpose Jr/Log maps for all11520 coordinates, independently."""
    std=np.maximum(bank['aa_std'].astype(np.float64),.01);face_std=bank['face_std'].astype(np.float64)
    a=(y[0,:,:141]*std+bank['aa_mean']).reshape(60,47,3)
    at=(truth[0,:,:141]*std+bank['aa_mean']).reshape(60,47,3)
    R=Rotation.from_rotvec(a.reshape(-1,3)).as_matrix().reshape(60,47,3,3)
    Rt=Rotation.from_rotvec(at.reshape(-1,3)).as_matrix().reshape(60,47,3,3)
    F=y[0,:,141:]*face_std+bank['face_mean'];Ft=truth[0,:,141:]*face_std+bank['face_mean']
    theta=np.linalg.norm(a,axis=-1);s=theta*theta;small=theta<1e-4;JA=np.empty_like(theta);JB=np.empty_like(theta)
    JA[small]=.5-s[small]/24+s[small]**2/720-s[small]**3/40320
    JB[small]=1/6-s[small]/120+s[small]**2/5040-s[small]**3/362880
    JA[~small]=(1-np.cos(theta[~small]))/s[~small];JB[~small]=(theta[~small]-np.sin(theta[~small]))/theta[~small]**3
    margins=[];pair_cache={}
    def log(S):
        w=Rotation.from_matrix(S.reshape(-1,3,3)).as_rotvec().reshape(S.shape[:-2]+(3,));angle=np.linalg.norm(w,axis=-1)
        gap=float((np.pi-angle).min());need(gap>1e-8,'Selected primitive logs exclude original pi branch cut');margins.append(gap);return w
    def transpose_log(w,q):
        angle=np.linalg.norm(w,axis=-1);s=angle*angle;small=angle<1e-4;C=np.empty_like(angle)
        C[small]=1/12+s[small]/720+s[small]**2/30240+s[small]**3/1209600
        C[~small]=(1-.5*angle[~small]/np.tan(.5*angle[~small]))/s[~small]
        return q-.5*np.cross(w,q)+C[...,None]*np.cross(w,np.cross(w,q))
    def accumulate_pair(body,start,stop,ids,S,w,scale):
        q=2*w*scale;eta=transpose_log(w,q)
        left=(S@eta[...,None])[...,0].sum(axis=1);right=eta.sum(axis=0)
        body[np.arange(start,stop)[:,None],np.asarray(ids)[None,:]]+=right-left
    gradients=[];values=[]
    for term in packet['primitive_terms']:
        budget();body=np.zeros((60,47,3));facial=np.zeros((60,51));kind=term['family'];lineage=term.get('physical_primitive_lineage',term.get('active_raw_coordinate_lineage'))
        if kind=='amplitude_energy':
            row=native[lineage['native']];start,stop=row['span'];gesture=row['amplitude_kind'].startswith('gesture')
            ids=native['component_mse/%s/full/%s'%('gesture_pose' if gesture else 'face_reconstruction',row['group'])]['group_indices']
            if gesture:
                key=(start,stop,tuple(ids))
                if key not in pair_cache:
                    part=R[start:stop][:,ids];S=np.swapaxes(part[:,None],-1,-2)@part[None,:];pair_cache[key]=(S,log(S))
                S,w=pair_cache[key];value=float(np.square(w).sum(-1).mean());accumulate_pair(body,start,stop,ids,S,w,1/((stop-start)**2*len(ids)))
            else:
                f=F[start:stop][:,ids];center=f-f.mean(axis=0,keepdims=True);value=float(np.square(center).mean())
                g=2*center/((stop-start)*len(ids));g-=g.mean(axis=0,keepdims=True)
                facial[np.arange(start,stop)[:,None],np.asarray(ids)[None,:]]+=g
            amplitude=float(np.sqrt(value));difference=amplitude-row['target_amplitude']
            sign=1 if difference>0 else -1 if difference<0 else 0
            need(amplitude>0 and sign==row['current_abs_sign'] and sign!=0,'Same current positive amplitude and absolute-value branch')
            factor=sign/(2*amplitude);body*=factor;facial*=factor;value=abs(difference)
        elif kind=='native_face_extreme':
            row=native[term['key']];ids=row['group_indices'];part=F[:,ids];maximum=float(part.max());active=np.argwhere(part==maximum)
            cells=[dict(frame=int(i),channel_index=int(ids[j])) for i,j in active]
            need(cells==term['active_branch']['active_cells'] and maximum>row['target_extreme'],'Actual unique max/abs branch retained')
            cell=cells[0];facial[cell['frame'],cell['channel_index']]=1.;value=maximum-row['target_extreme']
        elif kind=='raw_face':
            frame,channel=lineage['frame'],lineage['channel_index'];value=float(F[frame,channel]);facial[frame,channel]=1.
        elif kind=='MSE':
            row=native[term['key']];frames=row['committed_endpoints'];ids=row['group_indices'];den=len(frames)*len(ids)
            if row['component']=='gesture_pose':
                S=np.swapaxes(R[frames][:,ids],-1,-2)@Rt[frames][:,ids];w=log(S);value=float(np.square(w).sum(-1).mean())
                eta=transpose_log(w,2*w/den);body[np.asarray(frames)[:,None],np.asarray(ids)[None,:]]-=(S@eta[...,None])[...,0]
            elif row['component']=='gesture_velocity':
                dt=1/15;right=np.asarray(frames);left=right-1;joints=np.asarray(ids)
                S=np.swapaxes(R[left][:,ids],-1,-2)@R[right][:,ids]
                target_S=np.swapaxes(Rt[left][:,ids],-1,-2)@Rt[right][:,ids]
                w=log(S);target_w=log(target_S);error=w/dt-target_w/dt
                value=float(np.square(error).sum(-1).mean())
                eta=transpose_log(w,2*error/(den*dt))
                body[right[:,None],joints[None,:]]+=eta
                body[left[:,None],joints[None,:]]-=(S@eta[...,None])[...,0]
            elif row['component']=='gesture_jerk':
                dt=1/15;joints=np.asarray(ids);S=np.swapaxes(R[:-1][:,ids],-1,-2)@R[1:][:,ids]
                target_S=np.swapaxes(Rt[:-1][:,ids],-1,-2)@Rt[1:][:,ids];w=log(S);target_w=log(target_S)
                velocity=w/dt;target_velocity=target_w/dt;acceleration=np.diff(velocity,axis=0)/dt
                jerk=np.diff(acceleration,axis=0)/dt;target_jerk=np.diff(np.diff(target_velocity,axis=0)/dt,axis=0)/dt
                endpoints=np.asarray(frames)-3;error=jerk[endpoints]-target_jerk[endpoints];value=float(np.square(error).sum(-1).mean())
                jerk_adjoint=np.zeros_like(jerk);jerk_adjoint[endpoints]=2*error/den
                acceleration_adjoint=np.zeros_like(acceleration);acceleration_adjoint[1:]+=jerk_adjoint/dt;acceleration_adjoint[:-1]-=jerk_adjoint/dt
                velocity_adjoint=np.zeros_like(velocity);velocity_adjoint[1:]+=acceleration_adjoint/dt;velocity_adjoint[:-1]-=acceleration_adjoint/dt
                eta=transpose_log(w,velocity_adjoint/dt);right=np.arange(1,60);left=right-1
                np.add.at(body,(right[:,None],joints[None,:]),eta)
                np.add.at(body,(left[:,None],joints[None,:]),-(S@eta[...,None])[...,0])
            elif row['component']=='face_acceleration':
                dt=1/15;right=np.asarray(frames);channels=np.asarray(ids)
                velocity=np.diff(F,axis=0)/dt;target_velocity=np.diff(Ft,axis=0)/dt
                error=(np.diff(velocity,axis=0)/dt)[right-2][:,ids]-(np.diff(target_velocity,axis=0)/dt)[right-2][:,ids]
                value=float(np.square(error).mean())
                # Reverse both original diff/dt operations, accumulating overlapping endpoints.
                h=2*error/den
                velocity_adjoint=np.zeros_like(velocity)
                np.add.at(velocity_adjoint,((right-1)[:,None],channels[None,:]),h/dt)
                np.add.at(velocity_adjoint,((right-2)[:,None],channels[None,:]),-h/dt)
                facial[1:]+=velocity_adjoint/dt
                facial[:-1]-=velocity_adjoint/dt
            elif row['component']=='face_velocity':
                dt=1/15;right=np.asarray(frames);left=right-1;channels=np.asarray(ids)
                error=(F[right][:,ids]-F[left][:,ids])/dt-(Ft[right][:,ids]-Ft[left][:,ids])/dt
                value=float(np.square(error).mean());gradient=2*error/(den*dt)
                facial[right[:,None],channels[None,:]]+=gradient
                facial[left[:,None],channels[None,:]]-=gradient
            else:
                need(row['component']=='face_reconstruction','Fixed face MSE support');error=F[frames][:,ids]-Ft[frames][:,ids];value=float(np.square(error).mean())
                facial[np.asarray(frames)[:,None],np.asarray(ids)[None,:]]+=2*error/den
        else:
            need(kind=='transition_energy','Fixed transition primitive');i,j,k=lineage['frame_from'],lineage['frame_to'],lineage['joint_index']
            S=R[i,k].T@R[j,k];w=log(S);value=float(np.square(w).sum());eta=transpose_log(w,2*w)
            body[j,k]+=eta;body[i,k]-=S@eta
        aa_grad=body+JA[...,None]*np.cross(a,body)+JB[...,None]*np.cross(a,np.cross(a,body))
        q=np.concatenate((aa_grad.reshape(60,141)*std,facial*face_std),axis=1)[None]
        need(q.shape==(1,60,192) and np.isfinite(q).all(),'Complete finite independent output cotangent')
        gradients.append(q);values.append(value)
    terms=np.stack(gradients);coeff=np.asarray([t['actual_signed_Float64_scalar_coefficient'] for t in packet['primitive_terms']])
    return dict(primitive_cotangents=terms,composite_cotangent=np.sum(terms*coeff[:,None,None,None],axis=0),primitive_values=np.asarray(values),
        scalar=float(np.dot(coeff,np.asarray(values)-np.asarray([t['reference_cap'] for t in packet['primitive_terms']]))),minimum_principal_log_pi_gap=min(margins) if margins else None,no_rotation_logs=not bool(margins))
