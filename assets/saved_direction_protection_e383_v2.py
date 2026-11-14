"""CPU output-space geometry and independent SO(3) directional expressions.

No network, parameter state, coefficient, finite perturbation, or optimizer.
All derivatives refer to the single already observed E346 output response.
"""
import collections
import math


def scipy_geometry(np, Rotation, y, v, truth, bank, budget, need):
    """Independent right-Jacobian Exp/Log calculus, not Torch autograd."""
    std=np.maximum(bank['aa_std'].astype(np.float64),.01)
    a=(y[...,:141]*std+bank['aa_mean']).reshape(60,47,3)
    da=(v[...,:141]*std).reshape(60,47,3)
    at=(truth[...,:141]*std+bank['aa_mean']).reshape(60,47,3)
    R=Rotation.from_rotvec(a.reshape(-1,3)).as_matrix().reshape(60,47,3,3)
    Rt=Rotation.from_rotvec(at.reshape(-1,3)).as_matrix().reshape(60,47,3,3)
    theta=np.linalg.norm(a,axis=-1);t2=theta*theta;small=theta<1e-4
    A=np.empty_like(theta);B=np.empty_like(theta)
    A[small]=.5-t2[small]/24+t2[small]**2/720-t2[small]**3/40320
    B[small]=1/6-t2[small]/120+t2[small]**2/5040-t2[small]**3/362880
    A[~small]=(1-np.cos(theta[~small]))/t2[~small]
    B[~small]=(theta[~small]-np.sin(theta[~small]))/theta[~small]**3
    body=da-A[...,None]*np.cross(a,da)+B[...,None]*np.cross(a,np.cross(a,da))
    def relative(left,right,vl,vr):
        budget();S=np.swapaxes(left,-1,-2)@right
        w=Rotation.from_matrix(S.reshape(-1,3,3)).as_rotvec().reshape(S.shape[:-2]+(3,))
        angle=np.linalg.norm(w,axis=-1);margin=float((np.pi-angle).min())
        need(margin>1e-8,'Independent principal-log derivative excludes the pi branch cut at the frozen numerical distance')
        eta=vr-(np.swapaxes(S,-1,-2)@np.asarray(vl)[...,None])[...,0]
        t2=angle*angle;small=angle<1e-4;C=np.empty_like(angle)
        C[small]=1/12+t2[small]/720+t2[small]**2/30240+t2[small]**3/1209600
        C[~small]=(1-.5*angle[~small]/np.tan(.5*angle[~small]))/t2[~small]
        dw=eta+.5*np.cross(w,eta)+C[...,None]*np.cross(w,np.cross(w,eta))
        return w,dw,margin
    pose,dpose,m0=relative(R,Rt,body,np.zeros_like(body))
    adjacent,dadjacent,m1=relative(R[:-1],R[1:],body[:-1],body[1:])
    target_adjacent=Rotation.from_matrix((np.swapaxes(Rt[:-1],-1,-2)@Rt[1:]).reshape(-1,3,3)).as_rotvec().reshape(59,47,3)
    pairs={};margins=[m0,m1]
    for start,stop in [(i,i+10) for i in range(0,60,10)]+[(0,60)]:
        w,dw,margin=relative(R[start:stop,None],R[None,start:stop],body[start:stop,None],body[None,start:stop])
        pairs[f'{start}:{stop}']=(w,dw);margins.append(margin)
    F=y[0,:,141:]*bank['face_std']+bank['face_mean'];dF=v[0,:,141:]*bank['face_std']
    Ft=truth[0,:,141:]*bank['face_std']+bank['face_mean']
    return dict(pose=(pose,dpose),adjacent=(adjacent,dadjacent),target_adjacent=target_adjacent,
        face=(F,dF),target_face=Ft,pairs=pairs,minimum_log_pi_margin=min(margins))


def torch_geometry(np, torch, y, v, truth, bank, budget, need):
    """One small CPU dual level for physical output transforms only."""
    from torch.autograd import forward_ad as ad
    from utils.rollout_objectives import _physical,_rotation_log
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    def unpack(value,shape):
        p,t=ad.unpack_dual(value)
        need(p.dtype==torch.float64 and t is not None and t.dtype==p.dtype,'Complete Double CPU output-geometry tangent, never missing-to-zero')
        p=p.detach().numpy().reshape(shape).copy();t=t.detach().numpy().reshape(shape).copy()
        need(np.isfinite(p).all() and np.isfinite(t).all(),'Finite physical primitive and tangent')
        return p,t
    with torch.no_grad():
        Rt,Ft=_physical(torch.from_numpy(truth),**stats)
        target_adjacent=_rotation_log(Rt[:,:-1].transpose(-1,-2)@Rt[:,1:]).numpy()[0].copy()
        target_face=Ft.numpy()[0].copy()
        with ad.dual_level():
            R,F=_physical(ad.make_dual(torch.from_numpy(y),torch.from_numpy(v)),**stats)
            pose=unpack(_rotation_log(R.transpose(-1,-2)@Rt),(60,47,3))
            adjacent=unpack(_rotation_log(R[:,:-1].transpose(-1,-2)@R[:,1:]),(59,47,3))
            face=unpack(F,(60,51));pairs={}
            for start,stop in [(i,i+10) for i in range(0,60,10)]+[(0,60)]:
                budget();part=R[:,start:stop]
                pairs[f'{start}:{stop}']=unpack(_rotation_log(part[:,:,None].transpose(-1,-2)@part[:,None,:]),(stop-start,stop-start,47,3))
    return dict(pose=pose,adjacent=adjacent,face=face,pairs=pairs,target_adjacent=target_adjacent,target_face=target_face)


def compare_geometry(np, first, second, protocol, budget, need):
    rows=[]
    items=[(key,first[key],second[key]) for key in ('pose','adjacent','face')]
    items += [('pairs/'+key,first['pairs'][key],second['pairs'][key]) for key in first['pairs']]
    for name,one,two in items:
        budget()
        for side,(a,b) in enumerate(zip(one,two)):
            diff=np.abs(a-b);limit=protocol['primitive_abs']+protocol['primitive_rel']*np.abs(b)
            need(np.isfinite(a).all() and np.isfinite(b).all() and np.all(diff<=limit),'Every physical primitive coordinate independently agrees with analytic SO3 calculus')
            rows.append(dict(primitive=name,quantity='primal' if side==0 else 'directional_derivative',coordinates=a.size,
                maximum_abs_error=float(diff.max()),maximum_error_over_numeric_limit=float((diff/limit).max())))
    return rows


def slopes(np, core, contract, support_masks, need):
    """Exact directional rules for squared losses/abs/max/min, including ties."""
    dt=1/15;F,dF=core['face'];Ft=core['target_face'];adj,dadj=core['adjacent'];pose,dpose=core['pose']
    pred=[adj/dt];derivative=[dadj/dt];target=[core['target_adjacent']/dt]
    for unused in range(2):
        pred.append(np.diff(pred[-1],axis=0)/dt);derivative.append(np.diff(derivative[-1],axis=0)/dt);target.append(np.diff(target[-1],axis=0)/dt)
    facial=[F];dfacial=[dF];tfacial=[Ft]
    for unused in range(3):
        facial.append(np.diff(facial[-1],axis=0)/dt);dfacial.append(np.diff(dfacial[-1],axis=0)/dt);tfacial.append(np.diff(tfacial[-1],axis=0)/dt)
    values={};directions={};branches={};energies={}
    # Original norm(angular_velocity)*dt arithmetic for peak primals.
    theta=np.linalg.norm(adj/dt,axis=-1)*dt
    energy=np.square(adj).sum(-1);denergy=2*(adj*dadj).sum(-1)
    angle_plus=np.empty_like(theta);angle_minus=np.empty_like(theta);positive=theta>0
    angle_plus[positive]=(adj*dadj).sum(-1)[positive]/np.linalg.norm(adj,axis=-1)[positive]
    angle_minus[positive]=-angle_plus[positive]
    angle_plus[~positive]=np.linalg.norm(dadj,axis=-1)[~positive];angle_minus[~positive]=angle_plus[~positive]
    for row in contract['native_guard_rows']:
        key=row['metric'];parts=key.split('/');kind=parts[0]
        if kind=='component_mse':
            _,component,region,group=parts;order={'pose':0,'reconstruction':0,'velocity':1,'acceleration':2,'jerk':3}[component.split('_',1)[1]]
            mask=support_masks[order][region];ids=row['group_indices']
            if component=='gesture_pose':err=pose;de=dpose
            elif component.startswith('gesture_'):err=pred[order-1]-target[order-1];de=derivative[order-1]
            else:err=facial[order]-tfacial[order];de=dfacial[order]
            error=err[mask][:,ids];slope=de[mask][:,ids]
            if component.startswith('gesture_'):
                value=float(np.square(error).sum(-1).mean());d=float((2*error*slope).sum(-1).mean())
            else:value=float(np.square(error).mean());d=float((2*error*slope).mean())
            values[key]=value;directions[key]=(d,-d);branches[key]=dict(type='smooth_component_MSE')
        elif kind=='amplitude_absolute_error':
            start,stop=row['span'];ids=row.get('group_indices')
            if row['amplitude_kind'].startswith('gesture'):
                # Group membership recovered from same-family component row, never inferred from new data.
                ids=next(r['group_indices'] for r in contract['native_guard_rows'] if r['metric']==f'component_mse/gesture_pose/full/{row["group"]}')
                w,dw=core['pairs'][f'{start}:{stop}'];E=float(np.square(w[...,ids,:]).sum(-1).mean())
                dE=float((2*w[...,ids,:]*dw[...,ids,:]).sum(-1).mean())
            else:
                ids=next(r['group_indices'] for r in contract['native_guard_rows'] if r['metric']==f'component_mse/face_reconstruction/full/{row["group"]}')
                f=F[start:stop,ids];df=dF[start:stop,ids];f=f-f.mean(axis=0,keepdims=True);df=df-df.mean(axis=0,keepdims=True)
                E=float(np.square(f).mean());dE=float((2*f*df).mean())
            A=row['current_amplitude'];need(A>0,'Original amplitude derivative only on recorded positive branch')
            dA=dE/(2*A);sign=row['current_abs_sign'];values[key]=abs(math.sqrt(E)-row['target_amplitude'])
            directions[key]=(sign*dA,-sign*dA) if sign else (abs(dA),abs(dA))
            energies[f'{row["amplitude_kind"]}/{row["group"]}/{start}:{stop}']=dict(value=E,slope=dE)
            branches[key]=dict(type='positive_amplitude_native_abs',abs_sign=sign,at_abs_kink=sign==0,amplitude=A,energy_slope=dE)
        elif kind=='max_adjacent_angle_radians':
            endpoints=np.array(row['committed_endpoints'])-1;ids=row['group_indices']
            block=theta[endpoints][:,ids];value=float(block.max());active=np.argwhere(block==value)
            cells=[dict(frame_to=int(endpoints[i]+1),joint_index=int(ids[j])) for i,j in active]
            dp=angle_plus[endpoints][:,ids];dm=angle_minus[endpoints][:,ids]
            directions[key]=(float(max(dp[i,j] for i,j in active)),float(max(dm[i,j] for i,j in active)))
            values[key]=value;branches[key]=dict(type='maximum_adjacent_angle',active_cells=cells,unique_active=len(cells)==1)
        else:
            ids=row['group_indices'];part=F[:,ids];dpart=dF[:,ids]
            value=float(part.min() if row['extreme']=='min' else part.max());active=np.argwhere(part==value)
            ds=np.array([dpart[i,j] for i,j in active]);sign=1 if value>row['target_extreme'] else -1 if value<row['target_extreme'] else 0
            plus=float(ds.min() if row['extreme']=='min' else ds.max());minus=float((-ds).min() if row['extreme']=='min' else (-ds).max())
            directions[key]=(sign*plus,sign*minus) if sign else (abs(plus),abs(minus));values[key]=abs(value-row['target_extreme'])
            branches[key]=dict(type='native_abs_extreme',active_cells=[dict(frame=int(i),channel_index=int(ids[j])) for i,j in active],unique_active=len(active)==1,abs_sign=sign,at_abs_kink=sign==0)
    return dict(values=values,slopes=directions,branches=branches,energy_primitives=energies,
        transition_angle=theta,transition_energy=energy,transition_energy_slope=denergy,transition_angle_plus=angle_plus,transition_angle_minus=angle_minus,
        raw_face=F,raw_face_slope=dF)


def assemble(np, core, independent, contract, aliases, masks, native, original28, protocol, budget, need):
    one=slopes(np,core,contract,masks,need);two=slopes(np,independent,contract,masks,need)
    known={r['metric']:r for r in original28['rows']};rows=[]
    for row in contract['native_guard_rows']:
        budget();key=row['metric'];value=native[key];dp,dm=one['slopes'][key];ip,im=two['slopes'][key]
        need(value==row['E346_value'],'Exact original173 saved native values')
        need(abs(one['values'][key]-value)<=protocol['value_abs']+protocol['value_rel']*abs(value),'Physical formula reproduces native primal at declared arithmetic tolerance, never a relaxed cap')
        for x,y in [(dp,ip),(dm,im)]:need(math.isfinite(x) and math.isfinite(y) and abs(x-y)<=protocol['slope_abs']+protocol['slope_rel']*abs(y),'All173 two signed orientation derivatives independently checked')
        old_error=None
        if key in known:
            want=known[key]['observed_JVP_adjoint'];old_error=abs(dp-want)
            need(old_error<=protocol['known28_abs']+protocol['known28_rel']*abs(want),'Native expressions reproduce all28 actual admitted adjoints')
        rows.append(dict(metric=key,original_native_value=value,original_native_cap=row['original_native_cap'],currently_passed=row['currently_passed'],
            full_parameter_covector_available=row['current_parameter_derivative_available'],
            plus_unit_direction_derivative=dp,minus_unit_direction_derivative=dm,independent_plus_derivative=ip,independent_minus_derivative=im,
            primal_expression_abs_error=abs(one['values'][key]-value),maximum_independent_slope_error=max(abs(dp-ip),abs(dm-im)),
            known28_adjoint_error=old_error,branch=one['branches'][key],coefficient_or_orientation_not_selected=True))
    def counts(items):
        return {orientation:dict(increasing_native_error=sum(r[orientation+'_unit_direction_derivative']>0 for r in items),
            decreasing_native_error=sum(r[orientation+'_unit_direction_derivative']<0 for r in items),
            zero_local_slope=sum(r[orientation+'_unit_direction_derivative']==0 for r in items)) for orientation in ('plus','minus')}
    coverage={label:dict(count=len(part),effects=counts(part)) for label,part in [
        ('all173',rows),('original147_passing',[r for r in rows if r['currently_passed']]),
        ('previous145_without_full_covector',[r for r in rows if not r['full_parameter_covector_available']]),
        ('original26_failed',[r for r in rows if not r['currently_passed']]) ]}
    peaks=[]
    for label in ('transition_energy','transition_energy_slope'):
        need(np.all(np.abs(one[label]-two[label])<=protocol['slope_abs']+protocol['slope_rel']*np.abs(two[label])),
            'All2773 smooth transition-energy primitives independently checked, including zero-angle cases')
    for r in contract['conjunctive_peak_transition_rows']:
        t,j=r['frame_to']-1,r['joint_index'];theta=float(one['transition_angle'][t,j]);dE=float(one['transition_energy_slope'][t,j])
        near_zero=theta<=protocol['angle_identity_distance']
        peaks.append(dict(frame_to=t+1,joint_index=j,angle=theta,original_cap=r['effective_native_angle_cap'],
            angle_plus_derivative=None if near_zero else float(one['transition_angle_plus'][t,j]),
            angle_minus_derivative=None if near_zero else float(one['transition_angle_minus'][t,j]),
            energy=float(one['transition_energy'][t,j]),energy_plus_derivative=dE,energy_minus_derivative=-dE,
            at_zero_angle_norm_kink=theta==0,near_identity_norm_slope_not_admitted=near_zero,
            smooth_energy_derivative_verified=True,native_parents=r['native_parent_metrics']))
    face=[]
    for r in contract['conjunctive_raw_face_coordinate_rows']:
        t,ch=r['frame'],r['channel_index'];v=float(one['raw_face'][t,ch]);d=float(one['raw_face_slope'][t,ch])
        face.append(dict(frame=t,channel_index=ch,value=v,raw_coordinate_plus_derivative=d,raw_coordinate_minus_derivative=-d,
            effective_raw_lower=r['effective_raw_lower'],effective_raw_upper=r['effective_raw_upper'],lower_slack=v-r['effective_raw_lower'],
            upper_slack=r['effective_raw_upper']-v,lower_slack_plus_derivative=d,upper_slack_plus_derivative=-d))
    floors=[]
    for r in contract['original1440_other_face_floor_records']:
        t,ch=r['frame'],r['channel_index'];floors.append(dict(frame=t,channel_index=ch,required_raw_floor=r['required_raw_floor'],
            original_slack=float(one['raw_face'][t,ch])-r['required_raw_floor'],plus_slack_derivative=float(one['raw_face_slope'][t,ch]),
            minus_slack_derivative=-float(one['raw_face_slope'][t,ch])))
    exist=[]
    for r in contract['existential_range_obligations']:
        part=one['raw_face'][:,r['indices']];ds=one['raw_face_slope'][:,r['indices']];le=r['operator']=='some_cell_le'
        value=float(part.min() if le else part.max());active=np.argwhere(part==value);dd=np.array([ds[i,j] for i,j in active])
        exist.append(dict(metric=r['metric'],operator=r['operator'],original_bound=r['bound'],slack=r['bound']-value if le else value-r['bound'],
            plus_slack_derivative=-float(dd.min()) if le else float(dd.max()),minus_slack_derivative=float(dd.max()) if le else -float(dd.min()),
            all_current_active_cells=[dict(frame=int(i),channel_index=int(r['indices'][j])) for i,j in active],future_witness_not_frozen=True))
    by={r['metric']:r for r in rows};canonical=[dict(r,plus_native_derivative=by[r['metric']]['plus_unit_direction_derivative'],
        minus_native_derivative=by[r['metric']]['minus_unit_direction_derivative']) for r in contract['canonical42_direct_native_predicates']]
    identities=[]
    for r in contract['native_guard_rows']:
        if r['kind']=='native_component_MSE':
            want=math.fsum(t['weight_numerator']/t['weight_denominator']*by[t['metric']]['plus_unit_direction_derivative'] for t in r['exact_same_anchor_support_terms'])
            actual=by[r['metric']]['plus_unit_direction_derivative'];need(abs(actual-want)<=protocol['slope_abs']+protocol['slope_rel']*abs(want),'Original MSE weighted-support derivative identity')
            identities.append(dict(metric=r['metric'],error=abs(actual-want)))
    energy_identities=[]
    for r in contract['native_guard_rows']:
        if r['kind']=='native_absolute_amplitude_error' and r['group']=='face':
            span=':'.join(map(str,r['span']));target=one['energy_primitives'][f'{r["amplitude_kind"]}/face/{span}']
            for quantity in ('value','slope'):
                recovered=math.fsum(t['weight_numerator']/t['weight_denominator']*one['energy_primitives'][t['energy_key']][quantity] for t in r['exact_same_span_energy_terms'])
                need(abs(recovered-target[quantity])<=protocol['slope_abs']+protocol['slope_rel']*abs(recovered),'Disjoint-face energy and derivative support identity; never average native abs errors')
                energy_identities.append(dict(span=span,quantity=quantity,error=abs(recovered-target[quantity])))
    for alias_key,row_kind in [('peak_active_aliases_at_E346','maximum_adjacent_angle'),('range_active_aliases_at_E346','native_abs_extreme')]:
        for old in aliases[alias_key]:
            branch=by[old['metric']]['branch']
            need(branch['type']==row_kind and branch['active_cells']==old['active_cells'],'All frozen current peak/extreme active aliases preserved; no future witness selection')
    need(len(rows)==173 and len(canonical)==42 and len(peaks)==2773 and len(face)==3060 and len(floors)==1440 and len(exist)==7,'Complete native and expanded atomic/OR coverage')
    return dict(status='PASS_SINGLE_SAVED_DIRECTION_COMPLETE_NATIVE_AND_ATOMIC_CPU_EXPRESSIONS',native_rows=rows,coverage=coverage,
        canonical42=canonical,peak_transitions=peaks,raw_face_coordinates=face,raw_face_inequality_count=6120,
        original1440_floors=floors,existential_obligations=exist,MSE_support_identities=identities,
        amplitude_energy_primitives=one['energy_primitives'],face_energy_identities=energy_identities,
        one_projected_column_is_not_145_new_full_parameter_covectors=True,remaining19_columns_unknown=True,
        positive_slope_is_not_a_finite_gate_failure=True,no_step_radius_or_coefficient_selected=True,quality='LOCAL_REGRESSION_STOP')
