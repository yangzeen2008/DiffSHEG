"""Frozen finite-amplitude suffix response; returns scalar data only."""
import hashlib,math

def run_readout(plan,torch,np,dct,Rotation,model,opt,bank,stats,normalize,sampler,rng_hash,check,counts,trajectory_event):
    def require(v,m):
        if not v:raise RuntimeError(m)
    def norm(x):return float(np.linalg.norm(x))
    arms=plan['design']['coordinate_ids'];groups=plan['coordinate_groups'];modes=plan['design']['DCT_II_modes']
    epsilons=plan['design']['normalized_Frobenius_amplitudes'];times=torch.linspace(1.,0.,51,device=opt.device)
    require(times.dtype==torch.float32 and times[25].item()==.5,'Original FP32 full grid')
    directions={}
    for k in modes:
        d=np.zeros((34,192),dtype=np.float64)
        d[:,arms]=np.sqrt(2/34)*np.cos(np.pi*(np.arange(34)+.5)*k/34)[:,None]/math.sqrt(24)
        require(abs(norm(d)-1)<1e-12,'Original fixed unit direction')
        directions[k]=d
    require(abs(float((directions[modes[0]]*directions[modes[1]]).sum()))<1e-12,'Orthogonal fixed modes')
    all_rows=[];states=[];case_decisions=[];root_before=counts();global_rng=rng_hash()
    aa_mean=stats['aa_mean'].astype(np.float64).reshape(1,47,3)
    aa_std=np.maximum(stats['aa_std'].astype(np.float64),.01).reshape(1,47,3)
    face_std=stats['face_std'].astype(np.float64).reshape(1,51)
    for ci,case in enumerate(plan['cases']):
        check();generator=torch.Generator(device='cpu').manual_seed(case['noise_seed'])
        noise=torch.randn(1,34,192,generator=generator)
        noise_sha=hashlib.sha256(noise.numpy().tobytes()).hexdigest()
        require(noise_sha==plan['noise_identity'][case['clip']],'Exact frozen original noise')
        initial=noise.to(opt.device)
        condition=normalize(initial,dict(gt=torch.zeros_like(initial),outpainting_mask=torch.zeros_like(initial,dtype=torch.bool)))
        features=dict(audio_emb=torch.from_numpy(bank['aud_feat'][ci:ci+1]).to(opt.device),
            person_id=torch.nn.functional.one_hot(torch.from_numpy(bank['id'][ci:ci+1]).to(opt.device).long().reshape(-1),num_classes=30).float(),
            length=torch.full((1,),34,dtype=torch.long,device=opt.device),pe_type=opt.PE,
            add_cond={'pretrain_aud_feat':torch.from_numpy(bank['pretrain_aud_feat'][ci:ci+1]).to(opt.device)},y=condition)
        capture={}
        def observer(step,t_next,img):
            if step==25:
                require(t_next==.5 and not capture,'Unique actual step25 state')
                capture['state']=img.detach().clone()
        before=counts()
        trajectory_event('baseline',False)
        with torch.no_grad():baseline=sampler.sample(model,(1,34,192),features,progress=False,device=opt.device,initial_state=initial,times_override=times,observer=observer)
        trajectory_event('baseline',True)
        require(tuple(b-a for a,b in zip(before,counts()))==(200,200),'Complete baseline200 actual roots')
        require('state' in capture and torch.isfinite(baseline).all().item(),'Actual finite baseline and midpoint')
        midpoint=capture['state'];baseline_np=baseline.detach().cpu().numpy().astype(np.float64)[0]
        baseline_rot=Rotation.from_rotvec((aa_mean+aa_std*baseline_np[:,:141].reshape(34,47,3)).reshape(-1,3))
        responses={};mode_rows={};physical=[]
        for k in modes:
            direction=torch.from_numpy(directions[k]).to(device=opt.device,dtype=torch.float32).unsqueeze(0)
            for eps in epsilons:
                signed={};injections={}
                for sign in plan['design']['signs']:
                    check();start=midpoint+float(sign*eps)*direction
                    injections[str(sign)]=dict(actual_input_delta_norm=float((start-midpoint).double().norm().item()),
                        nominal_delta_norm=eps,nominal_direction_norm=float(direction.double().norm().item()))
                    before=counts()
                    trajectory_event('suffix',False)
                    with torch.no_grad():value=sampler.sample(model,(1,34,192),features,progress=False,device=opt.device,initial_state=start,times_override=times[25:],observer=None)
                    trajectory_event('suffix',True)
                    require(tuple(b-a for a,b in zip(before,counts()))==(100,100),'Complete suffix100 actual roots')
                    require(torch.isfinite(value).all().item(),'Finite signed suffix')
                    signed[sign]=value.detach().cpu().numpy().astype(np.float64)[0]
                    result_rot=Rotation.from_rotvec((aa_mean+aa_std*signed[sign][:,:141].reshape(34,47,3)).reshape(-1,3))
                    delta_angles=np.degrees((baseline_rot.inv()*result_rot).magnitude()).reshape(34,47)
                    delta_face=(signed[sign][:,141:]-baseline_np[:,141:])*face_std
                    for stop in (34,30):
                        for group,coords in groups.items():
                            joint_ids=sorted({j//3 for j in coords if j<141});face_ids=[j-141 for j in coords if j>=141]
                            p=dict(source=case['clip'],mode=k,epsilon=eps,sign=sign,group=group,support=[0,stop])
                            if joint_ids:
                                values=delta_angles[:stop,joint_ids].reshape(-1)
                                p['rotation_delta_degrees']=dict(RMS=float(np.sqrt(np.mean(values**2))),mean=float(np.mean(values)),p95=float(np.quantile(values,.95)),maximum=float(np.max(values)))
                            if face_ids:p['expression_coefficient_delta_RMS']=float(np.sqrt(np.mean(delta_face[:stop,face_ids]**2)))
                            physical.append(p)
                    del value,start,result_rot,delta_angles,delta_face
                response=(signed[1]-signed[-1])/(2*eps)
                even=(signed[1]+signed[-1]-2*baseline_np)/(2*eps)
                responses[(k,eps)]=response
                r=dict(source=case['clip'],cache_index=case['cache_index'],mode=k,epsilon=eps,nominal_input_norm=eps,
                    actual_injections=injections,groups=[])
                for stop in (34,30):
                    for group,coords in groups.items():
                        v=response[:stop,coords];d=directions[k][:stop,coords]
                        powers=(dct(v,type=2,norm='ortho',axis=0)**2).mean(axis=1)
                        require(abs(float(powers.sum())/stop-float((v*v).mean()))<=1e-10*max(1,float((v*v).mean())),'Response Parseval')
                        r['groups'].append(dict(group=group,support=[0,stop],response_norm=norm(v),input_direction_norm=norm(d),
                            response_over_input_direction_norm=norm(v)/norm(d) if norm(d)>1e-12 else None,
                            even_response_norm=norm(even[:stop,coords]),DCT_power=powers.tolist(),
                            signed_cross_projections={str(q):float((response[:stop]*directions[q][:stop]).sum()) for q in modes} if group=='all_motion' else None))
                all_rows.append(r);mode_rows[(k,eps)]=r
                del signed,response,even
        valid=[]
        for k in modes:
            a=responses[(k,epsilons[0])][:,arms];b=responses[(k,epsilons[1])][:,arms]
            denominator=max(norm(a),norm(b),1e-8);discrepancy=norm(a-b)/denominator
            valid.append(dict(mode=k,relative_response_discrepancy=discrepancy,response_norms={str(epsilons[0]):norm(a),str(epsilons[1]):norm(b)},valid=bool(discrepancy<=.10 and min(norm(a),norm(b))>1e-8)))
        ratios=[]
        for eps in epsilons:
            low=norm(responses[(modes[0],eps)][:,arms]);high=norm(responses[(modes[1],eps)][:,arms])
            ratios.append(dict(epsilon=eps,low_arm_response_norm=low,high_arm_response_norm=high,ratio=high/low if low>1e-8 else None,at_least_two=bool(low>1e-8 and high/low>=2)))
        case_decisions.append(dict(source=case['clip'],linearity=valid,relative_retention=ratios,strong_signal_supported=bool(all(v['valid'] for v in valid) and all(v['at_least_two'] for v in ratios))))
        states.append(dict(source=case['clip'],noise_sha256=noise_sha,baseline_roots=200,suffix_forks=8,suffix_roots=800,
            split_time=times[25].item(),same_midpoint=True,full_time_grid_sha256=hashlib.sha256(times.detach().cpu().numpy().tobytes()).hexdigest(),physical_deltas=physical))
        require(rng_hash()==global_rng,'No global RNG consumption by diagnostic trajectories')
        del initial,condition,features,capture,midpoint,baseline,baseline_np,baseline_rot,direction,responses,mode_rows,physical
        check()
    require(tuple(b-a for a,b in zip(root_before,counts()))==(2000,2000),'Exactly2000 new original roots')
    return dict(rows=all_rows,states=states,case_decisions=case_decisions,strong_relative_retention_supported=bool(all(v['strong_signal_supported'] for v in case_decisions)),
                interpretation='FINITE_CAUSAL_SUFFIX_RESPONSE_NOT_JOINT_QUALITY',no_GT_motion_condition=True,root_forwards=2000)
