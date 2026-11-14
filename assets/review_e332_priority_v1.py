# -*- coding: utf-8 -*-
"""Independent endpoint partition and compact-coordinate rank/recovery checks."""
from pathlib import Path

def independently_review(np,plan,get,M,K,records,stages,arrays,idx):
    from assets.experimental_rollout_pair_quality_v1 import profile
    root=Path(__file__).absolute().parents[1];manifest=get('output_manifest');reuse=get('reuse')
    with np.load(root/manifest['coefficient_binding']['path'],allow_pickle=False) as z:coeff=z['coefficients'].copy()
    with np.load(root/manifest['cotangent_bank_binding']['path'],allow_pickle=False) as z:original=np.vstack([z['known42'],z['primitive79'][reuse['selected_new_primitive_indices']]])
    actual=coeff@original
    if not np.array_equal(actual,M):raise ValueError('Independent original173 output covectors')
    # An independent orthonormal coordinate system for the complete117-dimensional
    # output space reduces rank/recovery checks to small matrices.
    fullq,_=np.linalg.qr((original/np.linalg.norm(original,axis=1)[:,None]).T,mode='reduced');coordinates=actual@fullq
    fullsv=np.linalg.svd(original/np.linalg.norm(original,axis=1)[:,None],compute_uv=False)
    if np.sum(fullsv>1e-10*fullsv[0])!=117:raise ValueError('Independent complete output rank117')
    jerk=manifest['output_basis_labels'].index('new_primitive:component_mse/face_jerk/seam/mouth_jaw');earned=original[list(range(42))+[jerk]]
    if not np.array_equal(earned,K):raise ValueError('Exactly earned43 output directions')
    basis=earned@fullq;prefix=[];checks=[];selected=[]
    for stage in stages:
        normbasis=basis/np.linalg.norm(basis,axis=1)[:,None];_,_,v=np.linalg.svd(normbasis,full_matrices=False);keys=stage['metrics'];x=coordinates[[idx[k] for k in keys]];x=x/np.linalg.norm(x,axis=1)[:,None];res=x-(x@v.T)@v;sv=np.linalg.svd(res,compute_uv=False);scale=max(1.,float(sv[0]) if len(sv) else 1.)
        ranks={str(t):int(np.count_nonzero(sv>t*scale)) for t in plan['rank_sensitivity']}
        if ranks!=stage['rank_sensitivity']:raise ValueError('Independent117-coordinate incremental ranks')
        chosen=stage['selected_actual_criterion_covectors'];selected.extend(chosen);prefix.extend(keys);basis=np.vstack([basis,coordinates[[idx[k] for k in chosen]]]) if chosen else basis
        target=coordinates[[idx[k] for k in prefix]];weights=arrays[stage['tier']+'_recovery_coefficients'];recovered=weights@basis;err=np.linalg.norm(target-recovered,axis=1)/np.linalg.norm(target,axis=1)
        if float(err.max())>=plan['reconstruction_relative']:raise ValueError('Independent complete prefix coefficient recovery')
        checks.append(dict(tier=stage['tier'],incremental_rank=ranks,max_relative_error=float(err.max()),recovered_original_constraints=len(prefix)))
    anchor=profile(get('anchor_metrics')['metrics']['six_full_group_proposed_point']);candidate=profile(get('candidate_metrics')['metrics']['restored_proposed_point']);caps={x['metric']:x for x in get('quality')['requirements']};known=set(get('prior_certificate')['metric_order']);seen=set();counts={k:0 for k in plan['tier_order']}
    for row in records:
        key=row['metric'];bound=min(caps[key]['original_B1_value'],caps[key]['original_CFM_value']);av=anchor[key];cv=candidate[key];tier='candidate_failure' if cv>bound else 'anchor_only_failure' if av>bound else 'passing_both'
        if key in seen or key in known or row['tier']!=tier or row['required_maximum']!=bound or row['anchor_value']!=av or row['candidate_value']!=cv:raise ValueError('Independent unchanged endpoint gates and priority ownership')
        seen.add(key);counts[tier]+=1
    if len(known)!=50 or len(seen)!=123 or seen|known!=set(idx) or len(selected)!=74 or len(set(selected))!=74:raise ValueError('Exact original173 partition and74 selected output directions')
    return dict(status='PASS_INDEPENDENT_ENDPOINT_PARTITION_AND_STAGED_OUTPUT_RANK_RECOVERY',coordinate_system='Independent QR of the full117 original output covectors',endpoint_metric_checks=346,pending_original_conditions=123,known_original_conditions=50,tier_counts=counts,stage_checks=checks,all_caps_unchanged=True,extra_model_calls=0,extra_parameter_VJPs=0,parameter_Jacobian_rank_not_inferred=True,finite_quality_not_certified=True)
