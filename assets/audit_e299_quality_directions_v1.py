"""CPU numerical derivative convergence and local three-direction quality cone.

All finite outputs are native frozen probes. LP is a homogeneous direction
feasibility diagnostic, not a candidate step or accepted training recipe.
"""
from pathlib import Path
import importlib.abc,importlib.machinery,importlib.util,json,math,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e299_quality_directions_v1 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
def prepare_CPU_analysis():
    # Freeze the numerical solver choices before the native probe result exists.
    p.require(not (p.OUT/'actual_outcome_v1.json').exists(),'Cone analysis prepared before actual outputs')
    protocol=p.load('protocol_v1.json');p.check(protocol)
    source=p.snapshot('assets/audit_e299_quality_directions_v1.py')['binding']
    value=dict(status='FROZEN_CPU_NUMERICAL_CONE_ANALYSIS',source_binding=source,
        direction_dimension=3,quality_rows=173,central_epsilons=[1e-4,5e-5],
        positive_row_conditioning_preserves_sign=True,
        inequality='D_conditioned*z<=0; normalized_CFM*z+tau<=0; normalized_joint*z+tau<=0',
        objective='maximize tau on diagnostic box z in [-1,1]^3, tau in [0,1]; homogeneous ray feasibility only',
        methods=['highs-ds','highs-ipm'],primal_solver_tolerance=1e-9,dual_solver_tolerance=1e-9,
        ipm_optimality_tolerance=1e-10,margin_agreement=1e-8,diagnostic_margin_resolution=1e-8,
        quality_or_training_tolerance_NOT_changed=True,candidate_step_NOT_created=True,
        local_activity_curvature_descriptive_NOT_segment_upper_bound=True,training_admitted=False)
    print(json.dumps(dict(status=value['status'],binding=p.save('cone_plan_v1.json',value))))
def main():
    cone_plan=p.load('cone_plan_v1.json')
    p.require(p.snapshot('assets/audit_e299_quality_directions_v1.py')['binding']==cone_plan['source_binding'],
        'Frozen prospective numerical cone analysis implementation')
    started=time.monotonic();protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json');r=p.load('worker_result_v1.json')
    p.require(o['status']=='COMPLETE_THREE_DIRECTION_NUMERICAL_PROBE_NO_COMMIT' and not o['errors'],'All prospective numerical probes complete')
    cleanup=o['owned_cleanup'];p.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and not cleanup['failure_facts']
        and o['result']['parent_popen_close']['physical_handle_closed'],'Actual native process resources closed')
    exit_fact=not_live(r)
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify({k:row[k] for k in ('binding','identity')})
    p.require(r['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),10400)
        and len(r['records'])==13 and [v['point'] for v in r['records']]==protocol['point_order']
        and all(v['original_source_restored'] for v in r['records']) and not r['optimizer_updates']
        and r['state_hash_before']==r['state_hash_after'] and r['execution_hash_before']==r['execution_hash_after'],
        'Every real numerical point, state and exact finite calls')
    basis=json.loads((ROOT/'logs/e299_quality_direction_basis_20261014/basis_review_v1.json').read_bytes())
    plan=json.loads((ROOT/'logs/e299_quality_direction_basis_20261014/offline_plan_v1.json').read_bytes())
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU numerical and cone review')
    mats={x['role']:x['binding']['path'] for x in protocol['materials']}
    with np.load(ROOT/mats['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/r['raw_binding']['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    p.require(list(sorted(raw))==list(sorted(protocol['point_order'])),'All expected real output arrays')
    with np.load(ROOT/mats['raw_B1'],allow_pickle=False) as z:p.require(np.array_equal(raw['baseline_B1'],z['ordinary_B1']),'Full actual B1 baseline equality')
    bound={x['binding']['path']:x for x in protocol['sources']};leaves={}
    for package in ('utils','datasets'):
        p.require(package not in sys.modules,'Fresh physical conversion leaves')
        m=types.ModuleType(package);m.__package__=package;m.__path__=[]
        m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in bound:
        if path.split('/')[0] in ('utils','datasets') and path.endswith('.py'):
            name=path[:-3].replace('/','.');leaves[name[:-9] if name.endswith('.__init__') else name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];p.verify(bound[path]);m.__file__=str(ROOT/path)
            exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            p.require(name in leaves and target is None,'Bound native conversion source');item=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/item),loader=Loader(),submodule_search_locations=[] if item.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import compute_rollout_objectives,_groups,CANONICAL_SPINE_NECK_141_JOINTS
    from assets.experimental_rollout_pair_quality_v1 import profile
    target=torch.from_numpy(bank['gt_normalized'][0,:60][None].astype(np.float64))
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    metrics={};profiles={};energies={}
    for point,v in raw.items():
        p.require(v.shape==(1,60,192) and v.dtype==np.float64 and np.isfinite(v).all(),'Full finite real numerical trajectory')
        m=compute_rollout_objectives(torch.from_numpy(v),target,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats)['metrics']
        metrics[point]=m;profiles[point]=profile(m)
        energies[point]=m['full_unit_amplitude']['prediction']['gesture_pairwise_rms_radians']['right_fingers']**2
    reference=json.loads((ROOT/'logs/e296_finite_points_20261014/metrics_native_v1.json').read_bytes())['metrics']['baseline_B1']
    p.require(metrics['baseline_B1']==reference,'Full archived173 baseline metric parity')
    from scipy.spatial.transform import Rotation
    ids=_groups(CANONICAL_SPINE_NECK_141_JOINTS)[0]['right_fingers'];independent_energies=[]
    for point,v in raw.items():
        rr=Rotation.from_rotvec((v[...,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(-1,3)).as_matrix().reshape(1,60,47,3,3)[:,:,ids]
        pair=rr[:,:,None].swapaxes(-1,-2)@rr[:,None,:]
        w=Rotation.from_matrix(pair.reshape(-1,3,3)).as_rotvec()
        energy=float(np.square(w).sum(-1).mean())
        p.require(math.isclose(energy,energies[point],abs_tol=1e-12,rel_tol=1e-9),'Independent full native-point SO3 energy')
        independent_energies.append(dict(point=point,scipy_energy=energy,native_energy=energies[point],error=abs(energy-energies[point])))
    names=plan['direction_order'];keys=sorted(profiles['baseline_B1']);p.require(len(keys)==173,'All original physical quality metrics')
    derivatives={};energy_rows=[];convergence=[];second_differences=[]
    for tag,h in [('h',1e-4),('half_h',5e-5)]:
        D=np.empty((173,3),dtype=np.float64)
        for j,name in enumerate(names):
            plus=profiles[f'{name}_{tag}_plus'];minus=profiles[f'{name}_{tag}_minus']
            for i,key in enumerate(keys):D[i,j]=(plus[key]-minus[key])/(2*h)
            e=(energies[f'{name}_{tag}_plus']-energies[f'{name}_{tag}_minus'])/(2*h)
            expected=basis['exact_full_parameter_directional_losses']['B1_activity'][j]
            tol=plan['energy_derivative_abs_agreement']+plan['energy_derivative_rel_agreement']*abs(expected)
            energy_rows.append(dict(direction=name,resolution=tag,numerical=e,actual_parameter_dot=expected,error=abs(e-expected),tolerance=tol,pass_check=abs(e-expected)<=tol))
            second_differences.append(dict(direction=name,resolution=tag,
                local_second_difference=(energies[f'{name}_{tag}_plus']-2*energies['baseline_B1']+energies[f'{name}_{tag}_minus'])/(h*h),
                descriptive_only_NOT_verified_segment_Hessian_bound=True))
        p.require(np.isfinite(D).all(),'All central derivatives finite');derivatives[tag]=D
    for i,key in enumerate(keys):
        for j,name in enumerate(names):
            a=derivatives['h'][i,j];b=derivatives['half_h'][i,j]
            tol=plan['derivative_abs_agreement']+plan['derivative_rel_agreement']*max(abs(a),abs(b))
            convergence.append(dict(metric=key,direction=name,coarse=a,fine=b,error=abs(a-b),tolerance=tol,pass_check=abs(a-b)<=tol))
    stable=all(row['pass_check'] for row in convergence) and all(row['pass_check'] for row in energy_rows)
    # Positive row conditioning preserves each homogeneous inequality; this is
    # not a loss sum, quality tolerance, or training coefficient choice.
    from scipy.optimize import linprog
    exact=basis['exact_full_parameter_directional_losses']
    f=np.asarray(exact['CFM']);hjoint=np.asarray(exact['joint']);f=f/np.linalg.norm(f);hjoint=hjoint/np.linalg.norm(hjoint)
    solutions={}
    for tag,D in derivatives.items():
        rownorm=np.linalg.norm(D,axis=1);denom=np.where(rownorm>0,rownorm,1.)
        conditioned=D/denom[:,None]
        A=np.vstack([np.column_stack([conditioned,np.zeros(173)]),np.r_[f,1.],np.r_[hjoint,1.]])
        b=np.zeros(175);cost=np.array([0.,0.,0.,-1.]);bounds=[(-1.,1.)]*3+[(0.,1.)]
        entries={}
        for method in ('highs-ds','highs-ipm'):
            result=linprog(cost,A_ub=A,b_ub=b,bounds=bounds,method=method,
                options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'ipm_optimality_tolerance':1e-10})
            p.require(result.success and result.status==0,'Local finite-matrix LP solved')
            z=result.x[:3];margin=result.x[3];multipliers=-np.asarray(result.ineqlin.marginals)
            inequality=A@result.x-b
            entries[method]=dict(z=z.tolist(),common_loss_margin=margin,objective=result.fun,
                maximum_primal_residual=float(inequality.max()),all_conditioned_quality_changes=(conditioned@z).tolist(),
                full_original_CFM_change=float(np.asarray(exact['CFM'])@z),full_joint_change=float(np.asarray(exact['joint'])@z),
                inequality_multipliers=multipliers.tolist(),solver_status=result.status,solver_message=result.message)
        primary=entries['highs-ds'];secondary=entries['highs-ipm']
        p.require(abs(primary['common_loss_margin']-secondary['common_loss_margin'])<=1e-8,'Two LP algorithms agree on margin')
        lam=np.asarray(primary['inequality_multipliers']);lossweight=float(lam[-2:].sum())
        residual=lam[:173]@conditioned+lam[-2]*f+lam[-1]*hjoint
        # If lambda>=0 and this vector is zero, all feasible quality rays have
        # nonnegative weighted loss directions. Numerical residual bounds tau
        # on the diagnostic box, but never certifies unknown exact derivatives.
        certificate=dict(loss_weight=lossweight,nonnegative_multipliers=bool((lam>=-1e-12).all()),
            coefficient_stationarity_residual=residual.tolist(),residual_L1=float(np.abs(residual).sum()),
            margin_upper_from_residual=float(np.abs(residual).sum()/lossweight) if lossweight>0 else None,
            scope='Finite central-difference matrix only; two h convergence is not an exact Jacobian/curvature certificate')
        active=[dict(metric=keys[i],multiplier=float(lam[i]),derivatives=D[i].tolist(),conditioned_derivatives=conditioned[i].tolist())
            for i in range(173) if lam[i]>1e-10]
        active.sort(key=lambda row:row['multiplier'],reverse=True)
        solutions[tag]=dict(algorithms=entries,dual_certificate=certificate,active_quality_rows=active,
            zero_matrix_rows=int((rownorm==0).sum()),matrix_row_norms=rownorm.tolist(),conditioned_matrix=conditioned.tolist())
    maximum=max(s['algorithms']['highs-ds']['common_loss_margin'] for s in solutions.values())
    if not stable:status='NUMERICAL_QUALITY_DIRECTIONS_UNRESOLVED'
    elif maximum<=1e-8:status='NO_RESOLVED_COMMON_LOSS_DESCENT_IN_THREE_DIRECTION_QUALITY_CONE'
    else:status='LOCAL_THREE_DIRECTION_FEASIBILITY_REQUIRES_FINITE_POINT_REVIEW'
    p.save('metrics_native_v1.json',dict(metrics=metrics,profiles=profiles,right_finger_energies=energies))
    old=json.loads((ROOT/'logs/e296_finite_points_20261014/author_review_v1.json').read_bytes())
    prior_adam=json.loads((ROOT/'logs/e296_joint_B1_proposal_20261014/proposal_review_v1.json').read_bytes())
    strip=json.loads((ROOT/'logs/e298_single_strip_finite_20261014/author_review_v1.json').read_bytes())
    remainders=[]
    for point,label in [('CFM_proposed_point','CFM'),('joint_proposed_point','joint')]:
        row=old['right_fingers_actual_vs_linear'][point];norm2=prior_adam['proposal_products'][label]['squared_norm']
        remainders.append(dict(point=point,remainder=row['nonlinear_residual'],squared_parameter_displacement=norm2,
            observed_secant_coefficient=2*row['nonlinear_residual']/norm2,NOT_upper_bound=True))
    row=strip['finite_right_finger_constraint'];norm2=strip['saved_proposal_file_products']['squared_norm']
    remainders.append(dict(point='single_strip_proposed_point',remainder=row['nonlinear_residual'],
        squared_parameter_displacement=norm2,observed_secant_coefficient=2*row['nonlinear_residual']/norm2,NOT_upper_bound=True))
    result=dict(status=status,source_binding=p.snapshot('assets/audit_e299_quality_directions_v1.py')['binding'],
        raw_binding=r['raw_binding'],original_worker_exit=exit_fact,
        native_profile_values=13*173,quality_derivative_coordinates=2*173*3,
        central_difference_matrices={k:v.tolist() for k,v in derivatives.items()},metric_order=keys,direction_order=names,
        convergence_rows=convergence,failed_convergence_count=sum(not row['pass_check'] for row in convergence),
        exact_activity_parameter_gradient_checks=energy_rows,all_numerical_derivatives_stable=stable,
        independent_native_point_energies=independent_energies,local_activity_second_differences=second_differences,
        prior_observed_remainder_coefficients=remainders,verified_segment_Hessian_bound_available=False,
        cone_solutions=solutions,diagnostic_numerical_margin_resolution=1e-8,
        candidate_step_or_weights_created=False,numerical_steps_NOT_candidate_scale_search=True,
        numerical_derivative_NOT_autograd_JVP=True,parameter_subspace_dimension=3,
        statements_NOT_global_infeasibility=True,statements_NOT_exact_nonlinear_or_curvature_guarantee=True,
        actual_model_calls=10400,parameter_VJPs=0,optimizer_updates=0,committed_model_updates=0,
        cumulative_prior_actual_updates=6,training_admitted=False,quality='NOT_EVALUATED',independent_researcher=False,
        CPU_review_seconds=time.monotonic()-started)
    p.require(not torch.cuda.is_initialized(),'CPU review only')
    print(json.dumps(dict(status=status,failed_derivatives=result['failed_convergence_count'],
        energy_checks=energy_rows,cone_summary={tag:dict(margin=s['algorithms']['highs-ds']['common_loss_margin'],
            certificate=s['dual_certificate'],active=s['active_quality_rows']) for tag,s in solutions.items()},
        binding=p.save('author_review_v1.json',result))))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare_CPU_analysis()
    else:main()
