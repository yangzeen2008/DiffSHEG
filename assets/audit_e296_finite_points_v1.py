"""CPU joint proposal files/finite real outputs/physical complete profile review."""
from pathlib import Path
import importlib.abc,importlib.machinery,importlib.util,json,math,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e296_finite_points_v1 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live


def main():
    started=time.monotonic();protocol=p.load('protocol_v1.json');outcome=p.load('actual_outcome_v1.json');r=p.load('worker_result_v1.json')
    p.require(outcome['status']=='COMPLETE_REAL_FINITE_POINT_INFERENCE_NO_COMMIT' and not outcome['errors'],'Actual inference completed')
    cleanup=outcome['owned_cleanup'];p.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and not cleanup['failure_facts'],'Physical native resources closed')
    exit_fact=not_live(r)
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify({k:row[k] for k in ('binding','identity')})
    p.require(r['state_hash_before']==r['state_hash_after']==protocol['derived_encoder_hash'] and
        r['execution_hash_before']==r['execution_hash_after'] and r['optimizer_updates']==0 and
        r['committed_model_updates']==0 and not r['optimizer_step_called'],'Native context restores source, no commit')
    p.require(r['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),2400)
        and [x['point'] for x in r['records']]==protocol['point_order'] and
        all(x['original_source_restored'] for x in r['records']),'All three native800-call points')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU review only')
    mats={x['role']:x['binding']['path'] for x in protocol['materials']}
    with np.load(ROOT/mats['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/r['raw_binding']['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    with np.load(ROOT/mats['raw_B1'],allow_pickle=False) as z:p.require(np.array_equal(raw['baseline_B1'],z['ordinary_B1']),'All baseline actual B1 output values exact')
    bound={x['binding']['path']:x for x in protocol['sources']};leaves={}
    for package in ('utils','datasets'):
        p.require(package not in sys.modules,'Fresh physical leaves')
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
            p.require(name in leaves and target is None,'Actual bound conversion leaf');item=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/item),loader=Loader(),submodule_search_locations=[] if item.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import compute_rollout_objectives
    from assets.experimental_rollout_pair_quality_v1 import compare_case,profile
    target=torch.from_numpy(bank['gt_normalized'][0,0:60][None].astype(np.float64))
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    metrics={}
    for key,value in raw.items():
        p.require(value.dtype==np.float64 and value.shape==(1,60,192) and np.isfinite(value).all(),'Full finite real point output')
        metrics[key]=compute_rollout_objectives(torch.from_numpy(value),target,unit_kind='cold_start',dt=1/15,
                                               amplitude_block_frames=10,**stats)['metrics']
    primary=compare_case(metrics['CFM_proposed_point'],metrics['joint_proposed_point'])
    versus_B1={key:compare_case(metrics['baseline_B1'],metrics[key]) for key in ('CFM_proposed_point','joint_proposed_point')}
    p.require(primary['profile_metric_count']==173 and all(x['profile_metric_count']==173 for x in versus_B1.values()),'Complete original cold physical profile')
    native=json.loads((ROOT/'logs/e296_joint_B1_proposal_20261014/proposal_review_v1.json').read_bytes())
    a_path=next(x['binding']['path'] for x in json.loads((ROOT/'logs/e296_original_cfm_B1_20261014/worker_result_v1.json').read_bytes())['gradient_maps'] if x['label']=='B1_right_fingers_energy')
    f_path=next(x['binding']['path'] for x in json.loads((ROOT/'logs/e296_original_cfm_B1_20261014/worker_result_v1.json').read_bytes())['gradient_maps'] if x['label']=='original_CFM')
    g_path=next(x['binding']['path'] for x in json.loads((ROOT/'logs/e296_original_cfm_B1_20261014/worker_result_v1.json').read_bytes())['gradient_maps'] if x['label']=='B1_centered_auxiliary')
    # File-only complete scalar review of both source proposal directions.
    scalar_reviews={}
    for label,role in (('CFM','CFM_delta'),('joint','joint_delta')):
        terms={key:[] for key in ('activity','CFM_loss','joint_loss','squared_norm')}
        with (ROOT/a_path).open('rb') as af,(ROOT/f_path).open('rb') as ff,(ROOT/g_path).open('rb') as gf,(ROOT/mats[role]).open('rb') as uf:
            for start in range(0,156042224,65536):
                count=min(65536,156042224-start)
                a,f,g,u=[np.fromfile(file,dtype=np.float64,count=count) for file in (af,ff,gf,uf)]
                p.require(all(x.size==count and np.isfinite(x).all() for x in (a,f,g,u)),'Complete actual proposal/gradient stream')
                for key,x,y in [('activity',a,u),('CFM_loss',f,u),('joint_loss',f+.125*g,u),('squared_norm',u,u)]:
                    terms[key].append(float(np.sum(x*y)))
        scalar_reviews[label]={key:math.fsum(value) for key,value in terms.items()}
        for key,value in scalar_reviews[label].items():p.require(math.isclose(value,native['proposal_products'][label][key],rel_tol=1e-8,abs_tol=1e-10),'Full156M proposal scalar file parity')
    physical={}
    for key,m in metrics.items():
        A=m['full_unit_amplitude'];pA=A['prediction']['gesture_pairwise_rms_radians'];tA=A['target']['gesture_pairwise_rms_radians']
        physical[key]=dict(right_fingers_energy=pA['right_fingers']**2,
            right_fingers_amplitude_over_GT=pA['right_fingers']/tA['right_fingers'],
            pose_MSE=m['component_mse']['gesture_pose']['full']['all'],
            own_full_pose_metric_description='Full physical metrics in metrics_native_v1.json; no inferred training result')
    baseline=physical['baseline_B1']['right_fingers_energy']
    energy_checks={key:dict(baseline_energy=baseline,actual_energy=physical[key]['right_fingers_energy'],
        actual_difference=physical[key]['right_fingers_energy']-baseline,
        first_order_prediction=scalar_reviews[label]['activity'],
        nonlinear_residual=(physical[key]['right_fingers_energy']-baseline)-scalar_reviews[label]['activity'])
        for key,label in [('CFM_proposed_point','CFM'),('joint_proposed_point','joint')]}
    save=p.save
    save('metrics_native_v1.json',dict(status='REAL_FINITE_POINTS_FULL_NATIVE_PHYSICAL_METRICS',metrics=metrics,profiles={k:profile(v) for k,v in metrics.items()},physical_descriptions=physical))
    result=dict(status='FINITE_POINT_'+primary['status'],source_binding=p.snapshot('assets/audit_e296_finite_points_v1.py')['binding'],
        raw_binding=r['raw_binding'],original_worker_exit=exit_fact,proposal_scalar_file_review=scalar_reviews,
        primary_joint_vs_CFM=primary,each_point_vs_unmoved_B1=versus_B1,
        right_fingers_actual_vs_linear=energy_checks,physical_descriptions=physical,
        native_quality_profile_rows=3*173,all_outputs_actual_native=True,
        temporary_parameter_points=True,committed_model_updates=0,optimizer_updates=0,
        optimizer_step_called=False,source_parameters_and_objects_restored=True,
        source_B1_buffers_same_for_all_points=True,original_CFM_included=True,
        final_projection_NOT_activated_in_this_case=True,candidate_weights_NOT_saved=True,
        inference_only_counterfactual_NOT_learning_trial=True,
        cumulative_prior_actual_updates=6,quality='NOT_EVALUATED',training_admitted=False,
        independent_reviewer=False,CPU_review_seconds=time.monotonic()-started,
        scope='Seen single cold/full proposal-point inference. Complete fixed source '
              'Adam displacements applied only by native temporary parameter mapping. '
              'No optimizer step/source commit/independent quality claim; finite '
              'nonlinear outputs directly measured, not constructed from a Taylor model.')
    p.require(not torch.cuda.is_initialized(),'CPU-only author review')
    print(json.dumps(dict(status=result['status'],primary_regressions=primary['regression_count'],
        primary_continuity_improvements=primary['continuity_improvements'],energies=energy_checks,
        binding=save('author_review_v1.json',result))))


if __name__=='__main__':main()
