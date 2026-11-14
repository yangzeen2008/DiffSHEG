# -*- coding: utf-8 -*-
"""One bounded CPU objective audit from real archives plus labelled controls."""
from pathlib import Path
import gc,importlib,importlib.abc,importlib.util,json,math,sys,time
import types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import experimental_rollout_reconstruction_executor_e289_v1 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
NS='logs/e291_activity_objective_audit_20261014';OUT=ROOT/NS
SOURCE='assets/probe_e291_activity_objective_v1.py';OBJECTIVE='assets/experimental_relative_activity_objective_e291_v1.py'
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
    return p.snapshot(NS+'/'+name)['binding']
def verify_protocol(protocol):
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))

def main():
    started=time.monotonic();p.namespace('trial');protocol=p.load('protocol_v1.json');verify_protocol(protocol)
    r=p.load('worker_result_v1.json');old=json.loads((ROOT/'logs/e286_local_pair_trial_20261014_r3/worker_result_v1.json').read_bytes());prior=json.loads((ROOT/'logs/e290_reconstruction_trial_review_20261014/author_review_v1.json').read_bytes())
    p.require(r['status']=='COMPLETE_REAL_RECONSTRUCTION_TRIAL' and prior['new_optimizer_updates']==2 and prior['CPU_all990_profile_rows_exact'],'Actual archived outputs reviewed')
    protected=[p.snapshot(x)['binding'] for x in ['article/thesis_draft.md','article/thesis_draft_2026-10-14_rollout_ablation.md','logs/e290_reconstruction_trial_review_20261014/author_review_v1.json','logs/e289_reconstruction_local_trial_20261014/actual_outcome_v1.json']]
    for b in [r['raw_binding'],old['raw_binding']]:p.require(p.snapshot(b['path'])['binding']==b,'Exact real raw archives')
    p.require(not OUT.exists(),'One offline audit namespace');OUT.mkdir()
    plan=dict(status='FROZEN_OFFLINE_ACTIVITY_OBJECTIVE_PLAN',source_bindings=[p.snapshot(x)['binding'] for x in (SOURCE,OBJECTIVE,'utils/rollout_objectives.py','datasets/rotation_converter.py')],protected_bindings=protected,raw_bindings=[r['raw_binding'],old['raw_binding']],formula='((prediction_energy-target_energy)/(prediction_energy+target_energy))^2; bothzero ->0',energy_units='gesture squared SO3 pairwise RMS; face population temporal variance via ordered-pair differences/2',scopes=['block10','full'],groups=['left_arm','right_arm','left_fingers','right_fingers','mouth_jaw','other_face'],actual_stages=['initial','original_only','original_plus_rollout','original_plus_rollout_reconstruction'],units=['cold_start','self_history'],true_units_expected=8,expected_actual_component_rows=288,controls=['GT_vs_GT','static_prediction_vs_dynamic_GT','real_prediction_vs_static_GT'],controls_are_labelled_output_cases_NOT_new_model_output=True,history_NOT_scored=True,criterion='Must be finite, agree with native physical metric energies, zero on matchedGT, AND provide a nonzero output gradient to oppose collapsed prediction and overactive quiet-target prediction.',numeric_tolerances=dict(energy_relative=1e-10,energy_absolute=1e-12,matched_loss=1e-12,gradient_numerical_zero=1e-8),no_lambda_or_epsilon_search=True,no_training_coefficient_selected=True,CPU_cooperative_seconds=120,CPU_cooperative_RSS_bytes=2<<30,no_native_resource_stop_proof_claim=True,model_load=False,GPU=False,optimizer_updates=0,independent_review=False)
    planbinding=save('offline_plan_v1.json',plan)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU only')
    rows={x['binding']['path']:x for x in protocol['sources']};leaves={}
    for package in ('utils','datasets'):
        p.require(package not in sys.modules,'Fresh actual leaves');m=types.ModuleType(package);m.__package__=package;m.__path__=[];m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in rows:
        if path.split('/')[0] in ('utils','datasets') and path.endswith('.py'):
            name=path[:-3].replace('/','.');leaves[name[:-9] if name.endswith('.__init__') else name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];p.verify(rows[path]);m.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            p.require(name in leaves and target is None,'Frozen physical conversion leaves');path=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/path),loader=Loader(),submodule_search_locations=[] if path.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from utils import rollout_objectives as obj
    from utils.rollout_stage0_runtime import resident_memory_bytes
    from assets.experimental_relative_activity_objective_e291_v1 import relative_activity_objective
    material={x['role']:x['binding']['path'] for x in protocol['materials']}
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    def read_outputs(binding):
        with np.load(ROOT/binding['path'],allow_pickle=False) as z:return {k:z[k].copy() for k in z.files if not k.startswith(('sample_','buffer_value_'))}
    raw=read_outputs(r['raw_binding']);archived=read_outputs(old['raw_binding']);stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    peak=0
    def check():
        nonlocal peak
        peak=max(peak,resident_memory_bytes());p.require(time.monotonic()-started<120 and peak<=2<<30,'Cooperative CPU time/RSS limits')
    actual=[];controls=[];gradients={};cases=[x['case'] for x in protocol['plan']['arms'][0]['shared']['steps']]
    def audit(pred,target,mode,label,scope,is_control=False):
        check();x=pred.detach().clone().requires_grad_(True);result=relative_activity_objective(x,target,scope=scope,**stats);g=torch.autograd.grad(result['loss'],x)[0]
        p.require(torch.isfinite(g).all() and g.shape==x.shape and g.dtype==torch.float64,'Complete finite native output gradient')
        gradients[label+'_'+mode+'_'+scope]=g.detach().numpy().copy();records=[]
        for row in result['rows']:
            P,G,F=[float(row[k].detach()) for k in ('prediction_energy','target_energy','loss')]
            denominator=P+G;analytic=(P-G)**2/denominator**2 if denominator else 0.
            # Separate plain Python reduction verifies formula, not geometry.
            p.require(math.isclose(F,analytic,rel_tol=1e-12,abs_tol=1e-12),'Scalar energy discrepancy equation')
            records.append(dict(start=row['start'],stop=row['stop'],kind=row['kind'],group=row['group'],prediction_energy=P,target_energy=G,loss=F,closed_form_dloss_dP=4*G*(P-G)/denominator**3 if denominator else 0.))
        return dict(mode=mode,stage=label,scope=scope,loss=float(result['loss'].detach()),output_gradient_maxabs=float(g.abs().max()),output_gradient_L2=float(g.square().sum().sqrt()),records=records,labelled_control=is_control)
    for case in cases:
        mode=case['mode'];start,stop=case['score_relative_frames'];gt=torch.from_numpy(bank['gt_normalized'][0,start:stop]).unsqueeze(0).double()
        for label in plan['actual_stages']:
            data=raw if label in ('initial','original_plus_rollout_reconstruction') else archived;pred=torch.from_numpy(data[label+'_'+mode+'_commit']);extras={}
            if mode=='self_history':extras=dict(prediction_history=torch.from_numpy(data[label+'_'+mode+'_history']),target_history=torch.from_numpy(bank['gt_normalized'][0,10:30]).unsqueeze(0).double())
            native=obj.compute_rollout_objectives(pred,gt,unit_kind=mode,dt=1/15,amplitude_block_frames=10,**stats,**extras)['metrics']
            for scope in plan['scopes']:
                reviewed=audit(pred,gt,mode,label,scope)
                for row in reviewed['records']:
                    reference=native['full_unit_amplitude'] if scope=='full' else {k:next(v for v in native['amplitude'][k] if v['start']==row['start']) for k in ('prediction','target')}
                    key='gesture_pairwise_rms_radians' if row['kind']=='gesture' else 'face_temporal_std_coefficients'
                    for side,field in [('prediction','prediction_energy'),('target','target_energy')]:p.require(math.isclose(row[field],reference[side][key][row['group']]**2,rel_tol=1e-10,abs_tol=1e-12),'All native physical activity energy identities')
                actual.append(reviewed)
        for label,pred,target in [('GT_vs_GT',gt,gt),('static_prediction_vs_dynamic_GT',gt[:,:1].expand_as(gt).clone(),gt),('real_prediction_vs_static_GT',torch.from_numpy(archived['original_only_'+mode+'_commit']),gt[:,:1].expand_as(gt).clone())]:
            controls.append(audit(pred,target,mode,label,'full',True))
        gc.collect();check()
    p.require(sum(len(x['records']) for x in actual)==288 and len(actual)==16 and len(controls)==6,'All288 actual native component rows plus six labelled control units')
    matched=[x for x in controls if x['stage']=='GT_vs_GT'];static=[x for x in controls if x['stage']=='static_prediction_vs_dynamic_GT'];quiet=[x for x in controls if x['stage']=='real_prediction_vs_static_GT']
    p.require(all(abs(x['loss'])<=1e-12 and x['output_gradient_maxabs']<=1e-8 for x in matched),'Matched true targets are stationary minima')
    static_flat=all(x['loss']>.99 and x['output_gradient_maxabs']<=1e-8 for x in static)
    quiet_flat=all(x['loss']>.99 and x['output_gradient_maxabs']<=1e-8 for x in quiet)
    status='REJECT_RELATIVE_ACTIVITY_OBJECTIVE_BOUNDARY_GRADIENTS' if static_flat or quiet_flat else 'CPU_ONLY_REVIEW_REQUIRED_NOT_TRAINING_ADMITTED'
    with (OUT/'output_cotangents_v1.npz').open('xb') as f:np.savez_compressed(f,**gradients)
    p.require(not torch.cuda.is_initialized() and 'models' not in sys.modules,'No model or CUDA');verify_protocol(protocol)
    for b in protected:p.require(p.snapshot(b['path'])['binding']==b,'Both manuscript versions and actual prior evidence unchanged')
    result=dict(status=status,plan_binding=planbinding,raw_bindings=plan['raw_bindings'],source_bindings=plan['source_bindings'],actual_output_review=actual,labelled_controls=controls,real_output_component_rows=288,controlled_output_component_rows=36,output_VJPs=len(gradients),cotangent_binding=p.snapshot(NS+'/output_cotangents_v1.npz')['binding'],native_energy_parity_all288=True,scalar_formula_closed_form_all_checked=True,static_prediction_positive_loss_but_numerically_zero_gradient=static_flat,quiet_target_positive_loss_but_numerically_zero_gradient=quiet_flat,candidate_rejected=status.startswith('REJECT'),wall_seconds=time.monotonic()-started,observed_RSS_bytes=peak,cooperative_budget_NOT_native_stop_proof=True,prior_actual_updates=6,new_actual_updates=0,model_loaded=False,checkpoint_deserialized=False,GPU=False,old_worker_exit_observation=not_live(r),training_admitted=False,quality='NOT_EVALUATED',independent_review=False,scope='Actual saved output-level target audit plus explicit constant-output/target mathematical controls. No fabricated model results, counterfactual quality repair, full-model gradient or new training. Rejection applies to this formula as a standalone activity guard, not all amplitude regularization or combined CFM effects.')
    print(json.dumps(dict(status=status,binding=save('objective_review_v1.json',result),static_flat=static_flat,quiet_flat=quiet_flat,controls=[{k:x[k] for k in ('mode','stage','loss','output_gradient_maxabs')} for x in controls]),ensure_ascii=False))

if __name__=='__main__':main()
