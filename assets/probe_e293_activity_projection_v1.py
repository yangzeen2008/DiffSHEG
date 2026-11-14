"""Bounded CPU real-archive cotangent projection audit; no model or optimizer."""
from pathlib import Path
import importlib.abc
import importlib.machinery
import importlib.util
import json
import math
import sys
import time
import types

ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import experimental_rollout_reconstruction_executor_e289_v1 as p
NS='logs/e293_activity_projection_audit_20261014'
OUT=ROOT/NS
PRIOR='logs/e292_centered_motion_audit_20261014'


def load(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
    return p.snapshot(NS+'/'+name)['binding']


def main():
    started=time.monotonic()
    prior_plan=load(PRIOR+'/offline_plan_v1.json')
    prior=load(PRIOR+'/objective_review_v1.json')
    p.namespace('trial');protocol=p.load('protocol_v1.json')
    source_paths=['assets/experimental_activity_cotangent_projection_e293_v1.py',
                  'assets/probe_e293_activity_projection_v1.py']
    sources=[p.snapshot(path)['binding'] for path in source_paths]+prior_plan['source_bindings']
    protected=prior_plan['protected_bindings']
    materials=prior_plan['raw_bindings']+[prior_plan['bank_binding'],prior['cotangent_binding'],
        p.snapshot(PRIOR+'/offline_plan_v1.json')['binding'],
        p.snapshot(PRIOR+'/objective_review_v1.json')['binding'],
        p.snapshot(PRIOR+'/face_direction_review_v1.json')['binding']]
    for binding in sources+protected+materials:
        p.require(p.snapshot(binding['path'])['binding']==binding,'Current bound source/evidence')
    p.require(not OUT.exists(),'New finite audit namespace');OUT.mkdir()
    plan=dict(status='FROZEN_NATIVE_PHYSICAL_ACTIVITY_COTANGENT_PROJECTION',
        source_bindings=sources,protected_bindings=protected,material_bindings=materials,
        constraints='P<G: q.dot(g_projected)<=0; q=output derivative of P',
        physical_energy='gesture mean squared ordered SO3 pair distances; face '
                        'original coefficient pair variance (half squared pair differences)',
        operation='If P<G and q.dot(g)>0 and q.dot(q)>0, subtract '
                  '(q.dot(g)/q.dot(q))*q. Disjoint blocks/groups, no fitted coefficient.',
        zero_energy='q=0 is left unchanged; original paired direction may start '
                    'activity at second order, not a first-order guarantee',
        scopes=['block10','full'],actual_rows=288,control_rows=60,
        complete_units=26,groups=prior_plan['groups'],
        source_cotangent='Exactly bound E292 output gradients, not original CFM gradient',
        tests=['SciPy native-energy parity','independent NumPy full projection',
               'analytic face energy gradients','SciPy directional derivative of gesture energy',
               'feasibility/complementarity/descent identity','quiet suppression retained',
               'static predicted motion retains paired target direction',
               'analytical Jacobian counterexample to parameter-space guarantee'],
        scalar_abs=1e-12,scalar_rel=1e-10,array_abs=1e-12,
        pairing_tolerance_abs=1e-12,pairing_tolerance_relative=1e-10,
        gesture_FD_step=1e-4,gesture_FD_abs=1e-9,gesture_FD_rel=2e-6,
        CPU_cooperative_seconds=120,CPU_cooperative_RSS_bytes=2<<30,
        GPU=False,model=False,optimizer_updates=0,training_admitted=False,
        no_loss_gradient_integrability_claim=True,no_parameter_or_Adam_guarantee=True,
        no_holdout_outputs=True,no_training_coefficient_selection=True)
    plan_binding=save('offline_plan_v1.json',plan)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'No CUDA')
    bound={row['binding']['path']:row for row in protocol['sources']}
    leaves={}
    for package in ('utils','datasets'):
        p.require(package not in sys.modules,'Fresh physical leaves')
        m=types.ModuleType(package);m.__package__=package;m.__path__=[]
        m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True)
        sys.modules[package]=m
    for path in bound:
        if path.split('/')[0] in ('utils','datasets') and path.endswith('.py'):
            name=path[:-3].replace('/','.')
            leaves[name[:-9] if name.endswith('.__init__') else name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];p.verify(bound[path]);m.__file__=str(ROOT/path)
            exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            p.require(name in leaves and target is None,'Frozen physical leaf')
            item=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/item),loader=Loader(),
                submodule_search_locations=[] if item.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from utils.rollout_stage0_runtime import resident_memory_bytes
    from assets.experimental_activity_cotangent_projection_e293_v1 import project_activity_cotangent
    with np.load(ROOT/prior_plan['bank_binding']['path'],allow_pickle=False) as z:
        bank={k:z[k].copy() for k in z.files}
    rawsets=[]
    for b in prior_plan['raw_bindings']:
        with np.load(ROOT/b['path'],allow_pickle=False) as z:
            rawsets.append({k:z[k].copy() for k in z.files if k.endswith('_commit')})
    with np.load(ROOT/prior['cotangent_binding']['path'],allow_pickle=False) as z:
        old_gradients={k:z[k].copy() for k in z.files}
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],
               face_mean=bank['face_mean'],face_std=bank['face_std'])
    std=np.maximum(bank['aa_std'].astype(np.float64),.01);mean=bank['aa_mean'].astype(np.float64)
    fstd=bank['face_std'].astype(np.float64);fmean=bank['face_mean'].astype(np.float64)
    peak=0
    def budget():
        nonlocal peak
        peak=max(peak,resident_memory_bytes())
        p.require(time.monotonic()-started<120 and peak<=2<<30,'Cooperative resource limit')
    def energy(x,row):
        a=x[:,row['start']:row['stop']]
        ids=row['ids']
        if row['kind']=='face':
            f=(a[...,141:]*fstd+fmean)[:,:,ids]
            return float(np.square(f[:,:,None]-f[:,None,:]).mean()/2)
        r=Rotation.from_rotvec((a[...,:141]*std+mean).reshape(-1,3)).as_matrix()
        r=r.reshape(1,a.shape[1],47,3,3)[:,:,ids]
        pair=np.swapaxes(r[:,:,None],-1,-2)@r[:,None,:]
        logs=Rotation.from_matrix(pair.reshape(-1,3,3)).as_rotvec()
        return float(np.square(logs).sum(-1).mean())
    arrays={};unit_reviews=[];gesture_checks=[];face_errors=[]
    cases=prior['actual_output_review']+prior['labelled_controls']
    for case in cases:
        budget();mode=case['mode'];label=case['stage'];scope=case['scope']
        start,stop=(0,60) if mode=='cold_start' else (30,70)
        gt=bank['gt_normalized'][0,start:stop][None].astype(np.float64)
        baseline=rawsets[1]['original_only_'+mode+'_commit']
        quiet=np.repeat(gt[:,:1],gt.shape[1],axis=1)
        if not case['labelled_control']:
            raw=rawsets[0] if label in ('initial','original_plus_rollout_reconstruction') else rawsets[1]
            data=raw[label+'_'+mode+'_commit'];target=gt
        elif label=='GT_vs_GT':data,target=gt,gt
        elif label=='static_prediction_vs_dynamic_GT':data,target=quiet,gt
        elif label=='real_prediction_vs_static_GT':data,target=baseline,quiet
        elif label=='different_static_pose_vs_static_GT':
            data,target=np.repeat(baseline[:,:1],gt.shape[1],axis=1),quiet
        elif label=='real_prediction_vs_nearquiet_GT_1e-6':data,target=baseline,quiet+1e-6*(gt-quiet)
        else:raise ValueError(label)
        key=label+'_'+mode+'_'+scope
        base=old_gradients[key];reference=base.copy()
        result=project_activity_cotangent(torch.from_numpy(data),torch.from_numpy(target),
                torch.from_numpy(base),scope=scope,**stats)
        projected=result['cotangent'].numpy().copy();records=[]
        for i,native in enumerate(result['rows']):
            row={k:v for k,v in native.items() if k!='energy_gradient_support'}
            s,t,coords=row['start'],row['stop'],row['coordinates']
            q=native['energy_gradient_support'].numpy().copy()
            for side,x in (('prediction',data),('target',target)):
                P=energy(x,row)
                p.require(math.isclose(P,row[side+'_energy'],rel_tol=1e-10,abs_tol=1e-12),'SciPy physical scalar energy')
            if row['kind']=='face':
                part=data[:,s:t,141:][:,:,row['ids']]
                analytic=2*(part-part.mean(axis=1,keepdims=True))*fstd[list(row['ids'])]**2/((t-s)*len(row['ids']))
                err=float(np.max(np.abs(q-analytic)));face_errors.append(err)
                p.require(err<1e-12,'Analytic physical facial activity derivative')
            norm=float(np.linalg.norm(q))
            if row['kind']=='gesture' and norm>1e-12:
                direction=np.zeros_like(data);direction[:,s:t,coords]=q/norm
                h=plan['gesture_FD_step']
                fd=(energy(data+h*direction,row)-energy(data-h*direction,row))/(2*h)
                err=abs(fd-norm)
                p.require(err<=1e-9+2e-6*norm,'Independent SciPy SO3 energy directional derivative')
                gesture_checks.append(dict(case=key,group=row['group'],start=s,
                                           numeric=fd,analytic=norm,absolute_error=err))
            part=reference[:,s:t,coords]
            dot=float(np.sum(q*part));norm2=float(np.square(q).sum())
            active=row['prediction_energy']<row['target_energy'] and dot>0 and norm2>0
            multiplier=dot/norm2 if active else 0.
            reference[:,s:t,coords]=part-multiplier*q
            p.require(active==row['active'],'Independent active-set parity')
            actualdot=float(np.sum(q*projected[:,s:t,coords]))
            tol=1e-12+1e-10*norm*float(np.linalg.norm(projected[:,s:t,coords]))
            if row['prediction_energy']<row['target_energy']:
                p.require(actualdot<=tol,'Native physical activity halfspace feasible')
            if active:p.require(abs(actualdot)<=tol,'Active constraint boundary')
            row['independent_after_pairing']=actualdot
            row['energy_gradient_array']=key+'_q_'+str(i)
            arrays[row['energy_gradient_array']]=q
            records.append(row)
        p.require(float(np.max(np.abs(reference-projected)))<1e-12,'Complete NumPy output projection parity')
        originaldot=float(np.sum(base*projected));norm2=float(np.square(projected).sum())
        p.require(abs(originaldot-norm2)<=1e-12+1e-10*norm2,'Base objective directional descent identity')
        if label=='real_prediction_vs_static_GT':
            p.require(np.array_equal(base,projected) and all(x['target_energy']==0 and
                      x['before_pairing']>0 for x in records),'Quiet output suppression retained in every group')
        if label=='static_prediction_vs_dynamic_GT':
            p.require(np.array_equal(base,projected) and float(np.max(np.abs(projected)))>1e-8
                      and all(x['prediction_energy']==0 for x in records),'Collapsed prediction retains paired direction')
        arrays[key+'_projected']=projected
        unit_reviews.append(dict(mode=mode,stage=label,scope=scope,labelled_control=case['labelled_control'],
            projected_array=key+'_projected',base_array=key,rows=records,
            modified_rows=sum(x['active'] for x in records),base_dot_projected=originaldot,
            projected_squared_norm=norm2,gradient_change_L2=float(np.linalg.norm(projected-base))))
    # Exact analytical two-coordinate counterexample, not a model substitute:
    # q=(1,0), projected g=(0,1); J maps parameter displacement to output.
    q=np.array([1.,0.]);g=np.array([0.,1.]);J=np.array([[1.,1.],[0.,1.]])
    parameter_gradient=J.T@g
    output_displacement=-J@parameter_gradient
    p.require(float(q@g)==0 and float(q@output_displacement)==-1,
              'Output-space projection need not survive a parameter Jacobian')
    with (OUT/'projection_arrays_v1.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    actual=[x for x in unit_reviews if not x['labelled_control']]
    actual_rows=[r for x in actual for r in x['rows']]
    p.require(len(actual_rows)==288 and sum(len(x['rows']) for x in unit_reviews)==348,'Full constraints scope')
    for binding in sources+protected+materials:
        p.require(p.snapshot(binding['path'])['binding']==binding,'All prior content preserved')
    p.require(not torch.cuda.is_initialized() and 'models' not in sys.modules,'No model/CUDA')
    budget()
    review=dict(status='PASS_NATIVE_OUTPUT_HALFSPACE_PROJECTION_PARAMETER_GUARANTEE_BLOCKED',
        plan_binding=plan_binding,unit_reviews=unit_reviews,actual_constraint_rows=288,
        control_constraint_rows=60,actual_underactive_rows=sum(r['prediction_energy']<r['target_energy'] for r in actual_rows),
        actual_contraction_rows_corrected=sum(r['active'] for r in actual_rows),
        remaining_output_constraint_violations=0,energy_gradient_VJPs=348,
        projected_output_arrays=26,array_binding=p.snapshot(NS+'/projection_arrays_v1.npz')['binding'],
        scipy_gesture_energy_directional_checks=gesture_checks,
        analytic_face_energy_gradient_max_error=max(face_errors),
        quiet_suppression_retained=True,static_direction_retained=True,
        original_objective_first_order_descent_identity=True,
        analytical_not_real_model_counterexample=dict(q=q.tolist(),g=g.tolist(),J=J.tolist(),
            output_pairing=float(q@g),parameter_gradient=parameter_gradient.tolist(),
            induced_output_displacement=output_displacement.tolist(),
            activity_change_after_parameter_step=float(q@output_displacement)),
        wall_seconds=time.monotonic()-started,observed_RSS_bytes=peak,
        cooperative_budget_NOT_native_stop_proof=True,
        new_actual_updates=0,cumulative_prior_actual_updates=6,GPU=False,model_loaded=False,
        training_admitted=False,quality='NOT_EVALUATED',original_CFM_joint_tested=False,
        parameter_pullback_or_Adam_tested=False,independent_reviewer=False,
        limitation='A first-order correction for the E292 auxiliary cotangent in output '
                   'coordinates, not a scalar loss gradient, activity restoration, finite '
                   'step guarantee, model parameter constraint, or complete training recipe. '
                   'Untested CFM composition and Adam can violate it.')
    binding=save('projection_review_v1.json',review)
    print(json.dumps(dict(status=review['status'],binding=binding,
        seconds=review['wall_seconds'],actual_underactive_rows=review['actual_underactive_rows'],
        actual_contraction_rows_corrected=review['actual_contraction_rows_corrected'],
        gesture_checks=len(gesture_checks),counterexample=review['analytical_not_real_model_counterexample'])))


if __name__=='__main__':main()
