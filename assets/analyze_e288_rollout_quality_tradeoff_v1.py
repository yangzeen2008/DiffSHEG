# -*- coding: utf-8 -*-
"""CPU-only descriptive energy decomposition of the completed E287 outputs.

No model/checkpoint load, optimization, counterfactual scaling or recipe search.
All native regions/groups retained; figures show predeclared full-unit summaries.
"""
from pathlib import Path
import gc,hashlib,importlib,importlib.abc,importlib.util,json,math,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import experimental_rollout_pair_executor_v3 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
NS='logs/e288_rollout_quality_tradeoff_20261014';OUT=ROOT/NS
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
    return p.snapshot(NS+'/'+name)['binding']

def main():
    started=time.monotonic();p.namespace('trial');protocol=p.load('protocol_v1.json');worker=p.load('worker_result_v1.json');outcome=p.load('actual_outcome_v1.json')
    reviewpath='logs/e287_local_pair_trial_review_20261014/author_review_v1.json';review=json.loads((ROOT/reviewpath).read_bytes())
    p.require(outcome['status']=='COMPLETE_REAL_PAIR_TRIAL' and outcome['optimizer_updates']==4 and review['actual_outcome_binding']==p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],'Complete reviewed E287 actual outputs')
    p.require(review['raw_binding']==p.snapshot(worker['raw_binding']['path'])['binding'],'Actual raw preserved')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    exit_observation=not_live(worker);p.require(not OUT.exists(),'Fresh descriptive analysis namespace');OUT.mkdir()
    rows={x['binding']['path']:x for x in protocol['sources']};material={x['role']:x['binding']['path'] for x in protocol['materials']}
    plan=dict(status='FROZEN_CPU_DESCRIPTIVE_PLAN',source_binding=p.snapshot('assets/analyze_e288_rollout_quality_tradeoff_v1.py')['binding'],raw_binding=review['raw_binding'],prior_review_binding=p.snapshot(reviewpath)['binding'],bank_binding=next(x['binding'] for x in protocol['materials'] if x['role']=='bank'),units=['cold_start','self_history'],stages=['initial','original_only','original_plus_rollout'],components=['gesture_velocity','gesture_acceleration','gesture_jerk','face_velocity','face_acceleration','face_jerk'],regions=['full','seam','interior'],all_groups=True,expected_energy_rows=432,identity='mean squared error = prediction energy + target energy - 2 raw inner product, same existing objective coordinate conventions',derivative_convention='SO3 preceding-joint-local principal-log velocity then finite differences without parallel transport; face raw-coefficient finite differences',dt=1/15,figure_scope='Full-unit gesture/face own-jerk RMS divided by GT RMS, right-finger activity/GT and face activity/GT, all three stages and both cases',no_threshold_or_recipe_selection=True,model_load=False,GPU=False,optimizer_updates=0,independent_review=False)
    planbinding=save('descriptive_plan_v1.json',plan)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU only')
    leaves={}
    for package in ('datasets','utils'):
        p.require(package not in sys.modules,'Fresh actual leaves');module=types.ModuleType(package);module.__package__=package;module.__path__=[];module.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=module
    for path in rows:
        if path.split('/')[0] in ('datasets','utils') and path.endswith('.py'):
            name=path[:-3].replace('/','.');leaves[name[:-9] if name.endswith('.__init__') else name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,module):
            path=leaves[module.__name__];p.verify(dict(binding=rows[path]['binding'],identity=rows[path]['identity']));module.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),module.__file__,'exec'),module.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('datasets','utils'):return None
            p.require(name in leaves and target is None,'Bound actual leaves only');source=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/source),loader=Loader(),submodule_search_locations=[] if source.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from utils import rollout_objectives as obj
    from assets.experimental_rollout_pair_quality_v1 import compare_case
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/worker['raw_binding']['path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files if not k.startswith(('sample_','buffer_value_'))}
    stats={k:bank[k] for k in ('face_mean','face_std')};stats.update(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'])
    gesture_groups,face_groups=obj._groups(obj.CANONICAL_SPINE_NECK_141_JOINTS)
    energy=[];activity=[];metrics={};cases=[x['case'] for x in protocol['plan']['arms'][0]['shared']['steps']]
    for case in cases:
        mode=case['mode'];start,stop=case['score_relative_frames'];target=torch.from_numpy(bank['gt_normalized'][0,start:stop]).unsqueeze(0).double()
        for label in plan['stages']:
            pred=torch.from_numpy(arrays[label+'_'+mode+'_commit']);extras={}
            if mode=='self_history':extras=dict(prediction_history=torch.from_numpy(arrays[label+'_'+mode+'_history']),target_history=torch.from_numpy(bank['gt_normalized'][0,10:30]).unsqueeze(0).double())
            actual=obj.compute_rollout_objectives(pred,target,unit_kind=mode,dt=plan['dt'],amplitude_block_frames=10,**stats,**extras)
            metrics[label,mode]=actual['metrics']
            pred_full=torch.cat((extras['prediction_history'],pred),1) if extras else pred
            gt_full=torch.cat((extras['target_history'],target),1) if extras else target
            rp,fp=obj._physical(pred_full,**stats);rg,fg=obj._physical(gt_full,**stats)
            gp,facep=obj._temporal(rp,fp,plan['dt']);gg,faceg=obj._temporal(rg,fg,plan['dt'])
            for modal,pa,ga,groups in [('gesture',gp,gg,gesture_groups),('face',facep[1:],faceg[1:],face_groups)]:
                for order,(ap,ag) in enumerate(zip(pa,ga),1):
                    name=modal+'_'+('velocity','acceleration','jerk')[order-1];support=obj.rollout_support(mode,order)
                    for region,mask in support['masks'].items():
                        for group,ids in groups.items():
                            v=ap[:,mask][:,:,ids];g=ag[:,mask][:,:,ids]
                            # Gesture mean squared vector norm; face coefficient-wise mean.
                            mean=lambda x:float((x.sum(-1) if modal=='gesture' else x).mean())
                            pred2,gt2,inner,error=mean(v*v),mean(g*g),mean(v*g),mean((v-g)**2)
                            residual=error-(pred2+gt2-2*inner)
                            p.require(math.isclose(error,actual['metrics']['component_mse'][name][region][group],rel_tol=1e-12,abs_tol=1e-9) and abs(residual)<=1e-10*max(1,error,pred2,gt2),'Every raw energy identity and original MSE replay')
                            den=math.sqrt(pred2*gt2);cosine=inner/den if den>0 else None
                            p.require(cosine is None or abs(cosine)<=1+1e-12,'Raw uncentered inner product bound')
                            energy.append(dict(mode=mode,stage=label,component=name,region=region,group=group,stencil_count=int(mask.sum()),prediction_energy=pred2,target_energy=gt2,inner_product=inner,matching_error_MSE=error,identity_residual=residual,prediction_RMS=math.sqrt(pred2),target_RMS=math.sqrt(gt2),prediction_over_GT_RMS=math.sqrt(pred2/gt2) if gt2 else None,uncentered_alignment=cosine))
            for scope,blocks in [('full',[actual['metrics']['full_unit_amplitude']])]+[('block',[dict(prediction=a,target=b) for a,b in zip(actual['metrics']['amplitude']['prediction'],actual['metrics']['amplitude']['target'])])]:
                for block in blocks:
                    a,b=block['prediction'],block['target']
                    for kind in ('gesture_pairwise_rms_radians','face_temporal_std_coefficients'):
                        for group,v in a[kind].items():
                            gt=b[kind][group];activity.append(dict(mode=mode,stage=label,scope=scope,start=a['start'],stop=a['stop'],kind=kind,group=group,prediction=v,target=gt,prediction_over_GT=v/gt if gt else None,absolute_error=abs(v-gt)))
    p.require(len(energy)==432 and all(math.isfinite(x[k]) for x in energy for k in ('prediction_energy','target_energy','inner_product','matching_error_MSE','identity_residual')),'Complete432 descriptive energy rows')
    # GT identity across all stages, same support, and prior frozen STOP remains.
    for mode in plan['units']:
        for component in plan['components']:
            for region in plan['regions']:
                groups=gesture_groups if component.startswith('gesture') else face_groups
                for group in groups:
                    es=[x for x in energy if (x['mode'],x['component'],x['region'],x['group'])==(mode,component,region,group)]
                    p.require(len(es)==3 and len({(x['target_energy'],x['stencil_count']) for x in es})==1,'Exact same GT and physical stencils at all three stages')
        screen=compare_case(metrics['original_only',mode],metrics['original_plus_rollout',mode]);prior=worker['quality_comparisons'][mode]
        p.require(screen['status']==prior['status']=='LOCAL_REGRESSION_STOP' and screen['regression_count']==prior['regression_count'],'Original candidate remains closed without threshold revision')
    full_energy=[x for x in energy if x['region']=='full' and x['component'] in ('gesture_jerk','face_jerk') and x['group'] in ('all','face')]
    def lookup(mode,stage,component):return next(x for x in full_energy if (x['mode'],x['stage'],x['component'])==(mode,stage,component))
    def amp(mode,stage,kind,group):return next(x for x in activity if (x['mode'],x['stage'],x['scope'],x['kind'],x['group'])==(mode,stage,'full',kind,group))
    # Plotting is scientific artifact creation, not an interactive UI.
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    colors=['#64748b','#2563eb','#d97706'];labels=['Initial E9','CFM baseline (2 updates)','CFM + rollout (2 updates)']
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for ax,(title,kind,group) in zip(axes.ravel(),[('Output gesture jerk RMS / GT','gesture_jerk','all'),('Output face jerk RMS / GT','face_jerk','face'),('Right-finger activity / GT','gesture_pairwise_rms_radians','right_fingers'),('Face activity / GT','face_temporal_std_coefficients','face')]):
        for i,(stage,color,label) in enumerate(zip(plan['stages'],colors,labels)):
            values=[lookup(mode,stage,kind)['prediction_over_GT_RMS'] if kind.endswith('_jerk') else amp(mode,stage,kind,group)['prediction_over_GT'] for mode in plan['units']]
            pos=[k+(i-1)*.23 for k in range(2)];bars=ax.bar(pos,values,width=.22,color=color,label=label)
            for bar,v in zip(bars,values):ax.annotate(f'{v:.2f}',(bar.get_x()+bar.get_width()/2,bar.get_height()),xytext=(0,3),textcoords='offset points',ha='center',fontsize=8)
        ax.axhline(1,color='#334155',linestyle='--',linewidth=1);ax.set_xticks([0,1],['Cold start','Own-history continuation']);ax.set_title(title,fontsize=11);ax.set_ylabel('Ratio (GT = 1)');ax.set_ylim(0,ax.get_ylim()[1]*1.13);ax.yaxis.set_major_locator(MaxNLocator(6));ax.spines[['top','right']].set_visible(False)
    handles,legends=axes[0,0].get_legend_handles_labels();fig.legend(handles,legends,loc='outside lower center',ncols=3,frameon=False,fontsize=9)
    fig.suptitle('E287 local paired learning: lower jerk with lost activity',fontsize=14)
    fig.savefig(OUT/'quality_tradeoff_v1.png',dpi=220);fig.savefig(OUT/'quality_tradeoff_v1.pdf');plt.close(fig)
    p.require(not torch.cuda.is_initialized() and 'models' not in sys.modules,'No model or CUDA initialization')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    result=dict(status='CPU_DESCRIPTIVE_TRADEOFF_DECOMPOSITION_COMPLETE',plan_binding=planbinding,raw_binding=review['raw_binding'],energy_rows=energy,activity_rows=activity,energy_row_count=len(energy),activity_row_count=len(activity),all432_MSE_and_energy_identities_checked=True,full_jerk_summaries=full_energy,full_activity_summaries=[x for x in activity if x['scope']=='full'],figure_bindings=[p.snapshot(NS+'/quality_tradeoff_v1.'+suffix)['binding'] for suffix in ('png','pdf')],wall_seconds=time.monotonic()-started,worker_exit_observation=exit_observation,optimizer_updates=0,actual_total_prior_updates=4,model_load=False,GPU=False,quality='NOT_EVALUATED',independent_review=False,fixed_candidate_closed=True,interpretation='Descriptive decomposition of saved paired outputs, not causal attribution of objective terms, new training, counterfactual repair, significance or generalization.')
    binding=save('descriptive_result_v1.json',result)
    print(json.dumps(dict(status=result['status'],binding=binding,energy_row_count=len(energy),wall_seconds=result['wall_seconds'],full_jerk=full_energy),ensure_ascii=False))

if __name__=='__main__':main()
