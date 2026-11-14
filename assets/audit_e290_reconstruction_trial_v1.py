# -*- coding: utf-8 -*-
"""CPU author review of the one real reconstruction ablation and its references."""
from pathlib import Path
import gc,importlib,importlib.abc,importlib.util,json,math,sys,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import experimental_rollout_reconstruction_executor_e289_v1 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
ARM='original_plus_rollout_reconstruction';NS='logs/e290_reconstruction_trial_review_20261014'

def main():
    p.namespace('trial');protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json');r=p.load('worker_result_v1.json')
    p.require(o['status']==r['status']=='COMPLETE_REAL_RECONSTRUCTION_TRIAL' and not o['errors'] and r['optimizer_updates']==o['optimizer_updates']==2,'Exactly one complete authorized two-update trial')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    p.require(o['owned_cleanup']['job_empty'] and o['owned_cleanup']['job_close']['closed'] and not o['owned_cleanup']['failure_facts'] and o['result']['parent_popen_close']['physical_handle_closed'],'Owned Job and original process handle physically closed')
    exit_observation=not_live(r);request=p.load('request_v1.json');descriptor=o['owner_descriptor']
    p.require(descriptor==request['descriptor'] and descriptor['wall_seconds']==1200 and request['case_deadline_tick']==min(descriptor['owner_deadline_tick'],request['case_start_sample']['tick']+1080*request['case_start_sample']['frequency_hz']),'Original fixed owner1200/worker1080 deadlines')
    p.require(o['peak_tree_RSS_bytes']<=8<<30 and r['CUDA_peak_allocated_bytes']<=6<<30 and r['actual_counts']==dict(joint=7002,audio=7002,expression=7002,gesture=7002),'Actual complete counts and resource peaks')
    oldns='logs/e286_local_pair_trial_20261014_r3';old=json.loads((ROOT/oldns/'worker_result_v1.json').read_bytes());prior=json.loads((ROOT/'logs/e287_local_pair_trial_review_20261014/author_review_v1.json').read_bytes())
    p.require(len(r['initial_states'])==len(r['source_receipts'])==1 and r['source_receipts'][0]==old['source_receipts'][0]==old['source_receipts'][1],'Same complete original saved Adam settings and lossless conversion')
    p.require(r['historical_model_Adam_start_exact'] and r['case_seed_contract_same'] and r['ambient_RNG_NOT_historical_identity'] and r['historical_reference_NOT_contemporaneous_rerun'],'Exact used-case contract, historical ambient RNG boundary retained')
    initial=r['initial_states'][0];p.require(all(initial[k]==old['initial_states'][0][k]==old['initial_states'][1][k] for k in ('model','Adam')),'Complete model/Adam starts match both archives')
    receipt=r['source_receipts'][0];params=receipt['parameters'];p.require(len(params)==len({x['name'] for x in params})==len({x['saved_id'] for x in params})==552 and sum(math.prod(x['shape']) for x in params)==156042224 and all(x['step']==1510 for x in params),'Complete saved topology and1510 counters')
    p.require(receipt['moment_bytes']==2496675584 and receipt['all_moment_values_lossless'] and receipt['scalar_steps_preserved'] and receipt['source_Adam_hash']==protocol['expected_source_Adam_hash'] and receipt['Double_Adam_hash']==initial['Adam'] and receipt['foreach'] is False and receipt['actual_settings']==dict(lr=.0002,betas=[.9,.999],eps=1e-8,weight_decay=0,amsgrad=False),'Original full moments/settings retained')
    counted=[x for x in r['records'] if 'actual_counts' in x];stages=['initial_cold_start','initial_self_history',ARM+'_cold_start',ARM+'_self_history','final_'+ARM+'_cold_start','final_'+ARM+'_self_history']
    p.require([x['stage'] for x in counted]==stages and all(x['actual_counts']==dict.fromkeys(r['actual_counts'],n) for x,n in zip(counted,[800,1000,1601,1801,800,1000])),'Every complete real field stage accounted')
    steps=[x for x in counted if 'parameter_VJPs' in x];p.require(len(steps)==2 and sum(x['parameter_VJPs'] for x in steps)==4,'Four actual parameter VJPs and two steps')
    for x in steps:
        a=x['apply'];p.require(x['selected_components']==['gesture_pose','face_reconstruction'] and x['rollout_coefficients']==[.125,0.,0.,0.,.125,0.,0.,0.] and x['parameter_VJPs']==2,'Exact two reconstruction terms only')
        p.require(a['optimizer_step_executed'] and a['B1_committed_once'] and a['clip_max_norm']==.5 and a['clip_foreach'] is False and math.isfinite(a['preclip_L2']) and a['preclip_L2']>0 and 0<a['postclip_L2']<=.5+1e-12,'Real consumed gradient/clip/Adam step and single B1 commit')
    p.require(steps[0]['CFM_terms']==next(x for x in old['records'] if x['stage']=='original_only_cold_start')['CFM_terms'],'First original CFM nine terms and final value reproduce historical case-local seed')
    endings=[x for x in r['records'] if x['stage'].startswith('end_')];p.require(len(endings)==1 and endings[0]['initial']==initial and endings[0]['final']['model']!=initial['model'] and endings[0]['final']['Adam']!=initial['Adam'] and endings[0]['final']['execution']==initial['execution'],'Actual updated model/Adam, new process modes/options/RNG restored')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU author review does not initialize CUDA')
    rows={x['binding']['path']:x for x in protocol['sources']};leaves={}
    for package in ('datasets','utils'):
        p.require(package not in sys.modules,'Fresh actual leaves');m=types.ModuleType(package);m.__package__=package;m.__path__=[];m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in rows:
        if path.split('/')[0] in ('datasets','utils') and path.endswith('.py'):
            name=path[:-3].replace('/','.');leaves[name[:-9] if name.endswith('.__init__') else name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];p.verify(rows[path]);m.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('datasets','utils'):return None
            p.require(name in leaves and target is None,'Bound actual objective leaves');path=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/path),loader=Loader(),submodule_search_locations=[] if path.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from utils import rollout_objectives as obj
    from assets.experimental_rollout_archive_quality_e289_v1 import compare_saved_outputs
    from assets.probe_development_sampling_source_cost_v7 import nested_tensor_hash
    material={x['role']:x['binding']['path'] for x in protocol['materials']}
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    p.require(p.snapshot(r['raw_binding']['path'])['binding']==r['raw_binding'] and p.snapshot(old['raw_binding']['path'])['binding']==old['raw_binding'],'Both complete actual raw bindings')
    with np.load(ROOT/r['raw_binding']['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    with np.load(ROOT/old['raw_binding']['path'],allow_pickle=False) as z:archived={k:z[k].copy() for k in z.files}
    mapping={(x['stage'],x['tag'],x['name']):x['array_key'] for x in r['buffer_layout_mapping']};oldmapping={(x['stage'],x['tag'],x['name']):x['array_key'] for x in old['buffer_layout_mapping']}
    p.require(len(mapping)==len(r['buffer_layout_mapping'])==32 and len(set(mapping.values()))==r['buffer_unique_array_count'],'All32 complete buffer occurrences mapped')
    modes=('cold_start','self_history');expected={'initial_cold_start_commit','initial_self_history_commit','initial_self_history_warm','initial_self_history_history'}|{'sample_'+ARM+'_'+mode for mode in modes}|{ARM+'_'+mode+'_'+key for mode in modes for key in (('commit',) if mode=='cold_start' else ('commit','warm','history'))}|set(mapping.values())
    p.require(set(raw)==expected and len(raw)==r['raw_array_count']==10+r['buffer_unique_array_count'] and all(np.isfinite(x).all() for x in raw.values()),'All new actual arrays finite and complete')
    for mode in modes:
        p.require(raw['sample_'+ARM+'_'+mode].shape==(4416,) and raw['sample_'+ARM+'_'+mode].dtype==np.float64,'All8832 fixed gradient sample coordinates')
        for key in ('commit',) if mode=='cold_start' else ('commit','warm','history'):
            a=raw['initial_'+mode+'_'+key];b=archived['initial_'+mode+'_'+key];p.require(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),'Complete new initial output/warm/history equals E287 initial bytes')
    names=[n for s,t,n in mapping if s==ARM+'_cold_start' and t=='B0'];p.require(len(names)==8,'Every native buffer name')
    for name in names:
        cold0=raw[mapping[ARM+'_cold_start','B0',name]];cold1=raw[mapping[ARM+'_cold_start','B1',name]];self0=raw[mapping[ARM+'_self_history','B0',name]];self1=raw[mapping[ARM+'_self_history','B1',name]]
        for tag,actual in [('B0',cold0),('B1',cold1)]:
            b=archived[oldmapping['original_only_cold_start',tag,name]];p.require(actual.dtype==b.dtype and actual.shape==b.shape and actual.tobytes()==b.tobytes(),'Complete first CFM B0/B1 reproduces archived baseline')
        p.require(cold1.dtype==self0.dtype and cold1.shape==self0.shape and cold1.tobytes()==self0.tobytes(),'Previous single committed B1 becomes next B0')
        if name.endswith('num_batches_tracked'):p.require(int(cold1)-int(cold0)==int(self1)-int(self0)==1 and int(self1)-int(cold0)==2,'Two real BN counter increments')
    weightpath=p.NS+'/'+ARM+'_weights.pt';binding=p.snapshot(weightpath)['binding'];saved=torch.load(str(ROOT/weightpath),map_location='cpu',mmap=True,weights_only=True);state=saved['encoder']
    p.require(set(saved)=={'encoder','optimizer_updates','config_precision','source_checkpoint'} and saved['optimizer_updates']==2 and saved['config_precision']=='experimental_float64' and saved['source_checkpoint']==material['checkpoint'],'Inference-only actual two-update archive')
    p.require(len(state)==560 and all(torch.isfinite(v).all() and (v.dtype==torch.float64 if v.is_floating_point() else v.dtype==torch.int64) for v in state.values()),'All560 saved tensors finite, expected Double/int types')
    fullhash=nested_tensor_hash(state,torch);p.require(fullhash==endings[0]['final']['model'],'Full CPU saved model content hash matches actual final model')
    for name in names:
        a=raw[mapping[ARM+'_self_history','B1',name]];b=state[name].numpy();p.require(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),'Final saved native buffers equal second committed B1')
    del saved,state;gc.collect()
    cases=[x['case'] for x in protocol['plan']['arms'][0]['shared']['steps']];comparisons=compare_saved_outputs(bank,cases,archived,raw,lambda:None)
    p.require(comparisons==r['quality_comparisons'],'All990 CPU native comparison rows and classifications exactly replay worker CPU scoring')
    p.require([comparisons['archived_full_vs_archived_baseline'][m]['regression_count'] for m in modes]==[33,40],'Old full8 negative screen remains closed')
    # Describe physical scales independently of the screening outcome.
    descriptions=[];stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    for case in cases:
        mode=case['mode'];start,stop=case['score_relative_frames'];target=torch.from_numpy(bank['gt_normalized'][0,start:stop]).unsqueeze(0).double();by_stage={}
        for label in ('initial','original_only','original_plus_rollout',ARM):
            data=raw if label in ('initial',ARM) else archived;prediction=torch.from_numpy(data[label+'_'+mode+'_commit']);p.require(prediction.shape==(1,stop-start,192),'Complete native scoring unit')
            extras={}
            if mode=='self_history':
                warm=data[label+'_'+mode+'_warm'];history=data[label+'_'+mode+'_history'];p.require(history.shape==(1,20,192) and warm.shape==(1,34,192) and history.tobytes()==warm[:,10:30].copy().tobytes(),'Actual own warm window provides physical entry history')
                extras=dict(prediction_history=torch.from_numpy(history),target_history=torch.from_numpy(bank['gt_normalized'][0,10:30]).unsqueeze(0).double())
            actual=obj.compute_rollout_objectives(prediction,target,unit_kind=mode,dt=1/15,amplitude_block_frames=10,**stats,**extras);m=actual['metrics']
            pred=torch.cat((extras['prediction_history'],prediction),1) if extras else prediction;gt=torch.cat((extras['target_history'],target),1) if extras else target
            rp,fp=obj._physical(pred,**stats);rg,fg=obj._physical(gt,**stats);gp,fpp=obj._temporal(rp,fp,1/15);gg,fgg=obj._temporal(rg,fg,1/15)
            support=obj.rollout_support(mode,3)['masks']['full'];energy={}
            for kind,a,b in [('gesture',gp[2][:,support],gg[2][:,support]),('face',fpp[3][:,support],fgg[3][:,support])]:
                reduce=lambda x:float((x.sum(-1) if kind=='gesture' else x).mean());p2,g2,c,error=reduce(a*a),reduce(b*b),reduce(a*b),reduce((a-b)**2)
                p.require(math.isclose(error,p2+g2-2*c,rel_tol=1e-12,abs_tol=1e-8),'Same native jerk energy identity')
                energy[kind]=dict(prediction_energy=p2,GT_energy=g2,inner_product=c,matched_MSE=error,own_RMS_over_GT=math.sqrt(p2/g2) if g2 else None)
            activity={}
            for kind in ('gesture_pairwise_rms_radians','face_temporal_std_coefficients'):
                a=m['full_unit_amplitude']['prediction'][kind];b=m['full_unit_amplitude']['target'][kind]
                activity[kind]={k:dict(prediction=a[k],GT=b[k],ratio=a[k]/b[k] if b[k] else None,absolute_error=abs(a[k]-b[k])) for k in a}
            by_stage[label]=dict(pose_RMS_degrees=math.sqrt(m['component_mse']['gesture_pose']['full']['all'])*180/math.pi,right_arm_pose_RMS_degrees=math.sqrt(m['component_mse']['gesture_pose']['full']['right_arm'])*180/math.pi,face_coefficient_RMSE=math.sqrt(m['component_mse']['face_reconstruction']['full']['face']),jerk_energy=energy,physical_activity=activity,native_component_MSE=m['component_mse'])
        descriptions.append(dict(mode=mode,stages=by_stage))
    p.require(not torch.cuda.is_initialized() and 'models' not in sys.modules,'CPU author review never constructs model or CUDA')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    review=dict(status='AUTHOR_REVIEW_COMPLETE_REAL_RECONSTRUCTION_TWO_UPDATE_TRIAL',source_binding=p.snapshot('assets/audit_e290_reconstruction_trial_v1.py')['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],actual_outcome_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],raw_binding=r['raw_binding'],old_raw_binding=old['raw_binding'],new_optimizer_updates=2,total_prior_and_new_actual_updates=6,actual_counts=r['actual_counts'],parameter_VJPs=4,raw_array_count=len(raw),buffer_mapped_occurrences=32,buffer_unique_arrays=r['buffer_unique_array_count'],gradient_sample_values=8832,complete_initial_raw_bytes_exact=True,complete_first_CFM_B0_B1_bytes_exact=True,complete_buffer_transition_and_saved_B1_exact=True,full_saved_inference_weight_binding=binding,full_saved_inference_model_hash=fullhash,all560_tensors_finite=True,source_Adam_moment_receipt_exact=True,worker_expected_final_Adam_counter=1512,final_counter_scope='Actual worker all552 counters checked1512; final Adam maps not exported or independently replayed',full_gradient_maps_NOT_exported=True,historical_references_NOT_contemporaneous=True,historical_ambient_RNG_NOT_restored=True,new_ambient_execution_hash_restored=True,actual_step_records=steps,CPU_all990_profile_rows_exact=True,quality_comparisons=comparisons,physical_descriptions=descriptions,worker_exit_observation=exit_observation,quality='NOT_EVALUATED',original_float32_gate='0/2 unchanged',no_automatic_extension=True,independent_review=False,review_scope='Author CPU complete initial/final raw outputs, full saved inference state, all32 buffer occurrences and990 comparison metric rows; full parameter gradients/final Adam maps not exported or independently replayed. Same seen Scott clip/seed, historical references, overlapping units, no generalization or naturalness proof.')
    out=ROOT/NS;out.mkdir(exist_ok=True)
    with (out/'author_review_v1.json').open('x',encoding='utf8') as f:json.dump(review,f,ensure_ascii=False,sort_keys=True,separators=(',',':'));f.write('\n')
    print(json.dumps(dict(status=review['status'],binding=p.snapshot(NS+'/author_review_v1.json')['binding'],primary={m:{k:v[k] for k in ('status','regression_count','continuity_improvements')} for m,v in comparisons['reconstruction_vs_archived_baseline'].items()}),ensure_ascii=False))

if __name__=='__main__':main()
