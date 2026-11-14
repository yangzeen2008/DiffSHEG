"""CPU author review of one frozen four-update trial; never constructs a model."""
from pathlib import Path
import gc,importlib,importlib.abc,importlib.util,json,math,sys,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import experimental_rollout_pair_executor_v3 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live

def main():
    p.namespace('trial');protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json');r=p.load('worker_result_v1.json')
    p.require(o['status']=='COMPLETE_REAL_PAIR_TRIAL' and not o['errors'] and r['mode']=='trial' and r['optimizer_updates']==o['optimizer_updates']==4,'Exactly one complete four-update trial')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    p.require(o['owned_cleanup']['job_empty'] and o['owned_cleanup']['job_close']['closed'] and not o['owned_cleanup']['failure_facts'] and o['result']['parent_popen_close']['physical_handle_closed'],'Original resources physically closed')
    exit_observation=not_live(r)
    request=p.load('request_v1.json');descriptor=o['owner_descriptor']
    p.require(descriptor==request['descriptor'] and descriptor['wall_seconds']==1200 and request['case_deadline_tick']==min(descriptor['owner_deadline_tick'],request['case_start_sample']['tick']+1080*request['case_start_sample']['frequency_hz']),'Original1200/1080 deadlines retained')
    p.require(o['peak_tree_RSS_bytes']<=8<<30 and r['CUDA_peak_allocated_bytes']<=6<<30,'Actual complete-trial resource peaks')
    p.require(r['initial_states'][0]==r['initial_states'][1] and r['serial_start_states_exact'] and r['actual_counts']==dict(joint=8804,audio=8804,expression=8804,gesture=8804),'Complete paired initial identity and actual calls')
    receipts=r['source_receipts'];p.require(len(receipts)==2 and receipts[0]==receipts[1],'Full saved optimizer receipts identical')
    receipt=receipts[0];params=receipt['parameters']
    p.require(len(params)==len({x['name'] for x in params})==len({x['saved_id'] for x in params})==552 and sum(math.prod(x['shape']) for x in params)==156042224 and all(x['step']==1510 for x in params),'All552 saved Adam parameter identities and original counters')
    p.require(receipt['moment_bytes']==2496675584 and receipt['all_moment_values_lossless'] and receipt['scalar_steps_preserved'] and receipt['source_Adam_hash']==protocol['expected_source_Adam_hash'] and receipt['source_encoder_hash']==p.ENCODER and receipt['Double_Adam_hash']==r['initial_states'][0]['Adam'] and receipt['foreach'] is False,'Actual saved moments and lossless Double conversion')
    p.require(receipt['actual_settings']==dict(lr=.0002,betas=[.9,.999],eps=1e-8,weight_decay=0,amsgrad=False),'Unchanged saved Adam settings')
    counted=[x for x in r['records'] if 'actual_counts' in x]
    stages=['initial_cold_start','initial_self_history','original_only_cold_start','original_only_self_history','final_original_only_cold_start','final_original_only_self_history','original_plus_rollout_cold_start','original_plus_rollout_self_history','final_original_plus_rollout_cold_start','final_original_plus_rollout_self_history']
    p.require([x['stage'] for x in counted]==stages and all(x['actual_counts']==dict.fromkeys(r['actual_counts'],n) for x,n in zip(counted,[800,1000,1,1,800,1000,1601,1801,800,1000])),'Every full field stage exactly accounted')
    steps=[x for x in counted if 'parameter_VJPs' in x];p.require(len(steps)==4 and sum(x['parameter_VJPs'] for x in steps)==6,'Actual four steps and six VJPs')
    for x in steps:
        a=x['apply'];p.require(x['parameter_VJPs']==(1 if x['stage'].startswith('original_only_') else 2) and a['optimizer_step_executed'] and a['B1_committed_once'] and a['clip_max_norm']==.5 and a['clip_foreach'] is False and math.isfinite(a['preclip_L2']) and a['preclip_L2']>0 and 0<a['postclip_L2']<=.5+1e-12,'Real Adam step and single B1 commit after global clip')
    endings={x['stage'][4:]:x for x in r['records'] if x['stage'].startswith('end_')}
    p.require(len(endings)==2 and all(x['initial']==r['initial_states'][0] and x['final']['model']!=x['initial']['model'] and x['final']['Adam']!=x['initial']['Adam'] and x['final']['execution']==x['initial']['execution'] for x in endings.values()),'Actual updated model/Adam with modes and RNG restored')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU-only review')
    rows={x['binding']['path']:x for x in protocol['sources']};leaves={}
    for package in ('datasets','utils'):
        p.require(package not in sys.modules,'Fresh actual leaf namespace');module=types.ModuleType(package);module.__package__=package;module.__path__=[];module.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=module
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
            p.require(name in leaves and target is None,'Bound actual leaves');source=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/source),loader=Loader(),submodule_search_locations=[] if source.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import compute_rollout_objectives
    from assets.experimental_rollout_pair_quality_v1 import compare_case,profile
    from assets.probe_development_sampling_source_cost_v7 import nested_tensor_hash
    material={x['role']:x['binding']['path'] for x in protocol['materials']}
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    p.require(p.snapshot(r['raw_binding']['path'])['binding']==r['raw_binding'],'Actual raw binding')
    with np.load(ROOT/r['raw_binding']['path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    mapping={(x['stage'],x['tag'],x['name']):x['array_key'] for x in r['buffer_layout_mapping']}
    p.require(len(mapping)==len(r['buffer_layout_mapping'])==64 and len(set(mapping.values()))==r['buffer_unique_array_count'],'All actual buffer occurrences')
    arms=('original_only','original_plus_rollout');modes=('cold_start','self_history')
    expected={'initial_cold_start_commit','initial_self_history_commit','initial_self_history_warm','initial_self_history_history'}|{'sample_'+arm+'_'+mode for arm in arms for mode in modes}|{arm+'_'+mode+'_'+key for arm in arms for mode in modes for key in (('commit',) if mode=='cold_start' else ('commit','warm','history'))}|set(mapping.values())
    p.require(set(arrays)==expected and len(arrays)==r['raw_array_count']==16+r['buffer_unique_array_count'] and all(np.isfinite(v).all() for v in arrays.values()),'Complete finite raw outputs/samples/buffers')
    cases=[s['case'] for s in protocol['plan']['arms'][0]['shared']['steps']];metrics={};initial_scalar_reviews=[];cold_checks=[]
    for case in cases:
        mode=case['mode'];ns='logs/e284_original_two_fresh_branch_cold_reference_20261014' if mode=='cold_start' else 'logs/e283_original_two_fresh_branch_self_reference_20261014_r2'
        old=json.loads((ROOT/ns/('worker_cold_result.json' if mode=='cold_start' else 'worker_self_history_result.json')).read_bytes())
        p.require(p.snapshot(old['raw_binding']['path'])['binding']==old['raw_binding'],'Prior reference retained')
        with np.load(ROOT/old['raw_binding']['path'],allow_pickle=False) as z:
            for key in ('commit',) if mode=='cold_start' else ('commit','warm','history'):p.require(arrays['initial_'+mode+'_'+key].tobytes()==z['ordinary_'+key].tobytes(),'Full initial output matches prior E9 bytes')
            if mode=='cold_start':
                for arm in arms:
                    stage=arm+'_'+mode;record=next(x for x in steps if x['stage']==stage);kind='original_combined' if arm=='original_only' else 'total_combined'
                    p.require(arrays['sample_'+stage].tobytes()==z['sample_'+kind].tobytes() and record['gradient_digest']==old['gradient_digests'][kind],'First actual update direction reproduces validated initial direction')
                    for row in old['buffer_layout']:
                        for tag,prior in [('B0','B0'),('B1','combined_B1')]:p.require(arrays[mapping[stage,tag,row['name']]].tobytes()==z['buffer_'+prior+'_'+row['name']].tobytes(),'Cold full buffer prior parity')
                    cold_checks.append(dict(stage=stage,full_gradient_digest=record['gradient_digest'],raw_samples=4416,initial_full_buffers_exact=True))
        start,stop=case['score_relative_frames']
        for label in ('initial',)+arms:
            pred=arrays[label+'_'+mode+'_commit'];p.require(pred.shape==(1,stop-start,192) and pred.dtype==np.float64,'Full native committed output shape/dtype')
            extras={}
            if mode=='self_history':
                warm=arrays[label+'_'+mode+'_warm'];history=arrays[label+'_'+mode+'_history']
                p.require(warm.shape==(1,34,192) and history.shape==(1,20,192) and history.tobytes()==warm[:,10:30].copy().tobytes(),'Actual graph-free warmup supplies own history')
                extras=dict(prediction_history=torch.from_numpy(history),target_history=torch.from_numpy(bank['gt_normalized'][0,10:30]).unsqueeze(0).double())
            objective=compute_rollout_objectives(torch.from_numpy(pred),torch.from_numpy(bank['gt_normalized'][0,start:stop]).unsqueeze(0).double(),unit_kind=mode,dt=1/15,mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'],amplitude_block_frames=10,**extras)
            metrics[label,mode]=objective['metrics']
            if label=='initial':
                p.require(objective['support']==old['objective_support'],'Original full objective supports')
                for name,value in objective['losses'].items():
                    CPU=float(value);p.require(np.isclose(CPU,old['losses'][name],rtol=1e-10,atol=1e-6),'Initial CPU objective replay');initial_scalar_reviews.append(dict(mode=mode,component=name,CPU=CPU,prior_GPU=old['losses'][name]))
    for arm in arms:
        names=[n for s,t,n in mapping if s==arm+'_cold_start' and t=='B0'];p.require(len(names)==8,'Full buffer names')
        for name in names:
            cold0=arrays[mapping[arm+'_cold_start','B0',name]];cold1=arrays[mapping[arm+'_cold_start','B1',name]];self0=arrays[mapping[arm+'_self_history','B0',name]];self1=arrays[mapping[arm+'_self_history','B1',name]]
            p.require(cold1.shape==self0.shape and cold1.dtype==self0.dtype and cold1.tobytes()==self0.tobytes(),'Previous committed B1 feeds second B0')
            if name.endswith('num_batches_tracked'):p.require(int(cold1)-int(cold0)==1 and int(self1)-int(self0)==1 and int(self1)-int(cold0)==2,'Exactly two real BN counter increments')
        for mode in modes:p.require(arrays['sample_'+arm+'_'+mode].shape==(4416,) and arrays['sample_'+arm+'_'+mode].dtype==np.float64,'Complete fixed actual gradient samples')
    weight_reviews=[]
    for arm in arms:
        path=p.NS+'/'+arm+'_weights.pt';binding=p.snapshot(path)['binding'];saved=torch.load(str(ROOT/path),map_location='cpu',mmap=True,weights_only=True);state=saved['encoder']
        p.require(set(saved)=={'encoder','optimizer_updates','config_precision','source_checkpoint'} and saved['optimizer_updates']==2 and saved['config_precision']=='experimental_float64' and saved['source_checkpoint']==material['checkpoint'],'Inference-only two-update weight metadata')
        p.require(len(state)==560 and all(torch.isfinite(v).all() and (v.dtype==torch.float64 if v.is_floating_point() else v.dtype==torch.int64) for v in state.values()),'All saved full tensors finite with isolated precision')
        h=nested_tensor_hash(state,torch);p.require(h==endings[arm]['final']['model'],'CPU full saved model content digest')
        for s,t,n in mapping:
            if s==arm+'_self_history' and t=='B1':
                a=arrays[mapping[s,t,n]];b=state[n].numpy();p.require(a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),'Final inference weight buffers are committed second B1')
        weight_reviews.append(dict(arm=arm,binding=binding,full_model_content_hash=h,all560_tensors_finite=True,final_buffers_exact=True,optimizer_state_NOT_exported=True));del saved,state;gc.collect()
    quality=[]
    for mode in modes:
        CPU=compare_case(metrics['original_only',mode],metrics['original_plus_rollout',mode]);GPU=r['quality_comparisons'][mode];a=profile(metrics['original_only',mode]);b=profile(metrics['original_plus_rollout',mode]);max_abs=0
        p.require(CPU['profile_metric_count']==GPU['profile_metric_count']==(173 if mode=='cold_start' else 157) and GPU['comparison_tolerance']==CPU['comparison_tolerance']==0,'Frozen complete quality screen')
        for row in GPU['rows']:
            for label,v in [('baseline',a[row['metric']]),('candidate',b[row['metric']])]:
                max_abs=max(max_abs,abs(v-row[label]));p.require(np.isclose(v,row[label],rtol=1e-9,atol=1e-9),'Every final CPU physical profile scalar matches GPU numerically')
        def selected(label):
            m=metrics[label,mode];return dict(pose_angle_RMS_degrees=math.sqrt(m['component_mse']['gesture_pose']['full']['all'])*180/math.pi,face_coefficient_RMSE=math.sqrt(m['component_mse']['face_reconstruction']['full']['face']),gesture_jerk_MSE=m['component_mse']['gesture_jerk']['full']['all'],face_jerk_MSE=m['component_mse']['face_jerk']['full']['face'],physical_activity=m['full_unit_amplitude'])
        quality.append(dict(mode=mode,CPU_screen=CPU,GPU_screen_status=GPU['status'],GPU_regression_count=GPU['regression_count'],CPU_GPU_rule_classification_exact=CPU['status']==GPU['status'] and CPU['regression_count']==GPU['regression_count'],CPU_GPU_profile_max_abs_difference=max_abs,initial=selected('initial'),baseline=selected('original_only'),candidate=selected('original_plus_rollout')))
    p.require(not torch.cuda.is_initialized() and 'models' not in sys.modules,'No model or CUDA in author CPU review')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    review=dict(status='AUTHOR_REVIEW_COMPLETE_REAL_FOUR_UPDATE_PAIRED_TRIAL',source_binding=p.snapshot('assets/audit_e287_local_pair_trial_v1.py')['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],actual_outcome_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],raw_binding=r['raw_binding'],worker_exit_observation=exit_observation,optimizer_updates=4,expected_final_Adam_counter=1512,final_counter_basis='Real worker checks all counters1512; optimizer maps not exported or independently recomputed',actual_counts=r['actual_counts'],parameter_VJPs=6,full_gradient_maps_NOT_exported=True,raw_array_count=len(arrays),buffer_mapped_occurrences=64,buffer_unique_arrays=r['buffer_unique_array_count'],cold_direction_reviews=cold_checks,actual_step_records=steps,serial_start_states_exact=True,CPU_complete_buffer_transition_review=True,CPU_initial_objectives=initial_scalar_reviews,CPU_full_inference_weights=weight_reviews,quality_cases=quality,quality='NOT_EVALUATED',original_float32_gate='0/2 unchanged',no_automatic_extension=True,independent_review=False,review_scope='Author CPU replay of all six actual output units and physical quality profiles, all buffer transitions, samples and full saved inference states. No independent complete GPU gradient/Adam replay; two overlapping units from one seen Scott clip and one seed do not estimate generalization.')
    out=ROOT/'logs/e287_local_pair_trial_review_20261014';out.mkdir(exist_ok=True);target=out/'author_review_v1.json'
    with target.open('x',encoding='utf8') as f:json.dump(review,f,ensure_ascii=False,sort_keys=True,separators=(',',':'));f.write('\n')
    print(json.dumps(dict(status=review['status'],binding=p.snapshot(target.relative_to(ROOT).as_posix())['binding'],quality=[dict(mode=x['mode'],GPU=x['GPU_screen_status'],CPU=x['CPU_screen']['status'],regressions=x['GPU_regression_count']) for x in quality]),ensure_ascii=False))

if __name__=='__main__':main()
