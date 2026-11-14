# -*- coding: utf-8 -*-
"""CPU real-objective/raw metric author review; no eight-component parameter oracle."""
from pathlib import Path
import importlib,importlib.abc,importlib.util,json,math,sys,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e282_original_two_branch_self_history_cost_v1 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live


def main():
    source=p.snapshot('assets/audit_e282_original_two_branch_self_history_cost_v1.py');protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json');r=p.load('worker_self_history_result.json')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    p.require(o['status']=='PASS_ONE_REAL_ORIGINAL_TWO_BRANCH_SELF_HISTORY_COMBINED_COST' and not o['errors'] and len(o['results'])==1 and r['status']=='PASS_REAL_ORIGINAL_TWO_BRANCH_SELF_HISTORY_COMBINED_COST','Actual full live cost computation complete')
    parent=o['results'][0];c=o['owned_cleanup']
    p.require(c['job_empty'] and c['job_close']['closed'] and not c['failure_facts'] and parent['parent_popen_close']['physical_handle_closed'] and parent['parent_popen_close']['primary_failure'] is None,'Original native resources empty and physically closed')
    exit_observation=not_live(r)
    p.require(r['state_hash_before']==r['state_hash_after']==protocol['derived_float64_encoder_sha256'] and r['roundtrip_encoder_hash']==p.ENCODER and r['all_original_state_and_RNG_modes_restored'],'Actual full double/source state and mode/RNG restored')
    p.require(p.snapshot(r['raw_binding']['path'])['binding']==r['raw_binding'],'Complete actual raw array identity')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU author review no CUDA')
    # Real project leaf loading without side-effectful package initializers.
    rows={x['binding']['path']:x for x in protocol['sources']};leaves={}
    for package in ('models','datasets','utils','trainers'):
        p.require(package not in sys.modules,'Fresh real project namespace');module=types.ModuleType(package);module.__path__=[];module.__package__=package
        module.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=module
    for path in rows:
        if path.split('/')[0] in ('models','datasets','utils','trainers') and path.endswith('.py'):
            name=path[:-3].replace('/','.')
            if name.endswith('.__init__'):name=name[:-9]
            leaves[name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,module):
            path=leaves[module.__name__];p.verify(rows[path]);module.__file__=str(ROOT/path)
            exec(compile((ROOT/path).read_bytes(),module.__file__,'exec',dont_inherit=True),module.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('models','datasets','utils','trainers'):return None
            p.require(name in leaves and target is None,'Bound actual leaves only');source=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/source),loader=Loader(),submodule_search_locations=[] if source.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import compute_rollout_objectives,COMPONENTS
    material={x['role']:x['binding']['path'] for x in protocol['materials']}
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/r['raw_binding']['path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    p.require(set(arrays)==({'ordinary_full_commit','checkpoint_full_commit','joint_gradient_samples','true_target','trace_ordinary','trace_checkpoint','trace_joint_backward','true_history','ordinary_warm','checkpoint_warm','ordinary_prediction_history','checkpoint_prediction_history','grad_trace_ordinary','grad_trace_checkpoint','grad_trace_joint_backward','prefix_grad_trace_checkpoint','prefix_grad_trace_joint_backward','known_trace_checkpoint','known_trace_joint_backward'}|{'CFM_prediction','CFM_target','CFM_flow_time','CFM_prefix_gt','CFM_prefix_mask','original_gradient_samples','total_gradient_samples'}|{stem+x['name'] for stem in ('buffer_B0_','buffer_B1_') for x in r['buffer_layout']}) and all(np.isfinite(v).all() for v in arrays.values()),'All actual originalCFM/fullhistory/gradient/buffer arrays complete')
    a,b=arrays['ordinary_full_commit'],arrays['checkpoint_full_commit']
    p.require(a.dtype==b.dtype==np.float64 and a.shape==b.shape==(1,40,192) and a.tobytes()==b.tobytes(),'Full real40 ordinary/checkpoint byte identity')
    p.require(arrays['true_target'].dtype==np.float32 and np.array_equal(arrays['true_target'],bank['gt_normalized'][0,30:70]),'All actual true target identity')
    result=compute_rollout_objectives(torch.from_numpy(b),torch.from_numpy(arrays['true_target']).unsqueeze(0).double(),unit_kind='self_history',dt=1/15,prediction_history=torch.from_numpy(arrays['checkpoint_prediction_history']),target_history=torch.from_numpy(arrays['true_history']).unsqueeze(0).double(),
        mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'],amplitude_block_frames=10)
    scalar_review=[]
    for name in COMPONENTS:
        cpu=float(result['losses'][name]);actual=r['losses'][name]
        p.require(np.isclose(cpu,actual,rtol=1e-10,atol=1e-6),'Actual full GPU/CPU scalar contract: '+name)
        scalar_review.append(dict(component=name,CPU=cpu,GPU=actual,abs_diff=abs(cpu-actual)))
    p.require(result['support']==r['objective_support'],'All full/seam/interior original objective endpoints/counts')
    p.require(np.isclose(sum(r['losses'][name]*.125 for name in COMPONENTS),r['joint_loss'],rtol=1e-15,atol=1e-10),'Original fixed0.125 live scalar summation')
    for key,shape,dtype in [('ordinary_warm',(1,34,192),np.float64),('checkpoint_warm',(1,34,192),np.float64),('ordinary_prediction_history',(1,20,192),np.float64),('checkpoint_prediction_history',(1,20,192),np.float64),('true_history',(20,192),np.float32)]:
        p.require(arrays[key].shape==shape and arrays[key].dtype==dtype,'Actual complete history identity: '+key)
    p.require(np.array_equal(arrays['true_history'],bank['gt_normalized'][0,10:30]),'Original true20 entry history bank identity')
    p.require(arrays['ordinary_warm'].tobytes()==arrays['checkpoint_warm'].tobytes() and arrays['ordinary_prediction_history'].tobytes()==arrays['checkpoint_prediction_history'].tobytes() and arrays['checkpoint_prediction_history'].tobytes()==arrays['checkpoint_warm'][:,10:30].copy().tobytes(),'Actual full detached warm and entry20 paired bytes')
    for key,n in [('trace_ordinary',1000),('trace_checkpoint',1000),('trace_joint_backward',800)]:p.require(arrays[key].shape==(n,) and arrays[key].dtype==np.float32,'All actual warm/active model times')
    p.require(np.array_equal(arrays['trace_ordinary'],arrays['trace_checkpoint']) and np.array_equal(arrays['trace_joint_backward'],arrays['trace_checkpoint'][200:][::-1]),'Complete paired schedule and active-only reverse replay')
    expected={'grad_trace_ordinary':[False]*1000,'grad_trace_checkpoint':[False]*200+[True]*800,'grad_trace_joint_backward':[True]*800,'prefix_grad_trace_checkpoint':[False]*400+[True]*600,'prefix_grad_trace_joint_backward':[True]*600+[False]*200,'known_trace_checkpoint':[0]*200+[20]*800,'known_trace_joint_backward':[20]*800}
    for key,values in expected.items():
        dtype=np.int64 if key.startswith('known') else np.bool_
        p.require(arrays[key].dtype==dtype and arrays[key].shape==(len(values),) and np.array_equal(arrays[key],np.asarray(values,dtype=dtype)),'Complete actual history/gradient/mask trace: '+key)
    p.require(r['history_contract']==dict(warm34_detached=True,entry20_equals_warm10_30=True,internal_history_grad_full=True,backward_warm_calls=0,initial_warm_calls_each=200),'Exact original graph-outside warm / internal fullgrad contract')
    p.require(len(r['records'])==4 and all(x['actual_counts']==dict(joint=n,audio=n,expression=n,gesture=n) for x,n in zip(r['records'],[1000,1,1000,800])),'Actual warm+active stage call counts')
    p.require(r['actual_counts']==dict(joint=2801,audio=2801,expression=2801,gesture=2801) and len(r['timefeature_counts'])==3 and all(x==2801 for x in r['timefeature_counts'].values()),'All actual2801 field/module/timefeature calls')
    metrics=r['per_parameter_metrics'];layout=r['sample_layout'];p.require(len(metrics)==len(layout)==len({x['name'] for x in metrics})==552,'Full parameter/name/sample coverage')
    offset=total=nonzero=0;norm=0.
    for m,l in zip(metrics,layout):
        n=int(np.prod(m['shape']));inds=sorted(set(k*(n-1)//7 for k in range(8)))
        p.require(l==dict(name=m['name'],start=offset,count=len(inds),indices=inds) and m['coordinates']==n and not m['gradient_None'],'Actual fixed coordinates and full metric coverage')
        p.require(0<=m['nonzero']<=n and math.isfinite(m['L2']) and m['L2']>=0 and math.isfinite(m['max_abs']) and m['max_abs']>=0,'Finite actual gradient metrics')
        sample=arrays['joint_gradient_samples'][offset:offset+len(inds)];p.require(len(sample)==len(inds) and float(np.abs(sample).max())<=m['max_abs'],'All fixed raw gradient samples consistent with full metric')
        if m['nonzero']==0:p.require(not np.count_nonzero(sample) and m['L2']==0 and m['max_abs']==0,'Zero gradient metrics/samples')
        total+=n;offset+=len(inds);nonzero+=m['nonzero']>0;norm+=m['L2']**2
    p.require(total==r['parameter_coordinates']==156042224 and nonzero==r['nonzero_parameter_tensors'] and norm**.5==r['total_gradient_L2'],'Complete coordinate/norm aggregates reproduced')
    p.require(arrays['joint_gradient_samples'].shape==(offset,) and arrays['joint_gradient_samples'].dtype==np.float64 and offset==4416,'All actual4416 full parameter sample values')
    # All three actual full-map metric sets; fixed raw sums are arithmetic checks, not fresh reference VJPs.
    metric_summary={}
    for stage,rows,key,norm_key in [('original_total',r['original_parameter_metrics'],'original_gradient_samples','total_gradient_L2_original'),('rollout_weighted',r['per_parameter_metrics'],'joint_gradient_samples','total_gradient_L2'),('total',r['total_parameter_metrics'],'total_gradient_samples','total_gradient_L2_total')]:
        p.require(len(rows)==552 and arrays[key].shape==(4416,) and arrays[key].dtype==np.float64,'All complete original/weighted/total samples and metrics')
        count=off=nonzero_rows=0;n2=0.
        for m,l in zip(rows,layout):
            n=int(np.prod(m['shape']));p.require(m['name']==l['name'] and m['coordinates']==n and not m['gradient_None'] and 0<=m['nonzero']<=n and math.isfinite(m['L2']) and m['L2']>=0 and math.isfinite(m['max_abs']) and m['max_abs']>=0,'Actual full3 gradient topology/metric coverage')
            sample=arrays[key][l['start']:l['start']+l['count']];p.require(len(sample)==l['count'] and float(np.abs(sample).max())<=m['max_abs'],'All actual raw samples consistent with complete gradient metrics')
            if m['nonzero']==0:p.require(not np.count_nonzero(sample) and m['L2']==m['max_abs']==0,'Zero full metric/samples consistent')
            count+=n;off+=l['count'];nonzero_rows+=m['nonzero']>0;n2+=m['L2']**2
        p.require(count==156042224 and off==4416 and n2**.5==r[norm_key],'All full3 coordinate/norm aggregates reproduced')
        metric_summary[stage]=dict(parameter_tensors=552,coordinates=count,nonzero_parameters=nonzero_rows,L2=n2**.5)
    p.require(np.array_equal(arrays['original_gradient_samples']+arrays['joint_gradient_samples'],arrays['total_gradient_samples']),'All4416 actual total samples exactly reconstructed from original+weighted raw values')
    old_CFM=protocol['original_CFM_previous_raw_binding'];p.require(p.snapshot(old_CFM['path'])['binding']==old_CFM,'Original CFM reference raw binding preserved')
    with np.load(ROOT/old_CFM['path'],allow_pickle=False) as old:
        for key in ('prediction','target','flow_time','prefix_gt','prefix_mask'):p.require(arrays['CFM_'+key].shape==old['eager_'+key].shape and arrays['CFM_'+key].dtype==old['eager_'+key].dtype and arrays['CFM_'+key].tobytes()==old['eager_'+key].tobytes(),'All actual originalCFM raw bytes reproduce E277: '+key)
        p.require(arrays['original_gradient_samples'].tobytes()==old['sample_eager'].tobytes(),'All4416 original CFM gradient raw samples reproduce E277')
    p.require(arrays['CFM_prediction'].shape==arrays['CFM_target'].shape==(4,34,192) and arrays['CFM_prediction'].dtype==np.float64 and arrays['CFM_target'].dtype==np.float32 and arrays['CFM_flow_time'].dtype==np.float32 and arrays['CFM_flow_time'].shape==(4,), 'Actual original mixed precision fullCFM field inputs')
    mask=arrays['CFM_prefix_mask'].all(-1);known=mask.sum(1);p.require(arrays['CFM_prefix_mask'].dtype==np.bool_ and known.tolist()==r['original_CFM_known_frames']==[20,0,0,20],'Original actual20/0 mixed prefix policy')
    errors=(arrays['CFM_prediction']-arrays['CFM_target'])**2;free=(~mask).astype(np.float64);main=1000*float(((errors.mean(-1)*free).sum(1)/free.sum(1)).mean())
    terms=r['original_CFM_terms'];p.require(terms==protocol['original_CFM_previous_terms'] and len(terms)==10 and all(math.isfinite(v) for v in terms.values()) and np.isclose(main,terms['loss_model_pred'],rtol=1e-14,atol=1e-10) and np.isclose(sum(v for k,v in terms.items() if k!='final_loss'),terms['final_loss'],rtol=1e-14,atol=1e-10),'Actual fullCFM main loss reconstructed, all9 terms/total replay exact')
    changes=[]
    p.require(len({x['name'] for x in r['buffer_layout']})==len(r['buffer_layout']),'Complete unique buffer payload layout')
    for item in r['buffer_layout']:
        name=item['name'];v0=arrays['buffer_B0_'+name];v1=arrays['buffer_B1_'+name];dtype=np.float64 if item['dtype']=='torch.float64' else np.int64
        p.require(v0.shape==v1.shape==tuple(item['shape']) and v0.dtype==v1.dtype==dtype,'All complete B0/B1 buffer identity')
        if not np.array_equal(v0,v1):changes.append(dict(name=name,max_abs_change=float(np.abs(v1-v0).max()),counter_increment=int((v1-v0).item()) if name.endswith('num_batches_tracked') else None))
    p.require(changes==r['BN_changes']==protocol['original_CFM_previous_BN_changes'] and any(x['counter_increment']==1 for x in changes) and all(x['counter_increment']==1 for x in changes if x['counter_increment'] is not None),'Raw complete actual B1 BN changes and counter1 reproduced')
    # Same original hash implementation on CPU arrays reconstructed as real tensors.
    from assets import probe_development_sampling_source_cost_v7 as hasher
    for tag,key in [('B0','B0_hash'),('B1','B1_hash')]:p.require(hasher.nested_tensor_hash({x['name']:torch.from_numpy(arrays['buffer_'+tag+'_'+x['name']].copy()) for x in r['buffer_layout']},torch)==r[key],'Full raw '+tag+' content hash recomputed on CPU')
    p.require(r['B0_hash']!=r['B1_hash'] and r['B0_restored_before_rollout'] and r['original_train_graph_released_before_B0_restore'] and r['complete_execution_hash_restored'] and r['parameter_VJPs']==2 and r['full_two_fresh_branch_reference_NOT_EVALUATED'],'Original train graph lifecycle, full RNG/modes restore and limited2VJP scope')
    old_live=protocol['previous_full_live_output_binding'];p.require(p.snapshot(old_live['path'])['binding']==old_live and r['gradient_digest']==protocol['previous_joint_digest'],'Prior full live raw and fullweighted digest exact')
    with np.load(ROOT/old_live['path'],allow_pickle=False) as old:
        for key in ('ordinary_full_commit','checkpoint_full_commit','ordinary_warm','checkpoint_warm','ordinary_prediction_history','checkpoint_prediction_history','true_target','true_history'):p.require(arrays[key].tobytes()==old[key].tobytes(),'All original B0-restored live outputs and histories reproduce E281')
    descriptor=o['owner_descriptor'];request=p.load('request_self_history.json');p.require(descriptor==request['descriptor'] and descriptor['wall_seconds']==protocol['owner_seconds']==600 and request['case_deadline_tick']==min(descriptor['owner_deadline_tick'],request['case_start_sample']['tick']+480*request['case_start_sample']['frequency_hz']),'Actual original fixed600/480 QPC deadline unchanged')
    p.require(r['generated_new_true_full_unit'] and r['all8_live_losses_evaluated'] and r['full_live_history_gradients_required_and_present'] and r['weighted_vs8_parameter_reference_NOT_EVALUATED'],'Fresh full live unit; no eight-component equivalence promotion')
    p.require(not torch.cuda.is_initialized(),'Review stayed CPU only')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    review=dict(status='AUTHOR_REVIEW_PASS_REAL_ORIGINAL_TWO_BRANCH_SELF_HISTORY_COMBINED_COST',independent_review=False,source_binding=source['binding'],
        actual_outcome_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],
        raw_array_count=len(arrays),CPU_actual_full_objective_recompute=scalar_review,full_parameter_metric_rows=552,full_parameter_coordinates=total,
        fixed_raw_gradient_values=13248,three_gradient_metric_summaries=metric_summary,raw_total_sample_sum_exact=True,CPU_raw_CFM_main_loss=main,complete_B0_B1_raw_buffers_reviewed=len(r['buffer_layout']),original_train_graph_released_before_B0_restore=True,gradient_total_L2=norm**.5,nonzero_parameters=nonzero,worker_exit_observation=exit_observation,
        review_scope='Actual CFM main loss/raw allB0/B1 buffers and three full gradient metrics/fixed13,248 samples; other8 CFM auxiliary terms replayed from original trainer/E277, not independently reconstructed. Real complete40 plus separate20 history input/scalars/support reconstructed on CPU by author; complete gradient metrics and fixed raw samples, full156M raw parameter map not exported or independently recomputed',
        actual_history_trace_review=True,graph_outside_warm_backward_calls=0,internal_history_gradient='full',
        original_full_four_window_gate='0/2 unchanged',weighted_vs8_parameter_reference_NOT_EVALUATED=True,optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED')
    print(json.dumps(dict(status=review['status'],binding=p.save('author_review_v1.json',review)),ensure_ascii=False))


if __name__=='__main__':main()
