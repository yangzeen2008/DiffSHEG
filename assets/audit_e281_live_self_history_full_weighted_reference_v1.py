# -*- coding: utf-8 -*-
"""CPU author review of true full cold live weighted reference; all metrics and raw fixed samples."""
from pathlib import Path
import importlib,importlib.abc,importlib.util,json,math,sys,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e281_live_self_history_full_weighted_reference_v1 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live


def main():
    source=p.snapshot('assets/audit_e281_live_self_history_full_weighted_reference_v1.py');protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json');r=p.load('worker_self_history_result.json')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    p.require(o['status']=='COMPLETE_ONE_REAL_FULL_SELF_HISTORY_LIVE_WEIGHTED_REFERENCE' and not o['errors'] and len(o['results'])==1 and r['status']=='COMPLETE_REAL_FULL_SELF_HISTORY_LIVE_WEIGHTED_REFERENCE','Actual full live weighted reference computation complete')
    parent=o['results'][0];c=o['owned_cleanup']
    p.require(c['job_empty'] and c['job_close']['closed'] and not c['failure_facts'] and parent['parent_popen_close']['physical_handle_closed'] and parent['parent_popen_close']['primary_failure'] is None,'Original native resources empty and physically closed')
    descriptor=o['owner_descriptor'];request=p.load('request_self_history.json')
    p.require(descriptor==request['descriptor'] and descriptor['wall_seconds']==protocol['owner_seconds']==1200 and descriptor['schema']=='development_sampling_owned_qpc_clock_e279_1200_v1','Actual fixed original1200 QPC descriptor')
    p.require(request['case_deadline_tick']==min(descriptor['owner_deadline_tick'],request['case_start_sample']['tick']+protocol['worker_seconds']*request['case_start_sample']['frequency_hz']) and protocol['worker_seconds']==1080 and protocol['watchdog_seconds']==1105,'Actual original fixed worker deadline, never renewed')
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
    expected={'ordinary_full_commit','checkpoint_full_commit','true_target','true_history','ordinary_warm','checkpoint_warm','ordinary_prediction_history','checkpoint_prediction_history'}|{'trace_'+n for n in ['ordinary','checkpoint']+protocol['VJP_order']}|{'sample_'+n for n in protocol['VJP_order']+['reference']}
    expected|={stem+n for stem in ('grad_trace_','prefix_grad_trace_','known_trace_') for n in ['ordinary','checkpoint']+protocol['VJP_order']}
    p.require(set(arrays)==expected and len(arrays)==62 and all(np.isfinite(v).all() for v in arrays.values()),'All62 raw finite arrays complete')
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
    order=protocol['VJP_order'];p.require(order==['joint']+list(COMPONENTS) and protocol['coefficient']==.125,'Original8 live order/fixed engineering coefficient')
    for key,shape,dtype in [('ordinary_warm',(1,34,192),np.float64),('checkpoint_warm',(1,34,192),np.float64),('ordinary_prediction_history',(1,20,192),np.float64),('checkpoint_prediction_history',(1,20,192),np.float64),('true_history',(20,192),np.float32)]:
        p.require(arrays[key].shape==shape and arrays[key].dtype==dtype,'Actual complete history identity: '+key)
    p.require(np.array_equal(arrays['true_history'],bank['gt_normalized'][0,10:30]),'Original true20 entry history bank identity')
    p.require(arrays['ordinary_warm'].tobytes()==arrays['checkpoint_warm'].tobytes() and arrays['ordinary_prediction_history'].tobytes()==arrays['checkpoint_prediction_history'].tobytes() and arrays['checkpoint_prediction_history'].tobytes()==arrays['checkpoint_warm'][:,10:30].copy().tobytes(),'Actual full detached warm and entry20 paired bytes')
    for label in ['ordinary','checkpoint']+order:
        n=1000 if label in ['ordinary','checkpoint'] else 800
        p.require(arrays['trace_'+label].shape==(n,) and arrays['trace_'+label].dtype==np.float32,'Every actual warm/active model timepoint')
        expected_grad=[False]*1000 if label=='ordinary' else [False]*200+[True]*800 if label=='checkpoint' else [True]*800
        expected_prefix=[False]*1000 if label=='ordinary' else [False]*400+[True]*600 if label=='checkpoint' else [True]*600+[False]*200
        expected_known=[0]*200+[20]*800 if n==1000 else [20]*800
        for stem,values,dtype in [('grad_trace_',expected_grad,np.bool_),('prefix_grad_trace_',expected_prefix,np.bool_),('known_trace_',expected_known,np.int64)]:
            value=arrays[stem+label];p.require(value.shape==(n,) and value.dtype==dtype and np.array_equal(value,np.asarray(values,dtype=dtype)),'Actual complete warm/active history gradient/mask: '+stem+label)
    p.require(r['history_contract']==protocol['history_contract']==dict(warm34_detached=True,entry20_equals_warm10_30=True,internal_history_grad_full=True,backward_warm_calls=0,initial_warm_calls_each=200),'Exact original warm outsidegraph and all9 internal history gradient contract')
    p.require(np.array_equal(arrays['trace_ordinary'],arrays['trace_checkpoint']) and all(np.array_equal(arrays['trace_'+n],arrays['trace_checkpoint'][200:][::-1]) for n in order),'All complete nine active-only live replays and paired schedule')
    p.require(len(r['records'])==11 and all(x['actual_counts']==dict(joint=n,audio=n,expression=n,gesture=n) for x,n in zip(r['records'],[1000,1000]+[800]*9)),'All11 actual stage counts')
    p.require(r['actual_counts']==dict(joint=9200,audio=9200,expression=9200,gesture=9200) and len(r['timefeature_counts'])==3 and all(x==9200 for x in r['timefeature_counts'].values()),'All9200 field/module/timefeature calls')
    metrics=r['per_parameter_comparisons'];layout=r['sample_metadata'];p.require(len(metrics)==len(layout)==len({x['name'] for x in metrics})==552,'All actual parameter/name/sample coverage')
    offset=total=sample_over=0
    for m,l in zip(metrics,layout):
        n=int(np.prod(m['shape']));inds=sorted(set(k*(n-1)//7 for k in range(8)))
        p.require(l==dict(name=m['name'],shape=m['shape'],start=offset,count=len(inds),indices=inds) and m['coordinates']==n and not m['joint_None'] and not m['reference_None'],'All fixed sample coordinates and full metric coverage')
        p.require(0<=m['over_tolerance']<=m['different_coordinates']<=n and 0<=m['joint_nonzero']<=n and 0<=m['reference_nonzero']<=n,'Full metric counts valid')
        for key in ('joint_L2','reference_L2','diff_L2','max_abs_diff'):p.require(math.isfinite(m[key]) and m[key]>=0,'Finite complete metric')
        p.require(math.isfinite(m['dot_product']),'Finite actual crossproduct')
        for e in m['first_failures']:
            p.require(0<=e['flat_index']<n and e['abs_diff']==abs(e['joint']-e['reference'])>e['allowed'] and e['allowed']==protocol['gradient_atol']+protocol['gradient_rtol']*abs(e['reference']),'Saved full-map exceedance arithmetic')
        sl=slice(offset,offset+len(inds));raw_sum=arrays['sample_'+COMPONENTS[0]][sl].copy()*.125
        for name in COMPONENTS[1:]:raw_sum+=arrays['sample_'+name][sl]*.125
        sr=arrays['sample_reference'][sl];sj=arrays['sample_joint'][sl]
        p.require(np.array_equal(raw_sum,sr),'Every reference sample independently rebuilt from raw8 unweighted values')
        error=np.abs(sj-sr);bad=int(np.count_nonzero(error>protocol['gradient_atol']+protocol['gradient_rtol']*np.abs(sr)))
        p.require(bad<=m['over_tolerance'] and float(error.max())<=m['max_abs_diff'],'Every actual sampled joint/reference difference consistent with whole-map metric')
        total+=n;offset+=len(inds);sample_over+=bad
    jnorm=sum(x['joint_L2']**2 for x in metrics)**.5;rnorm=sum(x['reference_L2']**2 for x in metrics)**.5;dnorm=sum(x['diff_L2']**2 for x in metrics)**.5;dot=sum(x['dot_product'] for x in metrics)
    summary=dict(parameter_tensors=552,parameter_coordinates=total,over_tolerance_coordinates=sum(x['over_tolerance'] for x in metrics),over_tolerance_parameters=sum(x['over_tolerance']>0 for x in metrics),
        different_coordinates=sum(x['different_coordinates'] for x in metrics),topology_failures=0,max_abs_diff=max(x['max_abs_diff'] for x in metrics),
        joint_L2=jnorm,reference_L2=rnorm,difference_L2=dnorm,dot_product=dot,cosine=None if jnorm*rnorm==0 else dot/(jnorm*rnorm),relative_difference_L2=None if rnorm==0 else dnorm/rnorm)
    p.require(summary==r['comparison_summary'] and total==156042224 and r['equivalence_matches']==(summary['over_tolerance_coordinates']==0),'All full156M metrics and actual numerical outcome derived')
    p.require(all(arrays['sample_'+n].shape==(offset,) and arrays['sample_'+n].dtype==np.float64 for n in order+['reference']) and offset==4416,'All10 actual raw gradient sample vectors complete')
    p.require([x['component'] for x in r['component_presence']]==list(COMPONENTS) and all(x['connected']==552 and x['gradient_digest']==r['gradient_digests'][x['component']] for x in r['component_presence']),'All actual unweighted component topology/digest records')
    p.require(r['gradient_digests']['joint']==protocol['previous_joint_digest'],'Full actual joint digest reproduces E280')
    p.require(p.snapshot(protocol['previous_full_live_output_binding']['path'])['binding']==protocol['previous_full_live_output_binding'],'Exact old full output binding')
    with np.load(ROOT/protocol['previous_full_live_output_binding']['path'],allow_pickle=False) as old:
        p.require(a.tobytes()==old['ordinary_full_commit'].tobytes() and b.tobytes()==old['checkpoint_full_commit'].tobytes(),'All40 actual forward bytes reproduce E280')
    with np.load(ROOT/protocol['previous_full_live_output_binding']['path'],allow_pickle=False) as old:
        for key in ('ordinary_warm','checkpoint_warm','ordinary_prediction_history','checkpoint_prediction_history','true_target','true_history'):p.require(arrays[key].tobytes()==old[key].tobytes(),'Actual complete E280 history/raw byte identity: '+key)
    p.require(r['generated_new_true_full_unit'] and r['all8_live_losses_evaluated'] and r['full_live_history_gradients_required_and_present'] and r['archive_cotangents_not_used'],'Fresh true full live scalar review, no archived seeds')
    p.require(not torch.cuda.is_initialized(),'Review stayed CPU only')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    review=dict(status='AUTHOR_REVIEW_COMPLETE_TRUE_FULL_SELF_HISTORY_LIVE_WEIGHTED_REFERENCE',independent_review=False,source_binding=source['binding'],
        actual_outcome_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],
        raw_array_count=62,CPU_actual_full_objective_recompute=scalar_review,comparison_summary=summary,equivalence_matches=r['equivalence_matches'],
        sample_coordinate_count=4416,total_raw_gradient_values=44160,sample_exceedances=sample_over,raw8_sample_reference_exact=True,worker_exit_observation=exit_observation,
        review_scope='Actual full40 plus separate20 history objective/scalars/support CPU reconstructed; complete156M metrics and fixed44,160 raw gradient values/8-way sample sum verified; full156M parameter maps not exported or independently recomputed',
        fixed_original1200_QPC_and1080_worker_deadline_review=True,actual_all9_history_trace_review=True,graph_outside_warm_backward_calls=0,internal_history_gradient='full',
        original_float32_full_four_window_gate='0/2 unchanged',new_float64_reference_case='self_history only',self_history_not_executed=False,
        optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED')
    print(json.dumps(dict(status=review['status'],binding=p.save('author_review_v1.json',review)),ensure_ascii=False))


if __name__=='__main__':main()
