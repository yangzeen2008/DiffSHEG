# -*- coding: utf-8 -*-
"""CPU real-objective/raw metric author review; no eight-component parameter oracle."""
from pathlib import Path
import importlib,importlib.abc,importlib.util,json,math,sys,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e283_original_two_fresh_branch_self_reference_r2 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live


def main():
    source=p.snapshot('assets/audit_e283_original_two_fresh_branch_self_reference_r2.py');protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json');r=p.load('worker_self_history_result.json')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    p.require(o['status']=='COMPLETE_ONE_REAL_ORIGINAL_TWO_FRESH_BRANCH_SELF_HISTORY_REFERENCE' and not o['errors'] and len(o['results'])==1 and r['status']=='COMPLETE_REAL_ORIGINAL_TWO_FRESH_BRANCH_SELF_HISTORY_REFERENCE','Actual full live cost computation complete')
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
    components=list(COMPONENTS);forward=['ordinary','combined_forward','reference_forward'];back=['combined_joint']+['reference_'+n for n in components];roll=forward+back
    sample_labels=['original_combined','original_reference','weighted_combined','weighted_reference','total_combined','total_reference']+['reference_'+n for n in components]
    time_names=['time_embed','encoder_exp.time_embed','encoder_ges.time_embed']
    expected={path+'_'+key for path in ('ordinary','combined','reference') for key in ('commit','warm','history')}|{'true_target','true_history'}|{stem+label for stem in ('trace_','grad_trace_','prefix_grad_trace_','known_trace_') for label in roll}|{'CFM_'+path+'_'+key for path in ('combined','reference') for key in ('prediction','target','flow_time','prefix_gt','prefix_mask')}|{'buffer_'+tag+'_'+x['name'] for tag in ('B0','combined_B1','reference_B1') for x in r['buffer_layout']}|{'timefeature_CFM_'+path+'_'+n for path in ('combined','reference') for n in time_names}|{'sample_'+label for label in sample_labels}
    p.require(set(arrays)==expected and len(arrays)==r['raw_array_count'] and all(np.isfinite(v).all() for v in arrays.values()),'Every actual raw input/output/time/gradient/buffer array complete/finite')
    for key,shape in [('commit',(1,40,192)),('warm',(1,34,192)),('history',(1,20,192))]:
        values=[arrays[path+'_'+key] for path in ('ordinary','combined','reference')]
        p.require(all(v.shape==shape and v.dtype==np.float64 for v in values) and all(v.tobytes()==values[0].tobytes() for v in values[1:]),'All3 complete original full trajectory/warm/history byte identity')
    for path in ('ordinary','combined','reference'):p.require(arrays[path+'_history'].tobytes()==arrays[path+'_warm'][:,10:30].copy().tobytes(),'Actual entry20 from warm10:30')
    p.require(arrays['true_target'].dtype==arrays['true_history'].dtype==np.float32 and np.array_equal(arrays['true_target'],bank['gt_normalized'][0,30:70]) and np.array_equal(arrays['true_history'],bank['gt_normalized'][0,10:30]),'Original full40/20 GT bank identity')
    result=compute_rollout_objectives(torch.from_numpy(arrays['combined_commit']),torch.from_numpy(arrays['true_target']).unsqueeze(0).double(),unit_kind='self_history',dt=1/15,prediction_history=torch.from_numpy(arrays['combined_history']),target_history=torch.from_numpy(arrays['true_history']).unsqueeze(0).double(),mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'],amplitude_block_frames=10)
    scalar_review=[]
    for name in components:
        cpu=float(result['losses'][name]);gpu=r['losses'][name];p.require(np.isclose(cpu,gpu,rtol=1e-10,atol=1e-6),'Actual full GPU/CPU original objective '+name);scalar_review.append(dict(component=name,CPU=cpu,GPU=gpu,abs_diff=abs(cpu-gpu)))
    p.require(result['support']==r['objective_support'] and np.isclose(sum(r['losses'][n]*.125 for n in components),r['joint_loss'],rtol=1e-15,atol=1e-10),'Original complete support and fixed-order weighted scalar')
    for label in roll:
        n=1000 if label in forward else 800;time=arrays['trace_'+label]
        p.require(time.shape==(n,) and time.dtype==np.float32 and np.array_equal(time,arrays['trace_ordinary'] if label in forward else arrays['trace_ordinary'][200:][::-1]),'Every actual full fresh forward/replay timepoint')
        eg=[False]*1000 if label=='ordinary' else [False]*200+[True]*800 if label in forward else [True]*800
        ep=[False]*1000 if label=='ordinary' else [False]*400+[True]*600 if label in forward else [True]*600+[False]*200
        ek=[0]*200+[20]*800 if label in forward else [20]*800
        for stem,values,dtype in [('grad_trace_',eg,np.bool_),('prefix_grad_trace_',ep,np.bool_),('known_trace_',ek,np.int64)]:p.require(arrays[stem+label].shape==(n,) and arrays[stem+label].dtype==dtype and np.array_equal(arrays[stem+label],np.asarray(values,dtype=dtype)),'Actual all fresh warm/internalfullgrad/known masks '+stem+label)
    expected_stages=['ordinary','CFM_combined','combined_forward','combined_joint','CFM_reference','reference_forward']+['reference_'+n for n in components];expected_counts=[1000,1,1000,800,1,1000]+[800]*8
    p.require([x['stage'] for x in r['records']]==expected_stages and all(row['actual_counts']==dict(joint=n,audio=n,expression=n,gesture=n) for row,n in zip(r['records'],expected_counts)),'Actual14 complete stages with both fresh originalCFM and two full new graphs')
    p.require(r['actual_counts']==dict(joint=10202,audio=10202,expression=10202,gesture=10202) and len(r['timefeature_counts'])==3 and all(v==10202 for v in r['timefeature_counts'].values()),'All10202 actual field/module/timefeature calls')
    old_CFM=protocol['original_CFM_previous_raw_binding'];p.require(p.snapshot(old_CFM['path'])['binding']==old_CFM,'OriginalCFM actual archive binding unchanged');CFM_review=[]
    with np.load(ROOT/old_CFM['path'],allow_pickle=False) as old:
        for path in ('combined','reference'):
            for key in ('prediction','target','flow_time','prefix_gt','prefix_mask'):p.require(arrays['CFM_'+path+'_'+key].shape==old['eager_'+key].shape and arrays['CFM_'+path+'_'+key].dtype==old['eager_'+key].dtype and arrays['CFM_'+path+'_'+key].tobytes()==old['eager_'+key].tobytes(),'Every actual fresh originalCFM raw field/times/prefix byte identity')
            for n in time_names:p.require(arrays['timefeature_CFM_'+path+'_'+n].dtype==np.float32 and arrays['timefeature_CFM_'+path+'_'+n].tobytes()==old['timefeature_'+n].tobytes(),'OriginalCFM real Float32 timefeatures for both paths')
            p.require(arrays['sample_original_'+path].tobytes()==old['sample_eager'].tobytes(),'Actual fresh originalCFM fixed gradient samples reproduce E277')
            mask=arrays['CFM_'+path+'_prefix_mask'].all(-1);free=(~mask).astype(np.float64);errors=(arrays['CFM_'+path+'_prediction']-arrays['CFM_'+path+'_target'])**2;main=1000*float(((errors.mean(-1)*free).sum(1)/free.sum(1)).mean());terms=r['original_CFM_terms'][path]
            p.require(terms==protocol['original_CFM_previous_terms'] and len(terms)==10 and np.isclose(main,terms['loss_model_pred'],rtol=1e-14,atol=1e-10) and np.isclose(sum(v for k,v in terms.items() if k!='final_loss'),terms['final_loss'],rtol=1e-14,atol=1e-10) and mask.sum(1).tolist()==r['original_CFM_known_frames'][path]==[20,0,0,20],'Both actual fullCFM main loss reconstructed, original9 scalar/total replay exact')
            CFM_review.append(dict(path=path,raw_main_loss=main,actual_final_loss=terms['final_loss'],known_frames=mask.sum(1).tolist()))
    from assets import probe_development_sampling_source_cost_v7 as hasher
    hashes={}
    for tag in ('B0','combined_B1','reference_B1'):
        tensors={};changes=[]
        for x in r['buffer_layout']:
            name=x['name'];v=arrays['buffer_'+tag+'_'+name];dtype=np.float64 if x['dtype']=='torch.float64' else np.int64;p.require(v.shape==tuple(x['shape']) and v.dtype==dtype,'Every complete originalB0/freshB1 buffer payload');tensors[name]=torch.from_numpy(v.copy())
            if tag!='B0':
                v0=arrays['buffer_B0_'+name]
                if not np.array_equal(v,v0):changes.append(dict(name=name,max_abs_change=float(np.abs(v-v0).max()),counter_increment=int((v-v0).item()) if name.endswith('num_batches_tracked') else None))
        hashes[tag]=hasher.nested_tensor_hash(tensors,torch)
        if tag!='B0':p.require(changes==r['BN_changes'][tag[:-3]]==protocol['original_CFM_previous_BN_changes'] and any(x['counter_increment']==1 for x in changes) and all(x['counter_increment']==1 for x in changes if x['counter_increment'] is not None),'Actual fresh original train BN counter1 and raw fullbuffer changes')
    p.require(hashes['B0']==r['B0_hash'] and hashes['combined_B1']==hashes['reference_B1']==r['B1_hashes']['combined']==r['B1_hashes']['reference']!=hashes['B0'],'Complete allB0/B1 hashes recomputed from raw buffers')
    for path in ('combined','reference'):
        receipt=r['path_lifecycle_receipts'][path];p.require(receipt['B0_restored_before_rollout'] and receipt['original_train_graph_released_before_B0_restore'] and receipt['B0_hash']==hashes['B0'] and receipt['B1_hash']==hashes[path+'_B1'] and receipt['entry_execution_hash']==r['entry_execution_hash'] and receipt['parameters_full_hash_before_rollout']==r['state_hash_before'],'Actual complete train/release/B0 lifecycle on both fresh paths')
    layout=r['sample_layout'];p.require(len(layout)==len({x['name'] for x in layout})==552,'Full unique original sample layout')
    offset=total=0
    for row in layout:
        n=int(np.prod(row['shape']));inds=sorted(set(k*(n-1)//7 for k in range(8)));p.require(row['start']==offset and row['indices']==inds and row['count']==len(inds),'All frozen uniform gradient sample coordinates');offset+=len(inds);total+=n
    p.require(offset==r['sample_coordinate_count']==4416 and total==r['parameter_coordinates']==156042224 and all(arrays['sample_'+label].dtype==np.float64 and arrays['sample_'+label].shape==(4416,) for label in sample_labels),'All14 actual sample streams, full156M parameter coverage')
    p.require(np.array_equal(arrays['sample_original_combined'],arrays['sample_original_reference']),'All actual fresh originalCFM sampled coordinate parity')
    raw_sum=arrays['sample_reference_'+components[0]].copy()*.125
    for name in components[1:]:raw_sum+=arrays['sample_reference_'+name]*.125
    p.require(np.array_equal(raw_sum,arrays['sample_weighted_reference']),'Every referenceaux sample rebuilt from8 actual unweighted raw VJPs')
    for path in ('combined','reference'):p.require(np.array_equal(arrays['sample_original_'+path]+arrays['sample_weighted_'+path],arrays['sample_total_'+path]),'All sampled actual total arithmetic independently rebuilt')
    summaries={};sample_exceedances={}
    for stage in protocol['compare_stages']:
        rows=r['comparison_rows'][stage];p.require(len(rows)==552,'Complete actual3stage parameter comparison metrics');sample_over=0
        sample_pair=('original_combined','original_reference') if stage=='original_total' else ('weighted_combined','weighted_reference') if stage=='rollout_weighted' else ('total_combined','total_reference')
        for m,l in zip(rows,layout):
            n=int(np.prod(l['shape']));p.require(m['name']==l['name'] and m['shape']==l['shape'] and m['coordinates']==n and not m['combined_None'] and not m['reference_None'] and 0<=m['over_tolerance']<=m['different_coordinates']<=n and 0<=m['combined_nonzero']<=n and 0<=m['reference_nonzero']<=n,'All complete3stage name/shape/topology/counts')
            for key in ('combined_L2','reference_L2','diff_L2','max_abs_diff'):p.require(math.isfinite(m[key]) and m[key]>=0,'All complete comparison metrics finite')
            p.require(math.isfinite(m['dot_product']),'Actual cross product finite')
            for e in m['first_failures']:p.require(0<=e['flat_index']<n and e['abs_diff']==abs(e['combined']-e['reference'])>e['allowed'] and e['allowed']==protocol['gradient_atol']+protocol['gradient_rtol']*abs(e['reference']),'Complete saved exceedance coordinate arithmetic')
            sl=slice(l['start'],l['start']+l['count']);aa,bb=[arrays['sample_'+label][sl] for label in sample_pair];error=np.abs(aa-bb);bad=int(np.count_nonzero(error>protocol['gradient_atol']+protocol['gradient_rtol']*np.abs(bb)));sample_over+=bad;p.require(bad<=m['over_tolerance'] and float(error.max())<=m['max_abs_diff'],'Each raw sampled difference consistent with complete gate metric')
        an=sum(x['combined_L2']**2 for x in rows)**.5;bn=sum(x['reference_L2']**2 for x in rows)**.5;dn=sum(x['diff_L2']**2 for x in rows)**.5;dot=sum(x['dot_product'] for x in rows)
        summary=dict(parameter_tensors=552,parameter_coordinates=total,over_tolerance_coordinates=sum(x['over_tolerance'] for x in rows),over_tolerance_parameters=sum(x['over_tolerance']>0 for x in rows),different_coordinates=sum(x['different_coordinates'] for x in rows),topology_failures=0,max_abs_diff=max(x['max_abs_diff'] for x in rows),combined_L2=an,reference_L2=bn,difference_L2=dn,dot_product=dot,cosine=None if an*bn==0 else dot/(an*bn),relative_difference_L2=None if bn==0 else dn/bn)
        p.require(summary==r['comparison_summaries'][stage],'Every full3stage156M aggregate independently reproduced from complete metric rows');summaries[stage]=summary;sample_exceedances[stage]=sample_over
    p.require(r['equivalence_matches']==all(v['over_tolerance_coordinates']==0 for v in summaries.values()) and r['full_fresh_original_gradient_byte_identity_proved'],'Actual numerical gate outcome and full fresh original identity')
    # Complete combined auxiliary raw map is now available; independently recompute all156M stored values' metrics.
    archive_snapshot=p.snapshot(r['archive_binding']['path']);p.require(archive_snapshot['binding']==r['archive_binding'] and r['archive_binding']['bytes']==protocol['expected_gradient_archive_bytes']==156042224*8 and r['retained_CPU_gradient_maps']==2,'Complete finite-budget actual full weighted gradient file identity')
    p.require(r['archive_binding']['bytes']<=protocol['gradient_archive_bytes'] and p.export_bytes()+protocol['reserve_bytes']<=protocol['export_bytes'],'Separate frozen raw32MiB and full gradient1.5GiB disk caps')
    archive_layout=r['archive_layout'];p.require(len(archive_layout)==552,'Full stored parameter map layout');digest=__import__('hashlib').sha256();cursor=0;archive_norm_diff=0.
    with (ROOT/r['archive_binding']['path']).open('rb') as storage:
        for row,l,m in zip(archive_layout,layout,r['comparison_rows']['rollout_weighted']):
            n=int(np.prod(l['shape']));p.require(row['name']==l['name'] and row['shape']==l['shape'] and row['start_bytes']==cursor and row['bytes']==n*8,'Entire ordered stored parameter payload without gaps')
            value=np.fromfile(storage,dtype=np.float64,count=n).reshape(tuple(l['shape']));raw=memoryview(value).cast('B');p.require(np.isfinite(value).all() and __import__('hashlib').sha256(raw).hexdigest()==row['sha256'],'Each complete156M actual parameter archive content/finite identity')
            digest.update(l['name'].encode());digest.update(str(tuple(l['shape'])).encode());digest.update(raw);flat=value.reshape(-1);nz=0;n2=0.
            for start in range(0,len(flat),262144):part=flat[start:start+262144];nz+=int(np.count_nonzero(part));n2+=float(np.dot(part,part))
            norm=n2**.5;p.require(nz==m['combined_nonzero'] and np.isclose(norm,m['combined_L2'],rtol=1e-14,atol=1e-12) and flat[l['indices']].tobytes()==arrays['sample_weighted_combined'][l['start']:l['start']+l['count']].tobytes(),'Full combined raw gradient counts/norm and all fixed samples reconstructed on CPU');archive_norm_diff=max(archive_norm_diff,abs(norm-m['combined_L2']));cursor+=row['bytes'];del raw,value
        p.require(not storage.read(1) and cursor==156042224*8,'Every actual full archived coordinate consumed exactly once')
    p.verify(archive_snapshot);p.require(digest.hexdigest()==r['gradient_digests']['weighted_combined']==protocol['previous_joint_digest'],'Full156M parameter-name/shape/content digest independently reconstructed from binary archive')
    p.require(r['gradient_digests']['original_combined']==r['gradient_digests']['original_reference']==protocol['previous_original_digest'] and r['gradient_digests']['total_combined']==protocol['previous_total_digest'],'All complete combined3gradients reproduce E282, original fresh maps identical')
    p.require([x['component'] for x in r['component_presence']]==components and all(x['connected']==552 and x['gradient_digest']==r['gradient_digests']['reference_'+x['component']] for x in r['component_presence']),'Every actual unweighted component topology/digest')
    old_binding=protocol['previous_cost_raw_binding'];p.require(p.snapshot(old_binding['path'])['binding']==old_binding,'E282 cost raw preserved')
    with np.load(ROOT/old_binding['path'],allow_pickle=False) as old:
        for key,oldkey in [('ordinary_commit','ordinary_full_commit'),('combined_commit','checkpoint_full_commit'),('ordinary_warm','ordinary_warm'),('combined_warm','checkpoint_warm'),('ordinary_history','ordinary_prediction_history'),('combined_history','checkpoint_prediction_history'),('sample_original_combined','original_gradient_samples'),('sample_weighted_combined','joint_gradient_samples'),('sample_total_combined','total_gradient_samples')]:p.require(arrays[key].tobytes()==old[oldkey].tobytes(),'Complete combined outputs and3sample streams reproduce reviewed cost')
    descriptor=o['owner_descriptor'];request=p.load('request_self_history.json');p.require(descriptor==request['descriptor'] and descriptor['wall_seconds']==protocol['owner_seconds']==1200 and descriptor['schema']=='development_sampling_owned_qpc_clock_e279_1200_v1' and protocol['worker_seconds']==1080 and request['case_deadline_tick']==min(descriptor['owner_deadline_tick'],request['case_start_sample']['tick']+1080*request['case_start_sample']['frequency_hz']),'Actual fixed new1200/1080 QPC deadline never renewed')
    p.require(r['parameter_VJPs']==11 and r['generated_new_true_full_units'] and r['all8_live_losses_evaluated'] and r['full_live_history_gradients_required_and_present'] and r['complete_execution_hash_restored'] and not torch.cuda.is_initialized(),'Both fresh11VJP/state restoration receipts, review stayed CPU')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    review=dict(status='AUTHOR_REVIEW_COMPLETE_REAL_ORIGINAL_TWO_FRESH_BRANCH_SELF_REFERENCE',independent_review=False,source_binding=source['binding'],actual_outcome_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],raw_array_count=len(arrays),raw_gradient_values=14*4416,comparison_summaries=summaries,equivalence_matches=r['equivalence_matches'],sample_exceedances=sample_exceedances,raw8_sample_reference_exact=True,raw2_total_sample_sums_exact=True,full_fresh_original_gradient_byte_identity_proved=True,CPU_actual_full_objective_recompute=scalar_review,CPU_original_CFM_main_recompute=CFM_review,complete_raw_B0_twoB1_buffer_hashes=hashes,CPU_full_combined_archive_parameter_coordinates=156042224,CPU_full_combined_archive_digest=digest.hexdigest(),CPU_full_combined_archive_max_L2_diff=archive_norm_diff,archive_binding=r['archive_binding'],worker_exit_observation=exit_observation,review_scope='CPU actual complete objectives/CFM main/allB0+B1 and62k raw samples. Complete combinedweighted156M raw archive independently rehashed and count/norm/sample verified. Other full reference/original maps not exported or independently recomputed; all3 coordinate comparisons are worker evidence and author review.',original_float32_gate='0/2 unchanged',new_original_two_branch_reference_case='self_history only; cold not evaluated',optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED')
    print(json.dumps(dict(status=review['status'],binding=p.save('author_review_v1.json',review)),ensure_ascii=False))


if __name__=='__main__':main()
