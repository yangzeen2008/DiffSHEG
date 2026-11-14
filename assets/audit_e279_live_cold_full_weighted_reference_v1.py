# -*- coding: utf-8 -*-
"""CPU author review of true full cold live weighted reference; all metrics and raw fixed samples."""
from pathlib import Path
import importlib,importlib.abc,importlib.util,json,math,sys,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e279_live_cold_full_weighted_reference_r2 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live


def main():
    source=p.snapshot('assets/audit_e279_live_cold_full_weighted_reference_v1.py');protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json');r=p.load('worker_cold_result.json')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    p.require(o['status']=='COMPLETE_ONE_REAL_FULL_COLD_LIVE_WEIGHTED_REFERENCE' and not o['errors'] and len(o['results'])==1 and r['status']=='COMPLETE_REAL_FULL_COLD_LIVE_WEIGHTED_REFERENCE','Actual full live weighted reference computation complete')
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
    expected={'ordinary_full_commit','checkpoint_full_commit','true_target'}|{'trace_'+n for n in ['ordinary','checkpoint']+protocol['VJP_order']}|{'sample_'+n for n in protocol['VJP_order']+['reference']}
    p.require(set(arrays)==expected and len(arrays)==24 and all(np.isfinite(v).all() for v in arrays.values()),'All24 raw finite arrays complete')
    a,b=arrays['ordinary_full_commit'],arrays['checkpoint_full_commit']
    p.require(a.dtype==b.dtype==np.float64 and a.shape==b.shape==(1,60,192) and a.tobytes()==b.tobytes(),'Full real60 ordinary/checkpoint byte identity')
    p.require(arrays['true_target'].dtype==np.float32 and np.array_equal(arrays['true_target'],bank['gt_normalized'][0,:60]),'All actual true target identity')
    result=compute_rollout_objectives(torch.from_numpy(b),torch.from_numpy(arrays['true_target']).unsqueeze(0).double(),unit_kind='cold_start',dt=1/15,
        mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'],amplitude_block_frames=10)
    scalar_review=[]
    for name in COMPONENTS:
        cpu=float(result['losses'][name]);actual=r['losses'][name]
        p.require(np.isclose(cpu,actual,rtol=1e-10,atol=1e-6),'Actual full GPU/CPU scalar contract: '+name)
        scalar_review.append(dict(component=name,CPU=cpu,GPU=actual,abs_diff=abs(cpu-actual)))
    p.require(result['support']==r['objective_support'],'All full/seam/interior original objective endpoints/counts')
    p.require(np.isclose(sum(r['losses'][name]*.125 for name in COMPONENTS),r['joint_loss'],rtol=1e-15,atol=1e-10),'Original fixed0.125 live scalar summation')
    order=protocol['VJP_order'];p.require(order==['joint']+list(COMPONENTS) and protocol['coefficient']==.125,'Original8 live order/fixed engineering coefficient')
    for label in ['ordinary','checkpoint']+order:p.require(arrays['trace_'+label].shape==(800,) and arrays['trace_'+label].dtype==np.float32,'Every800 actual model timepoints')
    p.require(np.array_equal(arrays['trace_ordinary'],arrays['trace_checkpoint']) and all(np.array_equal(arrays['trace_'+n],arrays['trace_checkpoint'][::-1]) for n in order),'All complete nine live replays and paired schedule')
    p.require(len(r['records'])==11 and all(x['actual_counts']==dict(joint=800,audio=800,expression=800,gesture=800) for x in r['records']),'All11 actual stage counts')
    p.require(r['actual_counts']==dict(joint=8800,audio=8800,expression=8800,gesture=8800) and all(x==8800 for x in r['timefeature_counts'].values()),'All8800 field/module/timefeature calls')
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
    p.require(r['gradient_digests']['joint']==protocol['previous_joint_digest'],'Full actual joint digest reproduces E278')
    p.require(p.snapshot(protocol['previous_full_live_output_binding']['path'])['binding']==protocol['previous_full_live_output_binding'],'Exact old full output binding')
    with np.load(ROOT/protocol['previous_full_live_output_binding']['path'],allow_pickle=False) as old:
        p.require(a.tobytes()==old['ordinary_full_commit'].tobytes() and b.tobytes()==old['checkpoint_full_commit'].tobytes(),'All60 actual forward bytes reproduce E278')
    p.require(r['generated_new_true_full_unit'] and r['all8_live_losses_evaluated'] and r['full_live_history_gradients_required_and_present'] and r['archive_cotangents_not_used'],'Fresh true full live scalar review, no archived seeds')
    p.require(not torch.cuda.is_initialized(),'Review stayed CPU only')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    review=dict(status='AUTHOR_REVIEW_COMPLETE_TRUE_FULL_COLD_LIVE_WEIGHTED_REFERENCE',independent_review=False,source_binding=source['binding'],
        actual_outcome_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],
        raw_array_count=24,CPU_actual_full_objective_recompute=scalar_review,comparison_summary=summary,equivalence_matches=r['equivalence_matches'],
        sample_coordinate_count=4416,total_raw_gradient_values=44160,sample_exceedances=sample_over,raw8_sample_reference_exact=True,worker_exit_observation=exit_observation,
        review_scope='Actual full60 objective/scalars/support CPU reconstructed; complete156M metrics and fixed44,160 raw gradient values/8-way sample sum verified; full156M parameter maps not exported or independently recomputed',
        original_float32_full_four_window_gate='0/2 unchanged',new_float64_reference_case='cold only',self_history_not_executed=True,
        optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED')
    print(json.dumps(dict(status=review['status'],binding=p.save('author_review_v1.json',review)),ensure_ascii=False))


if __name__=='__main__':main()
