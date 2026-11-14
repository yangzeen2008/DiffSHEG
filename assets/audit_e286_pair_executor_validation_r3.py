"""CPU author review of actual owned initialization/kernel/Adam/B1 integration.

No simulated model, no parameter update, no full-gradient re-execution.
Complete original maps are bound by existing worker digests, not exported here.
"""
from pathlib import Path
import importlib,importlib.abc,importlib.util,json,math,sys,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import experimental_rollout_pair_executor_v3 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live

def main():
    p.namespace('validation');protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json');r=p.load('worker_result_v1.json')
    p.require(o['status']=='COMPLETE_REAL_PAIR_VALIDATION' and not o['errors'] and r['mode']=='validation' and r['optimizer_updates']==0,'Actual real validation completed zero updates')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    p.require(o['owned_cleanup']['job_empty'] and o['owned_cleanup']['job_close']['closed'] and not o['owned_cleanup']['failure_facts'] and o['result']['parent_popen_close']['physical_handle_closed'],'Original native resources empty and physically closed')
    exit_observation=not_live(r)
    p.require(r['initial_states'][0]==r['initial_states'][1] and r['serial_start_states_exact'] and r['actual_counts']==dict(joint=5204,audio=5204,expression=5204,gesture=5204),'Serial exact initial model/Adam/RNG and actual complete calls')
    request=p.load('request_v1.json');descriptor=o['owner_descriptor']
    p.require(descriptor==request['descriptor'] and descriptor['wall_seconds']==900 and request['case_deadline_tick']==min(descriptor['owner_deadline_tick'],request['case_start_sample']['tick']+780*request['case_start_sample']['frequency_hz']),'Fixed original900/780 deadlines')
    receipts=r['source_receipts'];p.require(len(receipts)==2 and receipts[0]==receipts[1],'Both actual saved Adam mappings/value conversions exactly same')
    receipt=receipts[0];params=receipt['parameters'];p.require(len(params)==len({x['name'] for x in params})==552 and len({x['saved_id'] for x in params})==552,'Unique full saved Adam topology')
    p.require(sum(math.prod(x['shape']) for x in params)==156042224 and all(x['step']==1510 for x in params) and receipt['moment_bytes']==2496675584 and receipt['all_moment_values_lossless'] and receipt['scalar_steps_preserved'],'Complete moment coordinates and step identity')
    p.require(receipt['source_Adam_hash']==protocol['expected_source_Adam_hash'] and receipt['source_encoder_hash']==p.ENCODER and receipt['foreach'] is False and receipt['Double_Adam_hash']==r['initial_states'][0]['Adam'],'Actual Double optimizer source and conversion receipts')
    with_data=[x for x in r['records'] if 'actual_counts' in x]
    expected_stages=['initial_cold_start','initial_self_history','original_only_cold_start','original_only_self_history','original_plus_rollout_cold_start','original_plus_rollout_self_history']
    p.require([x['stage'] for x in with_data]==expected_stages and all(x['actual_counts']==dict.fromkeys(r['actual_counts'],n) for x,n in zip(with_data,[800,1000,1,1,1601,1801])),'Complete real stage field counts')
    endings=[x for x in r['records'] if x['stage'].startswith('end_')]
    p.require(len(endings)==2 and all(x['initial']==x['final']==r['initial_states'][0] for x in endings),'Complete Double model/optimizer/execution unchanged per arm')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU author review never initializes CUDA')
    leaves={};rows={x['binding']['path']:x for x in protocol['sources']}
    for package in ('datasets','utils'):
        p.require(package not in sys.modules,'Fresh actual leaf namespace');module=types.ModuleType(package);module.__package__=package;module.__path__=[];module.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=module
    for path in rows:
        if path.split('/')[0] in ('datasets','utils') and path.endswith('.py'):
            name=path[:-3].replace('/','.')
            if name.endswith('.__init__'):name=name[:-9]
            leaves[name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,module):
            path=leaves[module.__name__];p.verify(rows[path]);module.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),module.__file__,'exec'),module.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('datasets','utils'):return None
            p.require(name in leaves and target is None,'Bound actual leaves only');source=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/source),loader=Loader(),submodule_search_locations=[] if source.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import compute_rollout_objectives
    from assets.experimental_rollout_pair_quality_v1 import compare_case
    material={x['role']:x['binding']['path'] for x in protocol['materials']}
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    p.require(p.snapshot(r['raw_binding']['path'])['binding']==r['raw_binding'],'Bound actual raw arrays')
    with np.load(ROOT/r['raw_binding']['path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    mapping={(x['stage'],x['tag'],x['name']):x['array_key'] for x in r['buffer_layout_mapping']}
    p.require(len(mapping)==len(r['buffer_layout_mapping'])==64 and len(set(mapping.values()))==r['buffer_unique_array_count'],'All64 actual named buffer occurrences mapped to unique values')
    expected={'initial_cold_start_commit','initial_self_history_commit','initial_self_history_warm','initial_self_history_history'}|{'sample_'+arm+'_'+case for arm in ('original_only','original_plus_rollout') for case in ('cold_start','self_history')}|set(mapping.values())
    p.require(set(arrays)==expected and len(arrays)==r['raw_array_count']==8+r['buffer_unique_array_count'] and all(np.isfinite(v).all() for v in arrays.values()),'All actual pooled raw arrays finite and complete')
    scalar_reviews=[];profile_checks=[];step_reviews=[]
    for case in [x['case'] for x in protocol['plan']['arms'][0]['shared']['steps']]:
        mode=case['mode'];ns='logs/e284_original_two_fresh_branch_cold_reference_20261014' if mode=='cold_start' else 'logs/e283_original_two_fresh_branch_self_reference_20261014_r2'
        old=json.loads((ROOT/ns/('worker_cold_result.json' if mode=='cold_start' else 'worker_self_history_result.json')).read_bytes())
        oldp=json.loads((ROOT/ns/'protocol_v1.json').read_bytes())
        p.require(p.snapshot(old['raw_binding']['path'])['binding']==old['raw_binding'],'Actual archived initial and sample reference retained')
        with np.load(ROOT/old['raw_binding']['path'],allow_pickle=False) as z:
            for key in ('commit',) if mode=='cold_start' else ('commit','warm','history'):p.require(arrays['initial_'+mode+'_'+key].tobytes()==z['ordinary_'+key].tobytes(),'All actual initial full trajectory/warm/history bytes')
            for arm in ('original_only','original_plus_rollout'):
                stage=arm+'_'+mode;record=next(x for x in with_data if x['stage']==stage);sample=arrays['sample_'+stage];oldsample=z['sample_original_combined' if arm=='original_only' else 'sample_total_combined']
                p.require(sample.shape==(4416,) and sample.dtype==np.float64 and sample.tobytes()==oldsample.tobytes() and record['gradient_digest']==old['gradient_digests']['original_combined' if arm=='original_only' else 'total_combined'],'Actual new library full content digest and all frozen samples reproduce existing direction')
                p.require(record['CFM_terms']==oldp['original_CFM_previous_terms'] and record['parameter_VJPs']==(1 if arm=='original_only' else 2),'Actual complete originalCFM and parameter VJPs')
                for tag,oldtag in [('B0','B0'),('B1','combined_B1')]:
                    for row in old['buffer_layout']:
                        name=row['name'];actual=arrays[mapping[stage,tag,name]];archived=z['buffer_'+oldtag+'_'+name]
                        p.require(actual.dtype==archived.dtype and actual.shape==archived.shape and actual.tobytes()==archived.tobytes(),'Every actual complete B0/B1 buffer byte')
                        if name.endswith('num_batches_tracked') and tag=='B1':p.require(int(actual)-int(arrays[mapping[stage,'B0',name]])==1,'Raw counter exactly one increment')
                norm=old['comparison_summaries']['original_total' if arm=='original_only' else 'total']['combined_L2'];applied=record['apply']
                p.require(np.isclose(norm,applied['preclip_L2'],rtol=1e-12,atol=1e-10) and 0<applied['postclip_L2']<=.5+1e-12 and applied['B1_committed_once'] and not applied['optimizer_step_executed'],'Actual assigned/clipped gradient norm and temporary B1 commit, no step')
                step_reviews.append(dict(stage=stage,full_gradient_digest=record['gradient_digest'],raw_samples=4416,CPU_prior_full_L2=norm,actual_preclip_L2=applied['preclip_L2'],actual_postclip_L2=applied['postclip_L2'],complete_B0_B1_bytes_exact=True))
        start,stop=case['score_relative_frames'];extras={} if mode=='cold_start' else dict(prediction_history=torch.from_numpy(arrays['initial_'+mode+'_history']),target_history=torch.from_numpy(bank['gt_normalized'][0,10:30]).unsqueeze(0).double())
        objectives=compute_rollout_objectives(torch.from_numpy(arrays['initial_'+mode+'_commit']),torch.from_numpy(bank['gt_normalized'][0,start:stop]).unsqueeze(0).double(),unit_kind=mode,dt=1/15,mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'],amplitude_block_frames=10,**extras)
        p.require(objectives['support']==old['objective_support'],'Full real initial objective supports')
        for name,value in objectives['losses'].items():
            CPU=float(value);p.require(np.isclose(CPU,old['losses'][name],rtol=1e-10,atol=1e-6),'Actual CPU initial objective '+name);scalar_reviews.append(dict(mode=mode,component=name,CPU=CPU,old_actual_GPU=old['losses'][name],abs_diff=abs(CPU-old['losses'][name])))
        identity=compare_case(objectives['metrics'],objectives['metrics']);p.require(identity['status']=='NO_LOCAL_CONTINUITY_IMPROVEMENT','Real initial metrics do not constitute quality improvement');profile_checks.append(dict(mode=mode,count=identity['profile_metric_count'],status=identity['status']))
    p.require(sum(x['parameter_VJPs'] for x in with_data if 'parameter_VJPs' in x)==6 and r['optimizer_step_peak_NOT_measured'],'Actual6 VJPs; no optimizer-step peak promotion')
    p.require(not torch.cuda.is_initialized() and 'models' not in sys.modules,'CPU review no model/CUDA')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    review=dict(status='AUTHOR_REVIEW_REAL_PAIR_EXECUTOR_ZERO_UPDATE_COMPLETE',source_binding=p.snapshot('assets/audit_e286_pair_executor_validation_r3.py')['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],actual_outcome_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],raw_binding=r['raw_binding'],worker_exit_observation=exit_observation,raw_array_count=len(arrays),buffer_mapped_occurrences=64,buffer_unique_arrays=r['buffer_unique_array_count'],raw_gradient_samples=4*4416,CPU_complete_raw_B0_B1_identity=True,step_reviews=step_reviews,CPU_initial_objectives=scalar_reviews,quality_profiles=profile_checks,serial_full_initial_states_exact=True,saved_Adam_moment_coordinates=312084448,all_moment_values_lossless_worker_evidence=True,full_gradient_maps_NOT_exported=True,review_scope='Author CPU raw samples/all buffers/initial trajectories/metrics, existing full digests and optimizer metadata. No independent full GPU gradient/moment re-execution; full gradient/moment maps not exported.',optimizer_updates=0,optimizer_step_peak_NOT_measured=True,quality='NOT_EVALUATED',original_float32_gate='0/2 unchanged',training_authorized=False,independent_review=False)
    print(json.dumps(dict(status=review['status'],binding=p.save('author_review_v1.json',review)),ensure_ascii=False))

if __name__=='__main__':main()
