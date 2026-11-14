# -*- coding: utf-8 -*-
"""Review closed resource-stopped runs, no admission from partial maps."""
from pathlib import Path
import ast,json,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e304_restoration_physical_r2 as p
def main():
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    started=time.monotonic();process=psutil.Process();peak=0;facts=[]
    for ns in ('logs/e304_restoration_physical_20261014',p.NS):
        protocol=json.loads((ROOT/ns/'protocol_v1.json').read_bytes());o=json.loads((ROOT/ns/'actual_outcome_v1.json').read_bytes());c=o['owned_cleanup']
        p.require(o['errors']==[dict(type='RuntimeError',message='Owned STOP')] and c['job_empty'] and c['job_close']['closed'] and not c['failure_facts'],'Both original owned STOP jobs closed')
        p.require(o['result'] is None and not (ROOT/ns/'worker_result_v1.json').exists(),'No completed six-map worker or state restoration claim')
        for r in protocol['sources']+protocol['materials']+protocol['protected']:p.verify({k:r[k] for k in ('binding','identity')})
        rows=[json.loads(x.read_bytes()) for x in sorted((ROOT/ns).glob('progress_*.json'))]
        p.require([r['stage'] for r in rows]==['ordinary_B1','checkpoint_B1','physical_parameter_VJP_left_arm','physical_parameter_VJP_left_fingers'],'Only two complete VJP stages')
        p.require(all(r['counts']==dict.fromkeys(('joint','audio','expression','gesture'),800) for r in rows),'Actual observed completed stages3200 calls')
        facts.append(dict(namespace=ns,outcome_binding=p.snapshot(ns+'/actual_outcome_v1.json')['binding'],completed_stages=rows,completed_call_lower_bound=3200,
            total_actual_calls=None,interrupted_stage_calls_unknown=True,complete_parameter_VJPs=2,planned_parameter_VJPs=6,
            parent_seconds=o['outer_elapsed_seconds'],parent_RSS_peak_bytes=o['peak_tree_RSS_bytes'],job_empty_closed=True,source_files_verified_unchanged=True,
            in_process_state_restoration_confirmed=False,full_gradient_case_admitted=False))
    rows=[]
    for group in ('left_arm','left_fingers'):
        old=p.snapshot('logs/e304_restoration_physical_20261014/'+group+'_gradients.bin')['binding'];new=p.snapshot(p.NS+'/'+group+'_gradients.bin')['binding']
        p.require(old['bytes']==new['bytes']==156042224*8,'Two full coordinate maps in both closed runs');checked=0;over=0;error=0.;nonzero=0;terms=[]
        with (ROOT/old['path']).open('rb') as f,(ROOT/new['path']).open('rb') as g:
            for start in range(0,156042224,65536):
                peak=max(peak,process.memory_info().rss);p.require(time.monotonic()-started<180 and peak<2<<30,'Bounded partial map CPU review')
                count=min(65536,156042224-start);a=np.fromfile(f,dtype=np.float64,count=count);b=np.fromfile(g,dtype=np.float64,count=count);p.require(a.size==b.size==count and np.isfinite(a).all() and np.isfinite(b).all(),'Every partial map coordinate finite')
                e=np.abs(a-b);over+=int(np.count_nonzero(e>1e-10+1e-8*np.abs(b)));error=max(error,float(e.max()));nonzero+=int(np.count_nonzero(b));terms.append(float(b@b));checked+=count
            p.require(f.read(1)==g.read(1)==b'','Full partial-map EOF')
        p.require(over==0 and nonzero>0 and checked==156042224,'CPU-source storage equivalent for two complete maps only')
        import math
        rows.append(dict(group=group,old_binding=old,new_binding=new,coordinates=checked,max_error=error,over_tolerance=over,byte_identical=old['sha256']==new['sha256'],nonzero_coordinates=nonzero,squared_norm=math.fsum(terms)))
    oldtext=(ROOT/'assets/probe_e304_restoration_physical_v1.py').read_text(encoding='utf8');newtext=(ROOT/p.SOURCE).read_text(encoding='utf8')
    oldworker=next(n for n in ast.parse(oldtext).body if isinstance(n,ast.FunctionDef) and n.name=='worker');newworker=next(n for n in ast.parse(newtext).body if isinstance(n,ast.FunctionDef) and n.name=='worker');expected=ast.get_source_segment(oldtext,oldworker)
    for before,after in [('model.to(opt.device).eval().double()','model.eval().double().cpu()'),('state={n:torch.from_numpy(B1[n]).to(v.device) for n,v in buffers.items()}','state={n:torch.from_numpy(B1[n]).to(opt.device) for n,v in buffers.items()}'),('state[n]=(v.detach()+torch.from_numpy(delta.reshape(tuple(v.shape))).to(v.device)).requires_grad_(True)','state[n]=(v.detach()+torch.from_numpy(delta.reshape(tuple(v.shape)))).to(opt.device).requires_grad_(True)')]:expected=expected.replace(before,after)
    p.require(ast.dump(ast.parse(expected).body[0])==ast.dump(newworker),'Actual worker only storage operations changed')
    a=facts[1]['completed_stages'];backward_mean=(a[2]['seconds']+a[3]['seconds'])/2
    # This estimate uses completed actual execution stages, not the deliberately stopped duration.
    stage_estimate=a[0]['seconds']+a[1]['seconds']+6*backward_mean
    p.require(stage_estimate>1080,'Six actual-stage projection exceeds old worker budget before loading/export/cleanup')
    for ns in ('logs/e304_restoration_proposal_20261014','logs/e304_restoration_proposal_20261014_r2'):
        p.require(not (ROOT/ns/'consumed_v1.json').exists() and not (ROOT/ns/'proposal_review_v1.json').exists(),'No partial-map projection consumption')
    p.require(not (ROOT/'logs/e304_restored_finite_20261014').exists() and not (ROOT/'logs/e304_restored_finite_20261014_r2').exists(),'No incomplete new finite point')
    report=dict(status='RESOURCE_PROJECTION_STOP_TWO_CASES_ONLY_NO_SIX_MAP_ADMISSION',runs=facts,two_complete_maps_storage_comparison=rows,
        comparison_coordinates=312084448,actual_new_complete_parameter_VJPs=4,unique_groups_complete=2,full_six_group_collection_complete=False,
        completed_actual_call_lower_bound_per_field=6400,actual_total_call_count=None,new_corrected_proposal_created=False,new_finite_point_executed=False,
        projected_six_stage_seconds_excluding_loading_exports_and_cleanup=stage_estimate,old_worker_cap_seconds=1080,
        requires_new_budget_contract=True,new_budget_authorized=False,optimizer_updates=0,cumulative_prior_actual_updates=6,
        scientific_gate_and_old_candidate_STOP_unchanged=True,CPU_seconds=time.monotonic()-started,peak_CPU_RSS_bytes=peak)
    print(json.dumps(dict(status=report['status'],stage_seconds=stage_estimate,map_errors=[r['max_error'] for r in rows],binding=p.save('partial_resource_stop_review_v1.json',report))))
if __name__=='__main__':main()
