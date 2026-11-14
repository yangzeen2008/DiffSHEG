"""Independently stream the two completed old maps against the CPU-source revision."""
from pathlib import Path
import json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e304_restoration_physical_r2 as p
def main(mode):
    old='logs/e304_restoration_physical_20261014';source='assets/audit_e304_storage_equivalence_v1.py'
    if mode=='prepare':
        outcome=json.loads((ROOT/old/'actual_outcome_v1.json').read_bytes());c=outcome['owned_cleanup']
        p.require(c['job_empty'] and c['job_close']['closed'] and not c['failure_facts'] and outcome['errors']==[dict(type='RuntimeError',message='Owned STOP')],'Original resource projection STOP and owned closure preserved')
        # Bind only complete exported maps; no unfinished third VJP is accepted.
        maps=[p.snapshot(old+'/'+g+'_gradients.bin')['binding'] for g in ('left_arm','left_fingers')]
        p.require(all(b['bytes']==156042224*8 for b in maps),'Two complete old files only')
        result=dict(status='FROZEN_TWO_COMPLETE_PARTIAL_MAP_STORAGE_EQUIVALENCE',source_binding=p.snapshot(source)['binding'],old_map_bindings=maps,
            old_outcome_binding=p.snapshot(old+'/actual_outcome_v1.json')['binding'],abs_tolerance=1e-10,rel_tolerance=1e-8,CPU_seconds=180,CPU_RSS_bytes=2<<30,
            full_old_collection_completed=False,old_actual_model_calls_unknown=True,old_completed_stage_calls_lower_bound=3200,old_source_state_restoration_not_confirmed=True,
            rule='Compare both old complete named maps to matching r2 full maps, every coordinate. No finite candidate acceptance or budget increase.')
        print(json.dumps(dict(binding=p.save('storage_equivalence_plan_v1.json',result))));return
    plan=p.load('storage_equivalence_plan_v1.json');p.require(p.snapshot(source)['binding']==plan['source_binding'],'Frozen storage equality review');review=p.load('author_review_v1.json');p.require(review['status']=='PASS_ALL42_SIX_RESTORATION_PARAMETER_MAPS_DIAGNOSTICS_ONLY','New complete collection already reviewed')
    for b in plan['old_map_bindings']+[plan['old_outcome_binding']]:p.require(p.snapshot(b['path'])['binding']==b,'Closed original partial evidence unchanged')
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    started=time.monotonic();proc=psutil.Process();peak=0;results=[]
    for original in plan['old_map_bindings']:
        group=Path(original['path']).name.removesuffix('_gradients.bin');new=next(r['binding'] for r in review['full_maps'] if r['group']==group);p.require(p.snapshot(new['path'])['binding']==new,'New complete map bound');checked=0;over=0;maxerror=0.
        with (ROOT/original['path']).open('rb') as f,(ROOT/new['path']).open('rb') as g:
            for start in range(0,156042224,65536):
                peak=max(peak,proc.memory_info().rss);p.require(time.monotonic()-started<180 and peak<2<<30,'CPU storage comparison bounded')
                count=min(65536,156042224-start);a=np.fromfile(f,dtype=np.float64,count=count);b=np.fromfile(g,dtype=np.float64,count=count);p.require(a.size==b.size==count and np.isfinite(a).all() and np.isfinite(b).all(),'All old/new map coordinates')
                error=np.abs(a-b);tol=plan['abs_tolerance']+plan['rel_tolerance']*np.abs(b);over+=int(np.count_nonzero(error>tol));maxerror=max(maxerror,float(error.max()));checked+=count
            p.require(f.read(1)==g.read(1)==b'','Exact full map EOF')
        p.require(checked==156042224 and over==0,'Storage changes preserve both complete old VJPs');results.append(dict(group=group,old_binding=original,new_binding=new,coordinates=checked,over_tolerance=over,max_error=maxerror,byte_identical=original['sha256']==new['sha256']))
    report=dict(status='PASS_TWO_COMPLETE_MAPS_CPU_SOURCE_STORAGE_EQUIVALENCE_ONLY',rows=results,total_coordinates=312084448,CPU_seconds=time.monotonic()-started,peak_CPU_RSS_bytes=peak,
        old_partial_not_promoted_to_complete=True,old_actual_call_count_unknown=True,optimizer_updates=0)
    print(json.dumps(dict(binding=p.save('storage_equivalence_review_v1.json',report),rows=results)))
if __name__=='__main__':main(sys.argv[1])
