# -*- coding: utf-8 -*-
"""Freeze one existing parameter direction and stream both real full-map pairings."""
from pathlib import Path
import hashlib,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
NS='logs/e312_parameter_direction_basis_20261015';OUT=ROOT/NS
SOURCE='assets/prepare_e312_parameter_direction_v1.py'
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,sort_keys=True,allow_nan=False)
    return c.snapshot(NS+'/'+name)['binding']
def main():
    c.framework_free();c.require(not OUT.exists(),'Fresh fixed one-direction pairing preparation')
    start=time.monotonic()
    actual=json.loads((ROOT/'logs/e311_single_region_cost_20261015/author_review_v1.json').read_bytes())
    worker=json.loads((ROOT/'logs/e311_single_region_cost_20261015/worker_result_v1.json').read_bytes())
    basis=json.loads((ROOT/'logs/e299_quality_direction_basis_20261014/basis_review_v1.json').read_bytes())
    direction=next(x for x in basis['directions'] if x['name']=='joint_Adam')['binding']
    c.require(actual['status']=='PASS_SINGLE_REGION_TWO_REAL_PARAMETER_PATHS_COST_DIAGNOSTICS_ONLY'
        and actual['selected_region']=='left_fingers/0:60' and actual['over_tolerance_coordinates']==0,'Real complete region maps reviewed')
    bindings=[direction]+[x['binding'] for x in actual['map_reviews']]+[c.snapshot(x)['binding'] for x in (
        SOURCE,'logs/e311_single_region_cost_20261015/author_review_v1.json',
        'logs/e311_single_region_cost_20261015/worker_result_v1.json',
        'logs/e299_quality_direction_basis_20261014/basis_review_v1.json')]
    for b in bindings:c.require(c.snapshot(b['path'])['binding']==b,'Fixed actual full input file bytes')
    OUT.mkdir();plan=dict(status='FROZEN_ONE_REGION_ONE_EXISTING_PARAMETER_DIRECTION',bindings=bindings,
        direction_binding=direction,region='left_fingers/0:60',anchor_hash=actual['temporary_anchor_hash'],
        direction_name='joint_Adam',direction_selection='Previously fixed source Adam unit direction, no selection from new normal or quality',
        fixed_h=[1e-4,5e-5],derivative_abs=1e-7,derivative_rel=1e-4,
        central_difference=True,expected_parameter_coordinates=156042224,CPU_seconds=120,CPU_RSS_bytes=1<<30,
        derivative_steps_NOT_training_scales=True,new_GPU_calls=0,new_parameter_VJPs=0,new_solutions=0,optimizer_updates=0)
    save('CPU_plan_v1.json',plan)
    os.environ['OPENBLAS_NUM_THREADS']='1';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-start<120 and peak<1<<30,'Fixed bounded CPU full-map pairing')
    inputs=[(ROOT/b['path']).open('rb') for b in bindings[:3]];squares=[];dots=[[],[]];hashes=[hashlib.sha256(),hashlib.sha256()];count=0
    try:
        for item in worker['named_layout']:
            for h in hashes:h.update(item['name'].encode());h.update(str(tuple(item['shape'])).encode())
            for offset in range(0,item['count'],65536):
                budget();n=min(65536,item['count']-offset);d,g0,g1=[np.fromfile(f,dtype=np.float64,count=n) for f in inputs]
                c.require(all(x.size==n and np.isfinite(x).all() for x in (d,g0,g1)),'Every actual direction and map coordinate finite')
                squares.append(float(d@d))
                for i,g in enumerate((g0,g1)):dots[i].append(float(g@d));hashes[i].update(memoryview(g).cast('B'))
                count+=n
        c.require(all(f.read(1)==b'' for f in inputs),'All full input EOF')
    finally:
        for f in inputs:f.close()
    products=[math.fsum(x) for x in dots];norm2=math.fsum(squares)
    c.require(count==156042224 and math.isclose(norm2,1.,abs_tol=1e-12,rel_tol=1e-10),'Exact complete fixed unit direction')
    c.require(all(h.hexdigest()==m['named_digest'] for h,m in zip(hashes,worker['gradient_maps'])),'Complete named maps match actual producer')
    c.require(abs(products[0]-products[1])<=1e-10+1e-8*max(map(abs,products)),'Both real gradient-direction pairings agree')
    for b in bindings:c.require(c.snapshot(b['path'])['binding']==b,'Frozen inputs unchanged after full stream')
    budget();report=dict(status='PASS_COMPLETE_ONE_REGION_FIXED_DIRECTION_PAIRINGS_ONLY',plan_binding=c.snapshot(NS+'/CPU_plan_v1.json')['binding'],
        direction_binding=direction,selected_region=plan['region'],anchor_hash=plan['anchor_hash'],
        coordinates=count,parameter_tensors=len(worker['named_layout']),direction_norm_squared=norm2,
        bank_parameter_directional_product=products[0],direct_parameter_directional_product=products[1],
        pair_error=abs(products[0]-products[1]),fixed_h=plan['fixed_h'],derivative_abs=1e-7,derivative_rel=1e-4,
        numerical_parameter_checks_completed=0,new_parameter_points=0,new_GPU_calls=0,new_VJPs=0,new_solutions=0,new_updates=0,
        training_admitted=False,quality='NOT_EVALUATED',CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak)
    print(json.dumps(dict(status=report['status'],products=products,binding=save('pairing_review_v1.json',report))))
if __name__=='__main__':main()
