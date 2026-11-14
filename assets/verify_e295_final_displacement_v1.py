"""File-only final displacement check against the original source proposals."""
from pathlib import Path
import json,math,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as p
NS='logs/e295_stream_proposal_review_20261014';OUT=ROOT/NS


def main():
    r=json.loads((OUT/'proposal_review_v1.json').read_bytes());plan=json.loads((OUT/'offline_plan_v1.json').read_bytes())
    p.require(r['independent_Adam_over_tolerance_counts']==dict(uA=0,uB=0),'Complete two native Adam formula checks')
    for b in plan['input_bindings']+plan['protected_bindings']+[r['final_map_binding']]:
        p.require(p.snapshot(b['path'])['binding']==b,'All bound files unchanged')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    inputs=plan['input_bindings'];q=inputs[0];u=inputs[4];v=r['final_map_binding'];partial=r['incomplete_old_final_binding']
    N=r['parameter_coordinates'];eta=r['final_projection_multiplier'];terms=[];correction=[];maximum=prefix_error=0.
    partial_count=partial['bytes']//8;offset=0
    with (ROOT/q['path']).open('rb') as af,(ROOT/u['path']).open('rb') as uf,(ROOT/v['path']).open('rb') as vf,(ROOT/partial['path']).open('rb') as pf:
        while offset<N:
            count=min(131072,N-offset)
            a=np.fromfile(af,dtype=np.float64,count=count);base=np.fromfile(uf,dtype=np.float64,count=count);final=np.fromfile(vf,dtype=np.float64,count=count)
            p.require(all(x.size==count and np.isfinite(x).all() for x in (a,base,final)),'All final coordinate data finite')
            diff=np.abs(final-(base-eta*a));maximum=max(maximum,float(diff.max()))
            p.require(maximum<1e-12,'Every final coordinate implements frozen halfspace projection')
            terms.append(float(np.sum(a*final)));correction.append(float(np.sum((final-base)**2)))
            remaining=min(count,max(0,partial_count-offset))
            if remaining:
                prior=np.fromfile(pf,dtype=np.float64,count=remaining)
                p.require(prior.size==remaining,'Read original failed prefix exactly')
                prefix_error=max(prefix_error,float(np.max(np.abs(prior-final[:remaining]))))
            offset+=count
        p.require(all(f.read(1)==b'' for f in (af,uf,vf,pf)),'Every complete file and original partial prefix addressed')
    dot=math.fsum(terms);corr=math.fsum(correction)
    p.require(abs(dot)<1e-10 and abs(dot-r['final_displacement_pairing'])<1e-10,'Independent final one-constraint feasibility')
    p.require(prefix_error<1e-12,'Separate completion uses the original failed final formula')
    p.require(math.isclose(corr,r['final_correction_squared_norm'],rel_tol=1e-8,abs_tol=1e-10),'Complete correction norm parity')
    result=dict(status='PASS_FINAL156M_FILE_COORDINATES_AND_ORIGINAL_PARTIAL_PREFIX',
        source_binding=p.snapshot('assets/verify_e295_final_displacement_v1.py')['binding'],
        final_map_binding=v,complete_coordinates=N,old_partial_prefix_coordinates=partial_count,
        final_coordinate_max_error=maximum,old_partial_prefix_max_error=prefix_error,
        final_activity_pairing=dot,correction_squared_norm=corr,torch_imported='torch' in sys.modules,
        new_model_updates=0,training_admitted=False,
        interpretation='File-only re-read, same author. The feasible signed vector is '
                       'not an executed optimizer step or finite animation guarantee.')
    with (OUT/'final_file_review_v1.json').open('x',encoding='utf8') as f:
        json.dump(result,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
    print(json.dumps(dict(status=result['status'],pairing=dot,prefix_error=prefix_error,
        binding=p.snapshot(NS+'/final_file_review_v1.json')['binding'])))


if __name__=='__main__':main()
