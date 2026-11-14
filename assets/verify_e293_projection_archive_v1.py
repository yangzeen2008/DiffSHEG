"""Independent file-only KKT/array verification; no torch/model imports."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import experimental_rollout_reconstruction_executor_e289_v1 as p
NS='logs/e293_activity_projection_audit_20261014';OUT=ROOT/NS


def main():
    plan=json.loads((OUT/'offline_plan_v1.json').read_bytes())
    review=json.loads((OUT/'projection_review_v1.json').read_bytes())
    prior=json.loads((ROOT/'logs/e292_centered_motion_audit_20261014/objective_review_v1.json').read_bytes())
    for b in plan['source_bindings']+plan['protected_bindings']+plan['material_bindings']+[review['array_binding']]:
        p.require(p.snapshot(b['path'])['binding']==b,'Immutable inputs and output arrays')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    changed=violations=energy_arrays=energy_values=projected_values=0;errors=[]
    with np.load(ROOT/review['array_binding']['path'],allow_pickle=False) as z, np.load(ROOT/prior['cotangent_binding']['path'],allow_pickle=False) as old:
        p.require(len(z.files)==374,'348 native energy gradients and 26 projections')
        for case in review['unit_reviews']:
            g=old[case['base_array']];got=z[case['projected_array']]
            p.require(got.shape==g.shape and got.dtype==np.float64 and np.isfinite(got).all(),'Complete projected output array')
            covered=np.zeros_like(g,dtype=np.int8);expected=g.copy();projected_values+=got.size
            for row in case['rows']:
                s,t,coords=row['start'],row['stop'],row['coordinates']
                q=z[row['energy_gradient_array']]
                p.require(q.shape==(1,t-s,len(coords)) and q.dtype==np.float64 and np.isfinite(q).all(),'Complete native energy support')
                covered[:,s:t,coords]+=1
                a=g[:,s:t,coords];den=float(np.sum(q*q));dot=float(np.sum(q*a))
                active=row['prediction_energy']<row['target_energy'] and dot>0 and den>0
                mu=dot/den if active else 0.
                expected[:,s:t,coords]=a-mu*q
                p.require(active==row['active'],'Actual active set re-read')
                corrected=float(np.sum(q*got[:,s:t,coords]))
                tol=1e-12+1e-10*float(np.linalg.norm(q))*float(np.linalg.norm(got[:,s:t,coords]))
                if row['prediction_energy']<row['target_energy'] and corrected>tol:violations+=1
                if active:p.require(abs(corrected)<=tol and mu>0,'Active KKT complementarity')
                if not case['labelled_control']:changed+=int(active)
                energy_arrays+=1;energy_values+=q.size
            p.require(int(covered.max())==1,'Non-overlapping constraint supports')
            err=float(np.max(np.abs(expected-got)));errors.append(err)
            p.require(err<1e-12 and np.array_equal(g[covered==0],got[covered==0]),'Full projection and untouched coordinates')
            pairing=float(np.sum(g*got));square=float(np.sum(got*got))
            p.require(abs(pairing-square)<=1e-12+1e-10*square,'Directional descent identity')
    p.require(violations==0 and changed==90 and energy_arrays==348 and projected_values==249600,'Independent final counts')
    result=dict(status='PASS_374_ARRAYS_DISJOINT_HALFSPACE_KKT_REVIEW',
        projection_binding=review['array_binding'],source_binding=p.snapshot('assets/verify_e293_projection_archive_v1.py')['binding'],
        total_arrays=374,energy_gradient_arrays=348,energy_gradient_coordinates=energy_values,
        projected_output_arrays=26,projected_output_coordinates=projected_values,
        physical_output_contraction_constraints_corrected=90,
        remaining_output_constraint_violations=violations,
        full_array_projection_max_error=max(errors),training_admitted=False,
        CPU_file_only=True,torch_imported='torch' in sys.modules,
        qualification='Separate file-only implementation by same author, not independent reviewer; '
                      'output halfspaces do not establish actual parameter or Adam behavior')
    with (OUT/'archive_review_v1.json').open('x',encoding='utf8') as f:
        json.dump(result,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
    print(json.dumps(dict(status=result['status'],energy_coordinates=energy_values,
        binding=p.snapshot(NS+'/archive_review_v1.json')['binding'])))


if __name__=='__main__':main()
