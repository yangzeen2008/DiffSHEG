"""CPU RK4 algebra and known-region/noise readback for all saved traces."""
from pathlib import Path
import hashlib,json
import numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/c010_actual_ODE_trace_20261022'


def read(p):return json.loads(Path(p).read_text('utf-8'))


def main():
    plan=read(OUT/'execution_plan_v1.json');report=read(OUT/'runtime/worker_report_v1.json')
    maximum=0.;projection_max=0.;difference3_max=0.;model_time_error=0.;count=0
    for row in report['replays']:
        p=ROOT/row['trace_binding']['path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==row['trace_binding']['sha256']
        with np.load(p,allow_pickle=False) as z:t={k:z[k].copy() for k in z.files}
        x,v,grid=t['x_k1'],t['v_stages'],t['solver_grid'];known=t['known_mask'];free=~known
        assert x.shape==(50,34,192) and v.shape==(50,4,34,192)
        assert np.array_equal(x[0][free],t['initial_noise'][free])
        assert np.array_equal(t['final'][known],t['known_context'][known])
        for i in range(50):
            dt=float(grid[i+1])-float(grid[i])
            update=np.float32(dt/6.)*(v[i,0]+2*v[i,1]+2*v[i,2]+v[i,3])
            reconstructed=x[i]+update
            actual=x[i+1] if i<49 else t['final']
            maximum=max(maximum,float(np.max(np.abs(reconstructed[free]-actual[free]))))
            truth=np.float32(1.-float(grid[i]))*t['known_context']+np.float32(float(grid[i]))*t['prefix_noise']
            if known.any():projection_max=max(projection_max,float(np.max(np.abs(x[i][known]-truth[known]))))
            expected=[float(grid[i]),float(grid[i])+dt*.5,float(grid[i])+dt*.5,float(grid[i+1])]
            model_time_error=max(model_time_error,float(np.max(np.abs(t['times'][i]-expected))))
            # Free temporal third differences: indices20:30 for conditional,0:30 for first.
            start=20 if known.any() else 0
            direct=np.diff(actual[start:30,:141].astype(float),n=3,axis=0)
            composed=np.diff(x[i,start:30,:141].astype(float),n=3,axis=0)+np.diff(update[start:30,:141].astype(float),n=3,axis=0)
            difference3_max=max(difference3_max,float(np.max(np.abs(direct-composed))))
            count+=1
    assert count==800 and maximum<2e-5 and projection_max<2e-6 and difference3_max<1e-4 and model_time_error<2e-7
    result=dict(status='ALL800_RK4_UPDATES_AND_PROJECTIONS_READBACK_PASS',steps=count,
        max_free_state_update_abs_error=maximum,max_known_projection_abs_error=projection_max,
        max_free_coordinate_temporal3_additivity_abs_error=difference3_max,max_model_time_rounding_error=model_time_error,
        caveat='Float32 saved fields and CPU arithmetic checked with fixed tolerances. Coordinate difference additivity is not physical world-hand jerk attribution.',new_model_calls=0,new_updates=0)
    with (OUT/'integration_readback_v1.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
