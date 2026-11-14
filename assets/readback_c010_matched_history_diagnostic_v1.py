"""Read raw-window metrics from earlier joined positions and matrix pose distances."""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_matched_history_diagnostic_20261022_retry4'


def read(p):return json.loads(Path(p).read_text('utf-8'))


def main():
    result=read(OUT/'physical_metrics_v1.json');plan=read(OUT/'execution_plan_v1.json')
    protocol=read(OUT/'scoring_protocol_v1.json')
    assert hashlib.sha256((ROOT/protocol['scorer']['path']).read_bytes()).hexdigest()==protocol['scorer']['sha256']
    maximum=0.;pose_max=0.;checked=0
    with np.load(ROOT/'logs/c010_reported_motion_localization_20261022/localized_arrays_v1.npz',allow_pickle=False) as old:
        with np.load(OUT/'runtime/diagnostic_outputs_v1.npz',allow_pickle=False) as outputs:
            for row in result['rows']:
                si,seed,wi=row['source_index'],row['seed'],row['window_index']
                if row['condition']!='raw':continue
                # Independent source positions predate this entire diagnostic.
                joined=old[f's{si}_E9_{seed}_positions'][:,1:]
                b=20+wi*10;p=joined[b-20:b+10]
                a=(p[2:]-2*p[1:-1]+p[:-2])*225
                j=(p[3:]-3*p[2:-1]+3*p[1:-2]-p[:-3])*3375
                for metric,values,support in (
                    ('seam_hand_acceleration_RMS',a,[18,19]),
                    ('seam_hand_jerk_RMS',j,[17,18,19]),
                    ('interior_hand_acceleration_RMS',a,list(range(20,28))),
                    ('interior_hand_jerk_RMS',j,list(range(20,27)))):
                    actual=float(np.sqrt(np.mean(np.sum(values[support]**2,axis=-1))))
                    maximum=max(maximum,abs(actual-row['metrics'][metric]))
                group=next(g for g in plan['groups'] if g['source_index']==si)
                with np.load(ROOT/group['bank'],allow_pickle=False) as bank:
                    mean,std=bank['aa_mean'].astype(float),bank['aa_std'].astype(float)
                    target=bank['target'][group['batch_index'],wi,20:30,:141].astype(float)
                # All47 pose readback uses explicit relative matrices and atan2, not Rotation.magnitude.
                raw=outputs[f's{si}_seed{seed}_w{wi}_raw'][20:30,:141].astype(float)
                left=Rotation.from_rotvec((raw*std+mean).reshape(-1,3)).as_matrix()
                right=Rotation.from_rotvec((target*std+mean).reshape(-1,3)).as_matrix()
                rel=left.transpose(0,2,1)@right
                skew=np.stack((rel[:,2,1]-rel[:,1,2],rel[:,0,2]-rel[:,2,0],rel[:,1,0]-rel[:,0,1]),axis=-1)/2
                angle=np.rad2deg(np.arctan2(np.linalg.norm(skew,axis=-1),(np.trace(rel,axis1=1,axis2=2)-1)/2))
                error=float(np.sqrt(np.mean(angle**2)))
                pose_max=max(pose_max,abs(error-row['metrics']['all_generated_pose_GT_RMS_deg']))
                checked+=1
    assert checked==12 and maximum<1e-9 and pose_max<1e-9
    for b in plan['input_bindings']:
        path=ROOT/b['path'];h=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(1<<20),b''):h.update(block)
        assert h.hexdigest()==b['sha256'] and path.stat().st_size==b['bytes'],b['path']
    record=dict(status='MATCHED_DIAGNOSTIC_RAW_METRICS_INDEPENDENT_READBACK_PASS',
        raw_windows_checked=checked,max_hand_derivative_RMS_abs_error=maximum,
        max_all_joint_pose_RMS_error_deg=pose_max,all_frozen_inputs_unchanged=True,
        boundary='Derivative readback uses pre-existing joined source positions and explicit finite differences. Pose uses matrix formula with shared SciPy conversion. This independently checks raw support/units, not every GT-history/proxy FK implementation.',
        optimizer_updates=0,new_model_calls=0)
    with (OUT/'independent_readback_v1.json').open('x',encoding='utf-8') as f:
        json.dump(record,f,ensure_ascii=False,indent=2)
    print(json.dumps(record,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
