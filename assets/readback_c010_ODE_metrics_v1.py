"""Independent quaternion-FK/binomial check of all800 endpoint estimate metrics."""
from pathlib import Path
import ast,json,runpy
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/c010_actual_ODE_trace_20261022'


def read(p):return json.loads(Path(p).read_text('utf-8'))


def main():
    m=runpy.run_path(str(ROOT/'assets/verify_c010_matched_history_alternatives_v1.py'),run_name='independent_quaternion_math')
    data=read(OUT/'physical_stage_metrics_v1.json');plan=read(OUT/'execution_plan_v1.json')
    tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf-8-sig'))
    node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets))
    names=ast.literal_eval(node.value);arms=[names.index(n) for n in ('RShoulder','RArm','RArm1','RHand','LShoulder','LArm','LArm1','LHand')]
    dynamic=pose=amplitude=0.;count=0
    with np.load(OUT/'endpoint_estimates_v1.npz',allow_pickle=False) as estimates:
        for group in plan['groups']:
            si=group['source_index'];clip='Lawrence6' if si==3 else 'Lawrence108'
            source=read(ROOT/f'logs/c010_E9_{clip}_two_anchor_20261021/anchor_E1/render_plan_v1.json')['source']
            with np.load(ROOT/group['bank'],allow_pickle=False) as bank:
                mean,std=bank['aa_mean'].astype(float),bank['aa_std'].astype(float)
                targets=bank['target'][group['batch_index'],:4,:,:141].astype(float)
            for row in [r for r in data['rows'] if r['source_index']==si]:
                wi=row['window_index'];prefix=20 if wi else 0;end=30
                norm=estimates[f's{si}_seed{row["seed"]}_w{wi}_endpoint_estimates'][row['step_index0']]
                aa=(norm[:,:141]*std+mean).reshape(34,47,3)
                gt=(targets[wi]*std+mean).reshape(34,47,3)
                p=m['quaternion_fk'](aa,source)
                for order,label in ((2,'acceleration'),(3,'jerk')):
                    coefficients=([1,-2,1],[1,-3,3,-1])[order-2]
                    d=sum(c*p[order-i:len(p)-i] for i,c in enumerate(coefficients))*15**order
                    starts=np.arange(len(d));ends=starts+order
                    for region,mask in [('interior',(starts>=prefix)&(ends<end)),('seam',(starts<prefix)&(ends>=prefix)&(ends<end))]:
                        if not mask.any():continue
                        value=float(np.sqrt(np.mean(np.sum(d[mask]**2,axis=-1))))
                        dynamic=max(dynamic,abs(value-row['metrics'][f'{region}_hand_{label}_RMS']))
                angles=m['quaternion_pose'](aa[prefix:end],gt[prefix:end])[:,arms]
                value=float(np.sqrt(np.mean(angles**2)))
                pose=max(pose,abs(value-row['metrics']['arm_generated_pose_GT_RMS_deg']))
                q=Rotation.from_rotvec(aa[prefix:end,arms].reshape(-1,3)).as_quat().reshape(end-prefix,8,4)
                dots=np.abs(np.einsum('ijc,kjc->ikj',q,q));angles=np.rad2deg(2*np.arccos(np.clip(dots,0,1)))
                value=float(np.sqrt(np.mean(angles**2)))
                amplitude=max(amplitude,abs(value-row['metrics']['generated_arm_pairwise_amplitude_deg']))
                count+=1
    assert count==800 and dynamic<1e-8 and pose<1e-6 and amplitude<1e-6
    result=dict(status='ALL800_PHYSICAL_STAGE_ROWS_QUATERNION_READBACK_PASS',rows=count,
        max_hand_dynamic_RMS_abs_error=dynamic,max_arm_pose_RMS_error_deg=pose,max_amplitude_error_deg=amplitude,
        caveat='Independent quaternion FK and explicit binomial differences, shared SciPy conversion and skeleton conventions. No independent human quality judgement.',new_model_calls=0,new_updates=0)
    with (OUT/'physical_stage_readback_v1.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
