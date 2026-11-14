"""Independent quaternion-composition FK for all reported sampled/proxy rows."""
from pathlib import Path
import ast,json
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_matched_history_diagnostic_20261022_retry4'


def read(p):return json.loads(Path(p).read_text('utf-8'))


def quaternion_fk(aa,source):
    joint_at={n:j for j,n in enumerate(source['joint_nodes'])}
    rotations=[];points=[]
    for index,node in enumerate(source['nodes']):
        local=Rotation.from_rotvec(aa[:,joint_at[index]]) if index in joint_at else Rotation.from_quat(np.tile([0.,0.,0.,1.],(len(aa),1)))
        parent=node['parent']
        if parent<0:
            rotations.append(local);points.append(np.zeros((len(aa),3)))
        else:
            points.append(points[parent]+rotations[parent].apply(np.asarray(node['offset'])/100))
            rotations.append(rotations[parent]*local)
    indices={n['name']:i for i,n in enumerate(source['nodes'])}
    return np.stack([points[indices[n]] for n in ('LeftHand','RightHand')],axis=1)


def quaternion_pose(a,b):
    qa=Rotation.from_rotvec(a.reshape(-1,3)).as_quat().reshape(*a.shape[:-1],4)
    qb=Rotation.from_rotvec(b.reshape(-1,3)).as_quat().reshape(*b.shape[:-1],4)
    dot=np.abs(np.sum(qa*qb,axis=-1))
    return np.rad2deg(2*np.arccos(np.clip(dot,0,1)))


def main():
    data=read(OUT/'physical_metrics_v1.json');plan=read(OUT/'execution_plan_v1.json')
    tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf-8-sig'))
    node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets))
    names=ast.literal_eval(node.value)
    arms=[names.index(n) for n in ('RShoulder','RArm','RArm1','RHand','LShoulder','LArm','LArm1','LHand')]
    selected=data['rows']+data['first_window_rows']+data['single_pass_rows']
    max_dynamic=max_pose=max_amp=0.;checked=0
    with np.load(OUT/'runtime/diagnostic_outputs_v1.npz',allow_pickle=False) as output:
        for group in plan['groups']:
            si=group['source_index'];clip='Lawrence6' if si==3 else 'Lawrence108'
            source=read(ROOT/f'logs/c010_E9_{clip}_two_anchor_20261021/anchor_E1/render_plan_v1.json')['source']
            with np.load(ROOT/group['bank'],allow_pickle=False) as bank:
                mean,std=bank['aa_mean'].astype(float),bank['aa_std'].astype(float)
                targets=bank['target'][group['batch_index'],:4,:,:141].astype(float)
            for row in [r for r in selected if r['source_index']==si]:
                wi=row['window_index'];prefix=20 if wi else 0;end=30
                key=f's{si}_seed{row["seed"]}_w{wi}_{row["condition"]}'
                if 'tau' in row:key+=f'_tau{int(row["tau"]*100):02d}'
                aa=(output[key][:,:141].astype(float)*std+mean).reshape(34,47,3)
                gt=(targets[wi]*std+mean).reshape(34,47,3)
                p=quaternion_fk(aa,source)
                for order,label in ((1,'speed'),(2,'acceleration'),(3,'jerk')):
                    # Explicit binomial stencils, independent of np.diff implementation.
                    coeff=([1,-1],[1,-2,1],[1,-3,3,-1])[order-1]
                    derivative=sum(c*p[order-i:len(p)-i] for i,c in enumerate(coeff))*15**order
                    starts=np.arange(len(derivative));endpoints=starts+order
                    for region,mask in [('seam',(starts<prefix)&(endpoints>=prefix)&(endpoints<end)),
                                        ('interior',(starts>=prefix)&(endpoints<end))]:
                        if not mask.any():continue
                        value=float(np.sqrt(np.mean(np.sum(derivative[mask]**2,axis=-1))))
                        max_dynamic=max(max_dynamic,abs(value-row['metrics'][f'{region}_hand_{label}_RMS']))
                distances=quaternion_pose(aa[prefix:end],gt[prefix:end])
                for part,label in ((distances,'all_generated_pose_GT_RMS_deg'),(distances[:,arms],'arm_generated_pose_GT_RMS_deg')):
                    value=float(np.sqrt(np.mean(part**2)))
                    max_pose=max(max_pose,abs(value-row['metrics'][label]))
                q=Rotation.from_rotvec(aa[prefix:end,arms].reshape(-1,3)).as_quat().reshape(end-prefix,len(arms),4)
                dot=np.abs(np.einsum('ijc,kjc->ikj',q,q))
                amplitude=np.rad2deg(2*np.arccos(np.clip(dot,0,1)))
                value=float(np.sqrt(np.mean(amplitude**2)))
                max_amp=max(max_amp,abs(value-row['metrics']['generated_arm_pairwise_amplitude_deg']))
                checked+=1
    assert checked==112 and max_dynamic<1e-8 and max_pose<1e-6 and max_amp<1e-6
    result=dict(status='ALL112_SAMPLE_AND_PROXY_PHYSICAL_ROWS_QUATERNION_READBACK_PASS',rows_checked=checked,
        max_hand_dynamic_RMS_abs_error=max_dynamic,max_pose_RMS_abs_error_deg=max_pose,max_pairwise_amplitude_abs_error_deg=max_amp,
        boundary='Quaternion composition FK and explicit binomial stencils independently check all sampled, oracle and proxy rows. Shared SciPy conversion and skeleton conventions; not independent human naturalness review.',new_model_calls=0,optimizer_updates=0)
    with (OUT/'all_physical_rows_readback_v1.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
