"""Read-only residual metrics for finished matched v4/v5 inference; no smoothing."""
import json
from pathlib import Path
import numpy as np
import analyze_full_validation_transitions as m
from diagnose_principal_jitter import matrices,velocity,rms

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'


def main():
    target=OUT/'residuals.json'
    if target.exists():raise FileExistsError(target)
    assert (OUT/'complete.json').exists()
    jobs=json.loads((OUT/'jobs.json').read_text())
    old=json.loads((ROOT/'bvh_output/root_motion_validation/principal_v4/download.json').read_text())
    stats=ROOT/'bvh_output/root_motion_validation/principal_v4/metadata/train/bvh_rot'
    mean=np.load(stats/'bvh_mean.npy');std=np.load(stats/'bvh_std.npy')
    gt=Path(jobs[0]['root'])
    chains=[(i,i+20) for i in range(0,100,20)]
    arms=[list(m.CANONICAL_SPINE_NECK_141_JOINTS).index(n) for n in m.ARM_JOINTS]
    groups={'all':list(range(51)),
        'mouth_jaw':[i for i,n in enumerate(m.FACE_COEFFICIENTS) if n.startswith(('mouth','jaw'))],
        'upper_face':[i for i,n in enumerate(m.FACE_COEFFICIENTS) if not n.startswith(('mouth','jaw'))]}
    report={'scope':'100 matched windows, generated frames [20,30); strict interior derivatives; no filtering',
        'candidates':{},'limits':'Coefficient groups are operational, not perceptual face quality; one seed; teacher uses both GT modalities.'}
    for label,path in [('gt',gt),('v4',ROOT/old[1]['root']),('v5A',Path(jobs[1]['root'])),('v5A_gt_prefix',Path(jobs[2]['root']))]:
        pose,names=m.load_windows(path/'gesture');face,face_names=m.load_windows(path/'expression')
        assert names==face_names and m.chain_slices(path,gt,100)==chains
        rot=matrices(pose,mean,std)
        v=velocity(rot[:,20:30]);j=np.diff(v,n=2,axis=1)
        if label=='gt':gtface=face;gtj=j
        item={'arm_interior_jerk_rms':rms(j[:,:,arms]),
            'arm_interior_jerk_ratio_to_gt':rms(j[:,:,arms])/rms(gtj[:,:,arms]),
            'per_chain_arm_interior_jerk_ratio_to_gt':[rms(j[a:b,:,arms])/rms(gtj[a:b,:,arms]) for a,b in chains],
            'expression_mse':{g:float(np.mean((face[:,20:30,idx]-gtface[:,20:30,idx])**2)) for g,idx in groups.items()},
            'expression_jerk_ratio_to_gt':rms(np.diff(face[:,20:30],n=3,axis=1))/rms(np.diff(gtface[:,20:30],n=3,axis=1)),
            'expression_std_ratio_to_gt':float(np.mean(np.std(face[:,20:30].reshape(-1,51),axis=0))/np.mean(np.std(gtface[:,20:30].reshape(-1,51),axis=0))),
            'expression_significant_out_of_range_rate':float(np.mean((face[:,20:30]<-.01)|(face[:,20:30]>1.01)))}
        m.OVERLAP,m.LOOKAHEAD=20,4
        chunks={'seam':[],'interior':[]}
        for seq in m.stitch(pose,chains)[0]:
            vel=m.velocity_vectors(m.rotation_matrices(seq,mean,std));jerk=np.diff(vel,n=2,axis=0)
            t=np.arange(3,len(seq))
            chunks['seam'].append(jerk[(t>=30)&(t%10<=2)][:,arms])
            chunks['interior'].append(jerk[(t>=30)&(t%10>2)][:,arms])
        item['rolling_jerk_rms']={k:rms(np.concatenate(v)) for k,v in chunks.items()}
        if label=='gt':gtseams=item['rolling_jerk_rms']
        item['rolling_jerk_ratio_to_gt']={k:v/gtseams[k] for k,v in item['rolling_jerk_rms'].items()}
        report['candidates'][label]=item
    target.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
