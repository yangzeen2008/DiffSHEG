"""Independent quaternion check of E141 matrices, supports and energy accounting."""
import importlib.util
import json
from pathlib import Path
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1'
OUT=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_regression_v1'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    summary=json.loads((OUT/'summary.json').read_text())
    for rel,digest in {**summary['input_hashes'],**summary['code_hashes']}.items():assert sha(ROOT/rel)==digest,rel
    spec=importlib.util.spec_from_file_location('layout',ROOT/'datasets/beat_bvh_layout.py')
    layout=importlib.util.module_from_spec(spec);spec.loader.exec_module(layout)
    names=layout.CANONICAL_SPINE_NECK_141_JOINTS
    fingers=[i for i,n in enumerate(names) if n.startswith(('RHand','LHand')) and n not in ('RHand','LHand')]
    groups={'finger':fingers,'right_finger':[j for j in fingers if names[j][0]=='R'],'left_finger':[j for j in fingers if names[j][0]=='L'],
            'arm':[i for i,n in enumerate(names) if n in ('RShoulder','RArm','RArm1','RHand','LShoulder','LArm','LArm1','LHand')]}
    assert len(fingers)==36 and len(groups['arm'])==8
    bank=np.load(SOURCE/'evaluation_data.npz');checks=0;errors={}
    def rotations(x):return Rotation.from_rotvec((x[...,:141]*np.maximum(bank['aa_std'],.01)+bank['aa_mean']).reshape(-1,3))
    truth=rotations(bank['target'])
    def equal(a,b):
        nonlocal checks
        np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-9);checks+=np.asarray(a).size
    for model in ('e9','gesture_only'):
        errors[model]={}
        for mode in ('teacher','rolling'):
            # Quaternion product, independent of the analysis matrix multiplication.
            vec=np.rad2deg((truth.inv()*rotations(np.load(SOURCE/f'{model}_{mode}.npy'))).as_rotvec()).reshape(5,20,34,47,3)[:,:,20:30]
            errors[model][mode]=vec
            for group,ids in groups.items():
                x=vec[...,ids,:];angle2=np.square(x).sum(-1)
                saved=summary['models'][model][mode][group]
                equal(np.sqrt(angle2.mean()),saved['global']['rms_deg'])
                equal(np.sqrt(angle2.mean((2,3))),saved['chain_window_rms'])
                for ci in range(5):
                    for phase,idx in {'overall':list(range(20)),'first':[0],'early':list(range(1,5)),'middle':list(range(5,10)),'late':list(range(10,20))}.items():
                        q=x[ci:ci+1,idx];entry=saved['chains'][ci]['overall'] if phase=='overall' else saved['chains'][ci]['phases'][phase]
                        mean=q.mean(2,keepdims=True)
                        equal(np.sqrt(np.square(q).sum(-1).mean()),entry['rms_deg'])
                        equal(np.square(mean).sum(-1).mean(),entry['mean_residual_energy_deg2'])
                        equal(np.square(q-mean).sum(-1).mean(),entry['centered_residual_energy_deg2'])
    for support in summary['failure_supports']:
        ci=[0,1000,2000,3000,4000].index(support['start']);indices=support['offsets']
        for mode in ('teacher','rolling'):
            a,b=[errors[m][mode][ci:ci+1,indices][...,fingers,:] for m in ('e9','gesture_only')]
            for k,entry in enumerate(support['modes'][mode]['joints_in_layout_order']):
                x,y=a[:,:,:,k],b[:,:,:,k]
                equal(np.square(y).sum(-1).mean()-np.square(x).sum(-1).mean(),entry['delta_mse_deg2'])
                delta=y-x
                equal(2*(x*delta).sum(-1).mean(),entry['residual_alignment_term_deg2'])
                equal(np.square(delta).sum(-1).mean(),entry['residual_step_energy_deg2'])
    for mode in ('teacher','rolling'):
        a,b=[errors[m][mode][...,fingers,:] for m in ('e9','gesture_only')]
        d=np.square(b).sum(-1)-np.square(a).sum(-1)
        equal(d.mean(),summary['finger_energy_change'][mode]['global']['delta_mse_deg2'])
        equal(sum(row['overall']['delta_mse_deg2'] for row in summary['finger_energy_change'][mode]['chains'])/5,d.mean())
        equal(sum(row['signed_global_energy_share'] for row in summary['finger_energy_change'][mode]['chains']),1)
    receipt={'status':'PASS','independent_scalar_checks':int(checks),'method':'quaternion composition versus matrix residuals; phase/side/joint accounting identities',
        'summary_sha256':sha(OUT/'summary.json'),'verifier_sha256':sha(Path(__file__)),'new_model_windows':0,'optimizer_updates':0}
    (OUT/'verification.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))


if __name__=='__main__':main()
