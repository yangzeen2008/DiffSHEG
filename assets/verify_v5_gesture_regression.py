"""Independent quaternion-composition verification of E139 pose localization."""
from pathlib import Path
import json
import hashlib
import importlib.util
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_gesture_isolation_v3'
OUT=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/gesture_regression_v1'


def main():
    result=json.loads((OUT/'summary.json').read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(SOURCE/'evaluation_data.npz')==result['data_sha256']
    assert sha(ROOT/'assets/analyze_v5_gesture_regression.py')==result['source_sha256']
    spec=importlib.util.spec_from_file_location('layout',ROOT/'datasets/beat_bvh_layout.py')
    layout=importlib.util.module_from_spec(spec);spec.loader.exec_module(layout)
    names=layout.CANONICAL_SPINE_NECK_141_JOINTS
    groups={'finger':[i for i,n in enumerate(names) if n.startswith(('RHand','LHand')) and n not in ('RHand','LHand')],
            'arm':[i for i,n in enumerate(names) if n in ('RShoulder','RArm','RArm1','RHand','LShoulder','LArm','LArm1','LHand')]}
    bank=np.load(SOURCE/'evaluation_data.npz')
    def rotations(x):
        aa=x[:,:,:,:141]*np.maximum(bank['aa_std'],.01)+bank['aa_mean']
        return Rotation.from_rotvec(aa.reshape(-1,3))
    gt=rotations(bank['target']);checks=0
    for model in ('e9','gesture_only'):
        for mode in ('teacher','rolling'):
            path=SOURCE/f'{model}_{mode}.npy'
            assert sha(path)==result['input_hashes'][path.name]
            relative=gt.inv()*rotations(np.load(path))
            # Quaternion composition is independent of the report's matrix product.
            angles=np.rad2deg(relative.magnitude()).reshape(5,20,34,47)[:,:,20:30]
            for group,ids in groups.items():
                squared=angles[...,ids]**2
                saved=result['models'][model][mode][group]
                np.testing.assert_allclose(np.sqrt(squared.mean()),saved['global']['rms_deg'],rtol=1e-10,atol=1e-10);checks+=1
                np.testing.assert_allclose(np.sqrt(squared.mean((2,3))),saved['chain_window_rms'],rtol=1e-10,atol=1e-10);checks+=100
                for k,j in enumerate(ids):
                    np.testing.assert_allclose(np.sqrt(squared[...,k].mean()),saved['joint_rms'][names[j]],rtol=1e-10,atol=1e-10);checks+=1
                for phase,idx in {'first':[0],'early':list(range(1,5)),'middle':list(range(5,10)),'late':list(range(10,20))}.items():
                    np.testing.assert_allclose(np.sqrt(squared[:,idx].mean()),saved['phases'][phase]['rms_deg'],rtol=1e-10,atol=1e-10);checks+=1
    verification={'status':'PASS','independent_pose_scalars_checked':checks,'method':'Quaternion composition vs archived matrix-relative rotation implementation',
        'report_sha256':sha(OUT/'summary.json'),'verifier_sha256':sha(Path(__file__)),'new_model_windows':0,'optimizer_updates':0}
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    print(json.dumps(verification))


if __name__=='__main__':main()
