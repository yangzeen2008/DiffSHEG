"""CPU-only saved-output E142 factorial contrasts and independent replay audit."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation
import run_v5_memorization_benchmark as b

ROOT=Path(__file__).resolve().parents[1]
SOURCE=b.BASE/'hand_field_preservation_remote_v1'
OUT=b.BASE/'hand_history_factorial_v1'


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def contrasts(cells,metric):
    a,b0,c,d=[cells[k][metric]**2 for k in ('e9__e9','gesture_only__e9','e9__gesture_only','gesture_only__gesture_only')]
    model=b0-a;history=c-a;interaction=d-b0-c+a
    np.testing.assert_allclose(model+history+interaction,d-a,rtol=1e-10,atol=1e-10)
    return {'model_on_e9_history_deg2':model,'history_on_e9_model_deg2':history,'interaction_deg2':interaction,
        'model_on_candidate_history_deg2':d-c,'history_on_candidate_model_deg2':d-b0,'diagonal_delta_deg2':d-a}


def main():
    protocol=read(OUT/'protocol.json');report=read(OUT/'report.json')
    assert report['status']=='COMPLETE_PENDING_CPU_ANALYSIS'
    assert report['new_windows']==100 and report['optimizer_updates']==0
    assert report['model_state_unchanged'] and report['same_face_all_cells']
    assert report['elapsed_seconds']<protocol['resources']['max_total_seconds']
    assert report['peak_allocated_mib']<=protocol['resources']['max_allocated_mib']
    assert sha(ROOT/'assets/probe_v5_hand_history_factorial.py')==protocol['probe_sha256']
    for rel,expected in {**protocol['input_hashes'],**protocol['production_source_hashes']}.items():assert sha(ROOT/rel)==expected,rel
    offsets=protocol['offsets'];starts=protocol['starts']
    bank=dict(np.load(SOURCE/'evaluation_data.npz',allow_pickle=False))
    target=bank['target'][:,offsets]
    def rotations(x):return Rotation.from_rotvec((x[...,:141]*np.maximum(bank['aa_std'],.01)+bank['aa_mean']).reshape(-1,3))
    truth=rotations(target)
    arrays={};metrics={};checks=0;prefixes={}
    for label in ('e9','gesture_only'):
        saved=np.load(SOURCE/f'{label}_rolling.npy')
        context=np.stack([saved[:,i-1,10:30] for i in offsets],axis=1)
        prefix_gt=target[:,:,:20]
        angles=np.rad2deg((rotations(prefix_gt).inv()*rotations(context)).magnitude()).reshape(5,5,20,47)
        prefixes[label]=np.sqrt(np.square(angles[...,b.FINGERS]).mean((2,3)))
        for model in ('e9','gesture_only'):
            key=model+'__'+label;path=OUT/(key+'.npy');assert sha(path)==report['output_hashes'][key]
            values=np.load(path,allow_pickle=False);arrays[key]=values
            assert values.shape==target.shape==(5,5,34,192) and np.isfinite(values).all()
            np.testing.assert_array_equal(values[:,:,:20],context)
            if model==label:np.testing.assert_array_equal(values,saved[:,offsets])
            angles=np.rad2deg((truth.inv()*rotations(values)).magnitude()).reshape(5,5,34,47)[:,:,20:30]
            metrics[key]=[]
            for ci in range(5):
                rows=[]
                for wi in range(5):
                    row=b.score(values[ci,wi:wi+1],target[ci,wi:wi+1],bank);row.pop('pass')
                    for group,ids in (('finger',b.FINGERS),('arm',b.ARMS)):
                        direct=float(np.sqrt(np.square(angles[ci,wi,:,ids]).mean()))
                        np.testing.assert_allclose(direct,row[group+'_pose_rms_deg'],rtol=1e-9,atol=1e-9);checks+=1
                    rows.append(row)
                metrics[key].append(rows)
    for arr in arrays.values():np.testing.assert_array_equal(arr[...,141:],arrays['e9__e9'][...,141:])
    cases=[]
    for ci,start in enumerate(starts):
        for wi,offset in enumerate(offsets):
            cells={key:metrics[key][ci][wi] for key in metrics}
            cases.append({'start':start,'offset':offset,'cells':cells,
                'prefix_finger_pose_rms_deg':{label:float(prefixes[label][ci,wi]) for label in prefixes},
                'finger':contrasts(cells,'finger_pose_rms_deg'),'arm':contrasts(cells,'arm_pose_rms_deg')})
    chains=[]
    for ci,start in enumerate(starts):
        cells={key:{metric:float(np.sqrt(np.mean([row[metric]**2 for row in metrics[key][ci]])))
            for metric in ('finger_pose_rms_deg','arm_pose_rms_deg')} for key in metrics}
        chains.append({'start':start,'cells':cells,'finger':contrasts(cells,'finger_pose_rms_deg'),
            'arm':contrasts(cells,'arm_pose_rms_deg')})
    pooled={key:{metric:float(np.sqrt(np.mean([row[metric]**2 for clip in metrics[key] for row in clip])))
        for metric in ('finger_pose_rms_deg','arm_pose_rms_deg')} for key in metrics}
    summary={'experiment':'E-142','status':'DESCRIPTIVE_FIXED_HISTORY_COMPLETE','offsets':offsets,'starts':starts,
        'cases':cases,'chains':chains,'pooled_cells':pooled,'pooled_finger_contrasts':contrasts(pooled,'finger_pose_rms_deg'),
        'pooled_arm_contrasts':contrasts(pooled,'arm_pose_rms_deg'),'model_windows':100,'optimizer_updates':0,
        'input_report_sha256':sha(OUT/'report.json'),'analysis_sha256':sha(Path(__file__)),
        'quality_gates_changed':False,'long_training_admitted':False,'sealed_outputs_read':False,
        'limits':protocol['limitations']+' All contrasts are squared physical rotation errors (degrees squared). Pooling uses equal windows/clips, not independent observations; these five offsets are a descriptive subsample of the earlier whole-chain result.'}
    verification={'status':'PASS','independent_pose_scalars_checked':checks,'replayed_diagonal_windows':50,
        'prefix_identity_cells':100,'same_face_all_cells':True,'zero_optimizer_updates':True,
        'protocol_sha256':sha(OUT/'protocol.json'),'report_sha256':sha(OUT/'report.json'),
        'analysis_sha256':sha(Path(__file__)),'extra_model_calls':0}
    for name,value in (('summary.json',summary),('verification.json',verification),('status.json',{'stage':summary['status'],'active_model_work':False})):
        (OUT/name).write_text(json.dumps(value,indent=2),encoding='utf-8')
    print(json.dumps({'chains':chains,'clip4000_cases':[row for row in cases if row['start']==4000],
        'pooled':pooled,'contrasts':summary['pooled_finger_contrasts'],'verification':verification},indent=2))


if __name__=='__main__':main()
