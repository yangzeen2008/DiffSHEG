"""E141: CPU-only localization of the frozen E140 endpoint; no new model calls."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation
import analyze_v5_gesture_regression as old
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = old.b.BASE/'hand_field_preservation_remote_v1'
OUT = old.b.BASE/'hand_field_regression_v1'
STARTS = old.STARTS
PHASES = {'first':[0], 'early':list(range(1,5)), 'middle':list(range(5,10)), 'late':list(range(10,20))}
NAMES = old.b.CANONICAL_SPINE_NECK_141_JOINTS
FINGERS = old.b.FINGERS
GROUPS = {'arm':old.b.ARMS, 'finger':FINGERS,
          'right_finger':[j for j in FINGERS if NAMES[j].startswith('R')],
          'left_finger':[j for j in FINGERS if NAMES[j].startswith('L')]}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rms(x):
    return float(np.sqrt(np.square(x).mean()))


def residual(a, b):
    rel=a.swapaxes(-1,-2)@b
    return np.rad2deg(Rotation.from_matrix(rel.reshape(-1,3,3)).as_rotvec()).reshape(*rel.shape[:-2],3)


def energy_change(e0, e1):
    first, second=old.decompose(e0),old.decompose(e1)
    delta=e1-e0
    alignment=float(2*(e0*delta).sum(-1).mean())
    step=float(np.square(delta).sum(-1).mean())
    total=float((np.square(e1).sum(-1)-np.square(e0).sum(-1)).mean())
    np.testing.assert_allclose(alignment+step,total,atol=1e-10,rtol=1e-10)
    return {'e9':first,'candidate':second,'delta_mse_deg2':total,
            'mean_delta_deg2':second['mean_residual_energy_deg2']-first['mean_residual_energy_deg2'],
            'centered_delta_deg2':second['centered_residual_energy_deg2']-first['centered_residual_energy_deg2'],
            'residual_alignment_term_deg2':alignment,'residual_step_energy_deg2':step}


def physical(rot, truth, ids):
    speed=old.b.velocity(rot)[...,ids,:]
    target_speed=old.b.velocity(truth)[...,ids,:]
    jerk=np.diff(speed,n=2,axis=2)
    target_jerk=np.diff(target_speed,n=2,axis=2)
    excursion=residual(rot[:,:,:1],rot)[...,ids,:]
    target_excursion=residual(truth[:,:,:1],truth)[...,ids,:]
    result={}
    for key, pred, gt in (('speed',speed,target_speed),('jerk',jerk,target_jerk),('excursion',excursion,target_excursion)):
        # Speeds/jerk use per-component RMS, matching the established scorer.
        # Excursion uses rotation-angle norm RMS, matching pose units.
        scalar=lambda x:rms(x) if key!='excursion' else float(np.sqrt(np.square(x).sum(-1).mean()))
        pv,tv=scalar(pred),scalar(gt)
        result[key]={'prediction':pv,'gt':tv,'ratio':pv/max(tv,1e-12)}
    return result


def main():
    OUT.mkdir(exist_ok=False)
    report=read(SOURCE/'report.json');summary=read(SOURCE/'summary.json');protocol=read(SOURCE/'protocol.json')
    assert read(SOURCE/'verification.json')['status']=='PASS'
    assert read(SOURCE/'process_completion.json')['analysis_exit_code']==0
    assert summary['status']=='DEVELOPMENT_FAIL_STOP'
    assert sha(SOURCE/'evaluation_data.npz')==report['evaluation_data_sha256']
    for name,digest in protocol['source_hashes'].items():assert sha(ROOT/name)==digest,name
    provenance_path=ROOT/'paper-workbench/records/2026-09-25-val-source-index-map.json'
    provenance=read(provenance_path)
    input_hashes={str(p.relative_to(ROOT)):sha(p) for p in
        [SOURCE/'evaluation_data.npz',SOURCE/'report.json',SOURCE/'summary.json',SOURCE/'protocol.json',provenance_path]}
    bank=dict(np.load(SOURCE/'evaluation_data.npz',allow_pickle=False))
    gt=old.b.rotations(bank['target'],bank)[:,:,20:30]
    vectors={};rotations={};models={}
    for model in ('e9','gesture_only'):
        vectors[model]={};rotations[model]={};models[model]={}
        for mode in ('teacher','rolling'):
            path=SOURCE/f'{model}_{mode}.npy'
            assert sha(path)==report['evaluation'][model]['outputs'][mode]
            input_hashes[str(path.relative_to(ROOT))]=sha(path)
            values=np.load(path,allow_pickle=False)
            rotation=old.b.rotations(values,bank)[:,:,20:30]
            vec=residual(gt,rotation)
            vectors[model][mode]=vec;rotations[model][mode]=rotation
            result={}
            for group,ids in GROUPS.items():
                x=vec[...,ids,:]
                global_value=old.decompose(x)
                if group in ('arm','finger'):
                    np.testing.assert_allclose(global_value['rms_deg'],summary['models'][model][mode]['global'][group+'_pose_rms_deg'],rtol=1e-10)
                result[group]={'global':global_value,
                    'chain_window_rms':np.sqrt(np.square(x).sum(-1).mean((2,3))).tolist(),
                    'phases':{key:old.decompose(x[:,idx]) for key,idx in PHASES.items()},
                    'chains':[]}
                for ci,start in enumerate(STARTS):
                    source=next(row for row in provenance['clips'] if row['first_index']<=start<row['end_index_exclusive'])
                    assert start+19<source['end_index_exclusive']
                    phases={key:{**old.decompose(x[ci:ci+1,idx]),
                        'physical':physical(rotation[ci:ci+1,idx],gt[ci:ci+1,idx],ids)} for key,idx in PHASES.items()}
                    result[group]['chains'].append({'start':start,'clip':source['clip'],
                        'overall':{**old.decompose(x[ci:ci+1]),'physical':physical(rotation[ci:ci+1],gt[ci:ci+1],ids)},
                        'phases':phases,
                        'joint_rms':{NAMES[j]:float(np.sqrt(np.square(vec[ci,...,j,:]).sum(-1).mean())) for j in ids}})
            models[model][mode]=result
        np.testing.assert_array_equal(vectors[model]['teacher'][:,0],vectors[model]['rolling'][:,0])
    comparisons={}
    for mode in ('teacher','rolling'):
        e0,e1=[vectors[m][mode][...,FINGERS,:] for m in ('e9','gesture_only')]
        delta=np.square(e1).sum(-1)-np.square(e0).sum(-1)
        chains=[]
        for ci,start in enumerate(STARTS):
            item={'start':start,'overall':energy_change(e0[ci:ci+1],e1[ci:ci+1]),
                'signed_global_energy_share':float(delta[ci].sum()/delta.sum()),
                'phases':{key:energy_change(e0[ci:ci+1,idx],e1[ci:ci+1,idx]) for key,idx in PHASES.items()},
                'window_delta_mse_deg2':delta[ci].mean((1,2)).tolist(),
                'worse_window_count':int(np.sum(delta[ci].mean((1,2))>0)),
                'joint_delta_mse_deg2':{NAMES[j]:float(delta[ci,...,k].mean()) for k,j in enumerate(FINGERS)}}
            chains.append(item)
        comparisons[mode]={'global':energy_change(e0,e1),'chains':chains}
    focus=[]
    # Supports selected by the already-frozen E140 failure rules, not rankings here.
    for ci,phase,indices in ((3,'first',[0]),(4,'later',list(range(1,20)))):
        detail={'start':STARTS[ci],'phase':phase,'offsets':indices,'modes':{}}
        for mode in ('teacher','rolling'):
            e0,e1=[vectors[m][mode][ci:ci+1,indices][...,FINGERS,:] for m in ('e9','gesture_only')]
            joints=[]
            for k,j in enumerate(FINGERS):
                a=e0[:,:,:,k:k+1];b=e1[:,:,:,k:k+1]
                joints.append({'joint':NAMES[j],**energy_change(a,b),
                    'physical':{m:physical(rotations[m][mode][ci:ci+1,indices],gt[ci:ci+1,indices],[j]) for m in ('e9','gesture_only')}})
            detail['modes'][mode]={'overall':energy_change(e0,e1),
                'joints_in_layout_order':joints,
                'joints_ranked_by_added_energy':sorted(joints,key=lambda row:row['delta_mse_deg2'],reverse=True)}
        focus.append(detail)
    activity=[]
    for ci,start in enumerate(STARTS):
        speeds=[physical(gt[ci:ci+1,wi:wi+1],gt[ci:ci+1,wi:wi+1],FINGERS)['speed']['gt'] for wi in range(20)]
        order=np.argsort(speeds,kind='stable')
        for tag,ids in (('quiet',order[:5]),('active',order[-5:])):
            activity.append({'start':start,'level':tag,'offsets':ids.tolist(),
                'models':{m:{mode:{'pose':old.decompose(vectors[m][mode][ci:ci+1,ids][...,FINGERS,:]),
                    'physical':physical(rotations[m][mode][ci:ci+1,ids],gt[ci:ci+1,ids],FINGERS)} for mode in ('teacher','rolling')} for m in ('e9','gesture_only')}})
    result={'experiment':'E-141','status':'ARCHIVED_DIAGNOSIS_COMPLETE','input_hashes':input_hashes,
        'code_hashes':{p.relative_to(ROOT).as_posix():sha(p) for p in (Path(__file__),ROOT/'assets/analyze_v5_gesture_regression.py',ROOT/'assets/run_v5_memorization_benchmark.py',ROOT/'datasets/beat_bvh_layout.py')},
        'models':models,'finger_energy_change':comparisons,'failure_supports':focus,'activity_descriptive_only':activity,
        'new_model_windows':0,'optimizer_updates':0,'sealed_outputs_read':False,'quality_gates_changed':False,
        'limits':'Five known clips/four speakers/one seed. Post-hoc localization only; overlapping windows and joints are not independent observations. Residual means are in local SO(3) log coordinates, not a deployable correction. Signed shares can exceed 100 percent. GT-stratified activity is not an inference input. No claim of causal role, held-out quality, or diversity.'}
    (OUT/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for ci,start in enumerate(STARTS):
        ax=axes.flat[ci]
        for model,color,label in (('e9','#596779','E9'),('gesture_only','#ba572b','E140')):
            for mode,style in (('teacher','--'),('rolling','-')):
                ax.plot(np.arange(20)*10/15,models[model][mode]['finger']['chain_window_rms'][ci],style,color=color,label=f'{label} {mode}')
        ax.set(title=f'Clip {start}',xlabel='Committed-window offset (s)',ylabel='Finger pose RMS (degrees)');ax.grid(alpha=.2)
    axes.flat[5].axis('off');axes.flat[5].legend(*axes.flat[0].get_legend_handles_labels(),loc='center')
    fig.suptitle('E140 residual hand failures | all five known clips | same-server E9 comparison')
    fig.savefig(OUT/'finger_timelines.png',dpi=150);fig.savefig(OUT/'finger_timelines.pdf');plt.close(fig)
    print(json.dumps({'global':{mode:comparisons[mode]['global'] for mode in comparisons},
        'focus':[{key:value for key,value in row.items() if key!='modes'}|{'modes':{mode:{'overall':entry['overall'],'top_joints':[{k:j[k] for k in ('joint','delta_mse_deg2','mean_delta_deg2','centered_delta_deg2')} for j in entry['joints_ranked_by_added_energy'][:6]]} for mode,entry in row['modes'].items()}} for row in focus]},indent=2))


if __name__=='__main__':main()
