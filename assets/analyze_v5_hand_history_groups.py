"""CPU E143 audit: independent SO(3) metrics and all fixed-state factorial cells."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation
import run_v5_memorization_benchmark as b

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
SOURCE = BASE/'hand_field_preservation_remote_v1'
PRIOR = BASE/'hand_history_factorial_v1'
OUT = BASE/'hand_history_groups_v1'
MODELS = ('e9','gesture_only')
CELLS = ('00','10','01','11')
CHECKS = 0
GROUPS = {'finger': b.FINGERS, 'arm': b.ARMS,
          'left_finger': [i for i in b.FINGERS if b.CANONICAL_SPINE_NECK_141_JOINTS[i].startswith('L')],
          'right_finger': [i for i in b.FINGERS if b.CANONICAL_SPINE_NECK_141_JOINTS[i].startswith('R')]}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rms(x):
    return float(np.sqrt(np.square(x).mean()))


def verify(a, c):
    global CHECKS
    np.testing.assert_allclose(a, c, rtol=1e-8, atol=1e-8)
    CHECKS += 1


def quaternion_array(values, bank):
    aa = values[..., :141]*np.maximum(bank['aa_std'], .01)+bank['aa_mean']
    return Rotation.from_rotvec(aa.reshape(-1,3)).as_quat().reshape(*values.shape[:-1],47,4)


def relative_rotvec(q0, q1):
    q0, q1 = np.broadcast_arrays(q0, q1)
    rel = Rotation.from_quat(q0.reshape(-1,4)).inv()*Rotation.from_quat(q1.reshape(-1,4))
    return np.rad2deg(rel.as_rotvec()).reshape(*q0.shape[:-1],3)


def score(values, target, bank):
    """Quaternion path, cross-checked against the established matrix scorer."""
    pred, truth = quaternion_array(values, bank), quaternion_array(target, bank)
    err = relative_rotvec(truth[:,20:30], pred[:,20:30])
    pv, gv = [relative_rotvec(q[:,:-1],q[:,1:]) for q in (pred, truth)]
    pe, ge = [relative_rotvec(q[:,20:21],q[:,20:30]) for q in (pred, truth)]
    rows = {}
    for group, ids in GROUPS.items():
        row = {'pose_rms_deg': float(np.sqrt(np.square(err[...,ids,:]).sum(-1).mean()))}
        supports = {
            'speed': (pv[:,20:29,ids], gv[:,20:29,ids]),
            'jerk': (np.diff(pv[:,20:29,ids], n=2, axis=1), np.diff(gv[:,20:29,ids], n=2, axis=1)),
            'boundary_jerk': (np.diff(pv,n=2,axis=1)[:,17:20,ids],np.diff(gv,n=2,axis=1)[:,17:20,ids]),
            'excursion': (pe[...,ids,:], ge[...,ids,:])}
        for name, (x,y) in supports.items():
            scalar = (lambda a: float(np.sqrt(np.square(a).sum(-1).mean()))) if name=='excursion' else rms
            row[name] = scalar(x); row['gt_'+name] = scalar(y)
            row[name+'_ratio'] = row[name]/max(row['gt_'+name],1e-12)
            if name in ('jerk','boundary_jerk'):
                row[name+'_matched_error'] = rms(x-y)
        rows[group] = row
    rows['face_rmse'] = rms((values[:,20:30,141:]-target[:,20:30,141:])*bank['face_std'])
    reference = b.score(values,target,bank)
    for group in ('arm','finger'):
        verify(rows[group]['pose_rms_deg'],reference[group+'_pose_rms_deg'])
    for metric in ('speed','jerk'):
        verify(rows['arm'][metric],reference['arm_'+metric])
    verify(rows['arm']['excursion'],reference['arm_excursion_deg'])
    verify(rows['arm']['boundary_jerk'],reference['boundary_arm_jerk'])
    verify(rows['face_rmse'],reference['face_rmse'])
    return rows


def contrasts(cells, group):
    a,f,r,both = [cells[k][group]['pose_rms_deg']**2 for k in CELLS]
    result = {'finger_on_old_rest_deg2': f-a, 'rest_on_old_fingers_deg2': r-a,
              'interaction_deg2': both-f-r+a, 'full_history_delta_deg2': both-a,
              'finger_on_new_rest_deg2': both-r, 'rest_on_new_fingers_deg2': both-f}
    verify(result['finger_on_old_rest_deg2']+result['rest_on_old_fingers_deg2']+result['interaction_deg2'], result['full_history_delta_deg2'])
    return result


def main():
    protocol, report = read(OUT/'protocol.json'), read(OUT/'report.json')
    assert report['status']=='COMPLETE_PENDING_CPU_ANALYSIS'
    assert report['new_model_windows']==210 and report['optimizer_updates']==0
    assert report['model_state_unchanged'] and report['same_face_all_cells']
    assert report['elapsed_seconds']<protocol['resources']['max_seconds']
    assert report['peak_allocated_mib']<=protocol['resources']['max_allocated_mib']
    completion = read(OUT/'process_completion.json')
    assert completion['exit_code']==0 and not completion['external_timeout']
    assert sha(ROOT/'assets/probe_v5_hand_history_groups.py')==protocol['probe_sha256']
    for rel, expected in {**protocol['input_hashes'], **protocol['production_source_hashes'], **protocol['cache_bindings']}.items():
        assert sha(ROOT/rel)==expected,rel
    finger_channels = [3*i+k for i,n in enumerate(b.CANONICAL_SPINE_NECK_141_JOINTS) if n.startswith(('RHand','LHand')) and n not in ('RHand','LHand') for k in range(3)]
    rest_channels = sorted(set(range(141))-set(finger_channels))
    assert finger_channels==protocol['finger_channels'] and rest_channels==protocol['other_channels']
    offsets, starts = protocol['offsets'], protocol['starts']
    bank = dict(np.load(SOURCE/'evaluation_data.npz',allow_pickle=False))
    target = bank['target'][:,offsets]
    archived = {label:np.load(SOURCE/(label+'_rolling.npy'),allow_pickle=False) for label in MODELS}
    contexts = {label:np.stack([v[:,i-1,10:30] for i in offsets],axis=1) for label,v in archived.items()}
    arrays = {}; controls = []; identity_cells = 0
    for model in MODELS:
        for cell in CELLS:
            key = model+'__'+cell; path = OUT/(key+'.npy')
            assert sha(path)==report['output_hashes'][key]
            values = np.load(path,allow_pickle=False)
            assert values.shape==target.shape==(5,5,34,192) and np.isfinite(values).all()
            np.testing.assert_array_equal(values[:,:,:20,finger_channels],contexts[MODELS[int(cell[0])]][...,finger_channels])
            np.testing.assert_array_equal(values[:,:,:20,rest_channels],contexts[MODELS[int(cell[1])]][...,rest_channels])
            np.testing.assert_array_equal(values[:,:,:20,141:],contexts['e9'][...,141:])
            arrays[key]=values;identity_cells+=25
            if cell in ('00','11'):
                reference = np.load(PRIOR/(model+'__'+('e9' if cell=='00' else 'gesture_only')+'.npy'),allow_pickle=False)
                delta = float(np.abs(values-reference).max())
                assert delta<=protocol['cross_device_control']['max_abs_normalized_output_difference']
                controls.append({'model':model,'cell':cell,'max_abs_normalized':delta})
    for values in arrays.values():
        np.testing.assert_array_equal(values[...,141:],arrays['e9__00'][...,141:])
    assert len(report['same_device_repeats'])==2 and sum(row['windows'] for row in report['same_device_repeats'])==10
    assert all(row['max_abs']==0 for row in report['same_device_repeats'])
    summaries = {}
    for model in MODELS:
        pooled = {cell:score(arrays[model+'__'+cell].reshape(-1,34,192),target.reshape(-1,34,192),bank) for cell in CELLS}
        chains = []; cases = []
        for ci,start in enumerate(starts):
            cells = {cell:score(arrays[model+'__'+cell][ci],target[ci],bank) for cell in CELLS}
            chains.append({'start':start,'cells':cells,'contrasts':{g:contrasts(cells,g) for g in ('finger','arm')}})
            for wi,offset in enumerate(offsets):
                cells = {cell:score(arrays[model+'__'+cell][ci,wi:wi+1],target[ci,wi:wi+1],bank) for cell in CELLS}
                cases.append({'start':start,'offset':offset,'cells':cells,'contrasts':{g:contrasts(cells,g) for g in ('finger','arm')}})
        summaries[model]={'pooled':pooled,'contrasts':{g:contrasts(pooled,g) for g in ('finger','arm')},'chains':chains,'cases':cases}
        for cell in CELLS:
            for group in GROUPS:
                for metric in ('pose_rms_deg','speed','jerk','boundary_jerk','excursion'):
                    # Equal support per case means squared RMS pools exactly.
                    verify(pooled[cell][group][metric]**2,np.mean([case['cells'][cell][group][metric]**2 for case in cases]))
    # Descriptive input distances; not a model response or a root-cause share.
    prefix_delta = relative_rotvec(quaternion_array(contexts['e9'],bank),quaternion_array(contexts['gesture_only'],bank))
    prefix_groups = {'finger':b.FINGERS,'other':[i for i in range(47) if i not in b.FINGERS]}
    prefix = {g: {'pooled_rms_deg':float(np.sqrt(np.square(prefix_delta[...,ids,:]).sum(-1).mean())),
                  'case_rms_deg':np.sqrt(np.square(prefix_delta[...,ids,:]).sum(-1).mean((2,3))).tolist()} for g,ids in prefix_groups.items()}
    result={'experiment':'E-143','status':'DESCRIPTIVE_GROUP_HISTORY_COMPLETE','models':summaries,
            'prefix_group_difference':prefix,'cross_device_controls':controls,
            'optimizer_updates':0,'new_model_windows':210,'sealed_outputs_read':False,
            'first_window_guard':'E141 no-history left-hand regression remains unresolved; this probe excludes offset0.',
            'interpretation':'Within fixed known states only. Mixed joint histories are diagnostic and may be off-distribution. No deployment, new rollout, independent generalization, or training-go decision.'}
    (OUT/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    verification={'status':'PASS','independent_scalar_checks':CHECKS,'prefix_identity_windows':identity_cells,
                  'cross_device_controls':controls,'same_device_repeat_windows':10,'same_face_all_cells':True,
                  'zero_optimizer_updates':True,'protocol_sha256':sha(OUT/'protocol.json'),'report_sha256':sha(OUT/'report.json'),
                  'summary_sha256':sha(OUT/'summary.json'),'analysis_sha256':sha(Path(__file__))}
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    (OUT/'status.json').write_text(json.dumps({'stage':'DESCRIPTIVE_GROUP_HISTORY_COMPLETE','active_model_work':False},indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    labels=['Old fingers\nOld rest','New fingers\nOld rest','Old fingers\nNew rest','New fingers\nNew rest']
    for ai,ax in enumerate(axes):
        for mi,model in enumerate(MODELS):
            cells=summaries[model]['pooled'] if ai==0 else next(c['cells'] for c in summaries[model]['cases'] if c['start']==4000 and c['offset']==19)
            ax.bar(np.arange(4)+(mi-.5)*.36,[cells[c]['finger']['pose_rms_deg'] for c in CELLS],.36,label='E9 model' if mi==0 else 'E140 model',color=('#5085ad','#d37b45')[mi])
        ax.set_ylim(0,max(p.get_height() for p in ax.patches)*1.22)
        ax.set_xticks(np.arange(4),labels);ax.set_ylabel('Finger pose RMS (degrees)')
        ax.set_title('All 25 fixed states' if ai==0 else 'Clip 4000, offset 19')
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.legend()
    fig.suptitle('E143: local fixed-history group interventions (zero updates)')
    fig.savefig(OUT/'finger_group_effects.png',dpi=170);fig.savefig(OUT/'finger_group_effects.pdf');plt.close(fig)
    print(json.dumps({'verification':verification,'pooled':{m:{c:summaries[m]['pooled'][c]['finger']['pose_rms_deg'] for c in CELLS} for m in MODELS},'contrasts':{m:summaries[m]['contrasts'] for m in MODELS}},indent=2))


if __name__=='__main__':
    main()
