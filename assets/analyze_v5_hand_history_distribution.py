"""E144 CPU-only distribution, chart/noise and hard-target compatibility audit."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation
import analyze_v5_hand_history_groups as a
from reserve_v5_brow_information_split import source_mapping

ROOT=a.ROOT
OUT=a.BASE/'hand_history_distribution_v1'
MODELS=('e9','gesture_only')
CHECKS=0


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(x,y):
    global CHECKS
    np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-9); CHECKS+=1


def panel(error,angle_units=False):
    """Last axes are [time, flattened features]; mean is per-window, per-channel."""
    e=np.asarray(error,dtype=np.float64)
    mean=e.mean(axis=-2,keepdims=True); centered=e-mean
    total2=float(np.mean(e*e)); mean2=float(np.mean(mean*mean)); centered2=float(np.mean(centered*centered))
    verify(total2,mean2+centered2)
    # Independent population-variance identity, not reused centered tensor.
    verify(centered2,float(np.var(e,axis=-2,ddof=0).mean()))
    verify(float(np.mean(centered,axis=-2).max()),0)
    factor=np.sqrt(3) if angle_units else 1
    return {'total_rms':float(np.sqrt(total2)*factor),'window_mean_rms':float(np.sqrt(mean2)*factor),
        'centered_rms':float(np.sqrt(centered2)*factor),'mean_energy_share':mean2/max(total2,1e-30)}


def entry_angles(values,bank,ids):
    q=a.quaternion_array(values,bank)
    v=a.relative_rotvec(q[...,19,:,:],q[...,20,:,:])[...,ids,:]
    angles=np.linalg.norm(v,axis=-1)
    return np.sqrt(np.square(angles).mean(-1))


def join_metrics(joined,generated,target,bank):
    result={}
    for label,values in [('generated',generated),('hard_gt_future',joined),('gt',target)]:
        quality=a.score(values.reshape(-1,34,192),target.reshape(-1,34,192),bank)
        result[label]={g:{k:quality[g][k] for k in ('pose_rms_deg','boundary_jerk','boundary_jerk_ratio','boundary_jerk_matched_error')} for g in ('finger','arm')}
        for group,ids in [('finger',a.b.FINGERS),('arm',a.b.ARMS)]:
            angles=entry_angles(values,bank,ids)
            result[label][group]['entry_step_rms_deg']=float(np.sqrt(np.square(angles).mean()))
            result[label][group]['entry_step_case_quantiles_deg']={str(q):float(np.quantile(angles,q)) for q in (0,.5,.9,1)}
    verify(result['hard_gt_future']['finger']['pose_rms_deg'],0)
    verify(result['hard_gt_future']['arm']['pose_rms_deg'],0)
    return result


def verify_selection(protocol):
    selection=read(OUT/'selection.json')
    assert sha(OUT/'selection.json')==protocol['selection_sha256']
    for rel,digest in selection['provenance']['metadata_hashes'].items():
        assert sha(ROOT/rel)==digest,rel
    excluded=set(selection['provenance']['known_train_anchor_to_clip'].values())
    for p in selection['provenance']['protocols_with_train_clips']:
        assert sha(ROOT/p['path'])==p['sha256']; excluded.update(p['clips'])
    assert excluded==set(selection['excluded_prior_clips'])
    rows=source_mapping(); expected=[]
    for speaker in range(4):
        eligible=[r for r in rows if r['speaker']==speaker and r['count']>=80 and r['clip'] not in excluded]
        eligible.sort(key=lambda r:hashlib.sha256(('E144-hand-history-distribution-v1|'+r['clip']).encode()).hexdigest())
        for rank,row in enumerate(eligible[:2]):
            expected.append({**row,'split':'reserved_check' if rank==0 else 'characterize','window_indices':list(range(row['start']+10,row['start']+26))})
    assert expected==selection['selected_clips']==protocol['selected_clips']
    characterize=[r for r in expected if r['split']=='characterize']
    assert len(characterize)==4 and len({r['speaker'] for r in characterize})==4
    return characterize,len(excluded)


def main():
    protocol,report=read(OUT/'protocol.json'),read(OUT/'report.json')
    assert report['status']=='COMPLETE_PENDING_CPU_ANALYSIS'
    assert report['optimizer_updates']==0 and report['new_rollout_windows']==128 and report['known_replay_windows']==10
    assert report['model_state_unchanged'] and report['same_face_all_models']
    assert not report['reserved_clips_read'] and not report['sealed_outputs_read']
    assert report['elapsed_seconds']<protocol['resources']['max_seconds']
    assert report['peak_allocated_mib']<=protocol['resources']['max_allocated_mib']
    assert len(report['control_replays'])==2 and all(x['windows']==5 and x['max_abs']==0 for x in report['control_replays'])
    completion=read(OUT/'process_completion.json')
    assert completion['exit_code']==0 and not completion['external_timeout']
    assert sha(ROOT/'assets/probe_v5_hand_history_distribution.py')==protocol['probe_sha256']
    for rel,digest in {**protocol['input_hashes'],**protocol['production_source_hashes'],**protocol['cache_bindings'],**protocol['analysis_helpers']}.items():
        assert sha(ROOT/rel)==digest,rel
    clips,excluded_count=verify_selection(protocol)
    assert clips==report['sampled_clips']
    assert sha(OUT/'data.npz')==report['data_sha256']
    bank=dict(np.load(OUT/'data.npz',allow_pickle=False)); target=bank['target']
    assert target.shape==(4,16,34,192)
    np.testing.assert_array_equal(target[:,1:,:24],target[:,:-1,10:34])
    assert bank['mel'].shape==(4,16,34,128) and bank['hubert'].shape==(4,16,34,1024)
    # Recheck waveform edges without the dataset/production helper implementation.
    for ci in range(4):
        for wi in range(1,16):
            x,y=bank['audio'][ci,wi-1].reshape(-1),bank['audio'][ci,wi].reshape(-1)
            assert any(np.allclose(x[step:],y[:-step],rtol=0,atol=1e-7) for step in (10666,10667))
    arrays={}
    for m in MODELS:
        assert sha(OUT/(m+'.npy'))==report['output_hashes'][m]
        arrays[m]=np.load(OUT/(m+'.npy'),allow_pickle=False)
        assert arrays[m].shape==target.shape and np.isfinite(arrays[m]).all()
        np.testing.assert_array_equal(arrays[m][:,1:,:20],arrays[m][:,:-1,10:30])
    np.testing.assert_array_equal(arrays['e9'][...,141:],arrays['gesture_only'][...,141:])
    groups={'finger':a.b.FINGERS,'left_finger':a.GROUPS['left_finger'],'right_finger':a.GROUPS['right_finger'],'arm':a.b.ARMS}
    noise={'per_frame_std':.02,'window_mean_rms':.02/np.sqrt(20),'centered_rms':.02*np.sqrt(19/20)}
    summaries={}
    for model,generated in arrays.items():
        gt_history=target[:,1:,:20]; pred_history=generated[:,1:,:20]
        quaternions=a.relative_rotvec(a.quaternion_array(gt_history,bank),a.quaternion_array(pred_history,bank))
        gr=a.b.rotations(gt_history,bank); pr=a.b.rotations(pred_history,bank)
        matrix=np.rad2deg(Rotation.from_matrix((np.swapaxes(gr,-1,-2)@pr).reshape(-1,3,3)).as_rotvec()).reshape(quaternions.shape)
        verify(float(np.max(np.abs(quaternions-matrix))),0)
        normalized=(pred_history[...,:141].astype(np.float64)-gt_history[...,:141].astype(np.float64)).reshape(4,15,20,47,3)
        prefix={}
        for group,ids in groups.items():
            physical=quaternions[...,ids,:].reshape(4,15,20,-1)
            norm=normalized[...,ids,:].reshape(4,15,20,-1)
            def describe(e,n):
                p=panel(e,True); q=panel(n)
                q['mean_vs_iid_training_noise']=q['window_mean_rms']/noise['window_mean_rms']
                q['centered_vs_iid_training_noise']=q['centered_rms']/noise['centered_rms']
                return {'physical_so3_deg':p,'normalized_axis_angle':q}
            prefix[group]={'pooled':describe(physical,norm),
                'clips':[{'clip':clip['clip'],**describe(physical[ci],norm[ci])} for ci,clip in enumerate(clips)],
                'windows':[{'clip':clip['clip'],'offset':wi+1,**describe(physical[ci,wi],norm[ci,wi])} for ci,clip in enumerate(clips) for wi in range(15)]}
        # The SO(3) log above is primary when normalized axis-angle charts differ.
        physical_aa=pred_history[...,:141]*np.maximum(bank['aa_std'],.01)+bank['aa_mean']
        magnitudes=np.linalg.norm(physical_aa.reshape(4,15,20,47,3)[...,a.b.FINGERS,:],axis=-1)
        chart={'finger_vectors':int(magnitudes.size),'generated_norm_over_pi':int(np.sum(magnitudes>np.pi+1e-6)),
            'max_generated_norm_rad':float(magnitudes.max()),'note':'Axis-angle subtraction is a training-coordinate diagnostic, not a geodesic distance.'}
        def phases(x,g):
            return {label:a.score(x[:,indices].reshape(-1,34,192),g[:,indices].reshape(-1,34,192),bank) for label,indices in [('all',list(range(16))),('first',[0]),('subsequent',list(range(1,16)))]}
        quality={'pooled':phases(generated,target),'clips':[{'clip':clip['clip'],'speaker':clip['speaker'],'phases':phases(generated[ci:ci+1],target[ci:ci+1])} for ci,clip in enumerate(clips)]}
        joined=target[:,1:].copy(); joined[:,:,:20]=generated[:,1:,:20]
        compatibility={'pooled':join_metrics(joined,generated[:,1:],target[:,1:],bank),
            'clips':[{'clip':clip['clip'],'metrics':join_metrics(joined[ci:ci+1],generated[ci:ci+1,1:],target[ci:ci+1,1:],bank)} for ci,clip in enumerate(clips)]}
        np.save(OUT/(model+'_offline_hard_join.npy'),joined)
        summaries[model]={'prefix_error':prefix,'chart_audit':chart,'quality':quality,'hard_join_compatibility':compatibility}
    result={'experiment':'E-144','status':'FRESH_TRAIN_PREFIX_DIAGNOSIS_COMPLETE','models':summaries,'training_iid_noise':noise,
        'characterization_clips':clips,'excluded_prior_clips':excluded_count,'reserved_train_clips_read':False,
        'new_rollout_windows':128,'known_replay_windows':10,'optimizer_updates':0,'sealed_outputs_read':False,
        'limits':protocol['limits'],'decision_boundary':protocol['decision_boundary']}
    (OUT/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    verification={'status':'PASS','independent_scalar_checks':CHECKS+a.CHECKS,'waveform_edges_verified':60,
        'prefix_identity_windows':120,'known_replay_windows':10,'same_face_all_models':True,'source_selection_recomputed':True,
        'reserved_train_clips_read':False,'zero_optimizer_updates':True,
        'protocol_sha256':sha(OUT/'protocol.json'),'report_sha256':sha(OUT/'report.json'),'summary_sha256':sha(OUT/'summary.json'),
        'analysis_sha256':sha(Path(__file__)),'offline_join_hashes':{m:sha(OUT/(m+'_offline_hard_join.npy')) for m in MODELS}}
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    (OUT/'status.json').write_text(json.dumps({'stage':'FRESH_TRAIN_PREFIX_DIAGNOSIS_COMPLETE','active_model_work':False},indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for mi,model in enumerate(MODELS):
        y=[x['physical_so3_deg']['mean_energy_share']*100 for x in summaries[model]['prefix_error']['finger']['clips']]
        axes[0].bar(np.arange(4)+(mi-.5)*.36,y,.36,label='E9' if mi==0 else 'E140',color=('#5085ad','#d37b45')[mi])
        y=[x['metrics']['hard_gt_future']['finger']['boundary_jerk_ratio'] for x in summaries[model]['hard_join_compatibility']['clips']]
        axes[1].bar(np.arange(4)+(mi-.5)*.36,y,.36,label='E9 history' if mi==0 else 'E140 history',color=('#5085ad','#d37b45')[mi])
    for ax in axes:
        ax.set_xticks(np.arange(4),['Wayne','Scott','Solomon','Lawrence']);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylim(0,110);axes[0].set_ylabel('Within-prefix mean error energy (%)');axes[0].set_title('Finger history: temporal mean share');axes[0].legend(loc='upper right')
    axes[1].set_ylim(0,max(p.get_height() for p in axes[1].patches)*1.3);axes[1].axhline(1,color='gray',linestyle='--',linewidth=1)
    axes[1].set_ylabel('Seam jerk / GT');axes[1].set_title('Generated history joined to unchanged GT');axes[1].legend()
    fig.suptitle('E144: four fresh diagnostic train sources; zero updates')
    fig.savefig(OUT/'finger_history_distribution.png',dpi=170);fig.savefig(OUT/'finger_history_distribution.pdf');plt.close(fig)
    print(json.dumps({'verification':verification,'pooled':{m:{'prefix':summaries[m]['prefix_error']['finger']['pooled'],'compatibility':summaries[m]['hard_join_compatibility']['pooled'],'chart':summaries[m]['chart_audit']} for m in MODELS}},indent=2))


if __name__=='__main__':
    main()
