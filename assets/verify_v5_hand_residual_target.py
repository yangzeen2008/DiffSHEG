"""Independent matrix/quaternion verification of E145, using saved data only."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation
import analyze_v5_hand_history_groups as a

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/hand_history_distribution_v1'
OUT=SOURCE.parent/'hand_residual_target_v1'
CHECKS=0


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(x,y):
    global CHECKS
    np.testing.assert_allclose(x,y,rtol=2e-8,atol=2e-8)
    CHECKS+=int(np.size(x))


def matrices(values,bank):
    raw=values.astype(np.float64)[...,:141]*np.maximum(bank['aa_std'],.01)+bank['aa_mean']
    return Rotation.from_rotvec(raw.reshape(-1,3)).as_matrix().reshape(*values.shape[:-1],47,3,3)


def log(matrix):
    return np.rad2deg(Rotation.from_matrix(matrix.reshape(-1,3,3)).as_rotvec()).reshape(*matrix.shape[:-2],3)


def trans(matrix):
    return np.swapaxes(matrix,-2,-1)


def scalar(v,angle=False):
    return float(np.sqrt(np.mean(np.sum(v*v,axis=-1) if angle else v*v)))


def metrics(values,target,bank):
    p,g=matrices(values,bank),matrices(target,bank)
    pv,gv=(log(trans(r[:,:-1])@r[:,1:]) for r in (p,g))
    pe,ge=(log(trans(r[:,20:21])@r[:,20:30]) for r in (p,g))
    err=log(trans(g[:,20:30])@p[:,20:30])
    rows={}
    for group,ids in a.GROUPS.items():
        r={'pose_rms_deg':scalar(err[...,ids,:],True)}
        pairs={'speed':(pv[:,20:29,ids],gv[:,20:29,ids]),
               'jerk':(pv[:,22:29,ids]-2*pv[:,21:28,ids]+pv[:,20:27,ids],
                       gv[:,22:29,ids]-2*gv[:,21:28,ids]+gv[:,20:27,ids]),
               'boundary_jerk':(pv[:,19:22,ids]-2*pv[:,18:21,ids]+pv[:,17:20,ids],
                                gv[:,19:22,ids]-2*gv[:,18:21,ids]+gv[:,17:20,ids]),
               'excursion':(pe[...,ids,:],ge[...,ids,:])}
        for name,(x,y) in pairs.items():
            r[name]=scalar(x,name=='excursion');r['gt_'+name]=scalar(y,name=='excursion')
            r[name+'_ratio']=r[name]/max(r['gt_'+name],1e-12)
            if name in ('jerk','boundary_jerk'):
                r[name+'_matched_error']=scalar(x-y)
        rows[group]=r
    rows['face_rmse']=scalar((values.astype(np.float64)[:,20:30,141:]-target.astype(np.float64)[:,20:30,141:])*bank['face_std'])
    return rows


def compare_rows(x,y):
    for key in x:
        if isinstance(x[key],dict):compare_rows(x[key],y[key])
        else:check(x[key],y[key])


def verify_formula(base,values,raw,c,target,bank):
    ids=a.b.FINGERS
    p,g=matrices(base,bank),matrices(target,bank)
    left=log(g[:,:,20:30,ids]@trans(p[:,:,20:30,ids]))
    expected_raw=np.deg2rad(left.sum(axis=2)/20)
    check(raw,expected_raw)
    length=np.sqrt(np.sum(expected_raw**2,axis=-1))
    expected_c=expected_raw.copy()
    active=length>np.pi/18
    expected_c[active]*=(np.pi/18/length[active])[:,None]
    check(c,expected_c)
    w=np.zeros((16,34));w[0]=1;w[1:,30:]=1
    for frame in range(23,30):
        u=(frame-22)/7
        w[1:,frame]=u*u*u*(10+u*(-15+6*u))
    z=w[None,:,:,None,None]*expected_c[:,:,None]
    # Explicit exponential quaternion and Hamilton product, independent of
    # construct's Rotation multiplication and rotvec serialization.
    theta=np.linalg.norm(z,axis=-1,keepdims=True)
    sinc=np.sinc(theta/(2*np.pi))/2
    cq=np.concatenate((z*sinc,np.cos(theta/2)),axis=-1)
    pq=Rotation.from_matrix(p[...,ids,:,:].reshape(-1,3,3)).as_quat().reshape(4,16,34,36,4)
    cv,cw,pv,pw=cq[...,:3],cq[...,3:],pq[...,:3],pq[...,3:]
    q=np.concatenate((cw*pv+pw*cv+np.cross(cv,pv),cw*pw-np.sum(cv*pv,axis=-1,keepdims=True)),axis=-1)
    expected=Rotation.from_quat(q.reshape(-1,4)).as_matrix().reshape(4,16,34,36,3,3)
    actual=matrices(values,bank)
    check(actual[...,ids,:,:],expected)
    channels=[3*j+k for j in ids for k in range(3)]
    other=sorted(set(range(192))-set(channels))
    np.testing.assert_array_equal(values[...,other],base[...,other])
    np.testing.assert_array_equal(values[:,1:,:23],base[:,1:,:23])
    check(actual[:,1:,:23],p[:,1:,:23])
    # Static left rotation with empty history preserves all local velocities,
    # including ones outside the scored committed 10-frame region.
    check(trans(actual[:,0,:-1])@actual[:,0,1:],trans(p[:,0,:-1])@p[:,0,1:])
    # The last five frames use a constant correction, not a forced GT endpoint.
    check(trans(actual[:,1:,29:-1])@actual[:,1:,30:],trans(p[:,1:,29:-1])@p[:,1:,30:])
    return {'following_prefix_and_first_three_free_frames_bitwise_exact':True,
            'all_nonfinger_channels_bitwise_exact':True,'cap_degrees_max':float(np.rad2deg(np.linalg.norm(c,axis=-1)).max()),
            'independent_hamilton_product_pass':True,'first_window_local_velocity_invariant':True}


def main():
    result,protocol=read(OUT/'summary.json'),read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json')==result['protocol_sha256']
    for path,expected in {**protocol['input_hashes'],**protocol['source_hashes']}.items():
        assert sha(ROOT/path)==expected,path
    for path,expected in result['output_hashes'].items():assert sha(OUT/path)==expected,path
    assert result['elapsed_seconds']<protocol['resources']['max_seconds']
    assert result['new_model_windows']==result['optimizer_updates']==0
    assert not result['reserved_sources_read'] and not result['sealed_outputs_read']
    bank=dict(np.load(SOURCE/'data.npz',allow_pickle=False));target=bank['target'];contracts={}
    for model in ('e9','gesture_only'):
        base=np.load(SOURCE/(model+'.npy'),allow_pickle=False)
        values,raw,c=(np.load(OUT/(model+'_'+name+'.npy'),allow_pickle=False) for name in ('oracle','raw_correction','bounded_correction'))
        contracts[model]=verify_formula(base,values,raw,c,target,bank)
        for name,arr in (('baseline',base),('target',values)):
            saved=result['models'][model][name]
            compare_rows(metrics(arr[:,1:].reshape(-1,34,192),target[:,1:].reshape(-1,34,192),bank),saved['following'])
            compare_rows(metrics(arr[:,0],target[:,0],bank),saved['first'])
            for i in range(4):
                compare_rows(metrics(arr[i,1:],target[i,1:],bank),saved['clips'][i]['following'])
                compare_rows(metrics(arr[i,:1],target[i,:1],bank),saved['clips'][i]['first'])
        record=result['models'][model]
        assert len(record['gates'])==151
        for gate in record['gates']:
            fields=gate['name'].split('.')
            if len(fields)==3:
                expected=record['target']['following']['finger']['pose_rms_deg']/record['baseline']['following']['finger']['pose_rms_deg'];bound=.95
            else:
                support,phase,group,test=fields
                bv,cv=record['baseline'],record['target']
                if support.startswith('clip'):
                    bv,cv=bv['clips'][int(support[4:])],cv['clips'][int(support[4:])]
                bv,cv=bv[phase][group],cv[phase][group]
                if test.endswith('_log_distance_increase'):
                    key=test.replace('_log_distance_increase','_ratio')
                    expected=abs(np.log(max(cv[key],1e-12)))-abs(np.log(max(bv[key],1e-12)));bound=.05
                else:
                    key=test[:-6]
                    if key=='pose':key='pose_rms_deg'
                    expected=cv[key]/max(bv[key],1e-12);bound=1 if key=='pose_rms_deg' else 1.05
            check(gate['value'],expected);check(gate['bound'],bound)
            assert gate['pass']==bool(expected<=bound+1e-10)
        assert record['failed_gates']==[g for g in record['gates'] if not g['pass']]
    expected='TARGET_FAIL_STOP' if any(v['failed_gates'] for v in result['models'].values()) else 'TARGET_ONLY_PASS_NOT_TRAINING_ADMISSION'
    assert result['status']==expected
    verification={'status':'PASS','independently_checked_numeric_elements':CHECKS,'contracts':contracts,
                  'protocol_sha256':sha(OUT/'protocol.json'),'summary_sha256':sha(OUT/'summary.json'),
                  'verifier_sha256':sha(Path(__file__)),'matrix_scalar_panels':40,
                  'no_extra_data_or_model_calls':True}
    with (OUT/'verification.json').open('x',encoding='utf-8') as stream:json.dump(verification,stream,indent=2)
    (OUT/'status.json').write_text(json.dumps({'stage':expected,'active_model_work':False,'independent_verification':'PASS'},indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    colors=['#4c83ac','#d48149'];labels=['Wayne','Scott','Solomon','Lawrence']
    for mi,model in enumerate(('e9','gesture_only')):
        b,t=result['models'][model]['baseline'],result['models'][model]['target']
        for ai,metric in enumerate(('pose_rms_deg','jerk','excursion_ratio')):
            if ai<2:
                vals=[100*(t['clips'][i]['following']['finger'][metric]/b['clips'][i]['following']['finger'][metric]-1) for i in range(4)]
            else:
                vals=[abs(np.log(t['clips'][i]['following']['finger'][metric]))-abs(np.log(b['clips'][i]['following']['finger'][metric])) for i in range(4)]
            axes[ai].bar(np.arange(4)+(mi-.5)*.35,vals,.35,color=colors[mi],label='E9 proposal' if mi==0 else 'E140 proposal')
    for ax in axes:
        ax.set_xticks(np.arange(4),labels,rotation=20);ax.axhline(0,color='#333',lw=.7);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_title('Finger pose change (%)');axes[1].set_title('Interior jerk change (%)')
    axes[1].axhline(5,color='#ad443f',ls='--',label='5% gate');axes[1].legend(fontsize=8)
    axes[2].set_title('Excursion log-distance increase');axes[2].axhline(.05,color='#ad443f',ls='--',label='0.05 gate');axes[2].legend(fontsize=8)
    axes[0].legend(fontsize=8);fig.suptitle('E145: privileged offline targets, not learned model outputs')
    fig.savefig(OUT/'target_tradeoffs.png',dpi=170);fig.savefig(OUT/'target_tradeoffs.pdf');plt.close(fig)
    print(json.dumps(verification,indent=2))


if __name__=='__main__':main()
