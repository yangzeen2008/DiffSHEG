"""Independent matrix-path E146 reconstruction, preserving all old artifacts."""
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
DATA=BASE/'hand_history_distribution_v1';LABELS=BASE/'hand_residual_target_v1'
OUT=BASE/'hand_residual_sequence_v1'
CHECKS=0


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def check(x,y):
    global CHECKS
    np.testing.assert_allclose(x,y,atol=2e-8,rtol=2e-8);CHECKS+=int(np.size(x))
def compare(x,y):
    assert x.keys()==y.keys()
    for key in x:
        if isinstance(x[key],dict):compare(x[key],y[key])
        elif isinstance(x[key],str):assert x[key]==y[key]
        else:check(x[key],y[key])
def inv(x):return x.swapaxes(-2,-1)
def logs(x):return np.rad2deg(Rotation.from_matrix(x.reshape(-1,3,3)).as_rotvec()).reshape(*x.shape[:-2],3)
def rms(x,angle=False):return float(np.sqrt(np.mean(np.sum(x*x,axis=-1) if angle else x*x)))
def matrices(x,bank):
    raw=x.astype(np.float64)[...,:141]*np.maximum(bank['aa_std'],.01)+bank['aa_mean']
    return Rotation.from_rotvec(raw.reshape(-1,3)).as_matrix().reshape(*x.shape[:-1],47,3,3)
def velocity(x):return logs(inv(x[...,:-1,:,:,:])@x[...,1:,:,:,:])
def jerk(v):return v[...,2:,:,:]-2*v[...,1:-1,:,:]+v[...,:-2,:,:]
def emitted(x):return np.stack([np.concatenate([clip[i,20:30] for i in range(len(clip))],axis=0) for clip in x])


def panel(values,target,bank,groups):
    exact=[];diff=[]
    for clip in values:
        exact.append([np.array_equal(clip[i,:20],clip[i-1,10:30]) for i in range(1,len(clip))])
        diff.append([float(np.max(np.abs(clip[i,:20].astype(np.float64)-clip[i-1,10:30].astype(np.float64)))) for i in range(1,len(clip))])
    n=int(np.size(exact));ok=int(np.sum(exact))
    history={'status':'PASS' if n==ok else 'SELF_HISTORY_MISMATCH','edges':n,'exact_edges':ok,
             'mismatched_edges':n-ok,'max_abs_normalized':float(np.max(diff)),'edge_max_abs_normalized':diff}
    p,g=matrices(values,bank),matrices(target,bank)
    ps,gs=emitted(p),emitted(g)
    pv,gv=velocity(ps),velocity(gs);pj,gj=jerk(pv),jerk(gv)
    inside=[i for i in range(len(ps[0])-3) if i//10==(i+3)//10]
    crossing=[i for i in range(len(ps[0])-3) if i//10!=(i+3)//10]
    history_error=logs(inv(p[:,:-1,10:30])@p[:,1:,:20])
    sequence_error=logs(inv(gs)@ps)
    rows={}
    for group,ids in groups.items():
        row={'history_mismatch_rms_deg':rms(history_error[...,ids,:],True)}
        for name in ('local_boundary','emitted_boundary'):
            if name=='local_boundary':
                support=p[:,1:,17:23];truth=g[:,1:,17:23]
            else:
                support=np.stack([ps[:,b-3:b+3] for b in range(10,len(ps[0]),10)],axis=1)
                truth=np.stack([gs[:,b-3:b+3] for b in range(10,len(gs[0]),10)],axis=1)
            v,t=velocity(support)[...,ids,:],velocity(truth)[...,ids,:]
            j,k=jerk(v),jerk(t)
            row[name]={'entry_angle_rms_deg':rms(v[...,2,:,:],True),'gt_entry_angle_rms_deg':rms(t[...,2,:,:],True),
                       'jerk':rms(j),'gt_jerk':rms(k),'jerk_ratio':rms(j)/max(rms(k),1e-12),'matched_jerk_error':rms(j-k)}
        seq={'frames_per_clip':len(ps[0]),'velocity_stencils_per_clip':len(pv[0]),'jerk_stencils_per_clip':len(pj[0]),
             'interior_jerk_stencils_per_clip':len(inside),'boundary_jerk_stencils_per_clip':len(crossing),
             'pose_rms_deg':rms(sequence_error[...,ids,:],True),'speed':rms(pv[...,ids,:]),'gt_speed':rms(gv[...,ids,:]),
             'speed_ratio':rms(pv[...,ids,:])/max(rms(gv[...,ids,:]),1e-12),
             'jerk':rms(pj[...,ids,:]),'gt_jerk':rms(gj[...,ids,:]),
             'jerk_ratio':rms(pj[...,ids,:])/max(rms(gj[...,ids,:]),1e-12),
             'matched_jerk_error':rms((pj-gj)[...,ids,:]),
             'interior_jerk':rms(pj[:,inside][...,ids,:]),'boundary_jerk':rms(pj[:,crossing][...,ids,:])}
        check(seq['jerk']**2,(len(inside)*seq['interior_jerk']**2+len(crossing)*seq['boundary_jerk']**2)/len(pj[0]))
        check(seq['boundary_jerk'],row['emitted_boundary']['jerk'])
        row['emitted_sequence']=seq;rows[group]=row
    return {'history':history,'groups':rows}


def energy(base,oracle,bank,ids):
    p,y=matrices(base,bank),matrices(oracle,bank)
    pairs={'speed':(velocity(p[:,:,20:30])[...,ids,:],velocity(y[:,:,20:30])[...,ids,:]),
           'excursion':(logs(inv(p[:,:,20:21])@p[:,:,20:30])[...,ids,:],logs(inv(y[:,:,20:21])@y[:,:,20:30])[...,ids,:])}
    rows={}
    for name,(v,u) in pairs.items():
        factor=3 if name=='excursion' else 1
        b=float(np.vdot(v,v)/v.size*factor);a=float(np.vdot(u,u)/u.size*factor);d=u-v
        cross=float(2*np.vdot(v,d)/v.size*factor);added=float(np.vdot(d,d)/d.size*factor)
        rows[name]={'before_squared_rms':b,'after_squared_rms':a,'energy_change':a-b,'cross_term':cross,'added_term':added}
        check(a-b,cross+added)
    return rows


def main():
    protocol,result=read(OUT/'protocol.json'),read(OUT/'summary.json')
    assert result['protocol_sha256']==sha(OUT/'protocol.json')
    for path,expected in {**protocol['input_hashes'],**protocol['source_hashes']}.items():assert sha(ROOT/path)==expected,path
    assert result['elapsed_seconds']<=protocol['resources']['max_seconds']
    assert result['new_model_windows']==result['optimizer_updates']==0
    assert not result['reserved_sources_read'] and not result['sealed_outputs_read'] and not result['actual_candidate_rollout']
    bank=dict(np.load(DATA/'data.npz',allow_pickle=False));target=bank['target'];groups=protocol['contract']['groups']
    compare(panel(target,target,bank,groups),result['gt_control'])
    reset={}
    for model in ('e9','gesture_only'):
        base=np.load(DATA/(model+'.npy'),allow_pickle=False);oracle=np.load(LABELS/(model+'_oracle.npy'),allow_pickle=False)
        for name,arr in (('proposal',base),('offline_target',oracle)):
            compare(panel(arr,target,bank,groups),result['models'][model]['branches'][name]['pooled'])
            for i in range(4):compare(panel(arr[i:i+1],target[i:i+1],bank,groups),result['models'][model]['branches'][name]['clips'][i])
        en=result['models'][model]['activity_energy']
        for group,ids in groups.items():
            compare(energy(base[:,1:],oracle[:,1:],bank,ids),en['pooled'][group])
            for i in range(4):compare(energy(base[i:i+1,1:],oracle[i:i+1,1:],bank,ids),en['clips'][i][group])
        p,y=matrices(base,bank),matrices(oracle,bank)
        correction=y@inv(p)
        reset_angles=np.linalg.norm(logs(inv(correction[:,:-1,29])@correction[:,1:,20]),axis=-1)
        c=np.load(LABELS/(model+'_bounded_correction.npy'),allow_pickle=False)
        expected=np.rad2deg(np.linalg.norm(c[:,:-1],axis=-1))
        check(reset_angles[...,groups['finger']],expected)
        reset[model]={g:{'pooled_rms_deg':float(np.sqrt(np.mean(reset_angles[...,ids]**2))),
                         'clips_rms_deg':np.sqrt(np.mean(reset_angles[...,ids]**2,axis=(1,2))).tolist()} for g,ids in groups.items()}
    receipt={'status':'PASS','matrix_panels':21,'numeric_elements_checked':CHECKS,
             'exact_correction_reset_identity':True,'correction_reset_angles':reset,
             'protocol_sha256':sha(OUT/'protocol.json'),'summary_sha256':sha(OUT/'summary.json'),
             'verifier_sha256':sha(Path(__file__)),'new_model_windows':0,'optimizer_updates':0}
    with (OUT/'verification.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
    (OUT/'status.json').write_text(json.dumps({'stage':result['status'],'active_model_work':False,'independent_verification':'PASS'},indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    for mi,model in enumerate(('e9','gesture_only')):
        b=result['models'][model]['branches'];off=b['offline_target']['pooled']['groups']['finger']
        values=[b['proposal']['pooled']['groups']['finger']['emitted_boundary']['jerk_ratio'],
                off['local_boundary']['jerk_ratio'],off['emitted_boundary']['jerk_ratio']]
        axes[0].bar(np.arange(3)+(mi-.5)*.36,values,.36,label='E9 proposal' if mi==0 else 'E140 proposal',color=('#4c83ac','#d48149')[mi])
        ratio=[b['offline_target']['clips'][i]['groups']['finger']['emitted_boundary']['jerk']/b['offline_target']['clips'][i]['groups']['finger']['local_boundary']['jerk'] for i in range(4)]
        axes[1].bar(np.arange(4)+(mi-.5)*.36,ratio,.36,label='E9 proposal' if mi==0 else 'E140 proposal',color=('#4c83ac','#d48149')[mi])
    axes[0].set_xticks(range(3),['Actual FM\nsequence','Offline target\nlocal seam','Offline target\nemitted seam'])
    axes[0].set_ylabel('Finger boundary jerk / GT')
    axes[1].set_xticks(range(4),['Wayne','Scott','Solomon','Lawrence'],rotation=15)
    axes[1].set_ylabel('Offline emitted / local boundary jerk')
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.legend(fontsize=8);ax.axhline(1,color='#555',lw=.8,ls='--')
    fig.suptitle('E146: archived target concatenation; no new model rollout')
    fig.savefig(OUT/'emitted_boundary_audit.png',dpi=170);fig.savefig(OUT/'emitted_boundary_audit.pdf');plt.close(fig)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
