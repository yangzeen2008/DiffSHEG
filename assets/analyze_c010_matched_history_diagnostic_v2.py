"""CPU physical readback of one supervised, frozen matched-history diagnostic."""
from pathlib import Path
import hashlib,json,time
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_matched_history_diagnostic_20261022_retry1'
ARMS=("RShoulder","RArm","RArm1","RHand","LShoulder","LArm","LArm1","LHand")


def read(p):return json.loads(Path(p).read_text('utf-8'))


def save(name,data):
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)


def rms(x):return float(np.sqrt(np.mean(np.asarray(x,dtype=float)**2)))


def angular_distance(a,b):
    assert a.shape==b.shape
    return np.rad2deg((Rotation.from_rotvec(a.reshape(-1,3)).inv()*Rotation.from_rotvec(b.reshape(-1,3))).magnitude()).reshape(a.shape[:-1])


def fk(aa,source):
    nodes=source['nodes'];n=len(aa)
    local=np.tile(np.eye(3),(n,len(nodes),1,1))
    local[:,source['joint_nodes']]=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(n,47,3,3)
    world=np.empty_like(local);pos=np.zeros((n,len(nodes),3))
    for i,node in enumerate(nodes):
        p=node['parent'];assert p<i
        if p<0:world[:,i]=local[:,i]
        else:
            world[:,i]=world[:,p]@local[:,i]
            pos[:,i]=pos[:,p]+np.einsum('tij,j->ti',world[:,p],np.asarray(node['offset'])/100)
    return pos


def activity(aa,arms):
    # All pair distances, including diagonal, on the same ten generated frames.
    r=Rotation.from_rotvec(aa[:,arms].reshape(-1,3)).as_matrix().reshape(len(aa),len(arms),3,3)
    rel=r[:,None].swapaxes(-1,-2)@r[None,:]
    angles=np.rad2deg(Rotation.from_matrix(rel.reshape(-1,3,3)).magnitude())
    return rms(angles)


def metrics(aa,gt,source,arms,*,prefix=20,end=30):
    positions=fk(aa,source);reference=fk(gt,source)
    indices={n['name']:i for i,n in enumerate(source['nodes'])}
    hands=[indices['Bip01 L Hand'],indices['Bip01 R Hand']]
    p=positions[:,hands]
    g=reference[:,hands]
    result=dict(generated_frame_count=end-prefix,arm_generated_pose_GT_RMS_deg=rms(angular_distance(aa[prefix:end],gt[prefix:end])[:,arms]),
                all_generated_pose_GT_RMS_deg=rms(angular_distance(aa[prefix:end],gt[prefix:end])),
                generated10_arm_pairwise_amplitude_deg=activity(aa[prefix:end],arms),
                GT_generated10_arm_pairwise_amplitude_deg=activity(gt[prefix:end],arms))
    result['amplitude_GT_ratio']=result['generated10_arm_pairwise_amplitude_deg']/result['GT_generated10_arm_pairwise_amplitude_deg']
    for order,name in ((1,'speed'),(2,'acceleration'),(3,'jerk')):
        d=np.diff(p,n=order,axis=0)*15**order
        ref=np.diff(g,n=order,axis=0)*15**order
        # RMS of vector magnitudes, both hands pooled; all endpoints committed.
        sq=np.sum(d*d,axis=-1);gsq=np.sum(ref*ref,axis=-1)
        start=np.arange(len(d));endpoints=start+order
        interior=(start>=prefix)&(endpoints<end)
        crossing=(start<prefix)&(endpoints>=prefix)&(endpoints<end)
        for region,mask in [('interior',interior),('seam',crossing)]:
            if not mask.any():continue
            result[f'{region}_hand_{name}_RMS']=float(np.sqrt(np.mean(sq[mask])))
            result[f'{region}_GT_hand_{name}_RMS']=float(np.sqrt(np.mean(gsq[mask])))
            result[f'{region}_hand_{name}_GT_ratio']=result[f'{region}_hand_{name}_RMS']/result[f'{region}_GT_hand_{name}_RMS']
    steps=np.linalg.norm(np.diff(p,axis=0),axis=-1)*100
    result['first_free_hand_step_cm']=steps[prefix-1].tolist() if prefix else None
    result['largest_committed_free_hand_step_cm']=float(steps[max(0,prefix-1):end-1].max())
    return result


def main():
    began=time.monotonic();plan=read(OUT/'execution_plan_v1.json');runtime=OUT/'runtime'
    receipt=read(runtime/'supervisor_receipt.json');report=read(runtime/'worker_report_v1.json')
    assert receipt['completed'] and receipt['cleanup_verified'] and receipt['exit_code']==0
    assert report['field_calls']==plan['expected_field_calls'] and report['optimizer_updates']==0
    assert report['model_hash_before']==report['model_hash_after']==plan['checkpoint_encoder_sha256']
    raw=(ROOT/report['outputs_binding']['path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==report['outputs_binding']['sha256']
    replay=read(runtime/'replay_gate_v1.json');assert len(replay['rows'])==16
    assert all(r['batch_bitwise_exact'] for r in replay['rows'])
    noise=read(runtime/'paired_noise_evidence_v1.json')
    for row in noise['rows']:
        if row['condition']=='GT_history':
            rawrow=next(r for r in noise['rows'] if (r['source_index'],r['seed'],r['window_index'],r['condition'])==
                        (row['source_index'],row['seed'],row['window_index'],'raw_replay'))
            assert all(row[k]==rawrow[k] for k in ('initial_noise_sha256','prefix_noise_sha256','rng_after_sha256'))
    # AST-only canonical joint names; no dataset/model import in this reader.
    import ast
    tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf-8-sig'))
    node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets))
    names=ast.literal_eval(node.value);arms=[names.index(n) for n in ARMS]
    rows=[];proxies=[];first=[]
    with np.load(runtime/'diagnostic_outputs_v1.npz',allow_pickle=False) as outputs:
        for group in plan['groups']:
            si=group['source_index'];bi=group['batch_index']
            clip='Lawrence6' if si==3 else 'Lawrence108'
            source=read(ROOT/f'logs/c010_E9_{clip}_two_anchor_20261021/anchor_E1/render_plan_v1.json')['source']
            with np.load(ROOT/group['bank'],allow_pickle=False) as z:
                mean,std=z['aa_mean'].astype(float),z['aa_std'].astype(float)
                target=z['target'][bi,:4].astype(float)
            for seed in plan['seeds']:
                for wi in range(4):
                    base=f's{si}_seed{seed}_w{wi}'
                    gt=(target[wi,:,:141]*std+mean).reshape(34,47,3)
                    conditions=['raw'] if wi==0 else ['raw','GT_history']
                    for condition in conditions:
                        aa=(outputs[base+'_'+condition][:,:141].astype(float)*std+mean).reshape(34,47,3)
                        measured=metrics(aa,gt,source,arms,prefix=0 if wi==0 else 20)
                        row=dict(source_index=si,clip=clip,seed=seed,window_index=wi,condition=condition,metrics=measured)
                        if wi==0:first.append(row)
                        else:rows.append(row)
                        for tau in plan['flow_times']:
                            estimate=outputs[base+'_'+condition+f'_tau{int(tau*100):02d}']
                            paa=(estimate[:,:141].astype(float)*std+mean).reshape(34,47,3)
                            proxies.append(dict(source_index=si,seed=seed,window_index=wi,condition=condition,tau=tau,
                                metrics=metrics(paa,gt,source,arms,prefix=0 if wi==0 else 20)))
    pairs=[]
    for row in rows:
        if row['condition']!='raw':continue
        other=next(r for r in rows if (r['source_index'],r['seed'],r['window_index'],r['condition'])==
                   (row['source_index'],row['seed'],row['window_index'],'GT_history'))
        ratios={k:other['metrics'][k]/row['metrics'][k] for k in ('seam_hand_acceleration_RMS','seam_hand_jerk_RMS',
            'interior_hand_acceleration_RMS','interior_hand_jerk_RMS','generated10_arm_pairwise_amplitude_deg')}
        pairs.append(dict(source_index=row['source_index'],seed=row['seed'],window_index=row['window_index'],
            GT_history_over_raw=ratios,arm_pose_GT_RMS_delta_deg=other['metrics']['arm_generated_pose_GT_RMS_deg']-row['metrics']['arm_generated_pose_GT_RMS_deg']))
    proxy_summaries=[]
    for tau in plan['flow_times']:
        subset=[p for p in proxies if p['window_index']>0 and p['condition']=='raw' and p['tau']==tau]
        for name in ('seam_hand_jerk_RMS','interior_hand_acceleration_RMS','arm_generated_pose_GT_RMS_deg'):
            estimates=[p['metrics'][name] for p in subset]
            actual=[next(r for r in rows if (r['source_index'],r['seed'],r['window_index'],r['condition'])==
                         (p['source_index'],p['seed'],p['window_index'],'raw'))['metrics'][name] for p in subset]
            ratios=np.asarray(estimates)/np.asarray(actual)
            proxy_summaries.append(dict(tau=tau,metric=name,estimate_over_RK4_range=[float(ratios.min()),float(ratios.max())],
                descriptive_Spearman=float(spearmanr(estimates,actual).statistic)))
    ranges={k:[min(p['GT_history_over_raw'][k] for p in pairs),max(p['GT_history_over_raw'][k] for p in pairs)] for k in pairs[0]['GT_history_over_raw']}
    counts={k:sum(p['GT_history_over_raw'][k]<1 for p in pairs) for k in pairs[0]['GT_history_over_raw']}
    save('physical_metrics_v1.json',dict(status='MATCHED_HISTORY_DIAGNOSTIC_PHYSICAL_READBACK_COMPLETE',
        scope='Two exposed clips, one speaker, four tracks and12 overlapping conditional windows. Same original batch and exact initial/prefix noise. GT-history changes all192 channels and is an oracle intervention, not a deployable trajectory.',
        rows=rows,pairs=pairs,GT_history_over_raw_ranges=ranges,GT_history_lower_counts_out_of12=counts,
        first_window_rows=first,single_pass_rows=proxies,single_pass_summary=proxy_summaries,
        caveats=['GT-history outputs are independent local continuations; no recursive GT-history rollouts or original material replacement.',
                 'First-window no-seam metrics are distinct from conditional free10 metrics. Acceleration/jerk are accompanied by pose and local amplitude.',
                 'Single-pass inputs include target motion on a linear noise path. They are training-style proxies, not intermediate RK4 states; tau-dependent low error is not proof of deployable quality.',
                 'Context substitution simultaneously changes pose and expression history, so effects cannot be attributed to pose history alone.',
                 'All counts and correlations are descriptive for dependent windows; no significance, population generalization or training admission.'],
        field_calls=report['field_calls'],optimizer_updates=0,default_changed=False,
        elapsed_analysis_seconds=time.monotonic()-began))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    x=np.arange(12)
    for ax,name,title in zip(axes,('seam_hand_jerk_RMS','interior_hand_acceleration_RMS','generated10_arm_pairwise_amplitude_deg'),
                             ('Seam hand jerk','Interior hand acceleration','Generated10 arm amplitude')):
        ax.bar(x,[p['GT_history_over_raw'][name] for p in pairs]);ax.axhline(1,color='black',linestyle='--')
        ax.set_title(title);ax.set_ylabel('GT-history / saved-history');ax.set_xlabel('Fixed source / seed / window order')
    fig.suptitle('Fixed-noise history intervention: one speaker, four tracks,12 dependent windows')
    for ext in ('png','pdf'):
        path=OUT/f'matched_history_tradeoffs_v1.{ext}';assert not path.exists();fig.savefig(path,dpi=170)
    print(json.dumps(dict(ranges=ranges,lower_counts=counts,proxy_summaries=proxy_summaries),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
