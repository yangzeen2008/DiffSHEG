"""Physical endpoint-estimate metrics along the actual, unchanged solver path."""
from pathlib import Path
import ast,hashlib,json,runpy,time
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_actual_ODE_trace_20261022'
PRIOR=ROOT/'logs/c010_matched_history_diagnostic_20261022_retry4'


def read(p):return json.loads(Path(p).read_text('utf-8'))


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def rms(x):return float(np.sqrt(np.mean(np.asarray(x,dtype=float)**2)))


def main():
    began=time.monotonic();plan=read(OUT/'execution_plan_v1.json');runtime=OUT/'runtime'
    receipt=read(runtime/'supervisor_receipt.json');report=read(runtime/'worker_report_v1.json')
    assert receipt['completed'] and receipt['cleanup_verified'] and report['field_calls']==3200
    assert report['model_hash_before']==report['model_hash_after']==plan['checkpoint_encoder_sha256']
    scorer=runpy.run_path(str(ROOT/'assets/analyze_c010_matched_history_diagnostic_v6.py'),run_name='frozen_physical_math_only')
    tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf-8-sig'))
    n=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets))
    names=ast.literal_eval(n.value);arms=[names.index(n) for n in scorer['ARMS']]
    previous_noise=read(PRIOR/'runtime/paired_noise_evidence_v1.json')['rows']
    rows=[];finals=[];midpoints=[];arrays={}
    with np.load(PRIOR/'runtime/diagnostic_outputs_v1.npz',allow_pickle=False) as proxies:
        for group in plan['groups']:
            si=group['source_index'];bi=group['batch_index'];clip='Lawrence6' if si==3 else 'Lawrence108'
            source=read(ROOT/f'logs/c010_E9_{clip}_two_anchor_20261021/anchor_E1/render_plan_v1.json')['source']
            with np.load(ROOT/group['bank'],allow_pickle=False) as bank:
                mean,std=bank['aa_mean'].astype(float),bank['aa_std'].astype(float)
                targets=bank['target'][bi,:4,:,:141].astype(float)
            for seed in plan['seeds']:
                for wi in range(4):
                    assert time.monotonic()-began<180
                    r=next(r for r in report['replays'] if (r['source_index'],r['seed'],r['window_index'])==(si,seed,wi))
                    old=next(r for r in previous_noise if (r['source_index'],r['seed'],r['window_index'],r['condition'])==(si,seed,wi,'raw_replay'))
                    assert all(r[k]==old[k] for k in ('initial_noise_sha256','prefix_noise_sha256'))
                    p=ROOT/r['trace_binding']['path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['trace_binding']['sha256']
                    with np.load(p,allow_pickle=False) as z:trace={k:z[k].copy() for k in z.files}
                    prefix=20 if wi else 0;label=f's{si}_seed{seed}_w{wi}'
                    gt=(targets[wi]*std+mean).reshape(34,47,3)
                    final=(trace['final'][:,:141].astype(float)*std+mean).reshape(34,47,3)
                    final_metrics=scorer['metrics'](final,gt,source,arms,prefix=prefix)
                    finals.append(dict(source_index=si,seed=seed,window_index=wi,kind='conditional' if wi else 'first_window',metrics=final_metrics))
                    estimates=trace['x_k1'].astype(float)-trace['solver_grid'][:-1,None,None].astype(float)*trace['v_stages'][:,0].astype(float)
                    estimates=np.where(trace['known_mask'][None],trace['known_context'][None],estimates)
                    arrays[label+'_endpoint_estimates']=estimates
                    for step in range(50):
                        aa=(estimates[step,:,:141]*std+mean).reshape(34,47,3)
                        metric=scorer['metrics'](aa,gt,source,arms,prefix=prefix)
                        distance=np.rad2deg((Rotation.from_rotvec(aa[prefix:30].reshape(-1,3)).inv()*Rotation.from_rotvec(final[prefix:30].reshape(-1,3))).magnitude()).reshape(30-prefix,47)
                        row=dict(source_index=si,seed=seed,window_index=wi,kind='conditional' if wi else 'first_window',step_index0=step,
                            solver_tau=float(trace['solver_grid'][step]),model_tau=float(trace['times'][step,0]),metrics=metric,
                            estimated_endpoint_to_final_arm_RMS_deg=rms(distance[:,arms]),
                            noisy_state_free_temporal3_coordinate_RMS=rms(np.diff(trace['x_k1'][step,prefix:30,:141],n=3,axis=0)),
                            k1_field_free_temporal3_coordinate_RMS=rms(np.diff(trace['v_stages'][step,0,prefix:30,:141],n=3,axis=0)))
                        rows.append(row)
                    # Strict time match only at tau=.50; .76/.26 are not old .75/.25.
                    linear=proxies[label+'_raw_tau50']
                    laa=(linear[:,:141].astype(float)*std+mean).reshape(34,47,3)
                    on=next(r for r in rows if (r['source_index'],r['seed'],r['window_index'],r['step_index0'])==(si,seed,wi,25))
                    midpoints.append(dict(source_index=si,seed=seed,window_index=wi,kind=on['kind'],
                        linear_path_metrics=scorer['metrics'](laa,gt,source,arms,prefix=prefix),
                        actual_path_metrics=on['metrics'],final_metrics=final_metrics))
    assert len(rows)==800 and len(finals)==16 and len(midpoints)==16
    summaries=[];focus=plan['focus_stage_indices0']
    metrics=('interior_hand_acceleration_RMS','interior_hand_jerk_RMS','arm_generated_pose_GT_RMS_deg','generated_arm_pairwise_amplitude_deg')
    for kind in ('conditional','first_window'):
        fr=[r for r in finals if r['kind']==kind]
        keys=metrics+(('seam_hand_jerk_RMS','seam_hand_acceleration_RMS') if kind=='conditional' else ())
        final_pool={k:rms([r['metrics'][k] for r in fr]) for k in keys}
        stages=[]
        for step in range(50):
            subset=[r for r in rows if r['kind']==kind and r['step_index0']==step]
            pooled={k:rms([r['metrics'][k] for r in subset]) for k in keys}
            stages.append(dict(step_index0=step,solver_tau=subset[0]['solver_tau'],pooled_RMS=pooled,
                pooled_over_final={k:pooled[k]/final_pool[k] for k in keys},
                endpoint_to_final_arm_RMS_deg=rms([r['estimated_endpoint_to_final_arm_RMS_deg'] for r in subset]),
                final_larger_than_estimate_counts={k:sum(next(f for f in fr if (f['source_index'],f['seed'],f['window_index'])==(r['source_index'],r['seed'],r['window_index']))['metrics'][k]>r['metrics'][k] for r in subset) for k in keys}))
        summaries.append(dict(kind=kind,windows=len(fr),final_pooled=final_pool,stages=stages,
            focus_stages=[s for s in stages if s['step_index0'] in focus]))
    with (OUT/'endpoint_estimates_v1.npz').open('xb') as f:np.savez(f,**arrays)
    save('physical_stage_metrics_v1.json',dict(status='ALL800_ON_TRAJECTORY_ENDPOINT_ESTIMATES_SCORED',rows=rows,finals=finals,
        midpoints=midpoints,summaries=summaries,elapsed_seconds=time.monotonic()-began,
        interpretation='x-tau*v is a local tangent endpoint estimate along the actual solver trajectory, not the actual integrated final output. Early noisy states are not playable motion. These observational stages do not isolate numerical solver error or prove a unique root cause.',
        new_updates=0,new_model_calls=0))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for row,summary in enumerate(summaries):
        keys=('interior_hand_acceleration_RMS','interior_hand_jerk_RMS','generated_arm_pairwise_amplitude_deg')
        for ax,key in zip(axes[row],keys):
            ax.plot([s['solver_tau'] for s in summary['stages']],[s['pooled_over_final'][key] for s in summary['stages']],label=summary['kind'])
            ax.axhline(1,color='black',linestyle='--');ax.invert_xaxis();ax.set_yscale('log')
            ax.set_title(key.replace('_RMS','').replace('_',' '));ax.set_xlabel('Actual solver tau: noise to final');ax.set_ylabel('Endpoint estimate / final');ax.legend(fontsize=8)
    fig.suptitle('Observed RK4/50 path; conditional and first-window supports separated')
    for ext in ('png','pdf'):
        path=OUT/f'actual_path_endpoint_dynamics_v1.{ext}';assert not path.exists();fig.savefig(path,dpi=170)
    print(json.dumps([dict(kind=s['kind'],final=s['final_pooled'],focus=s['focus_stages']) for s in summaries],ensure_ascii=False,indent=2))


if __name__=='__main__':main()
