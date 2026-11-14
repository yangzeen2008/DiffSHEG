"""Supplementary full-clip scoring and descriptive delivery, no new candidates."""
from pathlib import Path
import json, runpy, time, hashlib
import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_CPU_isometry_feasibility_20261024'


def read(p): return json.loads(Path(p).read_text('utf8'))
def rms(a): return float(np.sqrt(np.mean(np.asarray(a)**2)))
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f: json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def bind(p):
    p=Path(p); raw=p.read_bytes()
    return dict(path=p.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def rotation_amp(aa):
    i,j=np.triu_indices(len(aa),1)
    a=R.from_rotvec(aa[i].reshape(-1,3)); b=R.from_rotvec(aa[j].reshape(-1,3))
    return rms(np.rad2deg((a.inv()*b).magnitude()))
def hand_amp(p):
    i,j=np.triu_indices(len(p),1); norms=np.linalg.norm(p[i]-p[j],axis=-1)*100
    return dict(pairwise_RMS_cm=rms(norms),max_pairwise_cm=float(norms.max()))
def bounds(values): return [float(min(values)),float(max(values))]


def main():
    began=time.monotonic(); d=read(OUT/'result_v1.json'); verified=read(OUT/'independent_readback_v1.json')
    assert verified['status'].endswith('PASS')
    save('supplementary_activity_scoring_plan_v1.json',dict(status='FROZEN_BEFORE_ADDITIONAL_METRICS_NO_NEW_CANDIDATES',
        input_bindings=[bind(OUT/n) for n in ('result_v1.json','candidate_arrays_v1.npz','independent_readback_v1.json')],
        script_binding=bind(Path(__file__)),CPU_seconds=60,
        scores='Score every existing candidate: global unique-pair SO3 amplitude all47 and arms8; per-block two-hand position unique-pair RMS and maximum excursion in cm using quaternion FK. Both increases and decreases reported. This supplementary scoring is declared after primary results, not a predeclared acceptance threshold or construction search.',
        candidate_mutations=0,new_model_calls=0,new_updates=0))
    helper=runpy.run_path(str(ROOT/'assets/verify_c010_matched_history_alternatives_v1.py'),run_name='CPU_quaternion_math')
    supplemental=[]
    with np.load(OUT/'candidate_arrays_v1.npz',allow_pickle=False) as arrays:
        for row in d['candidates']:
            assert time.monotonic()-began<60
            si,seed=row['source_index'],row['seed']; clip='Lawrence6' if si==3 else 'Lawrence108'
            source=read(ROOT/f'logs/c010_E9_{clip}_two_anchor_20261021/anchor_E1/render_plan_v1.json')['source']
            names=[source['nodes'][i]['name'] for i in source['joint_nodes']]
            arms=[names.index(n) for n in ('LeftShoulder','LeftArm','LeftForeArm','LeftHand','RightShoulder','RightArm','RightForeArm','RightHand')]
            raw=arrays[f's{si}_{seed}_raw']; candidate=arrays[row['key']]
            pr=helper['quaternion_fk'](raw,source); pc=helper['quaternion_fk'](candidate,source)
            global_amp={}
            for name,ids in (('all47',list(range(47))),('arms8',arms)):
                a,b=rotation_amp(raw[:,ids]),rotation_amp(candidate[:,ids])
                global_amp[name]=dict(raw=a,candidate=b,ratio=b/a)
            blocks=[]
            for start,end in ((0,30),(30,40),(40,50),(50,60)):
                a,b=hand_amp(pr[start:end]),hand_amp(pc[start:end])
                blocks.append(dict(start_frame0=start,end_frame0_exclusive=end,raw=a,candidate=b,
                    pairwise_RMS_ratio=b['pairwise_RMS_cm']/a['pairwise_RMS_cm'],max_excursion_ratio=b['max_pairwise_cm']/a['max_pairwise_cm']))
            supplemental.append(dict(key=row['key'],global_pairwise_rotation_amplitude=global_amp,hand_excursion_by_block=blocks))
    save('supplementary_activity_scores_v1.json',dict(rows=supplemental,seconds=time.monotonic()-began,new_candidates=0,new_model_calls=0,new_updates=0))
    lookup={r['key']:r for r in supplemental}; base={(r['source_index'],r['seed']):r['metrics'] for r in d['controls']}
    combined=[]
    for row in [r for r in d['candidates'] if r['kind']=='combined']:
        control=base[row['source_index'],row['seed']]
        interior_ratio={field:rms([row['metrics']['position'][j][field]['interior_all']['RMS'] for j in ('LeftHand','RightHand')])/rms([control['position'][j][field]['interior_all']['RMS'] for j in ('LeftHand','RightHand')]) for field in ('acceleration_m_s2','jerk_m_s3')}
        combined.append(dict(key=row['key'],source_index=row['source_index'],seed=row['seed'],seam_ratios=row['hand_ratios'],
            interior_ratios=interior_ratio,arm_GT_pose_RMS_delta_deg=row['vs_raw']['arms8']['pose_RMS_delta_degrees'],
            firstframe_arm_activity_ratio=row['vs_raw']['arms8']['amplitude_from_first_ratio'],
            global_pairwise_arm_activity_ratio=lookup[row['key']]['global_pairwise_rotation_amplitude']['arms8']['ratio'],
            hand_block_excursion_ratio_range=bounds([b['pairwise_RMS_ratio'] for b in lookup[row['key']]['hand_excursion_by_block']]),
            max_hand_step_cm={j:dict(raw=control['position'][j]['max_step_cm'],candidate=row['metrics']['position'][j]['max_step_cm']) for j in ('LeftHand','RightHand')}))
    probes=[r for r in d['candidates'] if r['kind']=='isolated']
    exit_ratios=[e['jerk']['candidate_RMS']/e['jerk']['raw_RMS'] for r in probes for e in r['exit_supports']]
    stages=[]
    for kind in ('conditional','first_window'):
        for step in (0,12,25,37,49):
            parts=[r['parts']['arms8'] for r in d['endpoint_decomposition'] if r['kind']==kind and r['step_index0']==step]
            stages.append(dict(kind=kind,step_index0=step,nominal_tau=[1,.76,.50,.26,.02][(0,12,25,37,49).index(step)],windows=len(parts),
                before_alignment_arm_RMS_deg=rms([r['endpoint_to_final_pose_RMS_deg'] for r in parts]),
                after_alignment_arm_RMS_deg=rms([r['after_constant_offset_alignment_RMS_deg'] for r in parts]),
                shape_fraction_range=bounds([r['increment_change_shape_energy_fraction'] for r in parts]),
                scale_fraction_range=bounds([r['increment_change_scale_energy_fraction'] for r in parts])))
    summary=dict(status='CPU_FEASIBILITY_REVIEWED_NOT_DEPLOYED',combined_tracks=combined,endpoint_stages=stages,
        isolated_probes=dict(count=12,seam_jerk_ratio_range=bounds([r['hand_ratios']['jerk_m_s3'] for r in probes]),
            seam_acceleration_ratio_range=bounds([r['hand_ratios']['acceleration_m_s2'] for r in probes]),
            exit_jerk_cases=len(exit_ratios),exit_jerk_worse=sum(v>1 for v in exit_ratios),exit_jerk_ratio_range=bounds(exit_ratios),
            pose_GT_arms_worse=sum(r['vs_raw']['arms8']['pose_RMS_delta_degrees']>0 for r in probes)),
        local_rotation_pairwise_amplitude_max_abs_error_deg=verified['max_errors']['amplitude'],
        conclusions=[
            'At this fixed radius, coherent per-block orientation offsets improve all12 isolated entries while keeping within-block local rotation amplitude and angular increments. This separates one reparable boundary component from within-block shape dynamics.',
            '7of8 observed isolated exits worsen; all4 combined tracks reduce seam dynamics but retain nearly unchanged interior jerk, with global activity costs. No complete no-cost or closed-loop repair established.',
            'At fixed tau.26,77-95percent of conditional and81-94percent of first-window body-increment change energy is orthogonal to per-joint uniform scaling. Late endpoint-to-final changes are not explained by uniform amplitude scaling or a constant pose bias alone. The estimate is a tangent extrapolation, not an intermediate playable sample; this is not causal denoising-error attribution.',
            'No numerical tolerance here is a naturalness threshold; four tracks are repeated observations on two exposed clips and one speaker.'],
        next_step='Keep training stopped. Prepare a distinct free-region time-varying correction that anchors the exit to original output, explicitly protects local/global activity on both sides, bounds per-joint pose, and scores untouched interior separately. Freeze construction before new candidates. No default promotion or new model batch implied.',
        new_model_calls=0,new_updates=0,GPU_calls=0,default_changed=False,quality_accepted=False)
    save('summary_v1.json',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4.7),constrained_layout=True)
    x=np.arange(4); labels=['L6 / B','L6 / A','L108 / B','L108 / A']
    axes[0].bar(x-.17,[r['seam_ratios']['jerk_m_s3'] for r in combined],width=.34,label='Seam hand jerk')
    axes[0].bar(x+.17,[r['interior_ratios']['jerk_m_s3'] for r in combined],width=.34,label='Interior hand jerk')
    axes[0].axhline(1,color='black',ls='--');axes[0].set_xticks(x,labels,rotation=20);axes[0].set_ylim(.8,1.04);axes[0].set_ylabel('Candidate / raw');axes[0].legend(fontsize=8);axes[0].set_title('Boundary gain; interior remains')
    axes[1].bar(x-.17,[r['global_pairwise_arm_activity_ratio'] for r in combined],width=.34,label='Full-clip pairwise')
    axes[1].bar(x+.17,[r['firstframe_arm_activity_ratio'] for r in combined],width=.34,label='Full-clip vs first frame')
    axes[1].axhline(1,color='black',ls='--');axes[1].set_xticks(x,labels,rotation=20);axes[1].set_ylim(.95,1.02);axes[1].set_ylabel('Arm amplitude / raw');axes[1].legend(fontsize=8);axes[1].set_title('Block pairwise amplitude exact; global varies')
    for kind,color in (('conditional','tab:blue'),('first_window','tab:orange')):
        selected=[s for s in stages if s['kind']==kind]
        lo=[s['shape_fraction_range'][0]*100 for s in selected];hi=[s['shape_fraction_range'][1]*100 for s in selected]
        t=[s['nominal_tau'] for s in selected]
        axes[2].fill_between(t,lo,hi,color=color,alpha=.2)
        axes[2].plot(t,lo,'o-',color=color,label=kind+' range');axes[2].plot(t,hi,'o-',color=color)
    axes[2].invert_xaxis();axes[2].set_ylim(0,100);axes[2].set_xlabel('Fixed observed solver tau');axes[2].set_ylabel('Non-scaling increment-change energy (%)');axes[2].legend(fontsize=8);axes[2].set_title('Late change is more than uniform scaling')
    fig.suptitle('Saved-array CPU probes only: fixed 2deg offsets, no training or model calls',fontsize=12)
    for ext in ('png','pdf'):
        path=OUT/f'feasibility_overview_v1.{ext}';assert not path.exists();fig.savefig(path,dpi=180)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
