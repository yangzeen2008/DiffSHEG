"""Independent SciPy-Slerp construction check and saved-array tradeoff report."""
from pathlib import Path
import hashlib,json,importlib.util,time
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_boundary_repair_feasibility_20261022'
BASE=ROOT/'logs/c010_reported_motion_localization_20261022'
SEAMS=(30,40,50)

def bind(p):
    p=Path(p);p=p if p.is_absolute() else ROOT/p;x=p.read_bytes()
    return dict(path=p.relative_to(ROOT).as_posix(),bytes=len(x),sha256=hashlib.sha256(x).hexdigest())
def check(b):assert bind(b['path'])==b,b['path']
def save(name,data):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
def rms(x):return float(np.sqrt(np.mean(np.asarray(x)**2)))

def independent_release(aa,b,length):
    out=aa.copy()
    # Independently use Rotation composition and Slerp rather than matrix exp.
    for joint in range(47):
        rr=Rotation.from_rotvec(aa[:,joint]);entry=(rr[b-2].inv()*rr[b-1]).as_rotvec();first=rr[b-1]*Rotation.from_rotvec(entry)
        target=rr[b+length-1];delta=(first.inv()*target).as_rotvec();exit_=(target.inv()*rr[b+length]).as_rotvec()
        den=max(float(delta@delta),1e-8);s0=np.clip((length-1)*(entry@delta)/den,0,3);s1=np.clip((length-1)*(exit_@delta)/den,0,3)
        u=np.linspace(0,1,length);phase=u*u*(3-2*u)+s0*u*(1-u)**2-s1*u*u*(1-u)
        phase=np.maximum.accumulate(np.clip(phase,0,1))
        interp=Slerp([0,1],Rotation.from_quat(np.stack([first.as_quat(),target.as_quat()])))(phase)
        out[b:b+length-1,joint]=interp[:-1].as_rotvec()
    return out

def main():
    started=time.monotonic();result=json.loads((OUT/'result_v1.json').read_text('utf8'));plan=json.loads((OUT/'execution_plan_v1.json').read_text('utf8'))
    assert result['input_bindings']==plan['input_bindings']
    for b in result['input_bindings']+[result['array_binding']]:check(b)
    with np.load(OUT/'candidate_arrays_v1.npz',allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    with np.load(BASE/'localized_arrays_v1.npz',allow_pickle=False) as z:old={k:z[k].copy() for k in z.files}
    spec=importlib.util.spec_from_file_location('numeric_fk',ROOT/'assets/localize_c010_reported_motion_v1.py');helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    baselines={(x['source_index'],x['seed']):x['metrics'] for x in result['controls'] if x['kind']=='raw'}
    gt_metrics={x['source_index']:x['metrics'] for x in result['controls'] if x['kind']=='GT'}
    rows=[];largest_rotation_error=0.;largest_metric_error=0.;local_count=0
    for si in [3,5]:
        rp=ROOT/f"logs/c010_E9_{'Lawrence6' if si==3 else 'Lawrence108'}_two_anchor_20261021/anchor_E1/render_plan_v1.json";source=json.loads(rp.read_text('utf8'))['source']
        names=[source['nodes'][i]['name'] for i in source['joint_nodes']];arms=[names.index(n) for n in ['LeftShoulder','LeftArm','LeftForeArm','LeftHand','RightShoulder','RightArm','RightForeArm','RightHand']]
        gt=old[f's{si}_GT_None_axis_angle'];gtrot=Rotation.from_rotvec(gt.reshape(-1,3))
        for seed in [144123,244123]:
            raw=arrays[f's{si}_{seed}_raw'];assert np.array_equal(raw,old[f's{si}_E9_{seed}_axis_angle']);rawpos=old[f's{si}_E9_{seed}_positions'];base=baselines[si,seed]
            for length in [3,5,7]:
                c=next(x for x in result['combined_candidates'] if x['source_index']==si and x['seed']==seed and x['length']==length);candidate=arrays[f's{si}_{seed}_L{length}_candidate_axis_angle'];expected=raw.copy()
                for b in SEAMS:
                    one=independent_release(raw,b,length);probe=next(x for x in result['single_boundary_probes'] if (x['source_index'],x['seed'],x['length'],x['seam_destination_frame0'])==(si,seed,length,b))
                    p=(gtrot.inv()*Rotation.from_rotvec(one.reshape(-1,3))).magnitude().reshape(60,47)*180/np.pi
                    assert abs(rms(p)-probe['metrics']['pose_vs_GT']['all47']['RMS_degrees'])<1e-10
                    expected=independent_release(expected,b,length);local_count+=1
                errors=(Rotation.from_rotvec(expected.reshape(-1,3)).inv()*Rotation.from_rotvec(candidate.reshape(-1,3))).magnitude()*180/np.pi
                largest_rotation_error=max(largest_rotation_error,float(errors.max()));assert errors.max()<1e-9
                changed=np.zeros(60,dtype=bool)
                for b in SEAMS:changed[b:b+length-1]=True
                assert np.array_equal(candidate[~changed],raw[~changed]) and np.array_equal(candidate[:30],raw[:30])
                pose=(gtrot.inv()*Rotation.from_rotvec(candidate.reshape(-1,3))).magnitude().reshape(60,47)*180/np.pi
                assert abs(rms(pose)-c['metrics']['pose_vs_GT']['all47']['RMS_degrees'])<1e-10
                _,_,posall=helper.fk(candidate,source);idx={n['name']:i for i,n in enumerate(source['nodes'])};pos=posall[:,[idx[j] for j in ['Head','LeftHand','RightHand']]]
                assert np.array_equal(pos,arrays[f's{si}_{seed}_L{length}_positions']);assert np.array_equal(pos[~changed],rawpos[~changed])
                late_ratios={};untouched={};interior_ratios={};interior_GT_ratios={}
                for order,field in [(1,'speed_m_s'),(2,'acceleration_m_s2'),(3,'jerk_m_s3')]:
                    cross=np.array([any(i<b<=i+order for b in SEAMS) for i in range(60-order)]);touch=np.array([changed[i:i+order+1].any() for i in range(60-order)])
                    late_frames={i for b in SEAMS for i in [b+length-2,b+length-1,b+length]};late=np.array([any(i in late_frames for i in range(k,k+order+1)) for k in range(60-order)])&~cross
                    a=np.diff(pos,n=order,axis=0)*15**order;rawa=np.diff(rawpos,n=order,axis=0)*15**order
                    assert np.array_equal(a[~cross&~touch],rawa[~cross&~touch]);untouched[field]=int((~cross&~touch).sum())
                    hand=np.linalg.norm(a[:,1:],axis=-1);rawhand=np.linalg.norm(rawa[:,1:],axis=-1)
                    late_ratios[field]=rms(hand[late])/rms(rawhand[late]) if late.any() else None
                    interior_ratios[field]=rms(hand[~cross])/rms(rawhand[~cross])
                    for ji,j in enumerate(['Head','LeftHand','RightHand']):
                        actual=rms(np.linalg.norm(a[:,ji],axis=-1)[cross]);saved=c['metrics']['position'][j][field]['seam']['RMS'];largest_metric_error=max(largest_metric_error,abs(actual-saved));assert abs(actual-saved)<1e-9
                    interior_GT_ratios[field]={j:c['metrics']['position'][j][field]['interior_all']['RMS']/gt_metrics[si]['position'][j][field]['interior_all']['RMS'] for j in ['LeftHand','RightHand']}
                rows.append(dict(source_index=si,seed=seed,length=length,late_return_hand_RMS_ratios=late_ratios,interior_hand_RMS_ratios=interior_ratios,interior_hand_each_GT_ratios=interior_GT_ratios,untouched_interior_stencil_counts=untouched,
                    seam_hand_acceleration_ratio=c['seam_hand_RMS_ratios']['acceleration_m_s2'],seam_hand_jerk_ratio=c['seam_hand_RMS_ratios']['jerk_m_s3'],arm_pose_RMS_delta_degrees=c['vs_raw']['arms8']['pose_RMS_delta_degrees'],all47_pose_RMS_delta_degrees=c['vs_raw']['all47']['pose_RMS_delta_degrees'],arm_activity_ratio=c['vs_raw']['arms8']['amplitude_from_first_ratio'],arm_block_amplitude_ratios=c['vs_raw']['arms8']['committed_block_pairwise_amplitude_ratios'][1:],max_arm_correction_degrees=c['metrics']['correction_vs_raw']['arms8']['max_degrees'],hand_peaks={j:dict(max_step_cm=c['metrics']['position'][j]['max_step_cm'],destination_frame1=c['metrics']['position'][j]['max_step_destination_frame1']) for j in ['LeftHand','RightHand']}))
    def bounds(v):
        values=list(v)
        return [float(min(values)),float(max(values))]
    summaries=[]
    for L in [3,5,7]:
        rr=[x for x in rows if x['length']==L];cc=[x for x in result['combined_candidates'] if x['length']==L]
        summaries.append(dict(length=L,tracks=4,seam_hand_acceleration_ratio_range=bounds(x['seam_hand_acceleration_ratio'] for x in rr),seam_hand_jerk_ratio_range=bounds(x['seam_hand_jerk_ratio'] for x in rr),arm_pose_delta_degrees_range=bounds(x['arm_pose_RMS_delta_degrees'] for x in rr),arm_activity_ratio_range=bounds(x['arm_activity_ratio'] for x in rr),arm_block_amplitude_ratio_range=bounds(v for x in rr for v in x['arm_block_amplitude_ratios']),max_arm_correction_degrees=max(x['max_arm_correction_degrees'] for x in rr),interior_hand_acceleration_ratio_range=bounds(x['interior_hand_RMS_ratios']['acceleration_m_s2'] for x in rr),interior_hand_jerk_ratio_range=bounds(x['interior_hand_RMS_ratios']['jerk_m_s3'] for x in rr),late_return_hand_acceleration_ratio_range=bounds(x['late_return_hand_RMS_ratios']['acceleration_m_s2'] for x in rr),late_return_hand_jerk_ratio_range=bounds(x['late_return_hand_RMS_ratios']['jerk_m_s3'] for x in rr),all_strict_comparative_flags_true_count=sum(x['strict_comparative_flags']['all_three'] for x in cc)))
    save('tradeoff_summary_v1.json',dict(status='SEAM_RELIEF_WITH_POSE_AMPLITUDE_AND_RETURN_COSTS_NOT_DEFAULT_READY',per_track=rows,per_length=summaries,ranges='Descriptive ranges over four saved tracks, two source clips, one speaker; not confidence intervals or independent trials.',quality_accepted=False,GT_used_in_construction=False,model_closed_loop_tested=False))
    # Whole-sequence view shows whether a reduced entry peak reappears later.
    colors={0:'#6b7280',3:'#d47a21',5:'#168b88',7:'#3b63b8'};fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True,sharey=True)
    for ax,(si,seed) in zip(axes.flat,[(3,144123),(3,244123),(5,144123),(5,244123)]):
        raw=arrays[f's{si}_{seed}_raw'];source=json.loads((ROOT/f"logs/c010_E9_{'Lawrence6' if si==3 else 'Lawrence108'}_two_anchor_20261021/anchor_E1/render_plan_v1.json").read_text('utf8'))['source'];idx={n['name']:i for i,n in enumerate(source['nodes'])}
        for L in [0,3,5,7]:
            if L:p=arrays[f's{si}_{seed}_L{L}_positions'][:,2]
            else:p=old[f's{si}_E9_{seed}_positions'][:,2]
            ax.plot(np.arange(1,60)/15,np.linalg.norm(np.diff(p,axis=0),axis=-1)*100,color=colors[L],lw=1.3,label='Raw' if L==0 else f'L={L}')
        for b in SEAMS:ax.axvline(b/15,color='#ad5656',ls='--',lw=.8,alpha=.7)
        ax.set_title(f"{'Lawrence6' if si==3 else 'Lawrence108'} / {'B' if seed==144123 else 'A'} / Right hand");ax.grid(alpha=.2);ax.set_ylim(0,15.5)
    axes[0,0].legend(fontsize=9);axes[0,0].set_ylabel('Position step (cm / frame)');axes[1,0].set_ylabel('Position step (cm / frame)')
    axes[1,0].set_xlabel('Video time of destination frame (s)');axes[1,1].set_xlabel('Video time of destination frame (s)')
    fig.suptitle('Offline boundary releases: reduced entry spikes can move into the return',fontsize=14);fig.tight_layout(rect=[0,.03,1,.94]);fig.savefig(OUT/'release_step_tradeoffs_v1.png',dpi=180);fig.savefig(OUT/'release_step_tradeoffs_v1.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4.3))
    for row in rows:
        L=row['length'];label=f'L={L}' if row['source_index']==3 and row['seed']==144123 else None
        axes[0].scatter(L,row['seam_hand_jerk_ratio'],c=colors[L],s=40,label=label)
        axes[1].scatter(L,row['arm_pose_RMS_delta_degrees'],c=colors[L],s=40)
        axes[2].scatter([L]*3,row['arm_block_amplitude_ratios'],c=colors[L],s=24,alpha=.8)
    for ax,baseline,title in zip(axes,[1,0,1],['Seam hand jerk / raw','Arm GT pose RMS change (degrees)','Arm local-block amplitude / raw']):
        ax.axhline(baseline,color='#888',ls='--',lw=1);ax.set_xticks([3,5,7]);ax.set_xlabel('Release length (frames)');ax.set_title(title,fontsize=11);ax.grid(alpha=.2)
    fig.suptitle('Four saved tracks; descriptive tradeoffs, no promotion threshold',fontsize=13);fig.tight_layout(rect=[0,.04,1,.91]);fig.savefig(OUT/'pose_amplitude_tradeoffs_v1.png',dpi=180);fig.savefig(OUT/'pose_amplitude_tradeoffs_v1.pdf');plt.close(fig)
    for b in result['input_bindings']+[result['array_binding']]:check(b)
    save('independent_readback_v1.json',dict(status='INDEPENDENT_SLERP_AND_DERIVATIVE_READBACK_PASS',result_binding=bind(OUT/'result_v1.json'),array_binding=result['array_binding'],verifier_binding=bind(Path(__file__)),summary_binding=bind(OUT/'tradeoff_summary_v1.json'),local_probes_independently_reconstructed=local_count,combined_tracks_independently_reconstructed=12,max_physical_rotation_difference_degrees=largest_rotation_error,max_seam_derivative_error=largest_metric_error,raw_controls_and_unchanged_frames_exact=True,first30_frames_unchanged=True,untouched_derivative_stencils_bitwise_equal=True,figures=[bind(OUT/n) for n in ['release_step_tradeoffs_v1.png','release_step_tradeoffs_v1.pdf','pose_amplitude_tradeoffs_v1.png','pose_amplitude_tradeoffs_v1.pdf']],elapsed_seconds=time.monotonic()-started,no_model_execution=True,no_training=True,no_renderer_execution=True))
    print(json.dumps(dict(status='PASS',rotation_difference_degrees=largest_rotation_error,seam_derivative_error=largest_metric_error,per_length=summaries,seconds=time.monotonic()-started),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
