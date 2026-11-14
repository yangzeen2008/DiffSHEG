"""Quaternion-composition readback; no invocation of candidate construction."""
from pathlib import Path
import json, runpy, hashlib, sys, time
import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_CPU_isometry_feasibility_20261024'
ODE=ROOT/'logs/c010_actual_ODE_trace_20261022'


def read(p): return json.loads(Path(p).read_text('utf8'))
def rms(x): return float(np.sqrt(np.mean(np.asarray(x)**2)))
def rotations(x): return R.from_rotvec(x.reshape(-1,3))
def distance(a,b): return np.rad2deg((rotations(a).inv()*rotations(b)).magnitude()).reshape(a.shape[:-1])
def pairamp(a):
    i,j=np.triu_indices(len(a),1)
    return rms(distance(a[i],a[j]))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    began=time.monotonic(); result=read(OUT/'result_v1.json'); plan=read(OUT/'execution_plan_v1.json')
    assert result['new_updates']==result['new_model_calls']==result['GPU_calls']==0
    assert not result['default_changed'] and not result['quality_accepted']
    for b in result['input_bindings']:
        p=ROOT/b['path']; assert p.stat().st_size==b['bytes'] and sha(p)==b['sha256'],b['path']
    helper=runpy.run_path(str(ROOT/'assets/verify_c010_matched_history_alternatives_v1.py'),run_name='quaternion_math')
    errors=dict(dynamic=0.,pose=0.,amplitude=0.,constant_offset=0.,body_increment=0.,
        applied_construction=0.,decomposition=0.,decomposition_alignment=0.)
    counts=dict(candidates=0,per_joint_rows=0,block_joint_invariants=0,endpoint_rows=0,protected_bindings=len(result['input_bindings']))
    with np.load(OUT/'candidate_arrays_v1.npz',allow_pickle=False) as arrays, np.load(ROOT/'logs/c010_reported_motion_localization_20261022/localized_arrays_v1.npz',allow_pickle=False) as localized:
        for row in result['candidates']:
            si,seed=row['source_index'],row['seed']; clip='Lawrence6' if si==3 else 'Lawrence108'
            source=read(ROOT/f'logs/c010_E9_{clip}_two_anchor_20261021/anchor_E1/render_plan_v1.json')['source']
            names=[source['nodes'][i]['name'] for i in source['joint_nodes']]
            arms=[names.index(n) for n in ('LeftShoulder','LeftArm','LeftForeArm','LeftHand','RightShoulder','RightArm','RightForeArm','RightHand')]
            raw=arrays[f's{si}_{seed}_raw']; candidate=arrays[row['key']]; gt=localized[f's{si}_GT_None_axis_angle']
            seams=(30,40,50) if row['kind']=='combined' else (row['boundary_frame0'],)
            assert np.array_equal(candidate[:30],raw[:30])
            other=[i for i in range(47) if i not in arms]; assert np.array_equal(candidate[:,other],raw[:,other])
            changed=np.zeros(60,dtype=bool)
            for b in seams: changed[b:b+10]=True
            assert np.array_equal(candidate[~changed],raw[~changed])
            pc=helper['quaternion_fk'](candidate,source); pr=helper['quaternion_fk'](raw,source)
            assert np.array_equal(pc[~changed],pr[~changed])
            for order,field,coeff in ((1,'speed_m_s',[-1,1]),(2,'acceleration_m_s2',[1,-2,1]),(3,'jerk_m_s3',[-1,3,-3,1])):
                derivative=sum(c*pc[i:60-order+i] for i,c in enumerate(coeff))*15**order
                d=np.linalg.norm(derivative,axis=-1); starts=np.arange(60-order)
                seam=np.array([any(i<b<=i+order for b in seams) for i in starts])
                touched=np.array([changed[i:i+order+1].any() for i in starts])
                masks=dict(all=np.ones(len(starts),bool),seam=seam,interior_all=~seam,
                    interior_modified_support=~seam&touched,interior_untouched_support=~seam&~touched)
                for ji,joint in enumerate(('LeftHand','RightHand')):
                    for label,mask in masks.items():
                        stored=row['metrics']['position'][joint][field][label]
                        assert stored['count']==int(mask.sum())
                        if mask.any():
                            errors['dynamic']=max(errors['dynamic'],abs(rms(d[mask,ji])-stored['RMS']),abs(float(d[mask,ji].max())-stored['max']))
                for exitrow in row['exit_supports']:
                    b=exitrow['destination_frame0']; mask=(starts<b)&(starts+order>=b)
                    label={1:'speed',2:'acceleration',3:'jerk'}[order]
                    errors['dynamic']=max(errors['dynamic'],abs(rms(d[mask])-exitrow[label]['candidate_RMS']),abs(float(d[mask].max())-exitrow[label]['candidate_max']))
            pose=distance(candidate,gt); correction=distance(candidate,raw)
            assert float(correction.max())<2+1e-9
            for j,stored in enumerate(row['per_joint']):
                for calculated,key in ((rms(pose[:,j]),'pose_GT_RMS_deg'),(rms(correction[:,j]),'correction_RMS_deg'),(float(correction[:,j].max()),'correction_max_deg')):
                    errors['pose']=max(errors['pose'],abs(calculated-stored[key]))
                counts['per_joint_rows']+=1
            firstamp=distance(np.broadcast_to(candidate[:1],candidate.shape),candidate)
            for label,ids in (('all47',list(range(47))),('arms8',arms)):
                errors['amplitude']=max(errors['amplitude'],abs(rms(firstamp[:,ids])-row['metrics']['amplitude_from_first_frame'][label]))
            for start,end in ((0,30),(30,40),(40,50),(50,60)):
                for j in range(47):
                    errors['amplitude']=max(errors['amplitude'],abs(pairamp(candidate[start:end,j:j+1])-pairamp(raw[start:end,j:j+1])))
                    counts['block_joint_invariants']+=1
                qr=rotations(raw[start:end]); qc=rotations(candidate[start:end])
                offset=(qc*qr.inv()).as_rotvec().reshape(end-start,47,3)
                errors['constant_offset']=max(errors['constant_offset'],float(np.max(np.abs(offset-offset[:1]))))
                rv0=(rotations(raw[start:end-1]).inv()*rotations(raw[start+1:end])).as_rotvec()
                rv1=(rotations(candidate[start:end-1]).inv()*rotations(candidate[start+1:end])).as_rotvec()
                errors['body_increment']=max(errors['body_increment'],float(np.max(np.abs(rv0-rv1))))
            # Check target offset with quaternion composition and actual candidate prefix.
            for b in seams:
                previous=rotations(candidate[b-2:b-1,arms]); last=rotations(candidate[b-1:b,arms]); first=rotations(raw[b:b+1,arms])
                desired=(last*previous.inv()*last*first.inv()).as_rotvec()
                applied=desired*np.minimum(1.,np.deg2rad(2)/np.maximum(np.linalg.norm(desired,axis=-1,keepdims=True),1e-15))
                expected=(R.from_rotvec(applied)*first).as_rotvec().reshape(1,8,3)
                errors['applied_construction']=max(errors['applied_construction'],float(distance(expected,candidate[b:b+1,arms]).max()))
            counts['candidates']+=1
    oldplan=read(ODE/'execution_plan_v1.json')
    with np.load(ODE/'endpoint_estimates_v1.npz',allow_pickle=False) as estimates:
        for group in oldplan['groups']:
            si=group['source_index']; clip='Lawrence6' if si==3 else 'Lawrence108'
            source=read(ROOT/f'logs/c010_E9_{clip}_two_anchor_20261021/anchor_E1/render_plan_v1.json')['source']
            names=[source['nodes'][i]['name'] for i in source['joint_nodes']]
            arms=[names.index(n) for n in ('LeftShoulder','LeftArm','LeftForeArm','LeftHand','RightShoulder','RightArm','RightForeArm','RightHand')]
            with np.load(ROOT/group['bank'],allow_pickle=False) as bank: mean,std=bank['aa_mean'].astype(float),bank['aa_std'].astype(float)
            for row in [r for r in result['endpoint_decomposition'] if r['source_index']==si]:
                seed,wi,step=row['seed'],row['window_index'],row['step_index0']; prefix=20 if wi else 0
                with np.load(ODE/f'runtime/trace_s{si}_seed{seed}_w{wi}_v1.npz',allow_pickle=False) as z:
                    final=(z['final'][prefix:30,:141].astype(float)*std+mean).reshape(-1,47,3)
                estimate=(estimates[f's{si}_seed{seed}_w{wi}_endpoint_estimates'][step,prefix:30,:141]*std+mean).reshape(-1,47,3)
                fv=(rotations(final[:-1]).inv()*rotations(final[1:])).as_rotvec().reshape(-1,47,3)
                ev=(rotations(estimate[:-1]).inv()*rotations(estimate[1:])).as_rotvec().reshape(-1,47,3)
                alpha=np.einsum('tjc,tjc->j',fv,ev)/np.maximum(np.einsum('tjc,tjc->j',ev,ev),1e-30)
                scale=(alpha[None,:,None]-1)*ev; shape=fv-alpha[None,:,None]*ev; delta=fv-ev
                energies=[float(np.sum(a[:,arms]**2)) for a in (scale,shape,delta)]
                expected=row['parts']['arms8']
                errors['decomposition']=max(errors['decomposition'],abs(energies[0]/energies[2]-expected['increment_change_scale_energy_fraction']),
                    abs(energies[1]/energies[2]-expected['increment_change_shape_energy_fraction']),float(np.max(np.abs(alpha[arms]-expected['alpha_per_joint']))))
                after=[]
                for j in arms:
                    e=R.from_rotvec(estimate[:,j]); f=R.from_rotvec(final[:,j]); q=(f*e.inv()).mean()
                    after.extend(np.rad2deg(((q*e).inv()*f).magnitude()).tolist())
                errors['decomposition_alignment']=max(errors['decomposition_alignment'],abs(rms(after)-expected['after_constant_offset_alignment_RMS_deg']))
                counts['endpoint_rows']+=1
    assert counts['candidates']==16 and counts['per_joint_rows']==752 and counts['endpoint_rows']==80
    assert max(errors.values())<1e-7,errors
    assert not any(n in sys.modules for n in ('torch','bpy','models','trainers'))
    verification=dict(status='ALL16_CANDIDATES_AND80_ENDPOINT_ROWS_QUATERNION_READBACK_PASS',counts=counts,max_errors=errors,
        seconds=time.monotonic()-began,known_prefix_exact=True,other39_joints_exact=True,per_joint_correction_cap_deg=2,
        within_block_pairwise_amplitude_preserved=True,body_angular_increments_preserved=True,
        note='Quaternion FK/composition, explicit derivative stencils, independent quaternion mean for chordal alignment. Shared SciPy conversions/skeleton. Numerical verification is not human naturalness or closed-loop acceptance.',new_updates=0,new_model_calls=0)
    with (OUT/'independent_readback_v1.json').open('x',encoding='utf8') as f: json.dump(verification,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(verification,indent=2))


if __name__=='__main__': main()
