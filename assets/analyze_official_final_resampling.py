"""E151: complete own-history sequence metrics and the frozen one-candidate screen."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import probe_official_final_resampling as s
from verify_official_shared_speakers import independent_scores, log_between, energy_rms
c = s.c


def groups(names):
    arms = ("RShoulder", "RArm", "RArm1", "RHand", "LShoulder", "LArm", "LArm1", "LHand")
    g = {"all": list(range(47)), "arm": [i for i,n in enumerate(names) if n in arms],
        "finger": [i for i,n in enumerate(names) if n.startswith(("RHand", "LHand")) and n not in ("RHand", "LHand")]}
    for base in ("arm", "finger"):
        for side, prefix in (("left", "L"), ("right", "R")): g[side+"_"+base] = [i for i in g[base] if names[i].startswith(prefix)]
    return g


def max_steps(aa, g, offset):
    aa = aa.reshape(-1, 47, 3)
    step = np.rad2deg(log_between(aa[:-1], aa[1:]))
    values = np.linalg.norm(step, axis=-1)
    mats = Rotation.from_rotvec(aa.copy().reshape(-1,3)).as_matrix().reshape(-1,47,3,3)
    trace = np.rad2deg(np.arccos(np.clip(((mats[:-1]*mats[1:]).sum((-1,-2))-1)/2,-1,1)))
    np.testing.assert_allclose(values, trace, rtol=1e-6, atol=2e-5)
    out = {}
    for name in ("arm", "finger"):
        v = values[:,g[name]]; t,j = np.unravel_index(np.argmax(v),v.shape)
        out[name] = {"degrees":float(v[t,j]), "joint_index":g[name][j], "relative_frames":[int(t+offset),int(t+offset+1)]}
    return out


def entry_metrics(aa, face, gt, gtf, g):
    aa,gt = [x.reshape(-1,47,3) for x in (aa,gt)]
    av,gv = [np.rad2deg(log_between(x[:-1],x[1:]))*15 for x in (aa,gt)]
    aj,gj = [np.diff(x,n=2,axis=0)*225 for x in (av,gv)]
    fj,gfj = [np.diff(x,n=3,axis=0)*3375 for x in (face,gtf)]
    masks = {"affected_with_entry":np.arange(177)>=117}
    for boundary in (120,150): masks["native_seam"+str(boundary)] = np.array([t<boundary<=t+3 for t in range(177)])
    out={}
    for tag, mask in masks.items():
        panel={}
        for name in ("arm","finger","face"):
            pred, target = (fj[mask],gfj[mask]) if name=="face" else (aj[mask][:,g[name]],gj[mask][:,g[name]])
            panel[name]={"jerk_rms":energy_rms(pred),"gt_jerk_rms":energy_rms(target),"matched_error":energy_rms(pred-target)}
        out[tag]=panel
    return out


def main():
    p=c.read(s.OUT/'protocol.json'); run=c.read(s.OUT/'run_report.json')
    assert run['status']=='PASS'
    for rel,h in p['bindings'].items(): assert c.sha(c.ROOT/rel)==h,rel
    bank=dict(np.load(c.OUT/'inputs.npz',allow_pickle=False)); archived=dict(np.load(c.OUT/'official_outputs.npz',allow_pickle=False))
    old=c.read(c.OUT/'metrics.json'); names=c.read(c.OUT/'protocol.json')['joint_names']; g=groups(names)
    gta,gtf=bank['raw_gt_axis_angle'],bank['raw_gt_face']
    physical={}; records={'native':[],'direct':[]}; checks=0
    def decode(x): return (x[...,:141]*bank['official_aa_std']+bank['official_aa_mean'],x[...,141:]*bank['official_face_std']+bank['official_face_mean'])
    for item in run['runs']:
        seed=item['seed']; path=s.OUT/f'branches_{seed}.npz'; assert c.sha(path)==item['output_sha256']
        z=dict(np.load(path,allow_pickle=False)); prev=archived['seed'+str(seed)]
        for label in records:
            w4,w5=z[label+'_window4'],z[label+'_window5']
            np.testing.assert_array_equal(z[label+'_history4'],prev[:,3,-4:])
            np.testing.assert_array_equal(z[label+'_history5'],w4[:,-4:])
            joined=np.concatenate([prev[:,:4,:30].reshape(2,120,192),w4[:,:30],w5[:,:30]],axis=1)
            assert np.isfinite(joined).all()
            np.testing.assert_array_equal(joined[:,:120],prev[:,:4,:30].reshape(2,120,192))
            aa,face=decode(joined); physical[f'{label}_{seed}_aa']=aa; physical[f'{label}_{seed}_face']=face
            for ci,src in enumerate(p['sources']):
                panels={}; maxima={}
                for support,x,gt,fg,offset in (("full180",joined[ci],gta[ci,:180],gtf[ci,:180],0),
                    ("affected60",joined[ci,120:],gta[ci,120:180],gtf[ci,120:180],120),
                    ("window4_all34",w4[ci],gta[ci,120:154],gtf[ci,120:154],120),
                    ("window5_all34",w5[ci],gta[ci,150:184],gtf[ci,150:184],150)):
                    a,f=decode(x)
                    panels[support]=independent_scores(a[None],f[None],gt[None],fg[None],g,offset)
                    maxima[support]=max_steps(a,g,offset)
                if label=='native':
                    prior_row=next(r for r in old['per_clip_seed']['official'] if r['seed']==seed and r['clip']==src['clip'])
                    for group in prior_row['full']:
                        for k,v in prior_row['full'][group].items():
                            np.testing.assert_allclose(panels['full180'][group][k],v,rtol=1e-6,atol=1e-7); checks+=1
                j=names.index('LArm1'); local=aa[ci,138:140].reshape(2,47,3)[:,j]
                angle=float(np.rad2deg((Rotation.from_rotvec(local[:1]).inv()*Rotation.from_rotvec(local[1:])).magnitude()[0]))
                records[label].append({'clip':src['clip'],'seed':seed,'panels':panels,'maximum_steps':maxima,'fixed_138_139_deg':angle,
                    'entry_and_seams':entry_metrics(aa[ci],face[ci],gta[ci,:180],gtf[ci,:180],g)})
    diversity={}
    for label in records:
        a,b=[physical[f'{label}_{seed}_aa'].reshape(2,180,47,3) for seed in s.SEEDS]
        delta=np.rad2deg(log_between(a,b)); f0,f1=[physical[f'{label}_{seed}_face'] for seed in s.SEEDS]
        diversity[label]=[{**{name:energy_rms(delta[ci,:,ids],True) for name,ids in g.items()},'face':energy_rms(f0[ci]-f1[ci])} for ci in range(2)]
    gates=[]
    def gate(name,before,after,limit,kind='upper'):
        ok=after<=limit+1e-8 if kind=='upper' else after>=limit-1e-8
        gates.append({'test':name,'native':float(before),'direct':float(after),'limit':float(limit),'kind':kind,'pass':bool(ok)})
    for n,d in zip(records['native'],records['direct']):
        assert (n['clip'],n['seed'])==(d['clip'],d['seed'])
        key=f"{n['clip']}/{n['seed']}"
        for support in ('full180','affected60'):
            for group in ('arm','left_arm','right_arm','finger','left_finger','right_finger','face'):
                for metric in (('rmse','jerk_matched_error') if group=='face' else ('pose_rms_deg','jerk_deg_s3_matched_error')):
                    x,y=[r['panels'][support][group][metric] for r in (n,d)]
                    gate(f'{key}/{support}/{group}/{metric}',x,y,x*1.05)
            for group in ('arm','finger'):
                x,y=[r['maximum_steps'][support][group]['degrees'] for r in (n,d)]
                gate(f'{key}/{support}/{group}/max_step',x,y,x*1.05)
            for group in ('arm','finger','face'):
                keys=('speed_ratio','amplitude_ratio') if group=='face' else ('speed_deg_s_ratio','amplitude_deg_ratio')
                for metric in keys:
                    x,y=[abs(np.log(max(r['panels'][support][group][metric],1e-30))) for r in (n,d)]
                    gate(f'{key}/{support}/{group}/{metric}_distance',x,y,x+.05)
        for support in n['entry_and_seams']:
            for group in ('arm','finger','face'):
                for metric in ('jerk_rms','matched_error'):
                    x,y=[r['entry_and_seams'][support][group][metric] for r in (n,d)]
                    gate(f'{key}/{support}/{group}/{metric}',x,y,x*1.05)
    for ci,src in enumerate(p['sources']):
        for group in ('arm','finger','face'):
            x,y=diversity['native'][ci][group],diversity['direct'][ci][group]
            gate(f"{src['clip']}/two_seed_distance/{group}",x,y,x*.95,kind='lower')
    n=records['native'][3]; d=records['direct'][3]
    assert n['seed']==244123 and n['clip']==p['sources'][1]['clip']
    gate('target/fixed_angle_halved',n['fixed_138_139_deg'],d['fixed_138_139_deg'],n['fixed_138_139_deg']*.5)
    for tag,fn in (('max_arm_step',lambda r:r['maximum_steps']['affected60']['arm']['degrees']),('arm_jerk',lambda r:r['panels']['affected60']['arm']['jerk_deg_s3'])):
        x,y=fn(n),fn(d); gate('target/'+tag+'_decreased',x,y,np.nextafter(x,-np.inf))
        gates[-1]['pass']=bool(y<x)
    failures=[r for r in gates if not r['pass']]
    status='LOCAL_SCREEN_PASS_NOT_PROMOTION' if not failures else 'CANDIDATE_FAIL_CLOSE_BRANCH'
    np.savez_compressed(s.OUT/'physical_outputs.npz',**physical,gt_aa=gta[:,:180],gt_face=gtf[:,:180])
    s.write('metrics.json',{'status':'COMPLETE','per_clip_seed':records,'two_seed_distance':diversity,
        'physical_sha256':c.sha(s.OUT/'physical_outputs.npz'),'native_e149_scalar_checks':checks,'limits':p['limits']})
    s.write('decision.json',{'status':status,'tests':len(gates),'failures':failures,'all_tests':gates,'training_admission':'NO_GO','default_changed':False,
        'interpretation':'Fixed-state path intervention, including removed noise and extra denoising. Failed screen closes this candidate without further per-case tuning.'})
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    j=names.index('LArm1')
    for si,seed in enumerate(s.SEEDS):
        for ci,src in enumerate(p['sources']):
            ax=axes[ci,si]
            for label in ('native','direct'):
                a=physical[f'{label}_{seed}_aa'][ci].reshape(180,47,3)[:,j]
                angle=np.linalg.norm(np.rad2deg(log_between(a[:-1],a[1:])),axis=-1)
                ax.plot(np.arange(1,180)/15,angle,label=label,linewidth=1)
            ax.axvline(8,color='grey',linewidth=.5);ax.axvline(10,color='grey',linewidth=.5)
            ax.set(title=f"{src['clip']} / {seed}",xlabel='seconds',ylabel='left forearm adjacent SO(3) degrees');ax.legend(fontsize=8)
    fig.suptitle('E151 fixed-state final-cycle intervention | own-history next window | no smoothing')
    fig.savefig(s.OUT/'path_comparison.png',dpi=140);plt.close(fig)
    s.write('verification.json',{'status':'PASS','native_e149_scalar_checks':checks,'history_inputs_exact':True,'unchanged_first120_exact':True,
        'metric_sha256':c.sha(s.OUT/'metrics.json'),'decision_sha256':c.sha(s.OUT/'decision.json'),'plot_sha256':c.sha(s.OUT/'path_comparison.png')})
    print(json.dumps({'status':status,'tests':len(gates),'failed':len(failures),'target_angle':[n['fixed_138_139_deg'],d['fixed_138_139_deg']],
        'max_arm_affected':[n['maximum_steps']['affected60']['arm'],d['maximum_steps']['affected60']['arm']],'native_scalar_checks':checks}),flush=True)


if __name__=='__main__':main()
